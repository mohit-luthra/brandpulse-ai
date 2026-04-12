from __future__ import annotations

import re
import time
from datetime import datetime, timedelta

import pandas as pd
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from brandpulse.config import NEWS_API_KEY, NEWS_ARTICLE_LIMIT, DATA_DIR


def _clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^\w\s.,!?'\"\(\)\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_usable(text: str, min_len: int = 25) -> bool:
    clean = _clean_text(text)
    return len(clean) >= min_len and not clean.isspace()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=8))
def _fetch_news(brand: str) -> list[dict]:
    if not NEWS_API_KEY:
        logger.warning("NEWS_API_KEY not set. Skipping NewsAPI.")
        return []

    from newsapi import NewsApiClient
    client = NewsApiClient(api_key=NEWS_API_KEY)
    from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    records = []

    try:
        response = client.get_everything(
            q=brand,
            from_param=from_date,
            language="en",
            sort_by="publishedAt",
            page_size=min(NEWS_ARTICLE_LIMIT, 100),
        )
        for article in response.get("articles", []):
            title = article.get("title") or ""
            desc = article.get("description") or ""
            content = article.get("content") or ""
            text = _clean_text(f"{title}. {desc} {content}")
            if not _is_usable(text):
                continue
            source_name = (article.get("source") or {}).get("name", "news")
            records.append({
                "source": f"news_{source_name.lower().replace(' ', '_')[:20]}",
                "text": text[:600],
                "date": pd.to_datetime(article.get("publishedAt"), utc=True).to_pydatetime(),
                "url": article.get("url", ""),
                "score": 0,
                "brand": brand,
            })
    except Exception as exc:
        logger.warning(f"NewsAPI failed: {exc}")

    logger.info(f"News: {len(records)} articles")
    return records


def _fetch_hackernews(brand: str) -> list[dict]:
    """
    HackerNews Algolia API — completely free, no key, no rate limits.
    Searches posts and comments mentioning the brand.
    """
    import requests

    records = []
    brand_lower = brand.lower()

    try:
        url = "https://hn.algolia.com/api/v1/search"
        params = {
            "query": brand,
            "tags": "story,comment",
            "numericFilters": f"created_at_i>{int((datetime.now() - timedelta(days=60)).timestamp())}",
            "hitsPerPage": 100,
        }
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        hits = response.json().get("hits", [])

        for hit in hits:
            text_raw = hit.get("story_text") or hit.get("comment_text") or hit.get("title") or ""
            text = _clean_text(text_raw)
            if not _is_usable(text):
                text = _clean_text(hit.get("title", ""))
            if not _is_usable(text):
                continue

            created = hit.get("created_at")
            try:
                date = datetime.fromisoformat(created.replace("Z", "+00:00")) if created else datetime.utcnow()
            except Exception:
                date = datetime.utcnow()

            records.append({
                "source": "hackernews",
                "text": text[:600],
                "date": date,
                "url": f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}",
                "score": int(hit.get("points") or 0),
                "brand": brand,
            })

    except Exception as exc:
        logger.warning(f"HackerNews fetch failed: {exc}")

    logger.info(f"HackerNews: {len(records)} posts/comments")
    return records


def _fetch_trends(brand: str) -> list[dict]:
    """
    Google Trends via pytrends — no API key, no cost.
    Returns weekly interest-over-time as synthetic sentiment records.
    Also used for the trend chart in the dashboard.
    """
    try:
        from pytrends.request import TrendReq
        pytrends = TrendReq(hl="en-US", tz=330, timeout=(10, 25))
        pytrends.build_payload([brand], timeframe="today 3-m", geo="IN")
        df = pytrends.interest_over_time()

        if df.empty or brand not in df.columns:
            logger.warning("Google Trends returned no data.")
            return []

        records = []
        for date, row in df.iterrows():
            interest = int(row[brand])
            if interest == 0:
                continue
            sentiment_hint = "positive" if interest > 60 else "neutral" if interest > 30 else "negative"
            records.append({
                "source": "google_trends",
                "text": f"{brand} search interest was {interest} out of 100 during this week.",
                "date": pd.Timestamp(date, tz="UTC").to_pydatetime(),
                "url": f"https://trends.google.com/trends/explore?q={brand}&geo=IN",
                "score": interest,
                "brand": brand,
                "trends_value": interest,
                "trends_hint": sentiment_hint,
            })

        logger.info(f"Google Trends: {len(records)} weekly data points")
        return records

    except Exception as exc:
        logger.warning(f"Google Trends failed: {exc}")
        return []


def get_trends_series(brand: str) -> pd.DataFrame:
    """
    Returns a clean weekly trends DataFrame for the dashboard chart.
    Columns: date, interest (0-100)
    """
    try:
        from pytrends.request import TrendReq
        pytrends = TrendReq(hl="en-US", tz=330, timeout=(10, 25))
        pytrends.build_payload([brand], timeframe="today 3-m", geo="IN")
        df = pytrends.interest_over_time()
        if df.empty or brand not in df.columns:
            return pd.DataFrame()
        result = df[[brand]].rename(columns={brand: "interest"}).reset_index()
        result.columns = ["date", "interest"]
        return result
    except Exception:
        return pd.DataFrame()


def scrape(brand: str, save: bool = True) -> pd.DataFrame:
    brand = brand.strip()
    logger.info(f"Scraping brand: '{brand}'")

    records = []
    records += _fetch_news(brand)
    records += _fetch_hackernews(brand)
    records += _fetch_trends(brand)

    if not records:
        logger.warning("No records collected. Check API keys and internet connection.")
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)

    if save:
        import os
        os.makedirs(DATA_DIR, exist_ok=True)
        path = f"{DATA_DIR}/{brand.lower().replace(' ', '_')}.csv"
        df.to_csv(path, index=False)
        logger.info(f"Saved {len(df)} records → {path}")

    logger.info(f"Total records: {len(df)} (news + hackernews + trends)")
    return df
