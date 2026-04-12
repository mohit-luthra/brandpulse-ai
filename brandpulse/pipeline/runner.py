from __future__ import annotations

import functools
import time
from datetime import datetime
from typing import Callable

import pandas as pd
from loguru import logger

from brandpulse.models import BrandReport, SentimentSummary, TopicSummary
from brandpulse.pipeline.llm import generate_report
from brandpulse.pipeline.scraper import scrape
from brandpulse.pipeline.sentiment import compute_sentiment_summary, run_sentiment
from brandpulse.pipeline.topics import embed_texts, run_topic_modeling


class PipelineError(Exception):
    pass


def _timed(label: str):
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed = time.perf_counter() - t0
            logger.info(f"{label} completed in {elapsed:.1f}s")
            return result
        return wrapper
    return decorator


@_timed("Layer 1: Scrape")
def _layer1(brand: str) -> pd.DataFrame:
    df = scrape(brand, save=True)
    if df.empty or len(df) < 5:
        raise PipelineError(
            f"Only {len(df)} mentions found for '{brand}'. "
            "Try a more widely-discussed brand, or check API keys."
        )
    return df


@_timed("Layer 2: Topics")
def _layer2(df: pd.DataFrame, brand: str) -> tuple[pd.DataFrame, list[TopicSummary]]:
    embeddings = embed_texts(df["text"].tolist())
    return run_topic_modeling(df, embeddings, brand=brand)


@_timed("Layer 3: Sentiment")
def _layer3(df: pd.DataFrame) -> tuple[pd.DataFrame, SentimentSummary]:
    df = run_sentiment(df)
    summary = compute_sentiment_summary(df)
    return df, summary


@_timed("Layer 4: LLM Narrative")
def _layer4(
    brand: str,
    df: pd.DataFrame,
    topics: list[TopicSummary],
    sentiment: SentimentSummary,
) -> dict:
    return generate_report(brand, df, topics, sentiment)


def run(brand: str) -> BrandReport:
    brand = brand.strip().title()
    logger.info(f"Pipeline start: '{brand}'")
    t_start = time.perf_counter()

    df = _layer1(brand)
    df, topics = _layer2(df, brand)
    df, sentiment = _layer3(df)
    narrative = _layer4(brand, df, topics, sentiment)

    report = BrandReport(
        brand=brand,
        total_mentions=len(df),
        health_score=sentiment.health_score,
        health_label=narrative.get("health_label", "Stable"),
        week_verdict=narrative.get("week_verdict", ""),
        executive_summary=narrative.get("executive_summary", ""),
        key_issues=narrative.get("key_issues", []),
        recommendations=narrative.get("recommendations", []),
        bright_spots=narrative.get("bright_spots", []),
        competitor_watch=narrative.get("competitor_watch", ""),
        topics=topics,
        sentiment=sentiment,
        generated_at=datetime.utcnow(),
    )

    total_time = time.perf_counter() - t_start
    logger.info(f"Pipeline complete in {total_time:.1f}s — health: {report.health_score}/100")
    return report