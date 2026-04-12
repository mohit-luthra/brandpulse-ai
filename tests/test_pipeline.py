from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from brandpulse.models import BrandReport, SentimentSummary, TopicSummary


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "source": ["reddit_post"] * 20 + ["news_times"] * 10,
        "text": [
            "Zomato delivery was absolutely terrible, waited 90 minutes",
            "Love the Zomato Gold subscription, totally worth it",
            "Zomato app keeps crashing on my phone, very frustrating",
            "Ordered from Zomato, food arrived cold and spilled",
            "Zomato customer support actually helped me out today",
            "Zomato prices have gone up significantly this month",
            "The new Zomato Pro membership is a great deal",
            "Zomato cancels my order every single time, pathetic",
            "Best food delivery app in India, Zomato never disappoints",
            "Zomato raised another funding round, interesting news",
            "Why does Zomato take so long compared to Swiggy",
            "Zomato delivery partner was super professional today",
            "Zomato dark kitchen concept is a game changer",
            "Tried Zomato for first time, decent experience overall",
            "Zomato blocked my account without explanation",
            "Zomato stock is performing well in current market",
            "Restaurant partner says Zomato takes too much commission",
            "Zomato blinkit acquisition makes strategic sense",
            "Never ordering from Zomato again after this experience",
            "Zomato loyalty program rewards are actually useful",
        ] + ["Zomato reports strong quarterly revenue growth"] * 10,
        "date": pd.to_datetime(["2024-03-01"] * 30),
        "url": ["https://example.com"] * 30,
        "score": list(range(30)),
        "brand": ["Zomato"] * 30,
    })


@pytest.fixture
def sample_sentiment_summary() -> SentimentSummary:
    return SentimentSummary(
        positive_pct=45.0,
        negative_pct=35.0,
        neutral_pct=20.0,
        health_score=57.5,
        dominant="positive",
        total=30,
    )


@pytest.fixture
def sample_topics() -> list[TopicSummary]:
    return [
        TopicSummary(topic_id=0, label="delivery / late / wait", count=12, pct=40.0, top_words=["delivery", "late", "wait", "time"]),
        TopicSummary(topic_id=1, label="subscription / gold / pro", count=8, pct=26.7, top_words=["subscription", "gold", "pro", "worth"]),
        TopicSummary(topic_id=2, label="app / crash / phone", count=5, pct=16.7, top_words=["app", "crash", "phone", "bug"]),
    ]


# ── Layer 1: Scraper ──────────────────────────────────────────────────────────

class TestScraper:
    def test_clean_text_removes_urls(self):
        from brandpulse.pipeline.scraper import _clean_text
        result = _clean_text("Check https://example.com for details")
        assert "http" not in result
        assert "Check" in result

    def test_clean_text_removes_reddit_markup(self):
        from brandpulse.pipeline.scraper import _clean_text
        result = _clean_text("**Bold text** and _italic_ and `code`")
        assert "**" not in result
        assert "_" not in result

    def test_clean_text_handles_none(self):
        from brandpulse.pipeline.scraper import _clean_text
        assert _clean_text(None) == ""
        assert _clean_text("") == ""
        assert _clean_text("   ") == ""

    def test_is_usable_rejects_short(self):
        from brandpulse.pipeline.scraper import _is_usable
        assert not _is_usable("Short")
        assert not _is_usable("")
        assert _is_usable("This is a longer text that should be usable for analysis purposes")

    def test_scrape_returns_empty_df_without_credentials(self):
        from brandpulse.pipeline.scraper import scrape
        with patch("brandpulse.pipeline.scraper.REDDIT_CLIENT_ID", ""):
            with patch("brandpulse.pipeline.scraper.NEWS_API_KEY", ""):
                df = scrape("TestBrand", save=False)
        assert isinstance(df, pd.DataFrame)

    def test_scrape_deduplicates(self):
        from brandpulse.pipeline.scraper import scrape

        mock_records = [
            {"source": "reddit_post", "text": "Duplicate text about brand", "date": datetime.utcnow(),
             "url": "https://a.com", "score": 1, "brand": "TestBrand"},
            {"source": "reddit_post", "text": "Duplicate text about brand", "date": datetime.utcnow(),
             "url": "https://b.com", "score": 2, "brand": "TestBrand"},
        ]

        with patch("brandpulse.pipeline.scraper._fetch_reddit", return_value=mock_records):
            with patch("brandpulse.pipeline.scraper._fetch_news", return_value=[]):
                df = scrape("TestBrand", save=False)

        assert len(df) == 1


# ── Layer 2: Topics ──────────────────────────────────────────────────────────

class TestTopics:
    def test_topic_modeling_returns_df_and_summaries(self, sample_df):
        embeddings = np.random.rand(len(sample_df), 384).astype(np.float32)

        with patch("brandpulse.pipeline.topics._load_bertopic") as mock_bt:
            mock_model = MagicMock()
            mock_model.fit_transform.return_value = (
                [0, 1, 0, -1, 1, 0, 1, 0, -1, 0, 1, 0, 1, -1, 0, 1, 0, 1, 0, 1] + [-1] * 10,
                [0.9] * 30,
            )
            mock_model.get_topic_info.return_value = pd.DataFrame({
                "Topic": [0, 1],
                "Count": [10, 8],
                "Name": ["topic_0", "topic_1"],
            })
            mock_model.get_topic.side_effect = lambda tid: [("delivery", 0.9), ("late", 0.8), ("wait", 0.7), ("food", 0.6)]
            mock_bt.return_value = mock_model

            df_out, summaries = __import__("brandpulse.pipeline.topics", fromlist=["run_topic_modeling"]).run_topic_modeling(sample_df, embeddings)

        assert "topic_id" in df_out.columns
        assert "topic_label" in df_out.columns
        assert isinstance(summaries, list)

    def test_topic_modeling_handles_small_data(self):
        from brandpulse.pipeline.topics import run_topic_modeling
        tiny_df = pd.DataFrame({"text": ["hello", "world", "foo"]})
        embeddings = np.random.rand(3, 384)
        df_out, summaries = run_topic_modeling(tiny_df, embeddings)
        assert "topic_id" in df_out.columns
        assert summaries == []


# ── Layer 3: Sentiment ────────────────────────────────────────────────────────

class TestSentiment:
    def test_compute_sentiment_summary_correct_math(self):
        from brandpulse.pipeline.sentiment import compute_sentiment_summary
        df = pd.DataFrame({
            "sentiment": ["positive"] * 6 + ["negative"] * 2 + ["neutral"] * 2
        })
        summary = compute_sentiment_summary(df)
        assert summary.positive_pct == 60.0
        assert summary.negative_pct == 20.0
        assert summary.neutral_pct == 20.0
        assert summary.total == 10
        assert summary.dominant == "positive"
        assert 0 <= summary.health_score <= 100

    def test_health_score_range(self):
        from brandpulse.pipeline.sentiment import compute_sentiment_summary
        all_positive = pd.DataFrame({"sentiment": ["positive"] * 10})
        all_negative = pd.DataFrame({"sentiment": ["negative"] * 10})
        assert compute_sentiment_summary(all_positive).health_score == 100.0
        assert compute_sentiment_summary(all_negative).health_score == 0.0

    def test_sentiment_handles_empty(self):
        from brandpulse.pipeline.sentiment import compute_sentiment_summary
        df = pd.DataFrame({"sentiment": []})
        summary = compute_sentiment_summary(df)
        assert summary.health_score == 0.0

    def test_run_sentiment_adds_columns(self, sample_df):
        from brandpulse.pipeline.sentiment import run_sentiment

        with patch("brandpulse.pipeline.sentiment._load_pipeline") as mock_load:
            mock_clf = MagicMock()
            mock_clf.side_effect = lambda text, **kwargs: [[{"label": "POSITIVE", "score": 0.85}, {"label": "NEGATIVE", "score": 0.15}]]
            mock_load.return_value = (mock_clf, "pretrained")

            df_out = run_sentiment(sample_df)

        assert "sentiment" in df_out.columns
        assert "sentiment_confidence" in df_out.columns
        assert df_out["sentiment"].isin(["positive", "negative", "neutral"]).all()
        assert df_out["sentiment_confidence"].between(0, 1).all()


# ── Layer 4: LLM ─────────────────────────────────────────────────────────────

class TestLLM:
    def test_parse_valid_json(self):
        from brandpulse.pipeline.llm import _parse_llm_response
        valid = '{"week_verdict": "Test", "health_label": "Stable", "executive_summary": "Summary.", "key_issues": [], "bright_spots": [], "recommendations": [], "competitor_watch": "None"}'
        result = _parse_llm_response(valid)
        assert result["week_verdict"] == "Test"

    def test_parse_strips_markdown_fences(self):
        from brandpulse.pipeline.llm import _parse_llm_response
        fenced = '```json\n{"week_verdict": "Test", "health_label": "Stable", "executive_summary": "S", "key_issues": [], "bright_spots": [], "recommendations": [], "competitor_watch": "N"}\n```'
        result = _parse_llm_response(fenced)
        assert result["week_verdict"] == "Test"

    def test_fallback_report_always_valid(self, sample_sentiment_summary, sample_topics):
        from brandpulse.pipeline.llm import _fallback_report
        report = _fallback_report("TestBrand", sample_sentiment_summary, sample_topics)
        required = ["week_verdict", "health_label", "executive_summary", "key_issues", "recommendations", "bright_spots", "competitor_watch"]
        for key in required:
            assert key in report, f"Missing key: {key}"

    def test_generate_report_uses_fallback_without_keys(self, sample_df, sample_topics, sample_sentiment_summary):
        from brandpulse.pipeline.llm import generate_report
        with patch("brandpulse.pipeline.llm.GROQ_API_KEY", ""):
            with patch("brandpulse.pipeline.llm.ANTHROPIC_API_KEY", ""):
                result = generate_report("TestBrand", sample_df, sample_topics, sample_sentiment_summary)
        assert "week_verdict" in result
        assert "health_label" in result


# ── Models ───────────────────────────────────────────────────────────────────

class TestModels:
    def test_brand_report_instantiation(self, sample_sentiment_summary, sample_topics):
        report = BrandReport(
            brand="TestBrand",
            total_mentions=100,
            health_score=65.0,
            health_label="Stable",
            week_verdict="Stable week overall",
            executive_summary="Brand is holding steady.",
            key_issues=[{"issue": "Delivery", "detail": "Slow", "urgency": "High"}],
            recommendations=[{"action": "Fix delivery", "rationale": "Top complaint", "timeline": "Immediate"}],
            bright_spots=[{"point": "Support", "detail": "Improving"}],
            competitor_watch="No signals.",
            topics=sample_topics,
            sentiment=sample_sentiment_summary,
        )
        assert report.brand == "TestBrand"
        assert report.health_score == 65.0
        assert len(report.key_issues) == 1


# ── API ───────────────────────────────────────────────────────────────────────

class TestAPI:
    def test_health_endpoint(self):
        from fastapi.testclient import TestClient
        from brandpulse.api.server import app
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_analyze_validates_empty_brand(self):
        from fastapi.testclient import TestClient
        from brandpulse.api.server import app
        client = TestClient(app)
        response = client.post("/analyze", json={"brand": ""})
        assert response.status_code == 422

    def test_analyze_returns_cached_result(self):
        from fastapi.testclient import TestClient
        from brandpulse.api import app
        from brandpulse.api.server import _cache, _serialize
        from brandpulse.models import BrandReport

        mock_report = BrandReport(
            brand="Testco",
            total_mentions=50,
            health_score=60.0,
            health_label="Stable",
            week_verdict="Steady week",
            executive_summary="Brand is stable.",
            key_issues=[],
            recommendations=[],
            bright_spots=[],
            competitor_watch="None",
            topics=[],
            sentiment=SentimentSummary(50, 30, 20, 60.0, "positive", 50),
        )

        import time
        _cache["testco"] = (mock_report, time.time())

        client = TestClient(app)
        response = client.post("/analyze", json={"brand": "testco"})
        assert response.status_code == 200
        assert response.json()["cached"] is True
