from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Mention:
    text: str
    source: str
    date: datetime
    url: str
    brand: str
    score: int = 0
    text_clean: str = ""
    sentiment: str = "neutral"
    sentiment_confidence: float = 0.5
    topic_id: int = -1
    topic_label: str = "Other"


@dataclass
class TopicSummary:
    topic_id: int
    label: str
    count: int
    pct: float
    top_words: list[str] = field(default_factory=list)


@dataclass
class SentimentSummary:
    positive_pct: float
    negative_pct: float
    neutral_pct: float
    health_score: float
    dominant: str
    total: int


@dataclass
class BrandReport:
    brand: str
    total_mentions: int
    health_score: float
    health_label: str
    week_verdict: str
    executive_summary: str
    key_issues: list[dict]
    recommendations: list[dict]
    bright_spots: list[dict]
    competitor_watch: str
    topics: list[TopicSummary]
    sentiment: SentimentSummary
    generated_at: datetime = field(default_factory=datetime.utcnow)
