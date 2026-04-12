from __future__ import annotations

import json
import os
import re
from typing import Any

import pandas as pd
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from brandpulse.models import SentimentSummary, TopicSummary

# Read keys directly from environment — no dotenv dependency
_GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "gsk_YOUR_NEW_KEY_HERE")

_ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
_LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")
_GROQ_MODEL = "llama-3.1-8b-instant"
_CLAUDE_MODEL = "claude-sonnet-4-20250514"
_MAX_TOKENS = 1024


def _build_prompt(
    brand: str,
    df: pd.DataFrame,
    topics: list[TopicSummary],
    sentiment: SentimentSummary,
) -> str:
    top_topics = "\n".join(
        f"  - {t.label} ({t.count} mentions, {t.pct}%)" for t in topics[:6]
    ) or "  Insufficient data for topic clustering"

    top_posts = df.nlargest(3, "score")[["text", "sentiment"]].values.tolist()
    top_posts_str = "\n".join(
        f"  [{p[1]}] {str(p[0])[:160]}" for p in top_posts
    )

    return f"""Brand intelligence data for analysis:

BRAND: {brand}
TOTAL MENTIONS: {sentiment.total} (last 30 days)
HEALTH SCORE: {sentiment.health_score}/100

SENTIMENT:
  Positive: {sentiment.positive_pct}%
  Negative: {sentiment.negative_pct}%
  Neutral: {sentiment.neutral_pct}%

TOP DISCUSSION TOPICS:
{top_topics}

HIGHEST-ENGAGEMENT POSTS:
{top_posts_str}

Return ONLY a valid JSON object with this exact structure, no other text:
{{
  "week_verdict": "one sharp sentence verdict",
  "health_label": "Thriving|Stable|Under Pressure|Crisis",
  "executive_summary": "3-4 sentences on what happened and overall trend",
  "key_issues": [
    {{"issue": "title", "detail": "1-2 sentences", "urgency": "High|Medium|Low"}}
  ],
  "bright_spots": [
    {{"point": "what is working", "detail": "evidence"}}
  ],
  "recommendations": [
    {{"action": "specific action", "rationale": "why", "timeline": "Immediate|This week|This month"}}
  ],
  "competitor_watch": "any competitor signals or No competitor signals detected"
}}"""


def _parse_llm_response(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
def _call_groq(prompt: str) -> str:
    from groq import Groq
    key = os.environ.get("GROQ_API_KEY", _GROQ_API_KEY)
    if not key:
        raise ValueError("GROQ_API_KEY not set")
    logger.info(f"Calling Groq with key ending: ...{key[-6:]}")
    client = Groq(api_key=key)
    response = client.chat.completions.create(
        model=_GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior brand analyst. Analyze brand intelligence data "
                    "and return only valid JSON. Be specific and data-driven, not generic."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=_MAX_TOKENS,
        temperature=0.3,
    )
    return response.choices[0].message.content


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=4))
def _call_claude(prompt: str) -> str:
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY", _ANTHROPIC_API_KEY)
    if not key:
        raise ValueError("ANTHROPIC_API_KEY not set")
    client = anthropic.Anthropic(api_key=key)
    message = client.messages.create(
        model=_CLAUDE_MODEL,
        max_tokens=_MAX_TOKENS,
        system=(
            "You are a senior brand analyst. Analyze brand intelligence data "
            "and return only valid JSON. Be specific and data-driven, not generic."
        ),
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def _fallback_report(
    brand: str,
    sentiment: SentimentSummary,
    topics: list[TopicSummary],
) -> dict[str, Any]:
    label = (
        "Thriving" if sentiment.health_score >= 70
        else "Stable" if sentiment.health_score >= 50
        else "Under Pressure" if sentiment.health_score >= 30
        else "Crisis"
    )
    top_topic = topics[0].label if topics else "general sentiment"
    return {
        "week_verdict": f"{brand} health score: {sentiment.health_score}/100 — {label}",
        "health_label": label,
        "executive_summary": (
            f"Analysis of {sentiment.total} mentions shows {sentiment.positive_pct}% positive "
            f"and {sentiment.negative_pct}% negative sentiment. "
            f"The dominant conversation cluster is '{top_topic}'. "
            f"Add GROQ_API_KEY to enable AI narrative."
        ),
        "key_issues": [
            {
                "issue": "LLM narrative unavailable",
                "detail": "Set GROQ_API_KEY environment variable before running.",
                "urgency": "Low",
            }
        ],
        "bright_spots": [
            {"point": "ML pipeline succeeded", "detail": "Topic and sentiment layers ran successfully."}
        ],
        "recommendations": [
            {
                "action": "Configure GROQ_API_KEY",
                "rationale": "Enables AI-generated narrative and recommendations",
                "timeline": "Immediate",
            }
        ],
        "competitor_watch": "No competitor signals detected.",
    }


def generate_report(
    brand: str,
    df: pd.DataFrame,
    topics: list[TopicSummary],
    sentiment: SentimentSummary,
) -> dict[str, Any]:
    groq_key = os.environ.get("GROQ_API_KEY", _GROQ_API_KEY)
    claude_key = os.environ.get("ANTHROPIC_API_KEY", _ANTHROPIC_API_KEY)
    provider = os.environ.get("LLM_PROVIDER", _LLM_PROVIDER)

    logger.info(f"LLM report: provider={provider}, groq_key_present={bool(groq_key)}, claude_key_present={bool(claude_key)}")

    prompt = _build_prompt(brand, df, topics, sentiment)
    raw_text = None

    if provider == "groq" and groq_key:
        try:
            raw_text = _call_groq(prompt)
            logger.info("Groq call succeeded")
        except Exception as exc:
            logger.warning(f"Groq failed: {exc}")

    if raw_text is None and claude_key:
        try:
            raw_text = _call_claude(prompt)
            logger.info("Claude call succeeded")
        except Exception as exc:
            logger.warning(f"Claude failed: {exc}")

    if raw_text is None:
        logger.warning("No LLM available — using fallback")
        return _fallback_report(brand, sentiment, topics)

    try:
        return _parse_llm_response(raw_text)
    except json.JSONDecodeError as exc:
        logger.error(f"JSON parse error: {exc}. Raw: {raw_text[:200]}")
        return _fallback_report(brand, sentiment, topics)
