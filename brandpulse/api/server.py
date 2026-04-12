from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field, field_validator

from brandpulse.models import BrandReport
from brandpulse.pipeline import PipelineError, run

app = FastAPI(
    title="BrandPulse AI",
    description="Real-time brand intelligence: ML topic modeling + sentiment + LLM narrative",
    version="1.0.0",
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_cache: dict[str, tuple[BrandReport, float]] = {}
_in_progress: set[str] = set()

from brandpulse.config import CACHE_TTL_SECONDS


class AnalyzeRequest(BaseModel):
    brand: str = Field(..., min_length=1, max_length=100)

    @field_validator("brand")
    @classmethod
    def sanitize(cls, v: str) -> str:
        return v.strip()


class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/analyze")
async def analyze(req: AnalyzeRequest) -> JSONResponse:
    brand_key = req.brand.lower()

    cached, ts = _cache.get(brand_key, (None, 0.0))
    if cached and (time.time() - ts) < CACHE_TTL_SECONDS:
        logger.info(f"Cache hit: '{req.brand}'")
        return JSONResponse({"cached": True, "data": _serialize(cached)})

    if brand_key in _in_progress:
        raise HTTPException(
            status_code=429,
            detail="Analysis already in progress for this brand. Please wait.",
        )

    _in_progress.add(brand_key)
    try:
        report: BrandReport = await asyncio.get_event_loop().run_in_executor(
            None, run, req.brand
        )
    except PipelineError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception(f"Unexpected error for '{req.brand}': {exc}")
        raise HTTPException(status_code=500, detail="Internal pipeline error.")
    finally:
        _in_progress.discard(brand_key)

    _cache[brand_key] = (report, time.time())
    return JSONResponse({"cached": False, "data": _serialize(report)})


@app.get("/analyze/{brand}")
async def analyze_get(brand: str) -> JSONResponse:
    return await analyze(AnalyzeRequest(brand=brand))


def _serialize(report: BrandReport) -> dict[str, Any]:
    return {
        "brand": report.brand,
        "generated_at": report.generated_at.isoformat(),
        "total_mentions": report.total_mentions,
        "health_score": report.health_score,
        "health_label": report.health_label,
        "week_verdict": report.week_verdict,
        "executive_summary": report.executive_summary,
        "key_issues": report.key_issues,
        "recommendations": report.recommendations,
        "bright_spots": report.bright_spots,
        "competitor_watch": report.competitor_watch,
        "topics": [
            {
                "label": t.label,
                "count": t.count,
                "pct": t.pct,
                "top_words": t.top_words,
            }
            for t in report.topics
        ],
        "sentiment": {
            "positive_pct": report.sentiment.positive_pct,
            "negative_pct": report.sentiment.negative_pct,
            "neutral_pct": report.sentiment.neutral_pct,
            "health_score": report.sentiment.health_score,
            "dominant": report.sentiment.dominant,
            "total": report.sentiment.total,
        },
    }
