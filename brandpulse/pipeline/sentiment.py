from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from loguru import logger

from brandpulse.config import SENTIMENT_LABELS
from brandpulse.models import SentimentSummary

SentimentLabel = Literal["positive", "negative", "neutral"]

_MODEL_PATH = str(Path(__file__).parent.parent / "models" / "sentiment")


@lru_cache(maxsize=1)
def _load_model_and_tokenizer():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch

    model_path = Path(_MODEL_PATH)
    has_config = (model_path / "config.json").exists()

    if model_path.exists() and has_config:
        logger.info(f"Loading fine-tuned model from {_MODEL_PATH}")
        tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(_MODEL_PATH)
        model.eval()
        return tokenizer, model, "finetuned"

    logger.info("Fine-tuned model not found — using pretrained distilbert")
    from transformers import pipeline as hf_pipeline
    clf = hf_pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        return_all_scores=True,
        device=-1,
    )
    return None, clf, "pretrained"


def _predict_single(text: str) -> tuple[str, float]:
    import torch

    tokenizer, model, model_type = _load_model_and_tokenizer()

    try:
        if model_type == "finetuned":
            # Manually tokenize and strip token_type_ids
            inputs = tokenizer(
                text[:512],
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128,
            )
            # DistilBERT does not accept token_type_ids — remove if present
            inputs.pop("token_type_ids", None)

            with torch.no_grad():
                outputs = model(**inputs)

            probs = torch.softmax(outputs.logits, dim=-1)[0].tolist()
            id2label = model.config.id2label
            scores = [(id2label[i], p) for i, p in enumerate(probs)]
            best_label, best_score = max(scores, key=lambda x: x[1])
            return best_label.lower(), round(best_score, 4)

        else:
            # Pretrained pipeline path
            results = model(text[:512])[0]
            if isinstance(results, list):
                best = max(results, key=lambda x: x["score"])
            else:
                best = results
            label = best["label"].lower()
            if label == "positive":
                return "positive", round(best["score"], 4)
            if label == "negative":
                return "negative", round(best["score"], 4)
            return "neutral", round(best["score"], 4)

    except Exception as exc:
        logger.debug(f"Sentiment prediction error: {exc}")
        return "neutral", 0.5


def run_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"Running sentiment on {len(df)} records")

    sentiments, confidences = [], []
    for text in df["text"].tolist():
        label, conf = _predict_single(text)
        sentiments.append(label)
        confidences.append(conf)

    df = df.copy()
    df["sentiment"] = sentiments
    df["sentiment_confidence"] = confidences

    dist = df["sentiment"].value_counts().to_dict()
    logger.info(f"Sentiment distribution: {dist}")
    return df


def compute_sentiment_summary(df: pd.DataFrame) -> SentimentSummary:
    total = max(len(df), 1)

    pos = int((df["sentiment"] == "positive").sum())
    neg = int((df["sentiment"] == "negative").sum())
    neu = int((df["sentiment"] == "neutral").sum())

    pos_pct = round(pos / total * 100, 1)
    neg_pct = round(neg / total * 100, 1)
    neu_pct = round(neu / total * 100, 1)

    health_score = round(pos_pct * 1.0 + neu_pct * 0.5, 1)
    health_score = min(max(health_score, 0), 100)

    dominant = max(
        [("positive", pos_pct), ("negative", neg_pct), ("neutral", neu_pct)],
        key=lambda x: x[1],
    )[0]

    return SentimentSummary(
        positive_pct=pos_pct,
        negative_pct=neg_pct,
        neutral_pct=neu_pct,
        health_score=health_score,
        dominant=dominant,
        total=total,
    )