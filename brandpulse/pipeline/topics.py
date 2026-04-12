from __future__ import annotations

import os
import json
import re
import numpy as np
import pandas as pd
from loguru import logger

from brandpulse.config import (
    EMBEDDING_MODEL,
    BERTOPIC_MIN_TOPIC_SIZE,
    BERTOPIC_NR_TOPICS,
)
from brandpulse.models import TopicSummary

_BASIC_NOISE = {
    "the","and","to","in","of","a","an","is","it","for","on","with","this",
    "that","was","are","be","have","has","had","not","but","from","at","by",
    "they","we","you","i","my","your","their","its","also","just","more","so",
    "than","as","if","about","up","out","what","which","who","when","how",
    "all","been","were","he","she","his","her","our","will","would","could",
    "should","do","did","does","get","got","can","may","might","one","two",
    "per","week","search","interest","100","000","via","during","while",
    "said","says","say","over","after","before","into","then","now","here",
    "there","where","us","them","these","those","such","very","much","many",
    "some","any","other","still","well","back","even","most","only","first",
    "last","since","way","time","year","day","today",
}


def _llm_label_topics(
    brand: str,
    topic_words_map: dict[int, list[str]],
    topic_docs_map: dict[int, list[str]],
    groq_key: str,
) -> dict[int, str]:
    """
    Send all topics to Groq in one call.
    Returns a dict mapping topic_id -> intelligent label.
    """
    from groq import Groq

    topics_payload = []
    for tid, words in topic_words_map.items():
        sample_docs = topic_docs_map.get(tid, [])[:4]
        topics_payload.append({
            "id": tid,
            "words": words[:12],
            "sample_posts": [d[:180] for d in sample_docs],
        })

    prompt = f"""You are a brand intelligence analyst. A topic model has clustered social media and news mentions of the brand "{brand}" into topics.

For each topic below, I give you the top words and sample posts. Your job is to write a sharp, intelligent 2-4 word label that captures the REAL story — what is actually happening with the brand in that cluster.

Rules:
- Focus on what the conversation is actually about — sentiment, events, crises, features
- Use impactful, specific words — "fraud arrest case" not "negative discussion"
- Never use the brand name in the label
- Never use generic words like "issue", "topic", "discussion", "sentiment"
- Think like a journalist writing a headline

Topics to label:
{json.dumps(topics_payload, indent=2)}

Respond with ONLY a JSON object mapping topic id (as string) to label. Example:
{{"0": "founder arrest fraud", "1": "delivery speed complaints", "2": "pricing surge backlash"}}"""

    try:
        client = Groq(api_key=groq_key)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a brand analyst. Return only valid JSON, no other text."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=300,
            temperature=0.2,
        )
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        parsed = json.loads(raw)
        return {int(k): v for k, v in parsed.items()}
    except Exception as exc:
        logger.warning(f"LLM topic labeling failed: {exc}")
        return {}


def _fallback_label(words: list[str], brand: str) -> str:
    brand_tokens = set(brand.lower().split())
    clean = [
        w for w in words
        if w.lower() not in _BASIC_NOISE
        and w.lower() not in brand_tokens
        and len(w) > 3
    ][:3]
    return " · ".join(clean) if clean else "general discussion"


def _load_bertopic():
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
        low_memory=True,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=BERTOPIC_MIN_TOPIC_SIZE,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer = CountVectorizer(
        stop_words=list(_BASIC_NOISE),
        min_df=2,
        ngram_range=(1, 2),
    )
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        ctfidf_model=ctfidf,
        nr_topics=BERTOPIC_NR_TOPICS,
        top_n_words=20,
        verbose=False,
    )


def embed_texts(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    logger.info(f"Embedding {len(texts)} texts with {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return embeddings


def run_topic_modeling(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    brand: str = "",
) -> tuple[pd.DataFrame, list[TopicSummary]]:

    if len(df) < 10:
        logger.warning("Not enough data for topic modeling.")
        df["topic_id"] = -1
        df["topic_label"] = "Insufficient data"
        return df, []

    texts = df["text"].tolist()
    logger.info("Fitting BERTopic...")

    topic_model = _load_bertopic()

    try:
        topics, _ = topic_model.fit_transform(texts, embeddings)
    except Exception as exc:
        logger.error(f"BERTopic failed: {exc}")
        df["topic_id"] = -1
        df["topic_label"] = "Modeling failed"
        return df, []

    df = df.copy()
    df["topic_id"] = topics

    topic_info = topic_model.get_topic_info()
    topic_info = topic_info[topic_info["Topic"] != -1]

    # Build word and doc maps for all topics
    topic_words_map: dict[int, list[str]] = {}
    topic_docs_map: dict[int, list[str]] = {}
    brand_tokens = set(brand.lower().split())

    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        words_raw = topic_model.get_topic(tid) or []
        clean_words = [
            w for w, _ in words_raw
            if w.lower() not in _BASIC_NOISE
            and w.lower() not in brand_tokens
            and len(w) > 3
        ]
        topic_words_map[tid] = clean_words
        topic_docs_map[tid] = df[df["topic_id"] == tid]["text"].tolist()

    # Try LLM labeling first
    groq_key = os.environ.get("GROQ_API_KEY", "")
    llm_labels: dict[int, str] = {}

    if groq_key and topic_words_map:
        logger.info(f"LLM labeling {len(topic_words_map)} topics via Groq...")
        llm_labels = _llm_label_topics(brand, topic_words_map, topic_docs_map, groq_key)
        logger.info(f"LLM labeled {len(llm_labels)} topics successfully")

    # Build summaries using LLM labels where available, fallback otherwise
    label_map: dict[int, str] = {}
    summaries: list[TopicSummary] = []
    total = len(df[df["topic_id"] != -1])

    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        words = topic_words_map.get(tid, [])

        if tid in llm_labels and llm_labels[tid].strip():
            label = llm_labels[tid].strip()
        else:
            label = _fallback_label(words, brand)

        label_map[tid] = label
        count = int((df["topic_id"] == tid).sum())
        pct = round(count / max(total, 1) * 100, 1)

        summaries.append(TopicSummary(
            topic_id=tid,
            label=label,
            count=count,
            pct=pct,
            top_words=words[:4],
        ))

    summaries.sort(key=lambda x: x.count, reverse=True)
    df["topic_label"] = df["topic_id"].map(label_map).fillna("general discussion")

    logger.info(f"Topics discovered: {len(summaries)}")
    for s in summaries[:6]:
        logger.info(f"  [{s.count:3d}] {s.label}")

    return df, summaries