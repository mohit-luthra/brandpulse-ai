# BrandPulse AI

> Real-time brand intelligence engine — topic modeling, transformer sentiment analysis, Google Trends tracking, and LLM narrative generation in under 3 minutes.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## Overview

BrandPulse AI is an end-to-end ML system that aggregates brand mentions from multiple real-time sources, applies unsupervised topic discovery and transformer-based sentiment classification, and synthesizes findings into a structured brand health report via LLM.

Built as a portfolio project demonstrating production ML engineering — data pipelines, unsupervised learning (BERTopic), transformer fine-tuning (DistilBERT), LLM integration (Groq), and full-stack deployment (Streamlit + FastAPI + Hugging Face Spaces).

---

## System Architecture

```
Input: Brand Name
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│  Layer 1 — Data Pipeline                                │
│  NewsAPI (30,000+ sources) + HackerNews + Google Trends │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  Layer 2 — BERTopic (Unsupervised)                      │
│  all-MiniLM-L6-v2 → UMAP → HDBSCAN → LLM topic labels  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  Layer 3 — Sentiment Classification                     │
│  Fine-tuned DistilBERT · Weighted F1: 0.737             │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│  Layer 4 — LLM Narrative (Groq / Llama 3.1 8B)         │
│  Health score · Issues · Recommendations · Briefing     │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
              Streamlit Dashboard
```

---

## Project Structure

```
brandpulse/
├── brandpulse/
│   ├── pipeline/
│   │   ├── scraper.py          # NewsAPI + HackerNews + Google Trends
│   │   ├── topics.py           # BERTopic + LLM topic labeling
│   │   ├── sentiment.py        # Fine-tuned DistilBERT inference
│   │   ├── llm.py              # Groq narrative generation
│   │   ├── runner.py           # Pipeline orchestrator
│   │   └── bp_wordcloud.py     # SVG word cloud generator
│   ├── api/
│   │   └── server.py           # FastAPI backend with in-memory caching
│   ├── models/
│   │   └── sentiment/          # Fine-tuned model weights (not tracked in git)
│   ├── config.py
│   └── models.py               # Typed dataclasses
├── frontend/
│   └── app.py                  # Streamlit UI
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_topic_modeling.ipynb
│   └── 03_sentiment_finetuning.ipynb
└── tests/
    └── test_pipeline.py
```

---

## Tech Stack

| Layer | Technology | Detail |
|---|---|---|
| Data collection | NewsAPI, HackerNews Algolia API, pytrends | 30-day rolling window |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | 384-dim vectors |
| Topic modeling | BERTopic + UMAP + HDBSCAN | Zero predefined labels |
| Topic labeling | Groq / Llama 3.1 8B | LLM reads cluster content |
| Sentiment model | DistilBERT fine-tuned on `tweet_eval` | Weighted F1: 0.737 |
| LLM narrative | Groq API — Llama 3.1 8B Instant | Health report + briefing |
| Backend | FastAPI | 30-min in-memory cache |
| Frontend | Streamlit + custom CSS | Zero default Streamlit UI |
| Deployment | Hugging Face Spaces | CPU Basic, free tier |

---

## ML Details

### Sentiment Model
- Base: `distilbert-base-uncased`
- Fine-tuned on: `cardiffnlp/tweet_eval` (sentiment subset)
- Weighted F1: **0.737** on held-out test set
- Improvement over zero-shot baseline: ~0.08–0.11 F1 points
- Falls back to `distilbert-base-uncased-finetuned-sst-2-english` if weights not present

### Topic Modeling
- Embeddings: `all-MiniLM-L6-v2` (sentence-transformers)
- Dimensionality reduction: UMAP (`n_components=5`, `n_neighbors=15`)
- Clustering: HDBSCAN (`min_cluster_size=5`)
- Label generation: LLM reads top cluster terms → produces journalist-quality labels (e.g. `"founder arrest fraud"` vs c-TF-IDF noise)
- Minimum corpus: 50 documents for reliable clustering

### Design Decisions

**Why not Reddit?** Reddit's API restricts free access to 500 reads/month — insufficient for real-time use. HackerNews provides longer-form discussion that produces better BERTopic clusters.

**Why Groq over OpenAI?** Groq's free tier requires no credit card. Llama 3.1 8B Instant is fast enough for real-time inference and produces quality brand analysis at zero cost.

**Why fine-tune vs zero-shot?** Zero-shot sentiment on news/social text scores F1 ~0.62–0.65. Fine-tuning on `tweet_eval` (short, informal text — same distribution as scraped data) improves this to 0.737.

**Why LLM topic labels?** c-TF-IDF surfaces statistically distinctive tokens, which are often the brand name or stopwords. Passing cluster content to an LLM produces semantically meaningful labels.

---

## Local Setup

**Requirements:** Python 3.10+

```bash
git clone https://github.com/mohit-luthra/brandpulse-ai
cd brandpulse-ai
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

**Environment Variables**

Create a `.env` file in the project root:

```
NEWS_API_KEY=your_newsapi_key
GROQ_API_KEY=your_groq_key
LLM_PROVIDER=groq
NEWS_ARTICLE_LIMIT=100
CACHE_TTL_SECONDS=1800
```

Both keys are free with no credit card required:
- NewsAPI: [newsapi.org](https://newsapi.org) — 100 requests/day
- Groq: [console.groq.com](https://console.groq.com) — generous free tier

**Run**

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501`

---

## Fine-tuning the Sentiment Model (Optional)

The app uses the pretrained DistilBERT fallback if fine-tuned weights are absent. To train:

1. Open `notebooks/03_sentiment_finetuning.ipynb` in Google Colab
2. Select Runtime → T4 GPU
3. Run all cells (~20 minutes)
4. Download `sentiment_model_final/` and place at `brandpulse/models/sentiment/`

The pipeline auto-detects the fine-tuned model on next run.

---

## API

FastAPI backend runs independently:

```bash
uvicorn brandpulse.api.server:app --reload --port 8000
```

Swagger docs at `http://localhost:8000/docs`

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"brand": "Zomato"}'
```

Results cached for 30 minutes per brand.

---

## Tests

```bash
pytest tests/ -v
```

---

## Limitations

- NewsAPI free tier: 100 requests/day, articles from last 30 days only
- Google Trends returns relative interest (0–100 index), not absolute volumes
- HackerNews skews toward tech brands — consumer brands may have fewer mentions
- BERTopic requires minimum ~50 documents for reliable clustering
- First analysis: 2–4 minutes. Cached results: instant

---

## License

MIT — see [LICENSE](LICENSE)

---

*Built by [Mohit Luthra](https://github.com/mohit-luthra)*
