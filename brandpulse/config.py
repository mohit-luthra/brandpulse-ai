import os
from pathlib import Path
from dotenv import load_dotenv

# Find .env file relative to this file's location — works regardless of
# which directory the app is launched from
_here = Path(__file__).parent.parent
_env_path = _here / ".env"
load_dotenv(dotenv_path=_env_path, override=True)


def _optional(key: str, default: str = "") -> str:
    return os.getenv(key, default)


NEWS_API_KEY = _optional("NEWS_API_KEY")

ANTHROPIC_API_KEY = _optional("ANTHROPIC_API_KEY")
GROQ_API_KEY = _optional("GROQ_API_KEY")
LLM_PROVIDER = _optional("LLM_PROVIDER", "groq")

NEWS_ARTICLE_LIMIT = int(_optional("NEWS_ARTICLE_LIMIT", "100"))
CACHE_TTL_SECONDS = int(_optional("CACHE_TTL_SECONDS", "1800"))

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
SENTIMENT_MODEL_PATH = str(_here / "brandpulse" / "models" / "sentiment")
SENTIMENT_LABELS = ["positive", "negative", "neutral"]

BERTOPIC_MIN_TOPIC_SIZE = 5
BERTOPIC_NR_TOPICS = "auto"

GROQ_MODEL = "llama3-8b-8192"
CLAUDE_MODEL = "claude-sonnet-4-20250514"
LLM_MAX_TOKENS = 1024

DATA_DIR = str(_here / "data" / "raw")
