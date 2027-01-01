"""Central configuration for the dubdub AI News Crossword Agent."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Paths
STARTER_DIR = BASE_DIR / "starter_files"
CHECK_PUZZLE_PATH = STARTER_DIR / "check_puzzle.py"
SAMPLE_PUZZLE_PATH = STARTER_DIR / "sample_puzzle.json"

DATA_DIR = BASE_DIR / "data"
PUZZLES_DIR = DATA_DIR / "puzzles"
NEWS_CACHE_DIR = DATA_DIR / "news_cache"
PLAYER_LOGS_DIR = DATA_DIR / "player_logs"

MEMORY_DIR = BASE_DIR / "memory"
LEARNING_MEMORY_JSON = MEMORY_DIR / "learning_memory.json"
SQLITE_DB_PATH = MEMORY_DIR / "crossword_agent.db"

for _d in (PUZZLES_DIR, NEWS_CACHE_DIR, PLAYER_LOGS_DIR, MEMORY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Crossword specification (mirrored from starter_files/check_puzzle.py)
GRID_SIZE = 9
WORD_COUNT = 8
MIN_WORD_LENGTH = 3
MAX_WORD_LENGTH = 9

TOPICS: List[str] = ["sports", "entertainment", "current_affairs", "other"]
PERSONAS: List[str] = ["sports_fan", "entertainment_fan", "current_affairs_fan"]

# Authoritative persona give-up limits (also loaded directly from check_puzzle.py)
PERSONA_STREAK_LIMITS: Dict[str, int] = {
    "sports_fan": 3,
    "entertainment_fan": 4,
    "current_affairs_fan": 6,
}

# API & Runtime Settings
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "").strip()
OFFLINE_MODE_DEFAULT: bool = os.getenv("OFFLINE_MODE", "true").lower() in ("1", "true", "yes")
DEFAULT_RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "0.35"))

# RSS feeds used in live mode
RSS_FEEDS: Dict[str, List[str]] = {
    "sports": [
        "https://feeds.bbci.co.uk/sport/rss.xml",
        "https://www.espn.com/espn/rss/news",
    ],
    "entertainment": [
        "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
        "https://variety.com/feed/",
    ],
    "current_affairs": [
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://feeds.npr.org/1001/rss.xml",
    ],
    "other": [
        "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
    ],
}

# Default baseline (uncalibrated) generation strategy parameters
DEFAULT_BASELINE_STRATEGY = {
    "version": 1,
    "label": "baseline_uncalibrated",
    "topic_weights": {
        "sports": 0.22,
        "entertainment": 0.22,
        "current_affairs": 0.30,
        "other": 0.26,
    },
    "global_difficulty": 0.68,
    "clue_complexity": 0.72,
    "word_familiarity_target": 0.38,
    "max_word_length": 9,
    "target_accuracy_low": 0.65,
    "target_accuracy_high": 0.85,
    "learning_rate": LEARNING_RATE,
}

# Target persona familiarity priors for simulation (grounded, realistic)
PERSONA_PROFILES = {
    "sports_fan": {
        "display_name": "Sports Fan",
        "description": "Strong knowledge of sports; moderate current affairs; weaker entertainment & other.",
        "topic_skill": {
            "sports": 0.90,
            "entertainment": 0.42,
            "current_affairs": 0.48,
            "other": 0.36,
        },
        "patience_limit": 3,
        "guess_confidence_threshold": 0.28,
        "base_time_sec": 6.5,
    },
    "entertainment_fan": {
        "display_name": "Entertainment Fan",
        "description": "Strong knowledge of movies, music, and celebrities; weaker sports & current affairs.",
        "topic_skill": {
            "sports": 0.40,
            "entertainment": 0.91,
            "current_affairs": 0.46,
            "other": 0.44,
        },
        "patience_limit": 4,
        "guess_confidence_threshold": 0.26,
        "base_time_sec": 7.0,
    },
    "current_affairs_fan": {
        "display_name": "Current Affairs Fan",
        "description": "Strong knowledge of politics, business, and world events; weaker sports & entertainment.",
        "topic_skill": {
            "sports": 0.42,
            "entertainment": 0.44,
            "current_affairs": 0.90,
            "other": 0.56,
        },
        "patience_limit": 6,
        "guess_confidence_threshold": 0.24,
        "base_time_sec": 7.5,
    },
}


def has_groq_key() -> bool:
    """Return True when a Groq API key is configured."""
    return bool(GROQ_API_KEY and not GROQ_API_KEY.startswith("your_"))


def has_gemini_key() -> bool:
    """Return True when a Gemini API key is configured."""
    return bool(GEMINI_API_KEY and not GEMINI_API_KEY.startswith("your_"))


def has_any_llm_key() -> bool:
    """Return True when any supported LLM API key (Groq or Gemini) is configured."""
    return get_active_llm_provider() != "none"


def get_active_llm_provider() -> str:
    """Resolve the active LLM provider based on LLM_PROVIDER and available keys."""
    pref = LLM_PROVIDER
    if pref == "none":
        return "none"
    if pref == "groq":
        return "groq" if has_groq_key() else "none"
    if pref == "gemini":
        return "gemini" if has_gemini_key() else "none"
    # Auto: prefer whichever key is present (Groq first if both set and user chose auto/Groq)
    if has_groq_key():
        return "groq"
    if has_gemini_key():
        return "gemini"
    return "none"
