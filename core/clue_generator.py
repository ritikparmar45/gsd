"""Clue generation with Gemini API support, tiered offline clues, and anti-leakage checks."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

import config
from core.difficulty_engine import TIER_COMPLEXITY, complexity_to_tier
from core.llm_client import LLMClient
from core.puzzle_validator import clue_contains_answer

logger = logging.getLogger(__name__)


def _sanitize_clue(clue: str, answer: str, fallback: str) -> str:
    """Guarantee clue is concise, non-empty, and never leaks the answer."""
    cleaned = re.sub(r"\s+", " ", (clue or "").strip()).strip('"').strip("'")
    if len(cleaned) >= 6 and not clue_contains_answer(cleaned, answer):
        return cleaned
    if not clue_contains_answer(fallback, answer):
        return fallback
    # Last-resort safe masking (rarely hit)
    return f"Key {len(answer)}-letter term referenced in this news report"


class ClueGenerator:
    """Generates calibrated, non-leaky crossword clues using Groq/Gemini API or offline tiers."""

    def __init__(self, use_llm: bool = False):
        self.llm = LLMClient() if (use_llm and config.has_any_llm_key()) else None
        self.use_llm = bool(self.llm and self.llm.available)

    def select_tier(
        self,
        answer: str,
        clue_complexity: float,
        clue_tier_overrides: Optional[Dict[str, str]] = None,
    ) -> str:
        """Select clue tier respecting any learned per-word override."""
        if clue_tier_overrides and answer.upper() in clue_tier_overrides:
            return clue_tier_overrides[answer.upper()]
        return complexity_to_tier(clue_complexity)

    def generate_clue(
        self,
        word_item: Dict[str, Any],
        target_complexity: float = 0.52,
        clue_tier_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Return {'clue', 'clue_tier', 'clue_difficulty', 'clue_source'} for a candidate word."""
        answer = word_item["answer"].upper()
        tier = self.select_tier(answer, target_complexity, clue_tier_overrides)

        tiers = word_item.get("clues_by_tier") or {}
        fallback_clue = (
            tiers.get(tier)
            or tiers.get("medium")
            or tiers.get("easy")
            or word_item.get("clue")
            or f"News-related {word_item.get('topic', 'general').replace('_', ' ')} term ({len(answer)} letters)"
        )

        # If Groq/Gemini is active, ask for a crisp news-tied clue at the target difficulty tier.
        if self.use_llm and self.llm is not None:
            prompt = (
                f"Write ONE concise crossword clue (max 12 words) for the uppercase answer '{answer}'.\n"
                f"Topic: {word_item.get('topic', 'other')}\n"
                f"News headline: {word_item.get('source_title', '')}\n"
                f"Summary: {word_item.get('summary', '')}\n"
                f"Target difficulty tier: {tier} "
                f"(easy=clear & concrete, medium=standard newspaper style, hard=indirect/challenging).\n"
                f"Rules: Do NOT include '{answer}' or any substring spelling it in the clue. "
                f"Return ONLY the clue text."
            )
            for _ in range(2):
                raw_text = self.llm.generate_text(prompt, temperature=0.4, max_tokens=256)
                candidate = (raw_text or "").strip().splitlines()[0] if raw_text else ""
                if candidate and not clue_contains_answer(candidate, answer):
                    return {
                        "clue": _sanitize_clue(candidate, answer, fallback_clue),
                        "clue_tier": tier,
                        "clue_difficulty": TIER_COMPLEXITY.get(tier, target_complexity),
                        "clue_source": f"{self.llm.provider}_api",
                    }

        safe_clue = _sanitize_clue(fallback_clue, answer, f"Term from {word_item.get('topic', 'news')} coverage")
        return {
            "clue": safe_clue,
            "clue_tier": tier,
            "clue_difficulty": TIER_COMPLEXITY.get(tier, target_complexity),
            "clue_source": "tiered_fixture" if tiers else "heuristic_fallback",
        }
