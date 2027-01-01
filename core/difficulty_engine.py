"""Difficulty estimation and adaptive target mapping."""
from __future__ import annotations

from typing import Any, Dict, List

import config

TIER_COMPLEXITY = {
    "easy": 0.25,
    "medium": 0.52,
    "hard": 0.80,
}

TIER_ORDER = ["easy", "medium", "hard"]


def complexity_to_tier(complexity: float) -> str:
    """Map continuous clue complexity [0, 1] to discrete clue tier."""
    if complexity < 0.38:
        return "easy"
    if complexity < 0.66:
        return "medium"
    return "hard"


def tier_shift(tier: str, delta: int) -> str:
    """Shift a clue tier up (+1 harder) or down (-1 easier) within bounds."""
    idx = TIER_ORDER.index(tier) if tier in TIER_ORDER else 1
    new_idx = max(0, min(len(TIER_ORDER) - 1, idx + delta))
    return TIER_ORDER[new_idx]


def estimate_word_difficulty(
    answer: str,
    base_familiarity: float = 0.6,
    clue_tier: str = "medium",
    clue_complexity: float | None = None,
) -> Dict[str, float]:
    """Compute grounded difficulty & familiarity metrics for a word/clue pair.

    Returns values normalized in [0.0, 1.0].
    """
    length = len(answer)
    # Longer words and rare Scrabble-like letters raise difficulty slightly.
    rare_letters = sum(1 for ch in answer.upper() if ch in "JQXZKVVWY")
    length_penalty = max(0.0, (length - 4) * 0.055)
    rarity_penalty = rare_letters * 0.045

    word_difficulty = min(0.95, max(0.08, (1.0 - base_familiarity) + length_penalty + rarity_penalty))
    eff_complexity = clue_complexity if clue_complexity is not None else TIER_COMPLEXITY.get(clue_tier, 0.52)
    combined = min(0.96, max(0.08, 0.52 * word_difficulty + 0.48 * eff_complexity))

    return {
        "word_familiarity": round(max(0.05, min(0.98, base_familiarity)), 3),
        "word_difficulty": round(word_difficulty, 3),
        "clue_difficulty": round(eff_complexity, 3),
        "combined_difficulty": round(combined, 3),
    }


def allocate_topic_targets(topic_weights: Dict[str, float], total_words: int = config.WORD_COUNT) -> Dict[str, int]:
    """Convert continuous topic weights into integer word targets summing to total_words."""
    topics = config.TOPICS
    weights = [max(0.01, float(topic_weights.get(t, 0.25))) for t in topics]
    w_sum = sum(weights)
    raw = [(w / w_sum) * total_words for w in weights]
    floors = [int(x) for x in raw]
    remainder = total_words - sum(floors)
    order = sorted(range(len(topics)), key=lambda i: raw[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return {topics[i]: floors[i] for i in range(len(topics))}


def score_candidate_for_strategy(
    candidate: Dict[str, Any],
    strategy: Dict[str, Any],
    recent_answers: set[str] | None = None,
) -> float:
    """Compute a transparent priority score for a candidate word under the current strategy."""
    topic = candidate.get("topic", "other")
    topic_weights = strategy.get("topic_weights", {})
    w_topic = float(topic_weights.get(topic, 0.25))

    target_fam = float(strategy.get("word_familiarity_target", 0.5))
    cand_fam = float(candidate.get("familiarity", 0.55))
    fam_match = 1.0 - abs(cand_fam - target_fam)

    target_diff = float(strategy.get("global_difficulty", 0.5))
    cand_diff = estimate_word_difficulty(candidate["answer"], cand_fam)["word_difficulty"]
    diff_match = 1.0 - abs(cand_diff - target_diff)

    max_len = int(strategy.get("max_word_length", config.MAX_WORD_LENGTH))
    len_penalty = -1.5 if len(candidate["answer"]) > max_len else 0.0

    # Discourage repeating answers used in recent rounds (keeps puzzles fresh!).
    ans = candidate["answer"].upper()
    repeat_penalty = -2.2 if (recent_answers and ans in recent_answers) else 0.0

    # Penalize historically flagged problematic words/clues so agent adapts.
    flagged_penalties = strategy.get("flagged_clue_penalties", {})
    clue_penalty = -float(flagged_penalties.get(ans, 0.0))

    # Small bonus for high-crossing common letters (E, A, I, O, S, T, R, N, L)
    common_ratio = len(set(ans) & set("EAIOSTRLN")) / max(1, len(ans))

    return round(
        (w_topic * 4.0)
        + (fam_match * 2.1)
        + (diff_match * 1.4)
        + (common_ratio * 0.5)
        + len_penalty
        + repeat_penalty
        + clue_penalty,
        4,
    )


def summarize_puzzle_difficulty(words: List[Dict[str, Any]]) -> Dict[str, float]:
    """Summarize average difficulty/familiarity across a puzzle's 8 words."""
    if not words:
        return {"avg_word_difficulty": 0.0, "avg_clue_difficulty": 0.0, "avg_familiarity": 0.0, "avg_length": 0.0}
    w_diffs = [float(w.get("word_difficulty", 0.5)) for w in words]
    c_diffs = [float(w.get("clue_difficulty", 0.5)) for w in words]
    fams = [float(w.get("word_familiarity", 0.5)) for w in words]
    lens = [len(w.get("answer", "")) for w in words]
    n = len(words)
    return {
        "avg_word_difficulty": round(sum(w_diffs) / n, 3),
        "avg_clue_difficulty": round(sum(c_diffs) / n, 3),
        "avg_familiarity": round(sum(fams) / n, 3),
        "avg_length": round(sum(lens) / n, 2),
    }
