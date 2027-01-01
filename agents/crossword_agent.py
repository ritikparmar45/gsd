"""Crossword Generation Agent combining strategy-guided candidate scoring, clues, and backtracking."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import config
from core.clue_generator import ClueGenerator
from core.difficulty_engine import (
    allocate_topic_targets,
    estimate_word_difficulty,
    score_candidate_for_strategy,
    summarize_puzzle_difficulty,
)
from core.grid_generator import CrosswordGridGenerator, GridGenerationError
from core.puzzle_validator import clue_contains_answer, validate_grid_only

logger = logging.getLogger(__name__)


class CrosswordAgent:
    """Builds validated 9x9, 8-word crosswords conditioned on a GenerationStrategy."""

    def __init__(self, use_llm_clues: bool = False):
        self.grid_gen = CrosswordGridGenerator(size=config.GRID_SIZE, target_words=config.WORD_COUNT)
        self.clue_gen = ClueGenerator(use_llm=use_llm_clues)

    def build_puzzle_skeleton(
        self,
        puzzle_id: str,
        news_date: str,
        candidates: List[Dict[str, Any]],
        strategy: Dict[str, Any],
        recent_answers: Optional[Set[str]] = None,
        seed: Optional[int] = None,
        max_attempts: int = 4,
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Generate a valid crossword grid + clues without player simulation yet.

        Returns:
            (puzzle_skeleton, word_metadata, generation_stats)
        """
        if len(candidates) < config.WORD_COUNT:
            raise GridGenerationError(
                f"CrosswordAgent needs >= {config.WORD_COUNT} candidates, got {len(candidates)}"
            )

        topic_weights = strategy.get("topic_weights", config.DEFAULT_BASELINE_STRATEGY["topic_weights"])
        target_topic_counts = allocate_topic_targets(topic_weights, total_words=config.WORD_COUNT)
        clue_complexity = float(strategy.get("clue_complexity", 0.52))
        tier_overrides = strategy.get("clue_tier_overrides", {}) or {}

        # Deduplicate and attach strategy priority scores.
        seen_ans: Set[str] = set()
        scored_pool: List[Dict[str, Any]] = []
        for item in candidates:
            ans = str(item.get("answer", "")).upper().strip()
            if not ans.isalpha() or not (config.MIN_WORD_LENGTH <= len(ans) <= config.MAX_WORD_LENGTH):
                continue
            if ans in seen_ans:
                continue
            if item.get("published_date") != news_date:
                continue
            url = str(item.get("url", ""))
            if not url.startswith("http"):
                continue
            seen_ans.add(ans)
            enriched = dict(item)
            enriched["answer"] = ans
            enriched["_priority_score"] = score_candidate_for_strategy(
                enriched, strategy, recent_answers=recent_answers
            )
            scored_pool.append(enriched)

        scored_pool.sort(key=lambda w: w["_priority_score"], reverse=True)

        last_err: Optional[Exception] = None
        for attempt in range(max_attempts):
            attempt_seed = None if seed is None else seed + attempt * 997
            # On first attempts, focus tightly on top-ranked candidates so strategy takes real effect.
            # On later retries, widen pool and relax topic targets to guarantee reliability.
            if attempt == 0:
                pool_slice = scored_pool[:28] if len(scored_pool) > 28 else scored_pool
                eff_targets = target_topic_counts
            elif attempt == 1:
                pool_slice = scored_pool[:44] if len(scored_pool) > 44 else scored_pool
                eff_targets = target_topic_counts
            else:
                pool_slice = scored_pool
                eff_targets = None

            try:
                grid_lines, raw_words, grid_stats = self.grid_gen.generate(
                    candidates=pool_slice,
                    seed=attempt_seed,
                    max_restarts=40,
                    time_budget_sec=6.0,
                    target_topic_counts=eff_targets,
                )

                clean_words: List[Dict[str, Any]] = []
                word_metadata: Dict[str, Dict[str, Any]] = {}
                for w in raw_words:
                    clue_info = self.clue_gen.generate_clue(
                        w,
                        target_complexity=clue_complexity,
                        clue_tier_overrides=tier_overrides,
                    )
                    clue_text = clue_info["clue"]
                    if clue_contains_answer(clue_text, w["answer"]):
                        clue_text = f"News term from {w['topic'].replace('_', ' ')} report ({len(w['answer'])} letters)"

                    diff_metrics = estimate_word_difficulty(
                        answer=w["answer"],
                        base_familiarity=float(w.get("familiarity", 0.55)),
                        clue_tier=clue_info["clue_tier"],
                        clue_complexity=clue_info["clue_difficulty"],
                    )
                    entry = {
                        "id": w["id"],
                        "direction": w["direction"],
                        "row": w["row"],
                        "col": w["col"],
                        "answer": w["answer"],
                        "clue": clue_text,
                        "topic": w["topic"],
                        "source": {
                            "title": w["source_title"],
                            "url": w["url"],
                            "published_date": news_date,
                        },
                    }
                    clean_words.append(entry)
                    word_metadata[w["id"]] = {
                        "id": w["id"],
                        "answer": w["answer"],
                        "topic": w["topic"],
                        "clue_tier": clue_info["clue_tier"],
                        "clue_source": clue_info["clue_source"],
                        "is_demo": bool(w.get("is_demo", True)),
                        **diff_metrics,
                    }

                errs = validate_grid_only(grid_lines, clean_words)
                if errs:
                    raise GridGenerationError("; ".join(errs))

                puzzle_skeleton = {
                    "puzzle_id": puzzle_id,
                    "news_date": news_date,
                    "grid": grid_lines,
                    "words": clean_words,
                    "plays": [],
                }
                gen_stats = {
                    **grid_stats,
                    "attempt_number": attempt + 1,
                    "strategy_version": int(strategy.get("version", 1)),
                    "target_topic_counts": target_topic_counts,
                    "target_clue_complexity": clue_complexity,
                    "relaxed_targets": eff_targets is None,
                    "difficulty_summary": summarize_puzzle_difficulty(list(word_metadata.values())),
                }
                return puzzle_skeleton, word_metadata, gen_stats
            except GridGenerationError as exc:
                last_err = exc
                logger.warning("Grid attempt %d failed for %s: %s", attempt + 1, puzzle_id, exc)

        raise GridGenerationError(f"Could not generate valid puzzle {puzzle_id}: {last_err}")
