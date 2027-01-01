"""Persistent JSON + SQLite memory manager for the self-learning crossword agent."""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import config
from memory.database import CrosswordDatabase


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_default_memory() -> Dict[str, Any]:
    """Return a clean initial learning memory state with baseline strategy v1."""
    strategy = copy.deepcopy(config.DEFAULT_BASELINE_STRATEGY)
    strategy["flagged_clue_penalties"] = {}
    strategy["clue_tier_overrides"] = {}
    strategy["persona_profiles"] = {
        p: {
            "attempts": 0,
            "correct": 0,
            "accuracy": None,
            "accuracy_ema": None,
            "words_solved_avg": None,
            "give_ups": 0,
            "runs": 0,
            "target_difficulty": strategy["global_difficulty"],
            "preferred_clue_complexity": strategy["clue_complexity"],
            "topic_stats": {t: {"attempts": 0, "correct": 0, "accuracy": None} for t in config.TOPICS},
        }
        for p in config.PERSONAS
    }
    return {
        "schema_version": "1.0",
        "created_at": _utc_now(),
        "updated_at": _utc_now(),
        "puzzles_played": 0,
        "learning_rounds": 0,
        "current_strategy": strategy,
        "strategy_history": [copy.deepcopy(strategy)],
        "persona_accuracy": {
            p: {"attempts": 0, "correct": 0, "accuracy": None, "give_ups": 0, "runs": 0}
            for p in config.PERSONAS
        },
        "topic_accuracy": {
            t: {"attempts": 0, "correct": 0, "accuracy": None, "misses": 0, "time_sum": 0.0}
            for t in config.TOPICS
        },
        "persona_topic_accuracy": {
            p: {t: {"attempts": 0, "correct": 0, "accuracy": None} for t in config.TOPICS}
            for p in config.PERSONAS
        },
        "clue_stats": {},
        "incorrect_guess_patterns": {},
        "difficulty_preferences": {
            "global_difficulty": strategy["global_difficulty"],
            "clue_complexity": strategy["clue_complexity"],
            "word_familiarity_target": strategy["word_familiarity_target"],
        },
        "learning_history": [],
        "recent_answers": [],
    }


class MemoryManager:
    """Manages atomic JSON learning memory synchronized with SQLite telemetry."""

    def __init__(
        self,
        json_path: Path = config.LEARNING_MEMORY_JSON,
        db_path: Path = config.SQLITE_DB_PATH,
    ):
        self.json_path = Path(json_path)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = CrosswordDatabase(db_path=db_path)
        self.state: Dict[str, Any] = self.load()

    def load(self) -> Dict[str, Any]:
        """Load persistent learning memory from JSON, initializing cleanly if missing."""
        if self.json_path.exists():
            try:
                raw = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and "current_strategy" in raw:
                    self.state = raw
                    return raw
            except (json.JSONDecodeError, OSError):
                pass
        state = create_default_memory()
        self.state = state
        self.save()
        self.db.save_strategy_version(state["current_strategy"])
        return state

    def save(self) -> None:
        """Atomically persist learning memory JSON to disk."""
        self.state["updated_at"] = _utc_now()
        tmp_path = self.json_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.json_path)

    def reset(self, clear_db: bool = True) -> Dict[str, Any]:
        """Reset learning memory back to uncalibrated baseline v1."""
        if clear_db:
            self.db.clear_all()
        self.state = create_default_memory()
        self.save()
        self.db.save_strategy_version(self.state["current_strategy"])
        return self.state

    def get_strategy(self) -> Dict[str, Any]:
        """Return a deep copy of the active generation strategy."""
        return copy.deepcopy(self.state["current_strategy"])

    def record_round_telemetry(
        self,
        puzzle: Dict[str, Any],
        metrics: Dict[str, Any],
        rich_logs: List[Dict[str, Any]],
        data_mode: str,
        seed: int | None,
    ) -> None:
        """Persist puzzle, rich attempt logs, and summary metrics to SQLite and JSON."""
        strategy_version = int(self.state["current_strategy"]["version"])
        self.db.save_puzzle_round(puzzle, metrics, rich_logs, strategy_version, data_mode, seed)

        # Save clean puzzle JSON to data/puzzles/
        puzzle_file = config.PUZZLES_DIR / f"{puzzle['puzzle_id']}.json"
        puzzle_file.write_text(json.dumps(puzzle, indent=2), encoding="utf-8")

        # Save rich player log JSON to data/player_logs/
        log_file = config.PLAYER_LOGS_DIR / f"{puzzle['puzzle_id']}_log.json"
        log_file.write_text(
            json.dumps(
                {
                    "puzzle_id": puzzle["puzzle_id"],
                    "news_date": puzzle["news_date"],
                    "strategy_version": strategy_version,
                    "seed": seed,
                    "metrics": metrics,
                    "attempts": rich_logs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Update recent answers window (last 24 answers ≈ 3 puzzles)
        recent = list(self.state.get("recent_answers", []))
        for w in puzzle.get("words", []):
            recent.append(w["answer"])
        self.state["recent_answers"] = recent[-24:]
        self.save()

    def apply_learning_update(
        self,
        updated_memory: Dict[str, Any],
        puzzle_id: str,
        old_version: int,
        new_strategy: Dict[str, Any],
        explanation: str,
        diff: Dict[str, Any],
        observations: Dict[str, Any],
    ) -> None:
        """Persist an updated learning state and record the cycle in both JSON and SQLite."""
        self.state = updated_memory
        self.save()
        self.db.save_strategy_version(new_strategy)
        self.db.save_learning_cycle(
            puzzle_id=puzzle_id,
            old_version=old_version,
            new_version=int(new_strategy["version"]),
            explanation=explanation,
            diff=diff,
            observations=observations,
        )
