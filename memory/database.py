"""SQLite persistence layer for puzzles, player logs, learning history, and experiments."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CrosswordDatabase:
    """SQLite database storing structured operational and learning telemetry."""

    def __init__(self, db_path: Path = config.SQLITE_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS news_articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    news_date TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT,
                    url TEXT NOT NULL,
                    answer TEXT,
                    is_demo INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS puzzles (
                    puzzle_id TEXT PRIMARY KEY,
                    news_date TEXT NOT NULL,
                    strategy_version INTEGER NOT NULL,
                    data_mode TEXT NOT NULL,
                    is_valid INTEGER NOT NULL,
                    avg_clue_difficulty REAL,
                    avg_word_difficulty REAL,
                    overall_solve_rate REAL,
                    overall_attempt_accuracy REAL,
                    give_up_rate REAL,
                    puzzle_json TEXT NOT NULL,
                    metrics_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS persona_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    puzzle_id TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    words_solved INTEGER NOT NULL,
                    attempts_count INTEGER NOT NULL,
                    correct_count INTEGER NOT NULL,
                    gave_up INTEGER NOT NULL,
                    give_up_topic TEXT,
                    avg_time_sec REAL,
                    seed INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS player_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    puzzle_id TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    word_id TEXT NOT NULL,
                    answer_ref TEXT,
                    topic TEXT NOT NULL,
                    clue_tier TEXT,
                    guess TEXT NOT NULL,
                    correct INTEGER NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    streak_after INTEGER NOT NULL,
                    time_taken_sec REAL,
                    gave_up_here INTEGER NOT NULL,
                    solve_probability REAL,
                    crossing_letters_known INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS strategy_versions (
                    version INTEGER PRIMARY KEY,
                    label TEXT NOT NULL,
                    strategy_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS learning_cycles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    puzzle_id TEXT NOT NULL,
                    old_version INTEGER NOT NULL,
                    new_version INTEGER NOT NULL,
                    explanation TEXT NOT NULL,
                    diff_json TEXT NOT NULL,
                    observations_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    summary_json TEXT NOT NULL
                );
                """
            )

    def clear_all(self) -> None:
        """Delete all stored rows (used for fresh experiments and unit tests)."""
        with self._connect() as conn:
            for table in (
                "news_articles",
                "puzzles",
                "persona_runs",
                "player_attempts",
                "strategy_versions",
                "learning_cycles",
                "experiments",
            ):
                conn.execute(f"DELETE FROM {table}")

    def save_articles(self, articles: List[Dict[str, Any]]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO news_articles
                (news_date, topic, title, summary, url, answer, is_demo, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        a.get("published_date", ""),
                        a.get("topic", "other"),
                        a.get("source_title", a.get("title", "")),
                        a.get("summary", ""),
                        a.get("url", ""),
                        a.get("answer", ""),
                        1 if a.get("is_demo", True) else 0,
                        now,
                    )
                    for a in articles
                ],
            )

    def save_puzzle_round(
        self,
        puzzle: Dict[str, Any],
        metrics: Dict[str, Any],
        rich_logs: List[Dict[str, Any]],
        strategy_version: int,
        data_mode: str,
        seed: Optional[int],
    ) -> None:
        now = _utc_now()
        pid = puzzle["puzzle_id"]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO puzzles
                (puzzle_id, news_date, strategy_version, data_mode, is_valid,
                 avg_clue_difficulty, avg_word_difficulty, overall_solve_rate,
                 overall_attempt_accuracy, give_up_rate, puzzle_json, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    puzzle["news_date"],
                    strategy_version,
                    data_mode,
                    1,
                    metrics.get("avg_clue_difficulty", 0.0),
                    metrics.get("avg_word_difficulty", 0.0),
                    metrics.get("overall_solve_rate", 0.0),
                    metrics.get("overall_attempt_accuracy", 0.0),
                    metrics.get("give_up_rate", 0.0),
                    json.dumps(puzzle),
                    json.dumps(metrics),
                    now,
                ),
            )
            conn.execute("DELETE FROM persona_runs WHERE puzzle_id = ?", (pid,))
            conn.execute("DELETE FROM player_attempts WHERE puzzle_id = ?", (pid,))

            for persona, pm in metrics.get("persona_metrics", {}).items():
                conn.execute(
                    """
                    INSERT INTO persona_runs
                    (puzzle_id, persona, words_solved, attempts_count, correct_count,
                     gave_up, give_up_topic, avg_time_sec, seed, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        persona,
                        int(pm["words_solved"]),
                        int(pm["attempts"]),
                        int(pm["correct"]),
                        1 if pm["gave_up"] else 0,
                        pm.get("give_up_topic"),
                        float(pm.get("avg_time_sec", 0.0)),
                        seed,
                        now,
                    ),
                )

            conn.executemany(
                """
                INSERT INTO player_attempts
                (puzzle_id, persona, word_id, answer_ref, topic, clue_tier, guess,
                 correct, attempt_number, streak_after, time_taken_sec,
                 gave_up_here, solve_probability, crossing_letters_known, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        pid,
                        row["persona"],
                        row["word_id"],
                        row.get("answer_ref", ""),
                        row.get("topic", "other"),
                        row.get("clue_tier", "medium"),
                        row["guess"],
                        1 if row["correct"] else 0,
                        int(row["attempt_number"]),
                        int(row["streak_after"]),
                        float(row.get("time_taken_sec", 0.0)),
                        1 if row.get("gave_up_here") else 0,
                        float(row.get("solve_probability", 0.0)),
                        int(row.get("crossing_letters_known", 0)),
                        now,
                    )
                    for row in rich_logs
                ],
            )

    def save_strategy_version(self, strategy: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO strategy_versions
                (version, label, strategy_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    int(strategy["version"]),
                    str(strategy.get("label", f"v{strategy['version']}")),
                    json.dumps(strategy),
                    _utc_now(),
                ),
            )

    def save_learning_cycle(
        self,
        puzzle_id: str,
        old_version: int,
        new_version: int,
        explanation: str,
        diff: Dict[str, Any],
        observations: Dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO learning_cycles
                (puzzle_id, old_version, new_version, explanation, diff_json, observations_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    puzzle_id,
                    old_version,
                    new_version,
                    explanation,
                    json.dumps(diff),
                    json.dumps(observations),
                    _utc_now(),
                ),
            )

    def save_experiment(self, experiment_id: str, summary: Dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (experiment_id, created_at, summary_json)
                VALUES (?, ?, ?)
                """,
                (experiment_id, _utc_now(), json.dumps(summary)),
            )

    def list_puzzles(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM puzzles ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["puzzle"] = json.loads(item.pop("puzzle_json"))
            item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
            result.append(item)
        return result

    def list_learning_cycles(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM learning_cycles ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["diff"] = json.loads(item.pop("diff_json"))
            item["observations"] = json.loads(item.pop("observations_json"))
            out.append(item)
        return out

    def list_experiments(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {
                "experiment_id": r["experiment_id"],
                "created_at": r["created_at"],
                "summary": json.loads(r["summary_json"]),
            }
            for r in rows
        ]

    def get_attempts_for_puzzle(self, puzzle_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM player_attempts WHERE puzzle_id = ? ORDER BY persona, attempt_number",
                (puzzle_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_answers(self, last_n_puzzles: int = 2) -> List[str]:
        puzzles = self.list_puzzles(limit=last_n_puzzles)
        answers: List[str] = []
        for p in puzzles:
            for w in p["puzzle"].get("words", []):
                answers.append(w["answer"])
        return answers
