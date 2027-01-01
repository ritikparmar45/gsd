"""Tests for persistent memory, self-learning updates, and before-vs-after experiment."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.orchestrator import CrosswordOrchestrator
from core.puzzle_validator import validate_puzzle
from memory.memory_manager import MemoryManager


def test_memory_persists_across_restarts(tmp_path):
    jpath = tmp_path / "learning_memory.json"
    dpath = tmp_path / "agent.db"

    mem1 = MemoryManager(json_path=jpath, db_path=dpath)
    assert mem1.state["current_strategy"]["version"] == 1
    orch1 = CrosswordOrchestrator(memory=mem1, offline_mode=True, use_llm=False)
    res = orch1.run_single_round(news_date="2027-01-01", seed=42, learn=True, persist=True)
    assert res["validation"]["valid"] is True
    v_after = mem1.state["current_strategy"]["version"]
    assert v_after == 2

    # Simulate fresh process restart by instantiating a brand new MemoryManager on same files.
    mem2 = MemoryManager(json_path=jpath, db_path=dpath)
    assert mem2.state["current_strategy"]["version"] == 2
    assert mem2.state["learning_rounds"] == 1
    assert len(mem2.state["strategy_history"]) == 2
    assert len(mem2.db.list_puzzles()) == 1
    assert len(mem2.db.list_learning_cycles()) == 1


def test_learning_strategy_actually_changes_and_explains(tmp_path):
    mem = MemoryManager(json_path=tmp_path / "mem.json", db_path=tmp_path / "db.sqlite")
    v1_strat = mem.get_strategy()
    orch = CrosswordOrchestrator(memory=mem, offline_mode=True, use_llm=False)

    reports = []
    for i, seed in enumerate((101, 202, 303)):
        r = orch.run_single_round(news_date=f"2027-01-0{i + 1}", seed=seed, learn=True, persist=True)
        assert r["validation"]["valid"] is True
        reports.append(r["learning_report"])

    v4_strat = mem.get_strategy()
    assert v4_strat["version"] == 4
    # At least one continuous generation knob must genuinely have shifted
    changed = (
        v4_strat["global_difficulty"] != v1_strat["global_difficulty"]
        or v4_strat["clue_complexity"] != v1_strat["clue_complexity"]
        or v4_strat["word_familiarity_target"] != v1_strat["word_familiarity_target"]
        or v4_strat["topic_weights"] != v1_strat["topic_weights"]
    )
    assert changed, "Learning agent did not update any generation parameter!"
    assert "What the Agent Observed" in reports[-1]["explanation"]
    assert "What Changed & Why" in reports[-1]["explanation"]
    assert "How the Next Puzzle Will Differ" in reports[-1]["explanation"]


def test_before_after_experiment_runs_end_to_end(tmp_path):
    mem = MemoryManager(json_path=tmp_path / "mem.json", db_path=tmp_path / "db.sqlite")
    orch = CrosswordOrchestrator(memory=mem, offline_mode=True, use_llm=False)
    exp = orch.run_before_after_experiment(
        eval_rounds=3,
        train_rounds=3,
        base_seed=2027,
        start_date="2027-01-01",
        persist_learned_state=True,
    )
    assert exp["baseline_summary"]["rounds"] == 3
    assert exp["after_summary"]["rounds"] == 3
    assert exp["learned_strategy"]["version"] == 4
    assert "solve_rate_delta" in exp["deltas"]
    assert "give_up_rate_delta" in exp["deltas"]
    assert len(mem.db.list_experiments()) == 1
