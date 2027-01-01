"""Tests for authoritative validation via starter_files/check_puzzle.py."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from agents.orchestrator import CrosswordOrchestrator
from core.puzzle_validator import clue_contains_answer, validate_puzzle, validate_puzzle_file
from data.demo_news_fixtures import get_demo_fixtures
from memory.memory_manager import MemoryManager


def test_starter_sample_puzzle_passes():
    ok, errs = validate_puzzle_file(config.SAMPLE_PUZZLE_PATH)
    assert ok, f"Starter sample puzzle failed validation: {errs}"


def test_clue_answer_leakage_detector():
    assert clue_contains_answer("This derby match thrilled fans", "DERBY") is True
    assert clue_contains_answer("De-rby clash in the city", "DERBY") is True
    assert clue_contains_answer("Cross-town rivalry fixture", "DERBY") is False


def test_all_demo_fixtures_are_non_leaky_and_have_valid_sources():
    fixtures = get_demo_fixtures("2027-01-01")
    assert len(fixtures) >= 60
    seen = set()
    for item in fixtures:
        ans = item["answer"]
        assert ans not in seen, f"Duplicate fixture answer {ans}"
        seen.add(ans)
        assert item["url"].startswith("https://")
        assert item["published_date"] == "2027-01-01"
        assert item["topic"] in config.TOPICS
        assert item["is_demo"] is True
        for tier, clue in item["clues_by_tier"].items():
            assert not clue_contains_answer(clue, ans), f"Leak in {ans} ({tier}): {clue}"


def test_generated_puzzle_passes_validator_and_bad_mutation_fails(tmp_path):
    mem = MemoryManager(json_path=tmp_path / "mem.json", db_path=tmp_path / "db.sqlite")
    orch = CrosswordOrchestrator(memory=mem, offline_mode=True, use_llm=False)
    res = orch.run_single_round(news_date="2027-01-01", seed=42, learn=False, persist=False)
    puzzle = res["puzzle"]

    ok, errs = validate_puzzle(puzzle)
    assert ok, f"Generated puzzle failed validator: {errs}"

    # Mutate clue to leak answer -> must FAIL validator
    bad_leak = copy.deepcopy(puzzle)
    bad_leak["words"][0]["clue"] = f"Clearly contains {bad_leak['words'][0]['answer'].lower()} inside"
    ok_leak, _ = validate_puzzle(bad_leak)
    assert not ok_leak

    # Mutate published_date -> must FAIL validator
    bad_date = copy.deepcopy(puzzle)
    bad_date["words"][0]["source"]["published_date"] = "2020-01-01"
    ok_date, _ = validate_puzzle(bad_date)
    assert not ok_date

    # Mutate source URL -> must FAIL validator
    bad_url = copy.deepcopy(puzzle)
    bad_url["words"][0]["source"]["url"] = "ftp://invalid.example/item"
    ok_url, _ = validate_puzzle(bad_url)
    assert not ok_url
