"""Tests for constraint-based 9x9, 8-word crossword grid generation."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from core.grid_generator import CrosswordGridGenerator
from core.puzzle_validator import validate_grid_only
from data.demo_news_fixtures import get_demo_fixtures


def _check_connected(grid):
    cells = {(r, c) for r in range(9) for c in range(9) if grid[r][c] != "#"}
    seen = set()
    stack = [next(iter(cells))]
    while stack:
        r, c = stack.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        stack.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])
    return seen == cells


def test_grid_dimensions_and_word_count():
    gen = CrosswordGridGenerator()
    candidates = get_demo_fixtures("2027-01-01")
    grid, words, stats = gen.generate(candidates, seed=123)

    assert len(grid) == 9
    assert all(len(row) == 9 for row in grid)
    assert len(words) == 8
    assert len({w["id"] for w in words}) == 8
    assert len({w["answer"] for w in words}) == 8
    assert stats["intersections"] >= 7  # 8 connected words need >= 7 crossings (tree lower bound)


def test_crossing_letters_and_numbering_and_connectivity():
    gen = CrosswordGridGenerator()
    candidates = get_demo_fixtures("2027-01-01")
    for seed in (1, 7, 42, 99):
        grid, words, _ = gen.generate(candidates, seed=seed)
        assert _check_connected(grid), f"Grid disconnected for seed {seed}"
        # Verify every word matches exact grid characters
        for w in words:
            dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
            r0, c0 = w["row"] - 1, w["col"] - 1
            extracted = "".join(grid[r0 + dr * i][c0 + dc * i] for i in range(len(w["answer"])))
            assert extracted == w["answer"]
            assert len(w["answer"]) >= 3
        # Add safe placeholder clues to verify strict numbering check
        words_with_clues = [{**w, "clue": "Placeholder clue for structural check"} for w in words]
        assert validate_grid_only(grid, words_with_clues) == []


def test_grid_generation_reproducible_with_seed():
    gen = CrosswordGridGenerator()
    candidates = get_demo_fixtures("2027-01-01")
    g1, w1, _ = gen.generate(candidates, seed=555)
    g2, w2, _ = gen.generate(candidates, seed=555)
    assert g1 == g2
    assert [w["answer"] for w in w1] == [w["answer"] for w in w2]


def test_no_duplicate_answers_even_with_duplicate_input():
    gen = CrosswordGridGenerator()
    base = get_demo_fixtures("2027-01-01")
    duplicated = base + base[:10]
    _, words, _ = gen.generate(duplicated, seed=19)
    assert len({w["answer"] for w in words}) == 8
