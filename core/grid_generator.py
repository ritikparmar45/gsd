"""Constraint-based backtracking crossword grid generator for 9x9, 8-word grids."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import config
from core.puzzle_validator import validate_grid_only


@dataclass
class PlacedWord:
    """Internal representation of a word placed on the grid."""

    answer: str
    direction: str  # "across" or "down"
    row: int  # 0-indexed
    col: int  # 0-indexed
    payload: Dict[str, Any]

    def cells(self) -> List[Tuple[int, int]]:
        dr, dc = (0, 1) if self.direction == "across" else (1, 0)
        return [(self.row + dr * i, self.col + dc * i) for i in range(len(self.answer))]


class GridGenerationError(RuntimeError):
    """Raised when a valid 9x9 8-word crossword grid cannot be constructed."""


class CrosswordGridGenerator:
    """Backtracking constraint-satisfaction generator ensuring strict crossword rules."""

    def __init__(self, size: int = config.GRID_SIZE, target_words: int = config.WORD_COUNT):
        self.size = size
        self.target_words = target_words

    def _can_place(
        self,
        grid: List[List[str]],
        placed: List[PlacedWord],
        answer: str,
        direction: str,
        row: int,
        col: int,
        require_crossing: bool,
    ) -> int:
        """Return crossing count if placement is legal, else -1."""
        length = len(answer)
        dr, dc = (0, 1) if direction == "across" else (1, 0)
        end_r = row + dr * (length - 1)
        end_c = col + dc * (length - 1)

        if row < 0 or col < 0 or end_r >= self.size or end_c >= self.size:
            return -1

        # End caps must be empty or out-of-bounds so words never merge into longer runs.
        before_r, before_c = row - dr, col - dc
        after_r, after_c = row + dr * length, col + dc * length
        if 0 <= before_r < self.size and 0 <= before_c < self.size and grid[before_r][before_c] != "#":
            return -1
        if 0 <= after_r < self.size and 0 <= after_c < self.size and grid[after_r][after_c] != "#":
            return -1

        # Track cells occupied by words running in the same direction to prohibit overlap.
        same_dir_cells: Set[Tuple[int, int]] = set()
        for pw in placed:
            if pw.direction == direction:
                same_dir_cells.update(pw.cells())

        crossings = 0
        for i, ch in enumerate(answer):
            r = row + dr * i
            c = col + dc * i
            if (r, c) in same_dir_cells:
                return -1
            existing = grid[r][c]
            if existing != "#":
                if existing != ch:
                    return -1
                crossings += 1
            else:
                # Perpendicular neighbors of newly filled cells must be '#' to avoid stray 2+ runs.
                p1_r, p1_c = r + dc, c + dr
                p2_r, p2_c = r - dc, c - dr
                if 0 <= p1_r < self.size and 0 <= p1_c < self.size and grid[p1_r][p1_c] != "#":
                    return -1
                if 0 <= p2_r < self.size and 0 <= p2_c < self.size and grid[p2_r][p2_c] != "#":
                    return -1

        if require_crossing and crossings == 0:
            return -1
        return crossings

    def _find_placements(
        self,
        grid: List[List[str]],
        placed: List[PlacedWord],
        letter_map: Dict[str, List[Tuple[int, int]]],
        answer: str,
        rng: random.Random,
    ) -> List[Tuple[float, str, int, int, int]]:
        """Find all legal crossing placements for a candidate word, ranked heuristically."""
        seen_coords: Set[Tuple[str, int, int]] = set()
        results: List[Tuple[float, str, int, int, int]] = []
        across_count = sum(1 for p in placed if p.direction == "across")
        down_count = len(placed) - across_count
        center = (self.size - 1) / 2.0

        for idx, ch in enumerate(answer):
            for cell_r, cell_c in letter_map.get(ch, ()):
                for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                    start_r = cell_r - dr * idx
                    start_c = cell_c - dc * idx
                    key = (direction, start_r, start_c)
                    if key in seen_coords:
                        continue
                    seen_coords.add(key)
                    crossings = self._can_place(
                        grid, placed, answer, direction, start_r, start_c, require_crossing=True
                    )
                    if crossings < 1:
                        continue
                    mid_r = start_r + dr * (len(answer) - 1) / 2.0
                    mid_c = start_c + dc * (len(answer) - 1) / 2.0
                    center_bonus = -0.15 * (abs(mid_r - center) + abs(mid_c - center))
                    balance_bonus = (
                        0.6
                        if (direction == "across" and across_count <= down_count)
                        or (direction == "down" and down_count <= across_count)
                        else -0.2
                    )
                    score = crossings * 2.2 + balance_bonus + center_bonus + rng.uniform(-0.25, 0.25)
                    results.append((score, direction, start_r, start_c, crossings))

        results.sort(key=lambda item: item[0], reverse=True)
        return results

    def _apply_placement(
        self,
        grid: List[List[str]],
        letter_map: Dict[str, List[Tuple[int, int]]],
        pw: PlacedWord,
    ) -> List[Tuple[int, int, str]]:
        """Write word onto grid and record newly filled cells for clean backtracking."""
        newly_filled: List[Tuple[int, int, str]] = []
        for (r, c), ch in zip(pw.cells(), pw.answer):
            if grid[r][c] == "#":
                grid[r][c] = ch
                letter_map.setdefault(ch, []).append((r, c))
                newly_filled.append((r, c, ch))
        return newly_filled

    @staticmethod
    def _undo_placement(
        grid: List[List[str]],
        letter_map: Dict[str, List[Tuple[int, int]]],
        newly_filled: List[Tuple[int, int, str]],
    ) -> None:
        for r, c, ch in newly_filled:
            grid[r][c] = "#"
            coords = letter_map.get(ch)
            if coords:
                coords.remove((r, c))

    def _number_grid(
        self, grid: List[List[str]], placed: List[PlacedWord]
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Compute official crossword numbering (1A, 1D, ...) matching check_puzzle.py."""
        grid_lines = ["".join(row) for row in grid]
        lookup: Dict[Tuple[str, int, int], PlacedWord] = {
            (pw.direction, pw.row, pw.col): pw for pw in placed
        }

        def at(r: int, c: int) -> str:
            return grid[r][c] if 0 <= r < self.size and 0 <= c < self.size else "#"

        words_out: List[Dict[str, Any]] = []
        number = 0
        for r in range(self.size):
            for c in range(self.size):
                if at(r, c) == "#":
                    continue
                starts = []
                for d, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                    if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                        starts.append(d)
                if starts:
                    number += 1
                    for d in starts:
                        pw = lookup.get((d, r, c))
                        if pw is None:
                            raise GridGenerationError(
                                f"Unregistered run detected at ({r + 1},{c + 1}) {d}"
                            )
                        entry = dict(pw.payload)
                        entry.update(
                            {
                                "id": f"{number}{d[0].upper()}",
                                "direction": d,
                                "row": r + 1,
                                "col": c + 1,
                                "answer": pw.answer,
                            }
                        )
                        words_out.append(entry)
        return grid_lines, words_out

    def generate(
        self,
        candidates: List[Dict[str, Any]],
        seed: Optional[int] = None,
        max_restarts: int = 35,
        time_budget_sec: float = 6.0,
        target_topic_counts: Optional[Dict[str, int]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Any]]:
        """Generate a valid 9x9, 8-word crossword grid via constraint-based backtracking.

        Returns (grid_lines, numbered_words, stats).
        """
        # Filter & deduplicate candidates by answer.
        unique: Dict[str, Dict[str, Any]] = {}
        for item in candidates:
            ans = str(item.get("answer", "")).upper().strip()
            if not ans.isalpha() or not (config.MIN_WORD_LENGTH <= len(ans) <= self.size):
                continue
            if ans not in unique:
                copy_item = dict(item)
                copy_item["answer"] = ans
                unique[ans] = copy_item

        pool = list(unique.values())
        if len(pool) < self.target_words:
            raise GridGenerationError(
                f"Need at least {self.target_words} unique valid candidate words, got {len(pool)}"
            )

        rng = random.Random(seed)
        deadline = time.monotonic() + time_budget_sec
        total_nodes = 0
        attempts = 0

        def topic_priority_bonus(word: Dict[str, Any], used_topics: Dict[str, int]) -> float:
            if not target_topic_counts:
                return 0.0
            topic = word.get("topic", "other")
            target = target_topic_counts.get(topic, 0)
            current = used_topics.get(topic, 0)
            if current < target:
                return 3.0 + (target - current) * 0.5
            if current == target:
                return -0.5
            return -2.5

        for restart in range(max_restarts):
            if time.monotonic() > deadline:
                break
            attempts += 1

            # Build a diverse subset order for this restart while prioritizing high-priority candidates.
            working = list(pool)
            rng.shuffle(working)
            working.sort(
                key=lambda w: (
                    float(w.get("_priority_score", 0.0)) + rng.uniform(-0.8, 0.8),
                    len(set(w["answer"]) & set("EAIOSTRNLU")),
                ),
                reverse=True,
            )

            # Pick seed word near center.
            seed_candidates = [w for w in working[:12] if 4 <= len(w["answer"]) <= 8] or working[:10]
            seed_word = seed_candidates[restart % len(seed_candidates)]
            seed_dir = "across" if restart % 2 == 0 else "down"
            if seed_dir == "across":
                seed_row = rng.choice([2, 3, 4, 5])
                seed_col = rng.randint(0, max(0, self.size - len(seed_word["answer"])))
            else:
                seed_row = rng.randint(0, max(0, self.size - len(seed_word["answer"])))
                seed_col = rng.choice([1, 2, 3, 4, 5, 6, 7])

            grid = [["#" for _ in range(self.size)] for _ in range(self.size)]
            letter_map: Dict[str, List[Tuple[int, int]]] = {}
            pw_seed = PlacedWord(
                answer=seed_word["answer"],
                direction=seed_dir,
                row=seed_row,
                col=seed_col,
                payload=seed_word,
            )
            placed: List[PlacedWord] = [pw_seed]
            used_answers: Set[str] = {seed_word["answer"]}
            used_topics: Dict[str, int] = {seed_word.get("topic", "other"): 1}
            self._apply_placement(grid, letter_map, pw_seed)

            restart_nodes = 0
            node_limit = 900
            found_solution = False

            def backtrack() -> bool:
                nonlocal total_nodes, restart_nodes, found_solution
                if len(placed) == self.target_words:
                    found_solution = True
                    return True
                if restart_nodes >= node_limit or time.monotonic() > deadline:
                    return False

                total_nodes += 1
                restart_nodes += 1

                remaining = [w for w in working if w["answer"] not in used_answers]
                # Order remaining candidates by target-topic need + priority + vowel/common letter richness.
                remaining.sort(
                    key=lambda w: (
                        topic_priority_bonus(w, used_topics)
                        + float(w.get("_priority_score", 0.0))
                        + rng.uniform(-0.35, 0.35)
                    ),
                    reverse=True,
                )

                # Limit branching factor per node for speed while keeping diversity.
                branch_words = remaining[:18]
                options: List[Tuple[float, Dict[str, Any], str, int, int, int]] = []
                for cand in branch_words:
                    placements = self._find_placements(grid, placed, letter_map, cand["answer"], rng)
                    for score, d, r, c, cross in placements[:3]:
                        combined = score + topic_priority_bonus(cand, used_topics) + float(
                            cand.get("_priority_score", 0.0)
                        ) * 0.4
                        options.append((combined, cand, d, r, c, cross))

                options.sort(key=lambda item: item[0], reverse=True)

                for _, cand, d, r, c, _ in options[:14]:
                    pw = PlacedWord(
                        answer=cand["answer"], direction=d, row=r, col=c, payload=cand
                    )
                    newly = self._apply_placement(grid, letter_map, pw)
                    placed.append(pw)
                    used_answers.add(cand["answer"])
                    t = cand.get("topic", "other")
                    used_topics[t] = used_topics.get(t, 0) + 1

                    if backtrack():
                        return True

                    used_topics[t] -= 1
                    used_answers.remove(cand["answer"])
                    placed.pop()
                    self._undo_placement(grid, letter_map, newly)

                return False

            if backtrack() and found_solution:
                try:
                    grid_lines, numbered_words = self._number_grid(grid, placed)
                except GridGenerationError:
                    continue
                errs = validate_grid_only(grid_lines, numbered_words)
                if not errs:
                    across = sum(1 for w in numbered_words if w["direction"] == "across")
                    down = len(numbered_words) - across
                    total_cells = sum(ch != "#" for row in grid_lines for ch in row)
                    sum_lengths = sum(len(w["answer"]) for w in numbered_words)
                    stats = {
                        "restarts": attempts,
                        "nodes_explored": total_nodes,
                        "across_count": across,
                        "down_count": down,
                        "intersections": sum_lengths - total_cells,
                        "white_cells": total_cells,
                        "fill_ratio": round(total_cells / (self.size * self.size), 3),
                        "topic_counts": dict(used_topics),
                    }
                    return grid_lines, numbered_words, stats

        raise GridGenerationError(
            f"Failed to build valid 9x9 {self.target_words}-word grid after {attempts} restarts "
            f"({total_nodes} nodes explored)"
        )
