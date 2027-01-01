"""Authoritative puzzle validation wrapping starter_files/check_puzzle.py plus Pydantic models."""
from __future__ import annotations

import importlib.util
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

from pydantic import BaseModel, Field, field_validator

import config


class SourceInfo(BaseModel):
    """News source metadata attached to a crossword entry."""

    title: str = Field(..., min_length=1)
    url: str = Field(..., min_length=8)
    published_date: str

    @field_validator("url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("Source URL must start with http:// or https://")
        return value

    @field_validator("published_date")
    @classmethod
    def validate_iso_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class WordEntry(BaseModel):
    """A single crossword word entry in the authoritative output schema."""

    id: str
    direction: Literal["across", "down"]
    row: int = Field(..., ge=1, le=config.GRID_SIZE)
    col: int = Field(..., ge=1, le=config.GRID_SIZE)
    answer: str = Field(..., min_length=config.MIN_WORD_LENGTH, max_length=config.MAX_WORD_LENGTH)
    clue: str = Field(..., min_length=3)
    topic: Literal["sports", "entertainment", "current_affairs", "other"]
    source: SourceInfo

    @field_validator("answer")
    @classmethod
    def validate_answer_upper(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Z]{3,9}", value):
            raise ValueError("Answer must be 3-9 uppercase A-Z characters")
        return value


class AttemptRecord(BaseModel):
    """Minimal attempt record matching sample_puzzle.json."""

    word: str
    guess: str


class PlayRecord(BaseModel):
    """Minimal play record matching sample_puzzle.json."""

    persona: Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]
    attempts: List[AttemptRecord]
    gave_up: bool
    words_solved: int = Field(..., ge=0, le=config.WORD_COUNT)


class PuzzleSchema(BaseModel):
    """Exact puzzle schema validated by check_puzzle.py."""

    puzzle_id: str = Field(..., min_length=1)
    news_date: str
    grid: List[str] = Field(..., min_length=config.GRID_SIZE, max_length=config.GRID_SIZE)
    words: List[WordEntry] = Field(..., min_length=config.WORD_COUNT, max_length=config.WORD_COUNT)
    plays: List[PlayRecord]

    @field_validator("news_date")
    @classmethod
    def validate_news_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


_VALIDATOR_MODULE = None


def load_starter_validator():
    """Load starter_files/check_puzzle.py dynamically without modifying it."""
    global _VALIDATOR_MODULE
    if _VALIDATOR_MODULE is None:
        spec = importlib.util.spec_from_file_location("starter_check_puzzle", config.CHECK_PUZZLE_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load starter validator from {config.CHECK_PUZZLE_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _VALIDATOR_MODULE = module
    return _VALIDATOR_MODULE


def get_authoritative_limits() -> Dict[str, int]:
    """Return persona streak limits directly from starter check_puzzle.py."""
    mod = load_starter_validator()
    return dict(mod.LIMIT)


def get_authoritative_topics() -> List[str]:
    """Return allowed topics directly from starter check_puzzle.py."""
    mod = load_starter_validator()
    return sorted(mod.TOPICS)


def clue_contains_answer(clue: str, answer: str) -> bool:
    """Apply the exact anti-leakage check from check_puzzle.py."""
    cleaned_clue = re.sub(r"[^a-z]", "", clue.lower())
    return answer.lower() in cleaned_clue


def validate_grid_only(grid: List[str], words: List[Dict[str, Any]]) -> List[str]:
    """Validate grid structure, word positions, uniqueness, and connectivity prior to player simulation."""
    errors: List[str] = []
    size = config.GRID_SIZE
    if len(grid) != size or any(len(r) != size or not re.fullmatch(r"[A-Z#]+", r) for r in grid):
        return ["grid must be 9 strings of 9 characters, A-Z or #"]

    def at(r: int, c: int) -> str:
        return grid[r][c] if 0 <= r < size and 0 <= c < size else "#"

    runs: Dict[str, Tuple[str, int, int, str]] = {}
    n = 0
    for r in range(size):
        for c in range(size):
            if at(r, c) == "#":
                continue
            starts = []
            for d, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    w, y, x = "", r, c
                    while at(y, x) != "#":
                        w += at(y, x)
                        y += dr
                        x += dc
                    starts.append((d, w))
            if starts:
                n += 1
                for d, w in starts:
                    runs[f"{n}{d[0].upper()}"] = (d, r + 1, c + 1, w)

    if len(words) != config.WORD_COUNT:
        errors.append(f"need exactly {config.WORD_COUNT} words, got {len(words)}")
    by_id = {w["id"]: w for w in words}
    if len(by_id) != len(words):
        errors.append("duplicate word id")
    if len({w["answer"] for w in words}) != len(words):
        errors.append("duplicate answer")

    listed = {k: (w["direction"], w["row"], w["col"], w["answer"]) for k, w in by_id.items()}
    for k in runs.keys() | listed.keys():
        if runs.get(k) != listed.get(k):
            errors.append(f"{k}: grid has {runs.get(k)}, words has {listed.get(k)}")

    cells = {(r, c) for r in range(size) for c in range(size) if grid[r][c] != "#"}
    seen = set()
    todo = list(cells)[:1]
    while todo:
        r, c = todo.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        todo.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])
    if seen != cells:
        errors.append("words are not all connected")

    for w in words:
        if len(w["answer"]) < config.MIN_WORD_LENGTH:
            errors.append(f"{w['id']}: answer shorter than 3 letters")
        if "clue" in w and clue_contains_answer(w["clue"], w["answer"]):
            errors.append(f"{w['id']}: clue contains the answer")
    return errors


def validate_puzzle(puzzle: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a complete puzzle dict using Pydantic AND starter_files/check_puzzle.py."""
    errors: List[str] = []
    try:
        PuzzleSchema.model_validate(puzzle)
    except Exception as exc:
        errors.append(f"schema: {exc}")

    checker = load_starter_validator()
    try:
        starter_errors = checker.check(puzzle)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        starter_errors = [f"bad format: {type(exc).__name__}: {exc}"]

    for err in starter_errors:
        if err not in errors:
            errors.append(err)
    return len(errors) == 0, errors


def validate_puzzle_file(path: Path) -> Tuple[bool, List[str]]:
    """Load and validate a puzzle JSON file with check_puzzle.py."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_puzzle(data)
