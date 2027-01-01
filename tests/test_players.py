"""Tests for isolated PlayerAgent simulation and authoritative give-up streak limits."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from agents.crossword_agent import CrosswordAgent
from agents.player_agent import PlayerAgent, simulate_all_players
from core.puzzle_validator import get_authoritative_limits, validate_puzzle
from data.demo_news_fixtures import get_demo_fixtures


def test_player_agent_refuses_answer_field():
    agent = PlayerAgent("sports_fan")
    leaked_clues = [
        {
            "id": "1A",
            "direction": "across",
            "row": 1,
            "col": 1,
            "length": 5,
            "clue": "Team race with baton",
            "topic": "sports",
            "answer": "RELAY",  # Forbidden!
        }
    ]
    with pytest.raises(ValueError, match="Answer isolation violated"):
        agent.solve(leaked_clues, check_guess=lambda wid, g: (False, None), seed=1)


def test_give_up_streak_limits_strictly_enforced():
    limits = get_authoritative_limits()
    assert limits == {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6}

    cw = CrosswordAgent()
    candidates = get_demo_fixtures("2027-01-01")
    for seed in (11, 22, 33, 44, 55):
        skeleton, meta, _ = cw.build_puzzle_skeleton(
            puzzle_id=f"p-{seed}",
            news_date="2027-01-01",
            candidates=candidates,
            strategy=config.DEFAULT_BASELINE_STRATEGY,
            seed=seed,
        )
        plays, logs = simulate_all_players(skeleton, meta, seed=seed)
        ans_map = {w["id"]: w["answer"] for w in skeleton["words"]}

        for play in plays:
            who = play["persona"]
            streak = 0
            solved = set()
            for att in play["attempts"]:
                assert streak < limits[who], f"{who} continued past streak limit {limits[who]}"
                if att["guess"] == ans_map[att["word"]]:
                    solved.add(att["word"])
                    streak = 0
                else:
                    streak += 1
            assert play["gave_up"] == (streak >= limits[who])
            assert play["words_solved"] == len(solved)

        full = dict(skeleton)
        full["plays"] = plays
        ok, errs = validate_puzzle(full)
        assert ok, f"Seed {seed} puzzle failed validator: {errs}"
        assert len(logs) == sum(len(p["attempts"]) for p in plays)


def test_personas_show_topic_specialization():
    cw = CrosswordAgent()
    candidates = get_demo_fixtures("2027-01-01")
    topic_correct = {p: {t: 0 for t in config.TOPICS} for p in config.PERSONAS}
    topic_total = {p: {t: 0 for t in config.TOPICS} for p in config.PERSONAS}

    for seed in range(100, 118):
        skeleton, meta, _ = cw.build_puzzle_skeleton(
            puzzle_id=f"spec-{seed}",
            news_date="2027-01-01",
            candidates=candidates,
            strategy=config.DEFAULT_BASELINE_STRATEGY,
            seed=seed,
        )
        _, logs = simulate_all_players(skeleton, meta, seed=seed)
        for row in logs:
            topic_total[row["persona"]][row["topic"]] += 1
            topic_correct[row["persona"]][row["topic"]] += int(row["correct"])

    sports_in_sports = topic_correct["sports_fan"]["sports"] / max(1, topic_total["sports_fan"]["sports"])
    sports_in_ca = topic_correct["sports_fan"]["current_affairs"] / max(1, topic_total["sports_fan"]["current_affairs"])
    ent_in_ent = topic_correct["entertainment_fan"]["entertainment"] / max(1, topic_total["entertainment_fan"]["entertainment"])
    ent_in_sports = topic_correct["entertainment_fan"]["sports"] / max(1, topic_total["entertainment_fan"]["sports"])
    ca_in_ca = topic_correct["current_affairs_fan"]["current_affairs"] / max(1, topic_total["current_affairs_fan"]["current_affairs"])
    ca_in_ent = topic_correct["current_affairs_fan"]["entertainment"] / max(1, topic_total["current_affairs_fan"]["entertainment"])

    assert sports_in_sports > sports_in_ca
    assert ent_in_ent > ent_in_sports
    assert ca_in_ca > ca_in_ent
