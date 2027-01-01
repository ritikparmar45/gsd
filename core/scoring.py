"""Performance scoring and metrics aggregation from real player attempt logs."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import config


def compute_round_metrics(
    puzzle: Dict[str, Any],
    rich_logs: List[Dict[str, Any]],
    word_metadata: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Compute exact per-persona, per-topic, and overall metrics from a single puzzle round."""
    word_map = {w["id"]: w for w in puzzle.get("words", [])}
    meta_map = word_metadata or {}

    persona_metrics: Dict[str, Dict[str, Any]] = {}
    topic_totals: Dict[str, Dict[str, Any]] = {
        t: {"attempts": 0, "correct": 0, "misses": 0, "time_sum": 0.0, "blank_passes": 0}
        for t in config.TOPICS
    }
    persona_topic: Dict[str, Dict[str, Dict[str, Any]]] = {
        p: {t: {"attempts": 0, "correct": 0, "misses": 0} for t in config.TOPICS}
        for p in config.PERSONAS
    }

    total_solved = 0
    total_possible = len(config.PERSONAS) * config.WORD_COUNT
    total_attempts = 0
    total_correct = 0
    total_give_ups = 0

    by_persona_logs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rich_logs:
        by_persona_logs[row["persona"]].append(row)

    for play in puzzle.get("plays", []):
        persona = play["persona"]
        solved = int(play["words_solved"])
        gave_up = bool(play["gave_up"])
        attempts = play.get("attempts", [])
        n_att = len(attempts)
        n_corr = sum(
            1
            for a in attempts
            if a["word"] in word_map and a["guess"] == word_map[a["word"]]["answer"]
        )

        p_logs = by_persona_logs.get(persona, [])
        avg_time = (
            round(sum(float(r.get("time_taken_sec", 0.0)) for r in p_logs) / len(p_logs), 2)
            if p_logs
            else 0.0
        )
        give_up_topic = None
        if gave_up and p_logs:
            last_row = p_logs[-1]
            give_up_topic = last_row.get("topic")

        persona_metrics[persona] = {
            "words_solved": solved,
            "total_words": config.WORD_COUNT,
            "solve_rate": round(solved / config.WORD_COUNT, 4),
            "attempts": n_att,
            "correct": n_corr,
            "attempt_accuracy": round(n_corr / n_att, 4) if n_att else 0.0,
            "gave_up": gave_up,
            "give_up_topic": give_up_topic,
            "avg_time_sec": avg_time,
        }

        total_solved += solved
        total_attempts += n_att
        total_correct += n_corr
        total_give_ups += int(gave_up)

        for idx, a in enumerate(attempts):
            wid = a["word"]
            if wid not in word_map:
                continue
            topic = word_map[wid]["topic"]
            is_correct = a["guess"] == word_map[wid]["answer"]
            t_sec = float(p_logs[idx].get("time_taken_sec", 0.0)) if idx < len(p_logs) else 0.0

            topic_totals[topic]["attempts"] += 1
            topic_totals[topic]["time_sum"] += t_sec
            persona_topic[persona][topic]["attempts"] += 1
            if is_correct:
                topic_totals[topic]["correct"] += 1
                persona_topic[persona][topic]["correct"] += 1
            else:
                topic_totals[topic]["misses"] += 1
                persona_topic[persona][topic]["misses"] += 1
                if not a["guess"]:
                    topic_totals[topic]["blank_passes"] += 1

    topic_metrics: Dict[str, Dict[str, Any]] = {}
    for t, vals in topic_totals.items():
        att = vals["attempts"]
        topic_metrics[t] = {
            "attempts": att,
            "correct": vals["correct"],
            "misses": vals["misses"],
            "blank_passes": vals["blank_passes"],
            "accuracy": round(vals["correct"] / att, 4) if att else None,
            "avg_time_sec": round(vals["time_sum"] / att, 2) if att else None,
        }

    pt_accuracy: Dict[str, Dict[str, float | None]] = {}
    for p in config.PERSONAS:
        pt_accuracy[p] = {}
        for t in config.TOPICS:
            att = persona_topic[p][t]["attempts"]
            pt_accuracy[p][t] = round(persona_topic[p][t]["correct"] / att, 4) if att else None

    word_count_by_topic = {t: 0 for t in config.TOPICS}
    for w in puzzle.get("words", []):
        word_count_by_topic[w["topic"]] = word_count_by_topic.get(w["topic"], 0) + 1

    avg_clue_diff = 0.0
    avg_word_diff = 0.0
    if meta_map:
        c_vals = [float(meta_map[w["id"]].get("clue_difficulty", 0.5)) for w in puzzle["words"] if w["id"] in meta_map]
        w_vals = [float(meta_map[w["id"]].get("word_difficulty", 0.5)) for w in puzzle["words"] if w["id"] in meta_map]
        avg_clue_diff = round(sum(c_vals) / len(c_vals), 3) if c_vals else 0.0
        avg_word_diff = round(sum(w_vals) / len(w_vals), 3) if w_vals else 0.0

    return {
        "puzzle_id": puzzle["puzzle_id"],
        "news_date": puzzle["news_date"],
        "overall_solve_rate": round(total_solved / total_possible, 4) if total_possible else 0.0,
        "overall_attempt_accuracy": round(total_correct / total_attempts, 4) if total_attempts else 0.0,
        "total_words_solved": total_solved,
        "total_possible_words": total_possible,
        "total_attempts": total_attempts,
        "give_up_count": total_give_ups,
        "give_up_rate": round(total_give_ups / len(config.PERSONAS), 4),
        "avg_clue_difficulty": avg_clue_diff,
        "avg_word_difficulty": avg_word_diff,
        "topic_distribution": word_count_by_topic,
        "persona_metrics": persona_metrics,
        "topic_metrics": topic_metrics,
        "persona_topic_accuracy": pt_accuracy,
    }


def aggregate_metrics(round_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Average metrics cleanly across multiple puzzle rounds."""
    if not round_list:
        return {}
    n = len(round_list)
    persona_agg: Dict[str, Dict[str, float]] = {}
    for p in config.PERSONAS:
        p_rows = [r["persona_metrics"][p] for r in round_list if p in r["persona_metrics"]]
        if not p_rows:
            continue
        pn = len(p_rows)
        persona_agg[p] = {
            "avg_solve_rate": round(sum(x["solve_rate"] for x in p_rows) / pn, 4),
            "avg_attempt_accuracy": round(sum(x["attempt_accuracy"] for x in p_rows) / pn, 4),
            "avg_words_solved": round(sum(x["words_solved"] for x in p_rows) / pn, 3),
            "give_up_rate": round(sum(1.0 if x["gave_up"] else 0.0 for x in p_rows) / pn, 4),
            "avg_time_sec": round(sum(x["avg_time_sec"] for x in p_rows) / pn, 2),
        }

    topic_agg: Dict[str, Dict[str, Any]] = {}
    for t in config.TOPICS:
        att = sum(r["topic_metrics"][t]["attempts"] for r in round_list)
        corr = sum(r["topic_metrics"][t]["correct"] for r in round_list)
        topic_agg[t] = {
            "attempts": att,
            "correct": corr,
            "accuracy": round(corr / att, 4) if att else None,
        }

    return {
        "rounds": n,
        "avg_solve_rate": round(sum(r["overall_solve_rate"] for r in round_list) / n, 4),
        "avg_attempt_accuracy": round(sum(r["overall_attempt_accuracy"] for r in round_list) / n, 4),
        "avg_words_solved_total": round(sum(r["total_words_solved"] for r in round_list) / n, 3),
        "give_up_rate": round(sum(r["give_up_rate"] for r in round_list) / n, 4),
        "avg_clue_difficulty": round(sum(r["avg_clue_difficulty"] for r in round_list) / n, 3),
        "avg_word_difficulty": round(sum(r["avg_word_difficulty"] for r in round_list) / n, 3),
        "persona_summary": persona_agg,
        "topic_summary": topic_agg,
    }
