"""Self-Learning Agent that analyzes player behavior and genuinely adapts generation parameters."""
from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Tuple

import config
from core.difficulty_engine import tier_shift
from core.llm_client import LLMClient

logger = logging.getLogger(__name__)


def _clamp(val: float, low: float, high: float) -> float:
    return round(max(low, min(high, val)), 4)


def _normalize_weights(weights: Dict[str, float], floor: float = 0.08) -> Dict[str, float]:
    """Normalize topic weights to sum to 1.0 while keeping every topic >= floor."""
    clamped = {t: max(floor, float(weights.get(t, 0.25))) for t in config.TOPICS}
    total = sum(clamped.values())
    normalized = {t: round(v / total, 4) for t, v in clamped.items()}
    # Fix tiny rounding drift on largest weight
    drift = round(1.0 - sum(normalized.values()), 4)
    if drift != 0.0:
        largest = max(normalized, key=normalized.get)
        normalized[largest] = round(normalized[largest] + drift, 4)
    return normalized


class LearningAgent:
    """Analyzes player attempt telemetry, diagnoses clue quality, and adapts GenerationStrategy."""

    def __init__(self, use_llm_explanation: bool = False):
        self.llm = LLMClient() if (use_llm_explanation and config.has_any_llm_key()) else None
        self.use_llm_explanation = bool(self.llm and self.llm.available)

    def _classify_clue(self, stats: Dict[str, Any]) -> str:
        attempts = int(stats.get("attempts", 0))
        correct = int(stats.get("correct", 0))
        wrong_counts: Dict[str, int] = stats.get("wrong_guesses", {})
        avg_time = stats.get("time_sum", 0.0) / max(1, attempts)
        acc = correct / max(1, attempts)

        if attempts < 2:
            return "insufficient_data"
        if any(cnt >= 2 for cnt in wrong_counts.values()):
            return "repeated_mistakes"
        if acc <= 0.25:
            return "too_difficult"
        if len(wrong_counts) >= 2 and acc < 0.60:
            return "ambiguous"
        if acc >= 0.95 and avg_time < 8.0:
            return "too_obvious"
        return "well_calibrated"

    def analyze_and_update(
        self,
        memory_state: Dict[str, Any],
        puzzle: Dict[str, Any],
        round_metrics: Dict[str, Any],
        rich_logs: List[Dict[str, Any]],
        word_metadata: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], Dict[str, Any], str, Dict[str, Any], Dict[str, Any]]:
        """Run one complete learning cycle on actual round logs.

        Returns:
            (updated_memory, new_strategy, explanation_markdown, param_diff, observations)
        """
        mem = copy.deepcopy(memory_state)
        old_strategy = copy.deepcopy(mem["current_strategy"])
        new_strategy = copy.deepcopy(old_strategy)

        old_version = int(old_strategy["version"])
        lr = float(old_strategy.get("learning_rate", config.LEARNING_RATE))
        target_low = float(old_strategy.get("target_accuracy_low", 0.65))
        target_high = float(old_strategy.get("target_accuracy_high", 0.85))
        target_mid = (target_low + target_high) / 2.0

        mem["puzzles_played"] = int(mem.get("puzzles_played", 0)) + 1
        mem["learning_rounds"] = int(mem.get("learning_rounds", 0)) + 1

        # 1. Update persona-wise, topic-wise, and persona×topic cumulative stats
        for p, pm in round_metrics["persona_metrics"].items():
            pa = mem["persona_accuracy"][p]
            pa["attempts"] += int(pm["attempts"])
            pa["correct"] += int(pm["correct"])
            pa["runs"] += 1
            pa["give_ups"] += int(bool(pm["gave_up"]))
            pa["accuracy"] = round(pa["correct"] / pa["attempts"], 4) if pa["attempts"] else None

            prof = new_strategy["persona_profiles"][p]
            prof["attempts"] = pa["attempts"]
            prof["correct"] = pa["correct"]
            prof["runs"] = pa["runs"]
            prof["give_ups"] = pa["give_ups"]
            prof["accuracy"] = pa["accuracy"]
            prev_ema = prof.get("accuracy_ema")
            round_acc = float(pm["attempt_accuracy"])
            prof["accuracy_ema"] = round(
                round_acc if prev_ema is None else (0.55 * round_acc + 0.45 * float(prev_ema)), 4
            )
            prev_solved = prof.get("words_solved_avg")
            ws = float(pm["words_solved"])
            prof["words_solved_avg"] = round(
                ws if prev_solved is None else (0.55 * ws + 0.45 * float(prev_solved)), 3
            )

        for t, tm in round_metrics["topic_metrics"].items():
            ta = mem["topic_accuracy"][t]
            ta["attempts"] += int(tm["attempts"])
            ta["correct"] += int(tm["correct"])
            ta["misses"] += int(tm["misses"])
            if tm["avg_time_sec"] is not None:
                ta["time_sum"] = round(ta.get("time_sum", 0.0) + tm["avg_time_sec"] * tm["attempts"], 2)
            ta["accuracy"] = round(ta["correct"] / ta["attempts"], 4) if ta["attempts"] else None

        give_up_topics: Dict[str, int] = {t: 0 for t in config.TOPICS}
        for row in rich_logs:
            p = row["persona"]
            t = row["topic"]
            pt = mem["persona_topic_accuracy"][p][t]
            pt["attempts"] += 1
            pt["correct"] += int(bool(row["correct"]))
            pt["accuracy"] = round(pt["correct"] / pt["attempts"], 4)

            p_topic = new_strategy["persona_profiles"][p]["topic_stats"][t]
            p_topic["attempts"] = pt["attempts"]
            p_topic["correct"] = pt["correct"]
            p_topic["accuracy"] = pt["accuracy"]

            if row.get("gave_up_here"):
                give_up_topics[t] = give_up_topics.get(t, 0) + 1

        # 2. Update clue-level statistics & incorrect guess patterns
        clue_stats = mem.setdefault("clue_stats", {})
        wrong_patterns = mem.setdefault("incorrect_guess_patterns", {})
        flagged_clues_this_round: List[Dict[str, Any]] = []
        tier_overrides = dict(new_strategy.get("clue_tier_overrides", {}))
        penalties = dict(new_strategy.get("flagged_clue_penalties", {}))

        word_map = {w["id"]: w for w in puzzle["words"]}
        touched_answers: set[str] = set()
        for row in rich_logs:
            ans = row.get("answer_ref") or word_map[row["word_id"]]["answer"]
            touched_answers.add(ans)
            entry = clue_stats.setdefault(
                ans,
                {
                    "topic": row["topic"],
                    "attempts": 0,
                    "correct": 0,
                    "time_sum": 0.0,
                    "last_tier": row.get("clue_tier", "medium"),
                    "wrong_guesses": {},
                    "quality_label": "insufficient_data",
                    "accuracy": None,
                },
            )
            entry["attempts"] += 1
            entry["correct"] += int(bool(row["correct"]))
            entry["time_sum"] = round(entry["time_sum"] + float(row.get("time_taken_sec", 0.0)), 2)
            entry["last_tier"] = row.get("clue_tier", entry["last_tier"])
            entry["accuracy"] = round(entry["correct"] / entry["attempts"], 4)
            if not row["correct"]:
                g = row["guess"] if row["guess"] else "<BLANK_PASS>"
                entry["wrong_guesses"][g] = entry["wrong_guesses"].get(g, 0) + 1
                wp = wrong_patterns.setdefault(ans, {})
                wp[g] = wp.get(g, 0) + 1

        for ans in sorted(touched_answers):
            st = clue_stats[ans]
            label = self._classify_clue(st)
            st["quality_label"] = label
            cur_tier = st["last_tier"]
            if label in ("too_difficult", "ambiguous", "repeated_mistakes"):
                new_tier = tier_shift(cur_tier, -1)
                tier_overrides[ans] = new_tier
                penalties[ans] = round(min(2.0, penalties.get(ans, 0.0) + (0.65 if label == "repeated_mistakes" else 0.45)), 3)
                flagged_clues_this_round.append(
                    {"answer": ans, "topic": st["topic"], "label": label, "accuracy": st["accuracy"], "action": f"clue_tier {cur_tier}->{new_tier}, penalty={penalties[ans]}"}
                )
            elif label == "too_obvious":
                new_tier = tier_shift(cur_tier, +1)
                tier_overrides[ans] = new_tier
                if ans in penalties:
                    penalties[ans] = round(max(0.0, penalties[ans] - 0.25), 3)
                flagged_clues_this_round.append(
                    {"answer": ans, "topic": st["topic"], "label": label, "accuracy": st["accuracy"], "action": f"clue_tier {cur_tier}->{new_tier}"}
                )
            elif label == "well_calibrated" and ans in penalties:
                penalties[ans] = round(max(0.0, penalties[ans] - 0.15), 3)
                if penalties[ans] == 0.0:
                    penalties.pop(ans, None)

        new_strategy["clue_tier_overrides"] = tier_overrides
        new_strategy["flagged_clue_penalties"] = penalties

        # 3. Adaptive difficulty & clue complexity update (evidence-driven, proportional to gap)
        round_acc = float(round_metrics["overall_attempt_accuracy"])
        round_give_up_rate = float(round_metrics["give_up_rate"])
        round_solve_rate = float(round_metrics["overall_solve_rate"])

        acc_gap = target_mid - round_acc  # positive => puzzle too hard; negative => too easy
        give_up_pressure = round_give_up_rate * 0.28  # strong signal to protect streaks

        old_diff = float(old_strategy["global_difficulty"])
        old_clue_c = float(old_strategy["clue_complexity"])
        old_fam = float(old_strategy["word_familiarity_target"])
        old_max_len = int(old_strategy.get("max_word_length", 9))

        if round_acc < target_low or round_give_up_rate > 0.0:
            # Make future words & clues meaningfully more accessible.
            delta_diff = -lr * (max(0.0, acc_gap) * 0.85 + give_up_pressure)
            delta_clue = -lr * (max(0.0, acc_gap) * 1.05 + give_up_pressure * 1.15)
            delta_fam = +lr * (max(0.0, acc_gap) * 0.90 + give_up_pressure)
            reason_diff = (
                f"attempt accuracy ({round_acc:.1%}) below target band ({target_low:.0%}–{target_high:.0%}) "
                f"and/or give-up rate ({round_give_up_rate:.1%}) > 0%"
            )
        elif round_acc > target_high and round_give_up_rate == 0.0:
            # Puzzle was too easy with zero give-ups: gently raise challenge.
            overshoot = round_acc - target_high
            delta_diff = +lr * overshoot * 0.65
            delta_clue = +lr * overshoot * 0.75
            delta_fam = -lr * overshoot * 0.55
            reason_diff = (
                f"attempt accuracy ({round_acc:.1%}) exceeded upper band ({target_high:.0%}) with 0 give-ups"
            )
        else:
            # Inside target sweet spot: tiny stabilization step.
            delta_diff = -lr * acc_gap * 0.20
            delta_clue = -lr * acc_gap * 0.20
            delta_fam = +lr * acc_gap * 0.20
            reason_diff = f"accuracy ({round_acc:.1%}) inside sweet spot ({target_low:.0%}–{target_high:.0%})"

        new_diff = _clamp(old_diff + delta_diff, 0.15, 0.85)
        new_clue_c = _clamp(old_clue_c + delta_clue, 0.15, 0.85)
        new_fam = _clamp(old_fam + delta_fam, 0.25, 0.92)

        # Update per-persona target profiles independently.
        for p, pm in round_metrics["persona_metrics"].items():
            prof = new_strategy["persona_profiles"][p]
            p_gap = target_mid - float(pm["attempt_accuracy"])
            p_gu = 0.22 if pm["gave_up"] else 0.0
            prof["target_difficulty"] = _clamp(float(prof["target_difficulty"]) - lr * (p_gap * 0.7 + p_gu), 0.15, 0.85)
            prof["preferred_clue_complexity"] = _clamp(
                float(prof["preferred_clue_complexity"]) - lr * (p_gap * 0.85 + p_gu), 0.15, 0.85
            )

        # Check whether long words (7+ letters) fail disproportionately compared to shorter words.
        long_rows = [r for r in rich_logs if len(r.get("answer_ref", "")) >= 7]
        short_rows = [r for r in rich_logs if len(r.get("answer_ref", "")) <= 5]
        long_acc = (sum(r["correct"] for r in long_rows) / len(long_rows)) if long_rows else None
        short_acc = (sum(r["correct"] for r in short_rows) / len(short_rows)) if short_rows else None
        new_max_len = old_max_len
        if long_acc is not None and short_acc is not None and long_acc < short_acc - 0.22 and round_give_up_rate > 0:
            new_max_len = max(6, old_max_len - 1)
        elif round_acc > target_high and old_max_len < 9:
            new_max_len = min(9, old_max_len + 1)

        # 4. Equity-aware topic weight adaptation
        # Core persona topics (sports, entertainment, current_affairs) keep all 3 personas anchored,
        # while topics causing excessive misses/give-ups shrink gently toward balanced representation.
        old_tw = dict(old_strategy["topic_weights"])
        proposed_tw = dict(old_tw)
        topic_reasons: Dict[str, str] = {}
        persona_topics = {"sports", "entertainment", "current_affairs"}

        for t in config.TOPICS:
            tm = round_metrics["topic_metrics"][t]
            t_acc = tm["accuracy"]
            gu_hits = give_up_topics.get(t, 0)
            if t_acc is None:
                continue
            adj = 0.0
            parts = []
            # If a topic triggered give-ups, trim its weight slightly.
            if gu_hits > 0:
                adj -= 0.045 * gu_hits
                parts.append(f"triggered {gu_hits} give-up(s)")
            # General 'other' topic has no dedicated persona specialist, so over-weighting it hurts streaks.
            if t == "other" and t_acc < 0.65:
                adj -= lr * (0.65 - t_acc) * 0.30
                parts.append(f"low non-specialist accuracy ({t_acc:.0%})")
            # If a core persona topic is under-weighted while weak overall, lift it toward ~0.29 balance.
            if t in persona_topics and old_tw[t] < 0.29:
                boost = lr * (0.29 - old_tw[t]) * 0.70
                adj += boost
                parts.append("rebalancing toward equal persona anchor coverage")
            elif t in persona_topics and t_acc < 0.50 and gu_hits == 0:
                adj += 0.015
                parts.append(f"supporting struggling core topic ({t_acc:.0%})")

            proposed_tw[t] = max(0.08, old_tw[t] + adj)
            if parts:
                topic_reasons[t] = "; ".join(parts)

        new_tw = _normalize_weights(proposed_tw, floor=0.08)

        new_strategy["version"] = old_version + 1
        new_strategy["label"] = f"adaptive_v{old_version + 1}"
        new_strategy["global_difficulty"] = new_diff
        new_strategy["clue_complexity"] = new_clue_c
        new_strategy["word_familiarity_target"] = new_fam
        new_strategy["max_word_length"] = new_max_len
        new_strategy["topic_weights"] = new_tw

        # Build explicit parameter diff
        param_diff = {
            "global_difficulty": {"old": old_diff, "new": new_diff, "delta": round(new_diff - old_diff, 4)},
            "clue_complexity": {"old": old_clue_c, "new": new_clue_c, "delta": round(new_clue_c - old_clue_c, 4)},
            "word_familiarity_target": {"old": old_fam, "new": new_fam, "delta": round(new_fam - old_fam, 4)},
            "max_word_length": {"old": old_max_len, "new": new_max_len, "delta": new_max_len - old_max_len},
            "topic_weights": {
                t: {"old": old_tw[t], "new": new_tw[t], "delta": round(new_tw[t] - old_tw[t], 4)}
                for t in config.TOPICS
            },
            "clue_tier_overrides_count": len(tier_overrides),
            "flagged_clues": flagged_clues_this_round,
        }

        observations = {
            "puzzle_id": puzzle["puzzle_id"],
            "overall_attempt_accuracy": round_acc,
            "overall_solve_rate": round_solve_rate,
            "give_up_rate": round_give_up_rate,
            "give_up_topics": give_up_topics,
            "persona_summary": {
                p: {
                    "words_solved": pm["words_solved"],
                    "attempt_accuracy": pm["attempt_accuracy"],
                    "gave_up": pm["gave_up"],
                    "give_up_topic": pm.get("give_up_topic"),
                }
                for p, pm in round_metrics["persona_metrics"].items()
            },
            "topic_accuracy": {t: round_metrics["topic_metrics"][t]["accuracy"] for t in config.TOPICS},
            "long_word_accuracy": round(long_acc, 4) if long_acc is not None else None,
            "short_word_accuracy": round(short_acc, 4) if short_acc is not None else None,
            "difficulty_reason": reason_diff,
            "topic_reasons": topic_reasons,
            "flagged_clues": flagged_clues_this_round,
        }

        explanation = self._build_explanation(
            old_version=old_version,
            new_version=new_strategy["version"],
            observations=observations,
            param_diff=param_diff,
        )

        # Persist into memory state
        mem["current_strategy"] = new_strategy
        mem.setdefault("strategy_history", []).append(copy.deepcopy(new_strategy))
        mem["difficulty_preferences"] = {
            "global_difficulty": new_diff,
            "clue_complexity": new_clue_c,
            "word_familiarity_target": new_fam,
            "max_word_length": new_max_len,
        }
        mem.setdefault("learning_history", []).append(
            {
                "puzzle_id": puzzle["puzzle_id"],
                "old_version": old_version,
                "new_version": new_strategy["version"],
                "observations": observations,
                "diff": param_diff,
                "explanation": explanation,
            }
        )

        return mem, new_strategy, explanation, param_diff, observations

    def _build_explanation(
        self,
        old_version: int,
        new_version: int,
        observations: Dict[str, Any],
        param_diff: Dict[str, Any],
    ) -> str:
        """Produce a concise, concrete explainability report for this learning cycle."""
        lines = [
            f"### Learning Cycle: v{old_version} → v{new_version} (`{observations['puzzle_id']}`)",
            "",
            "**1. What the Agent Observed**",
            f"- Overall solve rate: **{observations['overall_solve_rate']:.1%}** | "
            f"Attempt accuracy: **{observations['overall_attempt_accuracy']:.1%}** | "
            f"Give-up rate: **{observations['give_up_rate']:.1%}**",
        ]
        for p, ps in observations["persona_summary"].items():
            gu_note = f" — gave up on `{ps['give_up_topic']}`" if ps["gave_up"] else " — finished without giving up"
            lines.append(
                f"- `{p}`: {ps['words_solved']}/8 solved ({ps['attempt_accuracy']:.1%} attempt accuracy){gu_note}"
            )
        topic_bits = [
            f"`{t}`: {acc:.0%}" if acc is not None else f"`{t}`: n/a"
            for t, acc in observations["topic_accuracy"].items()
        ]
        lines.append("- Topic accuracy: " + ", ".join(topic_bits))

        lines.extend(["", "**2. What Changed & Why**", f"- Reason: {observations['difficulty_reason']}"])
        for key in ("global_difficulty", "clue_complexity", "word_familiarity_target", "max_word_length"):
            d = param_diff[key]
            lines.append(f"- `{key}`: `{d['old']}` → `{d['new']}` (Δ `{d['delta']:+}`)")
        tw_parts = [
            f"`{t}` {d['old']:.3f}→{d['new']:.3f} ({d['delta']:+.3f})"
            for t, d in param_diff["topic_weights"].items()
        ]
        lines.append("- `topic_weights`: " + ", ".join(tw_parts))
        if observations["flagged_clues"]:
            lines.append(
                f"- Flagged clues updated ({len(observations['flagged_clues'])}): "
                + "; ".join(
                    f"`{c['answer']}` ({c['label']}, {c['action']})"
                    for c in observations["flagged_clues"][:6]
                )
            )

        lines.extend(
            [
                "",
                "**3. How the Next Puzzle Will Differ**",
                "- Higher word familiarity and calibrated clue complexity shift borderline words into clearer tiers.",
                "- Rebalanced topic weights give each persona reliable early anchor clues to reduce streak give-ups.",
            ]
        )
        base_report = "\n".join(lines)

        if self.use_llm_explanation and self.llm is not None:
            prompt = (
                "Summarize this crossword agent learning update in 2 crisp executive sentences "
                "citing only the provided numbers (do not invent any numbers):\n"
                f"{base_report}"
            )
            summary = self.llm.generate_text(prompt, temperature=0.3, max_tokens=512)
            if summary:
                return f"**AI Summary ({self.llm.provider.capitalize()}):** {summary}\n\n{base_report}"
        return base_report
