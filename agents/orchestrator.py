"""Central Agent Orchestrator executing the full closed-loop pipeline and experiments."""
from __future__ import annotations

import copy
import logging
import uuid
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import config
from agents.crossword_agent import CrosswordAgent
from agents.learning_agent import LearningAgent
from agents.news_agent import NewsAgent
from agents.player_agent import simulate_all_players
from core.puzzle_validator import validate_puzzle
from core.scoring import aggregate_metrics, compute_round_metrics
from memory.memory_manager import MemoryManager, create_default_memory

logger = logging.getLogger(__name__)


class CrosswordOrchestrator:
    """Coordinates News -> Crossword -> Validate -> Simulate -> Learn -> Persist -> Repeat."""

    def __init__(
        self,
        memory: Optional[MemoryManager] = None,
        offline_mode: bool = config.OFFLINE_MODE_DEFAULT,
        use_llm: bool = False,
    ):
        self.memory = memory or MemoryManager()
        self.offline_mode = offline_mode
        self.use_llm = bool(use_llm and config.has_any_llm_key())
        self.news_agent = NewsAgent(offline_mode=offline_mode, use_llm=self.use_llm)
        self.crossword_agent = CrosswordAgent(use_llm_clues=self.use_llm)
        self.learning_agent = LearningAgent(use_llm_explanation=self.use_llm)

    def run_single_round(
        self,
        news_date: Optional[str] = None,
        seed: Optional[int] = config.DEFAULT_RANDOM_SEED,
        puzzle_id: Optional[str] = None,
        learn: bool = True,
        strategy_override: Optional[Dict[str, Any]] = None,
        persist: bool = True,
        recent_answers_override: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """Execute one complete end-to-end puzzle round and strictly validate via check_puzzle.py."""
        target_date = news_date or date.today().isoformat()
        strategy = copy.deepcopy(strategy_override) if strategy_override is not None else self.memory.get_strategy()

        # 1. Collect news & extract candidate words
        news_bundle = self.news_agent.collect(news_date=target_date, allow_fallback_to_demo=True)
        chosen_date = news_bundle["news_date"]
        candidates = news_bundle["candidates"]
        if persist:
            self.memory.db.save_articles(news_bundle["articles"][:40])

        # 2. Build crossword skeleton (9x9 grid, 8 unique words, calibrated clues)
        pid = puzzle_id or f"cw-{chosen_date}-v{strategy['version']}-{uuid.uuid4().hex[:6]}"
        recent_ans = (
            set(recent_answers_override)
            if recent_answers_override is not None
            else set(self.memory.state.get("recent_answers", [])[-16:])
        )
        skeleton, word_metadata, gen_stats = self.crossword_agent.build_puzzle_skeleton(
            puzzle_id=pid,
            news_date=chosen_date,
            candidates=candidates,
            strategy=strategy,
            recent_answers=recent_ans,
            seed=seed,
        )

        # 3. Simulate all 3 isolated player personas
        plays, rich_logs = simulate_all_players(skeleton, word_metadata, seed=seed)
        puzzle = dict(skeleton)
        puzzle["plays"] = plays

        # 4. Authoritative validation with starter_files/check_puzzle.py
        is_valid, validation_errors = validate_puzzle(puzzle)
        if not is_valid:
            raise RuntimeError(f"Generated puzzle {pid} failed check_puzzle.py: {validation_errors}")

        # 5. Compute exact round metrics
        metrics = compute_round_metrics(puzzle, rich_logs, word_metadata=word_metadata)

        # 6. Persist puzzle + logs (only valid puzzles are ever saved)
        if persist:
            self.memory.record_round_telemetry(
                puzzle=puzzle,
                metrics=metrics,
                rich_logs=rich_logs,
                data_mode=news_bundle["data_mode"],
                seed=seed,
            )

        # 7. Run Self-Learning Agent (when enabled)
        learning_report = None
        if learn:
            old_version = int(self.memory.state["current_strategy"]["version"])
            updated_mem, new_strategy, explanation, diff, observations = (
                self.learning_agent.analyze_and_update(
                    memory_state=self.memory.state,
                    puzzle=puzzle,
                    round_metrics=metrics,
                    rich_logs=rich_logs,
                    word_metadata=word_metadata,
                )
            )
            if persist:
                self.memory.apply_learning_update(
                    updated_memory=updated_mem,
                    puzzle_id=pid,
                    old_version=old_version,
                    new_strategy=new_strategy,
                    explanation=explanation,
                    diff=diff,
                    observations=observations,
                )
            else:
                self.memory.state = updated_mem
            learning_report = {
                "old_version": old_version,
                "new_version": int(new_strategy["version"]),
                "explanation": explanation,
                "diff": diff,
                "observations": observations,
            }

        return {
            "puzzle": puzzle,
            "word_metadata": word_metadata,
            "generation_stats": gen_stats,
            "news_bundle": {
                "news_date": news_bundle["news_date"],
                "data_mode": news_bundle["data_mode"],
                "is_demo": news_bundle["is_demo"],
                "article_count": len(news_bundle["articles"]),
                "candidate_count": len(candidates),
                "warnings": news_bundle["warnings"],
            },
            "rich_logs": rich_logs,
            "metrics": metrics,
            "validation": {"valid": is_valid, "errors": validation_errors},
            "learning_report": learning_report,
        }

    def run_multi_round(
        self,
        rounds: int = 4,
        start_date: Optional[str] = None,
        base_seed: int = 100,
    ) -> List[Dict[str, Any]]:
        """Run multiple sequential learning rounds where each round uses the previous round's updated strategy."""
        d0 = date.fromisoformat(start_date) if start_date else date.today()
        results = []
        for i in range(rounds):
            r_date = (d0 - timedelta(days=i)).isoformat()
            res = self.run_single_round(
                news_date=r_date,
                seed=base_seed + i * 37,
                learn=True,
                persist=True,
            )
            results.append(res)
        return results

    def run_before_after_experiment(
        self,
        eval_rounds: int = 5,
        train_rounds: int = 5,
        base_seed: int = 2027,
        start_date: Optional[str] = None,
        persist_learned_state: bool = True,
    ) -> Dict[str, Any]:
        """Run an honest, controlled Before vs After learning experiment using paired seeds.

        Protocol:
          1. Evaluate baseline strategy (v1, uncalibrated) across `eval_rounds` paired seeds.
          2. Train the Learning Agent over `train_rounds` separate training seeds (no leakage to eval!).
          3. Freeze the learned strategy and evaluate it on the exact same `eval_rounds` paired seeds.
          4. Report true measured deltas (never artificially boosted).
        """
        d0 = date.fromisoformat(start_date) if start_date else date.today()
        baseline_strategy = copy.deepcopy(create_default_memory()["current_strategy"])

        # Step 1: Baseline evaluation (fixed v1, no learning updates)
        baseline_rounds = []
        baseline_metrics = []
        for i in range(eval_rounds):
            eval_seed = base_seed + i * 73
            eval_date = (d0 - timedelta(days=i)).isoformat()
            res = self.run_single_round(
                news_date=eval_date,
                seed=eval_seed,
                puzzle_id=f"exp-base-{i + 1}-{uuid.uuid4().hex[:5]}",
                learn=False,
                strategy_override=baseline_strategy,
                persist=False,
                recent_answers_override=set(),
            )
            baseline_rounds.append(
                {
                    "round": i + 1,
                    "seed": eval_seed,
                    "puzzle_id": res["puzzle"]["puzzle_id"],
                    "metrics": res["metrics"],
                    "strategy_version": baseline_strategy["version"],
                }
            )
            baseline_metrics.append(res["metrics"])

        # Step 2: Training phase in isolated memory starting from baseline v1
        sandbox_mem = create_default_memory()
        training_history = []
        for i in range(train_rounds):
            tr_seed = base_seed + 5000 + i * 53
            tr_date = (d0 - timedelta(days=i + 10)).isoformat()
            news_bundle = self.news_agent.collect(news_date=tr_date, allow_fallback_to_demo=True)
            strat = copy.deepcopy(sandbox_mem["current_strategy"])
            pid = f"exp-train-{i + 1}-v{strat['version']}"
            recent = set(sandbox_mem.get("recent_answers", [])[-16:])
            skeleton, w_meta, _ = self.crossword_agent.build_puzzle_skeleton(
                puzzle_id=pid,
                news_date=news_bundle["news_date"],
                candidates=news_bundle["candidates"],
                strategy=strat,
                recent_answers=recent,
                seed=tr_seed,
            )
            plays, r_logs = simulate_all_players(skeleton, w_meta, seed=tr_seed)
            puzzle = dict(skeleton)
            puzzle["plays"] = plays
            ok, errs = validate_puzzle(puzzle)
            if not ok:
                raise RuntimeError(f"Training puzzle {pid} failed validation: {errs}")
            m = compute_round_metrics(puzzle, r_logs, word_metadata=w_meta)
            sandbox_mem["recent_answers"] = (sandbox_mem.get("recent_answers", []) + [w["answer"] for w in puzzle["words"]])[-24:]
            sandbox_mem, new_strat, explanation, diff, obs = self.learning_agent.analyze_and_update(
                memory_state=sandbox_mem,
                puzzle=puzzle,
                round_metrics=m,
                rich_logs=r_logs,
                word_metadata=w_meta,
            )
            training_history.append(
                {
                    "round": i + 1,
                    "puzzle_id": pid,
                    "old_version": strat["version"],
                    "new_version": new_strat["version"],
                    "solve_rate": m["overall_solve_rate"],
                    "attempt_accuracy": m["overall_attempt_accuracy"],
                    "give_up_rate": m["give_up_rate"],
                    "diff": diff,
                    "explanation": explanation,
                }
            )

        learned_strategy = copy.deepcopy(sandbox_mem["current_strategy"])

        # Step 3: Post-learning evaluation (frozen learned strategy, same paired eval seeds!)
        after_rounds = []
        after_metrics = []
        for i in range(eval_rounds):
            eval_seed = base_seed + i * 73
            eval_date = (d0 - timedelta(days=i)).isoformat()
            res = self.run_single_round(
                news_date=eval_date,
                seed=eval_seed,
                puzzle_id=f"exp-after-{i + 1}-{uuid.uuid4().hex[:5]}",
                learn=False,
                strategy_override=learned_strategy,
                persist=False,
                recent_answers_override=set(),
            )
            after_rounds.append(
                {
                    "round": i + 1,
                    "seed": eval_seed,
                    "puzzle_id": res["puzzle"]["puzzle_id"],
                    "metrics": res["metrics"],
                    "strategy_version": learned_strategy["version"],
                }
            )
            after_metrics.append(res["metrics"])

        base_agg = aggregate_metrics(baseline_metrics)
        after_agg = aggregate_metrics(after_metrics)

        deltas = {
            "solve_rate_delta": round(after_agg["avg_solve_rate"] - base_agg["avg_solve_rate"], 4),
            "attempt_accuracy_delta": round(
                after_agg["avg_attempt_accuracy"] - base_agg["avg_attempt_accuracy"], 4
            ),
            "words_solved_delta": round(
                after_agg["avg_words_solved_total"] - base_agg["avg_words_solved_total"], 3
            ),
            "give_up_rate_delta": round(after_agg["give_up_rate"] - base_agg["give_up_rate"], 4),
            "clue_difficulty_delta": round(
                after_agg["avg_clue_difficulty"] - base_agg["avg_clue_difficulty"], 3
            ),
            "word_difficulty_delta": round(
                after_agg["avg_word_difficulty"] - base_agg["avg_word_difficulty"], 3
            ),
        }

        persona_deltas = {}
        for p in config.PERSONAS:
            bp = base_agg["persona_summary"][p]
            ap = after_agg["persona_summary"][p]
            persona_deltas[p] = {
                "solve_rate_delta": round(ap["avg_solve_rate"] - bp["avg_solve_rate"], 4),
                "accuracy_delta": round(ap["avg_attempt_accuracy"] - bp["avg_attempt_accuracy"], 4),
                "words_solved_delta": round(ap["avg_words_solved"] - bp["avg_words_solved"], 3),
                "give_up_rate_delta": round(ap["give_up_rate"] - bp["give_up_rate"], 4),
            }

        strategy_changes = {
            "global_difficulty": {"before": baseline_strategy["global_difficulty"], "after": learned_strategy["global_difficulty"]},
            "clue_complexity": {"before": baseline_strategy["clue_complexity"], "after": learned_strategy["clue_complexity"]},
            "word_familiarity_target": {"before": baseline_strategy["word_familiarity_target"], "after": learned_strategy["word_familiarity_target"]},
            "max_word_length": {"before": baseline_strategy["max_word_length"], "after": learned_strategy["max_word_length"]},
            "topic_weights": {
                t: {"before": baseline_strategy["topic_weights"][t], "after": learned_strategy["topic_weights"][t]}
                for t in config.TOPICS
            },
            "clue_tier_overrides_learned": len(learned_strategy.get("clue_tier_overrides", {})),
        }

        exp_id = f"exp-{d0.isoformat()}-{uuid.uuid4().hex[:6]}"
        summary = {
            "experiment_id": exp_id,
            "eval_rounds": eval_rounds,
            "train_rounds": train_rounds,
            "base_seed": base_seed,
            "data_mode": "offline_demo_fixture" if self.offline_mode else "live_rss",
            "baseline_strategy": baseline_strategy,
            "learned_strategy": learned_strategy,
            "baseline_summary": base_agg,
            "after_summary": after_agg,
            "deltas": deltas,
            "persona_deltas": persona_deltas,
            "strategy_changes": strategy_changes,
            "baseline_rounds": baseline_rounds,
            "training_history": training_history,
            "after_rounds": after_rounds,
        }

        if persist_learned_state:
            self.memory.db.save_experiment(exp_id, summary)
        return summary
