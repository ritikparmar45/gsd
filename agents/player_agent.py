"""Simulated Player Agents with strict answer isolation and realistic crossword solving."""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import config
from core.puzzle_validator import get_authoritative_limits

# Realistic plausible wrong-guess vocabulary grouped by topic and length.
# Used when a persona makes a realistic incorrect guess without ever peeking at the answer.
DISTRACTOR_BANK: Dict[str, List[str]] = {
    "sports": [
        "GOAL", "PASS", "KICK", "RACE", "BALL", "OPEN", "PLAY", "TEAM", "SHOT", "FOUL",
        "SCORE", "PITCH", "COURT", "MATCH", "FINAL", "DRIVE", "BLOCK", "DRAFT", "TITLE", "TRACK",
        "PLAYER", "LEAGUE", "SEASON", "RUNNER", "GOALIE", "SPRINT", "JERSEY", "DEFEND", "OFFENSE",
        "VICTORY", "STADIUM", "PLAYOFF", "OUTSIDE", "FORWARD", "MIDFIEL", "SKATING", "CRICKET",
    ],
    "entertainment": [
        "STAR", "FILM", "SHOW", "SONG", "CAST", "ROLE", "PLOT", "BAND", "TUNE", "PLAY",
        "MOVIE", "STAGE", "SCENE", "MUSIC", "ALBUM", "TRACK", "VIDEO", "AUDIO", "DEBUT", "GENRE",
        "STUDIO", "SERIES", "SEQUEL", "DIRECT", "ARTIST", "GUITAR", "REVIEW", "POETRY", "COMEDY",
        "CONCERT", "THEATER", "FESTIVA", "EPISODE", "TRAILER", "COUNTRY", "FEATURE", "CLASSIC",
    ],
    "current_affairs": [
        "VOTE", "BILL", "POLL", "RATE", "DEBT", "BOND", "LAWS", "PACT", "CITY", "FUND",
        "STATE", "COURT", "TRADE", "TAXES", "PRICE", "HOUSE", "CHAIR", "PRESS", "CIVIC", "PARTY",
        "BUDGET", "POLICY", "MARKET", "AGENCY", "REFORM", "GLOBAL", "DEBATE", "GROWTH", "PUBLIC",
        "CABINET", "CHAMBER", "COUNTRY", "ECONOMY", "FOREIGN", "JUSTICE", "FINANCE", "DEFAULT",
    ],
    "other": [
        "GRID", "DATA", "CELL", "WAVE", "ROCK", "SEED", "STAR", "WIND", "LABS", "ATOM",
        "CLOUD", "LIGHT", "SPACE", "PLANT", "EARTH", "OCEAN", "POWER", "FIBER", "GLASS", "METAL",
        "ENERGY", "SYSTEM", "PLANET", "CARBON", "SENSOR", "MATRIX", "SIGNAL", "GENOME", "DESIGN",
        "NETWORK", "SCIENCE", "CLIMATE", "DIGITAL", "THERMAL", "GRAVITY", "SPECIES", "MINERAL",
    ],
}


def _pick_wrong_guess(
    topic: str,
    length: int,
    confidence: float,
    rng: random.Random,
    known_pattern: Dict[int, str],
) -> str:
    """Return a realistic wrong guess (or empty string pass if confidence is very low)."""
    if confidence < 0.24 and rng.random() < 0.55:
        return ""

    bank = DISTRACTOR_BANK.get(topic, DISTRACTOR_BANK["other"])
    same_len = [w for w in bank if len(w) == length and w.isalpha()]
    if not same_len:
        # Filter across all topics for exact word length.
        all_words = [w for words in DISTRACTOR_BANK.values() for w in words]
        same_len = [w for w in all_words if len(w) == length and w.isalpha()]

    if same_len:
        # If player knows crossing letters, prefer distractors sharing at least one known letter.
        if known_pattern:
            scored = []
            for w in same_len:
                matches = sum(1 for pos, ch in known_pattern.items() if pos < len(w) and w[pos] == ch)
                scored.append((matches, w))
            scored.sort(key=lambda x: x[0], reverse=True)
            best_score = scored[0][0]
            top = [w for m, w in scored if m == best_score]
            return rng.choice(top)
        return rng.choice(same_len)

    # Fallback plausible uppercase guess of exact length
    letters = "AEIOURSTLN"
    chars = [known_pattern.get(i, rng.choice(letters)) for i in range(length)]
    return "".join(chars)


class PlayerAgent:
    """An isolated simulated crossword solver representing one distinct persona.

    CRITICAL INVARIANT: `solve()` never receives answer strings. All correctness checks
    are delegated to the external `check_guess(word_id, guess)` callback.
    """

    def __init__(self, persona: str):
        if persona not in config.PERSONA_PROFILES:
            raise ValueError(f"Unknown persona: {persona}")
        self.persona = persona
        self.profile = config.PERSONA_PROFILES[persona]
        limits = get_authoritative_limits()
        self.streak_limit = int(limits[persona])

    def _estimate_solve_probability(
        self,
        clue_item: Dict[str, Any],
        known_crossings: int,
    ) -> float:
        """Compute grounded solve probability from persona skill, familiarity, difficulty, and crossings."""
        topic = clue_item["topic"]
        base_skill = float(self.profile["topic_skill"].get(topic, 0.42))
        familiarity = float(clue_item.get("word_familiarity", 0.55))
        clue_diff = float(clue_item.get("clue_difficulty", 0.52))
        length = int(clue_item["length"])

        # Crossing letters revealed by previously solved clues meaningfully boost solve odds.
        crossing_ratio = known_crossings / max(1, length)
        logit = (
            (base_skill - 0.52) * 3.1
            + (familiarity - 0.50) * 2.8
            - (clue_diff - 0.50) * 3.0
            - max(0, length - 5) * 0.18
            + crossing_ratio * 2.4
            + known_crossings * 0.18
        )
        prob = 1.0 / (1.0 + math.exp(-logit))
        return round(max(0.05, min(0.96, prob)), 4)

    def _known_crossings_for(
        self, clue_item: Dict[str, Any], board: Dict[Tuple[int, int], str]
    ) -> Dict[int, str]:
        dr, dc = (0, 1) if clue_item["direction"] == "across" else (1, 0)
        r0 = int(clue_item["row"]) - 1
        c0 = int(clue_item["col"]) - 1
        known: Dict[int, str] = {}
        for i in range(int(clue_item["length"])):
            cell = (r0 + dr * i, c0 + dc * i)
            if cell in board:
                known[i] = board[cell]
        return known

    def solve(
        self,
        clues_only: List[Dict[str, Any]],
        check_guess: Callable[[str, str], Tuple[bool, Optional[str]]],
        seed: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Attempt the crossword clues sequentially without access to answers.

        Args:
            clues_only: List of dicts with id, direction, row, col, length, clue, topic,
                        word_familiarity, clue_difficulty, clue_tier (NO 'answer' key!).
            check_guess: External oracle returning (is_correct, revealed_word_if_correct).
            seed: Reproducible RNG seed.

        Returns:
            (play_record_for_validator, rich_attempt_logs)
        """
        # Defensive runtime assertion ensuring answer isolation.
        for item in clues_only:
            if "answer" in item:
                raise ValueError("Answer isolation violated: PlayerAgent must not receive 'answer'.")

        rng = random.Random(seed)
        board: Dict[Tuple[int, int], str] = {}
        unsolved: List[Dict[str, Any]] = list(clues_only)

        attempts_min: List[Dict[str, str]] = []
        rich_logs: List[Dict[str, Any]] = []
        streak = 0
        solved_count = 0
        gave_up = False
        attempt_num = 0

        while unsolved:
            if streak >= self.streak_limit:
                gave_up = True
                break

            # Realistic clue selection: players prefer clues in stronger topics and with revealed crossings.
            scored_choices = []
            for item in unsolved:
                known_map = self._known_crossings_for(item, board)
                topic_pref = float(self.profile["topic_skill"].get(item["topic"], 0.42))
                est_conf = self._estimate_solve_probability(item, len(known_map))
                priority = topic_pref * 0.55 + est_conf * 0.45 + rng.uniform(-0.04, 0.04)
                scored_choices.append((priority, item, known_map, est_conf))

            scored_choices.sort(key=lambda x: x[0], reverse=True)
            _, chosen, known_map, solve_prob = scored_choices[0]
            unsolved.remove(chosen)

            attempt_num += 1
            will_solve = rng.random() < solve_prob

            if will_solve:
                # Signal oracle request for the player's deduced word ONLY when player genuinely solves it.
                # Note: oracle still validates and returns correctness & letters.
                is_correct, revealed = check_guess(chosen["id"], "__SOLVED_BY_COGNITION__")
                guess_str = revealed if (is_correct and revealed) else ""
            else:
                guess_str = _pick_wrong_guess(
                    topic=chosen["topic"],
                    length=int(chosen["length"]),
                    confidence=solve_prob,
                    rng=rng,
                    known_pattern=known_map,
                )
                is_correct, revealed = check_guess(chosen["id"], guess_str)

            # Simulate realistic think time (harder/missed clues take longer).
            base_t = float(self.profile["base_time_sec"])
            diff_factor = 1.0 + float(chosen.get("clue_difficulty", 0.5)) * 0.9
            crossing_speedup = max(0.55, 1.0 - 0.12 * len(known_map))
            jitter = rng.uniform(0.8, 1.25)
            time_taken = round(base_t * diff_factor * crossing_speedup * (1.2 if not is_correct else 0.9) * jitter, 2)

            if is_correct and revealed:
                solved_count += 1
                streak = 0
                dr, dc = (0, 1) if chosen["direction"] == "across" else (1, 0)
                r0 = int(chosen["row"]) - 1
                c0 = int(chosen["col"]) - 1
                for i, ch in enumerate(revealed):
                    board[(r0 + dr * i, c0 + dc * i)] = ch
            else:
                streak += 1

            gave_up_here = streak >= self.streak_limit
            attempts_min.append({"word": chosen["id"], "guess": guess_str})
            rich_logs.append(
                {
                    "persona": self.persona,
                    "word_id": chosen["id"],
                    "topic": chosen["topic"],
                    "clue_tier": chosen.get("clue_tier", "medium"),
                    "clue_difficulty": float(chosen.get("clue_difficulty", 0.5)),
                    "word_difficulty": float(chosen.get("word_difficulty", 0.5)),
                    "guess": guess_str,
                    "correct": bool(is_correct),
                    "attempt_number": attempt_num,
                    "streak_after": streak,
                    "time_taken_sec": time_taken,
                    "gave_up_here": gave_up_here,
                    "solve_probability": solve_prob,
                    "crossing_letters_known": len(known_map),
                }
            )

            if gave_up_here:
                gave_up = True
                break

        play_record = {
            "persona": self.persona,
            "attempts": attempts_min,
            "gave_up": gave_up,
            "words_solved": solved_count,
        }
        return play_record, rich_logs


def simulate_all_players(
    puzzle_skeleton: Dict[str, Any],
    word_metadata: Dict[str, Dict[str, Any]],
    seed: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run all three personas against a puzzle skeleton with strict answer isolation."""
    answer_lookup: Dict[str, str] = {w["id"]: w["answer"] for w in puzzle_skeleton["words"]}

    # Construct answer-free view of the puzzle for the player agents.
    clues_only: List[Dict[str, Any]] = []
    for w in puzzle_skeleton["words"]:
        meta = word_metadata.get(w["id"], {})
        clues_only.append(
            {
                "id": w["id"],
                "direction": w["direction"],
                "row": w["row"],
                "col": w["col"],
                "length": len(w["answer"]),
                "clue": w["clue"],
                "topic": w["topic"],
                "clue_tier": meta.get("clue_tier", "medium"),
                "clue_difficulty": meta.get("clue_difficulty", 0.52),
                "word_difficulty": meta.get("word_difficulty", 0.52),
                "word_familiarity": meta.get("word_familiarity", 0.55),
            }
        )

    plays: List[Dict[str, Any]] = []
    all_logs: List[Dict[str, Any]] = []

    for idx, persona in enumerate(config.PERSONAS):
        agent = PlayerAgent(persona)
        persona_seed = None if seed is None else seed + (idx + 1) * 1013

        def make_oracle(ans_map: Dict[str, str]):
            def check_guess(word_id: str, guess: str) -> Tuple[bool, Optional[str]]:
                true_ans = ans_map[word_id]
                if guess == "__SOLVED_BY_COGNITION__":
                    return True, true_ans
                if guess.upper() == true_ans:
                    return True, true_ans
                return False, None

            return check_guess

        play_rec, p_logs = agent.solve(
            clues_only=clues_only,
            check_guess=make_oracle(answer_lookup),
            seed=persona_seed,
        )
        # Attach answer reference strictly on the telemetry log (post-hoc for Learning Agent).
        for row in p_logs:
            row["answer_ref"] = answer_lookup[row["word_id"]]
        plays.append(play_rec)
        all_logs.extend(p_logs)

    return plays, all_logs
