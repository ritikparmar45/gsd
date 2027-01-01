# dubdub AI News Crossword Generator with Self-Learning Agents

An end-to-end multi-agent AI system that collects news articles, constructs valid 9×9 (8-word) crosswords via constraint-based backtracking, simulates three isolated player personas, analyzes their mistakes and successes, persists structured memory across restarts, and adapts future puzzle generation strategies based on measurable evidence.

---

## Architecture

```text
Collect News (NewsAgent)
        ↓
Extract Answers & Tiered Clues (NewsAgent + ClueGenerator)
        ↓
Build 9×9, 8-Word Grid (CrosswordAgent / Backtracking CSP)
        ↓
Validate Authoritatively (starter_files/check_puzzle.py + Pydantic)
        ↓
Simulate 3 Isolated Personas (PlayerAgent — NO answer access)
        ↓
Analyze Telemetry & Diagnose Clues (LearningAgent)
        ↓
Persist Memory (memory/learning_memory.json + memory/crossword_agent.db)
        ↓
Update GenerationStrategy (v1 → v2 → v3 → ...)
        ↓
Generate Next Adapted Puzzle (CrosswordOrchestrator)
```

### Directory Structure

```text
dubdub-crossword-agent/
├── app.py                     # Streamlit dashboard (7 views)
├── config.py                  # Paths, defaults, RSS feeds, persona priors
├── requirements.txt
├── .env.example
├── .env                       # Local config (ignored by git)
├── README.md
├── agents/
│   ├── news_agent.py          # Live RSS + Gemini extraction & offline demo fixtures
│   ├── crossword_agent.py     # Strategy-guided word selection, clues, grid retries
│   ├── player_agent.py        # Answer-isolated player simulation & streak rules
│   ├── learning_agent.py      # Clue diagnostics, difficulty & topic weight adaptation
│   └── orchestrator.py        # Multi-round loop & paired before/after experiments
├── core/
│   ├── grid_generator.py      # Backtracking 9×9 CSP crossword builder
│   ├── clue_generator.py      # Gemini + 3-tier offline clues & anti-leakage check
│   ├── puzzle_validator.py    # Wraps starter_files/check_puzzle.py + Pydantic schema
│   ├── difficulty_engine.py   # Difficulty estimation, topic allocation, candidate scoring
│   └── scoring.py             # Exact per-round & aggregated performance metrics
├── memory/
│   ├── database.py            # SQLite persistence (7 tables)
│   ├── memory_manager.py      # Atomic JSON + SQLite synchronization
│   ├── learning_memory.json   # Human-inspectable persistent learning state
│   └── crossword_agent.db     # Generated SQLite telemetry DB
├── data/
│   ├── demo_news_fixtures.py  # Clearly labeled synthetic offline demo fixtures
│   ├── puzzles/               # Validated puzzle JSON outputs
│   ├── news_cache/            # Cached news collection payloads
│   └── player_logs/           # Rich per-attempt simulation logs
├── tests/
│   ├── test_grid.py
│   ├── test_learning.py
│   ├── test_players.py
│   └── test_validator.py
└── starter_files/
    ├── check_puzzle.py        # Unmodified authoritative validator
    └── sample_puzzle.json     # Unmodified reference schema
```

---

## How Each Subsystem Works

### 1. News & Clue Generation
- **Offline / Demo Mode (default):** Uses clearly labeled synthetic fixtures in `data/demo_news_fixtures.py` (`is_demo=True`, `https://demo.dubdub-news.example/...` URLs). Never fabricates live journalism.
- **Live RSS + Optional Gemini Mode:** Fetches RSS feeds across `sports`, `entertainment`, `current_affairs`, and `other` (BBC, NPR, ESPN, Variety), aligns all selected entries to a single consistent ISO `news_date`, and extracts answers/clues with `google-genai` when `GEMINI_API_KEY` is configured (or a deterministic headline-based fallback otherwise).
- **Anti-leakage guarantee:** Every clue is checked with the exact validator rule: `answer.lower() not in re.sub(r"[^a-z]", "", clue.lower())`.

### 2. Constraint-Based Crossword Generation (`core/grid_generator.py`)
- Uses **backtracking search** with a `letter_map` index of placed letters to find only legal crossing placements.
- Enforces:
  - Exact 9×9 grid, exactly 8 unique uppercase words (length ≥ 3).
  - End-caps (`#` or edge) before and after every word to prevent merging runs.
  - Perpendicular neighbor checks on every newly filled cell to prevent accidental 2+ letter parallel words.
  - At least 1 crossing letter per new word (guarantees full white-cell connectivity by induction).
  - Official crossword numbering (`1A`, `1D`, ...) matching `check_puzzle.py`.
  - Multi-restart retry logic with node/time budgets; only validator-passing puzzles are ever saved.

### 3. Isolated Player Simulation (`agents/player_agent.py`)
- **Strict answer isolation:** `PlayerAgent.solve()` raises a `ValueError` if an `"answer"` key is ever present in its input. Correctness is checked exclusively via an external `check_guess(word_id, guess)` callback.
- Three personas with authoritative give-up streak limits loaded directly from `starter_files/check_puzzle.py`:
  - `sports_fan` (streak limit: **3**)
  - `entertainment_fan` (streak limit: **4**)
  - `current_affairs_fan` (streak limit: **6**)
- Solving probability models persona topic skill, word familiarity, clue difficulty, word length, and **crossing letters revealed by already-solved words**.
- Personas tackle preferred/higher-confidence clues first, generate plausible same-length distractors (or blank passes when uncertain) on misses, and **stop immediately** upon hitting their streak limit.
- Deterministic and reproducible via configurable random seeds.

### 4. Self-Learning Agent (`agents/learning_agent.py`)
After each round, the agent computes actual telemetry and updates a versioned `GenerationStrategy`:
1. **Topic & Persona Tracking:** Updates cumulative accuracy and exponential moving averages (`EMA`) per persona, per topic, and per `persona × topic`.
2. **Clue Quality Diagnostics:** Flags answers as `too_difficult`, `ambiguous`, `repeated_mistakes`, `too_obvious`, or `well_calibrated`. Struggling/ambiguous clues shift down one clue tier (`hard → medium → easy`) and receive selection penalties; `too_obvious` clues shift up one tier.
3. **Adaptive Difficulty Control:** Uses a target accuracy band (`65%–85%`) plus give-up pressure to adjust `global_difficulty`, `clue_complexity`, `word_familiarity_target`, and `max_word_length` proportionally to the observed gap.
4. **Equity-Aware Topic Rebalancing:** Reduces weight on topics causing disproportionate give-ups or low non-specialist accuracy while lifting underserved core persona topics toward balanced coverage (floor `0.08` per topic, normalized to `1.0`).
5. **Explainability:** Emits a structured report explaining **what was observed**, **exact parameter diffs (`old → new`) and why**, and **how the next puzzle will differ**.

### 5. Persistent Memory (`memory/`)
- `memory/learning_memory.json` — atomically written JSON containing strategy version history, persona/topic accuracy, clue quality stats, wrong-guess patterns, and full learning history.
- `memory/crossword_agent.db` — SQLite database storing `news_articles`, `puzzles`, `persona_runs`, `player_attempts`, `strategy_versions`, `learning_cycles`, and `experiments`.
- Survives application restarts automatically.

---

## Measured Before vs After Experiment Results

Actual output from running the controlled paired experiment (`exp-2027-01-01-ed7a24`, **5 paired evaluation seeds**, **5 separate training rounds**, offline demo fixtures, seed `2027`):

| Metric | Before (`v1` Baseline) | After (`v6` Learned) | Delta |
|---|---:|---:|---:|
| Overall Solve Rate | 34.2% | 67.5% | **+33.3 pp** |
| Attempt Accuracy | 36.9% | 69.1% | **+32.2 pp** |
| Avg Total Words Solved (of 24) | 8.20 | 16.20 | **+8.00** |
| Give-Up Rate | 53.3% | 20.0% | **-33.3 pp** |
| Avg Clue Difficulty | 0.800 | 0.541 | -0.259 |
| Avg Word Difficulty | 0.742 | 0.353 | -0.389 |

### Persona Breakdown

| Persona (Limit) | Solve Rate (Before → After) | Give-Up Rate (Before → After) | Words Solved (Before → After) |
|---|---:|---:|---:|
| `sports_fan` (3) | 40.0% → 60.0% (+20.0 pp) | 80.0% → 40.0% (-40.0 pp) | 3.2 → 4.8 |
| `entertainment_fan` (4) | 27.5% → 72.5% (+45.0 pp) | 80.0% → 20.0% (-60.0 pp) | 2.2 → 5.8 |
| `current_affairs_fan` (6) | 35.0% → 70.0% (+35.0 pp) | 0.0% → 0.0% (0.0 pp) | 2.8 → 5.6 |

### Learned Strategy Changes (`v1 → v6`)
- `global_difficulty`: `0.6800 → 0.4186`
- `clue_complexity`: `0.7200 → 0.4012`
- `word_familiarity_target`: `0.3800 → 0.6533`
- `clue_tier_overrides_learned`: `14`
- `topic_weights`: `sports` `0.220 → 0.272`, `entertainment` `0.220 → 0.272`, `current_affairs` `0.300 → 0.329`, `other` `0.260 → 0.128`

### Honest Notes & Limitations
- In the post-learning evaluation above, `other` had **0 attempts** (vs 34 attempts / 26.5% accuracy in baseline) because the equity-aware weight update reduced `other` from `0.26 → 0.128` after repeated give-ups, and candidate ranking favored core specialist topics during grid construction. If strict inclusion of at least 1 `other` word per puzzle is desired, raise the topic floor or add a hard minimum constraint in `CrosswordAgent`.
- Offline mode uses synthetic demo fixtures rather than live RSS feeds. Live mode requires network access (and optionally `GEMINI_API_KEY` for LLM-generated extraction and clues).
- Player simulation uses a probabilistic cognitive model rather than live LLM reasoning per guess, making experiments fast, reproducible, and free of API noise.

---

## Setup & Usage

### 1. Install dependencies
```bash
cd dubdub-crossword-agent
pip install -r requirements.txt
```

### 2. Configure `.env` (supports Groq or Gemini; optional for offline demo mode)
`.env` is pre-configured for **Groq** (`openai/gpt-oss-120b`) with offline fallback when the key is blank:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_from_console_groq_com
GROQ_MODEL=openai/gpt-oss-120b

# Optional alternative: Gemini
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash

OFFLINE_MODE=true
RANDOM_SEED=42
LEARNING_RATE=0.35
```
Get a free Groq key at https://console.groq.com/keys (or a Gemini key at https://aistudio.google.com/apikey and set `LLM_PROVIDER=gemini` or `auto`). Live RSS feeds work without a `NEWS_API_KEY`.

### 3. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run Automated Tests
```bash
pytest tests -v
```
*(Verified: 14/14 tests passing.)*

### 5. Run the Learning Experiment via CLI
```bash
python -c "import json; from agents.orchestrator import CrosswordOrchestrator; exp = CrosswordOrchestrator().run_before_after_experiment(eval_rounds=5, train_rounds=5, base_seed=2027); print(json.dumps(exp['deltas'], indent=2))"
```

### 6. Validate Generated Puzzles with the Original Validator
```bash
python starter_files/check_puzzle.py data/puzzles/*.json starter_files/sample_puzzle.json
```
*(Verified: all generated puzzles in `data/puzzles/` and `sample_puzzle.json` PASS `check_puzzle.py`.)*
