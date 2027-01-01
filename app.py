"""Streamlit Dashboard for the dubdub Self-Learning AI News Crossword Agent."""
from __future__ import annotations

import json
from datetime import date
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

import config
from agents.news_agent import NewsAgent
from agents.orchestrator import CrosswordOrchestrator
from core.puzzle_validator import get_authoritative_limits, validate_puzzle
from memory.memory_manager import MemoryManager

st.set_page_config(
    page_title="dubdub AI News Crossword Agent",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_memory() -> MemoryManager:
    if "memory" not in st.session_state:
        st.session_state["memory"] = MemoryManager()
    return st.session_state["memory"]


def _render_grid_html(puzzle: Dict[str, Any], reveal_answers: bool = False) -> str:
    """Render a crisp 9x9 HTML crossword grid with clue numbers."""
    grid = puzzle["grid"]
    num_map: Dict[tuple[int, int], int] = {}
    for w in puzzle["words"]:
        num_str = "".join(ch for ch in w["id"] if ch.isdigit())
        if num_str:
            num_map[(w["row"] - 1, w["col"] - 1)] = int(num_str)

    rows_html = []
    for r in range(len(grid)):
        cells_html = []
        for c in range(len(grid[r])):
            ch = grid[r][c]
            if ch == "#":
                cells_html.append(
                    '<td style="width:46px;height:46px;background:#1e293b;border:1px solid #0f172a;"></td>'
                )
            else:
                num = num_map.get((r, c))
                num_span = (
                    f'<span style="position:absolute;top:2px;left:4px;font-size:10px;'
                    f'font-weight:700;color:#475569;">{num}</span>'
                    if num is not None
                    else ""
                )
                letter = ch if reveal_answers else ""
                cells_html.append(
                    '<td style="width:46px;height:46px;background:#ffffff;border:1px solid #64748b;'
                    'position:relative;text-align:center;vertical-align:middle;'
                    'font-family:monospace;font-size:20px;font-weight:700;color:#0f172a;">'
                    f"{num_span}{letter}</td>"
                )
        rows_html.append("<tr>" + "".join(cells_html) + "</tr>")

    return (
        '<table style="border-collapse:collapse;margin:8px 0;box-shadow:0 2px 10px rgba(15,23,42,0.12);">'
        + "".join(rows_html)
        + "</table>"
    )


def main() -> None:
    memory = _get_memory()
    memory.load()  # Always reflect latest persisted state on disk

    # Sidebar controls
    st.sidebar.title("🧩 dubdub Crossword AI")
    st.sidebar.caption("Self-Learning News Crossword Agent")

    mode_label = st.sidebar.radio(
        "News Mode",
        ["Offline Demo Fixtures", "Live RSS Feeds"],
        index=0 if config.OFFLINE_MODE_DEFAULT else 1,
    )
    offline_mode = mode_label == "Offline Demo Fixtures"
    active_provider = config.get_active_llm_provider()
    llm_available = active_provider != "none"
    use_llm = st.sidebar.checkbox(
        f"Use {active_provider.capitalize()} LLM API" if llm_available else "Use LLM API (no key set)",
        value=llm_available,
        disabled=not llm_available,
    )
    if llm_available:
        model_name = config.GROQ_MODEL if active_provider == "groq" else config.GEMINI_MODEL
        st.sidebar.success(f"LLM active: `{active_provider}:{model_name}`")
    else:
        st.sidebar.info("No `GROQ_API_KEY` or `GEMINI_API_KEY` set — running deterministic offline intelligence.")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "News Collection",
            "Crossword Generator",
            "Player Simulation",
            "Learning Centre",
            "Experiment Results",
            "Memory Viewer",
        ],
    )

    orchestrator = CrosswordOrchestrator(
        memory=memory,
        offline_mode=offline_mode,
        use_llm=use_llm,
    )

    if offline_mode:
        st.warning(
            "**Offline Demo Mode Active:** Using clearly labeled synthetic demo news fixtures "
            "(`*.example` URLs) — no live journalism is fabricated.",
            icon="ℹ️",
        )

    # ===================== 1. DASHBOARD =====================
    if page == "Dashboard":
        st.title("Dashboard")
        state = memory.state
        strategy = state["current_strategy"]
        puzzles_db = memory.db.list_puzzles(limit=50)

        avg_acc = (
            sum(p["overall_attempt_accuracy"] for p in puzzles_db) / len(puzzles_db)
            if puzzles_db
            else 0.0
        )
        avg_solve = (
            sum(p["overall_solve_rate"] for p in puzzles_db) / len(puzzles_db)
            if puzzles_db
            else 0.0
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Puzzles Generated", len(puzzles_db))
        c2.metric("Learning Rounds", state.get("learning_rounds", 0))
        c3.metric("Avg Attempt Accuracy", f"{avg_acc:.1%}")
        c4.metric("Avg Solve Rate", f"{avg_solve:.1%}")
        c5.metric("Strategy Version", f"v{strategy['version']}")

        st.subheader("Active Generation Strategy")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Global Difficulty", f"{strategy['global_difficulty']:.3f}")
        s2.metric("Clue Complexity", f"{strategy['clue_complexity']:.3f}")
        s3.metric("Word Familiarity Target", f"{strategy['word_familiarity_target']:.3f}")
        s4.metric("Max Word Length", strategy.get("max_word_length", 9))

        tw_df = pd.DataFrame(
            [{"topic": t, "weight": w} for t, w in strategy["topic_weights"].items()]
        )
        st.altair_chart(
            alt.Chart(tw_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("topic:N", title="Topic"),
                y=alt.Y("weight:Q", title="Strategy Weight", scale=alt.Scale(domain=[0, 0.5])),
                color=alt.Color("topic:N", legend=None),
                tooltip=["topic", alt.Tooltip("weight:Q", format=".3f")],
            )
            .properties(height=220, title="Current Topic Allocation Weights"),
            width="stretch",
        )

        if puzzles_db:
            st.subheader("Performance Across Recent Puzzles")
            hist_rows = []
            for idx, p in enumerate(reversed(puzzles_db), start=1):
                hist_rows.append(
                    {
                        "round": idx,
                        "puzzle_id": p["puzzle_id"],
                        "strategy": f"v{p['strategy_version']}",
                        "attempt_accuracy": p["overall_attempt_accuracy"],
                        "solve_rate": p["overall_solve_rate"],
                        "give_up_rate": p["give_up_rate"],
                    }
                )
            hist_df = pd.DataFrame(hist_rows)
            melted = hist_df.melt(
                id_vars=["round", "puzzle_id", "strategy"],
                value_vars=["attempt_accuracy", "solve_rate", "give_up_rate"],
                var_name="metric",
                value_name="value",
            )
            st.altair_chart(
                alt.Chart(melted)
                .mark_line(point=True)
                .encode(
                    x=alt.X("round:O", title="Round"),
                    y=alt.Y("value:Q", title="Rate", scale=alt.Scale(domain=[0, 1])),
                    color="metric:N",
                    tooltip=["round", "puzzle_id", "strategy", "metric", alt.Tooltip("value:Q", format=".1%")],
                )
                .properties(height=260),
                width="stretch",
            )
        else:
            st.info("No puzzles generated yet. Go to **Crossword Generator** or **Experiment Results** to run a round.")

    # ===================== 2. NEWS COLLECTION =====================
    elif page == "News Collection":
        st.title("News Collection & Extraction")
        col1, col2 = st.columns([2, 1])
        chosen_date = col1.date_input("News Date", value=date.today())
        if col2.button("Collect Articles", type="primary", use_container_width=True):
            news_agent = NewsAgent(offline_mode=offline_mode, use_llm=use_llm)
            with st.spinner("Collecting news articles and extracting candidate words..."):
                bundle = news_agent.collect(news_date=chosen_date.isoformat(), allow_fallback_to_demo=True)
            st.session_state["last_news_bundle"] = bundle

        bundle = st.session_state.get("last_news_bundle")
        if bundle:
            st.caption(
                f"Mode: `{bundle['data_mode']}` | Date: `{bundle['news_date']}` | "
                f"Articles: **{len(bundle['articles'])}** | Candidates: **{len(bundle['candidates'])}**"
            )
            for w in bundle.get("warnings", []):
                st.warning(w)
            rows = [
                {
                    "Answer": a.get("answer", ""),
                    "Topic": a.get("topic", ""),
                    "Familiarity": a.get("familiarity", ""),
                    "Headline": a.get("source_title", ""),
                    "Published Date": a.get("published_date", ""),
                    "Source URL": a.get("url", ""),
                    "Demo?": "Yes" if a.get("is_demo") else "No",
                }
                for a in bundle["candidates"]
            ]
            st.dataframe(pd.DataFrame(rows), width="stretch", height=480)
        else:
            st.info("Click **Collect Articles** to inspect extracted crossword candidates.")

    # ===================== 3. CROSSWORD GENERATOR =====================
    elif page == "Crossword Generator":
        st.title("Crossword Generator")
        g1, g2, g3, g4 = st.columns([2, 1, 1, 2])
        p_date = g1.date_input("Puzzle News Date", value=date.today())
        seed_val = int(g2.number_input("Random Seed", value=config.DEFAULT_RANDOM_SEED, step=1))
        enable_learn = g3.checkbox("Learn after round", value=True)
        dev_view = g4.checkbox("Developer View (reveal answers)", value=False)

        if st.button("Generate New Puzzle & Simulate Players", type="primary"):
            with st.spinner("Building 9×9 grid, running 3 isolated player personas, and validating..."):
                try:
                    res = orchestrator.run_single_round(
                        news_date=p_date.isoformat(),
                        seed=seed_val,
                        learn=enable_learn,
                        persist=True,
                    )
                    st.session_state["last_round"] = res
                    st.success(f"Puzzle `{res['puzzle']['puzzle_id']}` generated and PASSED `check_puzzle.py`!")
                except Exception as exc:
                    st.error(f"Generation failed: {exc}")

        res = st.session_state.get("last_round")
        if res is None:
            recent = memory.db.list_puzzles(limit=1)
            if recent:
                puzzle = recent[0]["puzzle"]
                ok, errs = validate_puzzle(puzzle)
                res = {"puzzle": puzzle, "validation": {"valid": ok, "errors": errs}, "generation_stats": {}, "word_metadata": {}}

        if res:
            puzzle = res["puzzle"]
            val = res["validation"]
            st.markdown(
                f"**Puzzle ID:** `{puzzle['puzzle_id']}` | **News Date:** `{puzzle['news_date']}` | "
                f"**Validator (`check_puzzle.py`):** {'PASS ✅' if val['valid'] else 'FAIL ❌'}"
            )
            if val.get("errors"):
                st.error("\n".join(val["errors"]))

            left, right = st.columns([1.05, 1.35])
            with left:
                st.markdown(_render_grid_html(puzzle, reveal_answers=dev_view), unsafe_allow_html=True)
                st.download_button(
                    "Download Validated Puzzle JSON",
                    data=json.dumps(puzzle, indent=2),
                    file_name=f"{puzzle['puzzle_id']}.json",
                    mime="application/json",
                )
            with right:
                across = [w for w in puzzle["words"] if w["direction"] == "across"]
                down = [w for w in puzzle["words"] if w["direction"] == "down"]
                st.subheader("Across")
                for w in across:
                    ans_tag = f" — **`{w['answer']}`**" if dev_view else f" ({len(w['answer'])})"
                    st.markdown(f"**{w['id']}**{ans_tag} *[{w['topic']}]*: {w['clue']}  \n[Source]({w['source']['url']})")
                st.subheader("Down")
                for w in down:
                    ans_tag = f" — **`{w['answer']}`**" if dev_view else f" ({len(w['answer'])})"
                    st.markdown(f"**{w['id']}**{ans_tag} *[{w['topic']}]*: {w['clue']}  \n[Source]({w['source']['url']})")

    # ===================== 4. PLAYER SIMULATION =====================
    elif page == "Player Simulation":
        st.title("Player Simulation")
        puzzles_db = memory.db.list_puzzles(limit=25)
        if not puzzles_db:
            st.info("Generate a puzzle first to inspect persona attempts.")
        else:
            options = {p["puzzle_id"]: p for p in puzzles_db}
            selected_pid = st.selectbox("Select Puzzle", list(options.keys()))
            p_row = options[selected_pid]
            puzzle = p_row["puzzle"]
            limits = get_authoritative_limits()

            cols = st.columns(3)
            for idx, play in enumerate(puzzle["plays"]):
                persona = play["persona"]
                with cols[idx]:
                    st.subheader(persona)
                    st.metric("Words Solved", f"{play['words_solved']} / {config.WORD_COUNT}")
                    st.metric("Attempts Used", len(play["attempts"]))
                    st.metric("Streak Limit", limits[persona])
                    status = "GAVE UP ❌" if play["gave_up"] else "COMPLETED ✅"
                    st.markdown(f"**Status:** {status}")

            attempts = memory.db.get_attempts_for_puzzle(selected_pid)
            if attempts:
                st.subheader("Attempt-by-Attempt Log")
                df = pd.DataFrame(attempts)[
                    [
                        "persona",
                        "attempt_number",
                        "word_id",
                        "topic",
                        "clue_tier",
                        "guess",
                        "correct",
                        "streak_after",
                        "crossing_letters_known",
                        "solve_probability",
                        "time_taken_sec",
                        "gave_up_here",
                    ]
                ]
                df["correct"] = df["correct"].map({1: "✅", 0: "❌"})
                df["gave_up_here"] = df["gave_up_here"].map({1: "YES", 0: ""})
                st.dataframe(df, width="stretch", height=420)

    # ===================== 5. LEARNING CENTRE =====================
    elif page == "Learning Centre":
        st.title("Self-Learning Centre")
        state = memory.state
        cycles = state.get("learning_history", [])
        if not cycles:
            st.info("No learning cycles recorded yet. Run one or more rounds with **Learn after round** enabled.")
        else:
            latest = cycles[-1]
            st.markdown(latest["explanation"])

            st.subheader("Topic-Wise Cumulative Performance")
            t_rows = [
                {
                    "topic": t,
                    "attempts": d["attempts"],
                    "correct": d["correct"],
                    "accuracy": d["accuracy"] if d["accuracy"] is not None else 0.0,
                }
                for t, d in state["topic_accuracy"].items()
            ]
            t_df = pd.DataFrame(t_rows)
            st.altair_chart(
                alt.Chart(t_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x="topic:N",
                    y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1]), title="Accuracy"),
                    color="topic:N",
                    tooltip=["topic", "attempts", "correct", alt.Tooltip("accuracy:Q", format=".1%")],
                )
                .properties(height=240),
                width="stretch",
            )

            st.subheader("Updated Persona Profiles")
            prof_rows = []
            for p, prof in state["current_strategy"]["persona_profiles"].items():
                prof_rows.append(
                    {
                        "Persona": p,
                        "Runs": prof["runs"],
                        "Give-Ups": prof["give_ups"],
                        "Cumulative Accuracy": f"{prof['accuracy']:.1%}" if prof["accuracy"] is not None else "n/a",
                        "Accuracy EMA": f"{prof['accuracy_ema']:.1%}" if prof["accuracy_ema"] is not None else "n/a",
                        "Avg Solved": prof["words_solved_avg"],
                        "Target Diff": prof["target_difficulty"],
                        "Pref Clue Complexity": prof["preferred_clue_complexity"],
                    }
                )
            st.dataframe(pd.DataFrame(prof_rows), width="stretch")

            st.subheader("Strategy Parameter Evolution")
            sh_rows = [
                {
                    "version": f"v{s['version']}",
                    "global_difficulty": s["global_difficulty"],
                    "clue_complexity": s["clue_complexity"],
                    "word_familiarity_target": s["word_familiarity_target"],
                    "sports_w": s["topic_weights"]["sports"],
                    "ent_w": s["topic_weights"]["entertainment"],
                    "ca_w": s["topic_weights"]["current_affairs"],
                    "other_w": s["topic_weights"]["other"],
                }
                for s in state.get("strategy_history", [])
            ]
            st.dataframe(pd.DataFrame(sh_rows), width="stretch")

            st.subheader("Flagged Clue Quality Stats")
            cs = state.get("clue_stats", {})
            if cs:
                c_rows = [
                    {
                        "Answer": ans,
                        "Topic": info["topic"],
                        "Quality": info["quality_label"],
                        "Attempts": info["attempts"],
                        "Accuracy": f"{info['accuracy']:.0%}" if info["accuracy"] is not None else "n/a",
                        "Last Tier": info["last_tier"],
                        "Wrong Guesses": json.dumps(info["wrong_guesses"]),
                    }
                    for ans, info in cs.items()
                ]
                st.dataframe(pd.DataFrame(c_rows), width="stretch", height=320)

    # ===================== 6. EXPERIMENT RESULTS =====================
    elif page == "Experiment Results":
        st.title("Before vs After Learning Experiment")
        e1, e2, e3, e4 = st.columns([1, 1, 1, 2])
        eval_r = int(e1.number_input("Eval Rounds (paired)", min_value=2, max_value=12, value=5))
        train_r = int(e2.number_input("Training Rounds", min_value=2, max_value=12, value=5))
        base_seed = int(e3.number_input("Base Seed", value=2027, step=1))
        if e4.button("Run Controlled Experiment", type="primary", use_container_width=True):
            with st.spinner("Running Baseline → Training → Post-Learning Paired Evaluation..."):
                exp = orchestrator.run_before_after_experiment(
                    eval_rounds=eval_r,
                    train_rounds=train_r,
                    base_seed=base_seed,
                    persist_learned_state=True,
                )
            st.session_state["last_experiment"] = exp

        exp = st.session_state.get("last_experiment")
        if exp is None:
            saved = memory.db.list_experiments(limit=1)
            if saved:
                exp = saved[0]["summary"]

        if exp:
            b = exp["baseline_summary"]
            a = exp["after_summary"]
            d = exp["deltas"]
            st.caption(
                f"Experiment `{exp['experiment_id']}` | Eval rounds: {exp['eval_rounds']} paired seeds | "
                f"Train rounds: {exp['train_rounds']} | Mode: `{exp['data_mode']}`"
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Overall Solve Rate", f"{a['avg_solve_rate']:.1%}", f"{d['solve_rate_delta']:+.1%}")
            m2.metric("Attempt Accuracy", f"{a['avg_attempt_accuracy']:.1%}", f"{d['attempt_accuracy_delta']:+.1%}")
            m3.metric("Avg Total Words Solved", f"{a['avg_words_solved_total']:.2f}/24", f"{d['words_solved_delta']:+.2f}")
            m4.metric("Give-Up Rate", f"{a['give_up_rate']:.1%}", f"{d['give_up_rate_delta']:+.1%}", delta_color="inverse")

            # Persona before/after chart
            p_rows = []
            for p in config.PERSONAS:
                p_rows.append({"persona": p, "phase": "Before (v1)", "solve_rate": b["persona_summary"][p]["avg_solve_rate"], "give_up_rate": b["persona_summary"][p]["give_up_rate"]})
                p_rows.append({"persona": p, "phase": f"After (v{exp['learned_strategy']['version']})", "solve_rate": a["persona_summary"][p]["avg_solve_rate"], "give_up_rate": a["persona_summary"][p]["give_up_rate"]})
            p_df = pd.DataFrame(p_rows)
            col_l, col_r = st.columns(2)
            with col_l:
                st.altair_chart(
                    alt.Chart(p_df)
                    .mark_bar()
                    .encode(
                        x="persona:N",
                        xOffset="phase:N",
                        y=alt.Y("solve_rate:Q", scale=alt.Scale(domain=[0, 1]), title="Avg Solve Rate"),
                        color="phase:N",
                        tooltip=["persona", "phase", alt.Tooltip("solve_rate:Q", format=".1%")],
                    )
                    .properties(height=280, title="Persona Solve Rate: Before vs After"),
                    width="stretch",
                )
            with col_r:
                st.altair_chart(
                    alt.Chart(p_df)
                    .mark_bar()
                    .encode(
                        x="persona:N",
                        xOffset="phase:N",
                        y=alt.Y("give_up_rate:Q", scale=alt.Scale(domain=[0, 1]), title="Give-Up Rate"),
                        color="phase:N",
                        tooltip=["persona", "phase", alt.Tooltip("give_up_rate:Q", format=".1%")],
                    )
                    .properties(height=280, title="Persona Give-Up Rate: Before vs After"),
                    width="stretch",
                )

            st.subheader("Topic-Wise Accuracy Comparison")
            t_rows = []
            for t in config.TOPICS:
                b_acc = b["topic_summary"][t]["accuracy"]
                a_acc = a["topic_summary"][t]["accuracy"]
                t_rows.append({"Topic": t, "Phase": "Before (v1)", "Accuracy": b_acc if b_acc is not None else 0.0})
                t_rows.append({"Topic": t, "Phase": f"After (v{exp['learned_strategy']['version']})", "Accuracy": a_acc if a_acc is not None else 0.0})
            st.altair_chart(
                alt.Chart(pd.DataFrame(t_rows))
                .mark_bar()
                .encode(
                    x="Topic:N",
                    xOffset="Phase:N",
                    y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 1])),
                    color="Phase:N",
                    tooltip=["Topic", "Phase", alt.Tooltip("Accuracy:Q", format=".1%")],
                )
                .properties(height=260),
                width="stretch",
            )

            st.subheader("Learned Strategy Parameter Changes")
            sc = exp["strategy_changes"]
            sc_rows = [
                {"Parameter": "global_difficulty", "Before": sc["global_difficulty"]["before"], "After": sc["global_difficulty"]["after"]},
                {"Parameter": "clue_complexity", "Before": sc["clue_complexity"]["before"], "After": sc["clue_complexity"]["after"]},
                {"Parameter": "word_familiarity_target", "Before": sc["word_familiarity_target"]["before"], "After": sc["word_familiarity_target"]["after"]},
                {"Parameter": "max_word_length", "Before": sc["max_word_length"]["before"], "After": sc["max_word_length"]["after"]},
                {"Parameter": "clue_tier_overrides_learned", "Before": 0, "After": sc["clue_tier_overrides_learned"]},
            ]
            for t, vals in sc["topic_weights"].items():
                sc_rows.append({"Parameter": f"topic_weight[{t}]", "Before": vals["before"], "After": vals["after"]})
            st.dataframe(pd.DataFrame(sc_rows), width="stretch")
        else:
            st.info("Click **Run Controlled Experiment** to execute a real paired Before vs After evaluation.")

    # ===================== 7. MEMORY VIEWER =====================
    elif page == "Memory Viewer":
        st.title("Persistent Memory Viewer")
        st.caption(f"JSON: `{config.LEARNING_MEMORY_JSON}` | SQLite: `{config.SQLITE_DB_PATH}`")
        if st.button("Reset Memory to Baseline v1", type="secondary"):
            memory.reset(clear_db=True)
            st.session_state.pop("last_round", None)
            st.session_state.pop("last_experiment", None)
            st.success("Memory and SQLite records reset to baseline v1.")
            st.rerun()

        st.subheader("Historical Puzzles")
        p_list = memory.db.list_puzzles(limit=50)
        if p_list:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "puzzle_id": p["puzzle_id"],
                            "news_date": p["news_date"],
                            "strategy": f"v{p['strategy_version']}",
                            "data_mode": p["data_mode"],
                            "solve_rate": f"{p['overall_solve_rate']:.1%}",
                            "attempt_acc": f"{p['overall_attempt_accuracy']:.1%}",
                            "give_up_rate": f"{p['give_up_rate']:.1%}",
                        }
                        for p in p_list
                    ]
                ),
                width="stretch",
            )

        st.subheader("Raw `learning_memory.json`")
        st.json(memory.state)


if __name__ == "__main__":
    main()
