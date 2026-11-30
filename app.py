"""Streamlit UI for the Multi-Agent Autonomous AI Data Scientist.

Upload a CSV (or use a bundled demo dataset), pick a target column, and the
orchestrator runs the full agent pipeline: ingest, clean, EDA, features,
model training, SHAP explanations, report and deploy. A rule-based chat
agent answers questions about the data — no paid API key is required.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from aids.agents.ingestion import read_csv_robust
from aids.core.orchestrator import Orchestrator
from run_demo import RECIPES

ROOT = Path(__file__).resolve().parent

DEMO_DATASETS = {
    "Titanic — passenger survival": {
        "path": ROOT / "titanic.csv",
        "target": "Survived",
        "recipes": RECIPES,
    },
    "Breast cancer — diagnosis": {
        "path": ROOT / "breast_cancer.csv",
        "target": "target",
        "recipes": [],
    },
    "Diabetes — disease progression": {
        "path": ROOT / "diabetes.csv",
        "target": "target",
        "recipes": [],
    },
}

TITANIC_COLUMNS = {"Name", "SibSp", "Parch", "Fare"}


def recipes_for(columns) -> List[dict]:
    """Reuse the Titanic feature recipes when the uploaded columns match."""
    cols = set(columns)
    if TITANIC_COLUMNS.issubset(cols):
        return RECIPES
    return []


def run_pipeline(
    source: str,
    target: str,
    recipes: Optional[List[dict]] = None,
    artifacts: Optional[str] = None,
    target_score: float = 0.75,
    max_improve_loops: int = 0,
) -> Tuple[Orchestrator, Any]:
    """Run the multi-agent pipeline and return (orchestrator, shared context).

    This is the function the Streamlit UI and the automated tests both call.
    `max_improve_loops=0` keeps the default web run fast; enable loops to
    turn on the auto-tuning feedback cycle from the report.
    """
    orch = Orchestrator(target_score=target_score, max_improve_loops=max_improve_loops)
    ctx = orch.run(
        source,
        target,
        recipes=recipes or [],
        artifacts=artifacts or "artifacts/app",
    )
    return orch, ctx


def friendly_error(exc: Exception) -> Tuple[str, str]:
    """(plain-language message, short technical detail) for a failed run."""
    message = getattr(exc, "user_message", None)
    detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
    detail = detail.split("Below are more details")[0].strip()[:1500]
    if not message:
        message = ("The pipeline could not finish on this dataset. Check that the "
                   "file is a valid CSV and that the target column is the value "
                   "you want to predict.")
    return message, detail


def _importance_chart(importance: Dict[str, float]):
    if not importance:
        return None
    series = pd.Series(importance).sort_values()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(series))))
    ax.barh(series.index, series.values, color="#1B4F72")
    ax.set_xlabel("mean |SHAP|")
    ax.set_title("Global feature importance")
    fig.tight_layout()
    return fig


def _init_state():
    for key, default in {
        "orch": None,
        "ctx": None,
        "chat_log": [],
        "error": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default


def main():
    st.set_page_config(
        page_title="Multi-Agent AI Data Scientist",
        page_icon="🔬",
        layout="wide",
    )
    _init_state()

    st.title("Multi-Agent Autonomous AI Data Scientist")
    st.caption(
        "Takshashila University  ·  Team 2 AI&DS  ·  Mini Project-I (U23CE3P34)  ·  "
        "Guide: Dr. P.C. Sridevi"
    )
    st.markdown(
        "Nine specialist agents — ingestion, cleaning, EDA, feature engineering, "
        "machine learning, explainability, reporting, deployment and conversation — "
        "are coordinated by an orchestrator. Upload a dataset or try a bundled demo."
    )

    with st.sidebar:
        st.header("Dataset")
        source_mode = st.radio(
            "Data source",
            ("Bundled demo", "Upload a CSV"),
            label_visibility="collapsed",
        )
        uploaded = None
        demo_name = None
        if source_mode == "Bundled demo":
            demo_name = st.selectbox("Demo dataset", list(DEMO_DATASETS))
            demo = DEMO_DATASETS[demo_name]
            preview = read_csv_robust(demo["path"])
            default_target = demo["target"]
            source_path = str(demo["path"])
            recipes = demo["recipes"]
        else:
            uploaded = st.file_uploader("CSV file", type=["csv"])
            preview = read_csv_robust(uploaded) if uploaded is not None else None
            default_target = None
            source_path = None
            recipes = []

        target = None
        if preview is not None:
            st.dataframe(preview.head(8), use_container_width=True, hide_index=True)
            st.caption(f"{len(preview):,} rows  ·  {preview.shape[1]} columns")
            cols = list(preview.columns)
            idx = cols.index(default_target) if default_target in cols else 0
            target = st.selectbox("Target column", cols, index=idx)
            if source_mode == "Upload a CSV":
                recipes = recipes_for(cols)
                if recipes:
                    st.info("Detected Titanic-style columns — applying Title / FamilySize recipes.")

        tune = st.checkbox("Auto-tune if the first pass is below the target score", value=False)
        target_score = st.slider("Target score (CV F1 or R²)", 0.3, 0.95, 0.75, 0.05)
        run_clicked = st.button("Run pipeline", type="primary", use_container_width=True, disabled=preview is None)

        st.markdown("---")
        st.markdown(
            "Project site and source: see the "
            "[GitHub repository](https://github.com/Venu200723/multi-agent-ai-data-scientist)."
        )

    if run_clicked and preview is not None and target:
        work = Path(tempfile.mkdtemp(prefix="aids-run-"))
        if uploaded is not None:
            source_path = str(work / "upload.csv")
            Path(source_path).write_bytes(uploaded.getvalue())
        loops = 2 if tune else 0
        with st.spinner(
            "Agents at work: ingest → clean → EDA → features → train → "
            "explain → report → deploy…"
        ):
            try:
                orch, ctx = run_pipeline(
                    source_path,
                    target,
                    recipes=recipes,
                    artifacts=str(work / "artifacts"),
                    target_score=target_score,
                    max_improve_loops=loops,
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state.error = friendly_error(exc)
                st.session_state.orch = None
                st.session_state.ctx = None
            else:
                st.session_state.orch = orch
                st.session_state.ctx = ctx
                st.session_state.chat_log = []
                st.session_state.error = None

    if st.session_state.error:
        message, detail = st.session_state.error
        st.error(message)
        if detail:
            with st.expander("Technical details"):
                st.code(detail, language=None)

    ctx = st.session_state.ctx
    orch = st.session_state.orch
    if ctx is None:
        st.info("Choose a dataset in the sidebar and click **Run pipeline** to start.")
        return

    ingest = ctx.get("ingest") or {}
    clean = ctx.get("clean") or {}
    eda = ctx.get("eda") or {}
    features = ctx.get("features") or {}
    train = ctx.get("train") or {}
    explain = ctx.get("explain") or {}
    board = ctx.get("leaderboard")
    problem = ctx.get("problem_type", "classification")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", ingest.get("rows", "–"))
    c2.metric("Columns", ingest.get("columns", "–"))
    c3.metric("Problem", problem)
    c4.metric("Best model", ctx.get("best_name", train.get("best_model", "–")))

    tab_eda, tab_models, tab_xai, tab_chat, tab_log = st.tabs(
        ["EDA", "Model leaderboard", "Explainability", "Ask the data", "Pipeline log"]
    )

    with tab_eda:
        insights = eda.get("insights") or []
        if insights:
            st.subheader("Insights")
            for line in insights:
                st.markdown(f"- {line}")
        corr = eda.get("top_correlations") or {}
        if corr:
            st.subheader("Top correlations with the target")
            st.bar_chart(pd.Series(corr, name="correlation"))
        charts = eda.get("charts") or []
        if charts:
            st.subheader("Distributions")
            cols = st.columns(min(4, len(charts)))
            for i, path in enumerate(charts):
                if Path(path).exists():
                    cols[i % len(cols)].image(path, use_container_width=True)
        if features:
            st.subheader("Feature engineering")
            st.json({
                "numeric": features.get("numeric"),
                "categorical": features.get("categorical"),
                "created": features.get("created"),
                "dropped": features.get("dropped"),
                "train_rows": features.get("train_rows"),
                "test_rows": features.get("test_rows"),
            })
        if clean.get("log"):
            st.subheader("Cleaning log")
            st.write(clean["log"])

    with tab_models:
        if board is not None and len(board):
            st.subheader("Leaderboard")
            st.dataframe(
                board.round(4) if hasattr(board, "round") else board,
                use_container_width=True,
                hide_index=True,
            )
            metric_cols = [
                c for c in ("accuracy", "precision", "recall", "f1", "roc_auc", "r2", "mae", "rmse")
                if hasattr(board, "columns") and c in board.columns
            ]
            if metric_cols and "model" in board.columns:
                st.subheader("Test-set metrics")
                st.bar_chart(board.set_index("model")[metric_cols])
        if ctx.get("tuning_history"):
            st.subheader("Tuning history")
            st.dataframe(pd.DataFrame(ctx["tuning_history"]), hide_index=True, use_container_width=True)
        report = (ctx.get("report") or {}).get("report_path")
        if report and Path(report).exists():
            st.download_button(
                "Download HTML report",
                data=Path(report).read_bytes(),
                file_name="pipeline_report.html",
                mime="text/html",
            )

    with tab_xai:
        importance = explain.get("global_importance") or {}
        if importance:
            fig = _importance_chart(importance)
            if fig is not None:
                st.pyplot(fig, clear_figure=True)
            st.dataframe(
                pd.Series(importance, name="mean |SHAP|").to_frame(),
                use_container_width=True,
            )
        local = explain.get("local_explanations") or []
        if local:
            st.subheader("Local explanations (sample test rows)")
            for item in local:
                st.markdown(f"**Row {item.get('row')}:** " + "; ".join(item.get("reasons") or []))

    with tab_chat:
        st.markdown(
            "Ask in plain English. The conversational agent uses rule-based intent "
            "matching (row counts, missing values, group rates, best model, SHAP "
            "drivers, correlations). No paid API key is required."
        )
        for turn in st.session_state.chat_log:
            with st.chat_message("user"):
                st.write(turn["q"])
            with st.chat_message("assistant"):
                st.write(turn["a"])
                if turn.get("intent"):
                    st.caption(f"intent: {turn['intent']}")
        question = st.chat_input("e.g. Which model is best?  What are the important features?")
        if question and orch is not None:
            result = orch.ask(question)
            answer = result.get("answer") or result.get("error") or str(result)
            st.session_state.chat_log.append(
                {"q": question, "a": answer, "intent": result.get("intent")}
            )
            st.rerun()

    with tab_log:
        done = [h for h in getattr(ctx, "history", []) if h.get("event") == "done"]
        if done:
            st.dataframe(pd.DataFrame(done), use_container_width=True, hide_index=True)
        st.caption(f"Pipeline status: {ctx.get('status', 'unknown')}")


if __name__ == "__main__":
    main()
