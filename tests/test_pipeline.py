"""End-to-end tests for the multi-agent pipeline and the Streamlit entry point."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import run_pipeline  # noqa: E402
from run_demo import RECIPES  # noqa: E402


@pytest.fixture(scope="module")
def titanic_run(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    orch, ctx = run_pipeline(
        str(ROOT / "titanic.csv"),
        "Survived",
        recipes=RECIPES,
        artifacts=str(artifacts),
        target_score=0.5,
        max_improve_loops=0,
    )
    return orch, ctx


def test_pipeline_completes(titanic_run):
    orch, ctx = titanic_run
    assert ctx["status"] == "DONE"
    assert ctx["ingest"]["rows"] == 891
    assert ctx["problem_type"] == "classification"
    assert ctx["best_name"]
    assert "train" in ctx and ctx["train"]["best_score"] > 0.5


def test_leaderboard_and_explanations(titanic_run):
    _, ctx = titanic_run
    board = ctx["leaderboard"]
    assert isinstance(board, pd.DataFrame)
    assert len(board) >= 5
    assert "model" in board.columns
    importance = ctx["explain"]["global_importance"]
    assert isinstance(importance, dict) and len(importance) >= 3


def test_chat_answers(titanic_run):
    orch, _ = titanic_run
    best = orch.ask("Which model is best?")
    assert best["intent"] == "best_model"
    assert "model" in best["answer"].lower() or best["answer"]
    count = orch.ask("How many passengers are in the data?")
    assert count["intent"] == "count"
    assert "891" in count["answer"]


def test_run_pipeline_is_exported():
    assert callable(run_pipeline)
