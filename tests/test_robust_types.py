"""Regression tests for uploads whose columns are numbers/dates stored as text.

Before the fix, such a CSV (an id column, a date as text, a high-cardinality
city and numbers like "3,462 sqft") reached the models with zero feature
columns and every fit failed with
"Found array with 0 feature(s) ... required by LinearRegression".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aids.agents.features import prepare  # noqa: E402
from aids.core.dtypes import normalise_types, parse_numeric  # noqa: E402
from aids.core.orchestrator import PipelineError  # noqa: E402
from app import friendly_error, run_pipeline  # noqa: E402


def _housing(n=1500, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.integers(400, 4000, n)
    beds = rng.integers(1, 6, n)
    date = pd.to_datetime("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), "D")
    price = area * 5000 + beds * 100000 + rng.normal(0, 2e5, n)
    return pd.DataFrame({
        "id": np.arange(1, n + 1),
        "posted_on": date.strftime("%d-%m-%Y"),
        "city": rng.choice([f"City{i}" for i in range(60)], n),
        "area": [f"{a:,} sqft" for a in area],
        "bedrooms": [f"{b} BHK" for b in beds],
        "price": price.round(0),
    })


def test_parse_numeric_handles_formatted_numbers():
    s = pd.Series(["₹1,234.5", "45 %", "12 kg", "(300)", "Rs. 500", "-4.2", "NA", "City9"])
    out = parse_numeric(s).tolist()
    assert out[:6] == [1234.5, 45.0, 12.0, -300.0, 500.0, -4.2]
    assert np.isnan(out[6]) and np.isnan(out[7])


def test_normalise_types_numbers_dates_bools_and_str_dtype():
    df = pd.DataFrame({
        "amt": pd.array(["1,000", "2,500", "3,000"], dtype="string"),
        "when": ["01-02-2020", "15-03-2021", "28-12-2022"],
        "ok": ["yes", "no", "yes"],
        "grade": pd.Categorical(["a", "b", "a"]),
        "flag": [True, False, True],
        "cabin": pd.array(["C85", None, "B2"], dtype="string"),
    })
    plan = normalise_types(df)
    assert df["amt"].tolist() == [1000.0, 2500.0, 3000.0]
    assert "when" not in df and df["when_year"].tolist() == [2020, 2021, 2022]
    assert df["ok"].tolist() == [1.0, 0.0, 1.0]
    assert df["flag"].tolist() == [1.0, 0.0, 1.0]
    assert df["grade"].dtype == object
    assert df["cabin"].isna().tolist() == [False, True, False]   # NaN not "nan"
    assert set(plan["numeric"]) == {"amt"} and plan["dates"] == ["when"]


def test_text_formatted_regression_upload_trains(tmp_path):
    path = tmp_path / "housing.csv"
    _housing().to_csv(path, index=False)
    orch, ctx = run_pipeline(str(path), "price", artifacts=str(tmp_path / "art"))
    feats = ctx["features"]
    assert ctx["problem_type"] == "regression"
    assert {"area", "bedrooms"} <= set(feats["numeric"])
    assert "posted_on_year" in feats["numeric"] and feats["categorical"] == ["city"]
    assert ctx["train"]["best_score"] > 0.8           # real signal is learned
    # prediction-time replay of the same conversions
    raw = _housing(5, seed=1).drop(columns="price")
    meta = {"type_plan": ctx["type_plan"], "log_cols": ctx.get("log_cols", []),
            "indicators": ctx.get("indicators", [])}
    X = prepare(raw, meta)[list(ctx["X_train"].columns)]
    assert len(ctx["best_model"].predict(X)) == 5


def test_text_label_multiclass_trains(tmp_path):
    rng = np.random.default_rng(2)
    n = 600
    df = pd.DataFrame({"x": rng.normal(size=n), "g": rng.choice(list("abc"), n)})
    df["label"] = np.where(df.x > 0.5, "high", np.where(df.x < -0.5, "low", "mid"))
    path = tmp_path / "multi.csv"
    df.to_csv(path, index=False)
    _, ctx = run_pipeline(str(path), "label", artifacts=str(tmp_path / "art"))
    assert ctx["problem_type"] == "classification"
    assert ctx["label_classes"] == ["high", "low", "mid"]
    assert ctx["train"]["best_score"] > 0.8


def test_no_usable_columns_gives_friendly_error(tmp_path):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"comment": [f"note {i} {rng.integers(1e9)}" for i in range(300)],
                       "y": rng.normal(size=300)})
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(PipelineError) as info:
        run_pipeline(str(path), "y", artifacts=str(tmp_path / "art"))
    message, detail = friendly_error(info.value)
    assert "No usable input columns" in message and "comment" in message
    assert "Traceback" not in message and "0 feature(s)" not in message


def test_semicolon_csv_is_read(tmp_path):
    df = _housing(400)
    path = tmp_path / "semi.csv"
    df.to_csv(path, index=False, sep=";")
    _, ctx = run_pipeline(str(path), "price", artifacts=str(tmp_path / "art"))
    assert ctx["ingest"]["columns"] == df.shape[1]
