"""Robust column-type detection shared by the cleaning, feature and API code.

Uploaded CSVs often carry numbers as text ("1,234", "₹5,000", "45 %", "12 kg"),
dates as text, booleans, pandas categories or the pandas 3 ``str`` dtype.
These helpers normalise all of that so the model always gets usable features,
regardless of the installed pandas / scikit-learn versions.
"""
from __future__ import annotations

import re
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

NULL_TOKENS = {"", "?", "-", "--", "na", "n/a", "nan", "null", "none", "missing",
               "#n/a", "nil", "undefined"}
NUMERIC_SHARE = 0.90       # share of non-null values that must parse as numbers
DATE_SHARE = 0.90          # share of non-null values that must parse as dates
# optional currency prefix, the number, optional short unit suffix (no digits)
_PREFIX_RE = re.compile(r"^(rs\.?|inr|usd|eur|gbp|us\$)", re.IGNORECASE)
_NUM_FULL_RE = re.compile(r"^([^\w.+-]{0,3})([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(\D{0,6})$")
_DATE_HINT = re.compile(r"\d{1,4}[-/.:]\d{1,2}(?:[-/.:]\d{1,4})?")
DATE_PARTS = ("year", "month", "day", "dayofweek")


class DataError(ValueError):
    """A problem with the user's data, explained in plain language.

    Agents raise this instead of a raw library error so the UI can show it as-is
    and the agent runner does not retry a deterministic failure.
    """


def is_text_like(s: pd.Series) -> bool:
    """object / pandas ``str`` / StringDtype columns (not category, bool, numbers)."""
    return (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)) \
        and not isinstance(s.dtype, pd.CategoricalDtype)


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA \
        or v is pd.NaT


def _clean_tokens(s: pd.Series) -> pd.Series:
    s = s.astype(object).where(s.notna(), None)
    s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
    return s.map(lambda v: None if isinstance(v, str) and v.lower() in NULL_TOKENS
                 else v)


def parse_numeric(s: pd.Series) -> pd.Series:
    """'₹1,234.5', '45 %', '12 kg', '(300)' -> floats; anything else -> NaN."""
    s = _clean_tokens(s)

    def one(v):
        if _missing(v):
            return np.nan
        if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
            return float(v)
        text = str(v).replace(",", "").replace("\u00a0", "").replace(" ", "")
        neg = text.startswith("(") and text.endswith(")")
        m = _NUM_FULL_RE.match(_PREFIX_RE.sub("", text.strip("()")))
        if not m:
            return np.nan                    # e.g. 'City9', 'A12B' are labels
        val = float(m.group(2))
        return -val if neg else val

    return pd.to_numeric(s.map(one), errors="coerce").astype(float)


def looks_numeric(s: pd.Series) -> bool:
    nonnull = _clean_tokens(s).dropna()
    if nonnull.empty:
        return False
    sample = nonnull.sample(min(len(nonnull), 2000), random_state=0)
    return parse_numeric(sample).notna().mean() >= NUMERIC_SHARE


def parse_dates(s: pd.Series) -> pd.Series:
    s = _clean_tokens(s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=_dayfirst(s))
        except (TypeError, ValueError):
            out = pd.to_datetime(s, errors="coerce")
    return out


def _dayfirst(s: pd.Series) -> bool:
    """Guess dd-mm vs mm-dd: if any first field > 12 it must be the day."""
    first = s.dropna().astype(str).str.extract(r"^(\d{1,2})[-/.]")[0].dropna()
    return bool(len(first)) and (pd.to_numeric(first, errors="coerce") > 12).any()


def looks_like_date(s: pd.Series) -> bool:
    nonnull = _clean_tokens(s).dropna().astype(str)
    if nonnull.empty:
        return False
    sample = nonnull.sample(min(len(nonnull), 500), random_state=0)
    if sample.str.contains(_DATE_HINT).mean() < DATE_SHARE:
        return False
    return parse_dates(sample).notna().mean() >= DATE_SHARE


def expand_dates(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Replace each datetime column with numeric year/month/day/dayofweek columns."""
    made = []
    for col in cols:
        if col not in df:
            continue
        d = df[col] if pd.api.types.is_datetime64_any_dtype(df[col]) else parse_dates(df[col])
        for part in DATE_PARTS:
            name = f"{col}_{part}"
            df[name] = getattr(d.dt, part).astype(float)
            made.append(name)
        df.drop(columns=col, inplace=True)
    return made


def normalise_types(df: pd.DataFrame, skip=()) -> Dict[str, List[str]]:
    """In-place: fix dtypes of every column except ``skip``.

    Returns {"numeric": [...], "dates": [...], "bools": [...], "categories": [...]}
    describing what was converted, so the same steps can be replayed on new
    records at prediction time (see ``apply_type_plan``).
    """
    plan = {"numeric": [], "dates": [], "bools": [], "categories": []}
    for col in list(df.columns):
        if col in skip:
            continue
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            df[col] = s.astype(float); plan["bools"].append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            plan["dates"].append(col)
        elif isinstance(s.dtype, pd.CategoricalDtype):
            df[col] = s.astype(object).where(s.notna(), np.nan)
            plan["categories"].append(col)
            if looks_numeric(df[col]):
                df[col] = parse_numeric(df[col]); plan["numeric"].append(col)
        elif is_text_like(s):
            if looks_numeric(s):
                df[col] = parse_numeric(s); plan["numeric"].append(col)
            elif looks_like_date(s):
                plan["dates"].append(col)
            else:
                low = s.dropna().astype(str).str.strip().str.lower()
                if len(low) and low.isin(["true", "false", "yes", "no"]).all() \
                        and low.nunique() <= 2:
                    df[col] = _clean_tokens(s).map(
                        lambda v: np.nan if _missing(v) else
                        float(str(v).lower() in ("true", "yes")))
                    plan["bools"].append(col)
                else:
                    # plain python strings + NaN: works with every pandas/sklearn combo
                    df[col] = _clean_tokens(s).map(
                        lambda v: np.nan if _missing(v) else str(v)).astype(object)
    plan["date_features"] = expand_dates(df, plan["dates"])
    return plan


def apply_type_plan(df: pd.DataFrame, plan: Dict[str, List[str]]) -> pd.DataFrame:
    """Replay ``normalise_types`` conversions on new records (prediction time)."""
    df = df.copy()
    for col in plan.get("numeric", []):
        if col in df:
            df[col] = parse_numeric(df[col])
    for col in plan.get("bools", []):
        if col in df:
            df[col] = df[col].map(lambda v: np.nan if _missing(v) else
                                  float(str(v).strip().lower() in ("true", "yes", "1", "1.0")))
    expand_dates(df, [c for c in plan.get("dates", []) if c in df])
    return df


def coerce_target(s: pd.Series) -> pd.Series:
    """Turn a numbers-as-text target ('1,200') into floats when possible."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(int)
    if is_text_like(s) or isinstance(s.dtype, pd.CategoricalDtype):
        if looks_numeric(s.astype(object)):
            return parse_numeric(s)
        return _clean_tokens(s).map(lambda v: np.nan if _missing(v) else str(v)).astype(object)
    return s
