"""Feature Engineering Agent: derived features, encoding and scaling."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ..core.agent import BaseAgent
from ..core.dtypes import DataError, apply_type_plan

MAX_LEVELS = 30          # one-hot keeps the 30 most frequent levels (+ "other")
FREE_TEXT = 0.50         # text columns with >50% unique values are free text / ids


def prepare(df, meta):
    """Re-create engineered columns for new records at prediction time."""
    df = df.copy()
    for col in meta.get("indicators", []):
        df[f"Has{col}"] = df[col].notna().astype(int) if col in df else 0
    FeatureEngineeringAgent.apply_recipes(None, df, meta.get("recipes", []))
    df = apply_type_plan(df, meta.get("type_plan", {}))
    for col in meta.get("log_cols", []):
        df[f"Log{col}"] = np.log1p(pd.to_numeric(df[col]))
    return df


class FeatureEngineeringAgent(BaseAgent):
    name = "features"

    def apply_recipes(self, df, recipes):
        """Recipes are proposed by the LLM (or user) and validated here."""
        made = []
        for r in recipes:
            try:
                if "regex" in r:
                    df[r["name"]] = (df[r["source"]].str.extract(r["regex"])[0]
                                     .str.strip())
                    if "keep" in r:
                        df.loc[~df[r["name"]].isin(r["keep"]), r["name"]] = "Other"
                elif "bins" in r:
                    df[r["name"]] = pd.cut(df[r["source"]], r["bins"],
                                           labels=r["labels"]).astype(str)
                else:
                    df[r["name"]] = df.eval(r["expr"])
                    if df[r["name"]].dtype == bool:
                        df[r["name"]] = df[r["name"]].astype(int)
                made.append(r["name"])
            except Exception as exc:                 # reject unsafe/invalid recipe
                if self is not None:
                    self.logger.warning("recipe %s rejected: %s", r.get("name"), exc)
        return made

    def act(self, msg):
        df, target = self.ctx["clean_df"].copy(), self.ctx["target"]
        opts = self.ctx["options"]
        made = self.apply_recipes(df, opts.get("recipes", []))
        log_cols = []
        for col in df.select_dtypes("number").columns.drop(target, errors="ignore"):
            if (df[col].nunique() > 20 and df[col].min() >= 0
                    and df[col].skew() > 2):                    # heavy right skew
                df[f"Log{col}"] = np.log1p(df[col]); log_cols.append(col)
        made += [f"Log{c}" for c in log_cols]
        for col in df.columns:                       # recipes may add bool columns
            if col != target and pd.api.types.is_bool_dtype(df[col]):
                df[col] = df[col].astype(int)
        drop = [c for c in self.ctx.get("text_columns", []) if c in df]
        num = [c for c in df.columns if c != target and c not in drop
               and pd.api.types.is_numeric_dtype(df[c])
               and df[c].notna().any() and df[c].nunique() > 1]
        # everything else that is not numeric: object, pandas 3 "str", category ...
        cat = [c for c in df.columns if c != target and c not in drop and c not in num
               and not pd.api.types.is_numeric_dtype(df[c])
               and not pd.api.types.is_datetime64_any_dtype(df[c])]
        free_text = [c for c in cat if df[c].nunique() > FREE_TEXT * len(df)]
        drop += free_text
        cat = [c for c in cat if c not in free_text and df[c].nunique() > 1]
        constant = [c for c in df.columns if c != target and c not in drop
                    and c not in num + cat]
        if not num and not cat:
            detail = []
            if drop:
                detail.append("free-text / identifier columns: " + ", ".join(drop))
            if constant:
                detail.append("empty or constant columns: " + ", ".join(constant))
            raise DataError(
                "No usable input columns were found to predict "
                f"'{target}'. Every other column was set aside"
                + (f" ({'; '.join(detail)})" if detail else "")
                + ". Upload a dataset with at least one numeric or categorical "
                "column besides the target.")
        drop += constant
        for c in cat:                                # uniform dtype for sklearn
            df[c] = df[c].map(lambda v: np.nan if pd.isna(v) else str(v)).astype(object)
        X, y = df[num + cat], df[target]
        transformers = []
        if num:
            transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                                  ("sc", StandardScaler())]), num))
        if cat:
            transformers.append(("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     max_categories=MAX_LEVELS,
                                     sparse_output=False))]), cat))
        pre = ColumnTransformer(transformers)
        strat = None
        if self.ctx["problem_type"] == "classification":
            counts = y.value_counts()
            if counts.min() >= 2:
                strat = y
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=strat,
                                              random_state=opts.get("seed", 42))
        self.ctx.update(log_cols=log_cols, preprocessor=pre, feature_columns=num + cat, X_train=Xtr, X_test=Xte,
                        y_train=ytr, y_test=yte)
        return {"numeric": num, "categorical": cat, "created": made,
                "dropped": drop, "train_rows": len(Xtr), "test_rows": len(Xte)}
