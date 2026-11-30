"""Feature Engineering Agent: derived features, encoding and scaling."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ..core.agent import BaseAgent

MAX_LEVELS = 30          # categorical columns with more levels are dropped


def prepare(df, meta):
    """Re-create engineered columns for new records at prediction time."""
    df = df.copy()
    for col in meta.get("indicators", []):
        df[f"Has{col}"] = df[col].notna().astype(int) if col in df else 0
    FeatureEngineeringAgent.apply_recipes(None, df, meta.get("recipes", []))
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
        drop = list(self.ctx.get("text_columns", []))
        cat = [c for c in df.select_dtypes(exclude="number").columns
               if c != target and c not in drop]
        drop += [c for c in cat if df[c].nunique() > MAX_LEVELS]
        cat = [c for c in cat if c not in drop]
        num = [c for c in df.select_dtypes("number").columns if c != target]
        X, y = df[num + cat], df[target]
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
        strat = y if self.ctx["problem_type"] == "classification" else None
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=strat,
                                              random_state=opts.get("seed", 42))
        self.ctx.update(log_cols=log_cols, preprocessor=pre, X_train=Xtr, X_test=Xte,
                        y_train=ytr, y_test=yte)
        return {"numeric": num, "categorical": cat, "created": made,
                "dropped": drop, "train_rows": len(Xtr), "test_rows": len(Xte)}
