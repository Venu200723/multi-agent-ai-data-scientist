"""Data Cleaning Agent: rule-based, fully logged data repair."""
import numpy as np
import pandas as pd
from ..core.agent import BaseAgent


class CleaningAgent(BaseAgent):
    name = "cleaning"
    DROP_MISSING = 0.60      # drop a column when >60% of values are missing
    ID_UNIQUE = 0.95         # treat as identifier when >95% values are unique

    def act(self, msg):
        df, target = self.ctx["raw"].copy(), self.ctx["target"]
        log = []
        before = len(df)
        df = df.drop_duplicates()
        log.append(f"removed {before - len(df)} duplicate rows")
        df = df.dropna(subset=[target])

        for col in list(df.columns):
            if col == target:
                continue
            miss = df[col].isna().mean()
            uniq = df[col].nunique() / len(df)
            if miss > self.DROP_MISSING:
                df[f"Has{col}"] = df[col].notna().astype(int)
                df = df.drop(columns=col)
                self.ctx.setdefault("indicators", []).append(col)
                log.append(f"{col}: {miss:.0%} missing -> indicator Has{col}, dropped")
            elif uniq > self.ID_UNIQUE and not pd.api.types.is_numeric_dtype(df[col]):
                self.ctx.setdefault("text_columns", []).append(col)
                log.append(f"{col}: identifier/free text, kept for feature extraction")
            elif uniq > self.ID_UNIQUE and pd.api.types.is_integer_dtype(df[col]):
                df = df.drop(columns=col)
                log.append(f"{col}: integer identifier, dropped")

        for col in df.columns.drop(target):
            if df[col].isna().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    fill = df[col].median()
                else:
                    fill = df[col].mode().iloc[0]
                n = int(df[col].isna().sum())
                df[col] = df[col].fillna(fill)
                log.append(f"{col}: imputed {n} values with {fill}")

        outliers = {}
        for col in df.select_dtypes("number").columns.drop(target, errors="ignore"):
            q1, q3 = df[col].quantile([0.25, 0.75])
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            n = int(((df[col] < lo) | (df[col] > hi)).sum())
            if n and df[col].nunique() > 10:
                outliers[col] = n          # flagged, capped only for linear models
        self.ctx["clean_df"] = df
        self.ctx["outliers"] = outliers
        return {"rows": len(df), "columns": df.shape[1], "log": log,
                "outliers": outliers}
