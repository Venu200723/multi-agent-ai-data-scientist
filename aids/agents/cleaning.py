"""Data Cleaning Agent: rule-based, fully logged data repair."""
import numpy as np
import re
import pandas as pd
from ..core.agent import BaseAgent
from ..core.dtypes import coerce_target, normalise_types

ID_NAME = re.compile(r"(^|_|\b)(id|uuid|index|serial|sno|s\.no|row)(_|\b|$)", re.IGNORECASE)


class CleaningAgent(BaseAgent):
    name = "cleaning"
    DROP_MISSING = 0.60      # drop a column when >60% of values are missing
    ID_UNIQUE = 0.95         # treat as identifier when >95% values are unique

    @staticmethod
    def _is_integer_id(s):
        """Row counters / keys: integer-valued, nearly unique and either named
        like an id or a (near) consecutive sequence."""
        if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            return False
        vals = s.dropna()
        if vals.empty or not (vals == vals.round()).all():
            return False
        if ID_NAME.search(str(s.name)):
            return True
        span = vals.max() - vals.min() + 1
        return span <= 1.5 * vals.nunique()

    def act(self, msg):
        df, target = self.ctx["raw"].copy(), self.ctx["target"]
        log = []
        before = len(df)
        df = df.drop_duplicates()
        log.append(f"removed {before - len(df)} duplicate rows")
        df[target] = coerce_target(df[target])
        df = df.dropna(subset=[target])
        if df.empty:
            from ..core.dtypes import DataError
            raise DataError(f"The target column '{target}' has no usable values "
                            "after cleaning.")
        if self.ctx.get("problem_type") == "classification":
            labels = sorted(df[target].unique(), key=lambda v: (str(type(v)), v))
            if list(labels) != list(range(len(labels))):
                # models (XGBoost, binary F1) need labels 0..k-1
                self.ctx["label_classes"] = [v.item() if hasattr(v, "item") else v
                                             for v in labels]
                df[target] = df[target].map({v: i for i, v in enumerate(labels)}).astype(int)
                log.append(f"{target}: encoded labels {labels[:10]} as 0..{len(labels) - 1}")
            else:
                df[target] = df[target].astype(int)
        # Fix column types first: numbers stored as text ("1,234", "₹500", "3 BHK"),
        # dates stored as text, booleans, categories and the pandas 3 'str' dtype.
        plan = normalise_types(df, skip={target})
        self.ctx["type_plan"] = plan
        if plan["numeric"]:
            log.append(f"converted text to numbers: {', '.join(plan['numeric'])}")
        if plan["dates"]:
            log.append(f"expanded dates into year/month/day/weekday: "
                       f"{', '.join(plan['dates'])}")
        if plan["bools"]:
            log.append(f"converted yes/no columns to 0/1: {', '.join(plan['bools'])}")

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
            elif uniq > self.ID_UNIQUE and self._is_integer_id(df[col]):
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
        if df.shape[1] < 2:
            from ..core.dtypes import DataError
            raise DataError("After cleaning there are no input columns left to learn "
                            f"from (only the target '{target}'). " + " ".join(log))
        self.ctx["clean_df"] = df
        self.ctx["outliers"] = outliers
        return {"rows": len(df), "columns": df.shape[1], "log": log,
                "outliers": outliers}
