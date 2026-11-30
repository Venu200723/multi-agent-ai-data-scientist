"""Data Ingestion Agent: loads files or database tables and validates them."""
from pathlib import Path
import pandas as pd
from ..core.agent import BaseAgent
from ..core.dtypes import DataError, coerce_target

def read_csv_robust(source, **kw) -> pd.DataFrame:
    """read_csv that also copes with ';' / tab separators and non-UTF-8 files."""
    def attempt(**extra):
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, **{**kw, **extra})
    try:
        df = attempt()
    except UnicodeDecodeError:
        df = attempt(encoding="latin-1")
    if df.shape[1] == 1:                      # probably not comma separated
        try:
            alt = attempt(sep=None, engine="python")
        except UnicodeDecodeError:
            alt = attempt(sep=None, engine="python", encoding="latin-1")
        except Exception:                     # noqa: BLE001 - keep the first read
            alt = df
        if alt.shape[1] > 1:
            df = alt
    df.columns = [str(c).strip() for c in df.columns]
    return df


READERS = {".csv": read_csv_robust, ".xlsx": pd.read_excel,
           ".xls": pd.read_excel, ".json": pd.read_json,
           ".parquet": pd.read_parquet}


class IngestionAgent(BaseAgent):
    name = "ingestion"
    MAX_ROWS = 2_000_000

    def load(self, source: str) -> pd.DataFrame:
        if source.startswith(("sqlite://", "postgresql://", "mysql+pymysql://")):
            from sqlalchemy import create_engine
            uri, table = source.rsplit("/", 1)[0], source.rsplit("/", 1)[1]
            return pd.read_sql_table(table, create_engine(uri))
        ext = Path(source).suffix.lower()
        if ext not in READERS:
            raise ValueError(f"unsupported file type: {ext}")
        return READERS[ext](source)

    def validate(self, df: pd.DataFrame, target: str) -> list:
        issues = []
        if df.empty:
            issues.append("dataset is empty")
        if len(df) > self.MAX_ROWS:
            issues.append(f"more than {self.MAX_ROWS} rows")
        if target not in df.columns:
            issues.append(f"target column '{target}' not found")
        elif df[target].isna().all():
            issues.append("target column has no values")
        if df.columns.duplicated().any():
            issues.append("duplicate column names")
        return issues

    def act(self, msg):
        df = self.load(self.ctx["source"])
        issues = self.validate(df, self.ctx["target"])
        if issues:
            raise DataError("; ".join(issues))
        self.ctx["raw"] = df
        y = coerce_target(df[self.ctx["target"]]).dropna()
        if pd.api.types.is_numeric_dtype(y):
            task = "classification" if y.nunique() <= 20 else "regression"
        elif y.nunique() <= max(20, int(0.05 * len(y))) and y.nunique() <= 100:
            task = "classification"              # text labels, e.g. "low/mid/high"
        else:
            raise DataError(
                f"The target column '{self.ctx['target']}' is text with "
                f"{y.nunique():,} different values, so it can't be predicted. Pick a "
                "numeric column (regression) or a column with a few categories "
                "(classification).")
        if task == "classification" and y.nunique() < 2:
            raise DataError(f"The target column '{self.ctx['target']}' has only one "
                            "value, so there is nothing to predict.")
        self.ctx["problem_type"] = task
        return {"rows": len(df), "columns": df.shape[1], "problem_type": task,
                "dtypes": df.dtypes.astype(str).value_counts().to_dict()}
