"""Data Ingestion Agent: loads files or database tables and validates them."""
from pathlib import Path
import pandas as pd
from ..core.agent import BaseAgent

READERS = {".csv": pd.read_csv, ".xlsx": pd.read_excel,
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
            raise ValueError("; ".join(issues))
        self.ctx["raw"] = df
        task = ("classification" if df[self.ctx["target"]].nunique() <= 20
                else "regression")
        self.ctx["problem_type"] = task
        return {"rows": len(df), "columns": df.shape[1], "problem_type": task,
                "dtypes": df.dtypes.astype(str).value_counts().to_dict()}
