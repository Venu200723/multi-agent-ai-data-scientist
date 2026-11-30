"""EDA Agent: statistical profile, correlations and chart generation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..core.agent import BaseAgent


class EDAAgent(BaseAgent):
    name = "eda"

    def act(self, msg):
        df, target = self.ctx["clean_df"], self.ctx["target"]
        out = Path(self.ctx["options"].get("artifacts", "artifacts")) / "eda"
        out.mkdir(parents=True, exist_ok=True)
        num = df.select_dtypes("number")
        summary = num.describe().T.round(3)
        if target in num and num.shape[1] > 1:
            corr = (num.corr()[target].drop(target).dropna()
                    .sort_values(key=abs, ascending=False))
        else:
            import pandas as pd
            corr = pd.Series(dtype=float)
        charts = []
        for col in corr.index[:4]:
            fig, ax = plt.subplots(figsize=(4, 3))
            df[col].hist(ax=ax, bins=25, color="#4f81bd")
            ax.set_title(f"Distribution of {col}")
            path = out / f"hist_{col}.png"
            fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)
            charts.append(str(path))
        insights = []
        binary = df[target].nunique() == 2
        for col in df.select_dtypes(exclude="number").columns:
            if (df[col].nunique() <= 10 and binary
                    and self.ctx["problem_type"] == "classification"):
                rate = df.groupby(col)[target].mean().sort_values()
                insights.append(f"{target} rate is highest for {col}={rate.index[-1]} "
                                f"({rate.iloc[-1]:.1%}) and lowest for "
                                f"{col}={rate.index[0]} ({rate.iloc[0]:.1%})")
        for col, r in corr.head(3).items():
            insights.append(f"{col} has correlation {r:+.2f} with {target}")
        self.ctx["eda_summary"] = summary
        return {"top_correlations": corr.head(5).round(3).to_dict(),
                "insights": insights, "charts": charts}
