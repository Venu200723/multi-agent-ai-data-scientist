"""Report Generation Agent: assembles an HTML report from shared context."""
from datetime import datetime
from pathlib import Path
from ..core.agent import BaseAgent


class ReportAgent(BaseAgent):
    name = "report"

    def act(self, msg):
        c = self.ctx
        out = Path(c["options"].get("artifacts", "artifacts"))
        out.mkdir(parents=True, exist_ok=True)
        board = c["leaderboard"].round(4).to_html(index=False, border=0)
        insights = "".join(f"<li>{i}</li>" for i in c["eda"]["insights"])
        drivers = "".join(f"<li>{k}: {v}</li>" for k, v in
                          c["explain"]["global_importance"].items())
        cleaning = "".join(f"<li>{l}</li>" for l in c["clean"]["log"])
        html = f"""<html><head><title>AI Data Scientist Report</title></head><body>
<h1>Automated Analysis Report</h1>
<p>Generated {datetime.now():%d-%m-%Y %H:%M} | dataset: {c['source']} |
target: {c['target']} | task: {c['problem_type']}</p>
<h2>1. Data Cleaning</h2><ul>{cleaning}</ul>
<h2>2. Key Insights</h2><ul>{insights}</ul>
<h2>3. Model Leaderboard</h2>{board}
<p>Selected model: <b>{c['best_name']}</b></p>
<h2>4. What drives the prediction (SHAP)</h2><ul>{drivers}</ul>
</body></html>"""
        path = out / "report.html"
        path.write_text(html, encoding="utf-8")
        return {"report_path": str(path), "sections": 4}
