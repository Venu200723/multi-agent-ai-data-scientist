"""Deployment Agent: versions the best pipeline in a local model registry."""
import json
from datetime import datetime
from pathlib import Path
import joblib
from ..core.agent import BaseAgent


class DeploymentAgent(BaseAgent):
    name = "deploy"

    def act(self, msg):
        c = self.ctx
        reg = Path(c["options"].get("artifacts", "artifacts")) / "registry"
        reg.mkdir(parents=True, exist_ok=True)
        version = f"v{len(list(reg.glob('*.joblib'))) + 1}"
        path = reg / f"model_{version}.joblib"
        joblib.dump(c["best_model"], path)
        meta = {"version": version, "model": c["best_name"],
                "target": c["target"], "problem_type": c["problem_type"],
                "features": list(c["X_train"].columns),
                "indicators": c.get("indicators", []),
                "recipes": c["options"].get("recipes", []),
                "log_cols": c.get("log_cols", []),
                "type_plan": c.get("type_plan", {}),
                "label_classes": c.get("label_classes"),
                "metrics": {k: round(float(v), 4) for k, v in
                            c["leaderboard"].iloc[0].drop("model").items()},
                "created": datetime.now().isoformat(timespec="seconds")}
        (reg / f"model_{version}.json").write_text(json.dumps(meta, indent=2))
        (reg / "latest.txt").write_text(version)
        return {"model_path": str(path), "version": version,
                "endpoint": "/predict"}
