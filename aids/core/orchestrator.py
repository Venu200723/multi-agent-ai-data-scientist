"""Orchestrator agent: plans the pipeline as a DAG and dispatches the agents."""
from __future__ import annotations
from typing import Dict, List
from .agent import BaseAgent, Message, SharedContext
from ..agents.ingestion import IngestionAgent
from ..agents.cleaning import CleaningAgent
from ..agents.eda import EDAAgent
from ..agents.features import FeatureEngineeringAgent
from ..agents.ml import MLAgent
from ..agents.xai import ExplainabilityAgent
from ..agents.chat import ConversationalAgent
from ..agents.report import ReportAgent
from ..agents.deploy import DeploymentAgent

# task -> (agent class, list of prerequisite tasks)
PIPELINE: Dict[str, tuple] = {
    "ingest":   (IngestionAgent, []),
    "clean":    (CleaningAgent, ["ingest"]),
    "eda":      (EDAAgent, ["clean"]),
    "features": (FeatureEngineeringAgent, ["clean"]),
    "train":    (MLAgent, ["features"]),
    "explain":  (ExplainabilityAgent, ["train"]),
    "report":   (ReportAgent, ["eda", "explain"]),
    "deploy":   (DeploymentAgent, ["train"]),
}


def topological_order(graph: Dict[str, tuple]) -> List[str]:
    order, seen = [], set()

    def visit(node):
        if node in seen:
            return
        for dep in graph[node][1]:
            visit(dep)
        seen.add(node)
        order.append(node)

    for n in graph:
        visit(n)
    return order


class Orchestrator(BaseAgent):
    name = "orchestrator"

    def __init__(self, context: SharedContext | None = None, target_score=0.75,
                 max_improve_loops=3):
        super().__init__(context or SharedContext())
        self.agents = {t: cls(self.ctx) for t, (cls, _) in PIPELINE.items()}
        self.chat = ConversationalAgent(self.ctx)
        self.target, self.loops = target_score, max_improve_loops

    def run(self, source: str, target: str, **options) -> SharedContext:
        self.ctx.update(source=source, target=target, options=options)
        for task in topological_order(PIPELINE):
            reply = self.agents[task].handle(Message(self.name, task, task))
            if reply.status == "FAILED":
                raise RuntimeError(f"{task} failed: {reply.payload['error']}")
            self.ctx[task] = reply.payload
            if task == "train":
                self._improve_if_needed()
        self.ctx["status"] = "DONE"
        return self.ctx

    def _improve_if_needed(self):
        """Feedback loop: widen the search when the best model is below target."""
        history = self.ctx.setdefault("tuning_history", [])
        for loop in range(self.loops):
            best = self.ctx["train"]["best_score"]
            history.append({"loop": loop, "model": self.ctx["best_name"],
                            "score": round(best, 4)})
            if best >= self.target:
                return
            self.logger.info("best %.3f < target %.3f -> tuning (loop %d)",
                             best, self.target, loop + 1)
            self.ctx["options"].update(tune=True, tune_iter=15 * (loop + 1))
            self.ctx["train"] = self.agents["train"].handle(
                Message(self.name, "train", "train")).payload
        history.append({"loop": self.loops, "model": self.ctx["best_name"],
                        "score": round(self.ctx["train"]["best_score"], 4)})

    def ask(self, question: str) -> dict:
        return self.chat.handle(Message("user", "chat", "chat",
                                        {"question": question})).payload
