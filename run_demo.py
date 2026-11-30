"""Run the complete autonomous pipeline on the Titanic sample dataset."""
import json, warnings
warnings.filterwarnings("ignore")
from aids.core.orchestrator import Orchestrator

RECIPES = [   # derived features proposed by the LLM planner, validated by the FE agent
    {"name": "Title", "source": "Name", "regex": r",\s*([^\.]+)\.",
     "keep": ["Mr", "Mrs", "Miss", "Master"]},
    {"name": "FamilySize", "expr": "SibSp + Parch + 1"},
    {"name": "IsAlone", "expr": "(SibSp + Parch) == 0"},
    {"name": "FarePerPerson", "expr": "Fare / (SibSp + Parch + 1)"},
]

if __name__ == "__main__":
    orch = Orchestrator(target_score=0.80, max_improve_loops=2)
    ctx = orch.run("titanic.csv", "Survived", recipes=RECIPES,
                   artifacts="artifacts/demo")
    print(json.dumps(ctx["ingest"], indent=1, default=str))
    print("\n".join(ctx["clean"]["log"]))
    print(ctx["features"])
    print(ctx["leaderboard"].round(4).to_string(index=False))
    print(ctx.get("tuning_history"))
    print(json.dumps(ctx["explain"], indent=1))
    for q in ["How many passengers are in the data?",
              "What is the survived rate by sex?",
              "Show the average of fare by pclass",
              "Which model is best?",
              "Why do passengers survive? What are the important factors?",
              "Which columns had missing values?"]:
        print("Q:", q, "\nA:", orch.ask(q)["answer"])
    print(json.dumps([h for h in ctx.history if h["event"] == "done"], indent=0))
