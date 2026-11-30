import json, warnings; warnings.filterwarnings("ignore")
import logging; logging.disable(logging.INFO)
from aids.core.orchestrator import Orchestrator
from run_demo import RECIPES
o = Orchestrator(target_score=0.5); o.run("titanic.csv", "Survived", recipes=RECIPES, artifacts="artifacts/chat")
T = [("How many rows are there?", "count"), ("how many passengers travelled", "count"), ("How many records does the file have", "count"),
("Which columns have missing values?", "missing"), ("show missing data", "missing"), ("Is anything missing in age?", "missing"),
("What is the survived rate by sex", "rate_by"), ("survived rate by pclass", "rate_by"), ("Give me the survived rate by embarked", "rate_by"),
("average of fare by pclass", "group_mean"), ("mean of age by sex", "group_mean"), ("What is the average of age by pclass?", "group_mean"),
("rate of survived by title", "group_mean"), ("Which model is best?", "best_model"), ("which model should I deploy", "best_model"),
("Tell me the best model", "best_model"), ("What are the important features?", "importance"), ("Why did passengers survive?", "importance"),
("What drives survival?", "importance"), ("Which factors are most influential?", "importance"), ("Show correlation with the target", "correlation"),
("what correlates with survival", "correlation"), ("How are the features correlated?", "correlation"), ("Plot a pie chart of ticket prices", "llm"),
("Compare survival of children and adults", "llm"), ("What is the median fare for women in first class?", "llm"), ("Average fare per family size", "llm"),
("survival percentage by gender", "rate_by"), ("Number of passengers per class", "count"), ("Which deck had the most survivors?", "llm")]
ok = 0; rows = []
for q, exp in T:
    r = o.ask(q); r.setdefault("intent", "error"); r.setdefault("answer", r.get("error", "")); hit = r["intent"] == exp; ok += hit
    ans_ok = not r["answer"].startswith("I could not") and "error" not in r
    rows.append((q, exp, r["intent"], hit, r["answer"][:70]))
for x in rows: print(x)
print("intent accuracy", ok, len(T), ok / len(T))
json.dump({"rows": rows, "acc": ok / len(T)}, open("chat_eval.json", "w"), indent=1)
