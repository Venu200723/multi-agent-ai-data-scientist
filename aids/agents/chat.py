"""Conversational AI Agent: answers natural-language questions about the data."""
import json, os, re
import pandas as pd
from ..core.agent import BaseAgent

SYSTEM_PROMPT = """You are a data analyst. The pandas DataFrame `df` has columns:
{schema}. Answer the user's question by returning JSON with keys
"code" (one pandas expression assigned to `result`) and "explanation".
Never import modules, read files or access the network."""


class ConversationalAgent(BaseAgent):
    name = "chat"
    RULES = [
        (r"how many (rows|records|passengers|samples)", "count"),
        (r"missing", "missing"),
        (r"(rate|average|mean) of (\w+) by (\w+)", "group_mean"),
        (r"(\w+) rate by (\w+)", "rate_by"),
        (r"best model|which model", "best_model"),
        (r"(important|influen|why|drivers?)", "importance"),
        (r"correlat", "correlation"),
    ]

    def parse(self, q):
        q = q.lower()
        for pattern, intent in self.RULES:
            m = re.search(pattern, q)
            if m:
                return intent, m.groups()
        return "llm", ()

    def resolve(self, word, df):
        """Map a loosely typed word to the closest column name."""
        for col in df.columns:
            if col.lower() == word or col.lower().startswith(word[:4]):
                return col
        raise KeyError(f"no column like '{word}'")

    def ask_llm(self, question, df):
        """Fallback for open questions (requires LLM_API_KEY)."""
        if not os.getenv("LLM_API_KEY"):
            return "I could not map that question to an analysis yet.", None
        import httpx
        schema = ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items())
        r = httpx.post(os.getenv("LLM_URL"), timeout=30, headers={
            "Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"}, json={
            "messages": [{"role": "system",
                          "content": SYSTEM_PROMPT.format(schema=schema)},
                         {"role": "user", "content": question}]})
        plan = json.loads(r.json()["choices"][0]["message"]["content"])
        if re.search(r"import|open\(|exec|eval|__", plan["code"]):
            raise ValueError("generated code rejected by safety filter")
        scope = {"df": df.copy(), "pd": pd}
        exec(plan["code"], {"__builtins__": {}}, scope)       # sandboxed namespace
        return plan["explanation"], scope.get("result")

    def act(self, msg):
        c, q = self.ctx, msg.payload["question"]
        df, target = c["clean_df"], c["target"]
        intent, g = self.parse(q)
        if intent == "count":
            ans = f"The cleaned dataset has {len(df)} rows and {df.shape[1]} columns."
        elif intent == "missing":
            ans = "Missing values in the raw data: " + ", ".join(
                f"{k}={v}" for k, v in c["raw"].isna().sum().items() if v)
        elif intent in ("group_mean", "rate_by"):
            val = self.resolve(g[-2], df) if intent == "group_mean" else target
            by = self.resolve(g[-1], df)
            res = df.groupby(by)[val].mean().round(3)
            ans = f"Mean of {val} by {by}: " + ", ".join(
                f"{k}: {v:.1%}" if res.max() <= 1 else f"{k}: {v}"
                for k, v in res.items())
        elif intent == "best_model":
            b = c["leaderboard"].iloc[0]
            ans = (f"The best model is {b['model']} with cross-validated score "
                   f"{b.iloc[1]:.3f} and test F1 {b.get('f1', float('nan')):.3f}.")
        elif intent == "importance":
            imp = c["explain"]["global_importance"]
            ans = "The strongest drivers of the prediction are " + ", ".join(
                list(imp)[:4]) + " (mean |SHAP| ranking)."
        elif intent == "correlation":
            ans = "Top correlations with the target: " + json.dumps(
                c["eda"]["top_correlations"])
        else:
            ans, _ = self.ask_llm(q, df)
        c.setdefault("chat_history", []).append({"q": q, "a": ans})
        return {"intent": intent, "answer": ans}
