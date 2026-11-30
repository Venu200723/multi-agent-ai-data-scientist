# Multi-Agent Autonomous AI Data Scientist

A multi-agent machine learning system that takes a tabular dataset, cleans and profiles it, engineers features, trains and ranks several models, explains the winner with SHAP, writes a report, and answers questions about the data.

**Takshashila University** · Department of Artificial Intelligence and Data Science · Team 2 · Mini Project-I (`U23CE3P34`) · Guide: **Dr. P.C. Sridevi**

[Project site](https://venu200723.github.io/multi-agent-ai-data-scientist/) · [Live app (Streamlit)](https://multi-agent-ai-data-scientist.streamlit.app)

---

## Overview

Manual data-science work is slow and easy to get wrong: cleaning, EDA, feature design, model selection and explanation are usually handled as separate, loosely documented steps. This project treats each of those steps as a **specialist agent** that reads and writes a shared blackboard. An **orchestrator** plans the work as a DAG, runs the agents in topological order, and (optionally) opens a feedback loop that retunes models when the best score is below a target.

The system was evaluated on three public datasets:

| Dataset | Task | Best model | Headline metric |
| --- | --- | --- | --- |
| Titanic survival | Classification | Random Forest | CV F1 **0.782**, test accuracy **0.810** |
| Breast cancer (Wisconsin) | Classification | Logistic Regression | CV F1 **0.977**, test accuracy **0.982**, ROC-AUC **0.996** |
| Diabetes progression | Regression | Ridge | CV R² **0.481**, test RMSE **53.78** |

On Titanic, a rule-based conversational agent answered 23 of 30 held-out questions with the correct intent (76.7%). Average prediction latency for the deployed Titanic model was about **18 ms**.

## Architecture

The pipeline is a directed acyclic graph of eight work agents, plus a conversational agent used after the run.

![System block diagram](fig/block.png)

| Agent | Role |
| --- | --- |
| **Ingestion** | Loads CSV / Excel / JSON / Parquet (or a SQL table) and validates the target column. Infers classification vs. regression. |
| **Cleaning** | Drops duplicates, imputes missing values, flags high-missing columns, removes identifier fields — every action is logged. |
| **EDA** | Summary statistics, target correlations, histograms and written insights. |
| **Feature engineering** | Applies validated recipes (e.g. Title, FamilySize, FarePerPerson on Titanic), log-transforms skewed numerics, builds a scikit-learn preprocessor. |
| **Machine learning** | Trains a bank of models (logistic regression, decision tree, k-NN, SVM, random forest, gradient boosting, XGBoost; linear / ridge / tree ensembles for regression), ranks them by 5-fold CV, and can run randomized hyper-parameter search. |
| **Explainability** | Global and local SHAP explanations of the winning model. |
| **Report** | Writes a self-contained HTML report of the run. |
| **Deployment** | Serialises the winning pipeline into a versioned model registry. |
| **Conversation** | Answers natural-language questions with rule-based intents (counts, missing values, group rates, best model, feature importance, correlations). An optional LLM fallback is used only when `LLM_API_KEY` is set. |

The orchestrator dispatches tasks only after their prerequisites have succeeded, and can loop the ML agent when the best cross-validated score is below a configured target.

![Pipeline flow](fig/flow.png)

## Results

Figures below are from `results.json`, produced by the same pipeline that ships in this repository (`make_results.py`).

### Titanic — model leaderboard (base run, 5.66 s)

| Model | CV F1 | CV std | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.777 | 0.020 | 0.816 | 0.790 | 0.710 | 0.748 | 0.845 |
| Gradient Boosting | 0.769 | 0.033 | 0.804 | 0.783 | 0.681 | 0.729 | 0.841 |
| Logistic Regression | 0.768 | 0.031 | 0.832 | 0.791 | 0.768 | 0.779 | 0.864 |
| Decision Tree | 0.762 | 0.016 | 0.777 | 0.754 | 0.623 | 0.683 | 0.829 |
| XGBoost | 0.759 | 0.027 | 0.810 | 0.778 | 0.710 | 0.742 | 0.839 |
| Support Vector Machine | 0.751 | 0.020 | 0.832 | 0.810 | 0.739 | 0.773 | 0.844 |
| K-Nearest Neighbors | 0.735 | 0.007 | 0.793 | 0.735 | 0.725 | 0.730 | 0.838 |

After the auto-tuning loop the selected model is **Random Forest** with CV F1 **0.782**. The strongest SHAP drivers are `Title_Mr`, `Sex_male`, `Sex_female` and `HasCabin`. Survival is highest for women (74.2%) and first-class passengers (63.0%).

![SHAP summary](fig/shap.png)

### Breast cancer

Logistic Regression leads (CV F1 0.977, test accuracy 0.982, ROC-AUC 0.996). SVM is a close second on discrimination (ROC-AUC 0.996).

### Diabetes

Ridge leads on cross-validated R² (0.481). Test RMSE values across the five regressors sit in a tight band around 53.7–54.9.

## How to run

Python **3.11** or newer is recommended (3.11 is what Streamlit Community Cloud uses; 3.12 and 3.13 also work).

```bash
git clone https://github.com/Venu200723/multi-agent-ai-data-scientist.git
cd multi-agent-ai-data-scientist
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Command-line pipeline (Titanic demo)

```bash
python run_demo.py
```

This runs the full agent DAG on `titanic.csv` with the Title / FamilySize / FarePerPerson recipes, prints the leaderboard, SHAP drivers and a few chat answers, and writes artefacts to `artifacts/demo/`.

A shorter programmatic call (no auto-tuning, same agents) looks like:

```python
from app import run_pipeline

orch, ctx = run_pipeline("titanic.csv", "Survived")
print(ctx["best_name"], ctx["train"]["best_score"])
print(orch.ask("Which model is best?")["answer"])
```

### Streamlit web app

```bash
streamlit run app.py
```

The app lets you use the bundled Titanic, breast-cancer or diabetes files, or upload your own CSV, choose the target column, inspect EDA and the model leaderboard, view SHAP importance, and chat with the data.

### REST API

```bash
uvicorn aids.api.main:app --reload
# GET  /health
# POST /upload
# POST /pipeline/run
# GET  /pipeline/{job_id}
# POST /chat
# POST /predict?job_id=...
```

### Tests

```bash
python -m pytest tests/test_pipeline.py -q
python test_api.py          # needs a finished pipeline job for some endpoints
```

`experiments/exp.py` and `experiments/diag.py` regenerate the comparison tables and architecture diagrams used in the mini-project report.

## Deploying the web app (free, no credit card)

The app is written for **[Streamlit Community Cloud](https://streamlit.io/cloud)**:

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. Click **New app**, select this repository, branch `main`, and main file **`app.py`**.
3. Use Python 3.11 (see `runtime.txt`). Dependencies install from `requirements.txt`.

No secrets are required for the default rule-based chat. If you later want the optional LLM fallback, add `LLM_API_KEY` and `LLM_URL` in the app's Streamlit secrets (never commit them).

The static project site is published with **GitHub Pages** from the `docs/` folder on `main`:
[https://venu200723.github.io/multi-agent-ai-data-scientist/](https://venu200723.github.io/multi-agent-ai-data-scientist/)

## Project layout

```
app.py                 Streamlit front end (entry point for Community Cloud)
run_demo.py            End-to-end Titanic demo, including feature recipes
aids/core/             Base agent, shared context, orchestrator
aids/agents/           Ingestion, cleaning, EDA, features, ML, XAI, report, deploy, chat
aids/api/              FastAPI gateway
tests/                 Pipeline + app-function tests
docs/                  GitHub Pages site
fig/                   Architecture and result figures
titanic.csv, breast_cancer.csv, diabetes.csv
results.json           Recorded pipeline results used in the report
experiments/           Stand-alone experiment and diagram scripts
```

## Team

| Name | Register number |
| --- | --- |
| Venu Gopal | TU6241103111130 |
| Sai Jayanth | TU6241103111033 |
| V.V.N.S. Manikanta Saketh | TU6241103111161 |
| Katakam Dinesh Reddy | TU6241103111069 |

**Guide:** Dr. P.C. Sridevi · Takshashila University · B.Tech. AI & Data Science (Team 2)

## License

This project is released under the [MIT License](LICENSE).
