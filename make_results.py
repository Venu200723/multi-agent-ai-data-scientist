import json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, shap
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from aids.core.orchestrator import Orchestrator
from run_demo import RECIPES
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10})
F = "../fig/"; R = {}
def timed(**kw):
    t = time.perf_counter(); o = Orchestrator(**{k: v for k, v in kw.items() if k in ("target_score", "max_improve_loops")})
    ctx = o.run(kw["src"], kw["tgt"], recipes=kw.get("recipes", []), artifacts=kw["art"])
    return o, ctx, time.perf_counter() - t
o0, c0, t0 = timed(src="titanic.csv", tgt="Survived", recipes=RECIPES, art="artifacts/base", target_score=0.5)
R["base_board"] = c0["leaderboard"].round(4).to_dict("records"); R["base_time"] = t0
R["timings"] = [h for h in c0.history if h["event"] == "done"]
o, c, t1 = timed(src="titanic.csv", tgt="Survived", recipes=RECIPES, art="artifacts/tuned", target_score=0.80, max_improve_loops=2)
R["tuned_board"] = c["leaderboard"].round(4).to_dict("records"); R["tuned_time"] = t1
R["tuning_history"] = c["tuning_history"]; R["best"] = c["best_name"]
R["clean_log"] = c["clean"]["log"]; R["features"] = c["features"]; R["eda"] = c["eda"]; R["explain"] = c["explain"]
R["ingest"] = c["ingest"]
# no-recipe ablation
oa, ca, ta = timed(src="titanic.csv", tgt="Survived", recipes=[], art="artifacts/norecipe", target_score=0.5)
R["norecipe_board"] = ca["leaderboard"].round(4).to_dict("records")
# other datasets
ob, cb, tb = timed(src="breast_cancer.csv", tgt="target", art="artifacts/bc", target_score=0.5)
R["bc_board"] = cb["leaderboard"].round(4).to_dict("records"); R["bc_time"] = tb; R["bc_best"]=cb["best_name"]; R["bc_imp"]=cb["explain"]["global_importance"]
od, cd, td = timed(src="diabetes.csv", tgt="target", art="artifacts/diab", target_score=0.0)
R["diab_board"] = cd["leaderboard"].round(4).to_dict("records"); R["diab_time"] = td; R["diab_best"]=cd["best_name"]
# chat
qs = ["How many passengers are in the data?", "What is the survived rate by sex?",
      "What is the survived rate by pclass?", "Show the average of fare by pclass",
      "Which columns had missing values?", "Which model is best?",
      "Why do passengers survive? What are the important factors?",
      "What is the correlation with survival?", "Plot a pie chart of ticket prices"]
R["chat"] = [{"q": q, **o.ask(q)} for q in qs]
# figures from tuned ctx
df = c["clean_df"]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
df.groupby("Sex").Survived.mean().plot.bar(ax=ax[0], color=["#c0504d", "#4f81bd"]); ax[0].set_title("Survival rate by Sex"); ax[0].tick_params(axis="x", rotation=0)
df.groupby("Pclass").Survived.mean().plot.bar(ax=ax[1], color="#9bbb59"); ax[1].set_title("Survival rate by Pclass"); ax[1].tick_params(axis="x", rotation=0)
ax[2].hist([df[df.Survived == 0].Age, df[df.Survived == 1].Age], bins=20, stacked=True, label=["Died", "Survived"], color=["#c0504d", "#4f81bd"]); ax[2].set_title("Age after median imputation"); ax[2].legend()
plt.tight_layout(); plt.savefig(F + "eda.png", dpi=200); plt.close()
num = c["X_train"].select_dtypes("number").join(c["y_train"]).corr()
fig, ax = plt.subplots(figsize=(7, 5.6)); im = ax.imshow(num, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(num))); ax.set_xticklabels(num.columns, rotation=60, ha="right"); ax.set_yticks(range(len(num))); ax.set_yticklabels(num.columns)
for i in range(len(num)):
    for j in range(len(num)): ax.text(j, i, f"{num.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
plt.colorbar(im); ax.set_title("Correlation heatmap produced by the EDA Agent"); plt.tight_layout(); plt.savefig(F + "corr.png", dpi=200); plt.close()
b = c["leaderboard"]
fig, ax = plt.subplots(figsize=(9, 3.8)); w = 0.2; xs = np.arange(len(b))
for k, (col, l) in enumerate([("accuracy", "Accuracy"), ("f1", "F1-score"), ("roc_auc", "ROC-AUC"), ("cv_f1", "5-fold CV F1")]):
    ax.bar(xs + (k - 1.5) * w, b[col], w, label=l)
ax.set_xticks(xs); ax.set_xticklabels([m.replace(" ", "\n", 1) for m in b.model], fontsize=8); ax.set_ylim(0.6, 0.92); ax.legend(ncol=4, fontsize=8, loc="upper right"); ax.set_title("ML Agent leaderboard – Titanic (after tuning)")
plt.tight_layout(); plt.savefig(F + "models.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(5.6, 4.6))
for n, p in c["models"].items():
    fpr, tpr, _ = roc_curve(c["y_test"], p.predict_proba(c["X_test"])[:, 1]); ax.plot(fpr, tpr, label=f"{n} ({auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves on the 179-passenger test set"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(F + "roc.png", dpi=200); plt.close()
pred = c["best_model"].predict(c["X_test"]); cm = confusion_matrix(c["y_test"], pred); R["cm"] = cm.tolist()
R["report"] = classification_report(c["y_test"], pred, target_names=["Not survived", "Survived"], digits=3)
fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred: died", "Pred: survived"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["True: died", "True: survived"]); ax.set_title(f"Confusion matrix – {c['best_name']}")
plt.tight_layout(); plt.savefig(F + "cm.png", dpi=200); plt.close()
plt.figure(); shap.summary_plot(c["shap_values"], c["X_test_matrix"], feature_names=c["shap_features"], max_display=12, show=False)
plt.gcf().set_size_inches(7, 4.8); plt.title(f"SHAP summary – {c['best_name']}"); plt.tight_layout(); plt.savefig(F + "shap.png", dpi=200); plt.close()
imp = pd.Series(c["explain"]["global_importance"])
fig, ax = plt.subplots(figsize=(6.5, 3.6)); imp[::-1].plot.barh(ax=ax, color="#4f81bd"); ax.set_xlabel("mean |SHAP value|"); ax.set_title("Global feature importance (Explainability Agent)"); plt.tight_layout(); plt.savefig(F + "shapbar.png", dpi=200); plt.close()
# tuning plot
th = pd.DataFrame(c["tuning_history"]); 
# latency
p = c["best_model"]; s = time.perf_counter()
for _ in range(200): p.predict(c["X_test"].iloc[[0]])
R["latency_ms"] = (time.perf_counter() - s) / 200 * 1000
json.dump(R, open("results.json", "w"), indent=1, default=str)
print(json.dumps({k: R[k] for k in ["base_time", "tuned_time", "tuning_history", "best", "bc_best", "diab_best", "latency_ms", "cm"]}, indent=1))
print(R["report"])
for k in ["base_board", "tuned_board", "norecipe_board", "bc_board", "diab_board"]:
    print(k); print(pd.DataFrame(R[k]).to_string(index=False))
for x in R["chat"]: print(x)
print(R["timings"])
