"""Machine Learning Agent: trains, cross-validates, tunes and ranks models."""
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor
from ..core.agent import BaseAgent

SEED = 42
CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=9),
    "Support Vector Machine": SVC(probability=True, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=7,
                                            random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200,
                                                    learning_rate=0.05,
                                                    random_state=SEED),
    "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                             subsample=0.9, colsample_bytree=0.8,
                             eval_metric="logloss", random_state=SEED),
}
REGRESSORS = {
    "Linear Regression": LinearRegression(), "Ridge": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
    "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3,
                            random_state=SEED),
}
SEARCH_SPACE = {
    "XGBoost": {"m__max_depth": [3, 4, 5, 6], "m__learning_rate": [0.02, 0.05, 0.1],
                "m__n_estimators": [200, 300, 500], "m__subsample": [0.7, 0.8, 1.0]},
    "Random Forest": {"m__n_estimators": [200, 400, 600],
                      "m__max_depth": [4, 6, 8, None], "m__min_samples_leaf": [1, 2, 4]},
    "Logistic Regression": {"m__C": np.logspace(-2, 2, 20)},
}


class MLAgent(BaseAgent):
    name = "ml"

    def evaluate(self, pipe, Xte, yte, clf):
        pred = pipe.predict(Xte)
        if clf:
            prob = pipe.predict_proba(Xte)[:, 1]
            return {"accuracy": accuracy_score(yte, pred),
                    "precision": precision_score(yte, pred),
                    "recall": recall_score(yte, pred),
                    "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, prob)}
        return {"mae": mean_absolute_error(yte, pred),
                "rmse": mean_squared_error(yte, pred) ** 0.5, "r2": r2_score(yte, pred)}

    def act(self, msg):
        c = self.ctx
        clf = c["problem_type"] == "classification"
        models = CLASSIFIERS if clf else REGRESSORS
        cv = (StratifiedKFold(5, shuffle=True, random_state=SEED) if clf
              else KFold(5, shuffle=True, random_state=SEED))
        scoring = "f1" if clf else "r2"
        rows, fitted = [], {}
        for name, model in models.items():
            pipe = Pipeline([("pre", clone(c["preprocessor"])), ("m", clone(model))])
            if c["options"].get("tune") and name in SEARCH_SPACE:
                n_iter = c["options"].get("tune_iter", 15)
                pipe = RandomizedSearchCV(pipe, SEARCH_SPACE[name], n_iter=n_iter, cv=cv,
                                          scoring=scoring, random_state=SEED,
                                          n_jobs=-1).fit(c["X_train"], c["y_train"])
                pipe = pipe.best_estimator_
            scores = cross_val_score(pipe, c["X_train"], c["y_train"], cv=cv,
                                     scoring=scoring)
            t0 = time.perf_counter()
            pipe.fit(c["X_train"], c["y_train"])
            row = {"model": name, f"cv_{scoring}": scores.mean(),
                   "cv_std": scores.std(), "fit_seconds": time.perf_counter() - t0}
            row.update(self.evaluate(pipe, c["X_test"], c["y_test"], clf))
            rows.append(row); fitted[name] = pipe
        board = (pd.DataFrame(rows).sort_values(f"cv_{scoring}", ascending=False)
                 .reset_index(drop=True))
        best = board.loc[0, "model"]
        c.update(models=fitted, best_model=fitted[best], best_name=best,
                 leaderboard=board)
        return {"best_model": best, "selection_metric": f"cv_{scoring}",
                "best_score": float(board.loc[0, f"cv_{scoring}"]),
                "leaderboard": board.round(4).to_dict("records")}
