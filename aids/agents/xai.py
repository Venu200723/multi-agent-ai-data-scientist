"""Explainability Agent: global and local explanations with SHAP."""
import numpy as np
import pandas as pd
import shap
from ..core.agent import BaseAgent


class ExplainabilityAgent(BaseAgent):
    name = "xai"

    def explainer_for(self, model, background):
        if hasattr(model, "feature_importances_"):           # tree ensembles
            return shap.TreeExplainer(model)
        if hasattr(model, "coef_"):                          # linear models
            return shap.LinearExplainer(model, background)
        f = (lambda X: model.predict_proba(X)[:, 1]) if hasattr(
            model, "predict_proba") else model.predict
        return shap.KernelExplainer(f, shap.sample(background, 100, random_state=0))

    def act(self, msg):
        c = self.ctx
        pipe = c["best_model"]
        pre, model = pipe.named_steps["pre"], pipe.named_steps["m"]
        names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
        dense = lambda a: a.toarray() if hasattr(a, "toarray") else a
        Xbg = dense(pre.transform(c["X_train"]))
        Xte = dense(pre.transform(c["X_test"]))
        values = self.explainer_for(model, Xbg).shap_values(Xte)
        if isinstance(values, list):            # some explainers return per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        importance = (pd.Series(np.abs(values).mean(axis=0), index=names)
                      .sort_values(ascending=False))
        c.update(shap_values=values, shap_features=names, X_test_matrix=Xte)
        local = []
        for i in range(min(3, len(Xte))):
            top = pd.Series(values[i], index=names).sort_values(key=abs,
                                                                ascending=False)[:3]
            local.append({"row": int(c["X_test"].index[i]),
                          "reasons": [f"{k} ({v:+.3f})" for k, v in top.items()]})
        return {"global_importance": importance.head(10).round(4).to_dict(),
                "local_explanations": local}
