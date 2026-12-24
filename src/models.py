"""Training/eval helpers. One shared scaffold split; every metric is on the scaffold test set."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOX_ASSAYS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
              "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def reg_metrics(y, p):
    return {"rmse": rmse(y, p), "r2": float(r2_score(y, p))}


def make_rf_reg(seed=0):
    return RandomForestRegressor(n_estimators=300, oob_score=True, n_jobs=-1, random_state=seed)


def make_rf_clf(seed=0):
    return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=5,
                                  class_weight="balanced", n_jobs=-1, random_state=seed)


def make_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_logreg():
    return LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")


def tree_spread(rf, X):
    """Per-tree predictions -> (mean, std). For classifiers, tree probability of class 1."""
    if hasattr(rf, "oob_prediction_") or isinstance(rf, RandomForestRegressor):
        P = np.stack([t.predict(X) for t in rf.estimators_])
    else:
        P = np.stack([t.predict_proba(X)[:, 1] for t in rf.estimators_])
    return P.mean(0), P.std(0)


def clf_metrics(y, p):
    if len(set(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "prevalence": float(np.mean(y)), "n": int(len(y))}
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "prevalence": float(np.mean(y)), "n": int(len(y))}


def knn_prob(sim_to_train, y_train, k=20):
    """Similarity-weighted fraction of positives among the k nearest labelled molecules."""
    idx = np.argsort(-sim_to_train)[:k]
    w = sim_to_train[idx]
    return float((w * y_train[idx]).sum() / max(w.sum(), 1e-9))
