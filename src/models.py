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


def tree_spread_slow(rf, X):
    """Reference implementation: per-tree sklearn calls (about 100x slower; kept for tests and training scripts)."""
    if hasattr(rf, "oob_prediction_") or isinstance(rf, RandomForestRegressor):
        P = np.stack([t.predict(X) for t in rf.estimators_])
    else:
        P = np.stack([t.predict_proba(X)[:, 1] for t in rf.estimators_])
    return P.mean(0), P.std(0)


class FastForest:
    """All trees of a sklearn forest flattened into arrays and walked together with numpy.
    Same splits and thresholds as sklearn, so per-tree outputs are identical; it only skips
    the per-tree input validation that dominated latency (1300 tree calls per molecule)."""

    def __init__(self, rf):
        is_reg = isinstance(rf, RandomForestRegressor)
        feat, thr, left, right, val, roots, depth, base = [], [], [], [], [], [], 0, 0
        for t in rf.estimators_:
            tr = t.tree_
            leaf = tr.children_left == -1
            n = tr.node_count
            ids = np.arange(n) + base
            feat.append(np.where(leaf, 0, tr.feature))
            thr.append(np.where(leaf, np.inf, tr.threshold))
            left.append(np.where(leaf, ids, tr.children_left + base))
            right.append(np.where(leaf, ids, tr.children_right + base))
            v = tr.value[:, 0, :]
            val.append(v[:, 0] if is_reg else v[:, 1] / v.sum(1))
            roots.append(base)
            depth = max(depth, tr.max_depth)
            base += n
        self.feat, self.thr = np.concatenate(feat), np.concatenate(thr)
        self.left, self.right = np.concatenate(left), np.concatenate(right)
        self.val, self.roots, self.depth = np.concatenate(val), np.array(roots), depth

    def per_tree(self, X, chunk=2000):
        X = np.asarray(X, dtype=np.float32)
        out = []
        for s in range(0, len(X), chunk):
            xs = X[s:s + chunk]
            cols = np.arange(len(xs))[None, :]
            idx = np.broadcast_to(self.roots[:, None], (len(self.roots), len(xs))).copy()
            for _ in range(self.depth):
                go_left = xs[cols, self.feat[idx]] <= self.thr[idx]
                idx = np.where(go_left, self.left[idx], self.right[idx])
            out.append(self.val[idx])
        return np.concatenate(out, axis=1)


_FAST = {}


def tree_spread(rf, X):
    """Per-tree predictions -> (mean, std). For classifiers, tree probability of class 1."""
    key = (id(rf), id(rf.estimators_), len(rf.estimators_))  # changes if the forest is refit in place
    ff = _FAST.get(key)
    if ff is None:
        ff = _FAST[key] = (rf, FastForest(rf))
    P = ff[1].per_tree(X)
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
