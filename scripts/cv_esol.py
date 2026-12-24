"""5-fold scaffold CV vs 5-fold random CV on ESOL, plus a bootstrap CI for the headline scaffold-test RMSE.
Writes reports/cv.json. Does not touch the shipped models or reports/results.json.
Run: python scripts/cv_esol.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import models as M  # noqa: E402
from src.features import featurize  # noqa: E402
from src.splits import scaffold, scaffold_split  # noqa: E402
from src.standardize import standardize  # noqa: E402

SEED, K = 0, 5
df = pd.read_csv(ROOT / "data" / "delaney-processed.csv")
mols, ys = [], []
for s, y in zip(df["smiles"], df["measured log solubility in mols per litre"]):
    m, _ = standardize(s)
    if m is not None:
        mols.append(m)
        ys.append(y)
y = np.array(ys)
X = np.array([featurize(m, "both") for m in mols])
rng = np.random.RandomState(SEED)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# scaffold folds: shuffle scaffold groups, deal them into K folds balanced by size (largest first)
groups = {}
for i, m in enumerate(mols):
    groups.setdefault(scaffold(m), []).append(i)
order = sorted(groups.values(), key=lambda g: (-len(g), rng.rand()))
folds = [[] for _ in range(K)]
for g in order:
    min(folds, key=len).extend(g)
perm = rng.permutation(len(mols))
rand_folds = [perm[k::K] for k in range(K)]


def cv(fs):
    out = []
    for k in range(K):
        te = np.array(sorted(fs[k]))
        tr = np.setdiff1d(np.arange(len(mols)), te)
        rf = M.make_rf_reg(SEED).fit(X[tr], y[tr])
        out.append(rmse(y[te], rf.predict(X[te])))
    return out


sc, rd = cv(folds), cv(rand_folds)
# bootstrap CI on the shipped single scaffold split
tr, te = scaffold_split(mols)
rf = M.make_rf_reg(SEED).fit(X[tr], y[tr])
p = rf.predict(X[te])
boot = [rmse(y[te][i], p[i]) for i in (rng.randint(0, len(te), len(te)) for _ in range(2000))]
res = {"k": K, "seed": SEED, "n": len(mols),
       "scaffold_cv_rmse": sc, "scaffold_cv_mean": float(np.mean(sc)), "scaffold_cv_std": float(np.std(sc, ddof=1)),
       "random_cv_rmse": rd, "random_cv_mean": float(np.mean(rd)), "random_cv_std": float(np.std(rd, ddof=1)),
       "single_split_rmse": rmse(y[te], p), "single_split_rmse_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
       "n_test": int(len(te))}
(ROOT / "reports" / "cv.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if "rmse" not in k or not isinstance(v, list)}, indent=1))
