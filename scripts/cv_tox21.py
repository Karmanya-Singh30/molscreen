"""Bootstrap 95% CI for the Tox21 mean ROC-AUC / PR-AUC on the shared scaffold test set (same models and split as
train_all.py). Resamples test molecules; each assay is scored on its resample's labelled molecules.
Writes reports/tox21_ci.json. Run: python scripts/cv_tox21.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import models as M  # noqa: E402
from src.features import featurize  # noqa: E402
from src.splits import scaffold_split  # noqa: E402
from src.standardize import standardize  # noqa: E402

SEED, B = 0, 500
raw = pd.read_csv(ROOT / "data" / "tox21.csv.gz")
keep, mols = [], []
for i, s in enumerate(raw["smiles"]):
    m, _ = standardize(s)
    if m is not None:
        mols.append(m)
        keep.append(i)
tox = raw.iloc[keep].reset_index(drop=True)
X = np.array([featurize(m, "both") for m in mols])
tr, te = scaffold_split(mols, seed=SEED)
preds = {}
for a in M.TOX_ASSAYS:
    yy = tox[a].values
    mtr = tr[~np.isnan(yy[tr])]
    preds[a] = M.make_rf_clf(SEED).fit(X[mtr], yy[mtr].astype(int)).predict_proba(X[te])[:, 1]


def mean_scores(idx):
    roc, pr = [], []
    for a in M.TOX_ASSAYS:
        yy = tox[a].values[te][idx]
        ok = ~np.isnan(yy)
        if ok.sum() and 0 < yy[ok].sum() < ok.sum():
            roc.append(roc_auc_score(yy[ok], preds[a][idx][ok]))
            pr.append(average_precision_score(yy[ok], preds[a][idx][ok]))
    return np.mean(roc), np.mean(pr)


point = mean_scores(np.arange(len(te)))
rng = np.random.RandomState(SEED)
bs = np.array([mean_scores(rng.randint(0, len(te), len(te))) for _ in range(B)])
out = {"n_test": int(len(te)), "bootstrap": B, "mean_roc_auc": float(point[0]), "mean_roc_auc_ci95": np.percentile(bs[:, 0], [2.5, 97.5]).tolist(),
       "mean_pr_auc": float(point[1]), "mean_pr_auc_ci95": np.percentile(bs[:, 1], [2.5, 97.5]).tolist()}
(ROOT / "reports" / "tox21_ci.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
