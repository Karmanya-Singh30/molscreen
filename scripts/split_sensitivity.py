"""How much does the headline ESOL number depend on the split recipe?
The standard scaffold split puts every acyclic molecule (empty Murcko scaffold, the biggest group) in train,
so the test set has none. Here: same RF as shipped, (A) standard split, (B) ring scaffolds split by scaffold
and acyclic molecules split at random 80/20. Writes reports/split_sensitivity.json.
Run: python scripts/split_sensitivity.py"""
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

SEED = 0
df = pd.read_csv(ROOT / "data" / "delaney-processed.csv")
mols, ys = [], []
for s, v in zip(df["smiles"], df["measured log solubility in mols per litre"]):
    m, _ = standardize(s)
    if m is not None:
        mols.append(m)
        ys.append(v)
y = np.array(ys)
X = np.array([featurize(m, "both") for m in mols])
sc = np.array([scaffold(m) for m in mols])


def run(tr, te):
    p = M.make_rf_reg(SEED).fit(X[tr], y[tr]).predict(X[te])
    return {"n_test": int(len(te)), "n_acyclic_test": int((sc[te] == "").sum()),
            "test_mean_logS": float(y[te].mean()), "rmse": float(M.rmse(y[te], p))}


a_tr, a_te = scaffold_split(mols, seed=SEED)
ring, acyc = np.where(sc != "")[0], np.where(sc == "")[0]
r_tr, r_te = scaffold_split([mols[i] for i in ring], seed=SEED)
perm = np.random.RandomState(SEED).permutation(acyc)
k = int(round(0.2 * len(acyc)))
b_tr = np.sort(np.r_[ring[r_tr], perm[k:]])
b_te = np.sort(np.r_[ring[r_te], perm[:k]])
out = {"seed": SEED, "n_acyclic_total": int(len(acyc)), "train_mean_logS_standard": float(y[a_tr].mean()),
       "standard_scaffold": run(a_tr, a_te), "ring_scaffold_plus_random_acyclic": run(b_tr, b_te)}
(ROOT / "reports" / "split_sensitivity.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
