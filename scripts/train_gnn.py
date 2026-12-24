"""Train the ESOL graph-network ensemble, evaluate RF+GNN on the scaffold test set, recalibrate the conformal factor,
refit on all data and export numpy weights (artifacts/gnn.npz). Needs torch (.venv-gnn); the app does not.
Run after train_all.py:  .venv-gnn/Scripts/python scripts/train_gnn.py
Protocol: epochs fixed from the inner train-only split in reports/gnn_esol.json; test scored once."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import gnn_esol as E  # noqa: E402
from src import gnn as G, models as M, uncertainty as U  # noqa: E402
from src.features import featurize  # noqa: E402
from src.splits import scaffold_split  # noqa: E402
from src.standardize import standardize  # noqa: E402

ART, REP = ROOT / "artifacts", ROOT / "reports"
SEEDS = E.SEEDS
EPOCHS = json.loads((REP / "gnn_esol.json").read_text())["gnn+desc"]["epochs_from_inner_val"]

raw = pd.read_csv(ROOT / "data" / "delaney-processed.csv")
mols, keep = [], []
for i, s in enumerate(raw["smiles"]):
    m, _ = standardize(s)
    if m is not None:
        mols.append(m); keep.append(i)
y = raw["measured log solubility in mols per litre"].values[keep]
gs = [E.graph(m) for m in mols]
D = np.array([G.desc_vector(m) for m in mols])
X = np.array([featurize(m, "both") for m in mols])
tr, te = scaffold_split(mols)


def fit_gnns(idx):
    """5 networks on idx; descriptor standardization from idx only. Returns (nets, mu, sd, predict_fn on indices)."""
    mu, sd = D[idx].mean(0), D[idx].std(0) + 1e-8
    Dn = torch.tensor(np.stack([G.desc_norm(d, mu, sd) for d in D]))
    nets = [E.train(gs, Dn, y, idx, s, EPOCHS)[0] for s in SEEDS]
    return nets, mu, sd, lambda ix: np.mean([E.predict(n, gs, Dn, ix) for n in nets], 0)


def ens_and_spread(rf, gnn_pred, ix):
    mu_rf, spread = M.tree_spread(rf, X[ix])
    return (mu_rf + gnn_pred(ix)) / 2, spread


# --- evaluation on the scaffold split (train only -> test) ---
rf = M.make_rf_reg(0).fit(X[tr], y[tr])
_, _, _, gp = fit_gnns(tr)
pred, spread = ens_and_spread(rf, gp, te)
# --- conformal factor on the inner scaffold split of train (same recipe as train_all.calibrate) ---
a, c = scaffold_split([mols[i] for i in tr], test_frac=0.2)
ia, ic = tr[a], tr[c]
rf_c = M.make_rf_reg(0).fit(X[ia], y[ia])
_, _, _, gp_c = fit_gnns(ia)
p_c, s_c = ens_and_spread(rf_c, gp_c, ic)
q = U.conformal_factor(y[ic], p_c, s_c)
lo, hi = U.interval(pred, spread, q)
res = {"epochs": EPOCHS, "n_test": int(len(te)),
       "ensemble_scaffold": M.reg_metrics(y[te], pred),
       "rf_scaffold": M.reg_metrics(y[te], rf.predict(X[te])),
       "q": q, "coverage90_conformal": float(np.mean((y[te] >= lo) & (y[te] <= hi))),
       "mean_halfwidth_conformal": float(np.mean((hi - lo) / 2))}
print(json.dumps(res, indent=1), flush=True)

# --- final: refit on all data, export ---
allx = np.arange(len(mols))
nets, mu, sd, _ = fit_gnns(allx)
out = {"mu": mu, "sd": sd}
for n, net in enumerate(nets):
    for k, v in net.state_dict().items():
        if "num_batches_tracked" not in k:
            out[f"n{n}.{k}"] = v.numpy().astype(np.float32)
    out[f"n{n}.layers"] = np.array(E.L)
np.savez_compressed(ART / "gnn.npz", n_nets=np.array(len(nets)), **out)

# numpy forward must agree with torch on every training molecule
Dn = torch.tensor(np.stack([G.desc_norm(d, mu, sd) for d in D]))
t_pred = np.mean([E.predict(n, gs, Dn, allx) for n in nets], 0)
loaded = G.load_nets(ART / "gnn.npz")
n_pred = np.array([G.predict(loaded[0], m, loaded[1], loaded[2]) for m in mols])
res["numpy_vs_torch_max_abs_diff"] = float(np.abs(t_pred - n_pred).max())
print("numpy vs torch max abs diff", res["numpy_vs_torch_max_abs_diff"])
assert res["numpy_vs_torch_max_abs_diff"] < 1e-3

# the shipped ESOL artifact gets the ensemble's conformal factor
e = joblib.load(ART / "esol.joblib")
e["q_rf_only"], e["q"], e["ensemble"] = e["q"], q, True
joblib.dump(e, ART / "esol.joblib", compress=3)
(REP / "gnn_ensemble.json").write_text(json.dumps(res, indent=2))
r = json.loads((REP / "results.json").read_text())
r["esol"]["ensemble"] = res
(REP / "results.json").write_text(json.dumps(r, indent=2))
