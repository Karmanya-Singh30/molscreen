"""Offline GNN experiment for ESOL (not used by the app; needs torch, see requirements-gnn.txt).

Same standardization and scaffold split as train_all.py. Epochs are chosen on an inner scaffold split of TRAIN only;
the test set is scored once at the end. 5 seeds each, so the spread is reported, not one lucky run.
Variants: gnn (graph only), gnn+desc (graph readout + standardized RDKit descriptors), and each averaged with the RF.
Writes reports/gnn_esol.json.  Run: .venv-gnn/Scripts/python scripts/gnn_esol.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import models as M  # noqa: E402
from src.features import descriptors, featurize  # noqa: E402
from src.splits import scaffold_split  # noqa: E402
from src.standardize import standardize  # noqa: E402

torch.set_num_threads(8)
SEEDS, MAX_EP, H, L = [0, 1, 2, 3, 4], 150, 128, 4
ELEMS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]


def onehot(v, choices):
    return [float(v == c) for c in choices] + [float(v not in choices)]


def atom_f(a):
    return (onehot(a.GetSymbol(), ELEMS) + onehot(a.GetDegree(), [1, 2, 3, 4]) + onehot(a.GetFormalCharge(), [-1, 0, 1])
            + onehot(a.GetTotalNumHs(), [0, 1, 2, 3]) + onehot(a.GetHybridization(), HYB)
            + [float(a.GetIsAromatic()), float(a.IsInRing())])


def bond_f(b):
    t = b.GetBondType()
    return [float(t == Chem.BondType.SINGLE), float(t == Chem.BondType.DOUBLE), float(t == Chem.BondType.TRIPLE),
            float(t == Chem.BondType.AROMATIC), float(b.GetIsConjugated()), float(b.IsInRing())]


def graph(m):
    x = torch.tensor([atom_f(a) for a in m.GetAtoms()])
    src, dst, ea = [], [], []
    for b in m.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_f(b)
        src += [i, j]; dst += [j, i]; ea += [f, f]
    ei = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros(2, 0, dtype=torch.long)
    return x, ei, torch.tensor(ea).reshape(-1, 6)


def batch(gs, idx, d):
    xs, eis, eas, bs, off = [], [], [], [], 0
    for k, i in enumerate(idx):
        x, ei, ea = gs[i]
        xs.append(x); eis.append(ei + off); eas.append(ea); bs.append(torch.full((len(x),), k)); off += len(x)
    return torch.cat(xs), torch.cat(eis, 1), torch.cat(eas), torch.cat(bs), d[idx]


class Net(nn.Module):
    def __init__(self, nin, nd):
        super().__init__()
        self.inp = nn.Linear(nin, H)
        self.edge = nn.ModuleList([nn.Linear(6, H) for _ in range(L)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(H, H), nn.BatchNorm1d(H), nn.ReLU(), nn.Linear(H, H)) for _ in range(L)])
        self.head = nn.Sequential(nn.Linear(2 * H + nd, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, 1))

    def forward(self, x, ei, ea, b, d):
        h = self.inp(x)
        for e, mlp in zip(self.edge, self.mlp):
            msg = torch.relu(h[ei[0]] + e(ea))
            h = h + mlp(h + torch.zeros_like(h).index_add_(0, ei[1], msg))
        n = int(b.max()) + 1
        s = torch.zeros(n, H).index_add_(0, b, h)
        cnt = torch.zeros(n).index_add_(0, b, torch.ones(len(b))).clamp(min=1).unsqueeze(1)
        return self.head(torch.cat([s / cnt, s, d], 1)).squeeze(1)


def predict(net, gs, d, idx):
    net.eval()
    with torch.no_grad():
        return net(*batch(gs, idx, d)).numpy()


def train(gs, d, y, tr, seed, epochs, val=None):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = Net(gs[0][0].shape[1], d.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    yt, curve = torch.tensor(y, dtype=torch.float32), []
    for ep in range(epochs):
        net.train()
        for c in np.array_split(rng.permutation(tr), max(1, len(tr) // 32)):
            if len(c) < 2:
                continue
            opt.zero_grad(); nn.functional.mse_loss(net(*batch(gs, c, d)), yt[c]).backward(); opt.step()
        sched.step()
        if val is not None:
            curve.append(M.rmse(y[val], predict(net, gs, d, val)))
    return net, curve


def main():
    raw = pd.read_csv(ROOT / "data" / "delaney-processed.csv")
    mols, keep = [], []
    for i, s in enumerate(raw["smiles"]):
        m, _ = standardize(s)
        if m is not None:
            mols.append(m); keep.append(i)
    y = raw["measured log solubility in mols per litre"].values[keep]
    gs = [graph(m) for m in mols]
    tr, te = scaffold_split(mols)
    D = np.array([descriptors(m) for m in mols], dtype=np.float64)
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = D[tr].mean(0), D[tr].std(0) + 1e-8
    Dn = torch.tensor(np.clip((D - mu) / sd, -6, 6), dtype=torch.float32)
    Dz = torch.zeros(len(mols), 0)
    itr, iva = scaffold_split([mols[i] for i in tr], test_frac=0.2)
    itr, iva = tr[itr], tr[iva]
    X = np.array([featurize(m) for m in mols])
    rf = np.mean([M.make_rf_reg(s).fit(X[tr], y[tr]).predict(X[te]) for s in SEEDS], axis=0)
    rf0 = M.make_rf_reg(0).fit(X[tr], y[tr]).predict(X[te])
    out = {"rf_seed0_rmse": M.rmse(y[te], rf0), "rf_5seed_mean_pred_rmse": M.rmse(y[te], rf)}
    for name, d in [("gnn", Dz), ("gnn+desc", Dn)]:
        _, curve = train(gs, d, y, itr, 0, MAX_EP, val=iva)
        ep = int(np.argmin(curve)) + 1
        ep = max(ep, 30)  # cosine schedule makes very early minima unreliable
        preds = [predict(train(gs, d, y, tr, s, ep)[0], gs, d, te) for s in SEEDS]
        per = [M.rmse(y[te], p) for p in preds]; ens = np.mean(preds, 0)
        out[name] = {"epochs_from_inner_val": ep, "inner_val_rmse_best": float(min(curve)), "per_seed_test_rmse": per,
                     "mean_seed_rmse": float(np.mean(per)), "sd_seed_rmse": float(np.std(per)), "ensemble5_rmse": M.rmse(y[te], ens),
                     "ens_plus_rf_seed0_rmse": M.rmse(y[te], (ens + rf0) / 2)}
        print(name, json.dumps(out[name]), flush=True)
    (ROOT / "reports" / "gnn_esol.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}))


if __name__ == "__main__":
    main()
