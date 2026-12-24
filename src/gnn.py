"""Numpy-only inference for the ESOL graph network (trained offline with torch by scripts/train_gnn.py).
Featurizers live here so training and serving cannot drift apart. No torch import: the deployed app stays light."""
import numpy as np
from rdkit import Chem

from .features import descriptors

ELEMS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]


def _onehot(v, choices):
    return [float(v == c) for c in choices] + [float(v not in choices)]


def atom_f(a):
    return (_onehot(a.GetSymbol(), ELEMS) + _onehot(a.GetDegree(), [1, 2, 3, 4]) + _onehot(a.GetFormalCharge(), [-1, 0, 1])
            + _onehot(a.GetTotalNumHs(), [0, 1, 2, 3]) + _onehot(a.GetHybridization(), HYB)
            + [float(a.GetIsAromatic()), float(a.IsInRing())])


def bond_f(b):
    t = b.GetBondType()
    return [float(t == Chem.BondType.SINGLE), float(t == Chem.BondType.DOUBLE), float(t == Chem.BondType.TRIPLE),
            float(t == Chem.BondType.AROMATIC), float(b.GetIsConjugated()), float(b.IsInRing())]


def graph(m):
    """(atom features [n,f], edge index [2,e], edge features [e,6]) as float32/int64 numpy arrays."""
    x = np.array([atom_f(a) for a in m.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in m.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_f(b)
        src += [i, j]; dst += [j, i]; ea += [f, f]
    return x, np.array([src, dst], dtype=np.int64).reshape(2, -1), np.array(ea, dtype=np.float32).reshape(-1, 6)


def desc_vector(m):
    return np.nan_to_num(np.asarray(descriptors(m), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def desc_norm(d, mu, sd):
    return np.clip((d - mu) / sd, -6, 6).astype(np.float32)


def _lin(h, w, b):
    return h @ w.T + b


def forward(p, x, ei, ea, d):
    """One molecule through one network. `p` is a dict of numpy arrays (see scripts/train_gnn.py export)."""
    h = _lin(x, p["inp.weight"], p["inp.bias"])
    for k in range(int(p["layers"])):
        msg = np.maximum(h[ei[0]] + _lin(ea, p[f"edge.{k}.weight"], p[f"edge.{k}.bias"]), 0)
        agg = np.zeros_like(h)
        np.add.at(agg, ei[1], msg)
        z = _lin(h + agg, p[f"mlp.{k}.0.weight"], p[f"mlp.{k}.0.bias"])
        z = (z - p[f"mlp.{k}.1.running_mean"]) / np.sqrt(p[f"mlp.{k}.1.running_var"] + 1e-5) * p[f"mlp.{k}.1.weight"] + p[f"mlp.{k}.1.bias"]
        h = h + _lin(np.maximum(z, 0), p[f"mlp.{k}.3.weight"], p[f"mlp.{k}.3.bias"])
    s = h.sum(0)
    z = np.maximum(_lin(np.concatenate([s / len(h), s, d]), p["head.0.weight"], p["head.0.bias"]), 0)
    return float(_lin(z, p["head.3.weight"], p["head.3.bias"])[0])


def predict(nets, mol, mu, sd):
    """Mean prediction of a list of networks for one RDKit molecule (standardized, no ions or fragments)."""
    x, ei, ea = graph(mol)
    d = desc_norm(desc_vector(mol), mu, sd)
    return float(np.mean([forward(p, x, ei, ea, d) for p in nets]))


def load_nets(path):
    """(list of per-network param dicts, descriptor mean, descriptor std) from artifacts/gnn.npz."""
    z = np.load(path)
    nets = []
    for n in range(int(z["n_nets"])):
        pre = f"n{n}."
        nets.append({k[len(pre):]: z[k] for k in z.files if k.startswith(pre)})
        nets[-1]["layers"] = int(nets[-1]["layers"])
    return nets, z["mu"], z["sd"]
