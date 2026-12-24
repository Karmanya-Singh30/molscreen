"""One SMILES in, everything the app shows out. Artifacts are loaded once by the caller."""
from pathlib import Path

import joblib
import numpy as np
from rdkit import DataStructs

from . import domain, models as M, uncertainty as U
from .druglike import druglike
from .features import DESC_NAMES, featurize, fingerprint
from .standardize import standardize, canonical, fragment_count
from rdkit import Chem

ART = Path(__file__).resolve().parent.parent / "artifacts"
HIGH_SPREAD = 0.15  # tree-probability std above this is shown as "models disagree"


def load():
    esol = joblib.load(ART / "esol.joblib")
    tox = joblib.load(ART / "tox21.joblib")
    for art in (esol, tox):
        if art.get("desc_names") != DESC_NAMES:
            raise RuntimeError("Model artifacts were trained with a different RDKit descriptor list; retrain with scripts/train_all.py")
    esol["fps"] = [fingerprint(Chem.MolFromSmiles(s)) for s in esol["smiles"]]
    tox["fps"] = [fingerprint(Chem.MolFromSmiles(s)) for s in tox["smiles"]]
    mols = [Chem.MolFromSmiles(s) for s in esol["smiles"]]
    esol["max_heavy"] = max(m.GetNumHeavyAtoms() for m in mols)
    esol["elements"] = {a.GetSymbol() for m in mols for a in m.GetAtoms()}
    return {"esol": esol, "tox": tox}


def predict(smiles, bundle):
    mol, err = standardize(smiles)
    if err:
        return {"error": err}
    e, t = bundle["esol"], bundle["tox"]
    x = featurize(mol, "both").reshape(1, -1)
    mu, sd = M.tree_spread(e["rf"], x)
    lo, hi = U.interval(mu, sd, e["q"])
    fp = fingerprint(mol)
    idx, sims, best = domain.nearest(fp, e["fps"], k=3)
    neighbours = [{"smiles": e["smiles"][i], "similarity": float(s), "logS": float(e["y"][i])} for i, s in zip(idx, sims)]
    tox_rows = []
    for a in M.TOX_ASSAYS:
        m, s = M.tree_spread(t["models"][a], x)
        tox_rows.append({"assay": a, "prob": float(m[0]), "spread": float(s[0]), "disagree": bool(s[0] > HIGH_SPREAD)})
    t_best = float(max(DataStructs.BulkTanimotoSimilarity(fp, t["fps"])))
    warnings = []
    n_frag = fragment_count(smiles)
    if n_frag > 1:
        warnings.append(f"Input has {n_frag} fragments; only the largest was analysed (salts and counter-ions are dropped).")
    extrapolating = False
    h = mol.GetNumHeavyAtoms()
    if h > e["max_heavy"]:
        warnings.append(f"Molecule has {h} heavy atoms, more than any training molecule (max {e['max_heavy']}); predictions are extrapolation.")
        extrapolating = True
    unseen = sorted({a.GetSymbol() for a in mol.GetAtoms()} - e["elements"])
    if unseen:
        warnings.append(f"Contains element(s) {', '.join(unseen)} not seen in training; predictions are unreliable.")
        extrapolating = True
    if h < 3:
        warnings.append("Very small molecule or single atom; the models were trained on drug-like organics.")
        extrapolating = True
    out = {"smiles": canonical(mol), "mol": mol,
            "logS": float(mu[0]), "logS_lo": float(lo[0]), "logS_hi": float(hi[0]),
            "solubility_class": "soluble" if mu[0] > -2 else "moderately soluble" if mu[0] > -4 else "poorly soluble",
            "esol_similarity": best, "esol_outside": best < e["threshold"], "esol_threshold": e["threshold"],
            "tox_similarity": t_best, "tox_outside": t_best < t["threshold"], "tox_threshold": t["threshold"],
            "neighbours": neighbours, "tox": tox_rows, "druglike": druglike(mol), "warnings": warnings}
    if extrapolating:
        out["esol_outside"] = out["tox_outside"] = True
    return out
