"""ECFP4 bits + RDKit 2D descriptors. The ESOL file's own prediction column is never used."""
import numpy as np
from rdkit import DataStructs
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DESC_NAMES = [n for n, _ in Descriptors.descList]
_DESC_FUNCS = [f for _, f in Descriptors.descList]
SIMPLE10 = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors", "NumRotatableBonds",
            "RingCount", "NumAromaticRings", "FractionCSP3", "HeavyAtomCount"]


def fingerprint(mol):
    return _gen.GetFingerprint(mol)


def ecfp_array(mol, n_bits=2048):
    fp = _gen.GetFingerprint(mol) if n_bits == 2048 else rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits).GetFingerprint(mol)
    arr = np.zeros(n_bits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def descriptors(mol):
    out = []
    for f in _DESC_FUNCS:
        try:
            out.append(f(mol))
        except Exception:
            out.append(np.nan)
    return np.nan_to_num(np.array(out, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0).clip(-1e6, 1e6)


def simple10(mol):
    idx = [DESC_NAMES.index(n) for n in SIMPLE10]
    d = descriptors(mol)
    return d[idx]


def featurize(mol, kind="both"):
    parts = []
    if kind in ("both", "ecfp"):
        parts.append(ecfp_array(mol).astype(np.float64))
    if kind in ("both", "desc"):
        parts.append(descriptors(mol))
    return np.concatenate(parts)
