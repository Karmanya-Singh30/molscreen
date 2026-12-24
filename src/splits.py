"""Murcko-scaffold split and the leakage measurement behind the trap figure."""
import numpy as np
from collections import defaultdict
from rdkit import DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

from .features import fingerprint


def scaffold(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def scaffold_split(mols, test_frac=0.2, seed=0):
    """Standard deterministic scaffold split: biggest scaffold groups fill train first, so the
    greedy first-fit: big scaffold groups fill train first, leftovers (mostly rare scaffolds) go to test. `seed` is kept for API symmetry."""
    groups = defaultdict(list)
    for i, m in enumerate(mols):
        groups[scaffold(m)].append(i)
    sets = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n_train = int(round((1 - test_frac) * len(mols)))
    train, test = [], []
    for g in sets:
        (train if len(train) + len(g) <= n_train else test).extend(g)
    return np.array(sorted(train)), np.array(sorted(test))


def random_split(n, test_frac=0.2, seed=0):
    idx = np.random.RandomState(seed).permutation(n)
    k = int(round(test_frac * n))
    return np.sort(idx[k:]), np.sort(idx[:k])


def max_sim_to_train(mols, train_idx, query_idx):
    tfps = [fingerprint(mols[i]) for i in train_idx]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fingerprint(mols[i]), tfps)) for i in query_idx])


def scaffold_overlap(mols, train_idx, test_idx):
    tr = {scaffold(mols[i]) for i in train_idx}
    return sum(scaffold(mols[i]) in tr for i in test_idx) / len(test_idx)
