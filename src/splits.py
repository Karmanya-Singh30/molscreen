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
    """Whole scaffold groups go to one side. Largest groups fill train; the rest, shuffled, is test."""
    groups = defaultdict(list)
    for i, m in enumerate(mols):
        groups[scaffold(m)].append(i)
    sets = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n = len(mols)
    n_test = int(round(test_frac * n))
    big = [g for g in sets if len(g) > n_test / 2]
    small = [g for g in sets if len(g) <= n_test / 2]
    rng = np.random.RandomState(seed)
    rng.shuffle(small)
    train, test = [], []
    for g in big:
        train += g
    for g in small:
        (test if len(test) < n_test else train).extend(g)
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
