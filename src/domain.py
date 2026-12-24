"""Applicability domain: nearest-training-neighbour Tanimoto, with a threshold from an error jump if one exists, else the 10th percentile of leave-one-out similarity (the fallback is what ships)."""
import numpy as np
from rdkit import DataStructs

BINS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]


def nearest(fp, train_fps, k=3):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
    idx = np.argsort(-sims)[:k]
    return idx, sims[idx], float(sims.max())


def error_by_bin(max_sim, sq_err):
    max_sim, sq_err = np.asarray(max_sim), np.asarray(sq_err)
    overall = np.sqrt(sq_err.mean())
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (max_sim >= lo) & (max_sim < hi)
        rows.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()),
                     "rmse": float(np.sqrt(sq_err[m].mean())) if m.sum() else None})
    return overall, rows


def pick_threshold(max_sim, sq_err, factor=1.5, min_n=10, default=0.35):
    """Flag molecules whose nearest-neighbour similarity is below the returned threshold.
    Threshold = upper edge of the highest low-similarity bin (lo < 0.5) whose RMSE exceeds
    factor x overall RMSE on the scaffold test set. Returns (threshold, found, bin_rows)."""
    overall, rows = error_by_bin(max_sim, sq_err)
    bad = [r for r in rows if r["lo"] < 0.5 and r["n"] >= min_n and r["rmse"] is not None
           and r["rmse"] > factor * overall]
    if not bad:
        return default, False, rows
    return max(r["hi"] for r in bad), True, rows
