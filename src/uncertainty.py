"""Split-conformal scaling of the forest's per-tree spread, calibrated on a scaffold-held-out slice of the training data."""
import numpy as np


def conformal_factor(y, oob_pred, spread, coverage=0.9, eps=1e-3):
    """q such that |y - pred| <= q * spread holds for `coverage` of calibration molecules."""
    score = np.abs(np.asarray(y) - np.asarray(oob_pred)) / (np.asarray(spread) + eps)
    n = len(score)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(score, level))


def interval(pred, spread, q, eps=1e-3):
    half = q * (spread + eps)
    return pred - half, pred + half
