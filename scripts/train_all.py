"""Train, evaluate on a Murcko-scaffold test set, and write artifacts/ + reports/. Run after download_data.py."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import DataStructs

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import domain, models as M, uncertainty as U  # noqa: E402
from src.features import DESC_NAMES, fingerprint, featurize, ecfp_array, simple10  # noqa: E402
from src.splits import scaffold_split, random_split, max_sim_to_train, scaffold_overlap  # noqa: E402
from src.standardize import standardize, canonical  # noqa: E402

DATA, ART, REP = ROOT / "data", ROOT / "artifacts", ROOT / "reports"
ART.mkdir(exist_ok=True)
REP.mkdir(exist_ok=True)
SEED = 0
res = {"seed": SEED}


def load(df, col="smiles"):
    mols, keep = [], []
    for i, s in enumerate(df[col]):
        m, _ = standardize(s)
        if m is not None:
            mols.append(m)
            keep.append(i)
    return mols, df.iloc[keep].reset_index(drop=True)


# ---------------- ESOL ----------------
esol_raw = pd.read_csv(DATA / "delaney-processed.csv")
TARGET = "measured log solubility in mols per litre"
mols, esol = load(esol_raw)
y = esol[TARGET].values
Xb = np.array([featurize(m, "both") for m in mols])
Xd = np.array([featurize(m, "desc") for m in mols])
Xe = np.array([featurize(m, "ecfp") for m in mols])
X10 = np.array([simple10(m) for m in mols])
tr, te = scaffold_split(mols, seed=SEED)
rtr, rte = random_split(len(mols), seed=SEED)
res["esol"] = {"n": len(mols), "n_train": len(tr), "n_test": len(te),
               "scaffold_overlap_scaffold": scaffold_overlap(mols, tr, te),
               "scaffold_overlap_random": scaffold_overlap(mols, rtr, rte),
               "median_max_sim_scaffold": float(np.median(max_sim_to_train(mols, tr, te))),
               "median_max_sim_random": float(np.median(max_sim_to_train(mols, rtr, rte)))}

rf = M.make_rf_reg(SEED).fit(Xb[tr], y[tr])
pred, spread = M.tree_spread(rf, Xb[te])
res["esol"]["rf_scaffold"] = M.reg_metrics(y[te], pred)
rf_r = M.make_rf_reg(SEED).fit(Xb[rtr], y[rtr])
res["esol"]["rf_random"] = M.reg_metrics(y[rte], rf_r.predict(Xb[rte]))
res["esol"]["baselines_scaffold"] = {
    "train mean": M.reg_metrics(y[te], np.full(len(te), y[tr].mean())),
    "ESOL column (Delaney's own prediction)": M.reg_metrics(y[te], esol["ESOL predicted log solubility in mols per litre"].values[te]),
    "Ridge on 10 descriptors": M.reg_metrics(y[te], M.make_ridge().fit(X10[tr], y[tr]).predict(X10[te])),
}
res["esol"]["ablation_scaffold"] = {
    "ECFP only": M.reg_metrics(y[te], M.make_rf_reg(SEED).fit(Xe[tr], y[tr]).predict(Xe[te])),
    "Descriptors only": M.reg_metrics(y[te], M.make_rf_reg(SEED).fit(Xd[tr], y[tr]).predict(Xd[te])),
    "Both": res["esol"]["rf_scaffold"],
}
# conformal: calibrate on a scaffold-held-out slice of train, check on the scaffold test set
def calibrate(idx):
    """Fit on most of idx, hold out its rarest scaffolds as calibration, return conformal factor q."""
    a, c = scaffold_split([mols[i] for i in idx], test_frac=0.2)
    f = M.make_rf_reg(SEED).fit(Xb[idx[a]], y[idx[a]])
    p_c, s_c = M.tree_spread(f, Xb[idx[c]])
    return U.conformal_factor(y[idx[c]], p_c, s_c)


q = calibrate(tr)
lo, hi = U.interval(pred, spread, q)
raw_lo, raw_hi = pred - 1.645 * spread, pred + 1.645 * spread
res["esol"]["uncertainty"] = {"q": q,
    "coverage90_raw_tree_spread": float(np.mean((y[te] >= raw_lo) & (y[te] <= raw_hi))),
    "coverage90_conformal": float(np.mean((y[te] >= lo) & (y[te] <= hi))),
    "mean_halfwidth_conformal": float(np.mean((hi - lo) / 2))}
ms = max_sim_to_train(mols, tr, te)
def loo_pct(ms_list, idx, pct=10):
    f = [fingerprint(ms_list[i]) for i in idx]
    out = []
    for j, fp in enumerate(f):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, f))
        sims[j] = -1
        out.append(sims.max())
    return float(np.percentile(out, pct))


thr_e, found_e, rows_e = domain.pick_threshold(ms, (y[te] - pred) ** 2, default=loo_pct(mols, tr))
res["esol"]["domain"] = {"threshold": thr_e, "found": found_e, "bins": rows_e}

# ---------------- Tox21 ----------------
tox_raw = pd.read_csv(DATA / "tox21.csv.gz")
tmols, tox = load(tox_raw)
Tb = np.array([featurize(m, "both") for m in tmols])
T1k = np.array([ecfp_array(m, 1024) for m in tmols], dtype=np.float64)
ttr, tte = scaffold_split(tmols, seed=SEED)
fps = [fingerprint(m) for m in tmols]
res["tox21"] = {"n": len(tmols), "n_train": len(ttr), "n_test": len(tte),
                "scaffold_overlap": scaffold_overlap(tmols, ttr, tte),
                "assays": {}}
tr_fps = [fps[i] for i in ttr]
sims = np.array([DataStructs.BulkTanimotoSimilarity(fps[i], tr_fps) for i in tte])
tox_models, sq_all, ms_all = {}, [], []
for a in M.TOX_ASSAYS:
    yy = tox[a].values  # NaN stays NaN: masked per assay, never filled with 0
    mtr, mte = ttr[~np.isnan(yy[ttr])], tte[~np.isnan(yy[tte])]
    clf = M.make_rf_clf(SEED).fit(Tb[mtr], yy[mtr].astype(int))
    p = clf.predict_proba(Tb[mte])[:, 1]
    keep = ~np.isnan(yy[tte])
    r = {"rf": M.clf_metrics(yy[mte], p)}
    r["baselines"] = {
        "prevalence": M.clf_metrics(yy[mte], np.full(len(mte), yy[mtr].mean()) + 1e-9 * np.arange(len(mte))),
        "logistic (ECFP1024)": M.clf_metrics(yy[mte], M.make_logreg().fit(T1k[mtr], yy[mtr].astype(int)).predict_proba(T1k[mte])[:, 1]),
        "similarity-weighted kNN (k=20)": M.clf_metrics(yy[mte], np.array([M.knn_prob(sims[np.where(tte == j)[0][0]][mtr_pos], yy[mtr]) for j in mte for mtr_pos in [np.searchsorted(ttr, mtr)]])),
    }
    res["tox21"]["assays"][a] = r
    tox_models[a] = clf
    sq_all += list((yy[mte] - p) ** 2)
    ms_all += list(sims[np.searchsorted(tte, mte)].max(1))
thr_t, found_t, rows_t = domain.pick_threshold(np.array(ms_all), np.array(sq_all), default=loo_pct(tmols, ttr))
res["tox21"]["domain"] = {"threshold": thr_t, "found": found_t, "bins": rows_t}


def mean_of(key_fn):
    v = [key_fn(r) for r in res["tox21"]["assays"].values()]
    return float(np.nanmean(v))


res["tox21"]["mean"] = {
    "rf": {"roc_auc": mean_of(lambda r: r["rf"]["roc_auc"]), "pr_auc": mean_of(lambda r: r["rf"]["pr_auc"])},
    "prevalence_pr_auc": mean_of(lambda r: r["rf"]["prevalence"]),
    "baselines": {b: {"roc_auc": mean_of(lambda r, b=b: r["baselines"][b]["roc_auc"]),
                      "pr_auc": mean_of(lambda r, b=b: r["baselines"][b]["pr_auc"])}
                  for b in next(iter(res["tox21"]["assays"].values()))["baselines"]},
}

# ---------------- final deployable models: refit on ALL data ----------------
rf_all = M.make_rf_reg(SEED).fit(Xb, y)
q_all = calibrate(np.arange(len(mols)))
tox_all = {a: M.make_rf_clf(SEED).fit(Tb[~np.isnan(tox[a].values)], tox[a].values[~np.isnan(tox[a].values)].astype(int))
           for a in M.TOX_ASSAYS}
joblib.dump({"rf": rf_all, "q": q_all, "smiles": [canonical(m) for m in mols],
             "y": y, "threshold": thr_e, "desc_names": DESC_NAMES}, ART / "esol.joblib", compress=3)
joblib.dump({"models": tox_all, "smiles": [canonical(m) for m in tmols],
             "threshold": thr_t, "desc_names": DESC_NAMES}, ART / "tox21.joblib", compress=3)
(REP / "results.json").write_text(json.dumps(res, indent=2))

# ---------------- trap figure ----------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].hist(max_sim_to_train(mols, rtr, rte), bins=20, alpha=.6, label="random split")
ax[0].hist(max_sim_to_train(mols, tr, te), bins=20, alpha=.6, label="scaffold split")
ax[0].set(xlabel="max Tanimoto to training set", ylabel="test molecules", title="Random test molecules have near-copies in training")
ax[0].legend()
ax[1].bar(["random", "scaffold"], [res["esol"]["rf_random"]["rmse"], res["esol"]["rf_scaffold"]["rmse"]], color=["#8ab", "#c75"])
ax[1].set(ylabel="RMSE (log mol/L)", title="Same model, same data: error depends on the split")
plt.tight_layout()
fig.savefig(REP / "trap.png", dpi=130)
print(json.dumps({k: res["esol"][k] for k in ("rf_scaffold", "rf_random", "baselines_scaffold", "ablation_scaffold", "uncertainty", "scaffold_overlap_random", "median_max_sim_scaffold", "median_max_sim_random")}, indent=1))
print(json.dumps(res["tox21"]["mean"], indent=1), "domain", thr_e, found_e, thr_t, found_t)
