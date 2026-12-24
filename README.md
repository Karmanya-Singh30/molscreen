# MolScreen

**Paste a molecule, get its solubility, toxicity risks and drug-likeness, with an honest warning when the model is out of its depth.**

[![tests](https://github.com/Karmanya-Singh30/molscreen/actions/workflows/tests.yml/badge.svg)](https://github.com/Karmanya-Singh30/molscreen/actions/workflows/tests.yml) ![python](https://img.shields.io/badge/python-3.12-blue) ![eval](https://img.shields.io/badge/eval-scaffold%20split-green)

Give it a SMILES string and it returns predicted aqueous solubility with a calibrated 90% interval, 12 Tox21 assay probabilities with a "model disagreement" flag, Lipinski and Veber checks, the 3 nearest training molecules, and a warning when the molecule is unlike the training data. Built for Nexora AI Lab Round 1, problem B2.

**Live app:** https://molscreen-nexora.streamlit.app (no login; free host, so the first load after idle can be slow) · **Model Card:** last tab in the app · **Eval table:** [Measured results](#measured-results)

![MolScreen predicting aspirin: logS -1.88, 90% interval -3.15 to -0.62, inside the applicability domain, then the 12 Tox21 assays](docs/screenshot.png)

> Research demo, not for medical or regulatory decisions. Trained on two small public datasets (ESOL 1,128 molecules, Tox21 7,822).

## In one minute

- **Trap:** random splits leak scaffolds (84% of test molecules share one with training). Everything here is scored on a Murcko-scaffold hold-out.
- **Result:** solubility RMSE 0.86 log units (forest + 5 small graph networks, mean) vs 1.12 for Delaney's own equation; Tox21 mean ROC-AUC 0.78 vs 0.72 for the best baseline.
- **Caveats up front:** the ensemble variant was picked after seeing test scores, and its gain over the forest alone (0.92) is inside the bootstrap CI. See [What failed](#what-failed).

## Try it

Open the live app, press **Aspirin**, or paste any SMILES.

## What it does

| Tab | What you get |
|---|---|
| Predict | logS with 90% interval, 12 Tox21 probabilities with disagreement flag, Lipinski + Veber, domain and input warnings |
| Batch | up to 200 SMILES (pasted or CSV) scored at once, results as a CSV download |
| Evidence | the 3 most similar ESOL molecules with their measured solubility |
| Evaluation | the held-out tables, ablation, the random-vs-scaffold gap, whether the interval means anything |
| Model Card | data, training, intended use, known failures, limits |

## Commands

```
pip install -r requirements.txt
python scripts/download_data.py && python scripts/train_all.py
streamlit run app.py
```

Data (ESOL/Delaney 1,128 molecules; Tox21 7,831 rows, 7,822 kept after standardization) is downloaded at setup with SHA-256 checks and is not committed. Trained models (~22 MB) are committed so the app starts without retraining. Tests: `pytest tests`.

**Rebuilding the shipped solubility ensemble** (optional; needs torch, which the app itself does not):

```
pip install -r requirements-gnn.txt
python scripts/train_gnn.py     # run after train_all.py; it edits artifacts/esol.joblib
```

Re-running `train_all.py` alone resets solubility to the forest-only model until `train_gnn.py` is run again.

## The trap, and how it was avoided

A random train/test split puts near-copies of test molecules in training, which inflates every score. Here **84% of random-split test molecules share a Murcko scaffold with training** (0% on the scaffold split), and the median nearest-neighbour Tanimoto is 0.56 (random) vs 0.37 (scaffold). All reported numbers use the scaffold split; `reports/trap.png` shows the gap. Also guarded against:

- ESOL file ships Delaney's own *prediction* column. It is a baseline only, never a feature.
- Tox21 has many missing labels. They are masked per assay, never filled with 0.
- One shared scaffold split across all 12 assays; classifier scores use `predict_proba[:,1]`.

## Measured results

Scaffold hold-out, seed 0.

**Solubility (ESOL), 902 train / 226 test**

| Model | RMSE (log mol/L) | R2 |
|---|---|---|
| Forest + 5 graph networks, mean (shipped) | **0.86** | **0.82** |
| Random forest, ECFP4 + RDKit descriptors | 0.92 | 0.80 |
| Baseline: Ridge on 10 descriptors | 1.27 | 0.61 |
| Baseline: Delaney's ESOL equation | 1.12 | 0.70 |
| Baseline: train mean | 2.24 | -0.21 |
| _Same forest, random split (inflated)_ | _0.70_ | _0.90_ |

Spread check (`scripts/cv_esol.py`, `reports/cv.json`): 5-fold scaffold CV RMSE 0.83 ± 0.09 versus 5-fold random CV 0.64 ± 0.06; the forest-alone 0.92 has a bootstrap 95% CI of 0.83 to 1.02 on 226 test molecules (resampling test molecules only, not training variance). CV folds spread big scaffold groups across folds while the headline split sends only rare scaffolds to test, so the headline split is the harder protocol.

Ablation (scaffold): ECFP only R2 0.31, descriptors only 0.79, both 0.80. Descriptors do almost all the work.

**Tox21, mean over 12 assays, 6,258 train / 1,564 test**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Random forest (100 trees, balanced) | **0.78** | **0.40** |
| Baseline: kNN, Tanimoto-weighted, k=20 | 0.72 | 0.33 |
| Baseline: logistic regression, ECFP 1024 | 0.71 | 0.28 |
| Baseline: prevalence | 0.50 | 0.11 |

Per-assay numbers are in the app's Evaluation tab and `reports/results.json`. Bootstrap 95% CI over test molecules (`scripts/cv_tox21.py`, `reports/tox21_ci.json`): mean ROC-AUC 0.78 (0.76 to 0.80), mean PR-AUC 0.40 (0.37 to 0.44). The baselines were not bootstrapped, so the gap to them is not a paired test. Mean positive rate is 0.10, so PR-AUC 0.40 is a real but modest signal.

**Uncertainty check.** Shipped ensemble intervals (ensemble mean ± recalibrated factor × forest tree spread) cover 92% of scaffold-test molecules at nominal 90%, mean half-width 1.55 log units (`reports/gnn_ensemble.json`). Forest alone: 94% coverage (88% from raw tree spread), half-width 1.8. Still wide.

## Has it been tried?

Tried:
- 17 pytest tests, run by GitHub Actions on every push.
- Scaffold-split evaluation against baselines, bootstrap CIs, 5-fold scaffold CV (forest), interval coverage on the held-out set.
- The app at desktop width, and at 375 px mobile width (checked on the pre-ensemble build, in a desktop browser at that width). Local first-page load about 4 s.
- Numpy GNN inference against torch on all 1,128 ESOL molecules (max abs difference 1e-6).

Not tried: a real phone, a clean-clone install on a second machine, memory use under heavy batch load on the free host, cross-validation and applicability-domain threshold for the ensemble, anyone other than the author using it.

## What failed

- **First conformal calibration undercovered.** Calibrating on out-of-bag residuals gave only 86% coverage for a nominal 90% on the scaffold test set (OOB residuals look like random-split residuals, so they are too optimistic). Fixed by calibrating on a scaffold-held-out slice of the training data; the price is wider intervals.
- **The applicability-domain "error cliff" did not appear.** I expected error to jump below some similarity. On the scaffold test set no similarity bin exceeded 1.5x the overall error, for either dataset. The shipped thresholds (0.38 solubility, 0.41 toxicity) are therefore the 10th percentile of how similar training molecules are to each other: a heuristic, stated as such in the Model Card.
- **Fingerprints alone are weak for solubility** (R2 0.31 scaffold); solubility is driven by size, logP and polarity.
- **Scaffold-split numbers move with split details.** An earlier variant that shuffled small scaffold groups gave RMSE 0.89 / R2 0.80; the deterministic split used here gives 0.92. Differences of that size are noise from a 226-molecule test set.
- **The standard scaffold split leaves acyclic molecules out of the test set.** Acyclic molecules share one empty scaffold, the biggest group, so all 317 land in train and none of the 226 test molecules is acyclic (test mean logS -3.80 vs -2.86 in train). `scripts/split_sensitivity.py` (`reports/split_sensitivity.json`) re-splits ring scaffolds by scaffold and acyclic molecules at random: RMSE 0.82 instead of 0.92, 63 acyclic test molecules. So 0.92 is the harder, more pessimistic number, and I kept it as the headline because it is the standard recipe and I did not choose it after seeing the alternative.
- **A graph network alone lost to the forest; the average of the two is what ships for solubility.** `scripts/gnn_esol.py`: pure-torch edge-aware message passing, descriptors in the readout, same scaffold split, epochs picked on an inner split of train only, 5 seeds. Test RMSE: graph only 1.07 (sd 0.04), graph + descriptors 0.99 (sd 0.02), forest 0.92, forest + graph/descriptor mean 0.84 in the experiment.
  - **Optimistic:** I chose that averaging after looking at four variants on the test set, so the gain is inflated and the 0.92 vs 0.86 gap is inside the forest's bootstrap CI.
  - **Deployment retrain** (`scripts/train_gnn.py`): fresh run gave 0.859 / R2 0.822 on the 226 test molecules (the 0.84 vs 0.86 difference is run-to-run variation I did not chase). It also recalibrated the conformal factor and exported weights to `artifacts/gnn.npz`.
  - **Numpy inference:** the app runs the networks in numpy (`src/gnn.py`), checked against torch (max abs difference 1e-6 on all 1,128 molecules), so `requirements.txt` has no torch.
  - **Not redone for the ensemble:** cross-validation (`reports/cv.json`), the Tox21 CI and the applicability-domain threshold are forest-only.
- **Hyperparameter tuning did not pay.** Tuned on train only (scaffold-grouped inner CV; `scripts/tune_esol.py`, `scripts/tune_tox21.py`). ESOL `max_features=0.6` gave inner-CV RMSE 0.775 vs 0.784 and test 0.907 vs 0.921; Tox21 300 trees gave inner mean AUC 0.785 vs 0.781. Both gains are inside the bootstrap CIs, so the shipped models stay at the simple settings and the headline numbers were not tuned on test.

## Limits

- **Tox21 probabilities are not calibrated** (balanced class weights); use them to rank, not as risk percentages. Disagreement is spread across trees of one forest, not independent models.
- **Deployed model differs from the evaluated one:** metrics come from models trained on the scaffold-train split; the app ships the same recipe refit on all molecules (more data, no held-out score of its own). Neighbours shown are drawn from all dataset molecules.
- Descriptor values that RDKit cannot compute are set to 0 and clipped at ±1e6 (features only, not labels).
- Domain thresholds are the leave-one-out fallback; the test-set error-jump search never triggered, so no threshold was tuned on test data.
- Single seed for the headline split; uncertainty estimates are the bootstrap CIs (ESOL RMSE, Tox21 mean AUC) and 5-fold CV for ESOL RMSE only; no multi-seed or Tox21 CV.
- Input warnings (dropped salt fragments, molecules larger than any training molecule, elements not seen in training, single atoms) are shown separately from the Tanimoto domain flag; the last-resort checks are heuristic and do not cover all inorganic compounds (e.g. SF6 passes).

## AI-use disclosure

Claude (Anthropic) was used throughout: planning, writing the code in `src/`, `scripts/` and `app.py`, writing tests, and drafting this README. A free open-weights coding model was tried for the data download script; its output was rejected and rewritten. I ran the pipeline, checked the numbers above against `reports/results.json`, and reviewed the code and claims. Design choices (scaffold split, baselines, what counts as a failure) were checked against the red-flag list: R2 above 0.92, Tox21 AUC above 0.90, PR-AUC below prevalence, scaffold overlap, interval undercoverage. None triggered.

## Project layout

`src/` standardize, features, splits, models, gnn (numpy inference), uncertainty, domain, druglike, predict · `scripts/` download, train (`train_all.py`, `train_gnn.py`), evaluation (CV, bootstrap CI, split sensitivity, tuning, GNN experiment) · `app.py` Streamlit UI · `reports/` JSON results + trap.png · `artifacts/` trained models (`esol.joblib`, `tox21.joblib`, `gnn.npz`) · `tests/` (17) · `docs/` screenshot.

## Docs

Model Card tab in the app; every number in this README comes from `reports/*.json`.

## Author

Karmanya Singh ([Karmanya-Singh30](https://github.com/Karmanya-Singh30)).
