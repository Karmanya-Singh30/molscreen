import json
from pathlib import Path

import pandas as pd
import streamlit as st
from rdkit.Chem import Draw

ROOT = Path(__file__).parent
st.set_page_config(page_title="MolScreen", page_icon="🧪", layout="centered")


@st.cache_resource(show_spinner="Loading models (first visit only)...")
def bundle(model_version="esol-ensemble-1"):  # bump to drop a stale cached bundle after a redeploy
    from src.predict import load
    return load()


@st.cache_data(show_spinner=False)
def cached_predict(smiles, _bundle, model_version="esol-ensemble-1"):
    from src.predict import predict
    return predict(smiles, _bundle)


@st.cache_data
def results():
    return json.loads((ROOT / "reports" / "results.json").read_text())


def img(smiles, size=(220, 160)):
    from rdkit import Chem
    return Draw.MolToImage(Chem.MolFromSmiles(smiles), size=size)


st.title("MolScreen")
st.caption("Paste a SMILES string. Get predicted solubility, 12 toxicity assays, drug-likeness flags, "
           "the nearest training molecules, and a warning when the molecule is unlike anything the models saw.")
tab_p, tab_b, tab_e, tab_v, tab_m = st.tabs(["Predict", "Batch", "Evidence", "Evaluation", "Model Card"])

EXAMPLES = {"Aspirin": "CC(=O)Oc1ccccc1C(=O)O", "Caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Cholesterol": "CC(C)CCCC(C)C1CCC2C1(CCC3C2CC=C4C3(CCC(C4)O)C)C"}
# More examples, spanning very soluble to nearly insoluble, and benign to Tox21-active.
MORE_EXAMPLES = {
    "Ethanol": "CCO", "Glucose": "OCC1OC(O)C(O)C(O)C1O",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1", "Nicotine": "CN1CCCC1c1cccnc1",
    "Naproxen": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "Diazepam": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21",
    "Atenolol": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "Warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "Benzene": "c1ccccc1", "Naphthalene": "c1ccc2ccccc2c1",
    "Anthracene": "c1ccc2cc3ccccc3cc2c1", "Benzo[a]pyrene (insoluble)": "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34",
    "DDT (insoluble)": "ClC(Cl)(Cl)C(c1ccc(Cl)cc1)c1ccc(Cl)cc1", "Bisphenol A": "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
    "Tamoxifen": "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1", "Testosterone": "CC12CCC3C(CCC4=CC(=O)CCC34C)C1CCC2O",
    "Triclosan": "Oc1cc(Cl)ccc1Oc1ccc(Cl)cc1Cl", "Imatinib (large drug)": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
}
if "smiles" not in st.session_state:
    st.session_state.smiles = "CC(=O)Oc1ccccc1C(=O)O"

with tab_p:
    cols = st.columns(len(EXAMPLES))
    for c, (name, smi) in zip(cols, EXAMPLES.items()):
        if c.button(name, width="stretch"):
            st.session_state.smiles = smi
    more = st.selectbox("More examples", ["Choose an example..."] + list(MORE_EXAMPLES), key="more_ex")
    if more in MORE_EXAMPLES and st.session_state.get("_last_more") != more:
        st.session_state.smiles = MORE_EXAMPLES[more]
    st.session_state["_last_more"] = more
    st.text_input("SMILES", key="smiles", help="e.g. CCO for ethanol")
    out = None
    if not st.session_state.smiles.strip():
        st.info("Enter a SMILES string above, or pick an example.")
    else:
        b = bundle()
        try:
            out = cached_predict(st.session_state.smiles, b)
        except Exception:
            st.error("Something went wrong analysing this molecule. Try a simpler SMILES.")
    st.session_state.out = out
    if out is not None and "error" in out:
        st.error(out["error"])
    elif out is not None:
        c1, c2 = st.columns([1, 2])
        c1.image(img(out["smiles"], (240, 200)))
        c2.metric("Predicted log solubility (log mol/L)", f"{out['logS']:.2f}")
        c2.write(f"90% interval **{out['logS_lo']:.2f} to {out['logS_hi']:.2f}** · {out['solubility_class']}")
        for warning in out.get("warnings", []):
            st.warning(warning)
        if out["esol_similarity"] >= 0.999:
            st.info("This molecule is in the training data, so the prediction is not out-of-sample.")
        if out["esol_outside"]:
            st.warning(f"Outside the applicability domain: the closest training molecule has Tanimoto "
                       f"{out['esol_similarity']:.2f} (flag below {out['esol_threshold']:.2f}). "
                       "Treat the solubility estimate with extra caution.")
        else:
            st.success(f"Inside the applicability domain (nearest training molecule {out['esol_similarity']:.2f}).")
        st.subheader("Toxicity (Tox21 assays)")
        if out["tox_outside"]:
            st.warning(f"Toxicity models: nearest Tox21 molecule has Tanimoto {out['tox_similarity']:.2f} "
                       f"(flag below {out['tox_threshold']:.2f}). Probabilities are less trustworthy.")
        df = pd.DataFrame(out["tox"])
        df["Model disagreement"] = df.apply(lambda r: f"high ({r.spread:.2f})" if r.disagree else f"low ({r.spread:.2f})", axis=1)
        st.dataframe(df.rename(columns={"assay": "Assay", "prob": "P(active)"})[["Assay", "P(active)", "Model disagreement"]],
                     hide_index=True, width="stretch",
                     column_config={"P(active)": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})
        st.caption("P(active) comes from a forest tuned with balanced class weights, so it ranks molecules "
                   "but is not a calibrated risk. 'Disagreement' is the spread across the forest's trees.")
        st.subheader("Drug-likeness")
        d = out["druglike"]
        rows = [{"Rule": k, "Value": v, "Pass": "yes" if ok else "NO"} for k, (ok, v) in {**d["lipinski"], **d["veber"]}.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.write(f"Lipinski violations: **{d['lipinski_violations']}** · Veber: **{'pass' if d['veber_pass'] else 'fail'}**")

with tab_b:
    st.write("Score many molecules at once: paste one SMILES per line, or upload a CSV with a `smiles` column (max 200).")
    txt = st.text_area("SMILES, one per line", height=130, key="batch_txt")
    up = st.file_uploader("or a CSV file", type="csv")
    smis = [x.strip() for x in txt.splitlines() if x.strip()]
    if up is not None:
        try:
            dfu = pd.read_csv(up, nrows=1000, dtype=str)
            col = next((c for c in dfu.columns if c.lower() in ("smiles", "smile", "canonical_smiles")), None)
            if col is None:
                st.error("The CSV needs a column named smiles.")
            else:
                smis += [str(x).strip() for x in dfu[col].dropna()]
        except Exception:
            st.error("Could not read that file as a CSV.")
    if len(smis) > 200:
        st.warning(f"Only the first 200 of {len(smis)} molecules are scored.")
        smis = smis[:200]
    if smis:
        b = bundle()
        rows = []
        with st.spinner("Scoring molecules..."):
            for sm in smis:
                try:
                    o = cached_predict(sm, b)
                except Exception:
                    o = {"error": "failed"}
                if "error" in o:
                    rows.append({"SMILES": sm, "Status": o["error"]})
                    continue
                hot = [t["assay"] for t in o["tox"] if t["prob"] >= 0.5]
                dl = o["druglike"]
                rows.append({"SMILES": sm, "Status": "outside domain" if o["esol_outside"] else "ok",
                             "logS": round(o["logS"], 2), "90% low": round(o["logS_lo"], 2), "90% high": round(o["logS_hi"], 2),
                             "Solubility": o["solubility_class"], "Tox21 assays P>=0.5": len(hot),
                             "Highest tox P": round(max(t["prob"] for t in o["tox"]), 2),
                             "Lipinski violations": dl["lipinski_violations"], "Veber": "pass" if dl["veber_pass"] else "fail"})
        res = pd.DataFrame(rows)
        st.dataframe(res, hide_index=True, width="stretch")
        st.download_button("Download results (CSV)", res.to_csv(index=False).encode(), "molscreen_batch.csv", "text/csv")
        st.caption("P>=0.5 uses a class-balanced forest, so it ranks molecules but is not a calibrated risk.")

with tab_e:
    out = st.session_state.get("out")
    if not out or "error" in out:
        st.info("Run a valid prediction on the Predict tab first.")
    else:
        st.write("The three most similar molecules in the ESOL dataset (all 1,128 molecules, including those used for testing), with their measured solubility.")
        cols = st.columns(3)
        for c, n in zip(cols, out["neighbours"]):
            c.image(img(n["smiles"]))
            c.caption(f"Tanimoto {n['similarity']:.2f}\n\nmeasured log S = {n['logS']:.2f}")
        st.write(f"Predicted for your molecule: **{out['logS']:.2f}**.")

with tab_v:
    r = results()
    e, t = r["esol"], r["tox21"]
    st.write("Every number below is on a **Murcko-scaffold hold-out**: no test molecule shares a ring scaffold with training.")
    st.image(str(ROOT / "reports" / "trap.png"))
    st.subheader("Solubility (ESOL, RMSE in log mol/L, lower is better)")
    rows = [{"Model": "Random forest (ECFP + descriptors)", "RMSE": e["rf_scaffold"]["rmse"], "R2": e["rf_scaffold"]["r2"]}]
    en = e.get("ensemble")
    if en:
        rows.insert(0, {"Model": "Forest + graph-network ensemble (shipped)", "RMSE": en["ensemble_scaffold"]["rmse"], "R2": en["ensemble_scaffold"]["r2"]})
    rows += [{"Model": f"Baseline: {k}", "RMSE": v["rmse"], "R2": v["r2"]} for k, v in e["baselines_scaffold"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.write(f"Same forest on a **random** split would report RMSE {e['rf_random']['rmse']:.2f} / R2 {e['rf_random']['r2']:.2f}, "
             f"an inflated result: {e['scaffold_overlap_random']:.0%} of random-test scaffolds also appear in training.")
    cvp = ROOT / "reports" / "cv.json"
    if cvp.exists():
        cv = json.loads(cvp.read_text())
        lo, hi = cv["single_split_rmse_ci95"]
        st.write(f"**Is one split enough?** The headline RMSE {cv['single_split_rmse']:.2f} has a bootstrap 95% CI of {lo:.2f} to {hi:.2f} "
                 f"(only {cv['n_test']} test molecules). Over **{cv['k']}-fold scaffold CV** the forest scores RMSE "
                 f"**{cv['scaffold_cv_mean']:.2f} ± {cv['scaffold_cv_std']:.2f}**, versus {cv['random_cv_mean']:.2f} ± {cv['random_cv_std']:.2f} "
                 f"under {cv['k']}-fold random CV. The gap to random CV is the leakage that scaffold grouping removes. Note the CV folds deal large scaffold groups across folds, while the headline split sends only rare scaffolds to test, so the headline split is the harder protocol and its RMSE is higher than the CV mean. Acyclic molecules share one empty scaffold, so they land together in one group.")
    st.subheader("Feature ablation (scaffold split)")
    st.dataframe(pd.DataFrame([{"Features": k, **v} for k, v in e["ablation_scaffold"].items()]).round(3), hide_index=True, width="stretch")
    st.subheader("Toxicity (Tox21, mean over 12 assays)")
    m = t["mean"]
    rows = [{"Model": "Random forest", "ROC-AUC": m["rf"]["roc_auc"], "PR-AUC": m["rf"]["pr_auc"]}]
    rows += [{"Model": f"Baseline: {k}", "ROC-AUC": v["roc_auc"], "PR-AUC": v["pr_auc"]} for k, v in m["baselines"].items()]
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    st.caption(f"Mean positive rate {m['prevalence_pr_auc']:.3f}: roughly the PR-AUC a no-skill ranking gets.")
    st.dataframe(pd.DataFrame([{"Assay": a, "n test": v["rf"]["n"], "Prevalence": v["rf"]["prevalence"],
                                "ROC-AUC": v["rf"]["roc_auc"], "PR-AUC": v["rf"]["pr_auc"]} for a, v in t["assays"].items()]).round(3),
                 hide_index=True, width="stretch")
    u = e["uncertainty"]
    st.subheader("Does the uncertainty mean anything?")
    st.write(f"Nominal 90% intervals cover **{u['coverage90_conformal']:.0%}** of scaffold-test molecules after calibration "
             f"(**{u['coverage90_raw_tree_spread']:.0%}** from raw tree spread alone). The calibrated intervals are wide: "
             f"average half-width {u['mean_halfwidth_conformal']:.2f} log units (forest alone).")
    if en:
        st.write(f"For the shipped ensemble the factor is recalibrated the same way: coverage **{en['coverage90_conformal']:.0%}**, "
                 f"average half-width {en['mean_halfwidth_conformal']:.2f}.")

with tab_m:
    r = results()
    st.markdown(f"""
**Task.** SMILES in; aqueous solubility (log mol/L), 12 Tox21 assay probabilities, Lipinski/Veber flags, nearest training molecules, domain warning out.

**Data.** ESOL / Delaney ({r['esol']['n']} molecules, measured log S) and Tox21 ({r['tox21']['n']} molecules, 12 assays, many labels missing; missing labels are masked per assay, never set to 0). Downloaded at setup, not stored in the repo.

**Models.** Random forests on ECFP4 (2048 bits) plus RDKit 2D descriptors. Solubility: the mean of a 300-tree forest and an ensemble of 5 small graph neural networks (message passing over atoms and bonds, plus RDKit descriptors; run in plain numpy, weights in `artifacts/gnn.npz`). Toxicity: one 100-tree classifier per assay, balanced class weights.

**Which model is live?** Reported metrics are from models trained on the scaffold-train split only. The deployed models use the same recipe refit on all molecules, so they have no held-out score of their own. The ensemble was chosen after seeing test scores for four candidate variants, so its RMSE is mildly optimistic; the forest-vs-ensemble gap is also within the bootstrap CI of the single split. Cross-validation numbers on the Validation tab are for the forest alone.

**The trap.** A random split lets near-copies of test molecules sit in training and inflates every score. Evaluation uses a Murcko-scaffold split instead (largest scaffold groups fill train first, leftover rarer scaffolds go to test). The ESOL file also ships Delaney's own *prediction* column; it is never used as a feature, only as a baseline.

**Uncertainty.** Spread of the individual trees, scaled by a conformal factor calibrated on a scaffold-held-out slice of the training data. The same spread is shown as "model disagreement" for toxicity. For solubility the interval is centred on the ensemble mean and its width still scales with the forest's tree spread (the networks are not used for spread), recalibrated for the ensemble.

**Applicability domain.** Flag when the nearest training molecule has Tanimoto below {r['esol']['domain']['threshold']:.2f} (solubility) / {r['tox21']['domain']['threshold']:.2f} (toxicity). On the scaffold test set no similarity bin had error above 1.5x overall, so these thresholds are the 10th percentile of how similar training molecules are to each other, a heuristic and not a measured error cliff.

**Limits.** Small data (ESOL ~1.1k). Tox21 probabilities are uncalibrated. Not trained on charged salts' counter-ions or very large molecules; largest fragment is kept. Nothing here replaces a lab assay or a toxicologist. Research demo only.

**Reproduce.** `pip install -r requirements.txt && python scripts/download_data.py && python scripts/train_all.py`
""")
