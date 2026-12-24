import numpy as np
import pytest

from src.druglike import druglike
from src.features import featurize
from src.splits import scaffold, scaffold_overlap, scaffold_split
from src.standardize import standardize
from src.uncertainty import conformal_factor


def mol(s):
    m, err = standardize(s)
    assert err is None
    return m


def test_bad_smiles_gives_readable_error():
    for s in ["xx", "", "   ", "C" * 600]:
        m, err = standardize(s)
        assert m is None and isinstance(err, str) and err


def test_salt_keeps_largest_fragment():
    assert standardize("CC(=O)[O-].[Na+]")[0].GetNumHeavyAtoms() == 4


def test_aspirin_is_druglike():
    d = druglike(mol("CC(=O)Oc1ccccc1C(=O)O"))
    assert d["lipinski_violations"] == 0 and d["veber_pass"]


def test_big_greasy_molecule_flagged():
    assert druglike(mol("C" * 40))["lipinski_violations"] >= 1


def test_scaffold_split_has_no_scaffold_leak():
    smiles = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1O", "C1CCCCC1C", "C1CCCCC1N", "c1ccc2ccccc2c1",
              "c1ccc2ccccc2c1C", "C1CCNCC1", "C1CCNCC1C", "CCO"] * 3
    ms = [mol(s) for s in smiles]
    tr, te = scaffold_split(ms, test_frac=0.3)
    assert len(te) > 0 and set(tr).isdisjoint(te)
    assert {scaffold(ms[i]) for i in tr}.isdisjoint({scaffold(ms[i]) for i in te})
    assert scaffold_overlap(ms, tr, te) == 0.0


def test_features_finite():
    x = featurize(mol("CCO"), "both")
    assert np.isfinite(x).all()


def test_conformal_factor_scales_with_error():
    y = np.zeros(200)
    q1 = conformal_factor(y, y + 0.5, np.ones(200))
    q2 = conformal_factor(y, y + 1.0, np.ones(200))
    assert q2 > q1 > 0


@pytest.fixture(scope="module")
def bundle():
    from src import predict
    return predict.load()


def _warn(bundle, smi):
    from src.predict import predict
    return predict(smi, bundle)


def test_warning_drug_like_has_none(bundle):
    for smi in ["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]:
        assert _warn(bundle, smi)["warnings"] == []


def test_warning_fragments(bundle):
    r = _warn(bundle, "CC(=O)Oc1ccccc1C(=O)O.[Na+].[Cl-]")
    assert any("3 fragments" in w for w in r["warnings"])


def test_warning_too_large(bundle):
    r = _warn(bundle, "C" * (bundle["esol"]["max_heavy"] + 1))
    assert any("heavy atoms, more than any training" in w for w in r["warnings"])
    assert r["esol_outside"] and r["tox_outside"]


def test_warning_unseen_element(bundle):
    unseen = next(s for s in ["[Pt]", "[Au]", "[Se]", "[Hg]", "[As]"] if s.strip("[]") not in bundle["esol"]["elements"])
    r = _warn(bundle, f"CC{unseen}CC")
    assert any("not seen in training" in w for w in r["warnings"])
    assert r["esol_outside"] and r["tox_outside"]


def test_warning_tiny(bundle):
    r = _warn(bundle, "CO")
    assert any("Very small molecule" in w for w in r["warnings"])


def test_fast_forest_matches_sklearn():
    from src import models as M
    from src.predict import load
    b = load()
    m = mol("CC(=O)Oc1ccccc1C(=O)O")
    x = featurize(m, "both")[None, :]
    forests = [b["esol"]["rf"]] + list(b["tox"]["models"].values())[:3]
    for rf in forests:
        a, f = M.tree_spread_slow(rf, x), M.tree_spread(rf, x)
        assert np.allclose(a[0], f[0], atol=1e-9) and np.allclose(a[1], f[1], atol=1e-9)


def test_example_smiles_parse_and_predict():
    import ast
    from pathlib import Path
    from src.predict import load, predict
    src = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    ns = {}
    exec(src[src.index("EXAMPLES = {"):src.index('if "smiles" not in')], ns)
    b = load()
    for d in (ns["EXAMPLES"], ns["MORE_EXAMPLES"]):
        for name, s in d.items():
            assert "error" not in predict(s, b), name


def test_fast_forest_many_rows_chunked():
    from src import models as M
    from src.predict import load
    b = load()
    rng = np.random.RandomState(0)
    x = featurize(mol("CCO"), "both")[None, :] + rng.rand(2600, featurize(mol("CCO"), "both").shape[0]) * 0.01
    rf = b["esol"]["rf"]
    a, f = M.tree_spread_slow(rf, x), M.tree_spread(rf, x)
    assert np.allclose(a[0], f[0], atol=1e-9) and np.allclose(a[1], f[1], atol=1e-9)


def test_gnn_ensemble_shipped_and_sane():
    from src import predict as P
    b = P.load()
    assert b["esol"]["gnn"] is not None
    o = P.predict("CC(=O)Oc1ccccc1C(=O)O", b)
    assert abs(o["logS"] - (o["logS_rf"] + o["logS_gnn"]) / 2) < 1e-9
    assert abs(o["logS_gnn"] - o["logS_rf"]) < 2          # the two models broadly agree on a known drug
    assert o["logS_lo"] < o["logS"] < o["logS_hi"]


def test_numpy_gnn_is_deterministic_and_finite():
    from src import gnn, predict as P
    from src.standardize import standardize
    nets, mu, sd = P.load()["esol"]["gnn"]
    m, _ = standardize("c1ccccc1O")
    a, c = gnn.predict(nets, m, mu, sd), gnn.predict(nets, m, mu, sd)
    assert a == c and -8 < a < 2
