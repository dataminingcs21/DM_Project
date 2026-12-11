"""Unit tests for nids.evaluation.test_statistics on known, hand-checkable cases."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest

from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from nids.evaluation.test_statistics import (
    _confusion,
    _f1_recall_from_cm,
    _mcc_from_cm,
    clopper_pearson,
    macro_f1,
    mcnemar_test,
    reliable_codes,
    stratified_bootstrap,
    tiny_class_recall_intervals,
)


# ---------------------------------------------------------------------------
# Clopper-Pearson
# ---------------------------------------------------------------------------
def test_clopper_pearson_boundaries():
    assert clopper_pearson(0, 10) == (0.0, pytest.approx(0.3085, abs=1e-3))
    low, high = clopper_pearson(10, 10)
    assert high == 1.0 and low == pytest.approx(0.6915, abs=1e-3)


def test_clopper_pearson_known_interval():
    # Textbook value: 2 successes of 10, 95% exact interval ~ (0.0252, 0.5561).
    low, high = clopper_pearson(2, 10)
    assert low == pytest.approx(0.0252, abs=1e-3)
    assert high == pytest.approx(0.5561, abs=1e-3)


def test_clopper_pearson_empty_and_bad_input():
    assert clopper_pearson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        clopper_pearson(5, 3)


def test_clopper_pearson_contains_point_estimate():
    for k, n in [(4, 7), (3, 4), (2, 2), (1, 7)]:
        low, high = clopper_pearson(k, n)
        assert low <= k / n <= high


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------
def _paired(b: int, c: int, agree: int = 5):
    """Build (y_true, pred_a, pred_b) with exactly b (a wrong/b right) and c (a right/b wrong) pairs."""
    y, a, p = [], [], []
    for _ in range(b):      # a wrong, b right
        y.append(0); a.append(1); p.append(0)
    for _ in range(c):      # a right, b wrong
        y.append(0); a.append(0); p.append(1)
    for _ in range(agree):  # both right (concordant, ignored by McNemar)
        y.append(0); a.append(0); p.append(0)
    return np.array(y), np.array(a), np.array(p)


def test_mcnemar_exact_small():
    y, a, b = _paired(1, 4)
    r = mcnemar_test(y, a, b)
    assert r["method"] == "exact binomial"
    assert r["b_final_wrong_ref_right"] == 1 and r["c_final_right_ref_wrong"] == 4
    assert r["p_value"] == pytest.approx(binomtest(1, 5, 0.5).pvalue)
    assert r["p_value"] == pytest.approx(0.375, abs=1e-6)


def test_mcnemar_no_discordance():
    y, a, b = _paired(0, 0, agree=10)
    r = mcnemar_test(y, a, b)
    assert r["n_discordant"] == 0 and r["p_value"] == 1.0


def test_mcnemar_large_uses_chi_square():
    y, a, b = _paired(100, 50)
    r = mcnemar_test(y, a, b)
    assert r["method"].startswith("chi-square")
    # (|100-50|-1)^2 / 150 = 49^2/150 = 16.0067
    assert r["statistic"] == pytest.approx(16.00667, abs=1e-4)
    assert r["p_value"] < 0.001


def test_mcnemar_symmetric_pvalue():
    y1, a1, b1 = _paired(30, 10)
    y2, a2, b2 = _paired(10, 30)
    assert mcnemar_test(y1, a1, b1)["p_value"] == pytest.approx(mcnemar_test(y2, a2, b2)["p_value"])


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def test_macro_f1_matches_sklearn_perfect():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert macro_f1(y, y, 3) == pytest.approx(1.0)


def test_reliable_codes_threshold():
    y = np.array([0] * 40 + [1] * 5 + [2] * 30)
    rel = reliable_codes(y, 3, min_support=30)
    assert rel.tolist() == [0, 2]  # class 1 has only 5 rows


def test_confusion_matrix_fast_path_matches_sklearn():
    rng = np.random.default_rng(3)
    n = 5
    y = rng.integers(0, n, size=400)
    pred = y.copy()
    flip = rng.choice(400, 120, replace=False)
    pred[flip] = rng.integers(0, n, size=120)
    cm = _confusion(y, pred, n)
    f1, rec, row = _f1_recall_from_cm(cm)
    sk_f1 = f1_score(y, pred, labels=np.arange(n), average=None, zero_division=0)
    assert f1 == pytest.approx(sk_f1)
    assert f1.mean() == pytest.approx(f1_score(y, pred, labels=np.arange(n), average="macro", zero_division=0))
    assert rec[row > 0].mean() == pytest.approx(balanced_accuracy_score(y, pred))
    assert _mcc_from_cm(cm) == pytest.approx(matthews_corrcoef(y, pred))


def test_mcc_from_cm_degenerate_is_zero():
    # single predicted class -> sklearn MCC is 0
    y = np.array([0, 1, 2, 0, 1, 2])
    pred = np.zeros_like(y)
    assert _mcc_from_cm(_confusion(y, pred, 3)) == pytest.approx(matthews_corrcoef(y, pred))


# ---------------------------------------------------------------------------
# Stratified bootstrap
# ---------------------------------------------------------------------------
def _toy():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), [60, 40, 30])
    pred_final = y.copy()
    pred_ref = y.copy()
    # inject some errors so metrics are below 1 and the two models differ
    pred_final[rng.choice(len(y), 8, replace=False)] = (pred_final[rng.choice(len(y), 8, replace=False)] + 1) % 3
    pred_ref[rng.choice(len(y), 15, replace=False)] = (pred_ref[rng.choice(len(y), 15, replace=False)] + 1) % 3
    return y, pred_final, pred_ref


def test_bootstrap_is_deterministic_with_seed():
    y, pf, pr = _toy()
    a = stratified_bootstrap(y, pf, pr, 3, replicates=200, seed=42)
    b = stratified_bootstrap(y, pf, pr, 3, replicates=200, seed=42)
    assert a["headline"]["macro_f1"] == b["headline"]["macro_f1"]
    assert a["macro_f1_difference_final_minus_reference"] == b["macro_f1_difference_final_minus_reference"]


def test_bootstrap_ci_brackets_point_estimate():
    y, pf, pr = _toy()
    res = stratified_bootstrap(y, pf, pr, 3, replicates=500, seed=42)
    for m in ("macro_f1", "reliable_macro_f1", "balanced_accuracy", "mcc"):
        e = res["headline"][m]
        assert e["ci_low"] <= e["estimate"] <= e["ci_high"]


def test_bootstrap_perfect_predictions_degenerate():
    y = np.repeat(np.arange(3), [60, 40, 30])
    res = stratified_bootstrap(y, y.copy(), y.copy(), 3, replicates=100, seed=1)
    mf = res["headline"]["macro_f1"]
    assert mf["estimate"] == pytest.approx(1.0)
    assert mf["ci_low"] == pytest.approx(1.0) and mf["ci_high"] == pytest.approx(1.0)
    d = res["macro_f1_difference_final_minus_reference"]
    assert d["estimate"] == pytest.approx(0.0)


def test_bootstrap_preserves_class_support():
    # Each stratified replicate must keep the exact per-class support; we check indirectly:
    # a class with one unique error pattern cannot vanish, so reliable set stays constant.
    y, pf, pr = _toy()
    res = stratified_bootstrap(y, pf, pr, 3, replicates=50, seed=7, confidence=0.95)
    assert set(res["per_class_f1"].keys()) == {"0", "1", "2"}
    assert all(v["reliable"] for v in res["per_class_f1"].values())  # all 3 classes >= 30 rows


# ---------------------------------------------------------------------------
# Tiny-class recall intervals
# ---------------------------------------------------------------------------
def test_tiny_class_recall_intervals():
    y = np.array([0] * 50 + [1] * 7 + [2] * 4)
    pred = y.copy()
    pred[50:53] = 0  # 3 of 7 Infiltration-like rows misclassified -> recall 4/7
    names = ["BENIGN", "Infiltration", "Heartbleed"]
    out = tiny_class_recall_intervals(y, pred, 3, names, min_support=30)
    assert {t["class"] for t in out} == {"Infiltration", "Heartbleed"}  # BENIGN has 50 >= 30
    inf = next(t for t in out if t["class"] == "Infiltration")
    assert inf["detected"] == 4 and inf["support"] == 7
    assert inf["recall_ci_low"] <= 4 / 7 <= inf["recall_ci_high"]
