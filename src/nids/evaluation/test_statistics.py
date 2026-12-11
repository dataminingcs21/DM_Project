"""Statistical inference on the single test-set evaluation (docs/protocol.md, section 10).

Pure functions of the saved arrays (``y_test``, ``pred_final``, ``pred_reference``): no model,
no data file, no randomness beyond an explicit seed.  They turn the point estimates of
``scripts/24_final_test.py`` into the pre-registered statistics that were missing:

* **Stratified bootstrap confidence intervals** (section 10): resample *within each true class*
  (so every class keeps its exact test support), recompute a metric on each replicate, and take
  the 2.5 / 97.5 percentiles.  Applied to macro F1, reliable macro F1, balanced accuracy, MCC and
  every per-class F1.
* **McNemar's test** of the final model against the reference on the paired predictions: exact
  two-sided binomial when the discordant pairs are few, continuity-corrected chi-square otherwise.
* **Paired bootstrap interval** of the macro-F1 *difference* (final - reference) on the same
  stratified resamples, so the two models are always scored on identical rows.
* **Clopper-Pearson exact interval** on the recall of the tiny classes (Heartbleed, SQL Injection,
  Infiltration), reported as "k of n detected" with an exact 95 % interval.

The metric definitions match ``scripts/24_final_test.py`` exactly (``f1_score`` with
``labels=arange(n_classes)``, ``zero_division=0``; ``balanced_accuracy_score``; ``matthews_corrcoef``),
so the point estimates recomputed here reproduce ``final_test.json`` to the printed digits.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.stats import beta, binomtest, chi2
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

DEFAULT_SEED = 42
DEFAULT_REPLICATES = 1000
TINY_TEST_SUPPORT = 30  # protocol section 3: classes below this are "not reliable"
EXACT_MCNEMAR_MAX = 25  # discordant pairs at or below this -> exact binomial, else chi-square


# ---------------------------------------------------------------------------
# Metric helpers (identical definitions to scripts/24_final_test.py)
# ---------------------------------------------------------------------------
def reliable_codes(y_true: np.ndarray, n_classes: int, min_support: int = TINY_TEST_SUPPORT) -> np.ndarray:
    """Class codes with at least ``min_support`` true rows (the reliable classes)."""
    support = np.bincount(np.asarray(y_true), minlength=n_classes)
    return np.arange(n_classes)[support >= min_support]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=np.arange(n_classes), average="macro", zero_division=0))


def reliable_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, reliable: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=reliable, average="macro", zero_division=0))


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return f1_score(y_true, y_pred, labels=np.arange(n_classes), average=None, zero_division=0)


# ---------------------------------------------------------------------------
# Confusion-matrix fast path (used only inside the bootstrap loop)
#
# These reproduce the sklearn definitions above to machine precision (verified against
# ``f1_score`` / ``balanced_accuracy_score`` / ``matthews_corrcoef`` on the real test set), but
# avoid ~1000 sklearn calls on 500k-row resamples, cutting the bootstrap from minutes to seconds.
# ---------------------------------------------------------------------------
def _confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return np.bincount(y_true * n_classes + y_pred, minlength=n_classes * n_classes).reshape(
        n_classes, n_classes).astype(np.float64)


def _f1_recall_from_cm(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class F1 and recall (zero_division=0), plus the row sums (true support per class)."""
    n = cm.shape[0]
    tp = np.diag(cm)
    col = cm.sum(axis=0)  # predicted per class
    row = cm.sum(axis=1)  # true per class
    prec = np.divide(tp, col, out=np.zeros(n), where=col > 0)
    rec = np.divide(tp, row, out=np.zeros(n), where=row > 0)
    den = prec + rec
    f1 = np.divide(2 * prec * rec, den, out=np.zeros(n), where=den > 0)
    return f1, rec, row


def _mcc_from_cm(cm: np.ndarray) -> float:
    t = cm.sum(axis=1)
    p = cm.sum(axis=0)
    s = cm.sum()
    c = np.trace(cm)
    num = c * s - float(p @ t)
    den = np.sqrt((s * s - float(p @ p)) * (s * s - float(t @ t)))
    return 0.0 if den == 0 else float(num / den)


# ---------------------------------------------------------------------------
# Clopper-Pearson exact binomial interval
# ---------------------------------------------------------------------------
def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided interval for a binomial proportion ``k`` of ``n``.

    Returns ``(low, high)``; by convention ``low = 0`` when ``k == 0`` and ``high = 1`` when
    ``k == n``.  ``n == 0`` gives ``(0.0, 1.0)``.
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return 0.0, 1.0
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return low, high


# ---------------------------------------------------------------------------
# McNemar's test (paired predictions of two classifiers)
# ---------------------------------------------------------------------------
def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """McNemar's test comparing classifier A (final) against B (reference) on paired predictions.

    ``b`` = rows where A is wrong and B is right; ``c`` = rows where A is right and B is wrong.
    Exact two-sided binomial test on ``min(b, c)`` out of ``b + c`` when the discordant count is
    small (<= ``EXACT_MCNEMAR_MAX``); otherwise a continuity-corrected chi-square with 1 d.f.
    """
    a_correct = np.asarray(pred_a) == np.asarray(y_true)
    b_correct = np.asarray(pred_b) == np.asarray(y_true)
    b = int(np.sum(~a_correct & b_correct))  # A wrong, B right
    c = int(np.sum(a_correct & ~b_correct))  # A right, B wrong
    n = b + c
    if n == 0:
        return {"b_final_wrong_ref_right": b, "c_final_right_ref_wrong": c, "n_discordant": 0,
                "method": "degenerate (no discordant pairs)", "statistic": 0.0, "p_value": 1.0}
    if n <= EXACT_MCNEMAR_MAX:
        p = float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
        return {"b_final_wrong_ref_right": b, "c_final_right_ref_wrong": c, "n_discordant": n,
                "method": "exact binomial", "statistic": float(min(b, c)), "p_value": p}
    stat = (abs(b - c) - 1.0) ** 2 / n  # Edwards' continuity correction
    p = float(chi2.sf(stat, df=1))
    return {"b_final_wrong_ref_right": b, "c_final_right_ref_wrong": c, "n_discordant": n,
            "method": "chi-square (continuity-corrected)", "statistic": float(stat), "p_value": p}


# ---------------------------------------------------------------------------
# Stratified bootstrap
# ---------------------------------------------------------------------------
def _class_index_groups(y_true: np.ndarray, n_classes: int) -> list[np.ndarray]:
    return [np.flatnonzero(np.asarray(y_true) == k) for k in range(n_classes)]


def _stratified_resample(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Sample with replacement *within each class*, preserving every class support exactly."""
    parts = [rng.choice(g, size=g.size, replace=True) for g in groups if g.size > 0]
    return np.concatenate(parts)


def _percentile_ci(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = 1.0 - confidence
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def stratified_bootstrap(
    y_true: np.ndarray,
    pred_final: np.ndarray,
    pred_reference: np.ndarray,
    n_classes: int,
    class_names: list[str] | None = None,
    replicates: int = DEFAULT_REPLICATES,
    seed: int = DEFAULT_SEED,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Stratified bootstrap CIs for the final model's headline metrics and per-class F1, plus a
    paired CI of the macro-F1 difference (final - reference) on the same resamples.

    One pass over ``replicates`` resamples computes everything, so the final and reference models
    are always scored on identical rows (the paired difference is exact).
    """
    y_true = np.asarray(y_true)
    pred_final = np.asarray(pred_final)
    pred_reference = np.asarray(pred_reference)
    rel = reliable_codes(y_true, n_classes)
    groups = _class_index_groups(y_true, n_classes)
    rng = np.random.default_rng(seed)

    macro = np.empty(replicates)
    rel_macro = np.empty(replicates)
    bal_acc = np.empty(replicates)
    mcc = np.empty(replicates)
    per_class = np.empty((replicates, n_classes))
    diff_macro = np.empty(replicates)

    for r in range(replicates):
        idx = _stratified_resample(groups, rng)
        yt, pf, pr = y_true[idx], pred_final[idx], pred_reference[idx]
        cm_f = _confusion(yt, pf, n_classes)
        f1_all, rec, row = _f1_recall_from_cm(cm_f)
        per_class[r] = f1_all
        macro[r] = float(f1_all.mean())
        rel_macro[r] = float(f1_all[rel].mean())
        bal_acc[r] = float(rec[row > 0].mean())  # balanced accuracy = mean recall over present classes
        mcc[r] = _mcc_from_cm(cm_f)
        f1_ref, _, _ = _f1_recall_from_cm(_confusion(yt, pr, n_classes))
        diff_macro[r] = macro[r] - float(f1_ref.mean())

    def entry(point: float, samples: np.ndarray) -> dict[str, float]:
        lo, hi = _percentile_ci(samples, confidence)
        return {"estimate": float(point), "ci_low": lo, "ci_high": hi,
                "boot_mean": float(samples.mean()), "boot_std": float(samples.std(ddof=1))}

    names = class_names or [str(i) for i in range(n_classes)]
    f1_point = per_class_f1(y_true, pred_final, n_classes)
    per_class_ci = {
        names[i]: {**entry(float(f1_point[i]), per_class[:, i]), "reliable": bool(i in set(rel.tolist()))}
        for i in range(n_classes)
    }

    diff_point = macro_f1(y_true, pred_final, n_classes) - macro_f1(y_true, pred_reference, n_classes)
    diff_lo, diff_hi = _percentile_ci(diff_macro, confidence)

    return {
        "confidence": confidence,
        "replicates": replicates,
        "seed": seed,
        "resampling": "stratified (within each true class; class supports preserved)",
        "headline": {
            "macro_f1": entry(macro_f1(y_true, pred_final, n_classes), macro),
            "reliable_macro_f1": entry(reliable_macro_f1(y_true, pred_final, rel), rel_macro),
            "balanced_accuracy": entry(balanced_accuracy_score(y_true, pred_final), bal_acc),
            "mcc": entry(matthews_corrcoef(y_true, pred_final), mcc),
        },
        "per_class_f1": per_class_ci,
        "macro_f1_difference_final_minus_reference": {
            "estimate": float(diff_point), "ci_low": diff_lo, "ci_high": diff_hi,
            "boot_mean": float(diff_macro.mean()), "boot_std": float(diff_macro.std(ddof=1)),
            "excludes_zero": bool(diff_lo > 0 or diff_hi < 0),
        },
    }


def tiny_class_recall_intervals(
    y_true: np.ndarray,
    pred_final: np.ndarray,
    n_classes: int,
    class_names: list[str],
    confidence: float = 0.95,
    min_support: int = TINY_TEST_SUPPORT,
) -> list[dict[str, Any]]:
    """Clopper-Pearson exact interval on the recall of every class below ``min_support`` test rows."""
    y_true = np.asarray(y_true)
    pred_final = np.asarray(pred_final)
    support = np.bincount(y_true, minlength=n_classes)
    out = []
    for code in range(n_classes):
        n = int(support[code])
        if n == 0 or n >= min_support:
            continue
        mask = y_true == code
        k = int(np.sum(pred_final[mask] == code))
        lo, hi = clopper_pearson(k, n, confidence)
        out.append({"class": class_names[code], "detected": k, "support": n,
                    "recall": k / n, "recall_ci_low": lo, "recall_ci_high": hi, "confidence": confidence})
    return out
