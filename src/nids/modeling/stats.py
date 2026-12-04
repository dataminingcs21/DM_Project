"""Statistics of the protocol (section 10; Amendment 1, item 5).

* ``corrected_ttest``  Nadeau & Bengio (2003) corrected resampled t-test on paired fold scores.  CV
  training sets overlap, so the fold scores are positively correlated and the plain paired t-test
  is too optimistic; the variance term is inflated from ``1/J`` to ``1/J + n_test/n_train``.
* ``holm``             Holm (1979) step-down adjustment of several p-values.
* ``friedman_nemenyi`` average ranks, Friedman's test and the Nemenyi critical difference
  (Demšar, 2006).  Used only as a **descriptive** figure: CV folds of one dataset are not the
  independent blocks the test assumes.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

# Demšar (2006), Table 5(a): Nemenyi q_alpha for alpha = 0.05, k = 2..10 classifiers
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def corrected_ttest(a: np.ndarray, b: np.ndarray, test_train_ratio: float) -> dict[str, float]:
    """Paired comparison of fold scores ``a`` vs ``b`` (same folds).  Positive ``mean_diff`` = ``a`` better."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.ndim != 1 or d.size < 2:
        raise ValueError("need at least 2 paired fold scores")
    j = d.size
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    se = math.sqrt((1.0 / j + test_train_ratio) * var)
    if se == 0.0:
        t, p = (0.0, 1.0) if mean == 0.0 else (math.copysign(math.inf, mean), 0.0)
    else:
        t = mean / se
        p = float(2.0 * stats.t.sf(abs(t), df=j - 1))
    return {"mean_diff": mean, "std_diff": math.sqrt(var), "t": t, "p": p, "df": j - 1, "n_folds": j}


def holm(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (same order as the input), capped at 1."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def friedman_nemenyi(scores: np.ndarray, names: list[str], alpha: float = 0.05) -> dict:
    """``scores``: blocks (folds) x methods, higher is better.  Rank 1 = best."""
    scores = np.asarray(scores, dtype=float)
    n_blocks, k = scores.shape
    if k != len(names):
        raise ValueError("one name per column")
    if alpha != 0.05 or k not in NEMENYI_Q05:
        raise ValueError("Nemenyi q is tabulated here for alpha = 0.05 and 2..10 methods")
    ranks = np.vstack([stats.rankdata(-row) for row in scores])
    avg = ranks.mean(axis=0)
    chi2, p = (stats.friedmanchisquare(*scores.T) if k >= 3 else (float("nan"), float("nan")))
    cd = NEMENYI_Q05[k] * math.sqrt(k * (k + 1) / (6.0 * n_blocks))
    return {"names": list(names), "avg_ranks": avg.tolist(), "chi2": float(chi2), "p": float(p),
            "critical_difference": cd, "n_blocks": n_blocks, "k": k}
