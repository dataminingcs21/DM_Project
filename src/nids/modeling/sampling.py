"""The screening sample (docs/protocol.md, Amendment 2, item 2).

A stratified fraction of the **training** rows that keeps every class's real share, so the
imbalance seen by the screening models is the one of the full data.  Classes too small to be
divided (fewer than ``whole_below`` rows) are kept whole.  Every row of class *c* then
represents ``full_count_c / sample_count_c`` training rows: that ratio is the prior-correction
weight used when scoring the validation folds.
"""

from __future__ import annotations

import numpy as np

SCREENING_FRACTION = 0.25
WHOLE_BELOW = 120  # 120 x 0.25 = 30, the reliability threshold of protocol section 3


def proportional_sample(
    y: np.ndarray, fraction: float = SCREENING_FRACTION, whole_below: int = WHOLE_BELOW, seed: int = 42
) -> np.ndarray:
    """Sorted positions of the sample: ``round(fraction * n_c)`` rows per class, or all of a class below ``whole_below``."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    chosen = []
    for cls in np.unique(y):
        positions = np.flatnonzero(y == cls)
        if positions.size < whole_below:
            chosen.append(positions)
        else:
            k = max(1, int(round(fraction * positions.size)))
            chosen.append(rng.choice(positions, size=k, replace=False))
    return np.sort(np.concatenate(chosen))


def prior_weights(y_full: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """Weight of each sampled row: ``full_count / sample_count`` of its class."""
    y_full, y_sample = np.asarray(y_full), np.asarray(y_sample)
    n_classes = int(max(y_full.max(), y_sample.max())) + 1
    full = np.bincount(y_full, minlength=n_classes).astype(float)
    sample = np.bincount(y_sample, minlength=n_classes).astype(float)
    if np.any((sample > 0) & (full < sample)):
        raise ValueError("the sample has more rows of a class than the full data")
    ratio = np.divide(full, sample, out=np.zeros_like(full), where=sample > 0)
    return ratio[y_sample]
