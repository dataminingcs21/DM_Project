"""Imbalance strategies (docs/protocol.md, Amendment 1 item 3 and Amendment 2 item 4).

* ``none``         the model as it is
* ``class_weight`` balanced sample weights ``n / (K * n_c)``, computed on each training fold, for every model
                   alike (one definition instead of each library's own ``class_weight`` option)
* ``undersample``  BENIGN reduced to ``benign_fraction`` of its count in the training fold
* ``smote``        every attack class below ``smote_target`` raised to ``smote_target``
* ``smote_tomek``  the same SMOTE, then Tomek links removed

The resamplers implement ``fit_resample`` and sit after the preprocessing in an ``imblearn``
Pipeline, so they run in ``fit`` only: validation and test rows are never resampled.  SMOTE's
``k_neighbors`` is decided inside each fold, ``min(5, smallest oversampled class - 1)`` (protocol
section 8), and BENIGN is never oversampled.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.class_weight import compute_sample_weight

STRATEGIES = ("none", "class_weight", "undersample", "smote", "smote_tomek")
SIMPLICITY = {name: rank for rank, name in enumerate(STRATEGIES)}  # lower = simpler (Amendment 2, item 4)
DEFAULT_STRATEGY = "class_weight"
RESAMPLING = ("undersample", "smote", "smote_tomek")


class BalancedWeights(ClassifierMixin, BaseEstimator):
    """Fit ``estimator`` with balanced sample weights computed on the rows it is fitted on."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        weights = compute_sample_weight("balanced", y)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=weights)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class FoldResampler(BaseEstimator):
    """In-fold resampler for ``undersample``, ``smote`` and ``smote_tomek``.

    ``n_in_`` / ``n_out_`` record the row counts of the last ``fit_resample`` (for the report).
    """

    def __init__(
        self,
        strategy: str = "smote",
        benign_code: int = 0,
        smote_target: int = 5_000,
        benign_fraction: float = 0.25,
        k_max: int = 5,
        random_state: int = 42,
        n_jobs: int = 1,
    ):
        self.strategy = strategy
        self.benign_code = benign_code
        self.smote_target = smote_target
        self.benign_fraction = benign_fraction
        self.k_max = k_max
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):  # imblearn calls fit_resample; fit exists for scikit-learn's step checks
        return self

    def smote_plan(self, y) -> tuple[dict[int, int], int]:
        """Classes to raise ``{code: target}`` and the ``k_neighbors`` to use (0 when nothing is raised)."""
        counts = np.bincount(np.asarray(y))
        plan = {c: int(self.smote_target) for c, n in enumerate(counts) if c != self.benign_code and 0 < n < self.smote_target}
        if not plan:
            return {}, 0
        smallest = min(int(counts[c]) for c in plan)
        if smallest < 2:
            raise ValueError("SMOTE needs at least 2 rows of every class it oversamples")
        return plan, min(self.k_max, smallest - 1)

    def fit_resample(self, X, y):
        from imblearn.combine import SMOTETomek
        from imblearn.over_sampling import SMOTE
        from imblearn.under_sampling import RandomUnderSampler, TomekLinks

        y = np.asarray(y)
        self.n_in_ = int(len(y))
        if self.strategy == "undersample":
            n_benign = int(np.sum(y == self.benign_code))
            target = max(1, int(round(self.benign_fraction * n_benign)))
            sampler = RandomUnderSampler(sampling_strategy={self.benign_code: target}, random_state=self.random_state)
        elif self.strategy in ("smote", "smote_tomek"):
            plan, k = self.smote_plan(y)
            if not plan:
                self.n_out_ = self.n_in_
                return X, y
            smote = SMOTE(sampling_strategy=plan, k_neighbors=k, random_state=self.random_state)
            sampler = smote if self.strategy == "smote" else SMOTETomek(
                smote=smote, tomek=TomekLinks(n_jobs=self.n_jobs), random_state=self.random_state
            )
        else:
            raise ValueError(f"FoldResampler does not handle strategy {self.strategy!r}")
        X_out, y_out = sampler.fit_resample(X, y)
        self.n_out_ = int(len(y_out))
        return X_out, y_out
