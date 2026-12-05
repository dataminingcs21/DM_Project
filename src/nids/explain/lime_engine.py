"""LIME over the v2 leak-free pipeline (protocol task A5, alongside TreeSHAP).

LIME explains one prediction by fitting a sparse *local* linear surrogate to the model's behaviour in a
neighbourhood of the flow, sampled by perturbing its features. Unlike TreeSHAP (exact, global-to-local
Shapley values on the transformed features), LIME is model-agnostic and works in the **original** feature
space, calling the whole fitted pipeline as a black box ``predict_proba``. Having both lets the report show
that two very different explanation methods agree on what drives a decision.

Determinism: LIME perturbs randomly, so a fixed ``seed`` is re-applied before every explanation, making the
weights reproducible (checked by :meth:`LimeFlowExplainer.is_deterministic`).

Local fidelity: the surrogate's own R² (``exp.score``) and its prediction at the flow
(``local_prediction``) measure how well the local linear model matches the pipeline here; both are reported
and unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state


@dataclass
class LimeResult:
    """One flow's LIME explanation. ``weights`` is a DataFrame (feature, weight) sorted by absolute weight."""
    predicted_class: object
    predicted_index: int
    weights: pd.DataFrame
    intercept: float
    local_prediction: float
    local_fidelity: float  # R^2 of the local surrogate (exp.score)


class LimeFlowExplainer:
    """Model-agnostic LIME over the full v2 pipeline, in the original feature space."""

    def __init__(self, pipeline, training_data, feature_names: list[str],
                 class_names: list | None = None, seed: int = 42, num_samples: int = 2000,
                 discretize_continuous: bool = False):
        from lime.lime_tabular import LimeTabularExplainer  # imported lazily: optional dependency

        if not hasattr(pipeline, "predict_proba"):
            raise ValueError("LIME needs a pipeline with predict_proba")
        self.pipeline = pipeline
        self.feature_names = list(feature_names)
        self.seed = int(seed)
        self.num_samples = int(num_samples)
        raw_classes = list(getattr(pipeline, "classes_", []))
        self.class_names = list(class_names) if class_names is not None else raw_classes
        # discretize_continuous defaults to False: CIC-IDS2017 has many near-constant features (flag counts),
        # and LIME's quartile undiscretiser raises a scipy truncnorm domain error when a bin has zero variance.
        self.explainer = LimeTabularExplainer(
            training_data=np.asarray(training_data, dtype=float),
            feature_names=self.feature_names,
            class_names=[str(c) for c in self.class_names] if self.class_names else None,
            mode="classification",
            discretize_continuous=discretize_continuous,
            random_state=self.seed,
        )

    # ------------------------------------------------------------------ internals
    def _predict(self, arr: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(arr), columns=self.feature_names)
        return np.asarray(self.pipeline.predict_proba(frame), dtype=float)

    def _as_row(self, x_row) -> np.ndarray:
        if isinstance(x_row, pd.DataFrame):
            x_row = x_row.iloc[0]
        if isinstance(x_row, pd.Series):
            x_row = x_row.reindex(self.feature_names)
        return np.asarray(x_row, dtype=float).ravel()

    def _reseed(self) -> None:
        """Reset every RNG LIME holds to the fixed seed, so repeated explanations are bit-identical.

        The discretizer keeps its own reference to the explainer's original RandomState, so resetting only
        ``explainer.random_state`` is not enough — the discretizer must be reset to the same fresh state.
        """
        rs = check_random_state(self.seed)
        self.explainer.random_state = rs
        disc = getattr(self.explainer, "discretizer", None)
        if disc is not None and hasattr(disc, "random_state"):
            disc.random_state = rs

    # ------------------------------------------------------------------ explain
    def explain_flow(self, x_row, num_features: int = 10, label: int | None = None) -> LimeResult:
        """Explain one flow for its predicted class (or ``label`` if given)."""
        x = self._as_row(x_row)
        predicted_index = int(np.argmax(self._predict(x.reshape(1, -1))[0]))
        target = predicted_index if label is None else int(label)
        self._reseed()  # bit-identical explanations across calls
        exp = self.explainer.explain_instance(
            x, self._predict, num_features=num_features, labels=(target,), num_samples=self.num_samples)
        pairs = exp.as_list(label=target)  # [(feature_description, weight), ...]
        weights = (pd.DataFrame(pairs, columns=["feature", "weight"])
                   .reindex(pd.Series([w for _, w in pairs]).abs().sort_values(ascending=False).index)
                   .reset_index(drop=True))
        cls = self.class_names[target] if target < len(self.class_names) else target
        return LimeResult(
            predicted_class=cls, predicted_index=target, weights=weights,
            intercept=float(exp.intercept[target]),
            local_prediction=float(np.ravel(exp.local_pred)[0]),
            local_fidelity=float(exp.score),
        )

    def weights_series(self, x_row, label: int | None = None, num_features: int | None = None) -> pd.Series:
        """LIME weights as feature -> weight, keyed by the *original* feature name (for SHAP-vs-LIME agreement)."""
        n = num_features if num_features is not None else len(self.feature_names)
        res = self.explain_flow(x_row, num_features=n, label=label)
        out = {}
        for desc, w in zip(res.weights["feature"], res.weights["weight"]):
            out[self._base_feature(desc)] = out.get(self._base_feature(desc), 0.0) + float(w)
        return pd.Series(out)

    def _base_feature(self, description: str) -> str:
        """LIME labels discretised features like '0.00 < Flow IAT Mean <= 1.50'; recover the feature name."""
        best = ""
        for name in self.feature_names:
            if name in description and len(name) > len(best):
                best = name
        return best or description

    def is_deterministic(self, x_row, num_features: int = 10, atol: float = 1e-6) -> bool:
        """True if explaining the same flow twice is reproducible to numerical precision (fixed seed re-applied).

        LIME fits a local linear surrogate, so with a fixed seed the perturbations are identical but the
        regression can differ in the last floating-point bits (multithreaded BLAS); reproducibility is
        therefore checked to ``atol`` rather than bit-exactly. The selected feature *set* must still match.
        """
        a = self.explain_flow(x_row, num_features=num_features)
        b = self.explain_flow(x_row, num_features=num_features)
        wa = a.weights.set_index("feature")["weight"].sort_index()
        wb = b.weights.set_index("feature")["weight"].sort_index()
        if list(wa.index) != list(wb.index):
            return False
        return bool(np.allclose(wa.values, wb.values, atol=atol) and abs(a.intercept - b.intercept) <= atol)
