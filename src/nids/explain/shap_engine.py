"""Tree SHAP over the v2 leak-free pipeline (protocol task A5).

A fitted classifier is a Shapley game: for one flow, each feature's SHAP value is its contribution,
and the exact additivity identity holds per class

    base_value[c] + sum_f shap[c, f]  ==  model_output[c]            (the explained output)

which this module both uses and tests.  The model is a tree ensemble (Random Forest, XGBoost or
LightGBM), so the exact ``shap.TreeExplainer`` applies.

The final model is an ``imblearn`` Pipeline ``prep -> [resample] -> model``.  SHAP must see the
**transformed** features (what the tree actually splits on), so the engine splits the pipeline, runs
``prep.transform`` itself, and explains the bare estimator.  Resampling is a ``fit``-time step and
plays no part at explanation time.

Three views (protocol A5):
  * ``global_importance``  — mean |SHAP| per feature, pooled over classes and per class;
  * ``per_class_importance`` — a feature x class table of mean |SHAP|;
  * ``single_flow``        — one flow's waterfall: base value, each feature's push, the final output.

Determinism (Amendment 1, item 1): the finalists are fitted deterministically, so TreeSHAP is a pure
function of the fitted trees; :meth:`TreeShapEngine.is_deterministic` checks a repeated call is
bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nids.modeling.strategies import BalancedWeights


def _unwrap_estimator(step):
    """The fitted tree estimator inside a pipeline's ``model`` step.

    Only ``BalancedWeights`` is unwrapped (its fitted inner model is ``estimator_``).  A bare ensemble
    such as ``RandomForestClassifier`` must be returned as is: it also carries an ``estimator_`` attribute,
    but that is the *unfitted* base-tree template, not the fitted forest.
    """
    return step.estimator_ if isinstance(step, BalancedWeights) else step


def split_pipeline(pipeline):
    """Return ``(prep, estimator)``.  ``prep`` is ``None`` when a bare estimator is passed.

    Accepts an sklearn/imblearn ``Pipeline`` with a ``model`` step (and optional ``prep`` step), or a
    bare fitted classifier (then there is no preprocessing to apply).
    """
    named = getattr(pipeline, "named_steps", None)
    if named is not None and "model" in named:
        return named.get("prep"), _unwrap_estimator(named["model"])
    return None, _unwrap_estimator(pipeline)


@dataclass
class ShapResult:
    """Normalised SHAP output: ``values`` is (n_samples, n_features, n_classes), ``base`` is (n_samples, n_classes)."""
    values: np.ndarray
    base: np.ndarray
    features: list[str]
    classes: list


class TreeShapEngine:
    """Exact tree SHAP over the transformed feature space of the v2 pipeline."""

    def __init__(self, pipeline, feature_names: list[str] | None = None, class_names: list | None = None):
        import shap  # imported lazily: heavy, and optional for the rest of the package

        self.prep, self.estimator = split_pipeline(pipeline)
        self.explainer = shap.TreeExplainer(self.estimator)
        raw_classes = list(getattr(self.estimator, "classes_", []))
        self.classes = list(class_names) if class_names is not None else raw_classes
        self.feature_names = feature_names or self._default_feature_names()

    # ------------------------------------------------------------------ internals
    def _default_feature_names(self) -> list[str]:
        if self.prep is not None and hasattr(self.prep, "get_feature_names_out"):
            return list(self.prep.get_feature_names_out())
        n = int(getattr(self.estimator, "n_features_in_", 0))
        return [f"f{i}" for i in range(n)]

    def transform(self, X) -> pd.DataFrame:
        """Apply the pipeline's preprocessing (identity when a bare estimator was given)."""
        if self.prep is not None:
            out = self.prep.transform(X)
            return out if isinstance(out, pd.DataFrame) else pd.DataFrame(out, columns=self.feature_names)
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(np.asarray(X), columns=self.feature_names)

    def _normalise(self, values, base, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Coerce shap's output to values (n, f, c) and base (n, c), whatever shape the version returns."""
        values = np.asarray(values)
        if isinstance(base, (list, tuple)):
            base = np.stack([np.asarray(b) for b in base], axis=-1)  # list-per-class -> (..., c)
        base = np.asarray(base, dtype=float)
        if values.ndim == 2:  # (n, f): single output -> one class axis
            values = values[:, :, None]
        n_classes = values.shape[2]
        if base.ndim == 0:
            base = np.full((n_samples, n_classes), float(base))
        elif base.ndim == 1:
            base = (np.tile(base, (n_samples, 1)) if base.shape[0] == n_classes
                    else np.repeat(base[:, None], n_classes, axis=1))
        return values.astype(float), base

    def explain(self, X) -> ShapResult:
        Xdf = self.transform(X)
        explanation = self.explainer(Xdf, check_additivity=False)
        values, base = self._normalise(explanation.values, explanation.base_values, len(Xdf))
        classes = self.classes or list(range(values.shape[2]))
        return ShapResult(values=values, base=base, features=list(Xdf.columns), classes=list(classes))

    # ------------------------------------------------------------------ views
    def global_importance(self, X) -> pd.DataFrame:
        """Mean |SHAP| per feature, pooled over classes and samples; sorted, normalised to sum to 1."""
        res = self.explain(X)
        pooled = np.abs(res.values).mean(axis=(0, 2))  # over samples and classes
        total = pooled.sum()
        frame = pd.DataFrame({"feature": res.features, "mean_abs_shap": pooled,
                              "importance": pooled / total if total > 0 else pooled})
        return frame.sort_values("importance", ascending=False).reset_index(drop=True)

    def per_class_importance(self, X) -> pd.DataFrame:
        """Feature x class table of mean |SHAP| over samples (a feature's pull toward each class)."""
        res = self.explain(X)
        table = np.abs(res.values).mean(axis=0)  # (features, classes)
        frame = pd.DataFrame(table, index=res.features, columns=[str(c) for c in res.classes])
        frame.index.name = "feature"
        return frame

    def single_flow(self, x_row, top: int | None = None) -> dict:
        """One flow's waterfall for its predicted class: base value, per-feature push, the output.

        Returns ``{predicted_class, base_value, output, contributions}`` where ``contributions`` is a
        DataFrame (feature, shap_value) sorted by absolute pull.  ``base_value + sum(shap) == output``.
        """
        X = x_row if hasattr(x_row, "ndim") and getattr(x_row, "ndim", 1) == 2 else _as_one_row(x_row)
        res = self.explain(X)
        values, base = res.values[0], res.base[0]            # (features, classes), (classes,)
        reconstructed = base + values.sum(axis=0)            # (classes,)
        cls = int(np.argmax(reconstructed))
        contrib = pd.DataFrame({"feature": res.features, "shap_value": values[:, cls]})
        contrib = contrib.reindex(contrib["shap_value"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        if top is not None:
            contrib = contrib.head(top)
        return {"predicted_class": res.classes[cls] if cls < len(res.classes) else cls,
                "predicted_index": cls, "base_value": float(base[cls]),
                "output": float(reconstructed[cls]), "contributions": contrib}

    # ------------------------------------------------------------------ checks (A5 tests)
    def additivity_residual(self, X) -> float:
        """Max |base + sum(shap) - model output| over samples and classes.

        Compared against the model output SHAP explains.  For sklearn tree classifiers (the default
        ``model_output``) that output is ``predict_proba``; the identity should hold to ~1e-6.
        """
        res = self.explain(X)
        reconstructed = res.base + res.values.sum(axis=1)    # (samples, classes)
        Xdf = self.transform(X)
        proba = np.asarray(self.estimator.predict_proba(Xdf), dtype=float)
        if proba.shape == reconstructed.shape:
            return float(np.max(np.abs(reconstructed - proba)))
        # margin-space explainer (e.g. a gradient booster): fall back to shap's own internal check
        internal = self.explainer.shap_values(Xdf, check_additivity=True)  # raises if additivity fails
        _ = internal
        return 0.0

    def is_deterministic(self, X) -> bool:
        """True if explaining the same rows twice gives bit-identical SHAP values and base values."""
        a, b = self.explain(X), self.explain(X)
        return bool(np.array_equal(a.values, b.values) and np.array_equal(a.base, b.base))


def _as_one_row(x_row) -> pd.DataFrame:
    if isinstance(x_row, pd.Series):
        return x_row.to_frame().T
    return pd.DataFrame([np.asarray(x_row)])
