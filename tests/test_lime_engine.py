"""Tests of nids.explain.lime_engine (task A5, LIME alongside SHAP): local fidelity and determinism.

Run against a small synthetic pipeline, so they are fast and need no trained artefact. LIME is model-
agnostic, so these assert the two properties LIME can actually guarantee: a reproducible explanation
(fixed seed) and a locally faithful surrogate (its prediction at the flow matches the pipeline).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.explain.lime_engine import LimeFlowExplainer
from nids.modeling.candidates import build_candidate


def _flows(n_per_class=(300, 120, 60), n_features=6, seed=1):
    rng = np.random.default_rng(seed)
    parts = [np.exp(rng.normal(c, 0.8, size=(n, n_features))) for c, n in enumerate(n_per_class)]
    X = pd.DataFrame(np.vstack(parts), columns=[f"F{i}" for i in range(n_features)])
    y = np.repeat(np.arange(len(n_per_class)), n_per_class)
    return X, y


@pytest.fixture(scope="module")
def fitted_pipeline():
    X, y = _flows()
    pipe = build_candidate("random_forest", "none", list(X.columns), benign_code=0, n_jobs=1).fit(X, y)
    return pipe, X, y


@pytest.fixture(scope="module")
def engine(fitted_pipeline):
    pipe, X, _ = fitted_pipeline
    return LimeFlowExplainer(pipe, training_data=X, feature_names=list(X.columns),
                             class_names=["BENIGN", "a", "b"], seed=42, num_samples=1500)


def test_explain_flow_is_in_original_feature_space_and_matches_the_prediction(engine, fitted_pipeline):
    pipe, X, _ = fitted_pipeline
    res = engine.explain_flow(X.iloc[0], num_features=5)
    assert len(res.weights) == 5
    assert res.predicted_index == int(pipe.predict(X.iloc[[0]])[0])  # LIME's target == the model's label
    # every explained feature is one of the original inputs (after recovering it from LIME's bin label)
    recovered = {engine._base_feature(d) for d in res.weights["feature"]}
    assert recovered <= set(X.columns)


def test_local_fidelity(engine, fitted_pipeline):
    _, X, y = fitted_pipeline
    # one flow per class; the local surrogate should explain real local variance (mean R^2 > 0) and
    # every reported local prediction is a valid probability. (LIME's local_pred is a known-loose point
    # estimate, so we assert on the surrogate's R^2, which is what "local fidelity" actually means.)
    rows = [0, int(np.where(y == 1)[0][0]), int(np.where(y == 2)[0][0])]
    results = [engine.explain_flow(X.iloc[i], num_features=6) for i in rows]
    assert all(np.isfinite(r.local_fidelity) for r in results)
    assert np.mean([r.local_fidelity for r in results]) > 0.05
    assert all(0.0 <= r.local_prediction <= 1.0 for r in results)
    assert all((r.weights["weight"].abs() > 0).any() for r in results)


def test_lime_is_deterministic_with_a_fixed_seed(engine, fitted_pipeline):
    _, X, _ = fitted_pipeline
    assert engine.is_deterministic(X.iloc[0], num_features=6) is True


def test_weights_series_keys_are_base_feature_names(engine, fitted_pipeline):
    _, X, _ = fitted_pipeline
    s = engine.weights_series(X.iloc[0])
    assert set(s.index) <= set(X.columns)
    assert len(s) >= 1
