"""Tests of nids.explain.shap_engine (task A5): additivity, determinism, and the three views.

Run against small synthetic tree models, so they are fast and need no trained artefact.  The
additivity identity ``base + sum(shap) == predict_proba`` holds exactly for sklearn tree classifiers
(the default TreeExplainer output), which is what these tests assert.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from nids.explain.shap_engine import TreeShapEngine, split_pipeline
from nids.modeling.candidates import build_candidate
from nids.modeling.strategies import BalancedWeights


def _flows(n_per_class=(400, 120, 40), n_features=6, seed=1):
    rng = np.random.default_rng(seed)
    parts = [np.exp(rng.normal(c, 1.0, size=(n, n_features))) for c, n in enumerate(n_per_class)]
    X = pd.DataFrame(np.vstack(parts), columns=[f"F{i}" for i in range(n_features)])
    y = np.repeat(np.arange(len(n_per_class)), n_per_class)
    return X, y


@pytest.fixture(scope="module")
def fitted_rf():
    X, y = _flows()
    model = RandomForestClassifier(n_estimators=12, max_depth=6, random_state=42).fit(X, y)
    return model, X, y


# --------------------------------------------------------------------------- split_pipeline
def test_split_pipeline_unwraps_balanced_weights_and_bare_estimator():
    X, y = _flows()
    bare = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    prep, est = split_pipeline(bare)
    assert prep is None and est is bare

    pipe = build_candidate("decision_tree", "class_weight", list(X.columns), benign_code=0, n_jobs=1).fit(X, y)
    prep2, est2 = split_pipeline(pipe)
    assert prep2 is not None  # the ColumnTransformer
    assert not isinstance(est2, BalancedWeights)  # the inner fitted tree, not the wrapper
    assert hasattr(est2, "classes_")


# --------------------------------------------------------------------------- additivity (the core A5 property)
def test_shap_additivity_holds_for_a_bare_tree_model(fitted_rf):
    model, X, _ = fitted_rf
    engine = TreeShapEngine(model, feature_names=list(X.columns))
    assert engine.additivity_residual(X.iloc[:50]) < 1e-6


def test_shap_additivity_holds_end_to_end_through_the_pipeline():
    X, y = _flows()
    pipe = build_candidate("random_forest", "none", list(X.columns), benign_code=0, n_jobs=1).fit(X, y)
    engine = TreeShapEngine(pipe, class_names=["BENIGN", "a", "b"])
    assert engine.additivity_residual(X.iloc[:40]) < 1e-6
    # the engine explains the transformed feature space (the filter may drop columns)
    assert len(engine.feature_names) >= 1


def test_single_flow_waterfall_reconstructs_the_output(fitted_rf):
    model, X, _ = fitted_rf
    engine = TreeShapEngine(model, feature_names=list(X.columns))
    flow = engine.single_flow(X.iloc[0])
    assert flow["base_value"] + flow["contributions"]["shap_value"].sum() == pytest.approx(flow["output"], abs=1e-6)
    assert 0 <= flow["predicted_index"] < 3
    # contributions are sorted by absolute pull
    pulls = flow["contributions"]["shap_value"].abs().to_numpy()
    assert np.all(np.diff(pulls) <= 1e-12)


# --------------------------------------------------------------------------- determinism (Amendment 1, item 1)
def test_tree_shap_is_deterministic(fitted_rf):
    model, X, _ = fitted_rf
    engine = TreeShapEngine(model, feature_names=list(X.columns))
    assert engine.is_deterministic(X.iloc[:30]) is True


# --------------------------------------------------------------------------- views
def test_global_importance_is_normalised_and_ranked(fitted_rf):
    model, X, _ = fitted_rf
    engine = TreeShapEngine(model, feature_names=list(X.columns))
    g = engine.global_importance(X.iloc[:60])
    assert set(g["feature"]) == set(X.columns)
    assert g["importance"].sum() == pytest.approx(1.0, abs=1e-9)
    assert g["importance"].is_monotonic_decreasing


def test_per_class_importance_shape_and_labels(fitted_rf):
    model, X, _ = fitted_rf
    engine = TreeShapEngine(model, feature_names=list(X.columns), class_names=["BENIGN", "a", "b"])
    table = engine.per_class_importance(X.iloc[:60])
    assert table.shape == (len(X.columns), 3)
    assert list(table.columns) == ["BENIGN", "a", "b"]
    assert (table.to_numpy() >= 0).all()
