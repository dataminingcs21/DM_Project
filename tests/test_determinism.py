"""Same seed, same data -> bit-identical results at 6 threads (docs/protocol.md, Amendment 1, item 1).

The SHAP tests (task A5) compare explanations across runs, and the protocol promises that a rerun
reproduces every number.  Both need the finalists to be deterministic under multithreading, which is
not automatic: LightGBM's multithreaded histogram sums can change with the thread schedule unless
``deterministic=True`` and ``force_col_wise=True`` are set.

Each finalist is the full leak-free pipeline (raw columns, with missing and infinite values ->
preprocessing -> model), fitted twice from scratch.  Predictions AND probabilities must be identical
to the last bit (``np.array_equal``, no tolerance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.evaluation import pipeline_benchmark as B

N_JOBS = 6  # the protocol's thread setting for fitting
FINALISTS = ("random_forest", "xgboost", "lightgbm")


@pytest.fixture(scope="module")
def imbalanced_flows() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Synthetic flows: 5 classes, one of them rare, skewed positive features, some NaN and inf."""
    rng = np.random.default_rng(0)
    sizes = {0: 3000, 1: 800, 2: 400, 3: 150, 4: 25}
    features = [f"Feature {i}" for i in range(12)]
    parts, labels = [], []
    for cls, n in sizes.items():
        centre = rng.normal(cls, 1.0, size=len(features))
        parts.append(np.exp(rng.normal(centre, 1.2, size=(n, len(features)))))
        labels.append(np.full(n, cls))
    X = np.vstack(parts)
    X[rng.random(X.shape) < 0.002] = np.nan
    X[rng.random(X.shape) < 0.001] = np.inf
    df = pd.DataFrame(X, columns=features)
    y = np.concatenate(labels)
    order = rng.permutation(len(y))
    return df.iloc[order].reset_index(drop=True), y[order], features


def _fit(key: str, df: pd.DataFrame, y: np.ndarray, features: list[str], seed: int):
    pipe = B.build_model_pipeline(key, features, seed=seed, n_jobs=N_JOBS)
    pipe.fit(df, y)
    return pipe.predict(df), pipe.predict_proba(df)


@pytest.mark.parametrize("key", FINALISTS)
def test_same_seed_gives_bit_identical_results(key, imbalanced_flows):
    df, y, features = imbalanced_flows
    pred_a, proba_a = _fit(key, df, y, features, seed=42)
    pred_b, proba_b = _fit(key, df, y, features, seed=42)
    assert np.array_equal(pred_a, pred_b), f"{key}: predictions differ between two runs with the same seed"
    assert np.array_equal(proba_a, proba_b), f"{key}: probabilities differ between two runs with the same seed"


def test_lightgbm_is_configured_for_determinism():
    model = B.build_model_pipeline("lightgbm", ["x"], n_jobs=N_JOBS).named_steps["model"]
    params = model.get_params()
    assert params["deterministic"] is True
    assert params["force_col_wise"] is True


def test_the_check_is_not_vacuous(imbalanced_flows):
    """A different seed must change the Random Forest, otherwise the equality test above would prove nothing."""
    df, y, features = imbalanced_flows
    _, proba_a = _fit("random_forest", df, y, features, seed=42)
    _, proba_b = _fit("random_forest", df, y, features, seed=7)
    assert not np.array_equal(proba_a, proba_b)
