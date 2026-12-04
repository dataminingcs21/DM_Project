"""Tests of nids.modeling: screening sample, imbalance strategies, statistics, checkpointed CV."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold

from nids.modeling import screening as S
from nids.modeling.candidates import build_candidate
from nids.modeling.sampling import prior_weights, proportional_sample
from nids.modeling.stats import corrected_ttest, friedman_nemenyi, holm
from nids.modeling.strategies import BalancedWeights, FoldResampler


# --------------------------------------------------------------------------- sampling
class TestProportionalSample:
    y = np.repeat(np.arange(4), [10_000, 2_000, 400, 50])

    def test_large_classes_keep_their_share_and_tiny_classes_stay_whole(self):
        pos = proportional_sample(self.y, fraction=0.25, whole_below=120, seed=42)
        counts = np.bincount(self.y[pos])
        assert counts.tolist() == [2_500, 500, 100, 50]

    def test_positions_are_unique_sorted_and_deterministic(self):
        a = proportional_sample(self.y, 0.25, seed=42)
        b = proportional_sample(self.y, 0.25, seed=42)
        assert np.array_equal(a, b)
        assert np.all(np.diff(a) > 0)
        assert not np.array_equal(a, proportional_sample(self.y, 0.25, seed=1))

    def test_prior_weights_restore_the_full_counts(self):
        pos = proportional_sample(self.y, 0.25, whole_below=120, seed=42)
        w = prior_weights(self.y, self.y[pos])
        assert np.allclose(np.bincount(self.y[pos], weights=w), np.bincount(self.y))
        assert set(np.round(w, 6)) == {4.0, 1.0}

    def test_rejects_a_bad_fraction(self):
        with pytest.raises(ValueError):
            proportional_sample(self.y, 0.0)


# --------------------------------------------------------------------------- strategies
class _Recorder(ClassifierMixin, BaseEstimator):
    """Remembers the sample weights it was fitted with."""

    def fit(self, X, y, sample_weight=None):
        self.weights_ = sample_weight
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_balanced_weights_give_every_class_the_same_total_weight():
    y = np.repeat([0, 1, 2], [900, 90, 10])
    model = BalancedWeights(_Recorder()).fit(np.zeros((len(y), 1)), y)
    totals = np.bincount(y, weights=model.estimator_.weights_)
    assert np.allclose(totals, len(y) / 3)


class TestFoldResampler:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2, 3], [5_000, 800, 60, 3])
    X = rng.normal(size=(len(y), 4)) + y[:, None]

    def test_smote_raises_small_attack_classes_only(self):
        X_out, y_out = FoldResampler("smote", benign_code=0, smote_target=1_000).fit_resample(self.X, self.y)
        assert np.bincount(y_out).tolist() == [5_000, 1_000, 1_000, 1_000]

    def test_k_neighbors_adapts_to_the_smallest_class(self):
        plan, k = FoldResampler("smote", benign_code=0, smote_target=1_000).smote_plan(self.y)
        assert plan == {1: 1_000, 2: 1_000, 3: 1_000}
        assert k == 2  # the 3-row class allows at most 2 neighbours

    def test_undersample_reduces_benign_to_the_fraction(self):
        _, y_out = FoldResampler("undersample", benign_code=0, benign_fraction=0.25).fit_resample(self.X, self.y)
        assert np.bincount(y_out).tolist() == [1_250, 800, 60, 3]

    def test_smote_tomek_never_adds_benign(self):
        _, y_out = FoldResampler("smote_tomek", benign_code=0, smote_target=1_000).fit_resample(self.X, self.y)
        assert np.bincount(y_out)[0] <= 5_000


def _flows(n_per_class=(600, 120, 40)):
    rng = np.random.default_rng(1)
    parts = [np.exp(rng.normal(c, 1.0, size=(n, 6))) for c, n in enumerate(n_per_class)]
    X = pd.DataFrame(np.vstack(parts), columns=[f"F{i}" for i in range(6)])
    y = np.repeat(np.arange(len(n_per_class)), n_per_class)
    return X, y


@pytest.mark.parametrize("strategy", ["none", "class_weight", "undersample", "smote", "smote_tomek"])
def test_resampling_happens_in_fit_only(strategy):
    X, y = _flows()
    pipe = build_candidate("decision_tree", strategy, list(X.columns), benign_code=0, n_jobs=1, smote_target=300)
    pipe.fit(X, y)
    assert len(pipe.predict(X)) == len(X)  # predict never resamples


# --------------------------------------------------------------------------- statistics
def test_corrected_ttest_matches_a_hand_computation():
    a = np.array([0.90, 0.92, 0.91, 0.93, 0.94])
    b = np.array([0.89, 0.90, 0.90, 0.90, 0.92])
    d = a - b
    se = math.sqrt((1 / 5 + 0.25) * d.var(ddof=1))
    out = corrected_ttest(a, b, 0.25)
    assert out["t"] == pytest.approx(d.mean() / se)
    assert out["df"] == 4
    plain_se = math.sqrt(d.var(ddof=1) / 5)
    assert abs(out["t"]) < abs(d.mean() / plain_se)  # the correction is more conservative


def test_corrected_ttest_handles_zero_variance():
    assert corrected_ttest(np.ones(5), np.ones(5), 0.25)["p"] == 1.0
    assert corrected_ttest(np.ones(5), np.zeros(5), 0.25)["p"] == 0.0


def test_holm_adjustment():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.6, 0.9]).max() <= 1.0


def test_friedman_nemenyi_ranks_and_critical_difference():
    scores = np.array([[0.9, 0.8, 0.7]] * 5)
    out = friedman_nemenyi(scores, ["a", "b", "c"])
    assert out["avg_ranks"] == [1.0, 2.0, 3.0]
    assert out["critical_difference"] == pytest.approx(2.343 * math.sqrt(3 * 4 / 30))


# --------------------------------------------------------------------------- decision rule
def test_class_weight_is_kept_without_significant_material_gain():
    base = np.array([0.80, 0.81, 0.80, 0.82, 0.81])
    scores = {"class_weight": base, "smote": base + 0.002, "none": base - 0.01}
    assert S.decide_strategy(scores, 0.25)["chosen"] == "class_weight"


def test_a_clearly_better_strategy_wins_and_the_simpler_wins_a_near_tie():
    base = np.array([0.80, 0.81, 0.80, 0.82, 0.81])
    scores = {"class_weight": base,
              "undersample": base + np.array([0.050, 0.051, 0.049, 0.050, 0.052]),
              "smote": base + np.array([0.052, 0.053, 0.051, 0.052, 0.054])}
    decision = S.decide_strategy(scores, 0.25)
    assert decision["chosen"] == "undersample"  # smote is best by 0.002, undersample is simpler


# --------------------------------------------------------------------------- checkpointed CV
def _data(X, y):
    skf = StratifiedKFold(3, shuffle=True, random_state=42)
    return S.ScreeningData(X=X, y=y, weights=np.ones(len(y)), classes=["BENIGN", "a", "b"], benign_code=0,
                           features=list(X.columns), reliable_codes=[0, 1, 2],
                           folds=list(skf.split(np.zeros(len(y)), y)), data_fingerprint="test", smote_target=300)


def test_run_cv_resumes_from_checkpoints(tmp_path):
    X, y = _flows()
    data = _data(X, y)
    first = S.run_cv(data, "decision_tree", "class_weight", tmp_path, log=lambda m: None)
    messages = []
    second = S.run_cv(data, "decision_tree", "class_weight", tmp_path, log=messages.append)
    assert all("resumed" in m for m in messages) and len(messages) == 3
    assert np.array_equal(first["oof"], second["oof"])
    assert (first["oof"] >= 0).all()


def test_a_changed_configuration_is_not_resumed(tmp_path):
    X, y = _flows()
    data = _data(X, y)
    S.run_cv(data, "decision_tree", "class_weight", tmp_path, log=lambda m: None)
    data.data_fingerprint = "other"
    messages = []
    S.run_cv(data, "decision_tree", "class_weight", tmp_path, log=messages.append)
    assert not any("resumed" in m for m in messages)


def test_a_too_slow_fold_marks_the_run_infeasible(tmp_path):
    X, y = _flows()
    run = S.run_cv(_data(X, y), "decision_tree", "none", tmp_path, log=lambda m: None, max_fold_minutes=0.0)
    assert run["feasible"] is False and len(run["folds"]) == 1
