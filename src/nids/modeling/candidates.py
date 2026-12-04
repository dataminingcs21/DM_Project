"""One leak-free pipeline per (model, imbalance strategy).

    imblearn.Pipeline([
        ("prep",     ColumnTransformer(inf -> NaN, median, signed log1p, filter, scaler) on the feature columns),
        ("resample", FoldResampler(...)),          # only for undersample / smote / smote_tomek
        ("model",    estimator  |  BalancedWeights(estimator)),
    ])

The whole pipeline is cloned and refitted in every fold, so nothing learned from data has seen
the validation rows.  The model configurations are those of ``nids.evaluation.pipeline_benchmark``
(deterministic LightGBM, Amendment 1).
"""

from __future__ import annotations

from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from config import settings
from nids.evaluation.pipeline_benchmark import make_estimator
from nids.modeling.strategies import RESAMPLING, STRATEGIES, BalancedWeights, FoldResampler
from nids.preprocessing.pipeline_builder import build_pipeline

CANDIDATES = ("dummy", "logistic_regression", "decision_tree", "random_forest", "extra_trees", "xgboost", "lightgbm")
FINALISTS = ("random_forest", "xgboost", "lightgbm")
EXCLUDED_FEATURES = ("Destination Port",)  # protocol section 5
N_JOBS = 6                                 # protocol section 8


def build_candidate(
    model_key: str,
    strategy: str,
    features: list[str],
    benign_code: int,
    seed: int | None = None,
    n_jobs: int = N_JOBS,
    smote_target: int = 5_000,
    benign_fraction: float = 0.25,
) -> Pipeline:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    seed = settings.RANDOM_SEED if seed is None else seed
    prep = ColumnTransformer([("flow", build_pipeline(), list(features))], remainder="drop", verbose_feature_names_out=False)
    prep.set_output(transform="pandas")
    steps = [("prep", prep)]
    if strategy in RESAMPLING:
        steps.append(("resample", FoldResampler(strategy, benign_code=benign_code, smote_target=smote_target,
                                                benign_fraction=benign_fraction, random_state=seed, n_jobs=n_jobs)))
    estimator = make_estimator(model_key, seed=seed, n_jobs=n_jobs)
    steps.append(("model", BalancedWeights(estimator) if strategy == "class_weight" else estimator))
    return Pipeline(steps)
