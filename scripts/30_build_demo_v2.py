"""Step 30 (v2): build the compact demonstration model the Streamlit app serves from a clean clone.

The evaluated v2 system (``artifacts/models/v2_final/final_pipeline.joblib``, a 266 MB Random Forest)
is **not** committed to the repository.  So that the Detection and Inference pages still run from a
fresh clone with no download, this script trains a small stand-in that uses the **same leak-free v2
pipeline** (the 65-feature, port-free preprocessing) and commits it under ``demo/``.

Honesty: this is **not** the evaluated model and its scores are **not** the reported scores.  It is a
compact gradient-boosted stand-in trained on a stratified subsample of the training split, kept under
25 MB.  The reported numbers (``reports/v2/**``) describe the evaluated Random Forest; the test set is
**never** read here.  ``Destination Port`` is excluded exactly as in the evaluated pipeline.

Usage:
    python scripts/30_build_demo_v2.py
    python scripts/30_build_demo_v2.py --rows 500000

Outputs (demo/): demo_model_v2.joblib, demo_model_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from config import settings  # noqa: E402
from nids.evaluation.pipeline_benchmark import feature_columns  # noqa: E402
from nids.modeling.candidates import EXCLUDED_FEATURES  # noqa: E402
from nids.preprocessing.pipeline_builder import build_pipeline  # noqa: E402
from nids.preprocessing.splitter import stratified_split  # noqa: E402
from nids.utils.io_utils import dump_joblib, read_parquet  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_MB = 25.0


def balanced_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = len(y) / (n_classes * counts)
    return w[y]


def subsample(y: np.ndarray, rows: int, seed: int, min_support: int = 30) -> np.ndarray:
    """Stratified subsample of indices: keep tiny classes whole, sample the rest proportionally."""
    if rows >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    frac = rows / len(y)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        take = idx.size if idx.size <= min_support else max(min_support, int(round(idx.size * frac)))
        keep.append(rng.choice(idx, size=min(take, idx.size), replace=False))
    return np.sort(np.concatenate(keep))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=500_000, help="approximate stratified subsample size for speed/size")
    parser.add_argument("--n-estimators", type=int, default=150)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "demo")
    args = parser.parse_args()

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    from xgboost import XGBClassifier

    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, _ = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y_all = np.array([code[c] for c in labels], dtype=np.int64)
    features = [c for c in feature_columns(df) if c not in EXCLUDED_FEATURES]

    y_train_full = y_all[train_idx]
    sub = subsample(y_train_full, args.rows, settings.RANDOM_SEED)
    rows = train_idx[sub]
    X = df.iloc[rows][features].reset_index(drop=True)
    y = y_train_full[sub]
    del df
    log(f"training demo on {len(y):,} rows (subsample of {len(train_idx):,}), {len(features)} features, {len(classes)} classes")

    prep = ColumnTransformer([("flow", build_pipeline(), list(features))], remainder="drop",
                             verbose_feature_names_out=False)
    prep.set_output(transform="pandas")
    model = XGBClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=0.2,
                          tree_method="hist", objective="multi:softprob", num_class=len(classes),
                          random_state=settings.RANDOM_SEED, n_jobs=6, verbosity=0)
    pipe = Pipeline([("prep", prep), ("model", model)])
    log("fitting ...")
    pipe.fit(X, y, model__sample_weight=balanced_weights(y, len(classes)))

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    joblib_path = out / "demo_model_v2.joblib"
    dump_joblib(pipe, joblib_path)
    size_mb = joblib_path.stat().st_size / 1e6
    log(f"saved {joblib_path.name}: {size_mb:.2f} MB")
    if size_mb > MAX_MB:
        log(f"WARNING: {size_mb:.2f} MB exceeds the {MAX_MB} MB budget; lower --n-estimators or --max-depth")

    import sklearn
    import xgboost
    meta = {
        "role": "compact demonstration model committed to the repository",
        "purpose": ("lets the Detection and Inference pages run from a fresh clone with no download; "
                    "a single-model stand-in for the evaluated v2 system"),
        "NOT_the_evaluated_model": True,
        "evaluated_model": "random_forest (artifacts/models/v2_final/, 266 MB, not committed)",
        "evaluated_scores_are_in": ["reports/v2/final_test/final_test.json", "reports/v2/final_test/statistics.json"],
        "model": "xgboost",
        "pipeline": "v2 leak-free pipeline (ColumnTransformer: inf->NaN, median, signed log1p, scaling)",
        "classes": classes,
        "features": features,
        "n_features": len(features),
        "excluded_features": list(EXCLUDED_FEATURES),
        "trained_on": f"stratified subsample of {len(y):,} training-split rows (seed {settings.RANDOM_SEED}); test set never read",
        "params": {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
                   "learning_rate": 0.2, "objective": "multi:softprob"},
        "size_mb": round(size_mb, 2),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }
    (out / "demo_model_v2.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"wrote {(out / 'demo_model_v2.json').name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
