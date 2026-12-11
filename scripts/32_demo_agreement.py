"""Step 32 (v2): record how often the committed compact demo model agrees with the evaluated v2 model.

The evaluated v2 pipeline (``artifacts/models/v2_final/final_pipeline.joblib``, 266 MB, Random Forest) is
**not** committed. When it is present locally, this script loads it alongside the committed compact demo
model (``demo/demo_model_v2.joblib``), predicts both on a **stratified 20,000-row sample of the TRAINING
split** (the test set is **never** read), and writes the agreement rate into ``demo/demo_model_v2.json``
under ``"agreement_with_v2_final_on_train_sample"`` (plus a companion ``"agreement_sample"`` block that
records the sample size and seed). It retrains nothing and is idempotent.

Both models were fitted on the same integer class codes (``sorted(unique(labels))``) and the same 65
port-free features, so their predictions live in the same label space and are directly comparable.

Usage:
    python scripts/32_demo_agreement.py
    python scripts/32_demo_agreement.py --rows 20000

Exit codes: 0 done (or skipped because the evaluated model is absent); 1 cleaned data / demo model missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from config import settings
from nids.evaluation.pipeline_benchmark import feature_columns
from nids.modeling.candidates import EXCLUDED_FEATURES
from nids.preprocessing.splitter import stratified_split
from nids.utils.io_utils import read_parquet

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_JOBLIB = settings.DEMO_DIR / "demo_model_v2.joblib"
DEMO_JSON = settings.DEMO_DIR / "demo_model_v2.json"
V2_FINAL = settings.ARTIFACTS_DIR / "models" / "v2_final" / "final_pipeline.joblib"


def stratified_subsample(y: np.ndarray, rows: int, seed: int, min_support: int = 30) -> np.ndarray:
    """Indices of a stratified subsample: keep tiny classes whole, sample the rest proportionally."""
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
    parser.add_argument("--rows", type=int, default=20_000, help="approximate stratified sample size (training split)")
    args = parser.parse_args()

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    if not DEMO_JSON.is_file() or not DEMO_JOBLIB.is_file():
        print(f"demo model not found at {DEMO_JOBLIB}; run scripts/30_build_demo_v2.py first")
        return 1

    meta = json.loads(DEMO_JSON.read_text(encoding="utf-8"))

    if not V2_FINAL.is_file():
        log(f"evaluated model absent ({V2_FINAL.relative_to(REPO_ROOT).as_posix()}); nothing to measure, JSON unchanged")
        return 0

    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, _ = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y_all = np.array([code[c] for c in labels], dtype=np.int64)
    features = [c for c in feature_columns(df) if c not in EXCLUDED_FEATURES]

    y_train_full = y_all[train_idx]
    sub = stratified_subsample(y_train_full, args.rows, settings.RANDOM_SEED)
    rows = train_idx[sub]
    X = df.iloc[rows][features].reset_index(drop=True)
    del df
    log(f"comparing demo vs v2_final on {len(sub):,} training-split rows (seed {settings.RANDOM_SEED}); test never read")

    demo = joblib.load(DEMO_JOBLIB)
    final = joblib.load(V2_FINAL)
    pred_demo = np.asarray(demo.predict(X))
    pred_final = np.asarray(final.predict(X))
    agreement = float(np.mean(pred_demo == pred_final))
    log(f"agreement = {agreement:.4f} ({int(np.sum(pred_demo == pred_final)):,}/{len(sub):,})")

    meta["agreement_with_v2_final_on_train_sample"] = round(agreement, 4)
    meta["agreement_sample"] = {
        "rows": int(len(sub)),
        "split": "train",
        "seed": settings.RANDOM_SEED,
        "evaluated_model": "random_forest (artifacts/models/v2_final)",
        "note": "fraction of flows where the compact demo and the evaluated v2 model predict the same class; "
                "the test set is never read",
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }
    DEMO_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"wrote {DEMO_JSON.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
