"""Step 21 (v2, task A1): timing probe that decides the size of the confirmatory cross-validation.

Protocol: docs/protocol.md, section 6 "Timing rule".  For each finalist (Random Forest, XGBoost, LightGBM)
the whole leak-free pipeline (raw flow columns -> inf/NaN, median, log1p, filter, scaler -> model) is fitted
**once on the full training split** (2,017,889 rows, no BENIGN cap, Destination Port excluded) with the
protocol's thread count.  The measured time is multiplied by the number of fits of the confirmatory CV and
compared with the wall-clock budget.

What this script deliberately does NOT do
-----------------------------------------
* It reads **no test row**: prediction speed is timed on training rows (cost does not depend on the label).
* It computes **no quality metric**: it produces timings only, so it cannot inform any modelling choice.

Usage:
    python scripts/21_timing_probe.py                       # all three finalists
    python scripts/21_timing_probe.py --models lightgbm     # one model
    python scripts/21_timing_probe.py --rows 200000         # quick dry run on a random slice (writes nothing)

Outputs (reports/v2/timing/): timing_probe.json, timing_probe.md
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

from config import settings
from nids.evaluation.pipeline_benchmark import build_model_pipeline, feature_columns
from nids.preprocessing.splitter import stratified_split
from nids.utils.io_utils import read_parquet

OUT = settings.REPORTS_DIR / "v2" / "timing"
FINALISTS = ("random_forest", "xgboost", "lightgbm")
EXCLUDED = ("Destination Port",)  # protocol section 5
N_JOBS = 6                        # protocol section 8
FOLDS, REPEATS = 5, 3             # protocol section 6, first choice
BUDGET_HOURS = 8.0                # protocol section 6
PREDICT_ROWS = 100_000


class PeakMemory:
    """Sample this process's resident memory every 0.5 s and keep the peak."""

    def __init__(self) -> None:
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            self._stop.wait(0.5)

    def __enter__(self) -> "PeakMemory":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=list(FINALISTS), choices=FINALISTS)
    parser.add_argument("--rows", type=int, default=None, help="random slice of the training rows (dry run; writes nothing)")
    args = parser.parse_args()

    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    target = df[settings.LABEL_COLUMN].astype(str)
    train_idx, _test_idx = stratified_split(target)  # identical to scripts/04 (same seed); test rows are dropped here
    del _test_idx
    train = df.iloc[train_idx].reset_index(drop=True)
    del df
    if args.rows:
        rng = np.random.default_rng(settings.RANDOM_SEED)
        train = train.iloc[np.sort(rng.choice(len(train), size=args.rows, replace=False))].reset_index(drop=True)
    features = [c for c in feature_columns(train) if c not in EXCLUDED]
    y = np.unique(train[settings.LABEL_COLUMN].astype(str), return_inverse=True)[1]
    print(f"Training rows: {len(train):,} | features: {len(features)} (excluded: {', '.join(EXCLUDED)}) | threads: {N_JOBS}")

    rows = []
    for key in args.models:
        pipe = build_model_pipeline(key, features, seed=settings.RANDOM_SEED, n_jobs=N_JOBS)
        print(f"\n{key}: fitting on {len(train):,} rows ...", flush=True)
        with PeakMemory() as mem:
            started = time.perf_counter()
            pipe.fit(train, y)
            fit_s = time.perf_counter() - started
        block = train.iloc[:PREDICT_ROWS]
        started = time.perf_counter()
        pipe.predict(block)
        predict_s = time.perf_counter() - started
        model = pipe.named_steps["model"]
        rows.append(
            {
                "model": key,
                "params": {k: v for k, v in model.get_params().items() if k in ("n_estimators", "max_depth", "num_leaves", "learning_rate", "min_child_samples", "tree_method", "n_jobs")},
                "fit_seconds_full": round(fit_s, 1),
                "predict_seconds_per_100k": round(predict_s * PREDICT_ROWS / len(block), 2),
                "peak_rss_gb": round(mem.peak / 1024**3, 2),
            }
        )
        print(f"{key}: fit {fit_s / 60:.1f} min, predict {rows[-1]['predict_seconds_per_100k']} s / 100k rows, peak RAM {rows[-1]['peak_rss_gb']} GB", flush=True)

    # Projection.  Upper bound: every CV fit costs a full-data fit.  Central: a fold trains on 4/5 of the rows,
    # and tree building is close to linear in rows, so 0.8 x.  Validation predictions: 1/5 of the rows per fit.
    n_fits = FOLDS * REPEATS
    n_train = len(train)
    for r in rows:
        pred_per_fit = r["predict_seconds_per_100k"] * (n_train / FOLDS) / PREDICT_ROWS
        r["cv_hours_upper"] = round(n_fits * (r["fit_seconds_full"] + pred_per_fit) / 3600, 2)
        r["cv_hours_central"] = round(n_fits * (0.8 * r["fit_seconds_full"] + pred_per_fit) / 3600, 2)
        r["final_refit_hours"] = round(r["fit_seconds_full"] / 3600, 2)
    total_upper = round(sum(r["cv_hours_upper"] + r["final_refit_hours"] for r in rows), 2)
    total_central = round(sum(r["cv_hours_central"] + r["final_refit_hours"] for r in rows), 2)
    fits_budget = total_upper <= BUDGET_HOURS

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "docs/protocol.md section 6 (timing rule)",
        "dry_run_rows": args.rows,
        "train_rows": n_train,
        "n_features": len(features),
        "excluded_features": list(EXCLUDED),
        "n_jobs": N_JOBS,
        "cv_plan": {"folds": FOLDS, "repeats": REPEATS, "fits_per_model": n_fits},
        "budget_hours": BUDGET_HOURS,
        "models": rows,
        "total_hours_upper": total_upper,
        "total_hours_central": total_central,
        "fits_budget_with_upper_bound": fits_budget,
        "machine": {
            "cpu": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
            "python": sys.version.split()[0],
        },
        "note": "timings only; no test row read, no quality metric computed",
    }
    if args.rows:
        print("\nDry run: nothing written.")
        print(json.dumps(summary, indent=2))
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing_probe.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Timing probe for the confirmatory cross-validation (task A1)",
        "",
        f"One full-data fit per finalist: {n_train:,} training rows, {len(features)} features (Destination Port excluded), "
        f"{N_JOBS} threads, {summary['machine']['cpu']} ({summary['machine']['logical_cpus']} logical CPUs, {summary['machine']['ram_gb']} GB RAM). "
        "No test row was read and no quality metric was computed.",
        "",
        "| model | fit (min) | predict (s / 100k) | peak RAM (GB) | CV 5x3, central (h) | CV 5x3, upper (h) | final refit (h) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {r['model']} | {r['fit_seconds_full'] / 60:.1f} | {r['predict_seconds_per_100k']} | {r['peak_rss_gb']} | {r['cv_hours_central']} | {r['cv_hours_upper']} | {r['final_refit_hours']} |" for r in rows],
        "",
        f"**Total for all finalists: {total_central} h central, {total_upper} h upper bound; budget {BUDGET_HOURS} h.** "
        + ("The upper bound fits the budget: full data, 5 folds x 3 repeats." if fits_budget else "The upper bound exceeds the budget: apply the fallback order of protocol section 6."),
        "",
        "Central estimate: a fold trains on 4/5 of the rows (0.8 x the full fit). Upper bound: every fit costs a full fit.",
    ]
    (OUT / "timing_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
