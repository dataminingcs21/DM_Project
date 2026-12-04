"""Step 23 (v2): confirmatory cross-validation on the FULL training split (docs/protocol.md, Amendment 3).

5 x 2 RepeatedStratifiedKFold on all 2,017,889 training-split rows, no BENIGN cap. Each finalist
(Random Forest, XGBoost, LightGBM) runs with its S2-chosen imbalance strategy (read from the
screening report; class weighting if that report is absent). No hyper-parameter tuning: the
baseline configurations of ``nids.evaluation.pipeline_benchmark`` are used (Amendment 3, item 1).

Reuses the checkpointed, leak-free ``nids.modeling.screening.run_cv`` with unit row weights, so
every fold is written as soon as it is computed and a stopped run resumes without losing work.
No test row is read.

Selects the single final model (best mean reliable macro F1, tie-break plain macro F1) and records
it in confirmatory_cv.json for the downstream day-split and test-set stages.

Usage:
    python scripts/23_confirmatory_cv.py
    python scripts/23_confirmatory_cv.py --repeats 2 --out reports/v2/confirmatory

Outputs (reports/v2/confirmatory/): confirmatory_cv.md / .json, folds.csv, finalist_tests.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

from config import settings  # noqa: E402
from nids.evaluation.pipeline_benchmark import feature_columns  # noqa: E402
from nids.modeling import screening as S  # noqa: E402
from nids.modeling.candidates import EXCLUDED_FEATURES, FINALISTS  # noqa: E402
from nids.modeling.strategies import DEFAULT_STRATEGY  # noqa: E402
from nids.preprocessing.splitter import stratified_split  # noqa: E402
from nids.utils.io_utils import read_parquet  # noqa: E402

DISPLAY = {"random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
TINY_TEST_SUPPORT = 30  # protocol section 3
FULL_SMOTE_TARGET = 20_000  # full-scale SMOTE target (v1); Amendment 2 scaled it by the sample fraction


def chosen_strategies(screening_json: Path, log) -> dict[str, str]:
    """Each finalist's S2-chosen strategy; fall back to the default if the screening report is absent."""
    strategies = {m: DEFAULT_STRATEGY for m in FINALISTS}
    if screening_json.is_file():
        try:
            decisions = json.loads(screening_json.read_text(encoding="utf-8")).get("s2", {}).get("decisions", {})
            for m in FINALISTS:
                if m in decisions and decisions[m].get("chosen"):
                    strategies[m] = decisions[m]["chosen"]
            log(f"strategies from screening: {strategies}")
            return strategies
        except (ValueError, KeyError) as exc:  # pragma: no cover
            log(f"could not read strategies from {screening_json} ({exc}); using the default")
    else:
        log(f"{screening_json} not found; every finalist uses the default strategy {DEFAULT_STRATEGY!r}")
    return strategies


def load_full_train(repeats: int, n_splits: int = 5) -> S.ScreeningData:
    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, test_idx = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y_all = np.array([code[c] for c in labels], dtype=np.int64)
    test_support = np.bincount(y_all[test_idx], minlength=len(classes))  # counts only; no test feature read
    reliable = [i for i, n in enumerate(test_support) if n >= TINY_TEST_SUPPORT]
    features = [c for c in feature_columns(df) if c not in EXCLUDED_FEATURES]
    X = df.iloc[train_idx][features].reset_index(drop=True)
    del df
    y = y_all[train_idx]
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats, random_state=settings.RANDOM_SEED)
    folds = [(tr, va) for tr, va in rskf.split(np.zeros(len(y)), y)]
    data_fp = S.fingerprint(train_idx, y, features, {"cv": f"{n_splits}x{repeats}", "seed": settings.RANDOM_SEED})
    counts = pd.DataFrame({"class": classes, "train_full": np.bincount(y, minlength=len(classes)),
                           "test_support": test_support})
    return S.ScreeningData(X=X, y=y, weights=np.ones(len(y), dtype=np.float64), classes=classes,
                           benign_code=code[settings.BENIGN_LABEL], features=features, reliable_codes=reliable,
                           folds=folds, data_fingerprint=data_fp, smote_target=FULL_SMOTE_TARGET, benign_fraction=0.25,
                           meta={"counts": counts, "n_splits": n_splits, "repeats": repeats})


def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    cols = list(frame.columns)
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in cols) + "|"]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=2, help="repeats of the 5-fold CV (Amendment 3: 2)")
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / "v2" / "confirmatory")
    parser.add_argument("--screening-json", type=Path, default=settings.REPORTS_DIR / "v2" / "screening" / "screening_report.json")
    parser.add_argument("--max-fold-minutes", type=float, default=120.0)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    strategies = chosen_strategies(args.screening_json, log)
    data = load_full_train(args.repeats)
    log(f"Confirmatory CV: {len(data.y):,} training rows, {len(data.features)} features, "
        f"{data.meta['n_splits']}x{data.meta['repeats']} = {len(data.folds)} folds, BENIGN share "
        f"{np.mean(data.y == data.benign_code):.3f}. No test row is read.")

    runs: dict[str, dict] = {}
    for model in FINALISTS:
        strategy = strategies[model]
        log(f"{DISPLAY[model]} with strategy {strategy!r}")
        runs[model] = S.run_cv(data, model, strategy, out, log, max_fold_minutes=args.max_fold_minutes)

    summary = S.summarize(list(runs.values()))
    feasible = summary[summary["feasible"]].copy()
    folds = pd.DataFrame([{**{k: v for k, v in f.items() if k not in ("config", "fingerprint")},
                           "model": m, "strategy": strategies[m]} for m, r in runs.items() for f in r["folds"]])
    folds.to_csv(out / "folds.csv", index=False)

    # Final-model selection: best mean reliable macro F1, tie-break plain macro F1. Programmatic, no human in the loop.
    ranked = feasible.sort_values(["reliable_macro_f1_corrected_mean", "macro_f1_corrected_mean"], ascending=False)
    selected = ranked.iloc[0]["model"] if len(ranked) else FINALISTS[-1]

    scores = {m: S.fold_scores(runs[m]) for m in feasible["model"]}
    tests = S.compare_to(selected, scores, data.test_train_ratio) if len(scores) > 1 else pd.DataFrame()
    if len(tests):
        tests.to_csv(out / "finalist_tests.csv", index=False)

    view = feasible.assign(model_name=feasible["model"].map(DISPLAY),
                           strategy=feasible["model"].map(strategies))[
        ["model_name", "strategy", "n_folds", "macro_f1_corrected_mean", "macro_f1_corrected_std",
         "reliable_macro_f1_corrected_mean", "reliable_macro_f1_corrected_std", "balanced_accuracy_mean",
         "mcc_corrected_mean", "detection_rate_mean", "false_alarm_rate_mean", "fit_seconds_mean"]].rename(
        columns={"model_name": "model"})

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "docs/protocol.md, Amendment 3 (5x2, no S3 tuning)",
        "cv": f"{data.meta['n_splits']}x{data.meta['repeats']}", "n_folds": len(data.folds),
        "train_rows": int(len(data.y)), "features": data.features, "excluded_features": list(EXCLUDED_FEATURES),
        "strategies": strategies, "smote_target": data.smote_target, "test_train_ratio": data.test_train_ratio,
        "reliable_classes": [data.classes[i] for i in data.reliable_codes],
        "summary": feasible.to_dict(orient="records"), "tests": tests.to_dict(orient="records"),
        "selected_final_model": selected, "selected_strategy": strategies[selected],
        "minutes": round((time.time() - started) / 60, 1),
    }
    (out / "confirmatory_cv.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    md = ["# Confirmatory cross-validation (v2, full data)", "",
          f"Protocol: `docs/protocol.md`, Amendment 3. **{data.meta['n_splits']}x{data.meta['repeats']} "
          f"RepeatedStratifiedKFold** on all **{len(data.y):,}** training-split rows, no BENIGN cap, "
          f"{len(data.features)} features (`Destination Port` excluded). Each finalist uses its S2-chosen imbalance "
          "strategy and the baseline configuration of `nids.evaluation.pipeline_benchmark` (no hyper-parameter "
          "tuning, Amendment 3). The preprocessing is refitted inside every fold. **No test row is read.**", "",
          "## Finalists", "", md_table(view), ""]
    if len(tests):
        tv = tests[["name", "mean_diff", "std_diff", "t", "p", "p_holm"]].copy()
        tv["name"] = tv["name"].map(DISPLAY)
        md += [f"Corrected resampled t-test of each finalist against the selected model "
               f"(**{DISPLAY[selected]}**), Holm over {len(tv)} comparisons:", "", md_table(tv), ""]
    infeasible = summary[~summary["feasible"]]["model"].map(DISPLAY).tolist()
    if infeasible:
        md += [f"Infeasible (a fold over {args.max_fold_minutes:.0f} min): {', '.join(infeasible)}.", ""]
    md += [f"**Selected final model: {DISPLAY[selected]}** with strategy `{strategies[selected]}` "
           "(best mean reliable macro F1; tie-break plain macro F1). This selection, fixed before the test set is "
           "touched, is carried into the day-split and the single test-set evaluation.", "",
           f"Run time {report['minutes']} min (machine not necessarily idle)."]
    (out / "confirmatory_cv.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"Done in {report['minutes']} min. Selected {DISPLAY[selected]} / {strategies[selected]} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
