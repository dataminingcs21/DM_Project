"""Step 24 (v2, task A6): the single test-set evaluation (docs/protocol.md, sections 7 and 11).

The test split (504,473 rows) is touched **exactly once**, here, by:
  * the selected final pipeline (from reports/v2/confirmatory/confirmatory_cv.json), refitted on the
    whole training split with its S2-chosen imbalance strategy, and
  * the Decision-Tree reference (section 7), the same leak-free pipeline with a decision tree.

The final pipeline is then saved (joblib + metadata) for the app, and the test predictions and
probabilities are saved so every figure and table can be regenerated without reading the test set again.

Honest reporting: whatever the numbers are, they are written as they are. No threshold, feature or
configuration is chosen here; everything was fixed before this script ran.

Usage:
    python scripts/24_final_test.py
    python scripts/24_final_test.py --model lightgbm --strategy class_weight   # override the selection

Outputs (reports/v2/final_test/): final_test.md / .json, per_class.csv, confusion_matrix.csv,
y_test.npy, pred_final.npy, proba_final.npy, pred_reference.npy
Model (artifacts/models/v2_final/): final_pipeline.joblib, final_pipeline.json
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
from sklearn.metrics import (balanced_accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, matthews_corrcoef)

from config import settings  # noqa: E402
from nids.evaluation.pipeline_benchmark import feature_columns  # noqa: E402
from nids.modeling.candidates import EXCLUDED_FEATURES, FINALISTS, build_candidate  # noqa: E402
from nids.modeling.strategies import DEFAULT_STRATEGY  # noqa: E402
from nids.preprocessing.splitter import stratified_split  # noqa: E402
from nids.utils.io_utils import dump_joblib, read_parquet, write_json  # noqa: E402

TINY_TEST_SUPPORT = 30  # protocol section 3
FULL_SMOTE_TARGET = 20_000
REPO_ROOT = Path(__file__).resolve().parents[1]


def rel_to_repo(path: Path) -> str:
    """Repo-relative, forward-slashed display path (never an absolute C:\\Users\\... path)."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:  # pragma: no cover - path outside the repo
        return path.as_posix()


def pick_model(confirmatory_json: Path, override_model: str | None, override_strategy: str | None, log):
    if override_model:
        strategy = override_strategy or DEFAULT_STRATEGY
        log(f"model and strategy overridden on the command line: {override_model} / {strategy}")
        return override_model, strategy, "command-line override"
    if confirmatory_json.is_file():
        try:
            rep = json.loads(confirmatory_json.read_text(encoding="utf-8"))
            model, strategy = rep["selected_final_model"], rep["selected_strategy"]
            log(f"selection from confirmatory CV: {model} / {strategy}")
            return model, strategy, "confirmatory CV (best mean reliable macro F1)"
        except (ValueError, KeyError) as exc:  # pragma: no cover
            log(f"could not read the confirmatory selection ({exc}); falling back to LightGBM / {DEFAULT_STRATEGY}")
    else:
        log(f"{confirmatory_json} not found; falling back to LightGBM / {DEFAULT_STRATEGY}")
    return "lightgbm", DEFAULT_STRATEGY, "fallback (confirmatory CV result unavailable)"


def load_split():
    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, test_idx = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y_all = np.array([code[c] for c in labels], dtype=np.int64)
    features = [c for c in feature_columns(df) if c not in EXCLUDED_FEATURES]
    X_train = df.iloc[train_idx][features].reset_index(drop=True)
    X_test = df.iloc[test_idx][features].reset_index(drop=True)
    del df
    return X_train, y_all[train_idx], X_test, y_all[test_idx], classes, code, features


def evaluate(y_true, pred, classes, reliable_codes, benign_code, weight=None):
    labels = np.arange(len(classes))
    attack, flagged = y_true != benign_code, pred != benign_code
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "reliable_macro_f1": float(f1_score(y_true, pred, labels=reliable_codes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "accuracy": float(np.mean(y_true == pred)),
        "detection_rate": float((attack & flagged).sum() / max(attack.sum(), 1)),
        "false_alarm_rate": float((flagged & ~attack).sum() / max((~attack).sum(), 1)),
    }


def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    cols = list(frame.columns)
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in cols) + "|"]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def render_markdown(report: dict, per_class: pd.DataFrame, out: Path) -> str:
    """Build final_test.md from the report dict (no data access), with a repo-relative path."""
    fm, rm = report["final_metrics"], report["reference_metrics"]
    cmp = pd.DataFrame([
        {"metric": "macro F1 (all 15 classes)", "final": fm["macro_f1"], "decision_tree": rm["macro_f1"]},
        {"metric": "reliable macro F1 (12 classes >= 30 test rows)", "final": fm["reliable_macro_f1"], "decision_tree": rm["reliable_macro_f1"]},
        {"metric": "weighted F1", "final": fm["weighted_f1"], "decision_tree": rm["weighted_f1"]},
        {"metric": "balanced accuracy", "final": fm["balanced_accuracy"], "decision_tree": rm["balanced_accuracy"]},
        {"metric": "MCC", "final": fm["mcc"], "decision_tree": rm["mcc"]},
        {"metric": "accuracy", "final": fm["accuracy"], "decision_tree": rm["accuracy"]},
        {"metric": "attack detection rate", "final": fm["detection_rate"], "decision_tree": rm["detection_rate"]},
        {"metric": "false-alarm rate", "final": fm["false_alarm_rate"], "decision_tree": rm["false_alarm_rate"]},
    ])
    md = ["# Final test-set evaluation (v2, task A6)", "",
          f"Protocol: `docs/protocol.md`, sections 7 and 11. The test split (**{report['n_test']:,}** rows) is read "
          "**once**, by the final pipeline refitted on the whole training split and by the Decision-Tree reference. "
          f"Final model: **{report['final_model']}** with strategy `{report['strategy']}` ({report['selection_reason']}). "
          f"{len(report['features'])} features (`Destination Port` excluded). Numbers are reported as measured.", "",
          "## Headline", "", md_table(cmp), "",
          "`reliable macro F1` leaves out Heartbleed, Sql Injection and Infiltration (fewer than 30 test rows), "
          "whose single-digit supports make their per-class F1 unstable.", "",
          "## Per-class (final model)", "", md_table(per_class[["class", "precision", "recall", "f1", "test_support", "reliable"]], 4), "",
          f"The fitted final pipeline is saved to `artifacts/models/v2_final/` and the test predictions to "
          f"`{rel_to_repo(out)}` (so every figure and table can be regenerated without reading the test set again). "
          "Pre-registered statistics (bootstrap CIs, McNemar, Clopper-Pearson) are in `statistics.md` "
          "(`scripts/29_test_statistics.py`, same predictions).", "",
          f"Final-model fit {report['fit_seconds']} s; total run {report['minutes']} min."]
    return "\n".join(md) + "\n"


def rewrite_md(out: Path, log) -> int:
    """Regenerate final_test.md from the saved final_test.json only (no refit, no test-set read)."""
    report = json.loads((out / "final_test.json").read_text(encoding="utf-8"))
    per_class = pd.DataFrame(report["per_class"])
    (out / "final_test.md").write_text(render_markdown(report, per_class, out), encoding="utf-8")
    log(f"rewrote {rel_to_repo(out / 'final_test.md')} from final_test.json (no data read)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=FINALISTS, default=None)
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / "v2" / "final_test")
    parser.add_argument("--confirmatory-json", type=Path,
                        default=settings.REPORTS_DIR / "v2" / "confirmatory" / "confirmatory_cv.json")
    parser.add_argument("--rewrite-md", action="store_true",
                        help="rebuild final_test.md from the saved final_test.json; no refit, no test-set read")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    if args.rewrite_md:
        return rewrite_md(out, log)

    model_key, strategy, selection_reason = pick_model(args.confirmatory_json, args.model, args.strategy, log)
    X_train, y_train, X_test, y_test, classes, code, features = load_split()
    benign_code = code[settings.BENIGN_LABEL]
    test_support = np.bincount(y_test, minlength=len(classes))
    reliable_codes = [i for i, n in enumerate(test_support) if n >= TINY_TEST_SUPPORT]
    log(f"Train {len(y_train):,} rows, test {len(y_test):,} rows, {len(features)} features. "
        f"Final: {model_key} / {strategy}. Reference: decision_tree.")

    # --- final pipeline: fit on the whole training split, predict the test set ONCE ---
    final = build_candidate(model_key, strategy, features, benign_code, smote_target=FULL_SMOTE_TARGET)
    t0 = time.perf_counter()
    final.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    pred = np.asarray(final.predict(X_test)).astype(np.int16)
    try:
        proba = np.asarray(final.predict_proba(X_test), dtype=np.float32)
    except (AttributeError, ValueError):
        proba = None
    final_metrics = evaluate(y_test, pred, classes, reliable_codes, benign_code)
    log(f"FINAL {model_key}: macro F1 {final_metrics['macro_f1']:.4f}, reliable {final_metrics['reliable_macro_f1']:.4f}, "
        f"detection {final_metrics['detection_rate']:.4f}, false alarms {final_metrics['false_alarm_rate']:.4f}")

    # --- Decision-Tree reference (section 7): same leak-free pipeline, same strategy ---
    ref = build_candidate("decision_tree", strategy, features, benign_code, smote_target=FULL_SMOTE_TARGET)
    ref.fit(X_train, y_train)
    pred_ref = np.asarray(ref.predict(X_test)).astype(np.int16)
    ref_metrics = evaluate(y_test, pred_ref, classes, reliable_codes, benign_code)
    log(f"REFERENCE decision_tree: macro F1 {ref_metrics['macro_f1']:.4f}, reliable {ref_metrics['reliable_macro_f1']:.4f}")

    # --- per-class table ---
    rep = classification_report(y_test, pred, labels=np.arange(len(classes)), target_names=classes,
                                output_dict=True, zero_division=0)
    per_class = pd.DataFrame([{"class": c, "precision": rep[c]["precision"], "recall": rep[c]["recall"],
                               "f1": rep[c]["f1-score"], "test_support": int(rep[c]["support"]),
                               "reliable": code[c] in reliable_codes} for c in classes]).sort_values(
        "test_support", ascending=False)
    per_class.to_csv(out / "per_class.csv", index=False)
    cm = confusion_matrix(y_test, pred, labels=np.arange(len(classes)))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / "confusion_matrix.csv")

    # --- persist predictions and the fitted final pipeline ---
    np.save(out / "y_test.npy", y_test.astype(np.int16))
    np.save(out / "pred_final.npy", pred)
    np.save(out / "pred_reference.npy", pred_ref)
    if proba is not None:
        np.save(out / "proba_final.npy", proba)
    model_dir = settings.MODELS_DIR / "v2_final"
    model_dir.mkdir(parents=True, exist_ok=True)
    dump_joblib(final, model_dir / "final_pipeline.joblib")
    import sklearn
    write_json({
        "model": model_key, "strategy": strategy, "selection_reason": selection_reason,
        "classes": classes, "benign_code": benign_code, "features": features,
        "excluded_features": list(EXCLUDED_FEATURES), "fit_seconds": round(fit_s, 1),
        "trained_on": "full training split (stratified 80/20, seed 42)", "n_train": int(len(y_train)),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__, "note": "imblearn Pipeline; resampling (if any) acts in fit only.",
    }, model_dir / "final_pipeline.json")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "docs/protocol.md, sections 7 and 11; Amendment 3",
        "final_model": model_key, "strategy": strategy, "selection_reason": selection_reason,
        "reference_model": "decision_tree", "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "features": features, "reliable_classes": [classes[i] for i in reliable_codes],
        "final_metrics": final_metrics, "reference_metrics": ref_metrics,
        "per_class": per_class.to_dict(orient="records"), "fit_seconds": round(fit_s, 1),
        "minutes": round((time.time() - started) / 60, 1),
    }
    (out / "final_test.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    (out / "final_test.md").write_text(render_markdown(report, per_class, out), encoding="utf-8")
    log(f"Done in {report['minutes']} min -> {rel_to_repo(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
