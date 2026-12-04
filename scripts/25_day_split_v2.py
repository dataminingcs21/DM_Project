"""Step 25 (v2 headline): leave-one-capture-file-out on the TRAINING split only (docs/protocol.md, Amendment 1 item 4).

v1's day-split held out whole days of the *full* cleaned data, so a held-out day contained test-set
rows. v2 fixes this: the experiment uses **only the 2,017,889 training-split rows**, so it never
reads a test row and is not affected by the test-set contamination of section 2.

* Leave-one-file-out: a binary BENIGN-vs-attack detector is trained on seven capture files and tested
  on the eighth, whose attack types were never seen in training (unseen-attack generalisation).
* Random-split reference: the **same detector on the same rows**, scored by stratified 5-fold CV
  (Amendment 1 item 4 replaced v1's single random split with 5-fold CV).

Port-free feature set and the final model's configuration (from the confirmatory CV selection); no
setting is tuned on day-split results.

Usage:
    python scripts/25_day_split_v2.py
    python scripts/25_day_split_v2.py --model lightgbm --benign-cap 400000

Outputs (reports/v2/day_split/): day_split_report.md / .json, folds.csv, per_class.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import settings
from nids.evaluation.pipeline_benchmark import make_estimator
from nids.experiments import day_split as D
from nids.modeling.candidates import EXCLUDED_FEATURES, FINALISTS
from nids.preprocessing.preprocessor import select_feature_columns
from nids.preprocessing.splitter import stratified_split
from nids.utils.io_utils import read_parquet

PORT = EXCLUDED_FEATURES[0]  # "Destination Port"


def selected_model(confirmatory_json: Path, override: str | None, log) -> str:
    if override:
        return override
    if confirmatory_json.is_file():
        try:
            return json.loads(confirmatory_json.read_text(encoding="utf-8"))["selected_final_model"]
        except (ValueError, KeyError) as exc:  # pragma: no cover
            log(f"could not read the confirmatory selection ({exc}); using LightGBM")
    else:
        log(f"{confirmatory_json} not found; using LightGBM")
    return "lightgbm"


def cv_reference(pool: pd.DataFrame, factory, features, n_splits, seed, log):
    """Stratified n-fold CV of the binary detector on the same (pooled, capped) rows."""
    label = settings.LABEL_COLUMN
    y_bin = (pool[label].to_numpy() != settings.BENIGN_LABEL).astype("int8")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    metrics_rows, flagged_frames = [], []
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(pool)), y_bin), start=1):
        train, test = pool.iloc[tr], pool.iloc[te]
        X_train, X_test, _ = D._prepare(train, test, features)
        model = factory().fit(X_train, (train[label].to_numpy() != settings.BENIGN_LABEL).astype("int8"))
        scores = model.predict_proba(X_test)[:, 1]
        m, per_class = D.evaluate_binary(scores, test[label].to_numpy())
        metrics_rows.append(m)
        flagged_frames.append(per_class.set_index("class")["flagged_share"].rename(f"fold{k}"))
        log(f"  reference fold {k}: detection {m['detection_rate']:.4f}, false alarms {m['false_alarm_rate']:.4f}")
    agg = {key: float(np.mean([r[key] for r in metrics_rows if r[key] is not None]))
           for key in ("detection_rate", "false_alarm_rate", "f1_attack", "roc_auc", "average_precision")}
    flagged = pd.concat(flagged_frames, axis=1).mean(axis=1).rename("detected_random_split")
    return agg, flagged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=None, help="binary detector config (default: confirmatory selection)")
    parser.add_argument("--benign-cap", type=int, default=400_000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / "v2" / "day_split")
    parser.add_argument("--confirmatory-json", type=Path,
                        default=settings.REPORTS_DIR / "v2" / "confirmatory" / "confirmatory_cv.json")
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, _ = stratified_split(labels)
    train_df = df.iloc[train_idx].reset_index(drop=True)
    del df
    if PORT in train_df.columns:
        train_df = train_df.drop(columns=[PORT])  # port-free feature set (protocol section 5)
    model_key = selected_model(args.confirmatory_json, args.model, log)
    seed = settings.RANDOM_SEED

    def factory():
        return make_estimator(model_key, seed=seed, n_jobs=settings.N_JOBS)

    features = select_feature_columns(train_df)
    assert PORT not in features, "Destination Port must be excluded"
    log(f"Day-split on {len(train_df):,} TRAINING-split rows only, model {model_key}, {len(features)} features "
        f"(port-free), BENIGN cap {args.benign_cap:,}.")

    pool = D.cap_benign(train_df, args.benign_cap, seed)  # cap once; both experiments use the same rows
    del train_df
    log(f"Pooled rows after BENIGN cap: {len(pool):,} ({int((pool[settings.LABEL_COLUMN] != settings.BENIGN_LABEL).sum()):,} attacks).")

    folds = D.leave_one_file_out(pool, factory, benign_cap=None)  # pool already capped
    ref_metrics, ref_flagged = cv_reference(pool, factory, features, args.folds, seed, log)

    fold_table = pd.DataFrame([{"held_out": f.held_out,
                                "unseen_attacks": ", ".join(c for c in f.unseen_classes if c != settings.BENIGN_LABEL),
                                **f.metrics} for f in folds])
    fold_table.to_csv(out / "folds.csv", index=False)
    per_class_rows = []
    for f in folds:
        for r in f.per_class.itertuples(index=False):
            if r[0] != settings.BENIGN_LABEL:
                per_class_rows.append({"class": r[0], "held_out_day": f.held_out, "rows": r.rows, "detected_unseen": r.flagged_share})
    per_class = pd.DataFrame(per_class_rows).merge(
        ref_flagged.reset_index().rename(columns={"class": "class"}), on="class", how="left")
    per_class["gap"] = per_class["detected_unseen"] - per_class["detected_random_split"]
    per_class.to_csv(out / "per_class.csv", index=False)

    attack_rows = fold_table["attack_rows"].sum()
    pooled_dr = float((fold_table["detection_rate"] * fold_table["attack_rows"]).sum() / max(attack_rows, 1))

    def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
        cols = list(frame.columns)
        o = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in cols) + "|"]
        for _, r in frame.iterrows():
            o.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(o)

    md = ["# Headline: detecting attacks never seen in training (v2, training split only)", "",
          f"Protocol: `docs/protocol.md`, Amendment 1 item 4. Binary BENIGN-vs-attack detector, model **{model_key}**, "
          f"port-free feature set. The experiment runs on the **{int(pool.shape[0]):,} training-split rows only** "
          "(BENIGN capped, every attack kept), so it reads **no test row** and is not affected by the test-set "
          "contamination of section 2. Each fold holds out one capture file, whose attack types are unseen in training.", "",
          "## Leave-one-capture-file-out", "",
          md_table(fold_table[["held_out", "unseen_attacks", "attack_rows", "detection_rate", "false_alarm_rate",
                               "f1_attack", "roc_auc", "train_rows", "seconds"]]), "",
          f"Pooled over all held-out files, attack flows weighted: detection rate **{pooled_dr:.4f}**.", "",
          f"## Same detector, same rows, stratified {args.folds}-fold CV (the optimistic setting)", "",
          f"Detection rate {ref_metrics['detection_rate']:.4f}, false-alarm rate {ref_metrics['false_alarm_rate']:.4f}, "
          f"F1 {ref_metrics['f1_attack']:.4f}, ROC-AUC {ref_metrics['roc_auc']:.4f} (mean over {args.folds} folds).", "",
          "## Per attack class: unseen vs seen", "",
          "`detected_unseen` = share flagged when the class was never in training; `detected_random_split` = share "
          "flagged under the random split, where the class was in training. The gap is what the random split hides.", "",
          md_table(per_class.sort_values("gap"), 3), ""]
    summary = {"generated_at": datetime.now().isoformat(timespec="seconds"), "model": model_key,
               "benign_cap": args.benign_cap, "folds": fold_table.to_dict(orient="records"),
               "random_split_reference": ref_metrics, "pooled_detection_unseen": pooled_dr,
               "n_training_rows": int(pool.shape[0]), "features": features,
               "minutes": round((time.time() - started) / 60, 1)}
    (out / "day_split_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "day_split_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(md_table(fold_table[["held_out", "detection_rate", "false_alarm_rate", "roc_auc"]]))
    log(f"Pooled unseen detection {pooled_dr:.4f}; random-split reference detection {ref_metrics['detection_rate']:.4f}. "
        f"Done in {summary['minutes']} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
