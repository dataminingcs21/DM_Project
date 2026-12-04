"""Step 22 (v2, task A1): screening on the proportional 25 % sample (docs/protocol.md, Amendment 2).

S1  the 7 candidates with class weighting: ranking, corrected t-tests against the best (Holm),
    descriptive Friedman / Nemenyi diagram.
S2  the 3 finalists x 5 imbalance strategies: corrected t-tests against class weighting (Holm) and
    the pre-registered decision rule per finalist.

Training rows only: the test split is computed (same function and seed as scripts/04) and dropped.
Every fold is checkpointed in reports/v2/screening/runs/; rerunning the script resumes.

Usage:
    python scripts/22_screening.py                       # S1 then S2
    python scripts/22_screening.py --stage s1
    python scripts/22_screening.py --fraction 0.01 --out reports/v2/screening_dryrun   # quick end-to-end check

Outputs (reports/v2/screening/): screening_report.md / .json, s1_summary.csv, s2_summary.csv, folds.csv,
s2_per_class_f1.csv, s1_tests.csv, s2_tests.csv, figures/s1_critical_difference.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from config import settings  # noqa: E402
from nids.evaluation.pipeline_benchmark import feature_columns  # noqa: E402
from nids.modeling import screening as S  # noqa: E402
from nids.modeling.candidates import CANDIDATES, EXCLUDED_FEATURES, FINALISTS  # noqa: E402
from nids.modeling.sampling import WHOLE_BELOW, prior_weights, proportional_sample  # noqa: E402
from nids.modeling.stats import friedman_nemenyi  # noqa: E402
from nids.modeling.strategies import STRATEGIES  # noqa: E402
from nids.preprocessing.splitter import stratified_split  # noqa: E402
from nids.utils.io_utils import read_parquet  # noqa: E402

DISPLAY = {"dummy": "Dummy", "logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
           "random_forest": "Random Forest", "extra_trees": "Extra Trees", "xgboost": "XGBoost", "lightgbm": "LightGBM"}
S1_ORDER = ("dummy", "decision_tree", "extra_trees", "random_forest", "xgboost", "lightgbm", "logistic_regression")
TINY_TEST_SUPPORT = 30  # protocol section 3


def load_screening_data(fraction: float, n_splits: int = 5) -> S.ScreeningData:
    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, test_idx = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y_all = np.array([code[c] for c in labels], dtype=np.int64)
    test_support = np.bincount(y_all[test_idx], minlength=len(classes))  # counts only; no test feature is read
    reliable = [i for i, n in enumerate(test_support) if n >= TINY_TEST_SUPPORT]
    y_train = y_all[train_idx]
    pos = proportional_sample(y_train, fraction=fraction, seed=settings.RANDOM_SEED)
    features = [c for c in feature_columns(df) if c not in EXCLUDED_FEATURES]
    X = df.iloc[train_idx[pos]][features].reset_index(drop=True)
    del df
    y = y_train[pos]
    weights = prior_weights(y_train, y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=settings.RANDOM_SEED)
    folds = [(tr, va) for tr, va in skf.split(np.zeros(len(y)), y)]
    data_fp = S.fingerprint(train_idx[pos], y, features, {"fraction": fraction, "n_splits": n_splits, "seed": settings.RANDOM_SEED})
    counts = pd.DataFrame({"class": classes, "train_full": np.bincount(y_train, minlength=len(classes)),
                           "sample": np.bincount(y, minlength=len(classes)), "test_support": test_support})
    counts["weight"] = (counts["train_full"] / counts["sample"]).round(3)
    return S.ScreeningData(X=X, y=y, weights=weights, classes=classes, benign_code=code[settings.BENIGN_LABEL],
                           features=features, reliable_codes=reliable, folds=folds, data_fingerprint=data_fp,
                           smote_target=int(round(20_000 * fraction)), benign_fraction=0.25,
                           meta={"fraction": fraction, "counts": counts})


def cd_figure(fn: dict, path: Path) -> None:
    """Average ranks on one axis (1 = best) with the Nemenyi critical difference; descriptive only."""
    names, ranks, cd = fn["names"], np.array(fn["avg_ranks"]), fn["critical_difference"]
    order = np.argsort(ranks)
    k = len(names)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * k + 1.6))
    ink, muted = "#1f2328", "#8c959f"
    ax.set_xlim(k + 0.3, 0.7)  # rank 1 (best) on the right
    ax.set_ylim(-0.6, k + 0.4)
    ax.axhline(k - 0.2, color=muted, linewidth=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [k - 0.2, k - 0.05], color=muted, linewidth=1)
        ax.text(r, k + 0.05, str(r), ha="center", va="bottom", fontsize=9, color=ink)
    for row, idx in enumerate(order):
        y = k - 1.0 - row
        ax.plot([ranks[idx], ranks[idx]], [y, k - 0.2], color=muted, linewidth=0.8)
        ax.plot(ranks[idx], y, "o", color=ink, markersize=5)
        ax.text(ranks[idx] - 0.08, y, f"{names[idx]}  {ranks[idx]:.2f}", ha="left", va="center", fontsize=9, color=ink)
    best = ranks[order[0]]
    ax.plot([best, best + cd], [-0.3, -0.3], color=ink, linewidth=2)
    ax.text(best + cd / 2, -0.15, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9, color=ink)
    ax.set_axis_off()
    ax.set_title(f"S1 average rank over {fn['n_blocks']} folds (prior-corrected macro F1) - descriptive only:\n"
                 "folds of one dataset are not independent blocks", fontsize=10, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    cols = list(frame.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---:" if pd.api.types.is_numeric_dtype(frame[c]) else "---" for c in cols) + "|"]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def per_class_f1(data: S.ScreeningData, run: dict) -> pd.Series:
    f1 = f1_score(data.y, run["oof"], labels=np.arange(len(data.classes)), average=None, sample_weight=data.weights, zero_division=0)
    return pd.Series(f1, index=data.classes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", choices=("s1", "s2", "all"), default="all")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / "v2" / "screening")
    args = parser.parse_args()
    out: Path = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    started = time.time()

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    data = load_screening_data(args.fraction)
    counts = data.meta["counts"]
    log(f"Screening sample: {len(data.y):,} training rows ({args.fraction:.0%}, classes < {WHOLE_BELOW} rows kept whole), "
        f"{len(data.features)} features, BENIGN share {np.mean(data.y == data.benign_code):.3f}, SMOTE target {data.smote_target:,}")

    runs: dict[tuple[str, str], dict] = {}
    if args.stage in ("s1", "all"):
        log("S1: 7 candidates, class weighting")
        for key in S1_ORDER:
            runs[(key, "class_weight")] = S.run_cv(data, key, "class_weight", out, log)
    if args.stage in ("s2", "all"):
        log("S2: 3 finalists x 5 strategies")
        for key in FINALISTS:
            for strategy in STRATEGIES:
                runs[(key, strategy)] = S.run_cv(data, key, strategy, out, log)

    summary = S.summarize(list(runs.values()))
    folds = pd.DataFrame([{**{k: v for k, v in f.items() if k not in ("config", "fingerprint")}, "model": m, "strategy": s}
                          for (m, s), r in runs.items() for f in r["folds"]])
    folds.to_csv(out / "folds.csv", index=False)
    report: dict = {"generated_at": datetime.now().isoformat(timespec="seconds"), "protocol": "docs/protocol.md, Amendment 2",
                    "sample_rows": int(len(data.y)), "fraction": args.fraction, "features": data.features,
                    "excluded_features": list(EXCLUDED_FEATURES), "smote_target": data.smote_target,
                    "test_train_ratio": data.test_train_ratio, "class_counts": counts.to_dict(orient="records"),
                    "reliable_classes": [data.classes[i] for i in data.reliable_codes]}
    md = ["# Screening (v2, task A1)", "",
          f"Protocol: `docs/protocol.md`, Amendment 2. Sample: **{len(data.y):,}** training rows, a stratified {args.fraction:.0%} of the "
          f"training split with classes below {WHOLE_BELOW} rows kept whole (BENIGN share {np.mean(data.y == data.benign_code):.1%}, as in the full data). "
          f"{len(data.features)} features (`Destination Port` excluded). `StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds for every run. "
          "No test row is read. Scores are **prior-corrected** (each validation row weighs full count / sample count of its class); "
          "`reliable` leaves out the classes with fewer than 30 test rows (Heartbleed, Sql Injection, Infiltration).", "",
          "## Sample", "", md_table(counts, 3), ""]

    if args.stage in ("s1", "all"):
        s1 = summary[summary["strategy"] == "class_weight"].copy()
        s1 = s1[s1["model"].isin(CANDIDATES)]
        feasible = s1[s1["feasible"]].sort_values("macro_f1_corrected_mean", ascending=False)
        s1.to_csv(out / "s1_summary.csv", index=False)
        scores = {m: S.fold_scores(runs[(m, "class_weight")]) for m in feasible["model"]}
        best = feasible.iloc[0]["model"]
        tests = S.compare_to(best, scores, data.test_train_ratio)
        tests.to_csv(out / "s1_tests.csv", index=False)
        fn = friedman_nemenyi(np.column_stack([scores[m] for m in feasible["model"]]), [DISPLAY[m] for m in feasible["model"]])
        cd_figure(fn, out / "figures" / "s1_critical_difference.png")
        view = feasible[["model", "macro_f1_corrected_mean", "macro_f1_corrected_std", "reliable_macro_f1_corrected_mean",
                         "macro_f1_plain_mean", "balanced_accuracy_mean", "mcc_corrected_mean", "detection_rate_mean",
                         "false_alarm_rate_mean", "fit_seconds_mean"]].copy()
        view["model"] = view["model"].map(DISPLAY)
        t = tests[["name", "mean_diff", "std_diff", "t", "p", "p_holm"]].copy()
        t["name"] = t["name"].map(DISPLAY)
        md += ["## S1 - candidate ranking (class weighting)", "", md_table(view), "",
               f"Corrected resampled t-test of each candidate against the best (**{DISPLAY[best]}**), Holm over {len(t)} comparisons:", "",
               md_table(t), "",
               f"Friedman chi2 = {fn['chi2']:.2f} (p = {fn['p']:.3g}); Nemenyi CD = {fn['critical_difference']:.2f} ranks "
               f"over {fn['n_blocks']} folds. **Descriptive only** (protocol Amendment 1, item 5).", "",
               "![CD diagram](figures/s1_critical_difference.png)", ""]
        infeasible = s1[~s1["feasible"]]["model"].map(DISPLAY).tolist()
        if infeasible:
            md += [f"Infeasible at this scale (a fold over 45 min, Amendment 2 item 7): {', '.join(infeasible)}.", ""]
        report["s1"] = {"summary": s1.to_dict(orient="records"), "tests": tests.to_dict(orient="records"),
                        "friedman_nemenyi": fn, "best": best}

    if args.stage in ("s2", "all"):
        s2 = summary[summary["model"].isin(FINALISTS)].copy()
        s2.to_csv(out / "s2_summary.csv", index=False)
        decisions, all_tests, per_class = {}, [], {}
        md += ["## S2 - imbalance strategy per finalist", "",
               "Decision rule (Amendment 2, item 4): class weighting is kept unless another strategy is significantly better "
               "(corrected t-test, Holm over 4 comparisons, alpha 0.05) **and** gains >= 0.005 prior-corrected macro F1.", ""]
        for key in FINALISTS:
            done = {s: runs[(key, s)] for s in STRATEGIES if runs[(key, s)]["feasible"]}
            scores = {s: S.fold_scores(r) for s, r in done.items()}
            decision = S.decide_strategy(scores, data.test_train_ratio)
            decisions[key] = {"chosen": decision["chosen"], "reason": decision["reason"]}
            tests = decision["tests"].assign(model=key)
            all_tests.append(tests)
            for s, r in done.items():
                per_class[f"{DISPLAY[key]} | {s}"] = per_class_f1(data, r)
            view = s2[s2["model"] == key][["strategy", "macro_f1_corrected_mean", "macro_f1_corrected_std",
                                           "reliable_macro_f1_corrected_mean", "macro_f1_plain_mean", "detection_rate_mean",
                                           "false_alarm_rate_mean", "fit_seconds_mean", "rows_after_resampling_mean"]]
            md += [f"### {DISPLAY[key]}", "", md_table(view), "", md_table(tests[["name", "mean_diff", "std_diff", "t", "p", "p_holm"]]), "",
                   f"**Chosen: `{decision['chosen']}`** - {decision['reason']}.", ""]
        pd.concat(all_tests).to_csv(out / "s2_tests.csv", index=False)
        pc = pd.DataFrame(per_class)
        pc.insert(0, "test_support", counts.set_index("class")["test_support"])
        pc.to_csv(out / "s2_per_class_f1.csv")
        md += ["### Per-class F1 (pooled out-of-fold, prior-corrected)", "", md_table(pc.reset_index().rename(columns={"index": "class"}), 3), ""]
        report["s2"] = {"decisions": decisions, "tests": pd.concat(all_tests).to_dict(orient="records"),
                        "summary": s2.to_dict(orient="records")}

    md += ["Fit times were measured on the protocol's 6 threads and are indicative (the machine was not kept idle during screening)."]
    report["minutes"] = round((time.time() - started) / 60, 1)
    (out / "screening_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out / "screening_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"Done in {report['minutes']} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
