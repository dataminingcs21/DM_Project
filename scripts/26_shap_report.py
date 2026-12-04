"""Step 26 (v2, task A5): apply the tree SHAP engine to the saved final model and write the figures.

Loads the fitted final pipeline saved by scripts/24_final_test.py, explains a stratified sample of
training rows (global + per-class importance), and a few representative single flows (waterfalls), then
writes CSVs, JSON and PNGs for the report and the app. Records the additivity residual and the
determinism check as evidence (task A5 properties).

Explaining training rows keeps the test set's single use intact (it was read once, in step 24).

Usage:
    python scripts/26_shap_report.py
    python scripts/26_shap_report.py --sample 2000 --top 20

Outputs (reports/v2/shap/): shap_report.json, global_importance.csv, per_class_importance.csv,
figures/global_importance.png, figures/per_class_heatmap.png, figures/waterfall_*.png
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import settings  # noqa: E402
from nids.evaluation.pipeline_benchmark import feature_columns  # noqa: E402
from nids.explain.shap_engine import TreeShapEngine  # noqa: E402
from nids.modeling.candidates import EXCLUDED_FEATURES  # noqa: E402
from nids.modeling.sampling import proportional_sample  # noqa: E402
from nids.preprocessing.splitter import stratified_split  # noqa: E402
from nids.utils.io_utils import load_joblib, read_parquet  # noqa: E402

INK, MUTED, ACCENT = "#1f2328", "#8c959f", "#2563eb"


def load_final_model():
    model_dir = settings.MODELS_DIR / "v2_final"
    pipe = load_joblib(model_dir / "final_pipeline.joblib",
                       hint="run scripts/24_final_test.py to fit and save the final model")
    meta = json.loads((model_dir / "final_pipeline.json").read_text(encoding="utf-8"))
    return pipe, meta


def load_explanation_rows(features, sample: int):
    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, _ = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y_train = np.array([code[c] for c in labels], dtype=np.int64)[train_idx]
    fraction = min(1.0, sample / len(train_idx))
    pos = proportional_sample(y_train, fraction=fraction, whole_below=1, seed=settings.RANDOM_SEED)
    X = df.iloc[train_idx[pos]][features].reset_index(drop=True)
    y = y_train[pos]
    del df
    return X, y, classes, code


def bar_figure(frame: pd.DataFrame, path: Path, top: int) -> None:
    view = frame.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(view) + 1.0))
    ax.barh(view["feature"], view["importance"], color=ACCENT, height=0.62)
    ax.set_xlabel("mean |SHAP| (share of total)", color=INK, fontsize=9)
    ax.set_title(f"Global feature importance (SHAP) — top {top}", color=INK, fontsize=11, loc="left")
    ax.tick_params(colors=INK, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heatmap_figure(table: pd.DataFrame, path: Path, top: int) -> None:
    rows = table.sum(axis=1).sort_values(ascending=False).head(top).index
    view = table.loc[rows]
    fig, ax = plt.subplots(figsize=(0.5 * view.shape[1] + 3.5, 0.34 * len(view) + 1.5))
    im = ax.imshow(view.to_numpy(), aspect="auto", cmap="Blues")
    ax.set_xticks(range(view.shape[1]))
    ax.set_xticklabels(view.columns, rotation=45, ha="right", fontsize=7, color=INK)
    ax.set_yticks(range(len(view)))
    ax.set_yticklabels(view.index, fontsize=7, color=INK)
    ax.set_title(f"Per-class feature importance (mean |SHAP|) — top {top} features", color=INK, fontsize=11, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def waterfall_figure(flow: dict, true_class, path: Path, top: int = 12) -> None:
    contrib = flow["contributions"].head(top).iloc[::-1]
    colors = [ACCENT if v >= 0 else "#dc2626" for v in contrib["shap_value"]]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(contrib) + 1.6))
    ax.barh(contrib["feature"], contrib["shap_value"], color=colors, height=0.62)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("SHAP value (push toward the predicted class)", color=INK, fontsize=9)
    ax.set_title(f"Why this flow was flagged: predicted {flow['predicted_class']} (true {true_class})\n"
                 f"base {flow['base_value']:.3f} + sum(SHAP) = output {flow['output']:.3f}",
                 color=INK, fontsize=10, loc="left")
    ax.tick_params(colors=INK, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sample", type=int, default=2000, help="training rows to explain for the global views")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / "v2" / "shap")
    args = parser.parse_args()
    out: Path = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    pipe, meta = load_final_model()
    features = meta.get("features") or [c for c in feature_columns(read_parquet(settings.CLEANED_DATA_FILE))
                                        if c not in EXCLUDED_FEATURES]
    X, y, classes, code = load_explanation_rows(features, args.sample)
    engine = TreeShapEngine(pipe, class_names=classes)
    log(f"Explaining {len(X):,} rows, model {meta.get('model')} / {meta.get('strategy')}, "
        f"{len(engine.feature_names)} transformed features.")

    global_imp = engine.global_importance(X)
    global_imp.to_csv(out / "global_importance.csv", index=False)
    bar_figure(global_imp, out / "figures" / "global_importance.png", args.top)

    per_class = engine.per_class_importance(X)
    per_class.to_csv(out / "per_class_importance.csv")
    heatmap_figure(per_class, out / "figures" / "per_class_heatmap.png", args.top)

    # a few single-flow waterfalls: the first row of a handful of distinct true classes
    waterfalls = []
    seen = []
    for i in range(len(X)):
        c = int(y[i])
        if c in seen:
            continue
        seen.append(c)
        flow = engine.single_flow(X.iloc[i])
        name = classes[c]
        fig_path = out / "figures" / f"waterfall_{name.replace(' ', '_').replace('/', '_')}.png"
        waterfall_figure(flow, name, fig_path)
        waterfalls.append({"true_class": name, "predicted_class": str(flow["predicted_class"]),
                           "base_value": flow["base_value"], "output": flow["output"],
                           "top_features": flow["contributions"].head(8).to_dict(orient="records"),
                           "figure": str(fig_path.relative_to(out))})
        if len(waterfalls) >= 6:
            break

    residual = engine.additivity_residual(X.iloc[:200])
    deterministic = engine.is_deterministic(X.iloc[:100])
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": meta.get("model"), "strategy": meta.get("strategy"),
        "explained_rows": int(len(X)), "transformed_features": engine.feature_names,
        "additivity_residual_max": residual,
        "additivity_note": "max |base + sum(shap) - predict_proba| over 200 rows and all classes "
                            "(probability space); margin-space models fall back to shap's internal check (0.0 = passed).",
        "deterministic": bool(deterministic),
        "global_top": global_imp.head(args.top).to_dict(orient="records"),
        "waterfalls": waterfalls,
    }
    (out / "shap_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log(f"additivity residual {residual:.2e}, deterministic {deterministic}. Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
