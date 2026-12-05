"""Step 27 (v2, task A5): apply LIME to the saved final model and measure SHAP-vs-LIME agreement.

Loads the fitted final pipeline (scripts/24_final_test.py), explains a stratified sample of training flows
with LIME (original feature space, pipeline as a black box), and for the same flows compares LIME's feature
ranking against exact TreeSHAP (Spearman over the shared features). Two different explanation methods
agreeing is evidence the explanations are trustworthy, not artefacts of one method.

Explaining training rows keeps the test set's single use intact (it was read once, in step 24).

Usage:
    python scripts/27_lime_report.py
    python scripts/27_lime_report.py --flows 20 --num-samples 1500

Outputs (reports/v2/lime/): lime_report.json, figures/lime_example.png, figures/agreement.png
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
from scipy.stats import spearmanr  # noqa: E402

from config import settings  # noqa: E402
from nids.evaluation.pipeline_benchmark import feature_columns  # noqa: E402
from nids.explain.lime_engine import LimeFlowExplainer  # noqa: E402
from nids.explain.shap_engine import TreeShapEngine  # noqa: E402
from nids.modeling.candidates import EXCLUDED_FEATURES  # noqa: E402
from nids.modeling.sampling import proportional_sample  # noqa: E402
from nids.preprocessing.splitter import stratified_split  # noqa: E402
from nids.utils.io_utils import load_joblib, read_parquet  # noqa: E402

INK, MUTED, ACCENT, POS, NEG = "#1f2328", "#8c959f", "#2563eb", "#2563eb", "#dc2626"


def load_final_model():
    model_dir = settings.MODELS_DIR / "v2_final"
    pipe = load_joblib(model_dir / "final_pipeline.joblib",
                       hint="run scripts/24_final_test.py to fit and save the final model")
    meta = json.loads((model_dir / "final_pipeline.json").read_text(encoding="utf-8"))
    return pipe, meta


def load_rows(features, sample: int):
    df = read_parquet(settings.CLEANED_DATA_FILE, hint="run scripts/03_clean_data.py")
    labels = df[settings.LABEL_COLUMN].astype(str).to_numpy()
    train_idx, _ = stratified_split(labels)
    classes = sorted(np.unique(labels).tolist())
    code = {c: i for i, c in enumerate(classes)}
    y = np.array([code[c] for c in labels], dtype=np.int64)[train_idx]
    frac = min(1.0, sample / len(train_idx))
    pos = proportional_sample(y, fraction=frac, whole_below=1, seed=settings.RANDOM_SEED)
    X = df.iloc[train_idx[pos]][features].reset_index(drop=True)
    del df
    return X, y[pos], classes


def lime_figure(res, path: Path) -> None:
    w = res.weights.head(10).iloc[::-1]
    colors = [POS if v >= 0 else NEG for v in w["weight"]]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(w) + 1.4))
    ax.barh(w["feature"].astype(str), w["weight"], color=colors, height=0.62)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("LIME weight (local push toward the predicted class)", color=INK, fontsize=9)
    ax.set_title(f"LIME: why this flow was flagged {res.predicted_class}\n"
                 f"local surrogate R² = {res.local_fidelity:.2f}", color=INK, fontsize=10, loc="left")
    ax.tick_params(colors=INK, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def agreement_figure(rhos, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist([r for r in rhos if np.isfinite(r)], bins=12, color=ACCENT, alpha=0.85)
    ax.axvline(float(np.nanmean(rhos)), color=NEG, linewidth=1.5, label=f"mean {np.nanmean(rhos):.2f}")
    ax.set_xlabel("per-flow Spearman(LIME, SHAP) over shared features", color=INK, fontsize=9)
    ax.set_ylabel("flows", color=INK, fontsize=9)
    ax.set_title("SHAP-vs-LIME agreement", color=INK, fontsize=11, loc="left")
    ax.tick_params(colors=INK, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--flows", type=int, default=20, help="flows to explain for the agreement study")
    parser.add_argument("--num-samples", type=int, default=1500, help="LIME perturbations per flow")
    parser.add_argument("--background", type=int, default=2000, help="training rows for LIME feature statistics")
    parser.add_argument("--out", type=Path, default=settings.REPORTS_DIR / "v2" / "lime")
    args = parser.parse_args()
    out: Path = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    pipe, meta = load_final_model()
    features = meta.get("features") or [c for c in feature_columns(read_parquet(settings.CLEANED_DATA_FILE))
                                        if c not in EXCLUDED_FEATURES]
    X, y, classes = load_rows(features, max(args.background, args.flows * 3))
    background = X.iloc[: args.background]
    lime = LimeFlowExplainer(pipe, training_data=background, feature_names=features,
                             class_names=classes, seed=settings.RANDOM_SEED, num_samples=args.num_samples)
    shap = TreeShapEngine(pipe, class_names=classes)
    shap_base = {_base(f, features): f for f in shap.feature_names}  # transformed name -> original
    log(f"LIME + SHAP on {args.flows} flows, model {meta.get('model')} / {meta.get('strategy')}.")

    # one representative flow per distinct class for the example figure
    rhos, examples, seen = [], [], set()
    for i in range(min(len(X), args.flows)):
        row = X.iloc[i]
        lres = lime.explain_flow(row, num_features=len(features))
        lser = lime.weights_series(row).rename(index=lambda n: n)
        sflow = shap.single_flow(row, top=None)
        s = sflow["contributions"].copy()
        s["base"] = s["feature"].map(lambda f: _base(f, features))
        sser = s.groupby("base")["shap_value"].sum()
        shared = sorted(set(lser.index) & set(sser.index) - {""})
        if len(shared) >= 3:
            rho, _ = spearmanr(lser.reindex(shared).values, sser.reindex(shared).values)
            rhos.append(float(rho))
        cls = classes[int(y[i])]
        if cls not in seen and len(examples) < 6:
            seen.add(cls)
            examples.append({"true_class": cls, "predicted_class": str(lres.predicted_class),
                             "local_fidelity": lres.local_fidelity,
                             "top_features": lres.weights.head(8).to_dict(orient="records")})
            if len(examples) == 1:
                lime_figure(lres, out / "figures" / "lime_example.png")

    rhos_arr = np.array(rhos, dtype=float)
    if len(rhos):
        agreement_figure(rhos_arr, out / "figures" / "agreement.png")
    det = lime.is_deterministic(X.iloc[0])
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": meta.get("model"), "strategy": meta.get("strategy"),
        "flows_explained": int(min(len(X), args.flows)), "num_samples": args.num_samples,
        "deterministic": bool(det),
        "shap_lime_spearman_mean": float(np.nanmean(rhos_arr)) if len(rhos) else None,
        "shap_lime_spearman_median": float(np.nanmedian(rhos_arr)) if len(rhos) else None,
        "shap_lime_spearman_n": int(len(rhos)),
        "mean_local_fidelity": float(np.mean([e["local_fidelity"] for e in examples])) if examples else None,
        "examples": examples,
    }
    (out / "lime_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log(f"SHAP-vs-LIME Spearman mean {report['shap_lime_spearman_mean']}, deterministic {det}. Wrote {out}")
    return 0


def _base(description: str, feature_names) -> str:
    best = ""
    for name in feature_names:
        if name in str(description) and len(name) > len(best):
            best = name
    return best


if __name__ == "__main__":
    sys.exit(main())
