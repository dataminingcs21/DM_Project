"""Step 29 (v2): pre-registered statistics on the single test-set evaluation (docs/protocol.md section 10).

This script reads **only** the arrays already saved by ``scripts/24_final_test.py``
(``y_test.npy``, ``pred_final.npy``, ``pred_reference.npy``) and the class list from the saved
final pipeline.  It **never** loads the dataset, refits a model or reads the test set again, so it
respects the single-read rule.  Every number is derived from the stored predictions.

It produces the statistics that the protocol pre-registered but the first evaluation did not emit:

  * stratified bootstrap 95 % CIs (1000 replicates, seed 42) for macro F1, reliable macro F1,
    balanced accuracy, MCC and every per-class F1;
  * McNemar's test of the final model vs the Decision-Tree reference on the paired predictions;
  * a paired bootstrap CI of the macro-F1 difference (final - reference);
  * Clopper-Pearson exact 95 % intervals on the recall of the tiny classes
    (Heartbleed, SQL Injection, Infiltration).

Usage:
    python scripts/29_test_statistics.py
    python scripts/29_test_statistics.py --replicates 2000 --seed 42

Outputs (reports/v2/final_test/): statistics.json, statistics.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np  # noqa: E402

from config import settings  # noqa: E402
from nids.evaluation.test_statistics import (  # noqa: E402
    mcnemar_test,
    stratified_bootstrap,
    tiny_class_recall_intervals,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def rel_to_repo(path: Path) -> str:
    """Repo-relative, forward-slashed display path (never an absolute C:\\Users\\... path)."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:  # pragma: no cover - path outside the repo
        return path.as_posix()


def load_class_names(final_test_dir: Path, pipeline_json: Path, n_classes: int) -> list[str]:
    """Class names in code order, from the saved final pipeline metadata (committed)."""
    if pipeline_json.is_file():
        classes = json.loads(pipeline_json.read_text(encoding="utf-8")).get("classes")
        if classes and len(classes) == n_classes:
            return list(classes)
    # Fallback: reconstruct the alphabetical code order from final_test.json per-class supports.
    ft = final_test_dir / "final_test.json"
    if ft.is_file():
        classes = sorted(row["class"] for row in json.loads(ft.read_text(encoding="utf-8"))["per_class"])
        if len(classes) == n_classes:
            return classes
    return [str(i) for i in range(n_classes)]


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def ci_cell(entry: dict, digits: int = 4) -> str:
    return f"{fmt(entry['estimate'], digits)} [{fmt(entry['ci_low'], digits)}, {fmt(entry['ci_high'], digits)}]"


def build_markdown(report: dict, out_dir: Path) -> str:
    h = report["bootstrap"]["headline"]
    md = [
        "# Test-set statistics (v2, task A6 — pre-registered, docs/protocol.md section 10)",
        "",
        f"Computed from the saved predictions in `{rel_to_repo(out_dir)}` only "
        f"(`y_test.npy`, `pred_final.npy`, `pred_reference.npy`); the test set is **not** read again and "
        f"no model is refitted. Final model: **{report['final_model']}**; reference: "
        f"**{report['reference_model']}**. Bootstrap: {report['bootstrap']['replicates']} stratified "
        f"replicates, seed {report['bootstrap']['seed']}, 95 % percentile intervals.",
        "",
        "## 1. Headline metrics with 95 % bootstrap CIs (final model)",
        "",
        "| metric | estimate [95 % CI] |",
        "|---|---|",
        f"| macro F1 (all 15 classes) | {ci_cell(h['macro_f1'])} |",
        f"| reliable macro F1 (12 classes) | {ci_cell(h['reliable_macro_f1'])} |",
        f"| balanced accuracy | {ci_cell(h['balanced_accuracy'])} |",
        f"| MCC | {ci_cell(h['mcc'])} |",
        "",
        "## 2. Per-class F1 with 95 % bootstrap CIs (final model)",
        "",
        "| class | F1 [95 % CI] | reliable |",
        "|---|---|---|",
    ]
    pc = report["bootstrap"]["per_class_f1"]
    for name, e in sorted(pc.items(), key=lambda kv: kv[1]["estimate"], reverse=True):
        md.append(f"| {name} | {ci_cell(e)} | {'yes' if e['reliable'] else 'no'} |")
    mc = report["mcnemar_final_vs_reference"]
    d = report["bootstrap"]["macro_f1_difference_final_minus_reference"]
    md += [
        "",
        "## 3. Final model vs Decision-Tree reference",
        "",
        f"**McNemar's test** ({mc['method']}): discordant pairs "
        f"b = {mc['b_final_wrong_ref_right']} (final wrong, reference right), "
        f"c = {mc['c_final_right_ref_wrong']} (final right, reference wrong); "
        f"statistic = {fmt(mc['statistic'], 4)}, p = {fmt(mc['p_value'], 4)}.",
        "",
        f"**Paired bootstrap of the macro-F1 difference** (final - reference): "
        f"{fmt(d['estimate'], 4)} [{fmt(d['ci_low'], 4)}, {fmt(d['ci_high'], 4)}]; "
        f"the interval {'excludes' if d['excludes_zero'] else 'includes'} zero.",
        "",
        "## 4. Tiny classes: exact (Clopper-Pearson) 95 % interval on recall",
        "",
        "| class | detected / support | recall [95 % CI] |",
        "|---|---|---|",
    ]
    for t in report["tiny_class_recall"]:
        md.append(f"| {t['class']} | {t['detected']} / {t['support']} | "
                  f"{fmt(t['recall'], 4)} [{fmt(t['recall_ci_low'], 4)}, {fmt(t['recall_ci_high'], 4)}] |")
    md += ["",
           "*A handful of true rows means the recall of a tiny class is one of a few discrete values; "
           "the exact interval spans almost the whole unit interval and no claim rests on these point values.*",
           ""]
    return "\n".join(md)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=settings.REPORTS_DIR / "v2" / "final_test",
                        help="directory holding y_test.npy / pred_final.npy / pred_reference.npy")
    parser.add_argument("--pipeline-json", type=Path,
                        default=settings.MODELS_DIR / "v2_final" / "final_pipeline.json")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    d: Path = args.dir

    def log(msg: str) -> None:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)

    for name in ("y_test.npy", "pred_final.npy", "pred_reference.npy"):
        if not (d / name).is_file():
            log(f"missing {rel_to_repo(d / name)} - run scripts/24_final_test.py first")
            return 1

    y_test = np.load(d / "y_test.npy")
    pred_final = np.load(d / "pred_final.npy")
    pred_reference = np.load(d / "pred_reference.npy")
    n_classes = int(y_test.max()) + 1
    class_names = load_class_names(d, args.pipeline_json, n_classes)

    ft = d / "final_test.json"
    meta = json.loads(ft.read_text(encoding="utf-8")) if ft.is_file() else {}
    final_model = meta.get("final_model", "final")
    reference_model = meta.get("reference_model", "decision_tree")

    log(f"{len(y_test):,} test rows, {n_classes} classes. Bootstrap: {args.replicates} replicates, seed {args.seed}.")
    boot = stratified_bootstrap(y_test, pred_final, pred_reference, n_classes,
                                class_names=class_names, replicates=args.replicates, seed=args.seed)
    log("bootstrap done; running McNemar and Clopper-Pearson")
    mc = mcnemar_test(y_test, pred_final, pred_reference)
    tiny = tiny_class_recall_intervals(y_test, pred_final, n_classes, class_names)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "docs/protocol.md, section 10",
        "source": {"dir": rel_to_repo(d),
                   "arrays": ["y_test.npy", "pred_final.npy", "pred_reference.npy"],
                   "note": "no dataset read, no model refit; derived from stored predictions only"},
        "final_model": final_model,
        "reference_model": reference_model,
        "n_test": int(len(y_test)),
        "bootstrap": boot,
        "mcnemar_final_vs_reference": mc,
        "tiny_class_recall": tiny,
    }
    (d / "statistics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (d / "statistics.md").write_text(build_markdown(report, d) + "\n", encoding="utf-8")
    log(f"wrote {rel_to_repo(d / 'statistics.json')} and {rel_to_repo(d / 'statistics.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
