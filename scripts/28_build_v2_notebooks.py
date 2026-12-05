"""Step 28 (v2, task C): build and execute the three v2 rebuild notebooks from committed artifacts.

Each notebook reads ONLY small committed files under ``reports/v2/`` (JSON/CSV/PNG) — no dataset, no model,
no training — so they execute from a fresh clone. This script generates them with nbformat and executes
them in place (outputs stored) with nbconvert.

Usage (UTF-8 so the kernel renders the labels/figures cleanly on Windows):
    set PYTHONUTF8=1 && python scripts/28_build_v2_notebooks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

# Every notebook starts with this: resolve the project root whether run from root or from notebooks/.
PREamble = (
    "import json\n"
    "from pathlib import Path\n"
    "import pandas as pd\n"
    "import matplotlib.pyplot as plt\n"
    "from IPython.display import Image, display\n"
    "ROOT = Path.cwd()\n"
    "if not (ROOT / 'reports').exists() and (ROOT.parent / 'reports').exists():\n"
    "    ROOT = ROOT.parent\n"
    "V2 = ROOT / 'reports' / 'v2'\n"
    "def load_json(p):\n"
    "    return json.loads((V2 / p).read_text(encoding='utf-8'))\n"
    "def show(fig_path, width=720):\n"
    "    p = V2 / fig_path\n"
    "    display(Image(filename=str(p), width=width)) if p.exists() else print('missing', p)\n"
)


def nb_eda():
    cells = [
        new_markdown_cell(
            "# 03 — Rebuild EDA: the data the honest numbers rest on\n\n"
            "This notebook reads only committed artifacts under `reports/v2/` — no dataset, no model — so it "
            "runs from a fresh clone. It describes CIC-IDS2017 as the leak-free rebuild (v2) uses it."),
        new_code_cell(PREamble),
        new_markdown_cell(
            "## Class composition and imbalance\n\n"
            "15 classes: BENIGN plus 14 attack types. The imbalance spans ~5 orders of magnitude, which is why an "
            "imbalance strategy is needed and why the three single-/double-digit classes are reported but excluded "
            "from the *reliable* macro-F1."),
        new_code_cell(
            "scr = load_json('screening/screening_report.json')\n"
            "cc = pd.DataFrame(scr['class_counts']).sort_values('train_full', ascending=False)\n"
            "cc = cc.rename(columns={'train_full':'train rows','test_support':'test rows'})\n"
            "cc[['class','train rows','test rows','weight']]"),
        new_code_cell(
            "fig, ax = plt.subplots(figsize=(8,5))\n"
            "ax.barh(cc['class'][::-1], cc['train rows'][::-1], color='#2563eb')\n"
            "ax.set_xscale('log'); ax.set_xlabel('training rows (log scale)')\n"
            "ax.set_title('Class imbalance in the training split'); plt.tight_layout(); plt.show()"),
        new_markdown_cell(
            "## Two structural facts that drive the whole report\n\n"
            "1. **Each attack type occurs in exactly one capture file** — so a random split tests the model on "
            "attacks it has effectively already seen (contamination), and the leave-one-day-out split (notebook 05) "
            "is the honest test.\n"
            "2. **Flows of one attack session are near-duplicates** — a port scan is thousands of near-identical "
            "probes — so a random split places near-duplicate rows on both sides."),
        new_code_cell(
            "reliable = set(scr['reliable_classes'])\n"
            "cc['reliable (>=30 test rows)'] = cc['class'].isin(reliable)\n"
            "print('reliable classes:', len(reliable), '| rare (excluded from reliable macro-F1):', (~cc['class'].isin(reliable)).sum())\n"
            "cc[~cc['class'].isin(reliable)][['class','train rows','test rows']]"),
    ]
    return cells


def nb_pipeline():
    cells = [
        new_markdown_cell(
            "# 04 — Leak-free pipeline and model selection\n\n"
            "How v2 removes the v1 leakage (D1 preprocessing on all rows, D2 selection on the test set, D3 SMOTE "
            "before the split) and how the final model was chosen — all before the test set was touched."),
        new_code_cell(PREamble),
        new_markdown_cell(
            "## The pipeline that cannot leak\n\n"
            "All preprocessing and resampling live in one pipeline, cloned and refitted inside every CV fold:\n\n"
            "1. infinities → missing · 2. median impute · 3. signed log1p · 4. constant + |r|≥0.95 filter · "
            "5. standardise · 6. imbalance handling (fit-time only) · 7. classifier.\n\n"
            "`Destination Port` is excluded on domain grounds (a label-in-disguise shortcut: each attack was staged "
            "against a fixed service)."),
        new_markdown_cell(
            "## Screening — Stage S1 (ranking on a 25 % prior-corrected sample)\n\n"
            "Logistic regression has the **highest balanced accuracy** yet a low macro-F1 — recall bought at ruinous "
            "precision. That is exactly why macro-F1, not balanced accuracy, is the primary metric."),
        new_code_cell(
            "s1 = pd.read_csv(V2 / 'screening' / 's1_summary.csv').sort_values('macro_f1_corrected_mean', ascending=False)\n"
            "s1[['model','macro_f1_corrected_mean','reliable_macro_f1_corrected_mean','balanced_accuracy_mean']]\\\n"
            "  .rename(columns={'macro_f1_corrected_mean':'macro-F1','reliable_macro_f1_corrected_mean':'reliable macro-F1','balanced_accuracy_mean':'balanced acc.'})"),
        new_markdown_cell(
            "## Confirmatory 5×2 CV on the full training split, and the choice\n\n"
            "Selection metric is the reliable macro-F1. The three finalists are a near-tie; note the **inversion** — "
            "the boosters lead on full macro-F1, the random forest on the reliable subset — and the corrected tests "
            "find no significant difference (Holm p ≈ 0.19), so the random forest is selected, defensibly."),
        new_code_cell(
            "conf = load_json('confirmatory/confirmatory_cv.json')\n"
            "rows = [{'model':r['model'],'reliable macro-F1':round(r['reliable_macro_f1_corrected_mean'],4),\n"
            "         'full macro-F1':round(r['macro_f1_corrected_mean'],4),'balanced acc.':round(r['balanced_accuracy_mean'],3),\n"
            "         'selected':'<-' if r['model']==conf['selected_final_model'] else ''} for r in conf['summary']]\n"
            "pd.DataFrame(rows)"),
        new_code_cell(
            "ft = pd.read_csv(V2 / 'confirmatory' / 'finalist_tests.csv')\n"
            "ft[['name','vs','mean_diff','p','p_holm']]"),
        new_markdown_cell(
            "## The single test-set measurement (read once)\n\n"
            "v1 reported macro-F1 > 0.99 from the D1–D3 leakage; leak-free, the same task supports ~0.90."),
        new_code_cell(
            "ft_json = load_json('final_test/final_test.json')\n"
            "fm, rm = ft_json['final_metrics'], ft_json['reference_metrics']\n"
            "keys = ['macro_f1','reliable_macro_f1','weighted_f1','balanced_accuracy','detection_rate','false_alarm_rate']\n"
            "pd.DataFrame({'metric':keys,\n"
            "              ft_json['final_model']:[round(fm[k],4) for k in keys],\n"
            "              ft_json['reference_model']:[round(rm[k],4) for k in keys]})"),
    ]
    return cells


def nb_explain():
    cells = [
        new_markdown_cell(
            "# 05 — Explainability (SHAP + LIME) and the day-split headline\n\n"
            "Two explanation methods over the final model, and the one experiment the dataset's contamination "
            "cannot touch."),
        new_code_cell(PREamble),
        new_markdown_cell(
            "## Exact TreeSHAP\n\n"
            "Additivity `base + Σ(SHAP) = output` holds to ~1e-12 and the explanations are bit-identical across "
            "runs. The model leans on connection-setup/size features; `Destination Port` is absent by design."),
        new_code_cell(
            "sh = load_json('shap/shap_report.json')\n"
            "print('additivity residual:', sh['additivity_residual_max'], '| deterministic:', sh['deterministic'])\n"
            "pd.DataFrame(sh['global_top'])[['feature','importance']].head(10)"),
        new_code_cell("show('shap/figures/global_importance.png'); show('shap/figures/per_class_heatmap.png')"),
        new_markdown_cell(
            "## LIME — a model-agnostic second opinion, reported honestly\n\n"
            "LIME and exact SHAP agree only weakly here (median Spearman ≈ 0.06): the random forest is near-saturated, "
            "so LIME's local linear surrogate is poorly conditioned — a documented LIME limitation. We keep exact "
            "TreeSHAP primary and present LIME as an independent cross-check, not tuned to agree."),
        new_code_cell(
            "lm = load_json('lime/lime_report.json')\n"
            "print('SHAP-vs-LIME Spearman: mean %.3f, median %.3f over %d flows | reproducible: %s'\n"
            "      % (lm['shap_lime_spearman_mean'], lm['shap_lime_spearman_median'], lm['shap_lime_spearman_n'], lm['deterministic']))\n"
            "show('lime/figures/lime_example.png'); show('lime/figures/agreement.png')"),
        new_markdown_cell(
            "## The headline: detecting attacks never seen in training\n\n"
            "Hold out one capture day at a time so its attack types are genuinely unseen. Pooled unseen-attack "
            "detection collapses against the random-split reference — the gap a random split hides. Ranking "
            "(ROC-AUC) survives far better than fixed-threshold detection, so much of the collapse is threshold "
            "transfer, not an inability to separate the classes."),
        new_code_cell(
            "ds = load_json('day_split/day_split_report.json')\n"
            "print('pooled unseen detection: %.1f%%  vs  random-split reference: %.1f%%'\n"
            "      % (100*ds['pooled_detection_unseen'], 100*ds['random_split_reference']['detection_rate']))\n"
            "folds = pd.read_csv(V2 / 'day_split' / 'folds.csv')\n"
            "folds[['held_out','unseen_attacks','detection_rate','roc_auc','average_precision']]\\\n"
            "  .rename(columns={'held_out':'held-out day','unseen_attacks':'unseen attacks','detection_rate':'detection','roc_auc':'ROC-AUC','average_precision':'avg. prec.'})"),
        new_code_cell(
            "pc = pd.read_csv(V2 / 'day_split' / 'per_class.csv').sort_values('detected_unseen')\n"
            "fig, ax = plt.subplots(figsize=(8,5))\n"
            "y = range(len(pc))\n"
            "ax.barh([i+0.2 for i in y], pc['detected_random_split'], height=0.4, color='#10b981', label='seen (random split)')\n"
            "ax.barh([i-0.2 for i in y], pc['detected_unseen'], height=0.4, color='#f43f5e', label='unseen (held-out day)')\n"
            "ax.set_yticks(list(y)); ax.set_yticklabels(pc['class']); ax.set_xlabel('detection rate'); ax.legend()\n"
            "ax.set_title('Detection per attack type: unseen vs seen in training'); plt.tight_layout(); plt.show()"),
        new_markdown_cell(
            "**Honest conclusion.** Recognising attacks you have seen is a different, and much easier, problem than "
            "catching attacks you have not. The random split cannot show this; the day-split, run on training-split "
            "rows only, can — and does."),
    ]
    return cells


NOTEBOOKS = {
    "03_rebuild_eda_v2.ipynb": nb_eda,
    "04_pipeline_confirmatory_v2.ipynb": nb_pipeline,
    "05_explainability_daysplit_v2.ipynb": nb_explain,
}


def main() -> int:
    NB_DIR.mkdir(exist_ok=True)
    for name, builder in NOTEBOOKS.items():
        nb = new_notebook(cells=builder())
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = NB_DIR / name
        print(f"building + executing {name} ...", flush=True)
        NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nbformat.write(nb, path)
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
