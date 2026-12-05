# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Dates are ISO-8601.

## [2.0.0] — 2026-12-05 — leak-free rebuild (branch `v2`)

A rebuild of the evaluation with one goal: numbers that are true. v1 reported near-perfect scores that were
inflated by data leakage; v2 removes that leakage by construction, uses the test set exactly once, and
pre-registers every modeling decision. See `docs/report/v2_report.md` for the full account and
`docs/protocol.md` (tag `v2-protocol`) for the pre-registered protocol and its three amendments.

### Added
- **Pre-registered protocol** (`docs/protocol.md`, tag `v2-protocol`) with three dated, numbered amendments,
  each committed before the results it affects.
- **Leak-free pipeline** — all preprocessing and resampling live inside one imbalanced-learn `Pipeline`
  (inf→NaN, median impute, signed log1p, constant/|r|≥0.95 correlation filter, standardise, fit-time-only
  resampling, classifier), cloned and refitted inside every CV fold.
- **Screening** (`scripts/22_screening.py`) — S1 ranks seven candidates and S2 chooses an imbalance strategy
  per finalist on a prior-corrected 25 % sample. Reports in `reports/v2/screening/`.
- **Confirmatory cross-validation** (`scripts/23_confirmatory_cv.py`) — 5×2 repeated stratified CV on the
  full training split, no tuning; selects the final model by reliable macro-F1. Reports in
  `reports/v2/confirmatory/`.
- **Single test-set evaluation** (`scripts/24_final_test.py`) — the test set read once; final Random Forest
  vs a decision-tree reference; fits and saves the final pipeline. Reports in `reports/v2/final_test/`.
- **Leave-one-capture-day-out day-split** (`scripts/25_day_split_v2.py`) — the headline: detection of unseen
  attack *types*, on training-split rows only. Reports in `reports/v2/day_split/`.
- **TreeSHAP explainability** (`src/nids/explain/shap_engine.py`, `scripts/26_shap_report.py`) — exact
  global, per-class and single-flow attributions with a unit-tested additivity identity
  (`base + Σ(SHAP) = output`, residual < 1e-6) and a determinism check.
- **LIME explainability** (`src/nids/explain/lime_engine.py`, `scripts/27_lime_report.py`) — a model-agnostic
  local linear surrogate over the full pipeline, with unit-tested local fidelity and fixed-seed
  reproducibility, plus an honest SHAP-vs-LIME agreement study (weak on this near-saturated model, reported
  as a limitation of LIME, not tuned to agree).
- **Explainability app page** — an Analysis page ("Explainability (SHAP + LIME)") showing global/per-class
  importance, a "why this flow was flagged" waterfall, and the LIME second opinion, reading only committed artifacts.
- **Four more v2 Analysis pages** — "Leak-free rebuild (v2)" group: pipeline & features, model selection,
  test-set evaluation (per-class + confusion matrix), and the day-split headline; ~10 app modules in total.
- **Three executed v2 notebooks** (`notebooks/03..05_*_v2.ipynb`, built by `scripts/28_build_v2_notebooks.py`):
  rebuild EDA, leak-free pipeline + model selection, and explainability + the day-split. Each reads only
  committed `reports/v2/` artifacts, so they execute from a fresh clone.
- **Autonomous overnight chain** (`scripts/run_24h.sh`) — screening → confirmatory → final test → day-split,
  each independently resumable with per-fold checkpointing.
- **Corrected statistics** — Nadeau–Bengio corrected resampled t-test with Holm correction for model
  comparisons; Friedman/Nemenyi shown descriptively only.
- New tests for the modeling, screening and SHAP code; the suite now has **779 tests**.

### Changed
- **Metric emphasis** — primary metric is macro-F1 over all 15 classes, with a co-primary *reliable* macro-F1
  over the 12 classes that have ≥ 30 test rows. Balanced accuracy is reported but demoted (logistic
  regression scores 0.900 balanced accuracy at only 0.489 macro-F1 — recall bought at ruinous precision).
- **Determinism** — tree ensembles run in deterministic configurations, checked by a bit-identical-refit test.

### Removed
- **`Destination Port` as a feature** — excluded on domain grounds as a label-in-disguise shortcut (each
  attack was staged against a fixed service), fixing v1's most important but non-transferable feature.

### Fixed
- **D1** preprocessing fitted on all rows → now fitted per fold.
- **D2** test set used for model/threshold selection → now read exactly once, after selection.
- **D3** SMOTE applied before the split → resampling is now a fit-time-only pipeline step.

### Deferred (24-hour triage, Amendment 3)
- Hyper-parameter tuning (Stage S3), so all reported numbers use baseline configurations and are a floor;
  5×2 CV instead of the planned 5×3; LIME, CI and a longer report deferred.

### Results (honest, leak-free)
- Test set: Random Forest macro-F1 **0.903** (reliable **0.914**), detection 0.9975, false-alarm 0.00085.
- Day-split (unseen attack types): pooled detection **0.197** vs **0.999** under the random split.

## [1.0.0] — prior — initial submission (branch `main`)
- 15-class detector, 11 models combined by majority vote, Streamlit app with four analysis pages, French PDF
  report, and the data-mining extensions (clustering, anomaly detection, association rules). Graded 13.4/20.
  Its headline scores were later found to be inflated by the D1–D3 leakage that v2 corrects.
