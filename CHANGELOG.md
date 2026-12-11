# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Dates are ISO-8601.

## [Unreleased] — review fixes (toward `v2.1.0`)

Corrections made after the evaluation feedback. No model is retrained to change a choice and the test set
is not read again: every new number comes from the saved predictions in `reports/v2/**`.

### Fixed
- **Install under Python 3.11** — `shap` is now environment-marked (`0.54.1` on ≥3.12, `0.51.0` on 3.11),
  so `pip install -r requirements.txt` resolves on 3.11, 3.12 and 3.13 (every other pin already supports
  3.11). `requirements.txt` / README updated.
- **Absolute path removed** — `scripts/24_final_test.py` writes repo-relative paths; `final_test.md`
  regenerated with a no-recompute `--rewrite-md` mode (no test-set read).
- **Report selection claim** — `docs/report/v2_report.md` §6.1 no longer calls the reliable macro-F1 the
  pre-registered rule; the deviation is stated honestly.
- **Demo metadata** — `demo/demo_model.json` no longer points to a non-existent v2.0.0 release.

### Added
- **Pre-registered statistics** (`scripts/29_test_statistics.py`, `src/nids/evaluation/test_statistics.py`):
  stratified bootstrap 95 % CIs, McNemar vs the decision-tree reference, a paired bootstrap CI of the
  macro-F1 difference, and Clopper–Pearson exact recall intervals for the three tiny classes. Outputs in
  `reports/v2/final_test/statistics.{json,md}`; unit tests on known cases.
- **Declared protocol deviations** — `docs/protocol.md` §13: selection on reliable vs primary macro-F1
  (XGBoost would win the primary; Random Forest kept for a post-hoc operational reason), statistical-power
  caveat, definition of the reliable classes, and the pooled-vs-per-day day-split reading.
- **French Streamlit application** — pages in grade-grid order (Accueil, 1–7, v2 group, legacy group); a
  port-free v2 serving layer (`src/nids/prediction/v2_predictor.py`) with a committed compact demo model
  (`demo/demo_model_v2.*`, `scripts/30_build_demo_v2.py`); a dedicated CSV batch-inference page; the v1
  vote relabelled "Héritage v1 (avec port)" and no longer the default; one `AppTest` per page.
- **Executed leak-free modeling notebook** — `notebooks/06_modelisation_validation_croisee_v2.ipynb`
  (French), with `notebooks/README.md`.
- **French project report** — `docs/Rapport_Projet.pdf` regenerated from `reports/v2/**`
  (`scripts/31_build_v2_report_pdf.py`), 15–30 pages; the v1 PDF archived under `docs/archive/`.

## [2.1.0] — 2026-12-11 — report, demo fidelity and docs polish

Changes made on 2026-12-11 after re-reviewing the repository. No model is retrained and the test set is
not read again: every new number comes from the saved predictions in `reports/v2/**`, the cleaned
**training** split, or `pytest`.

### Added
- **Demo-vs-evaluated agreement** — `scripts/32_demo_agreement.py` compares the committed compact demo
  model against the evaluated Random Forest (`artifacts/models/v2_final/`, when present) on a stratified
  20k-row sample of the **training** split (the test set is never read) and records
  `agreement_with_v2_final_on_train_sample` (0.998) in `demo/demo_model_v2.json`. Shown on the app's
  Accueil page and in the report (§11).
- **Statistical validation of the variables** — the report gains a section covering the five course tests
  read from `reports/stats/stat_tests_report.json` (chi-square, ANOVA, Kruskal–Wallis, Shapiro–Wilk,
  Mann–Whitney U, Holm correction, effect sizes); bootstrap / McNemar / Clopper–Pearson stay in the
  evaluation section.
- **Perspectives** — the report's conclusion adds an external-validation outlook (CSE-CIC-IDS2018 without
  retraining, then UNSW-NB15 with retraining) and states the system must not be presented as a universal
  detector.

### Changed
- **Report rewritten** (`scripts/31_build_v2_report_pdf.py`) — a continuous 20–30 page document (~6–8k
  words), figures numbered uniquely, no forced page breaks between sections; headings are kept with the
  table/figure that follows and tables/figures never split across pages; both PDFs regenerated and kept
  identical.
- **README** — 8 CSV files (was 7); the "≥ 4 statistical tests" course-requirement row points to
  `reports/stats/`, `scripts/19_stat_tests.py` and the *3. Validation statistique* page; the quick-start
  split into separate Windows (cmd) and Linux/macOS blocks with the real repository URL.
- **Report source** — `docs/report/v2_report.md` test-suite count corrected to the real `pytest` total.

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
