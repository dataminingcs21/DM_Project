# Evaluation protocol (v2), pre-registered

**Status:** frozen at the commit that adds this file, **before** any v2 experiment (tasks A1–A6) has produced a result.
Every later change is a numbered amendment (section 12), dated and justified, committed **before** the results it affects.
A result produced under rules that are not written here is labelled *exploratory* wherever it is reported.

## 1. Question

Supervised multiclass detection of network attacks on CIC-IDS2017 flow records (15 classes: BENIGN + 14 attack types).
Two claims will be tested separately:

1. **Known attacks (random split).** How well does a classifier recognise the 14 attack types when examples of each are in training?
2. **Unseen attacks (split by capture day).** How much of that performance survives when a whole capture day, and so its attack types, is absent from training? This is the headline generalisation result (section 9).

## 2. Data and the one test set

* Raw data: the 8 *MachineLearningCVE* CSV files (2,830,743 rows). Cleaning is `scripts/03_clean_data.py` with the rules in `config/settings.py` (label fixes, identical columns, impossible negatives and infinities set to missing, **exact duplicates removed before the split**, conflicting vectors kept and reported).
* Split: stratified 80/20, `RANDOM_SEED = 42` (`scripts/04_preprocess.py`). The v1 run produced **2,017,889 training and 504,473 test rows**. The v2 run must reproduce these counts and per-class test supports exactly; if it does not, work stops until the difference is explained.
* Tiny test classes (v1 counts): **Heartbleed 2, Web Attack – Sql Injection 4, Infiltration 7** test rows. Their F1 can move by 0.5 for a single flow.
* **Known contamination, stated up front:** v1 experiments (scripts 12–17) scored many configurations on this same test set and some of their conclusions were read off it. The test set is therefore not pristine. v2 keeps it (comparability with v1, and every row is already used by either train or test), freezes all choices in this document before looking again, and uses it once (section 7). The residual risk is listed in section 11.

## 3. Metrics

| Role | Metric | Definition |
|---|---|---|
| **Primary** | **macro F1 (all 15 classes)** | unweighted mean of per-class F1 |
| **Co-primary** | **reliable macro F1** | macro F1 over the classes with **≥ 30 test rows** (excludes Heartbleed, Sql Injection, Infiltration); the threshold 30 is the one already used by `nids.experiments.common.score` |
| Secondary | balanced accuracy, MCC, weighted F1, per-class precision / recall / F1 | |
| Security view | detection rate (attack recall, attack vs BENIGN), false-alarm rate (BENIGN flagged as attack) | |
| Cost | fit time, batch prediction time per 100k flows, single-flow latency (median of 1,000 calls) | measured with the thread count fixed in section 8 (*amended: Amendment 1, item 2*) |

Both macro F1 values are always reported together, never one without the other. Tiny classes are additionally reported as raw counts (for example "6 of 7 Infiltration flows detected") with an exact (Clopper–Pearson) 95 % interval on recall.

## 4. No leakage: what is fitted where

Every step that learns from data is a step of **one** `imblearn.pipeline.Pipeline`, cloned and refitted inside every cross-validation fold:

```
inf -> NaN  ->  median imputer  ->  signed log1p  ->  constant / |r| >= 0.95 filter  ->  scaler  ->  [resampler]  ->  model
```

* The resampler (if any) runs in `fit` only, so validation and test rows are never resampled.
* No step is fitted on the whole training set and then reused inside CV (the v1 defect D1 of scripts 06/07).
* The features that enter the pipeline are fixed by this document (section 5), not learned from data outside the folds.
* The test set is read only by the single final evaluation (section 7).

## 5. Features

* All flow-statistic columns left by cleaning, **except `Destination Port`**.
  *Reason (domain, not score):* in the CIC-IDS2017 test bed each attack targets fixed victim services, so the destination port identifies the attack scenario of this capture rather than attack behaviour. A detector that leans on it would not carry over to another network. The model with the port is reported as a secondary analysis only (A4).
* No identifier columns exist in the MachineLearningCVE files (no Flow ID, IPs or timestamps); `source_file` is metadata, never a feature. A1 re-checks this on the loaded columns.
* Further reduction (A6, optional) is chosen **inside** the folds and reported as a curve of features kept vs CV macro F1; the compact set is adopted only by amendment.

## 6. Model selection (training data only)

1. **Screening** – all candidates on a time-bounded, class-capped sample of the training rows, `StratifiedKFold(5, shuffle=True, random_state=42)`. Hyperparameter tuning (if any) also happens here, on the same kind of sample. Candidates: Dummy (floor), Logistic Regression, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM. KNN, SVC and Gaussian NB keep their documented subsample and are **comparison-only** (never finalists).
2. **Finalists** – Random Forest, XGBoost and LightGBM (the tree ensembles that can be fitted on the full data), each with its screened configuration.
3. **Confirmatory CV** – finalists on the **full 2,017,889 training rows, no BENIGN cap**, `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)`, subject to the timing rule below.
4. **Decision rule** – the finalist with the highest mean CV macro F1 wins, **unless** a simpler or faster finalist is not significantly worse (section 10). Then the simpler or faster one wins. Order of preference on a tie: lower single-flow latency, then lower fit time. The final pipeline is refitted on exactly the data that was validated (the full training set).

### Timing rule for the confirmatory CV

Before any confirmatory CV, A1 times **one full-data fit** of each finalist with the thread count of section 8 and multiplies by the number of fits. The budget is **≈ 8 h wall clock** for all finalists (one overnight run). Fallbacks, in this order, recorded by amendment with the measured times:

1. 5 folds × 3 repeats on the full data, if it fits the budget;
2. 5 folds × 2 repeats on the full data;
3. 5 folds × 3 repeats with BENIGN capped at the **largest of 800k / 600k / 400k** BENIGN training rows that fits, disclosed in every result. Never below 400k.

## 7. The single test evaluation

After the decision of section 6 is committed, exactly two pipelines are scored on the test set, once:
the **final pipeline** and the **reference** (the best screened simple baseline, Decision Tree unless screening says otherwise, fitted the same way).
Every other test-set number in v2 (A3 imbalance variants, A4 with-port model, any extra) is labelled exploratory and is not used to choose anything.

## 8. Reproducibility and resources

* Seeds: `RANDOM_SEED = 42` for splits, models and samplers; repeated CV uses `random_state=42`; bootstrap uses seed 42.
* Environment: `.venv` with `requirements.txt` (pinned), Python 3.12.4, Windows 11; CPU i7-10610U (4 cores / 8 threads), 31.8 GB RAM, no CUDA GPU (XGBoost on CPU).
* Threads: models use **6 threads** (`n_jobs=6`); CV folds run one after another. Fit and prediction times are only compared within that setting. *(Amended: Amendment 1, items 1-2.)*
* Resampling rules (A3): SMOTE and its variants only inside the training folds, after scaling; `k_neighbors = min(5, smallest class count in the fold − 1)`; classes are raised to a fixed target, BENIGN is never oversampled.
* Latency: single-flow latency is measured on the fitted pipeline with raw flow values as input (what the app receives), median and 95th percentile of 1,000 calls.
* *The thread, latency and SMOTE rules above restate rules agreed on another machine whose text was lost; they are to be confirmed and, if they differ, corrected by amendment before A3.* *(Confirmed: Amendment 1, item 3.)*

## 9. Generalisation to unseen attack types (headline chapter)

Leave-one-capture-file-out, **binary** (BENIGN vs attack; a held-out day's attack classes do not exist in its training data), the preprocessing pipeline refitted in every fold (`scripts/15_day_split.py`). It is rerun with the final model's configuration and the port-free feature set. Reported per held-out file: detection rate, false-alarm rate, F1 (attack), ROC-AUC, and per attack class the detection rate when unseen vs when seen in the random split. v1 measured a pooled detection rate of 0.33 on unseen days against 0.9998 on the random split; v2 reports its own numbers, whatever they are. *(Amended: Amendment 1, item 4.)*

## 10. Statistics

* **Test metrics:** 95 % percentile bootstrap intervals, 1,000 replicates, resampling **within each class** (stratified), for macro F1, reliable macro F1, balanced accuracy, MCC and every per-class F1.
* **Final vs reference on the test set:** McNemar's test on the paired predictions, and a paired bootstrap interval of the macro F1 difference.
* **Comparisons in CV:** paired per-fold differences with the Nadeau–Bengio corrected resampled t-test (repeated folds overlap, so the plain t-test is too optimistic). When several comparisons are made at once, Holm correction. α = 0.05. *(Addition: Amendment 1, item 5.)*
* "Not significantly worse" (section 6) means the corrected test does not reject at α = 0.05 **and** the mean difference in macro F1 is below 0.005.

## 11. Threats to validity (stated before the results)

* The test set was seen by v1 (section 2).
* Every attack type of CIC-IDS2017 comes from one capture day, so the random split measures recognition of known attacks in a known network; section 9 measures the other case.
* CICFlowMeter's known flag errors in this dataset (Engelen et al., 2021) are inherited by every model.
* The three tiny classes make macro F1 unstable; hence the co-primary reliable macro F1 and the exact intervals.
* Tuning on a capped sample may not be optimal at 2 million rows.

## 12. Amendments

Format: `### Amendment N – YYYY-MM-DD – title`, then what changes, why, and which results it precedes.

### Amendment 1 – 2026-12-04 – determinism, latency setting, imbalance default, day-split on training rows, screening ranks

Committed after the timing probe of A1 (timings only: no test row read, no quality metric computed) and **before any v2 quality result**.

1. **Determinism at 6 threads (section 8).** "Same seed, same data → identical predictions and probabilities" must hold at `n_jobs=6`, because the SHAP tests (A5) compare explanations across runs.
   LightGBM: `deterministic=True, force_col_wise=True`. XGBoost: `tree_method="hist"` with a fixed `random_state`. Random Forest: fixed `random_state`.
   A unit test fits each finalist twice with the same seed at 6 threads and asserts **bit-identical** predictions and probabilities. If a library cannot meet this, the result is reported and the setting changed by amendment, never silently.
2. **Two thread settings for cost (sections 3 and 8).**
   *Single-flow latency* is measured at **`n_jobs=1`**, the setting the app uses to score one flow (thread start-up makes 6 threads slower on a single row and would distort the latency tie-breaker of section 6).
   *Batch throughput* (seconds per 100k flows) and fit time are measured at **`n_jobs=6`**.
3. **Resampling rules confirmed; imbalance default stated (A3).** The SMOTE rules of section 8 are confirmed.
   **Class weighting (`class_weight="balanced"` or the library's equivalent) is the default imbalance strategy.** A resampling variant (random undersampling of BENIGN, SMOTE, SMOTE-Tomek) replaces it only if it is **significantly better** in the confirmatory CV under section 10 (corrected test rejects at α = 0.05 after Holm, and the macro F1 gain is at least 0.005). On a tie the simpler strategy wins, in the order: class weighting < undersampling < SMOTE < SMOTE-Tomek. The unweighted model is reported as a reference.
4. **Day-split on the training split only (sections 9 and 11).** v1's `scripts/15_day_split.py` held out whole days of the **full** cleaned data, so its held-out days contained rows of the test set. In v2 the leave-one-capture-file-out experiment uses **only the 2,017,889 training-split rows**; the random-split reference becomes a stratified 5-fold CV on the same rows with the same detector.
   Consequence: the day-split never reads a test row and is **not affected by the test-set contamination of section 2**. This is the second reason, besides its result, to make it the headline chapter.
   Limit, stated: v1's day-split number is already known, so the v2 run is not blind. Its integrity rests on its configuration being fixed in advance: the final model's configuration and the port-free feature set, with no setting tuned on day-split results.
5. **Screening ranks (section 10).** For the 7 screening candidates, a Friedman test with a Nemenyi critical-difference diagram is reported as a **descriptive** ranking figure. CV folds of one dataset are not independent blocks (Demšar, 2006, assumes independent datasets), so its p-values are optimistic and **no selection decision rests on it**. Inference between finalists stays with the corrected resampled t-test and Holm correction.

### Amendment 2 – 2026-12-04 – full-data confirmatory CV, screening design, imbalance at screening scale, budget guard

Committed after the timing probe (`reports/v2/timing/timing_probe.md`: timings only) and **before any v2 quality result**.

1. **Confirmatory CV on the full data.** The probe projects 5.89 h central / 7.18 h upper bound for the three finalists, 5 folds × 3 repeats, on all 2,017,889 training rows: within the 8 h budget. The confirmatory CV therefore uses the **full training split, no BENIGN cap** (section 6, option 1). The final pipeline is refitted on exactly the data that was validated.
2. **Screening sample.** One sample serves all screening: a **stratified 25 % of the training split** (seed 42), drawn per class without replacement, except that **classes with fewer than 120 training rows are kept whole** (120 × 0.25 = 30, the reliability threshold of section 3; this keeps Heartbleed 9, Sql Injection 17 and Infiltration 29 whole). BENIGN keeps its real share (≈ 83 %).
   *Why not a class-capped sample:* capping the large classes is itself heavy undersampling (BENIGN ≈ 18 % in v1's tuning sample), so imbalance strategies compared on it would be measured at an imbalance ratio that does not exist in the full data. The proportional sample keeps the comparison relevant to the full-data run.
   Scoring is **prior-corrected**: every validation row of class *c* weighs `full_count_c / sample_count_c` (4 for subsampled classes, 1 for whole ones), so per-class F1 reflects the full training mix. Plain macro F1 and reliable macro F1 are recorded beside it. Folds: `StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds for every run.
3. **Stage S1 – candidate ranking.** The 7 candidates of section 6 (Dummy, Logistic Regression, Decision Tree, Random Forest, Extra Trees, XGBoost, LightGBM), each with **class weighting** (the default strategy, Amendment 1), with the configurations of `nids.evaluation.pipeline_benchmark`. Reported: mean ± std of every metric, the corrected resampled t-test of each candidate against the best (Holm), and the descriptive Friedman / Nemenyi diagram (Amendment 1, item 5). The finalists stay those of section 6 (Random Forest, XGBoost, LightGBM); S1 does not change them. Class weighting is implemented the same way for every model: balanced sample weights `n / (K · n_c)` computed on each training fold and passed to `fit`.
4. **Stage S2 – imbalance strategy per finalist, at screening scale only.** For each finalist, on the same folds: `none`, `class_weight`, `undersample` (BENIGN reduced to 25 % of its count in the training fold), `smote` (every attack class below 5,000 rows raised to 5,000 — v1's 20,000 scaled to the 25 % sample — with the section-8 rules), `smote_tomek` (the same SMOTE, then Tomek links removed). Resamplers sit after the preprocessing in an `imblearn` Pipeline and act in `fit` only.
   **Decision rule per finalist:** `class_weight` is kept unless another strategy is significantly better (corrected t-test on the 5 paired folds, Holm over the 4 comparisons, α = 0.05) **and** gains ≥ 0.005 prior-corrected macro F1. If several qualify, the one with the best mean wins, unless a simpler qualifying one is within 0.005 of it (order: none < class_weight < undersample < smote < smote_tomek).
   The imbalance strategies are **not** run through the full-data confirmatory CV (that would multiply its ~7 h by five). The strategy choice is a relative comparison and is made at screening scale; **each finalist enters the confirmatory CV with its own winning strategy**, and the headline numbers come from the full data.
5. **Stage S3 – bounded tuning (after S1/S2 are reviewed).** A small random search per finalist on the screening sample, with its chosen strategy, the baseline configuration always included. Search ranges are bounded so that even the worst case fits 5 × 2 on full data (from the probe's linear-in-trees cost): **Random Forest and XGBoost ≤ 300 trees, LightGBM ≤ 450 rounds; XGBoost `max_depth` ≤ 8, LightGBM `num_leaves` ≤ 63.** The exact grid is recorded by amendment before S3 runs.
6. **Budget guard.** After S3 the probe is rerun with the chosen configurations and strategies. Upper bound ≤ 8 h → 5 × 3 full data; else 5 × 2 full data; only if that still exceeds 8 h, the BENIGN cap ≥ 400k fallback of section 6.
7. **Feasibility guard (decided before any result, independent of scores).** A screening run whose single fold takes more than 45 minutes is stopped and reported as infeasible at this scale; it is not ranked.
8. **Logistics.** Every fold result is checkpointed as soon as it is computed (JSON + out-of-fold predictions), keyed by a fingerprint of data, folds and configuration, so a stopped run resumes without losing work. The confirmatory CV runs overnight with the machine otherwise idle (interactive use inflates wall-clock time beyond the probe); the other heavy runs (A3 reporting, day-split, A4) run as separate sessions.

### Amendment 3 – 2026-12-04 – 24-hour triage mode: 5×2 confirmatory CV, no S3 tuning

Committed **before any confirmatory-CV, day-split or test-set result**. A hard 24-hour deadline forces a points-per-hour triage; this amendment records the scope cut so the change is pre-registered, not chosen after seeing numbers.

1. **No Stage S3.** The hyper-parameter random search of Amendment 2 item 5 is **cut**. Each finalist enters the confirmatory CV with the baseline configuration of `nids.evaluation.pipeline_benchmark` and its S2-chosen imbalance strategy. No configuration is selected on the strength of any score.
2. **Confirmatory CV is 5×2, not 5×3.** `RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)` on the full training split, no BENIGN cap. This drops the probe's projected ~7.2 h upper bound by a third (to ~4.8 h), leaving an overnight failure buffer. Confidence intervals and corrected t-tests use the 10 resulting folds; this is stated as a deliberate precision/robustness trade for the deadline.
3. **One chained, autonomous overnight run.** Screening → confirmatory CV (5×2) → day-split on the training-split rows (Amendment 1 item 4) → single test-set evaluation + final refit + saved model, in one orchestrator that checkpoints and resumes each stage and proceeds without human intervention. The test set is still touched exactly once, at the end, by the final pipeline refitted on the whole training split, with the Decision-Tree reference (section 7).
4. **Deliverables trimmed.** The report targets ~30–40 pages from the run's JSON (protocol, leak-free v1→v2 framing, the day-split headline, SHAP, threats to validity); the app gets the final pipeline plus one SHAP "why this flow was flagged" panel wired into the existing Streamlit, not a rebuilt multi-module UI; CI, LIME and the 95% docstring target are deferred. These are scope cuts, not changes to any measurement or decision rule.

## 13. Deviations from the protocol (declared post hoc)

*(Section 13 — Écarts au protocole, déclarés après coup.)* Unlike the amendments in section 12, the
points below were **not** pre-registered before the results they concern. They were found while
reviewing the completed run and are recorded here for honesty, not to justify a choice after the fact.
No number in `reports/v2/**` is changed by this section; nothing is re-run and the test set is not read
again.

### 13.1 Selection metric: reliable macro-F1 used in place of the primary macro-F1

Section 3 names the **full 15-class macro-F1** the *primary* metric and the reliable macro-F1 the
*co-primary*; section 6 selects the finalist with the highest mean **primary** macro-F1 unless a simpler
or faster one is *not significantly worse* (section 10: the corrected test does not reject at α = 0.05
**and** the mean gap is below 0.005).

What actually ran: `scripts/23_confirmatory_cv.py` ranks the finalists by the **reliable** macro-F1 first
(tie-break the plain macro-F1) and selected **Random Forest**. On the confirmatory CV
(`reports/v2/confirmatory/confirmatory_cv.md`) the mean **primary** macro-F1 is XGBoost 0.869 ± 0.020,
LightGBM 0.866 ± 0.015, Random Forest 0.840 ± 0.018. XGBoost has the highest primary macro-F1, and its
+0.029 lead over Random Forest is well outside the 0.005 band, so the "not significantly worse" clause
does **not** protect the Random Forest even though the corrected test does not reject (Holm p = 0.19 —
both conditions are required). **Taken literally, section 6 selects XGBoost.**

Decision, declared post hoc: we keep **Random Forest**. Reason (an operational preference, not the
registered rule): the two models tie on the co-primary reliable macro-F1 (0.9073 vs. 0.9047, within
one standard deviation) and Random Forest has about half the false-alarm rate (0.00087 vs. 0.00172 in
CV). For an intrusion detector a lower false-alarm rate is worth a co-primary tie. We state plainly that
this is a choice made after seeing the numbers, not the pre-registered decision rule.

Single-read integrity: XGBoost is **not** evaluated on the test set. Choosing between the two models by
their test scores would read the test set a second time for a selection decision, which section 7
forbids. The test-set results (section 7) therefore describe the Random Forest that the script selected,
and no model is swapped after the test.

### 13.2 "Not rejecting" is not equivalence (statistical power)

Section 10's "not significantly worse" is a *failure to reject*, not evidence of equality. With only 10
folds (5 × 2, Amendment 3) and Holm correction the design has low power. In screening (stage S2)
SMOTE-Tomek raised the prior-corrected macro-F1 by +0.028 (Random Forest) and +0.040 (XGBoost) yet
neither survived Holm at α = 0.05 — consistent with being underpowered, not with a null effect. The same
caution applies to the finalist comparison: the corrected test not separating XGBoost and Random Forest
does not establish that they are equal. Claims in this project are therefore "not shown to differ", never
"shown to be equivalent".

### 13.3 The "reliable" classes are defined on test supports

The reliable set (section 3) is the classes with ≥ 30 **test** rows. Under the stratified 80/20 split
(seed 42) that is equivalent to ≥ 120 **training** rows, and the three excluded classes (Heartbleed,
SQL Injection, Infiltration) are exactly those below that training count. Defining which classes enter the
co-primary metric from test supports is a mild dependence of the metric's *membership* — not its values —
on the test composition. It was fixed before the test evaluation and the equivalent training-count rule
selects the same three classes, so it does not leak performance, but we note the dependence.

### 13.4 Day-split: pooled detection is volume-weighted

The headline day-split figure (`reports/v2/day_split/day_split_report.md`), pooled detection of unseen
attacks **0.197**, is weighted by attack volume and is dominated by the two largest held-out days (the
DDoS day and the Wednesday DoS block). The **unweighted mean of the seven per-day detection rates is
≈ 0.21**. Both support the same conclusion — unseen attack *types* are mostly missed — but the pooled
number should be read as volume-weighted, not as a per-attack-type average. Removing the Infiltration day
(29 attack rows) raises the false-alarm rate on that fold to **0.129**.
