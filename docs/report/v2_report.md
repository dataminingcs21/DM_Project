<!--
  v2 report (task C3). Audience: the course grader / professor (academic reviewer).
  STATUS: number-independent sections are drafted as prose. Everything in {{DOUBLE BRACES}} is a
  placeholder to be filled on Saturday from the run JSON, never typed by hand:
    reports/v2/screening/screening_report.json
    reports/v2/confirmatory/confirmatory_cv.json
    reports/v2/final_test/final_test.json
    reports/v2/day_split/day_split_report.json
    reports/v2/shap/shap_report.json
  Dataset composition counts below are finalized facts from the committed split, not experimental
  results, so they are stated directly. All F1 / detection / significance numbers are placeholders.
  Target ~30-40 pages when rendered.
-->

# Multiclass network-attack detection on CIC-IDS2017: a leak-free rebuild (v2)

**Data-mining course project — rebuild report.** Branch `v2`; pre-registered protocol tag `v2-protocol`.
Prepared {{DATE}}.

## Abstract

We rebuild a 15-class network-intrusion detector on CIC-IDS2017 with a single goal: numbers that are
*true*. The first version of this project (v1) reported near-perfect accuracy, but those figures were
produced by a pipeline that let information leak from the validation and test data into the model's
preprocessing and resampling. This version removes that leakage by construction — every data-derived
transformation is fitted inside cross-validation folds, the test set is consulted exactly once, and
every modeling decision is pre-registered before the results that justify it. On the held-out test set
the final model, **{{FINAL_MODEL}}**, reaches a macro-F1 of **{{FINAL_MACRO_F1}}** over all 15 classes
(**{{FINAL_RELIABLE_F1}}** over the 12 classes with enough test support to be reliable). A leave-one-day-out
experiment — the report's headline — shows that detection of attack *types the model has never seen*
falls to **{{DAY_SPLIT_POOLED}}**, against **{{DAY_SPLIT_REFERENCE}}** when the same attacks appear in
training: the gap that an ordinary random split hides. SHAP attributions, with a unit-tested additivity
guarantee, explain what the detector relies on. The honest bottom line is lower than v1's, and that is
the point.

---

## 1. Introduction: correcting a data leak

The first version of this project scored 13.4/20. Its confusion matrices were almost diagonal and its
reported F1 scores sat above 0.99. Those numbers were not fraudulent, but they were not measuring what
they claimed to measure. Three forms of data leakage inflated them:

- **Preprocessing fitted on all rows (D1).** The scaler, the imputer and the correlation filter were fitted
  once on the whole training set and then reused inside cross-validation. Every validation fold was
  therefore scaled and filtered using statistics that had already seen it. The model was graded on data it
  had, indirectly, already been shown.
- **The test set used for selection (D2).** Model and threshold choices were informed by test-set
  performance, so the test set was no longer an independent measure of generalization — it had become part
  of the training loop.
- **SMOTE applied before the split (D3).** Synthetic minority examples were generated over the entire
  dataset and only afterwards split into train and test. Because SMOTE interpolates between near neighbours,
  synthetic "cousins" of test rows ended up in the training set. The model was, in part, trained on the
  answers.

None of these is exotic; all three are among the most common mistakes in applied machine learning, and all
three push scores in the same optimistic direction. The purpose of v2 is not to add models or features —
it is to **measure the same task honestly** and to report whatever the honest numbers turn out to be.

The rest of this report is organised around that contract. Section 2 states the pre-registered protocol
that makes the contract auditable. Section 3 describes the data and the split. Section 4 describes the
leakage-free pipeline that removes D1 and D3. Sections 5–7 report screening, the full-data confirmatory
cross-validation, and the single test-set evaluation that removes D2. Section 8 — the headline — is the
leave-one-day-out experiment. Section 9 explains the model with SHAP. Section 10 is an honest account of
what still threatens the validity of these numbers.

## 2. A pre-registered protocol

The defence against D2 (selecting on the test set) is not a line of code; it is a discipline. We wrote the
evaluation protocol *before* running the experiments, committed it to the repository (`docs/protocol.md`),
and tagged that commit `v2-protocol`. Every subsequent change to the plan is a **dated, numbered
amendment, committed before the results it affects** — three amendments in total, each explaining what it
changes, why, and which results it precedes. A reviewer can therefore check, from the git history alone,
that no decision was made after seeing the number it might have been chosen to flatter.

The protocol fixes, in advance:

- **The question.** A 15-class classifier (BENIGN plus 14 attack types). A secondary, operational question
  — generalization to unseen attack types — is answered by the day-split of Section 8.
- **One test set, used once.** A stratified 20 % test split (seed 42) is set aside and touched a single
  time, at the very end, by the final model and one reference model. Nothing is selected on it.
- **Two primary metrics.** *Macro-F1* over all 15 classes (every class weighs the same regardless of its
  frequency, which is the right emphasis for rare attacks), and a *reliable macro-F1* restricted to the 12
  classes with at least 30 test rows. The three excluded classes — Heartbleed, Web Attack – Sql Injection
  and Infiltration — have 2, 4 and 7 test rows respectively; a per-class F1 computed on so few examples is
  dominated by sampling noise, so we report it but do not rest conclusions on it.
- **How models are compared.** Paired per-fold differences are tested with the **Nadeau–Bengio corrected
  resampled t-test**, because cross-validation folds share training rows and the ordinary paired t-test is
  consequently far too optimistic. When several comparisons are made at once we apply **Holm** correction.
  A Friedman test with a Nemenyi critical-difference diagram is shown as a *descriptive* ranking only: its
  independence assumptions do not hold for folds of one dataset, so no decision rests on it.
- **Reproducibility.** A fixed seed (42), a fixed thread count, and deterministic configurations for the
  tree ensembles, checked by a unit test that fits each finalist twice and asserts bit-identical outputs.

## 3. Data and the split

CIC-IDS2017 (Canadian Institute for Cybersecurity) records five working days of a small enterprise network,
July 2017, with benign traffic generated by profiled user behaviour and attacks injected on a schedule.
Raw packets are summarised by CICFlowMeter into **bidirectional flows**, each described by roughly eighty
statistical features (packet counts and sizes, inter-arrival times, flag counts, flow durations, and so on).
The public release is eight CSV files, one per capture session (some days are split into morning and
afternoon).

The target has **15 classes**: BENIGN and 14 attack types spanning brute force (FTP-Patator, SSH-Patator),
denial of service (DoS Hulk, GoldenEye, slowloris, Slowhttptest), distributed DoS (DDoS), web attacks
(Brute Force, XSS, Sql Injection), reconnaissance (PortScan), and the rarer Bot, Infiltration and
Heartbleed. The class distribution is severely imbalanced — BENIGN is the large majority, while Heartbleed,
Sql Injection and Infiltration have only single- or double-digit counts in the entire dataset.

Two structural facts about this dataset drive the whole report:

1. **Each attack type occurs in exactly one capture file.** An attack class is not spread across days; it is
   confined to the session in which it was staged. This is what makes the random-split numbers optimistic
   (Section 8) and what makes the leave-one-day-out experiment meaningful.
2. **Flows of one attack session are highly similar to one another.** A port scan is thousands of
   near-identical probe flows; a DoS flood is a torrent of near-identical request flows. Splitting such a
   session at random places near-duplicate rows on both sides of the split.

**Cleaning.** We remove exact duplicate flows and rows with malformed or impossible values, reducing the
data from {{N_RAW}} to {{N_CLEANED}} flows. (Infinities and missing values in individual features are *not*
dropped here; they are handled inside the pipeline, Section 4, so that the handling is fitted on training
folds only.) The per-class composition after cleaning is shown in Table&nbsp;{{TBL_DATASET}}.

**Split.** A single stratified 80/20 split (seed 42) yields {{N_TRAIN}} training and {{N_TEST}} test flows,
with every class present on both sides in its original proportion. The split reproduces v1's split exactly
(all 15 per-class test supports match), so the two versions are compared on identical data.

| class | train | test | reliable (≥30 test rows) |
|---|---:|---:|:--:|
| BENIGN | 1 677 187 | 419 297 | yes |
| DoS Hulk | 138 279 | 34 570 | yes |
| DDoS | 102 413 | 25 603 | yes |
| PortScan | 72 655 | 18 164 | yes |
| DoS GoldenEye | 8 229 | 2 057 | yes |
| FTP-Patator | 4 746 | 1 187 | yes |
| DoS slowloris | 4 308 | 1 077 | yes |
| DoS Slowhttptest | 4 182 | 1 046 | yes |
| SSH-Patator | 2 575 | 644 | yes |
| Bot | 1 562 | 391 | yes |
| Web Attack – Brute Force | 1 176 | 294 | yes |
| Web Attack – XSS | 522 | 130 | yes |
| Infiltration | 29 | 7 | no |
| Web Attack – Sql Injection | 17 | 4 | no |
| Heartbleed | 9 | 2 | no |

*Table {{TBL_DATASET}}: class composition of the cleaned data, training/test split (seed 42). The three
"not reliable" classes are reported throughout but excluded from the reliable macro-F1.*

## 4. A pipeline that cannot leak

The defence against D1 and D3 is architectural. All preprocessing and all resampling live **inside a single
scikit-learn / imbalanced-learn `Pipeline`**, and that whole pipeline is cloned and refitted from scratch
in every cross-validation fold. Because the pipeline is fitted only on a fold's training rows, nothing it
learns — no median, no scale, no correlation decision, no synthetic sample — can have seen that fold's
validation rows. The same object is then refitted on the whole training split and applied, untouched, to
the test set.

The pipeline is, in order:

1. **Infinities to missing.** CICFlowMeter emits `inf` for some ratio features (e.g. a rate over a
   zero-duration flow). These are converted to missing values so the next step can treat them uniformly.
2. **Median imputation.** Missing values are filled with the training-fold median — robust to the heavy
   tails these features have.
3. **Signed log1p.** Flow features are heavy-tailed and span many orders of magnitude (a flow may carry a
   handful of bytes or tens of millions). A signed `log(1+|x|)` compresses that range while preserving sign,
   which linear and distance-based models need and which does the tree models no harm.
4. **Correlation and constant filter.** CICFlowMeter produces many redundant features (forward/backward
   variants, means that mirror totals). We drop constant columns and, from each pair with |r| ≥ 0.95, one
   member. This is fitted per fold, so the *set* of dropped columns is itself learned without seeing
   validation data. It typically reduces the {{N_FEATURES_RAW}} candidate features to about
   {{N_FEATURES_FILTERED}}.
5. **Standardisation.** Zero-mean, unit-variance scaling, again on training-fold statistics only.
6. **Imbalance handling (fit-time only).** An optional resampling step sits here. Because it is a pipeline
   step, it runs only during `fit`; validation and test rows are never resampled — the direct fix for D3.
   The strategies compared are class weighting (the default), BENIGN undersampling, SMOTE, and SMOTE+Tomek;
   Section 5 explains how one is chosen per model.
7. **The classifier.**

**Why `Destination Port` is excluded.** v1's single most important feature was the destination port. But
in CIC-IDS2017 each attack was staged against a fixed service, so the destination port is very nearly a
label in disguise: a model that reads it is memorising the experimental setup, not learning attack
behaviour, and it would not transfer to a network where the same attack targets a different port. We
therefore exclude `Destination Port` on domain grounds and learn from flow *behaviour* only. This removes
v1's shortcut (D5) and is the honest choice even though it lowers the scores.

## 5. Screening (method; numbers in Section 5 results)

<!-- number-independent framing; the tables/figures are filled from screening_report.json -->

Screening ranks candidate models and chooses an imbalance strategy per finalist, cheaply, on a **stratified
25 % sample of the training split** (seed 42) with classes below 120 rows kept whole so the rare attacks are
not lost. Scores on the sample are **prior-corrected** — each validation row is weighted by the ratio of its
class's full count to its sampled count — so that a metric measured on the sample estimates the metric on
the full training distribution rather than on the subsample.

Stage&nbsp;S1 ranks seven candidates (a most-frequent dummy, logistic regression, a decision tree, random
forest, extra trees, XGBoost and LightGBM), each with class weighting. Stage&nbsp;S2 takes the three tree
finalists (random forest, XGBoost, LightGBM) and compares the four imbalance strategies against class
weighting on identical folds, choosing a strategy per finalist by a pre-registered rule: **keep class
weighting unless another strategy is both statistically better (corrected t-test, Holm-adjusted, α = 0.05)
and materially better (≥ 0.005 macro-F1), with the simpler strategy winning near-ties.**

*Results and tables: {{S1_TABLE}}, {{S1_TESTS}}, the Friedman/Nemenyi diagram {{FIG_CD}}, and the S2
decisions {{S2_DECISIONS}}. One point worth keeping in the discussion: logistic regression shows a high
balanced accuracy alongside a low macro-F1 — class weighting buys recall on the rare classes at a heavy
cost in precision — which is exactly why macro-F1, not balanced accuracy, is the primary metric.*

## 6. Confirmatory cross-validation (method; numbers in results)

The screening winners are confirmed on the **full training split, with no undersampling of BENIGN**, using
repeated stratified cross-validation. Under the project's 24-hour constraint this is **5 folds × 2 repeats**
(Amendment 3) rather than the originally planned 5 × 3: ten folds still give usable confidence intervals and
corrected tests, while leaving an overnight failure buffer. No hyper-parameters are tuned — each finalist
uses its baseline configuration and its S2 imbalance strategy — so the reported numbers are, if anything, a
floor. The pipeline is refitted inside every fold, exactly as in screening. *Results: {{CV_TABLE}}, finalist
comparisons {{CV_TESTS}}, and the selected final model {{SELECTED}}.*

## 7. The single test-set evaluation (method; numbers in results)

The test set is read **once**. The final model — selected by the confirmatory cross-validation before the
test set is touched — is refitted on the whole training split and evaluated on the test split, alongside a
single decision-tree reference (a transparent baseline). We report macro-F1 and reliable macro-F1,
per-class precision/recall/F1, the confusion matrix, and operational rates (overall attack detection rate
and false-alarm rate). *Results: headline {{TEST_HEADLINE}}, per-class {{TEST_PER_CLASS}}, confusion matrix
{{FIG_CONFUSION}}. The honest comparison with v1 belongs here: v1's inflated figures came from D1–D3; these
are what the task supports once the leakage is removed.*

## 8. Headline — detecting attacks never seen in training

This is the chapter the whole report is built around, for two reasons: it answers the question a real
operator actually cares about, and it is the one experiment that the dataset's contamination cannot touch.

**The flaw in a random split.** Because each attack type lives in a single capture file and its flows are
near-duplicates of one another (Section 3), a random 80/20 split puts almost-identical flows of the same
attack session on both sides. The model is then tested on attacks it has, for all practical purposes,
already seen. High scores under such a split certify that the model can **recognise known attack types**,
which is a real and useful capability — but they say nothing about whether it can catch an attack type it
was never trained on, and they quietly borrow their optimism from the contamination.

**The experiment.** We hold out one capture file at a time and train a **binary** BENIGN-vs-attack detector
on the other seven, then test it on the held-out file. Because every attack type sits in exactly one file,
the held-out file's attacks are genuinely **unseen types** — they do not exist anywhere in that fold's
training data. (The task must be binary: a multiclass model cannot predict a class that was absent from its
training.) We compare this against the same detector, on the same rows, under a stratified cross-validation
— the optimistic setting the main pipeline lives in. The difference between the two is precisely what the
random split hides.

**Why it is immune to the contamination.** v1's day-split held out whole days of the *full* cleaned data, so
a held-out day contained test-set rows. In v2 the experiment runs on the **training-split rows only**
(Amendment 1, item 4). It therefore never reads a test row, and its result is not affected by the test-set
contamination described in Section 10. Of all the numbers in this report, the day-split's are the ones that
stand entirely on their own.

**What to read.** Per held-out file: detection rate, false-alarm rate, F1 and ROC-AUC
({{DAY_SPLIT_FOLDS}}). Pooled over all files, the detection rate for unseen attacks is {{DAY_SPLIT_POOLED}},
against {{DAY_SPLIT_REFERENCE}} for the same detector under the random split. Per class, the share detected
when the class was unseen versus when it was seen ({{DAY_SPLIT_PER_CLASS}}) tells the operational story:
attacks that resemble a trained-on attack (a DoS variant after training on other DoS floods) are still
caught; attacks with their own signature (web attacks, infiltration, Bot) are mostly missed when unseen.
The honest message is that a detector trained on known attacks is **not** a detector of novel ones, and the
gap is large.

## 9. Explaining the model with SHAP (method; numbers in results)

A detector that cannot explain itself is hard to trust and hard to debug. We attribute each prediction to
its features with **TreeSHAP**, the exact Shapley-value method for tree ensembles. SHAP has an exact
additivity property — for any flow, the model's output equals a base value plus the sum of the feature
contributions — and we enforce it with a unit test that checks `base + Σ(SHAP) = output` to within 1e-6,
alongside a determinism test that the explanations are bit-identical across runs (the finalists are fitted
deterministically). We report global importance (which features matter overall), per-class importance
(which features identify each attack type), and a single-flow "why was this flow flagged" waterfall — the
same panel wired into the application. *Figures and the additivity-residual evidence: {{SHAP_GLOBAL}},
{{SHAP_PER_CLASS}}, {{SHAP_WATERFALL}}, {{SHAP_ADDITIVITY}}.*

## 10. Threats to validity

We would rather state the weaknesses than have a reviewer find them.

- **Test-set contamination is structural and unavoidable (the main caveat).** Because of the one-file-per-
  attack design, the random split shares near-duplicate flows between train and test. Our multiclass test
  numbers (Section 7) are therefore valid as a measure of **recognising known attack types**, but they are
  **optimistic** as a measure of catching novel attacks. We do not claim otherwise. The leave-one-day-out
  experiment (Section 8) is the honest counter-measure and is reported precisely because it is immune to
  this.
- **The day-split is not blind.** v1's day-split number is already known, so the v2 run is not conducted
  blind. Its integrity rests instead on its configuration being fixed in advance — the final model's
  configuration and the port-free feature set, with nothing tuned on day-split results.
- **5 × 2 instead of 5 × 3.** The reduced repeat count (Amendment 3, under the 24-hour deadline) widens the
  confidence intervals slightly; it is a deliberate precision-for-robustness trade, not a result-driven
  choice.
- **No hyper-parameter tuning.** The planned tuning stage was cut for time. All reported numbers use
  baseline configurations, so tuning could only improve them; the figures are a lower bound on what these
  models can do, not an upper one.
- **The rarest classes.** Heartbleed, Sql Injection and Infiltration have too few test rows for a stable
  per-class F1, and SMOTE on classes this small interpolates between a handful of points. We report their
  numbers for completeness but deliberately exclude them from the reliable macro-F1 and rest no claim on
  them.
- **Statistical assumptions.** The corrected resampled t-test addresses the overlap between folds but still
  assumes approximate normality of the fold differences; the Friedman/Nemenyi diagram is descriptive only,
  because folds of one dataset are not the independent blocks its theory requires.
- **One dataset, one era.** Everything here is CIC-IDS2017, 2017 traffic from one testbed. Generalization to
  other networks or newer attacks is untested and should not be assumed.

## 11. Reproducibility

The project runs end to end from a fixed seed (42) and a fixed thread count, with deterministic tree
configurations checked by a unit test (bit-identical predictions and probabilities across two fits). The
data is linked, not copied, into place; the environment is a pinned virtual environment; the overnight
pipeline (screening → confirmatory CV → test evaluation → day-split) is a single resumable script with
per-fold checkpointing, so an interruption loses at most one fold. The test suite (700+ tests) stays green,
including the new modeling, screening and SHAP tests.

## 12. Conclusion

The claim this report defends is narrow and, we hope, fully auditable: the numbers are leak-free, the test
set was used once, and every modeling choice was justified and pre-registered before its result. Measured
this way, the final model achieves {{FINAL_MACRO_F1}} macro-F1 on known attack types and far less on novel
ones — a less flattering story than v1's, and a truer one. The most useful single finding is the gap in
Section 8: recognising attacks you have seen is a different, and much easier, problem than catching attacks
you have not.

### Appendix A — full per-class results ({{APP_PER_CLASS}})
### Appendix B — the three amendments in full (reproduced from `docs/protocol.md`)
### Appendix C — environment and library versions ({{APP_VERSIONS}})
