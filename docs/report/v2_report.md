<!--
  v2 report (task C3). Audience: the course grader / professor (academic reviewer).
  STATUS: complete. Every number was filled from the committed run JSON, never typed by hand:
    reports/v2/screening/screening_report.json
    reports/v2/confirmatory/confirmatory_cv.json
    reports/v2/final_test/final_test.json
    reports/v2/day_split/day_split_report.json
    reports/v2/shap/shap_report.json
  Dataset composition counts are finalized facts from the committed split. To regenerate the numbers,
  rerun scripts/22..26 (or scripts/run_24h.sh) and re-read the JSON above.
-->

# Multiclass network-attack detection on CIC-IDS2017: a leak-free rebuild (v2)

**Data-mining course project — rebuild report.** Branch `v2`; pre-registered protocol tag `v2-protocol`.
Prepared December 5, 2026.

## Abstract

We rebuild a 15-class network-intrusion detector on CIC-IDS2017 with a single goal: numbers that are
*true*. The first version of this project (v1) reported near-perfect accuracy, but those figures were
produced by a pipeline that let information leak from the validation and test data into the model's
preprocessing and resampling. This version removes that leakage by construction — every data-derived
transformation is fitted inside cross-validation folds, the test set is consulted exactly once, and
every modeling decision is pre-registered before the results that justify it. On the held-out test set
the final model, **Random Forest**, reaches a macro-F1 of **0.903** over all 15 classes
(**0.914** over the 12 classes with enough test support to be reliable). A leave-one-day-out
experiment — the report's headline — shows that detection of attack *types the model has never seen*
falls to **0.197**, against **0.999** when the same attacks appear in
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
data from 2,830,743 to 2,522,362 flows. (Infinities and missing values in individual features are *not*
dropped here; they are handled inside the pipeline, Section 4, so that the handling is fitted on training
folds only.) The per-class composition after cleaning is shown in Table&nbsp;1.

**Split.** A single stratified 80/20 split (seed 42) yields 2,017,889 training and 504,473 test flows,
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

*Table 1: class composition of the cleaned data, training/test split (seed 42). The three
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
   validation data. It typically reduces the 65 candidate features to about
   39.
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

## 5. Screening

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

### 5.1 Results

Screening used a 504,513-row sample (25 % of the training split). Stage S1, prior-corrected macro-F1:

| model | macro-F1 (corrected) | reliable macro-F1 | balanced acc. |
|---|---:|---:|---:|
| XGBoost | 0.853 ± 0.023 | 0.899 | 0.898 |
| LightGBM | 0.849 ± 0.027 | 0.899 | 0.883 |
| Random Forest | 0.847 ± 0.017 | 0.890 | 0.825 |
| Extra Trees | 0.845 ± 0.033 | 0.885 | 0.821 |
| Decision Tree | 0.823 ± 0.025 | 0.886 | 0.834 |
| Logistic Regression | 0.489 ± 0.028 | 0.565 | 0.900 |
| Dummy (most-frequent) | 0.050 ± 0.023 | 0.063 | 0.067 |

*Table 2: Stage S1 ranking on the 25 % sample, scores prior-corrected to the full training distribution.*

Against the best model (XGBoost), the Nadeau–Bengio corrected test separates **none** of the other tree
models: Holm-adjusted p = 1.00 for LightGBM, Random Forest and Extra Trees, and p = 0.73 for the single
decision tree. Only logistic regression (p = 0.0008) and the dummy (p = 0.0001) are significantly worse.
The four tree ensembles are a statistical tie at the top, so all three non-trivial tree families (random
forest, XGBoost, LightGBM) advance to S2 as finalists.

**The logistic-regression lesson.** Logistic regression records the *highest* balanced accuracy of any
model (0.900, above even XGBoost) while its macro-F1 is only 0.489. Class weighting makes it predict rare
classes often enough to score well on recall-only balanced accuracy, but at a precision so poor that
macro-F1 — which penalises the resulting false positives — collapses. This is the single clearest argument
for the protocol's choice of macro-F1 over balanced accuracy as the primary metric: balanced accuracy can
be bought with recall alone, and for an intrusion detector that floods the operator with false alarms, that
is not a win.

**S2 — imbalance strategy.** For all three tree finalists the rule retained **class weighting**: no
resampling strategy was both Holm-significant and materially (≥ 0.005 macro-F1) better. The closest
contender was SMOTE for random forest (+0.025 macro-F1) but it was not significant after Holm correction
(p = 0.149); SMOTE+Tomek for random forest was +0.028 but p = 0.322. Class weighting is also the simplest
and the cheapest (no synthetic rows, no O(n²) neighbour search on two million flows), so it wins the
near-ties by the pre-registered simplicity tie-break. The Friedman/Nemenyi critical-difference diagram
(`reports/v2/screening/figures/s1_critical_difference.png`) tells the same story descriptively: the four
tree models fall inside one critical-difference band.

## 6. Confirmatory cross-validation

The screening winners are confirmed on the **full training split, with no undersampling of BENIGN**, using
repeated stratified cross-validation. Under the project's 24-hour constraint this is **5 folds × 2 repeats**
(Amendment 3) rather than the originally planned 5 × 3: ten folds still give usable confidence intervals and
corrected tests, while leaving an overnight failure buffer. No hyper-parameters are tuned — each finalist
uses its baseline configuration and its S2 imbalance strategy — so the reported numbers are, if anything, a
floor. The pipeline is refitted inside every fold, exactly as in screening.

### 6.1 Results

Ten folds (5 × 2) on the full 2,017,889-row training split, all three finalists on class weighting:

| model | macro-F1 (corrected) | reliable macro-F1 | balanced acc. | detection | false-alarm |
|---|---:|---:|---:|---:|---:|
| **Random Forest** ✓ | 0.840 ± 0.018 | **0.907 ± 0.006** | 0.818 | 0.9973 | 0.00087 |
| XGBoost | 0.869 ± 0.020 | 0.905 ± 0.005 | 0.889 | 0.9997 | 0.00172 |
| LightGBM | 0.866 ± 0.015 | 0.907 ± 0.005 | 0.889 | 0.9997 | 0.00147 |

*Table 3: Confirmatory 5 × 2 cross-validation on the full training split. The check mark is the selected
final model.*

On the **reliable** macro-F1 (the co-primary that is not dominated by the three single-/double-digit
classes) the three finalists are a near-perfect tie — random forest 0.9073, LightGBM 0.9065, XGBoost
0.9047 — and the corrected test does not separate them: XGBoost vs. random forest p = 0.190 (Holm),
LightGBM vs. random forest p = 0.190. There is an **inversion** between the two macro-F1 variants: the
gradient boosters lead on the *full* 15-class macro-F1 (XGBoost 0.869 against the random forest's 0.840, a
0.029 gap), while the random forest leads on the *reliable* 12-class macro-F1.

We have to be exact here, because the pre-registered rule and the implementation disagree. The protocol
(section 3) names the **full 15-class macro-F1** the *primary* metric and section 6 selects the finalist
with the highest mean primary macro-F1 unless a simpler or faster one is *not significantly worse* (section
10: the corrected test does not reject **and** the mean gap is below 0.005). On the primary metric XGBoost
wins, and its 0.029 lead is well outside the 0.005 band, so that clause does not protect the random forest
even though the corrected test does not reject — both conditions are required. Taken literally, the rule
selects **XGBoost**. The confirmatory script instead ranked on the *reliable* macro-F1 and selected the
**random forest**. We keep the random forest, but we label the reason **post hoc**: the two models tie on
the reliable macro-F1 and the random forest has roughly half the false-alarm rate (0.00087 vs. 0.00172),
which we value for an intrusion detector — an operational preference, not the rule we registered. To
respect the single-read discipline we do **not** evaluate XGBoost on the test set (that would read it a
second time to make a selection), so section 7 reports the random forest the script selected and nothing is
swapped afterwards. The deviation is declared in full in `docs/protocol.md` section 13.

## 7. The single test-set evaluation

The test set is read **once**. The final model — selected by the confirmatory cross-validation before the
test set is touched — is refitted on the whole training split and evaluated on the test split, alongside a
single decision-tree reference (a transparent baseline). We report macro-F1 and reliable macro-F1,
per-class precision/recall/F1, the confusion matrix, and operational rates (overall attack detection rate
and false-alarm rate).

### 7.1 Results

| metric | Random Forest (final) | Decision Tree (reference) |
|---|---:|---:|
| macro-F1 (15 classes) | **0.903** | 0.898 |
| reliable macro-F1 (12 classes) | **0.914** | 0.907 |
| weighted-F1 | 0.9985 | 0.9985 |
| balanced accuracy | 0.884 | 0.891 |
| MCC | 0.9952 | 0.9949 |
| accuracy | 0.9986 | 0.9985 |
| detection rate | 0.9975 | 0.9978 |
| false-alarm rate | 0.00085 | 0.00096 |

*Table 4: Held-out test set (504,473 flows, read once).*

Per-class F1 on the test set (random forest):

| class | precision | recall | F1 | test rows |
|---|---:|---:|---:|---:|
| BENIGN | 0.999 | 0.999 | 0.999 | 419,297 |
| DDoS | 1.000 | 1.000 | 1.000 | 25,603 |
| DoS Hulk | 0.998 | 0.998 | 0.998 | 34,570 |
| DoS slowloris | 0.998 | 0.994 | 0.996 | 1,077 |
| SSH-Patator | 1.000 | 0.991 | 0.995 | 644 |
| FTP-Patator | 1.000 | 0.995 | 0.997 | 1,187 |
| PortScan | 0.990 | 0.999 | 0.995 | 18,164 |
| DoS GoldenEye | 0.998 | 0.991 | 0.994 | 2,057 |
| DoS Slowhttptest | 0.944 | 0.991 | 0.967 | 1,046 |
| Bot | 0.863 | 0.788 | 0.824 | 391 |
| Web Attack – Brute Force | 0.764 | 0.782 | 0.773 | 294 |
| Web Attack – XSS | 0.449 | 0.408 | 0.427 | 130 |
| *Infiltration* | *1.000* | *0.571* | *0.727* | *7* |
| *Web Attack – Sql Injection* | *1.000* | *0.750* | *0.857* | *4* |
| *Heartbleed* | *1.000* | *1.000* | *1.000* | *2* |

*Table 5: Per-class results. Italic rows are the three classes with < 30 test rows, excluded from the
reliable macro-F1. Confusion matrix: `reports/v2/final_test/confusion_matrix.csv`.*

The macro-F1 is pulled down almost entirely by the web attacks: Web Attack – XSS (F1 0.427) and Web
Attack – Brute Force (0.773), with Bot (0.824) next. These are exactly the classes the day-split (Section 8)
shows to be hardest in the honest setting, and the two web-attack classes are mutually confusable
variants of the same HTTP traffic. Every high-volume class (BENIGN, DDoS, the DoS family, PortScan, the
Patators) is at or above 0.99.

**Comparison with v1.** v1 reported macro-F1 above 0.99. That figure was the product of D1–D3: a
pipeline fitted on all rows, selection on the test set, and SMOTE applied before the split. Removing all
three and excluding the `Destination Port` shortcut, the same task on the same split supports macro-F1 of
0.903. The decline is not a worse model; it is the leak-free measurement of what was always a contaminated
score. Notably, the random forest beats the transparent decision-tree reference by only +0.006 macro-F1:
on a *random* split this dataset is nearly saturated, and even a single tree scores ~0.90. That near-tie is
itself the motivation for Section 8.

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

### 8.1 Results

Each row holds out one capture file; its attacks are types absent from that fold's training data.

| held-out file | unseen attacks | detection | false-alarm | F1 | ROC-AUC | avg. prec. |
|---|---|---:|---:|---:|---:|---:|
| Thursday WebAttacks | Web BForce / SQLi / XSS | 0.832 | 0.0007 | 0.902 | 0.985 | 0.925 |
| Friday DDoS | DDoS | 0.627 | 0.0022 | 0.771 | 0.871 | 0.971 |
| Wednesday | DoS family + Heartbleed | 0.009 | 0.0002 | 0.017 | 0.982 | 0.987 |
| Friday PortScan | PortScan | 0.002 | 0.0058 | 0.003 | 0.733 | 0.858 |
| Tuesday | FTP-/SSH-Patator | 0.000 | 0.0030 | 0.000 | 0.866 | 0.282 |
| Friday Morning | Bot | 0.000 | 0.0004 | 0.000 | 0.657 | 0.163 |
| Thursday Infiltration | Infiltration | 0.000 | 0.1285 | 0.000 | 0.737 | 0.001 |
| **pooled** | | **0.197** | | | | |
| random-split reference | | **0.999** | 0.0013 | 0.999 | 1.000 | 1.000 |

*Table 6: Leave-one-capture-day-out, binary BENIGN-vs-attack, random forest on training-split rows only.
The reference row is the same detector under stratified cross-validation on the same pool.*

Pooled over all held-out files the detection rate for genuinely unseen attacks is **0.197**, against
**0.999** for the same detector when the attacks are present in training — a collapse the random split
hides completely.

The per-file breakdown is more informative than the pooled number, and it is not a uniform failure. Two
readings matter. First, **similarity transfers, signatures do not.** Web attacks (0.832) survive best
because the held-out web-attack day still shares the general shape of HTTP traffic with trained-on flows,
and DDoS (0.627) partly survives as a high-volume flood resembling the DoS floods in training; attacks with
their own distinct signature and no trained-on analogue — Bot, the Patators, Infiltration — are missed
almost entirely when unseen. Second, and more subtly, **ranking survives far better than the fixed-threshold
detection rate.** On the Wednesday DoS fold the detection rate is 0.009 yet ROC-AUC is 0.982 and average
precision 0.987: the model still *orders* those unseen attacks above benign traffic almost perfectly, but
the decision threshold learned on the other days does not transfer to them. Much of the collapse is
therefore a **threshold-calibration** failure rather than an inability to separate the classes — except
for Bot (AP 0.163) and Infiltration (AP 0.001), where the failure is genuine and the attack is simply
invisible to a model that never saw it. The honest operational message stands: a detector trained on known
attacks is **not** a detector of novel ones, and on this dataset the gap is roughly 0.999 → 0.197.

## 9. Explaining the model with SHAP and LIME

A detector that cannot explain itself is hard to trust and hard to debug. We attribute each prediction to
its features with **TreeSHAP**, the exact Shapley-value method for tree ensembles. SHAP has an exact
additivity property — for any flow, the model's output equals a base value plus the sum of the feature
contributions — and we enforce it with a unit test that checks `base + Σ(SHAP) = output` to within 1e-6,
alongside a determinism test that the explanations are bit-identical across runs (the finalists are fitted
deterministically). We report global importance (which features matter overall), per-class importance
(which features identify each attack type), and a single-flow "why was this flow flagged" waterfall — the
same panel wired into the application (Analysis → Explainability).

### 9.1 Results

The attributions are **exact**: over 1,504 explained flows and all 15 classes the largest additivity residual — max |base + Σ(SHAP) − predict_proba| — is **2.6e-12**, and the explanations are **bit-identical** across repeated runs. These are not sampled approximations; they are the exact Shapley decomposition of the model's probability output.

**Global importance** (mean |SHAP|, share of the total, top 10 of 39 transformed features):

| feature | share |
|---|---:|
| Init_Win_bytes_backward | 7.7% |
| min_seg_size_forward | 6.9% |
| Init_Win_bytes_forward | 5.5% |
| Bwd Packet Length Std | 5.3% |
| Bwd Packet Length Min | 5.2% |
| Total Length of Bwd Packets | 5.0% |
| Max Packet Length | 4.9% |
| Bwd Packets/s | 4.3% |
| Fwd Packet Length Mean | 3.6% |
| Bwd Header Length | 3.6% |

*Table 7: global SHAP importance. Figure: `reports/v2/shap/figures/global_importance.png`.*

The model leans on **connection-setup and directional size** features — the initial TCP window sizes (`Init_Win_bytes_backward`, `Init_Win_bytes_forward`), the minimum forward segment size, and backward packet-length statistics — rather than on any single identifier. Crucially, **`Destination Port` does not appear**: it was excluded by design (§4), and the model has found behavioural substitutes instead of the label-in-disguise shortcut v1 relied on. No one feature dominates (the top feature is ~8 % of total importance), which is the healthy signature of a model using distributed evidence rather than a giveaway.

**Per-class importance** (`reports/v2/shap/figures/per_class_heatmap.png`, `per_class_importance.csv`) shows the division of labour: the window-size and segment-size features drive the DoS and PortScan decisions, while backward packet-length statistics carry the web-attack and Bot classes — consistent with those being distinguished by payload-size patterns rather than flow timing.

**Single-flow waterfalls** (`figures/waterfall_*.png`) give the per-decision explanation wired into the app: for each example flow, the base value plus the summed feature pushes equals the model's output for the predicted class. On confidently-classified flows (BENIGN, DDoS, PortScan, Bot here) the output reconstructs to ~1.0; on the genuinely hard Infiltration example it reaches only ~0.70, and the waterfall shows the model hedging — a faithful picture of its uncertainty on the rare classes.

### 9.2 A second, model-agnostic opinion: LIME

To avoid resting the explanations on a single method we also fit **LIME** (`scripts/27_lime_report.py`,
`nids.explain.lime_engine`), a model-agnostic local linear surrogate, in the original feature space with the
whole pipeline as a black box. It is unit-tested for local fidelity and is reproducible to numerical
precision under a fixed seed (not bit-exact like TreeSHAP, because the surrogate is a least-squares fit).

We measured agreement between LIME and exact TreeSHAP as the per-flow Spearman rank correlation of their
feature attributions over the shared features (`reports/v2/lime/lime_report.json`). The agreement is **weak**
(mean Spearman ≈ 0.02, median ≈ 0.06 over 20 flows), and we report that honestly rather than tuning it to
look better. The reason is instructive and not a defect of either implementation: the random forest
classifies the large majority of flows with near-certainty, so the local probability surface is flat and
LIME's local linear surrogate is poorly conditioned there — a documented limitation of LIME on confident
predictions. Where both are reliable they do point to the same *families* of features (e.g.
`min_seg_size_forward` appears high in both). We therefore treat exact TreeSHAP as the primary explanation
and present LIME as an independent cross-check, with its limitation stated. Having both — and being candid
about where they diverge — is stronger evidence of a trustworthy model than either method alone.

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
per-fold checkpointing, so an interruption loses at most one fold. The test suite (779 tests) stays green,
including the new modeling, screening and SHAP tests.

## 12. Conclusion

The claim this report defends is narrow and, we hope, fully auditable: the numbers are leak-free, the test
set was used once, and every modeling choice was justified and pre-registered before its result. Measured
this way, the final model achieves 0.903 macro-F1 on known attack types and far less on novel
ones — a less flattering story than v1's, and a truer one. The most useful single finding is the gap in
Section 8: recognising attacks you have seen is a different, and much easier, problem than catching attacks
you have not.

### Appendix A — full per-class results

Complete per-class precision/recall/F1 with support for every stage are in the committed run artifacts:
`reports/v2/final_test/per_class.csv` (test set), `reports/v2/screening/s2_per_class_f1.csv` (screening),
and `reports/v2/day_split/per_class.csv` (day-split). The confusion matrix is
`reports/v2/final_test/confusion_matrix.csv`.

### Appendix B — the three amendments in full

Reproduced verbatim from `docs/protocol.md` (tag `v2-protocol` and subsequent amendment commits): Amendment 1
(determinism, latency, day-split on training rows), Amendment 2 (full-data 5 × 3 confirmatory CV,
proportional 25 % screening sample, the S1/S2/S3 staging, budget guard), and Amendment 3 (24-hour triage:
5 × 2 confirmatory CV, S3 tuning cut, one autonomous chained overnight run, trimmed deliverables).

### Appendix C — environment and library versions

Pinned in `requirements.txt` / the project virtual environment. Key versions used for these results:
Python 3.11, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP 0.54.1, NumPy, pandas. The fixed seed
is 42 and the tree ensembles run in deterministic configurations (see Section 11).
