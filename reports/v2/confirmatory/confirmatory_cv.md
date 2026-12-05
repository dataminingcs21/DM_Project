# Confirmatory cross-validation (v2, full data)

Protocol: `docs/protocol.md`, Amendment 3. **5x2 RepeatedStratifiedKFold** on all **2,017,889** training-split rows, no BENIGN cap, 65 features (`Destination Port` excluded). Each finalist uses its S2-chosen imbalance strategy and the baseline configuration of `nids.evaluation.pipeline_benchmark` (no hyper-parameter tuning, Amendment 3). The preprocessing is refitted inside every fold. **No test row is read.**

## Finalists

| model | strategy | n_folds | macro_f1_corrected_mean | macro_f1_corrected_std | reliable_macro_f1_corrected_mean | reliable_macro_f1_corrected_std | balanced_accuracy_mean | mcc_corrected_mean | detection_rate_mean | false_alarm_rate_mean | fit_seconds_mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | class_weight | 10 | 0.8396 | 0.0178 | 0.9073 | 0.0061 | 0.8182 | 0.9950 | 0.9973 | 0.0009 | 438.1470 |
| XGBoost | class_weight | 10 | 0.8687 | 0.0201 | 0.9047 | 0.0051 | 0.8886 | 0.9939 | 0.9997 | 0.0017 | 424.4310 |
| LightGBM | class_weight | 10 | 0.8664 | 0.0145 | 0.9065 | 0.0054 | 0.8887 | 0.9945 | 0.9997 | 0.0015 | 506.6910 |

Corrected resampled t-test of each finalist against the selected model (**Random Forest**), Holm over 2 comparisons:

| name | mean_diff | std_diff | t | p | p_holm |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.0291 | 0.0281 | 1.7474 | 0.1145 | 0.1901 |
| LightGBM | 0.0267 | 0.0242 | 1.8649 | 0.0951 | 0.1901 |

**Selected final model: Random Forest** with strategy `class_weight` (best mean reliable macro F1; tie-break plain macro F1). This selection, fixed before the test set is touched, is carried into the day-split and the single test-set evaluation.

Run time 238.5 min (machine not necessarily idle).
