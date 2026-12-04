# Screening (v2, task A1)

Protocol: `docs/protocol.md`, Amendment 2. Sample: **504,513** training rows, a stratified 25% of the training split with classes below 120 rows kept whole (BENIGN share 83.1%, as in the full data). 65 features (`Destination Port` excluded). `StratifiedKFold(5, shuffle=True, random_state=42)`, the same folds for every run. No test row is read. Scores are **prior-corrected** (each validation row weighs full count / sample count of its class); `reliable` leaves out the classes with fewer than 30 test rows (Heartbleed, Sql Injection, Infiltration).

## Sample

| class | train_full | sample | test_support | weight |
|---|---:|---:|---:|---:|
| BENIGN | 1677187 | 419297 | 419297 | 4.000 |
| Bot | 1562 | 390 | 391 | 4.005 |
| DDoS | 102413 | 25603 | 25603 | 4.000 |
| DoS GoldenEye | 8229 | 2057 | 2057 | 4.000 |
| DoS Hulk | 138279 | 34570 | 34570 | 4.000 |
| DoS Slowhttptest | 4182 | 1046 | 1046 | 3.998 |
| DoS slowloris | 4308 | 1077 | 1077 | 4.000 |
| FTP-Patator | 4746 | 1186 | 1187 | 4.002 |
| Heartbleed | 9 | 9 | 2 | 1.000 |
| Infiltration | 29 | 29 | 7 | 1.000 |
| PortScan | 72655 | 18164 | 18164 | 4.000 |
| SSH-Patator | 2575 | 644 | 644 | 3.998 |
| Web Attack - Brute Force | 1176 | 294 | 294 | 4.000 |
| Web Attack - Sql Injection | 17 | 17 | 4 | 1.000 |
| Web Attack - XSS | 522 | 130 | 130 | 4.015 |

## S1 - candidate ranking (class weighting)

| model | macro_f1_corrected_mean | macro_f1_corrected_std | reliable_macro_f1_corrected_mean | macro_f1_plain_mean | balanced_accuracy_mean | mcc_corrected_mean | detection_rate_mean | false_alarm_rate_mean | fit_seconds_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.8534 | 0.0227 | 0.8992 | 0.8767 | 0.8975 | 0.9938 | 0.9994 | 0.0017 | 107.5720 |
| LightGBM | 0.8490 | 0.0274 | 0.8994 | 0.8671 | 0.8827 | 0.9944 | 0.9991 | 0.0014 | 123.1080 |
| Random Forest | 0.8466 | 0.0170 | 0.8901 | 0.8465 | 0.8245 | 0.9944 | 0.9959 | 0.0008 | 70.1140 |
| Extra Trees | 0.8452 | 0.0334 | 0.8845 | 0.8466 | 0.8213 | 0.9922 | 0.9944 | 0.0012 | 35.7540 |
| Decision Tree | 0.8227 | 0.0252 | 0.8856 | 0.8409 | 0.8341 | 0.9937 | 0.9969 | 0.0011 | 14.1880 |
| Logistic Regression | 0.4892 | 0.0282 | 0.5645 | 0.5025 | 0.9001 | 0.7446 | 0.9964 | 0.1329 | 141.9540 |
| Dummy | 0.0501 | 0.0232 | 0.0627 | 0.0501 | 0.0667 | 0.0000 | 0.2000 | 0.2000 | 7.8080 |

Corrected resampled t-test of each candidate against the best (**XGBoost**), Holm over 6 comparisons:

| name | mean_diff | std_diff | t | p | p_holm |
|---|---:|---:|---:|---:|---:|
| LightGBM | -0.0044 | 0.0297 | -0.2220 | 0.8352 | 1.0000 |
| Random Forest | -0.0068 | 0.0180 | -0.5618 | 0.6042 | 1.0000 |
| Extra Trees | -0.0082 | 0.0227 | -0.5396 | 0.6181 | 1.0000 |
| Decision Tree | -0.0307 | 0.0284 | -1.6111 | 0.1824 | 0.7298 |
| Logistic Regression | -0.3642 | 0.0400 | -13.5908 | 0.0002 | 0.0008 |
| Dummy | -0.8033 | 0.0420 | -28.4843 | 0.0000 | 0.0001 |

Friedman chi2 = 21.26 (p = 0.00165); Nemenyi CD = 4.03 ranks over 5 folds. **Descriptive only** (protocol Amendment 1, item 5).

![CD diagram](figures/s1_critical_difference.png)

## S2 - imbalance strategy per finalist

Decision rule (Amendment 2, item 4): class weighting is kept unless another strategy is significantly better (corrected t-test, Holm over 4 comparisons, alpha 0.05) **and** gains >= 0.005 prior-corrected macro F1.

### Random Forest

| strategy | macro_f1_corrected_mean | macro_f1_corrected_std | reliable_macro_f1_corrected_mean | macro_f1_plain_mean | detection_rate_mean | false_alarm_rate_mean | fit_seconds_mean | rows_after_resampling_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| class_weight | 0.8466 | 0.0170 | 0.8901 | 0.8465 | 0.9959 | 0.0008 | 70.1140 | 403610.4000 |
| none | 0.8507 | 0.0339 | 0.8925 | 0.8521 | 0.9964 | 0.0008 | 76.4060 | 403610.4000 |
| undersample | 0.8566 | 0.0261 | 0.8936 | 0.8580 | 0.9979 | 0.0015 | 25.8020 | 152032.4000 |
| smote | 0.8713 | 0.0240 | 0.9017 | 0.8741 | 0.9976 | 0.0011 | 80.7900 | 453107.2000 |
| smote_tomek | 0.8746 | 0.0265 | 0.9000 | 0.8744 | 0.9973 | 0.0011 | 643.0720 | 452815.8000 |

| name | mean_diff | std_diff | t | p | p_holm |
|---|---:|---:|---:|---:|---:|
| none | 0.0041 | 0.0277 | 0.2194 | 0.8371 | 1.0000 |
| undersample | 0.0100 | 0.0208 | 0.7157 | 0.5137 | 1.0000 |
| smote | 0.0247 | 0.0120 | 3.0717 | 0.0372 | 0.1489 |
| smote_tomek | 0.0280 | 0.0202 | 2.0705 | 0.1072 | 0.3215 |

**Chosen: `class_weight`** - no strategy is significantly (Holm) and materially (>= 0.005) better than class weighting.

### XGBoost

| strategy | macro_f1_corrected_mean | macro_f1_corrected_std | reliable_macro_f1_corrected_mean | macro_f1_plain_mean | detection_rate_mean | false_alarm_rate_mean | fit_seconds_mean | rows_after_resampling_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| class_weight | 0.8534 | 0.0227 | 0.8992 | 0.8767 | 0.9994 | 0.0017 | 107.5720 | 403610.4000 |
| none | 0.8570 | 0.0148 | 0.8967 | 0.8622 | 0.9975 | 0.0009 | 90.9940 | 403610.4000 |
| undersample | 0.8829 | 0.0148 | 0.9033 | 0.8880 | 0.9988 | 0.0013 | 42.6960 | 152032.4000 |
| smote | 0.8923 | 0.0124 | 0.9025 | 0.8922 | 0.9985 | 0.0012 | 109.9980 | 453107.2000 |
| smote_tomek | 0.8930 | 0.0113 | 0.9033 | 0.8928 | 0.9983 | 0.0012 | 670.6120 | 452815.8000 |

| name | mean_diff | std_diff | t | p | p_holm |
|---|---:|---:|---:|---:|---:|
| none | 0.0036 | 0.0352 | 0.1530 | 0.8858 | 0.8858 |
| undersample | 0.0295 | 0.0327 | 1.3443 | 0.2500 | 0.5001 |
| smote | 0.0389 | 0.0248 | 2.3399 | 0.0794 | 0.3176 |
| smote_tomek | 0.0396 | 0.0260 | 2.2727 | 0.0855 | 0.3176 |

**Chosen: `class_weight`** - no strategy is significantly (Holm) and materially (>= 0.005) better than class weighting.

### LightGBM

| strategy | macro_f1_corrected_mean | macro_f1_corrected_std | reliable_macro_f1_corrected_mean | macro_f1_plain_mean | detection_rate_mean | false_alarm_rate_mean | fit_seconds_mean | rows_after_resampling_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| class_weight | 0.8490 | 0.0274 | 0.8994 | 0.8671 | 0.9991 | 0.0014 | 123.1080 | 403610.4000 |
| none | 0.8442 | 0.0133 | 0.9042 | 0.8508 | 0.9977 | 0.0008 | 120.3860 | 403610.4000 |
| undersample | 0.8662 | 0.0193 | 0.9037 | 0.8771 | 0.9987 | 0.0012 | 54.9620 | 152032.4000 |
| smote | 0.8697 | 0.0163 | 0.9013 | 0.8839 | 0.9984 | 0.0011 | 132.3580 | 453107.2000 |
| smote_tomek | 0.8770 | 0.0162 | 0.9021 | 0.8875 | 0.9984 | 0.0011 | 707.8740 | 452815.8000 |

| name | mean_diff | std_diff | t | p | p_holm |
|---|---:|---:|---:|---:|---:|
| none | -0.0048 | 0.0305 | -0.2329 | 0.8273 | 1.0000 |
| undersample | 0.0172 | 0.0192 | 1.3338 | 0.2532 | 1.0000 |
| smote | 0.0208 | 0.0289 | 1.0696 | 0.3451 | 1.0000 |
| smote_tomek | 0.0280 | 0.0421 | 0.9915 | 0.3776 | 1.0000 |

**Chosen: `class_weight`** - no strategy is significantly (Holm) and materially (>= 0.005) better than class weighting.

### Per-class F1 (pooled out-of-fold, prior-corrected)

| class | test_support | Random Forest | none | Random Forest | class_weight | Random Forest | undersample | Random Forest | smote | Random Forest | smote_tomek | XGBoost | none | XGBoost | class_weight | XGBoost | undersample | XGBoost | smote | XGBoost | smote_tomek | LightGBM | none | LightGBM | class_weight | LightGBM | undersample | LightGBM | smote | LightGBM | smote_tomek |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BENIGN | 419297 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |
| Bot | 391 | 0.772 | 0.776 | 0.774 | 0.771 | 0.783 | 0.796 | 0.735 | 0.768 | 0.778 | 0.784 | 0.797 | 0.768 | 0.772 | 0.793 | 0.787 |
| DDoS | 25603 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 1.000 | 0.999 | 1.000 | 0.999 | 0.999 | 1.000 | 1.000 |
| DoS GoldenEye | 2057 | 0.994 | 0.994 | 0.993 | 0.993 | 0.994 | 0.994 | 0.989 | 0.994 | 0.993 | 0.994 | 0.995 | 0.992 | 0.995 | 0.995 | 0.995 |
| DoS Hulk | 34570 | 0.998 | 0.998 | 0.997 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 | 0.998 | 0.999 | 0.999 | 0.999 | 0.998 | 0.999 |
| DoS Slowhttptest | 1046 | 0.961 | 0.963 | 0.960 | 0.964 | 0.964 | 0.962 | 0.960 | 0.960 | 0.963 | 0.962 | 0.961 | 0.958 | 0.960 | 0.963 | 0.963 |
| DoS slowloris | 1077 | 0.991 | 0.992 | 0.992 | 0.991 | 0.991 | 0.993 | 0.989 | 0.991 | 0.992 | 0.992 | 0.993 | 0.992 | 0.992 | 0.993 | 0.992 |
| FTP-Patator | 1187 | 0.997 | 0.997 | 0.996 | 0.998 | 0.998 | 0.998 | 0.997 | 0.997 | 0.999 | 0.999 | 0.999 | 0.998 | 0.999 | 0.999 | 0.999 |
| Heartbleed | 2 | 0.941 | 0.941 | 0.941 | 0.941 | 0.941 | 0.800 | 0.818 | 0.941 | 0.941 | 0.941 | 0.700 | 0.692 | 0.762 | 0.762 | 0.941 |
| Infiltration | 7 | 0.766 | 0.766 | 0.816 | 0.816 | 0.816 | 0.766 | 0.600 | 0.816 | 0.840 | 0.840 | 0.778 | 0.636 | 0.724 | 0.840 | 0.840 |
| PortScan | 18164 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 | 0.994 | 0.995 | 0.995 | 0.995 | 0.995 | 0.995 | 0.994 | 0.995 | 0.995 |
| SSH-Patator | 644 | 0.982 | 0.981 | 0.984 | 0.989 | 0.990 | 0.989 | 0.994 | 0.991 | 0.991 | 0.991 | 0.990 | 0.987 | 0.990 | 0.992 | 0.991 |
| Web Attack - Brute Force | 294 | 0.726 | 0.740 | 0.727 | 0.702 | 0.697 | 0.728 | 0.767 | 0.746 | 0.709 | 0.706 | 0.767 | 0.747 | 0.762 | 0.704 | 0.708 |
| Web Attack - Sql Injection | 4 | 0.385 | 0.381 | 0.385 | 0.552 | 0.640 | 0.571 | 0.500 | 0.611 | 0.786 | 0.786 | 0.385 | 0.390 | 0.600 | 0.585 | 0.533 |
| Web Attack - XSS | 130 | 0.307 | 0.254 | 0.316 | 0.429 | 0.398 | 0.311 | 0.382 | 0.402 | 0.420 | 0.423 | 0.363 | 0.364 | 0.387 | 0.386 | 0.401 |

Fit times were measured on the protocol's 6 threads and are indicative (the machine was not kept idle during screening).
