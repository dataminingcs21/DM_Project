# Test-set statistics (v2, task A6 — pre-registered, docs/protocol.md section 10)

Computed from the saved predictions in `reports/v2/final_test` only (`y_test.npy`, `pred_final.npy`, `pred_reference.npy`); the test set is **not** read again and no model is refitted. Final model: **random_forest**; reference: **decision_tree**. Bootstrap: 1000 stratified replicates, seed 42, 95 % percentile intervals.

## 1. Headline metrics with 95 % bootstrap CIs (final model)

| metric | estimate [95 % CI] |
|---|---|
| macro F1 (all 15 classes) | 0.9033 [0.8658, 0.9270] |
| reliable macro F1 (12 classes) | 0.9138 [0.9056, 0.9224] |
| balanced accuracy | 0.8838 [0.8450, 0.9205] |
| MCC | 0.9952 [0.9949, 0.9955] |

## 2. Per-class F1 with 95 % bootstrap CIs (final model)

| class | F1 [95 % CI] | reliable |
|---|---|---|
| Heartbleed | 1.0000 [1.0000, 1.0000] | no |
| DDoS | 0.9999 [0.9997, 1.0000] | yes |
| BENIGN | 0.9993 [0.9993, 0.9994] | yes |
| DoS Hulk | 0.9977 [0.9974, 0.9980] | yes |
| FTP-Patator | 0.9975 [0.9953, 0.9992] | yes |
| DoS slowloris | 0.9958 [0.9930, 0.9986] | yes |
| SSH-Patator | 0.9953 [0.9914, 0.9984] | yes |
| PortScan | 0.9946 [0.9939, 0.9953] | yes |
| DoS GoldenEye | 0.9944 [0.9922, 0.9966] | yes |
| DoS Slowhttptest | 0.9669 [0.9592, 0.9741] | yes |
| Web Attack - Sql Injection | 0.8571 [0.4000, 1.0000] | no |
| Bot | 0.8235 [0.7940, 0.8507] | yes |
| Web Attack - Brute Force | 0.7731 [0.7401, 0.8064] | yes |
| Infiltration | 0.7273 [0.2500, 0.9231] | no |
| Web Attack - XSS | 0.4274 [0.3529, 0.5019] | yes |

## 3. Final model vs Decision-Tree reference

**McNemar's test** (chi-square (continuity-corrected)): discordant pairs b = 192 (final wrong, reference right), c = 238 (final right, reference wrong); statistic = 4.7093, p = 0.0300.

**Paired bootstrap of the macro-F1 difference** (final - reference): 0.0057 [-0.0177, 0.0242]; the interval includes zero.

## 4. Tiny classes: exact (Clopper-Pearson) 95 % interval on recall

| class | detected / support | recall [95 % CI] |
|---|---|---|
| Heartbleed | 2 / 2 | 1.0000 [0.1581, 1.0000] |
| Infiltration | 4 / 7 | 0.5714 [0.1841, 0.9010] |
| Web Attack - Sql Injection | 3 / 4 | 0.7500 [0.1941, 0.9937] |

*A handful of true rows means the recall of a tiny class is one of a few discrete values; the exact interval spans almost the whole unit interval and no claim rests on these point values.*

