# Final test-set evaluation (v2, task A6)

Protocol: `docs/protocol.md`, sections 7 and 11. The test split (**504,473** rows) is read **once**, by the final pipeline refitted on the whole training split and by the Decision-Tree reference. Final model: **random_forest** with strategy `class_weight` (confirmatory CV (best mean reliable macro F1)). 65 features (`Destination Port` excluded). Numbers are reported as measured.

## Headline

| metric | final | decision_tree |
|---|---:|---:|
| macro F1 (all 15 classes) | 0.9033 | 0.8977 |
| reliable macro F1 (12 classes >= 30 test rows) | 0.9138 | 0.9068 |
| weighted F1 | 0.9985 | 0.9985 |
| balanced accuracy | 0.8838 | 0.8914 |
| MCC | 0.9952 | 0.9949 |
| accuracy | 0.9986 | 0.9985 |
| attack detection rate | 0.9975 | 0.9978 |
| false-alarm rate | 0.0009 | 0.0010 |

`reliable macro F1` leaves out Heartbleed, Sql Injection and Infiltration (fewer than 30 test rows), whose single-digit supports make their per-class F1 unstable.

## Per-class (final model)

| class | precision | recall | f1 | test_support | reliable |
|---|---:|---:|---:|---:|---:|
| BENIGN | 0.9995 | 0.9991 | 0.9993 | 419297 | True |
| DoS Hulk | 0.9976 | 0.9978 | 0.9977 | 34570 | True |
| DDoS | 1.0000 | 0.9998 | 0.9999 | 25603 | True |
| PortScan | 0.9902 | 0.9991 | 0.9946 | 18164 | True |
| DoS GoldenEye | 0.9976 | 0.9912 | 0.9944 | 2057 | True |
| FTP-Patator | 1.0000 | 0.9949 | 0.9975 | 1187 | True |
| DoS slowloris | 0.9981 | 0.9935 | 0.9958 | 1077 | True |
| DoS Slowhttptest | 0.9436 | 0.9914 | 0.9669 | 1046 | True |
| SSH-Patator | 1.0000 | 0.9907 | 0.9953 | 644 | True |
| Bot | 0.8627 | 0.7877 | 0.8235 | 391 | True |
| Web Attack - Brute Force | 0.7641 | 0.7823 | 0.7731 | 294 | True |
| Web Attack - XSS | 0.4492 | 0.4077 | 0.4274 | 130 | True |
| Infiltration | 1.0000 | 0.5714 | 0.7273 | 7 | False |
| Web Attack - Sql Injection | 1.0000 | 0.7500 | 0.8571 | 4 | False |
| Heartbleed | 1.0000 | 1.0000 | 1.0000 | 2 | False |

The fitted final pipeline is saved to `artifacts/models/v2_final/` and the test predictions to `reports/v2/final_test` (so every figure and table can be regenerated without reading the test set again). Pre-registered statistics (bootstrap CIs, McNemar, Clopper-Pearson) are in `statistics.md` (`scripts/29_test_statistics.py`, same predictions).

Final-model fit 407.6 s; total run 8.6 min.
