# Headline: detecting attacks never seen in training (v2, training split only)

Protocol: `docs/protocol.md`, Amendment 1 item 4. Binary BENIGN-vs-attack detector, model **random_forest**, port-free feature set. The experiment runs on the **740,702 training-split rows only** (BENIGN capped, every attack kept), so it reads **no test row** and is not affected by the test-set contamination of section 2. Each fold holds out one capture file, whose attack types are unseen in training.

## Leave-one-capture-file-out

| held_out | unseen_attacks | attack_rows | detection_rate | false_alarm_rate | f1_attack | roc_auc | train_rows | seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Friday-Afternoon-DDos | DDoS | 102413 | 0.6270 | 0.0022 | 0.7705 | 0.8715 | 620296 | 100.6000 |
| Friday-Afternoon-PortScan | PortScan | 72655 | 0.0016 | 0.0058 | 0.0033 | 0.7333 | 644587 | 94.3000 |
| Friday-Morning | Bot | 1562 | 0.0000 | 0.0004 | 0.0000 | 0.6567 | 704974 | 95.2000 |
| Thursday-Afternoon-Infilteration | Infiltration | 29 | 0.0000 | 0.1285 | 0.0000 | 0.7369 | 693805 | 93.5000 |
| Thursday-Morning-WebAttacks | Web Attack - Brute Force, Web Attack - Sql Injection, Web Attack - XSS | 1715 | 0.8321 | 0.0007 | 0.9023 | 0.9852 | 709515 | 95.8000 |
| Tuesday | FTP-Patator, SSH-Patator | 7321 | 0.0001 | 0.0030 | 0.0003 | 0.8661 | 656812 | 89.7000 |
| Wednesday | DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS slowloris, Heartbleed | 155007 | 0.0086 | 0.0002 | 0.0170 | 0.9821 | 510090 | 65.9000 |

Pooled over all held-out files, attack flows weighted: detection rate **0.1969**.

## Same detector, same rows, stratified 5-fold CV (the optimistic setting)

Detection rate 0.9989, false-alarm rate 0.0013, F1 0.9987, ROC-AUC 0.9999 (mean over 5 folds).

## Per attack class: unseen vs seen

`detected_unseen` = share flagged when the class was never in training; `detected_random_split` = share flagged under the random split, where the class was in training. The gap is what the random split hides.

| class | held_out_day | rows | detected_unseen | detected_random_split | gap |
|---|---|---:|---:|---:|---:|
| PortScan | Friday-Afternoon-PortScan | 72655 | 0.002 | 1.000 | -0.998 |
| FTP-Patator | Tuesday | 4746 | 0.000 | 0.998 | -0.998 |
| DoS slowloris | Wednesday | 4308 | 0.001 | 0.997 | -0.996 |
| SSH-Patator | Tuesday | 2575 | 0.000 | 0.995 | -0.995 |
| DoS Hulk | Wednesday | 138279 | 0.009 | 0.999 | -0.991 |
| DoS Slowhttptest | Wednesday | 4182 | 0.007 | 0.997 | -0.990 |
| DoS GoldenEye | Wednesday | 8229 | 0.011 | 0.999 | -0.988 |
| Heartbleed | Wednesday | 9 | 0.000 | 0.917 | -0.917 |
| Bot | Friday-Morning | 1562 | 0.000 | 0.916 | -0.916 |
| Infiltration | Thursday-Afternoon-Infilteration | 29 | 0.000 | 0.563 | -0.563 |
| Web Attack - Sql Injection | Thursday-Morning-WebAttacks | 17 | 0.118 | 0.648 | -0.530 |
| DDoS | Friday-Afternoon-DDos | 102413 | 0.627 | 1.000 | -0.373 |
| Web Attack - Brute Force | Thursday-Morning-WebAttacks | 1176 | 0.815 | 0.989 | -0.173 |
| Web Attack - XSS | Thursday-Morning-WebAttacks | 522 | 0.893 | 0.954 | -0.061 |

