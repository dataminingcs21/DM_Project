# Timing probe for the confirmatory cross-validation (task A1)

One full-data fit per finalist: 2,017,889 training rows, 65 features (Destination Port excluded), 6 threads, 8 logical CPUs, 31.8 GB RAM. No test row was read and no quality metric was computed.

| model | fit (min) | predict (s / 100k) | peak RAM (GB) | CV 5x3, central (h) | CV 5x3, upper (h) | final refit (h) |
|---|---:|---:|---:|---:|---:|---:|
| random_forest | 8.7 | 1.14 | 8.86 | 1.77 | 2.2 | 0.15 |
| xgboost | 7.3 | 2.39 | 9.14 | 1.49 | 1.85 | 0.12 |
| lightgbm | 10.1 | 10.33 | 8.86 | 2.19 | 2.69 | 0.17 |

**Total for all finalists: 5.89 h central, 7.18 h upper bound; budget 8.0 h.** The upper bound fits the budget: full data, 5 folds x 3 repeats.

LightGBM is timed with `deterministic=True, force_col_wise=True` (Amendment 1); without them its full fit took 9.7 min. Random Forest and XGBoost come from the first run (`timing_probe_run1_lightgbm_nondeterministic.json`).

Central estimate: a fold trains on 4/5 of the rows (0.8 x the full fit). Upper bound: every fit costs a full fit.
