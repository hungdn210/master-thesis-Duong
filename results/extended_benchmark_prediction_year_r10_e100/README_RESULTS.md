# Extended Bankruptcy Benchmark Results

Configuration: 20 models, 10 random undersampling runs, 100 estimators for estimator-based models, split by prediction/event year.

## Quality Checks

- `actual_all_runs_rows`: `1800`
- `expected_all_runs_rows`: `1800`
- `actual_validation_summary_rows`: `180`
- `expected_summary_rows`: `180`
- `actual_selected_rows`: `180`
- `all_runs_complete`: `True`
- `summary_complete`: `True`
- `validation_auc_nan`: `0`
- `test_auc_nan`: `0`
- `runs_per_model_window_min`: `10`
- `runs_per_model_window_max`: `10`

## Best Model Per Task/Window By Mean Validation AUC

| task | window | model | validation_auc_mean | validation_auc_std | test_auc_mean | test_auc_std | runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | 1 | random_forest | 0.8875 | 0.0117 | 0.8363 | 0.0079 | 10 |
| T1 | 2 | random_forest | 0.8884 | 0.0120 | 0.8436 | 0.0082 | 10 |
| T1 | 3 | random_forest | 0.8885 | 0.0078 | 0.8420 | 0.0117 | 10 |
| T1 | 4 | random_forest | 0.8850 | 0.0092 | 0.8464 | 0.0105 | 10 |
| T1 | 5 | hist_gradient_boosting | 0.8934 | 0.0079 | 0.8615 | 0.0102 | 10 |
| T2 | 2 | adaboost | 0.8086 | 0.0181 | 0.7350 | 0.0191 | 10 |
| T2 | 3 | random_forest | 0.7308 | 0.0194 | 0.6667 | 0.0191 | 10 |
| T2 | 4 | random_forest | 0.6488 | 0.0247 | 0.6342 | 0.0193 | 10 |
| T2 | 5 | random_forest | 0.6282 | 0.0155 | 0.6184 | 0.0160 | 10 |

## Main Files

- `all_runs.csv`
- `validation_summary.csv`
- `selected_test_metrics.csv`
- `selected_compact_test_metrics.csv`
- `best_by_window_validation_auc.csv`
- `best_by_window_test_auc.csv`
- `leaderboard_validation_auc.csv`
- `quality_checks.json`
- `run_metadata.json`

## Figures

- `figures/t1_test_auc_mean.png`
- `figures/t1_validation_auc_mean.png`
- `figures/t2_test_auc_mean.png`
- `figures/t2_validation_auc_mean.png`
