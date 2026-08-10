# Bankruptcy Paper Reproduction

Paper: Lombardo et al., 2022, *Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks*.

## What Is Implemented

This reproduction follows the paper where it is explicit:

- 18 accounting features: `X1` to `X18`
- event reconstruction: a failed company's final observed fiscal year is the pre-bankruptcy year
- temporal split: train `1999-2011`, validation `2012-2014`, test `2015-2018`
- T1: historical window length `WL=1..5`, next-year bankruptcy target
- T2: look-ahead window `LAW=2..5`
- random undersampling: every run keeps all bankrupt training samples and samples the same number of healthy samples
- paper models: SVM, ANN/MLP, Logistic Regression, AdaBoost, Random Forest, Gradient Boosting, XGBoost
- extended models: 20 classical ML baselines, including tree, bagging, boosting, linear, SVM, KNN, Naive Bayes, and discriminant-analysis models
- 500 estimators for RF/AdaBoost/GradientBoosting/XGBoost by default
- metrics: AUC, TP/FN/FP/TN, micro-F1, macro-F1, type I/II error, precision/recall for both classes

The paper does **not** specify exact seeds, scaler choices, XGBoost version/defaults, ANN framework, ANN random/grid search, or the precise rule for picking one model from 100 undersampled runs. The script makes these choices explicit and reproducible.

## Setup

Any Python >= 3.11 works; the current `.venv` was built from the
`bankruptcy_seq` conda interpreter (see PROJECT_STRUCTURE.md → Environments):

```bash
~/miniforge3/envs/bankruptcy_seq/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Audit Dataset / Rebuild Table 1

```bash
.venv/bin/python reproduce_bankruptcy.py profile
```

Outputs:

- `results/profile/dataset_profile.json`
- `results/profile/table1_reconstructed.csv`

The important check is `table1_matches_paper: true`. This confirms the target event reconstruction matches Table 1 in the paper.

## Quick Smoke Test

This runs a small, fast subset to verify the pipeline.

```bash
.venv/bin/python reproduce_bankruptcy.py run \
  --runs 2 \
  --estimators 20 \
  --models logistic_regression,random_forest \
  --t1-windows 1 \
  --t2-windows 2 \
  --output-dir results/smoke
```

## Full Paper-Scale Run

```bash
.venv/bin/python reproduce_bankruptcy.py run \
  --runs 100 \
  --estimators 500 \
  --output-dir results/full
```

Outputs:

- `all_runs.csv`: every model/window/run with validation and test metrics
- `validation_summary.csv`: mean/std/min/max validation AUC, analogous to Figures 5/6/8
- `selected_test_metrics.csv`: one selected run per model/window, chosen by best validation AUC
- `run_metadata.json`: all assumptions and command settings

## Extended 20-Model Runs

The script supports two aliases:

- `--models paper`: the 7 models used in the paper
- `--models extended`: 20 models total

The extended set is:

```text
svm, ann, logistic_regression, adaboost, random_forest,
gradient_boosting, xgboost, decision_tree, extra_tree,
extra_trees, bagging_tree, hist_gradient_boosting, knn_5,
gaussian_nb, lda, qda, ridge_classifier, sgd_log_loss,
sgd_hinge, linear_svm
```

Quick extended benchmark:

```bash
.venv/bin/python reproduce_bankruptcy.py run \
  --models extended \
  --runs 3 \
  --estimators 20 \
  --t1-windows 1 \
  --t2-windows 2 \
  --output-dir results/extended_quick
```

Saved extended benchmark used for the current analysis:

```bash
.venv/bin/python reproduce_bankruptcy.py run \
  --models extended \
  --runs 10 \
  --estimators 100 \
  --split-basis prediction_year \
  --progress-every 5 \
  --output-dir results/extended_benchmark_prediction_year_r10_e100
```

This run writes checkpointed outputs after each task/window. Resume an interrupted run with the same command plus:

```bash
--resume
```

Full extended run:

```bash
.venv/bin/python reproduce_bankruptcy.py run \
  --models extended \
  --runs 100 \
  --estimators 500 \
  --output-dir results/full_extended
```

The full extended run is much heavier than the paper-scale run because it fits 20 models across all T1/T2 windows and 100 undersampling repetitions.

## Important Target Note

The raw CSV's `status_label` is repeated on every row of a failed company. Using it directly as a per-year label is not the paper's Table 1 target. The script defaults to:

```bash
--label-strategy event
```

For auditing only, you can run:

```bash
--label-strategy status
```

That intentionally uses the repeated raw status and should not be treated as the main paper reproduction.

## Reproducibility Caveat

`profile` reconstructs Table 1 exactly. Tables 4 and 5 are harder to reproduce bit-for-bit from the paper alone because the paper does not provide seeds, scaler choices, ANN tuning/search details, XGBoost version/defaults, or the exact run-selection rule after 100 undersampled repetitions.

The default run follows the paper text: split by feature fiscal years. You can audit an alternative split by predicted/event years:

```bash
.venv/bin/python reproduce_bankruptcy.py run \
  --split-basis prediction_year \
  --runs 100 \
  --estimators 500 \
  --output-dir results/full_prediction_year_split
```

For T2, the default target is exact `event_year == feature_year + LAW`. To evaluate survival-within-window instead:

```bash
--t2-target within
```
