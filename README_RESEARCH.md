# Research Pipeline: Horizon-Aware Bankruptcy Early Warning

This document describes the advanced dissertation/paper pipeline implemented in
the modular `src/bankruptcy_research/` package. The root `bankruptcy_research.py`
file is now only a compatibility CLI wrapper. The original paper reproduction
baseline remains in `reproduce_bankruptcy.py`.

See `PROJECT_STRUCTURE.md` for the full module map.

## Project Layout

- `src/bankruptcy_research/`: production-style research package.
- `configs/`: experiment presets for smoke, development, and final runs.
- `data/raw/`: immutable source data; the CSV is linked here for the research CLI.
- `data/external/`: optional external macro snapshots.
- `data/fred_cache/`: cached FRED raw series.
- `results/`: generated experiment outputs.

Optional editable install:

```bash
.venv/bin/pip install -e .
```

After editable install, this also works:

```bash
bankruptcy-research run --models logistic_regression --feature-blocks raw --horizons 1 --runs 1
```

## Config Presets

The `configs/` directory stores command presets:

- `configs/research_smoke.json`: fast validation run.
- `configs/research_main.json`: development-scale dissertation benchmark.
- `configs/research_final.json`: heavy final benchmark target.

The CLI remains explicit by design; these config files are documented presets
for reproducibility and review.

## Research Contribution

The pipeline moves beyond a plain 20-model benchmark by adding:

- horizon-aware bankruptcy labels: `event_1y`, `within_horizon`, `exact_horizon`, and `static_status` audit labels;
- leakage-safe chronological splits by prediction year;
- finance-domain ratios, temporal deterioration features, industry-year adjustment, and FRED macro variables;
- 20 model families plus rule-based Altman scores as engineered features;
- selective ensembles: weighted soft voting, rank averaging, all-model voting, and chronological stacking;
- calibration, threshold selection, cost-sensitive metrics, and top-K risk capture;
- SHAP explainability for the best tree-compatible model;
- deep sequence models (LSTM, GRU, iTransformer) on the raw multi-year time series,
  benchmarked against the classical models on the identical leakage-safe protocol.
- discrete-time survival / hazard models that convert one-period bankruptcy
  hazards into cumulative 1-5 year risk curves.

## Split Design

Rows are split by `basis_year = fiscal_year + horizon`, not by random sampling:

- train core: 1999-2009;
- calibration: 2010-2011;
- validation: 2012-2014;
- test: 2015-2018.

Preprocessing, winsorisation, imputation, scaling, calibration, threshold
selection, and ensemble selection are fit without using test rows.

## FRED Macro Data

The macro block uses annualized FRED series:

- `GDPC1`, `UNRATE`, `CPIAUCSL`, `FEDFUNDS`, `T10Y2Y`, `AAA`, `BAA`, `USREC`, `INDPRO`.

If `FRED_API_KEY` is set, the script uses the official FRED observations API.
Otherwise it uses the public FRED CSV graph endpoint. Macro features are joined
by fiscal feature year only.

Sources:

- https://fred.stlouisfed.org/docs/api/fred/
- https://fred.stlouisfed.org/docs/api/fred/series_observations.html
- https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE

## Quick Smoke Tests

Small pipeline smoke:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models logistic_regression,random_forest,xgboost \
  --feature-blocks raw,raw_ratios \
  --label-strategies main \
  --horizons 1,2 \
  --runs 1 \
  --estimators 10 \
  --output-dir results/research_smoke_v2 \
  --n-jobs 2
```

20-model API/dependency smoke:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models research20 \
  --feature-blocks raw \
  --label-strategies main \
  --horizons 1 \
  --runs 1 \
  --estimators 5 \
  --output-dir results/research_model_zoo_smoke \
  --n-jobs 2
```

SHAP smoke:

```bash
.venv/bin/python bankruptcy_research.py explain \
  --output-dir results/research_model_zoo_smoke \
  --estimators 5 \
  --explain-feature-block raw \
  --explain-horizon 1 \
  --shap-sample 10 \
  --n-jobs 2
```

## Main Dissertation Run

Recommended development-scale run:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models research20 \
  --feature-blocks raw,raw_ratios,raw_ratios_temporal,raw_ratios_temporal_industry,full_macro \
  --label-strategies main \
  --horizons 1,2,3,4,5 \
  --runs 10 \
  --estimators 100 \
  --output-dir results/research_horizon_ensemble_main \
  --n-jobs 4
```

Heavy final run:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models research20 \
  --feature-blocks raw,raw_ratios,raw_ratios_temporal,raw_ratios_temporal_industry,full_macro \
  --label-strategies main \
  --horizons 1,2,3,4,5 \
  --runs 100 \
  --estimators 500 \
  --output-dir results/research_horizon_ensemble_final \
  --n-jobs 4
```

If interrupted, resume the exact same output directory:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models research20 \
  --feature-blocks raw,raw_ratios,raw_ratios_temporal,raw_ratios_temporal_industry,full_macro \
  --label-strategies main \
  --horizons 1,2,3,4,5 \
  --runs 100 \
  --estimators 500 \
  --output-dir results/research_horizon_ensemble_final \
  --n-jobs 4 \
  --resume
```

Run SHAP after the final benchmark:

```bash
.venv/bin/python bankruptcy_research.py explain \
  --output-dir results/research_horizon_ensemble_final \
  --estimators 500 \
  --explain-feature-block full_macro \
  --explain-horizon 1 \
  --shap-sample 250 \
  --n-jobs 4
```

## Censoring-Aware Labels (protocol robustness)

By default (`--censoring naive`, the legacy behaviour) an alive firm that
leaves the panel before the outcome window closes is treated as a survivor.
`--censoring aware` drops those unverifiable negatives instead (positives are
never dropped): a row is kept only when the firm is failed (event timing fully
known) or `last_observed_year >= year + horizon`.  At h=5 this removes ~43% of
rows and raises the overall positive rate from 3.54% to 6.19%.

Aware-label benchmark used for the robustness chapter:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models catboost,random_forest,hist_gradient_boosting,gradient_boosting,logistic_regression \
  --feature-blocks raw,raw_ratios,raw_ratios_temporal,raw_ratios_temporal_industry,full_macro \
  --label-strategies main --horizons 1,2,3,4,5 --runs 10 --estimators 100 \
  --censoring aware --output-dir results/research_censoring_aware --n-jobs 4
```

The survival benchmark accepts the same `--censoring` flag (censoring the
person-period risk sets at the firm's last observed year) plus
`--origin-split matched`, which fits one hazard model per horizon on exactly
the binary task's origin splits — removing the legacy period-year split's
train/selection overlap and its origin-recency advantage:

```bash
.venv/bin/python survival_benchmark.py \
  --models survival5 --feature-blocks raw_ratios_temporal,full_macro \
  --horizons 1,2,3,4,5 --runs 10 --estimators 100 \
  --censoring aware --origin-split matched \
  --output-dir results/research_survival_matched --n-jobs 4
```

The run command also accepts `--event-blocking blocked`, which keeps each
bankruptcy's positive rows only in the split containing the event year (at
h>=2 one event otherwise contributes positives to two adjacent splits — 28/51/
74/107 events sit in both validation and test at h=2..5). Used for the bound
in PAPER.md Table 12b:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models catboost,random_forest,hist_gradient_boosting,gradient_boosting,logistic_regression \
  --feature-blocks raw,raw_ratios,raw_ratios_temporal,raw_ratios_temporal_industry,full_macro \
  --label-strategies main --horizons 1,2,3,4,5 --runs 10 --estimators 100 \
  --censoring aware --event-blocking blocked \
  --output-dir results/research_aware_blocked --n-jobs 4
```

After the runs, build the cross-protocol tables:

```bash
.venv/bin/python make_protocol_comparison.py
```

## Cost / Decision-Curve Analysis

`cost_benefit_analysis.py` refits the validation-selected winner per horizon
(same leakage discipline and undersampling seeds) and converts top-K capture
into expected-cost curves over analyst review capacity, optimal operating
capacities per false-negative cost ratio, capacity-savings tables against an
untrained Altman-Z policy, and Vickers-Elkin net-benefit curves:

```bash
.venv/bin/python cost_benefit_analysis.py \
  --results-dir results/research_horizon_ensemble_main
```

Outputs land in `<results_dir>/dissertation/cost_analysis/`.

## Conformal Miss-Rate Guarantees and Walk-Forward Re-Training

`conformal_risk_analysis.py` attaches split-conformal false-negative-rate
guarantees (threshold = conformal quantile of failing firms' validation scores)
and measures how they transport into the shifted 2015-2018 test regime.
`walk_forward_analysis.py` compares the frozen train-to-2009 deployment with a
per-test-year re-trained system (train <= Y-3, calibrate {Y-2, Y-1}) on
identical rows and seeds:

```bash
.venv/bin/python conformal_risk_analysis.py --results-dir results/research_horizon_ensemble_main
.venv/bin/python walk_forward_analysis.py   --results-dir results/research_horizon_ensemble_main
```

Outputs land in `<results_dir>/dissertation/conformal/` and
`<results_dir>/dissertation/walk_forward/`.

## Sensitivity Runs

Label strategy sensitivity:

```bash
.venv/bin/python bankruptcy_research.py run \
  --models research20 \
  --feature-blocks full_macro \
  --label-strategies all \
  --horizons 1,2,3,4,5 \
  --runs 20 \
  --estimators 200 \
  --output-dir results/research_label_sensitivity \
  --n-jobs 4
```

## Deep Sequence Models (LSTM / GRU / iTransformer)

The classical benchmark flattens each firm's history into static features. The
deep benchmark in `sequence_benchmark.py` instead feeds the raw multi-year
accounting time series (look-back 5 years, right-aligned, zero-padded at the
front) directly into recurrent and attention models, learning temporal
structure rather than relying on hand-crafted temporal features.

PyTorch has no wheels for this machine (Intel macOS + Python 3.13), so the deep
models run in a **separate conda environment** (see `requirements_sequence.txt`).
The script reuses the exact same leakage-safe split, undersampling, calibration,
threshold, and metric code as the classical benchmark, so results are directly
comparable.

Create the environment once:

```bash
conda create -y -n bankruptcy_seq python=3.11 pytorch=2.2.2 pandas numpy scikit-learn matplotlib -c pytorch
conda install -y -n bankruptcy_seq "numpy<2"
```

Run the deep benchmark into the same results directory as the classical run so
the comparison tables/figures can be built:

```bash
/Users/<you>/miniforge3/envs/bankruptcy_seq/bin/python sequence_benchmark.py \
  --models lstm,gru,itransformer \
  --horizons 1,2,3,4,5 \
  --runs 10 \
  --epochs 60 \
  --output-dir results/research_horizon_ensemble_main \
  --n-jobs 4
```

This writes `sequence_model_runs.csv`, `sequence_leaderboard.csv`,
`sequence_vs_classical.csv`, and `figures/sequence_vs_classical_roc.png`.

Finding on this dataset: every deep model loses to the validation-selected
classical tree/boosting benchmark at every horizon (GRU is the strongest deep
model, iTransformer the weakest), which is reported honestly rather than tuned
away. Short look-back and sparse positives put attention models outside their
design regime.

## Survival / Time-to-Event Benchmark

The script `survival_benchmark.py` adds a discrete-time hazard framing without
requiring `lifelines` or `scikit-survival`. It expands each firm-year origin
into person-period rows and estimates one-period bankruptcy hazards:

```text
P(bankruptcy at T+j | survived through T+j-1, features observed at T)
```

The fitted hazards are converted into cumulative risk for each horizon:

```text
risk_h = 1 - product_j<=h(1 - hazard_j)
```

Run the main survival benchmark:

```bash
.venv/bin/python survival_benchmark.py \
  --models survival5 \
  --feature-blocks raw_ratios_temporal,full_macro \
  --horizons 1,2,3,4,5 \
  --runs 10 \
  --estimators 100 \
  --output-dir results/research_horizon_ensemble_main \
  --n-jobs 4 \
  --resume
```

This writes:

- `survival_model_runs.csv`;
- `survival_leaderboard.csv`;
- `survival_vs_binary.csv`;
- `survival_calibration_curve_points.csv`;
- `survival_quality_checks.json`;
- `survival_run_metadata.json`;
- `SURVIVAL_README.md`;
- `dissertation/table_survival_roc.csv`.

Finding on this dataset: discrete-time survival is weaker than the binary
benchmark at 1y, roughly tied/inconclusive at 2y, and stronger at medium/long
horizons. This is a useful dissertation contribution because it shows that
time-to-event structure matters most when the warning horizon is genuinely
multi-year.

## Consolidated Dissertation Tables

After both the classical run and the deep run have populated a results
directory, build the cross-family Results-chapter artifacts (runs in the main
torch-free environment):

```bash
.venv/bin/python make_dissertation_tables.py \
  --results-dir results/research_horizon_ensemble_main
```

This writes to `<results_dir>/dissertation/`:

- `master_model_comparison.csv`: best classical vs survival vs ensemble vs deep per horizon, with 95% CIs when survival outputs exist;
- `all_families_long.csv`: long-format table of every family/architecture;
- `feature_block_effect.csv`: each feature block vs `raw`, with CI-based significance per horizon;
- `table_ml_full_roc.csv`, `table_ensemble_roc.csv`, `table_dl_roc.csv`: validation-selected ROC-AUC matrices for presentation tables;
- `table_survival_roc.csv`: validation-selected survival ROC-AUC matrix when survival outputs exist;
- `model_family_by_horizon.png`: cross-family ROC-AUC curves by horizon;
- `headline_findings.md`: a numbers-grounded summary of the main results.

## Statistical Tests and Robustness Tables

After the consolidated dissertation tables are built, generate paired
run-level tests and robustness tables:

```bash
.venv/bin/python make_statistical_tests.py \
  --results-dir results/research_horizon_ensemble_main \
  --bootstrap-samples 10000
```

This writes to `<results_dir>/dissertation/`:

- `statistical_tests.csv`: long-form paired tests for headline, feature-block, and ensemble comparisons;
- `robustness_feature_blocks.csv`: feature-block robustness against the raw baseline;
- `robustness_ensemble_families.csv`: selective ensembles compared with all-20 soft voting;
- `robustness_family_comparison.csv`: selected classical, ensemble, and deep sequence systems by horizon;
- `robustness_model_rank_stability.csv`: model-rank stability across horizons and feature blocks;
- `STATISTICAL_TESTS_README.md`: methodology, limitations, and file descriptions.

These tests use repeated-run metric values paired by run/seed. They are not
DeLong ROC tests because the benchmark does not save per-company prediction
vectors.

## Output Contract

Each benchmark output directory contains:

- `run_metadata.json`;
- `data_audit_table.csv`;
- `table1_reconstructed.csv`;
- `label_event_rates.csv`;
- `fred_macro_annual.csv`;
- `macro_data_dictionary.csv`;
- `feature_block_summary.csv`;
- `all_model_runs.csv`;
- `model_leaderboard.csv`;
- `best_single_models.csv`;
- `ensemble_results.csv`;
- `ensemble_summary.csv`;
- `ablation_results.csv`;
- `calibration_results.csv`;
- `calibration_curve_points.csv`;
- `topk_risk_results.csv`;
- optional survival files: `survival_model_runs.csv`, `survival_leaderboard.csv`,
  `survival_vs_binary.csv`, `survival_quality_checks.json`, and `SURVIVAL_README.md`;
- `shap_global_importance.csv`;
- `quality_checks.json`;
- `README_RESULTS.md`;
- `figures/`.

## Quality Gates

Check `quality_checks.json` after every important run. A clean run should show:

- `all_model_rows_complete: true`;
- `runs_per_model_window_min == runs_per_model_window_max`;
- `validation_pr_auc_nan: 0`;
- `test_pr_auc_nan: 0`;
- `test_topk_metric_nan: 0`;
- `paper_table1_bankrupt_counts_match: true`;
- `calibration_curve_points_file_exists: true`;
- `shap_global_importance_file_exists: true`.

The `shap_global_importance.csv` file exists as an empty placeholder after a
benchmark run and is populated by the `explain` command.
