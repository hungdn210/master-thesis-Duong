# Horizon-Aware Bankruptcy Early Warning

MSc Business Analytics dissertation (Queen's University Belfast, 2026).
A leakage-safe, horizon-aware benchmark of machine learning, selective
ensembles, discrete-time survival, and deep sequence models for corporate
bankruptcy prediction on the public American Bankruptcy panel
(Lombardo et al., 2022; 8,971 firms, 78,682 firm-years, 1999–2018).

## Start here

| You want | Read / run |
|---|---|
| The dissertation itself | `docs/Research_Report.md` (+ `docs/Research_Report.docx`, figures embedded) |
| The full working paper it distils | `PAPER.md` |
| The module map and environment setup | `PROJECT_STRUCTURE.md` |
| How to run the research pipeline | `README_RESEARCH.md` |
| How to reproduce the source paper's benchmark | `README_REPRODUCE.md` |

## What is in here, in one paragraph

The pipeline corrects the dataset's repeated status label into horizon-aware
event labels (with an explicit censoring-aware variant), splits chronologically
by the year being *predicted*, fits every learned statistic behind the test
boundary, and evaluates 20 classical models, 4 ensembles, 5 discrete-time
hazard learners, and 3 deep sequence models with imbalance-appropriate metrics
and paired, FDR-controlled inference. Four robustness/operations layers sit on
top: censoring-aware and event-blocked relabellings, a protocol-fair
(matched-origin) survival comparison, expected-cost and conformal miss-rate
analyses, and a frozen-vs-walk-forward staleness study.

## Reproduction order (each step is one command; see the READMEs for flags)

```text
1. bankruptcy_research.py run            -> main benchmark        (results/research_horizon_ensemble_main)
2. bankruptcy_research.py run --censoring aware                   (results/research_censoring_aware)
3. bankruptcy_research.py run --censoring aware --event-blocking blocked
                                                                  (results/research_aware_blocked)
4. survival_benchmark.py                 -> legacy survival       (into the main directory)
5. survival_benchmark.py --origin-split matched --censoring aware (results/research_survival_matched)
6. sequence_benchmark.py                 -> deep models           (conda env, see requirements_sequence.txt)
7. bankruptcy_research.py explain        -> SHAP
8. make_dissertation_tables.py           -> consolidated tables
9. make_statistical_tests.py             -> paired tests, FDR
10. make_protocol_comparison.py          -> naive/aware/blocked + matched-survival tables
11. cost_benefit_analysis.py             -> expected-cost / net-benefit analysis
12. conformal_risk_analysis.py           -> conformal miss-rate guarantees
13. walk_forward_analysis.py             -> frozen vs re-trained deployment
14. make_dissertation_figures.py         -> the report's ten figures (docs/figures/)
15. make_report_docx.py                  -> docs/Research_Report.docx
16. make_slides.py                       -> docs/bankruptcy_meeting_slides.pptx
```

Every benchmark directory carries `run_metadata.json`, machine-checked
`quality_checks.json`, and a generated `README_RESULTS.md` (the matched-survival
run in `results/research_survival_matched` uses `survival_`-prefixed
equivalents and `SURVIVAL_README.md`); the dissertation tables regenerate
byte-identically from the raw run files.

## Data

`american_bankruptcy_clean.csv` (not tracked in git) is the cleaned public
dataset released with Lombardo et al. (2022), *Future Internet* 14(8):244,
CC0 via the `sowide/bankruptcy_dataset` repository. The pipeline reconstructs
that paper's Table 1 failure counts exactly and re-verifies the match on every
run.
