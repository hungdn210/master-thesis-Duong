# Project Structure

The research code follows a modular `src/` layout. The root
`bankruptcy_research.py` file is only a compatibility entrypoint.

```text
.
├── README.md                       # START HERE: orientation + reproduction order
├── PAPER.md                        # full paper/dissertation draft (main manuscript)
├── PROJECT_STRUCTURE.md            # this file
├── README_RESEARCH.md              # how to run the research pipeline
├── README_REPRODUCE.md             # how to run the paper-reproduction baseline
├── american_bankruptcy_clean.csv   # source dataset (not tracked in git)
├── bankruptcy_research.py          # thin CLI wrapper
├── reproduce_bankruptcy.py         # Lombardo et al. (2022) reproduction baseline
├── survival_benchmark.py           # discrete-time hazard benchmark (legacy + matched)
├── sequence_benchmark.py           # LSTM/GRU/iTransformer benchmark (conda env)
├── make_dissertation_tables.py     # consolidated Results-chapter tables
├── make_statistical_tests.py       # paired tests + robustness tables
├── make_protocol_comparison.py     # naive/aware/blocked + matched-survival tables
├── cost_benefit_analysis.py        # expected-cost / net-benefit decision analysis
├── conformal_risk_analysis.py      # split-conformal miss-rate guarantees
├── walk_forward_analysis.py        # frozen vs re-trained deployment comparison
├── make_dissertation_figures.py    # the report's ten figures -> docs/figures/
├── make_report_docx.py             # docs/Research_Report.md -> .docx deliverable
├── make_slides.py                  # supervisor meeting deck -> docs/
├── cutpoint_analysis.py            # failed-company counts per cutpoint offset
├── cutpoint_analysis2.py           # same, via reproduce_bankruptcy's own sampler
├── requirements.txt                # main (torch-free) environment
├── requirements_sequence.txt       # separate conda env for the deep models
├── pyproject.toml                  # optional editable install
├── src/
│   └── bankruptcy_research/
│       ├── cli.py                  # command parser and orchestration
│       ├── config.py               # run metadata dataclass
│       ├── constants.py            # feature lists, model aliases, splits
│       ├── data.py                 # dataset loading and Table 1 audit
│       ├── macro.py                # FRED ingestion and annualization
│       ├── features.py             # financial, temporal, industry, macro features
│       ├── labels.py               # static/event/within/exact horizon labels
│       ├── preprocessing.py        # leakage-safe preprocessing
│       ├── models.py               # 20-model zoo
│       ├── metrics.py              # calibration, PR-AUC, top-K, cost metrics
│       ├── ensembles.py            # selective ensemble layer
│       ├── experiment.py           # one run/window training loop
│       ├── reporting.py            # leaderboards, checks, figures, README
│       ├── explain.py              # SHAP workflow
│       └── utils.py                # small shared helpers
├── configs/                        # DOCUMENTED command presets (not read by code)
│   ├── research_smoke.json         # fast validation run
│   ├── research_main.json          # 10 runs x 100 estimators — SOURCE OF ALL CURRENT RESULTS
│   └── research_final.json         # 100 runs x 500 estimators — never executed
├── data/
│   ├── raw/                        # symlink to the root CSV
│   ├── external/                   # external snapshots
│   ├── fred_cache/                 # cached FRED raw series (not tracked)
│   └── processed/                  # reserved derived artifacts
├── docs/                           # deliverables + documents
│   ├── Research_Report.md/.docx    # THE dissertation (10 tables, 10 figures)
│   ├── figures/                    # fig01-fig10 as 300-dpi PNG + vector PDF
│   └── ...                         # proposal, summaries, slides, source paper PDF
├── results/                        # experiment outputs (not tracked in git)
│   ├── research_horizon_ensemble_main/   # main benchmark + dissertation/ tables,
│   │                                     #   cost_analysis/, conformal/, walk_forward/,
│   │                                     #   protocol_robustness/
│   ├── research_censoring_aware/         # aware-label re-run (5 strongest families)
│   ├── research_aware_blocked/           # aware + event-blocked bound
│   ├── research_survival_matched/        # protocol-fair survival benchmark
│   ├── extended_benchmark_prediction_year_r10_e100/  # paper-reproduction benchmark
│   ├── profile/                    # dataset audit (Table 1 reconstruction)
│   ├── verification/               # post-hoc claim checks (see its README.md)
│   └── logs/                       # run logs for provenance
└── _private/                       # local-only material, never submitted (not tracked)
```

## Environments

Two environments are required (PyTorch has no Intel-macOS + Python 3.13 wheels):

1. **Main venv** (`.venv`, Python 3.11) — everything except the deep sequence
   models. Rebuild with:

   ```bash
   ~/miniforge3/envs/bankruptcy_seq/bin/python3.11 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

   Note: `.venv` is created from the conda interpreter above, so it breaks if
   the `bankruptcy_seq` conda env is removed. (Rebuilt 2026-07-26 after the
   original framework Python 3.11 was uninstalled; `reproduce_bankruptcy.py
   profile` reproduces the previous outputs byte-identically and the pipeline
   smoke passes all quality gates on the current library versions.)

2. **Conda env `bankruptcy_seq`** (Python 3.11 + torch 2.2.2 + numpy<2 +
   matplotlib) — used only by `sequence_benchmark.py`. See
   `requirements_sequence.txt`.

## Design Principle

Each module owns one research concern. This makes it easier to defend the
pipeline in a dissertation:

- label construction is auditable in `labels.py`;
- leakage safety is isolated in `preprocessing.py` and chronological splits;
- external macro data is isolated in `macro.py`;
- model comparison and ensembling are separate from reporting;
- generated result directories are self-documenting through `README_RESULTS.md`
  and `quality_checks.json`.

## Known caveats (as of 2026-07-27)

- `configs/*.json` are documentation of intended CLI invocations only — no code
  reads them; the authoritative record of a run is its `run_metadata.json`.
- The four research benchmark directories (`research_horizon_ensemble_main`,
  `research_censoring_aware`, `research_aware_blocked`,
  `research_survival_matched`) were regenerated on 2026-07-26/27 under the
  current code (year-indexed temporal features). In the three binary
  directories only the temporal-dependent feature blocks were re-run in place,
  with the unaffected raw/raw_ratios rows retained from the original
  2026-06-28 run — each `run_metadata.json` carries a `note` field recording
  this. `extended_benchmark_prediction_year_r10_e100` (the paper-reproduction
  baseline, generated 2026-06-27) does not use the temporal feature blocks and
  was not re-run. The pre-fix state is archived in the iCloud
  `Dissertation_Backup` snapshot dated 2026-07-26.
