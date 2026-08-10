# Project Structure

The research code now follows a modular `src/` layout. The root
`bankruptcy_research.py` file is only a compatibility entrypoint.

```text
.
├── bankruptcy_research.py          # thin CLI wrapper
├── reproduce_bankruptcy.py         # paper-reproduction baseline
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
├── configs/                        # experiment presets
├── data/
│   ├── raw/                        # source data symlink
│   ├── external/                   # external snapshots
│   ├── fred_cache/                 # cached FRED raw series
│   └── processed/                  # reserved derived artifacts
└── results/                        # experiment outputs
```

## Design Principle

Each module owns one research concern. This makes it easier to defend the
pipeline in a dissertation:

- label construction is auditable in `labels.py`;
- leakage safety is isolated in `preprocessing.py` and chronological splits;
- external macro data is isolated in `macro.py`;
- model comparison and ensembling are separate from reporting;
- generated result directories are self-documenting through `README_RESULTS.md`
  and `quality_checks.json`.

