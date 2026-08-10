# Data Layout

This directory separates input data, external data, and optional processed
artifacts.

## Directories

- `raw/`: immutable source data. `american_bankruptcy_clean.csv` is a symlink to
  the root CSV for backwards compatibility with the original reproduction script.
  On a fresh clone, create it after placing the root CSV:
  `mkdir -p data/raw && ln -s ../../american_bankruptcy_clean.csv data/raw/american_bankruptcy_clean.csv`
  (or pass `--data american_bankruptcy_clean.csv` to `bankruptcy_research.py`).
- `external/`: external data snapshots, such as exported annual FRED macro
  tables.
- `fred_cache/`: cached raw FRED series downloaded by `bankruptcy_research.py`.
- `processed/`: reserved for derived feature matrices or frozen train/validation
  splits if a future experiment needs materialized datasets.

The research CLI defaults to:

```bash
data/raw/american_bankruptcy_clean.csv
```

The reproduction baseline still supports the root-level CSV path.

