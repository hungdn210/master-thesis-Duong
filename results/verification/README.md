# Post-hoc Verification Scripts

Ad-hoc scripts that re-check specific claims in `PAPER.md` against the raw data
and the main results. **All scripts must be run from the repo root** (they use
relative paths), e.g. `.venv/bin/python results/verification/verify_1_1_eda.py`.

| Script | Claim checked | Saved output |
|---|---|---|
| `verify_1_1_eda.py` | Skewness/kurtosis/negativity of X1–X18; X9=X16 duplicate | `verify_1_1_eda.csv`, `verify_1_1_extra.txt` |
| `verify_1_2_table9.py` | Feature-block robustness verdicts (Table 9) under the CI+BH rule | `verify_1_2_table9_corrected.csv` |
| `verify_1_3_window.py` / `verify_1_3_REAL.py` | Sample loss when window length grows 5→8 | `verify_1_3_window.csv`, `verify_1_3_REAL_output.txt` |
| `verify_1_4_industry.py` | Industry failure rates (row-level vs firm-level) | `verify_1_4_industry.csv` |
| `verify_2_1_altman_crosstab.py` | Altman zone membership by outcome | `verify_2_1_altman_crosstab.csv` |
| `verify_2_2_altman_auc.py` | Standalone Altman Z ROC/PR by horizon (Appendix F) | `verify_2_2_altman_auc.csv` |
| `verify_2_3_metrics_by_horizon.py` | Operating metrics of Table-4 winners (Table 10) | `verify_2_3_metrics_by_horizon.csv` |
| `stylometry.py` | Not a data check — per-section prose statistics of `PAPER.md` | stdout only |
| `../../cutpoint_analysis.py`, `../../cutpoint_analysis2.py` | Failed-company counts per cutpoint offset with 5y continuous history | `cutpoint_analysis_output.txt`, `cutpoint_analysis2_output.txt` |

## Resolved: 476 vs 488 (verified 2026-07-26, outputs saved)

Both numbers are correct — they count different things under the strict
5-consecutive-year window (T1, WL=5):

- **488** failed companies have **at least one valid window row** of any label
  (`verify_1_3_window.csv`, column A in `verify_1_3_REAL_output.txt`).
- **476** failed companies have a valid window ending exactly at their final
  pre-bankruptcy year, i.e. they contribute a **positive** sample
  (column B; independently confirmed by both cutpoint scripts).

At window length 8 the same two counts are 312 and 304. The relative loss is
−36.1% either way, so the "sample loss from longer windows" conclusion is
unaffected. Any dissertation text quoting one of these numbers should state
which definition it uses. (The `# expect 453` comment formerly in
`cutpoint_analysis.py` was an outdated guess; the measured value is 476.)
