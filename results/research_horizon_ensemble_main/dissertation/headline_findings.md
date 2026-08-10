# Headline Findings (numbers-grounded)

All ROC-AUC values are on the held-out test split (2015-2018) with 95% CIs
across repeated undersampling runs. Selection of models/thresholds/ensembles
uses validation only; test is untouched until final evaluation.

## 1. Horizon decay is real and monotonic
- Best classical ROC-AUC falls from 0.823 (1y) to 0.711 (5y).
- Prevalence-normalised PR-AUC (ap_lift) falls monotonically with horizon, confirming
  genuine skill decay rather than a base-rate artefact.

## 2. Model complexity does NOT buy performance on this data
- Validation-selected tree/boosting models provide the strongest classical headline results.
- Random Forest and Extra Trees remain highly competitive in the full single-model table.
- Every deep sequence model (LSTM, GRU, iTransformer) loses to the best classical family,
  with separated 95% CIs at most horizons.
- The modern attention model (iTransformer) is the weakest of all, near random at long
  horizons - it is outside its design regime (short look-back, sparse positives).

## 3. What helps is temporal deterioration, and only at long horizons
- For near-term prediction (1-2y) raw accounting levels are as good as any engineered block.
- Static Altman-style ratios alone (`raw_ratios`) tend to hurt; the gain is from trend/
  deterioration features, and it appears only when predicting further ahead.
- Industry-year adjustment and FRED macro variables do not provide robust gains.

## 4. Survival framing: legacy numbers here, protocol-fair verdict elsewhere
- Under the LEGACY period-split design summarised in these tables, hazard models
  trail the binary benchmark slightly at 1y and lead heavily at 3-5y.
- The protocol-fair re-run (matched origins + censoring-aware labels; see
  `protocol_robustness/survival_protocol_comparison.csv` and PAPER.md 7.4) shows
  that comparison was asymmetric: fairly matched, survival TIES the binary system
  through 4y and keeps a small +1.4 ROC-point edge at 5y only.
- Quote the matched numbers, not the legacy ones, when making the H4 claim.

## Suggested one-line thesis
Accounting *levels* predict near-term failure; at four-to-five years the genuinely
additive information is deterioration dynamics plus macro-credit context (only the
full block beats raw robustly - see PAPER.md 8.2); a protocol-fair discrete-time
survival system ties the binary benchmark through 4y with a small 5y edge; and
recurrent/attention deep sequence models never beat the classical tabular frontier.
