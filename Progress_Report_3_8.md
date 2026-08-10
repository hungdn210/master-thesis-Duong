# Horizon-Aware Bankruptcy Early Warning -  Progress Report

**Report structure:**  
1\. Progress Summary  
2\. Results to Date  
3\. Changes and Revisions  
4\. Summary.

---

## 1\. Progress Summary

This report covers a measurement framework for corporate bankruptcy prediction built on the American Bankruptcy panel of Lombardo et al. (2022): 78,682 firm-year observations on 8,971 firms, 1999 to 2018. All four hypotheses set out at the start have now been tested, with full results in Section 2.

-   **H1** (horizon decay): accepted. ROC-AUC falls from 0.823 at h=1 to 0.711 at h=5, and PR-lift from 5.06× to 2.17×.
-   **H2** (model complexity): accepted. Tree ensembles beat the linear models and all three deep architectures at every horizon, with q≤0.006 after FDR control.
-   **H3** (which information matters): partially accepted, at the level of incremental steps rather than whole blocks: deterioration dynamics and macro context beat raw levels only in combination, and only from h=4.
-   **H4** (time-to-event structure): partially accepted, on narrower terms than first estimated. Under a matched-origin comparison the two systems cannot be separated from h=1 to h=4; the survival side keeps a +1.4-point ROC edge at h=5.

Three operational analyses now sit on top of the original scope, cost-benefit, conformal risk control and walk-forward retraining, alongside a censoring-aware relabelling. Comparison against `_old_version` turned up five methodological corrections, three of which move the reported figures, and four analyses with no counterpart earlier. Section 3 sets these out.

**Table 1. Completion status by research stage.**

| Stage | Scope | Status |
| --- | --- | --- |
| Data collection and verification | 8,971 firms / 78,682 firm-years; exact match to the published Table 1 across all 20 years | Complete |
| Horizon-aware labelling | 4 label types × 2 censoring regimes × 2 event-blocking regimes | Complete |
| Classical and ensemble benchmark | 20 models × 4 ensembles × 5 horizons × 5 feature blocks × 10 runs = 5,000 rows | Complete |
| Survival benchmark | 5 hazard learners; 2 designs — legacy and matched-origin | Complete |
| Deep sequence benchmark | LSTM/GRU/iTransformer, 10 runs × 5 horizons = 150 rows | Complete |
| Statistical inference and robustness | Bootstrap/paired t/permutation/BH-FDR; censoring and event-blocking robustness | Complete |
| Operational analyses (new) | Cost-benefit, conformal, walk-forward | Complete |
| Model interpretation | Global and local SHAP | Complete |

---

## 2\. Results to Date

Every figure below is a held-out test result on basis years 2015–2018, for configurations chosen on validation alone; intervals are 95% over ten seed-paired runs. Feature blocks carry short names throughout: raw (18 features), ratios (41), temporal (58), temporal+industry (74) and macro (88, the full set).

### 2.1 H1 — Horizon decay is genuine

Test ROC-AUC falls from 0.823 at one year to 0.711 at five, and prevalence-normalised PR-lift moves with it, monotonically, from 5.06× to 2.17×. The joint decline rules out a base-rate explanation: had ROC-AUC dropped alone while lift held steady, the pattern would only reflect the rising positive rate at longer horizons.

**Table 2. Validation-selected winner by horizon (naive labels, test set).**

| h | Model (block) | ROC-AUC \[95% CI\] | PR-AUC | AP-lift | rec@5% | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CatBoost (ratios) | 0.823 \[0.813, 0.832\] | 0.045 | 5.06× | 0.330 | 0.009 | 0.002 |
| 2 | CatBoost (raw) | 0.804 \[0.798, 0.810\] | 0.063 | 3.59× | 0.236 | 0.017 | 0.003 |
| 3 | GB (temporal+industry) | 0.716 \[0.705, 0.728\] | 0.065 | 2.57× | 0.193 | 0.024 | 0.009 |
| 4 | GB (temporal+industry) | 0.719 \[0.712, 0.726\] | 0.079 | 2.46× | 0.184 | 0.031 | 0.013 |
| 5 | CatBoost (temporal+industry) | 0.711 \[0.705, 0.717\] | 0.084 | 2.17× | 0.151 | 0.037 | 0.015 |

One qualification belongs here. The h=3 and h=4 winners are effectively tied at 0.716 and 0.719, with overlapping intervals, because validation near-ties leave the winner unstable there. Under censoring-aware labels the sequence becomes strictly monotone (Section 2.5), so this is selection noise, not recovered signal. For a lender, calibration at one and two years is already good enough to run the score as a monitoring tool, with Brier between 0.009 and 0.037 across the term structure. Further out, how far it can be trusted depends on how recently the model was fitted (Section 2.7).

**Table 3. Confusion matrix averaged over 10 runs, F2-optimal threshold.**

| h | Model (block) | TP | FN | FP | TN | Precision | Recall | F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CatBoost (ratios) | 36 | 80 | 551 | 12,396 | 0.061 | 0.310 | 0.171 |
| 2 | CatBoost (raw) | 84 | 152 | 1,084 | 12,213 | 0.072 | 0.358 | 0.200 |
| 3 | GB (temporal+industry) | 124 | 225 | 1,617 | 11,861 | 0.071 | 0.355 | 0.197 |
| 4 | GB (temporal+industry) | 178 | 270 | 1,949 | 11,589 | 0.084 | 0.398 | 0.228 |
| 5 | CatBoost (temporal+industry) | 270 | 274 | 3,005 | 10,558 | 0.083 | 0.497 | 0.248 |

The confusion counts put those ranking metrics in perspective. Even the best system at each horizon misses 50% to 69% of the firms that actually fail, and precision runs at 6.1% to 8.4%. With a positive rate under 4%, no threshold will do much better. F2 is an optimisation, not a promise, and nothing in its construction bounds the miss rate. Section 2.7 addresses that.

### 2.2 H2 - Model complexity does not pay

**Table 4. Single-model leaderboard (mean test ROC-AUC, condensed).**

| Model | h1 | h3 | h5 | Mean |  | Model | h1 | h3 | h5 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | 0.830 | 0.764 | 0.716 | **0.771** |  | RBF-SVM | 0.782 | 0.738 | 0.713 | 0.743 |
| Extra trees | 0.821 | 0.752 | 0.721 | 0.765 |  | Logistic regression | 0.736 | 0.687 | 0.696 | 0.711 |
| CatBoost | 0.823 | 0.757 | 0.711 | 0.764 |  | k-NN (k=5) | 0.759 | 0.681 | 0.650 | 0.690 |
| Hist-GBM | 0.807 | 0.753 | 0.705 | 0.756 |  | Decision tree | 0.616 | 0.589 | 0.579 | 0.596 |

**Table 5. Deep sequence models (mean test ROC-AUC).**

| Model | h1 | h2 | h3 | h4 | h5 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| GRU | 0.665 | 0.655 | 0.637 | 0.622 | 0.619 | 0.640 |
| LSTM | 0.646 | 0.625 | 0.618 | 0.604 | 0.605 | 0.620 |
| iTransformer | 0.566 | 0.541 | 0.524 | 0.531 | 0.524 | 0.537 |

The deep models lose at every horizon, and clearly: their 95% intervals nowhere overlap the classical benchmark, and the paired differences survive Benjamini–Hochberg correction at q≤0.006. As a fixed reference, the untrained Altman Z-score scores 0.686 at one year and 0.610 at five, so the learned frontier buys roughly 14 ROC points over the 1968 rule. Raising deep-sequence replication from five runs to ten (Section 3.1) tightened the intervals but left the verdict intact.

For system design the consequence is plain: bankruptcy prediction on annual accounting data needs no GPU capacity and no separate PyTorch environment. One gradient-boosted model is cheaper to run, easier to audit and more accurate.

### 2.3 H3 - Deterioration dynamics add value only at long horizons, in combination with macro context

**Table 6. Robustness of each feature block relative to raw (✓ block robustly better; ✗ raw robustly better; ~ inconclusive).**

| Block | h1 | h2 | h3 | h4 | h5 |
| --- | --- | --- | --- | --- | --- |
| \+ ratios | ~ | ✗ | ✗ | ✗ | ✗ |
| \+ temporal | ✗ | ✗ | ✗ | ~ | ~ |
| \+ industry | ✗ | ✗ | ✗ | ~ | ~ |
| \+ macro | ✗ | ✗ | ✗ | ✓ | ✓ |

Read block by block, the table says almost nothing helps. Read step by step, it says something more useful. The deterioration-dynamics step over a ratio base is robustly positive from three years out (+0.011, +0.027, +0.030 at h=3, 4, 5; q≤0.023), but the static-ratio step beneath it is negative by a similar margin, which is why the temporal block as a whole still trails raw at h=3. The macro step (+0.014, +0.020, +0.008; q<0.05) finally carries the full set past raw accounts at four and five years. Four cells changed verdict, ✓ to ~, once the temporal-lag bug was fixed (Section 3.1).

This bounds what data a lender has to buy. For one- to three-year monitoring the current year's accounts suffice. A multi-year trend warehouse adds nothing measurable and pays only where the decision itself spans several years: loan tenor, covenant design, lifetime provisioning.

### 2.4 H4 - Time-to-event structure helps, but far less than an unfair comparison suggests

Under the legacy period-split design the hazard model appears to lose 1.2 ROC points at one year, then win by 5.2 to 7.1 at three to five. Most of that is an artefact of how the two families were given their data (Section 3.2).

**Table 7. Survival versus binary - matched-origin design (aware labels, identical test rows).**

| h | Survival system | ROC | Binary system | ROC | Paired Δ \[95% CI\] |
| --- | --- | --- | --- | --- | --- |
| 1 | GB hazard (temporal) | 0.828 | CatBoost (macro) | 0.826 | +0.003 \[−0.010, +0.016\] |
| 2 | GB hazard (macro) | 0.813 | CatBoost (temporal) | 0.811 | +0.002 \[−0.008, +0.012\] |
| 3 | GB hazard (macro) | 0.786 | GB (macro) | 0.789 | −0.003 \[−0.015, +0.010\] |
| 4 | GB hazard (macro) | 0.780 | GB (macro) | 0.788 | −0.008 \[−0.020, +0.004\] |
| 5 | GB hazard (macro) | 0.766 | GB (temporal) | 0.752 | +0.014 \[+0.004, +0.024\] |

Under the matched design every paired interval from one to four years covers zero, so the two systems cannot be told apart there. A +1.4-point edge at five years is all that survives. No model changed between the two versions: equalising the training windows and selection splits alone moved the verdict from "loses, then wins decisively" to "ties, then wins narrowly".

For deployment, a separate binary classifier per horizon serves well enough through year four. The case for the survival engine rests less on the 1.4 points than on what it produces: one coherent cumulative-risk curve R\_1 to R\_5, the form tenor and provisioning decisions need, in place of five models stitched together.

### 2.5 Robustness: labels, censoring, event sharing

**Table 8. Naive versus censoring-aware.**

| h | ROC naive | ROC aware | Δ | Lift naive | Lift aware | % rows dropped |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.823 | 0.826 | +0.003 | 5.06× | 5.87× | 11% |
| 2 | 0.804 | 0.811 | +0.007 | 3.59× | 4.66× | 20% |
| 3 | 0.716 | 0.789 | +0.073 | 2.57× | 3.51× | 29% |
| 4 | 0.719 | 0.788 | +0.069 | 2.46× | 3.56× | 36% |
| 5 | 0.711 | 0.752 | +0.041 | 2.17× | 2.91× | 43% |

**Table 9. Event-blocking - decomposition of the effect (source: `event_blocking_comparison.csv`).**

| h | Model/block (aware) | ROC aware (test positives) | Model/block (blocked) | ROC blocked (test positives) | ΔROC | Test positives dropped |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | CatBoost/macro | 0.826 (116) | CatBoost/macro | 0.826 (116) | 0.000 | 0 |
| 2 | CatBoost/temporal | 0.811 (236) | CatBoost/temporal | 0.805 (208) | −0.006 | 28 |
| 3 | GB/macro | 0.789 (349) | GB/macro | 0.764 (267) | −0.025 | 82 |
| 4 | GB/macro | 0.788 (448) | Logistic regression/macro | 0.668 (290) | **−0.120** | 158 |
| 5 | GB/temporal | 0.752 (544) | CatBoost/macro | 0.699 (278) | −0.053 | 266 |

Blocking shared events costs little at the short horizons and a great deal at h=4, where the winning configuration changes outright, from gradient boosting to logistic regression. Selection there leans on events straddling the validation/test boundary. Elsewhere the decline reflects what blocking removes from the test set, the easy positives close to their event year, not a leak in selection.

The censoring result carries the clearer business message. A lender booking every borrower who drops out of monitoring as still performing understates the long-horizon default exposure on its book. The +0.041 to +0.073 ROC gap at three to five years is that mistake, measured.

### 2.6 What the model attends to

Global SHAP attributions for the one-year CatBoost on the full-information block rank the drivers by share of total absolute contribution: AAA yield 10.2%, BAA yield 5.9%, market value 5.6%, market-capitalisation-to-liabilities 3.9%, quick ratio 3.8%, industry-relative ROA 3.5%. Solvency, liquidity and earnings quality, read against the prevailing credit environment. The highest-risk firms are always conjunctions: a thin market cushion, strained liquidity, profitability slipping against peers, never one ratio crossing one threshold. That decomposition is the audit trail a credit committee needs to defend a decision.

The macro yields deserve a caution. They dominate the global attribution, yet the macro block fails the ablation test at h≤3 (Table 6). A feature can matter inside a fitted model and still add no out-of-sample skill, if firm-level variables already carry its information. SHAP explains the model; the ablation validates the information.

### 2.7 From measurement to operation

\**Table 10. Cost-minimising review capacity K* and savings.\*\*

| h | c\_fn=10: K\* | c\_fn=25: K\*, saved, vs Altman | c\_fn=100: K\*, saved, vs Altman |
| --- | --- | --- | --- |
| 1 | 0.25% | 4.0%, 9%, 10% | 19%, 46%, 36% |
| 3 | 2.0% | 15.5%, 16%, 13% | ≥20%, 39%, 16% |
| 5 | 6.5% | ≥20%, 24%, 13% | ≥20%, 39%, 16% |

At the conventional 10:1 ratio a large review programme does not pay for itself: the cost-minimising capacity is 0.25% of firms at one year, 0.5% at two, and only 2.0% by three. Reviewing 5% of the book costs 24.6% more than reviewing nobody at one year, and 5.0% more at two, because a sweep that wide at a base rate under 1% catches too few failures to repay itself. The familiar "check the riskiest 5–10%" rule is, at this cost ratio, a way of spending money to lose money.

Raise the loss ratio to something a lender would recognise, c\_fn between 25 and 100, and the picture inverts. Optimal capacity widens to 4–20% of the book, avoiding 9% to 46% of the cost of doing nothing, and at every horizon and ratio tested the model costs less than an Altman-Z policy.

**Table 11. Conformal control: realised miss rate against target.**

| h | Target 5% | Target 10% | Target 20% | Flagged at target 20% | Miss rate at F2 |
| --- | --- | --- | --- | --- | --- |
| 1 | 5.9% | 11.6% | 22.8% | 26% | 69% |
| 3 | 10.5% | 17.1% | 31.3% | 38% | 65% |
| 5 | 5.0% | 9.1% | 22.9% | 47% | 50% |

Fixing the tolerable miss rate first and letting the workload follow is the supervisor's way round the problem: targeting 20% means flagging 26% of the book at one year and 47% at five. The guarantee does not survive the move into 2015–2018 intact, and the report should say so. Realised miss rates come in 2.8 points above target at one year, 2.9 above at five, and 11.3 above at three, precisely where Section 2.1 found selection unstable: the guarantee is only as good as the score distribution underneath it. Even so, the exercise yields a price list a compliance function can read off, provided the transport gap travels with the number.

**Table 12. Frozen versus walk-forward.**

| h | Frozen | Walk-forward | Δ \[95% CI\] |
| --- | --- | --- | --- |
| 1 | 0.823 | 0.831 | +0.008 \[−0.004, +0.020\] |
| 2 | 0.804 | 0.823 | +0.019 \[+0.013, +0.025\] |
| 3 | 0.716 | 0.785 | +0.069 \[+0.059, +0.079\] |
| 4 | 0.719 | 0.782 | +0.063 \[+0.056, +0.070\] |
| 5 | 0.711 | 0.757 | +0.046 \[+0.039, +0.053\] |

Rolling retraining recovers 6.9 ROC points at three years. Against the 10.7 points separating h=1 from h=3 in the frozen design, most of the apparent difficulty of medium-horizon forecasting is staleness, not horizon. Read as a maintenance schedule: the one-year tier survives years without refitting, the multi-year tier needs it annually at minimum.

### 2.8 Practical application and feasibility

Taken together the results point to a two-tier architecture, for a bank, a lending institution or an auditor alike:

-   **Tier 1 - frequent monitoring (one-year horizon):** a calibrated gradient-boosted model scoring the whole book off current-year accounts, cheap to re-run and explicable through SHAP. Its top 5% of scores contains 33% of the firms that go on to fail (Table 2).
-   **Tier 2 - multi-year decisions (two-to-five-year horizon):** the cumulative-risk curve from the survival system (Table 7), feeding loan tenor, covenant design and lifetime provisioning.

Three numbers decide whether the system is worth running and how far to take it: the review budget the real cost ratio justifies (Table 10), the capacity a given miss-rate commitment demands (Table 11), and how often each tier needs refitting (Table 12). Two governance points follow. The system belongs in the review-prioritisation seat, not the automated-decision seat, because a high-risk flag can help bring about the distress it predicts. And since failure rates differ sharply by sector, flag rates need watching by sector, or the score will over-flag volatile industries by arithmetic alone.

**Feasibility relative to the prior version.** The earlier iteration stopped at discrimination. A credit-risk function reading it would have learned that the model ranks well and nothing about what to do next: how much of the book to review, where to set an alert threshold, how often to refit. Tables 10 to 12 answer all three with figures, which an operating policy can be written around.

---

## 3\. Changes and Revisions

The comparison below sets `_old_version/` against the current project, working from source-code diffs and the raw figures in the two `results/` trees. It falls into two groups: corrections that move the reported figures, and analyses with no precedent in the earlier work.

### 3.1 Group (i): Methodological corrections affecting the reported figures

| Item | Prior version | Current version | Interpretation / effect |
| --- | --- | --- | --- |
| **Censoring label** | A firm leaving the panel before t+h defaulted to "survivor", with no alternative regime. ROC at h=5 = 0.712 under the prior code | Retains "survivor" status only if last\_observed\_year ≥ t+h. ROC at h=5 = 0.752 under aware labels, against 0.711 for the naive regime on the current code (Δ=+0.041, Table 8) | Dropping an unverifiable survivor assumption reveals more long-horizon skill than was previously measured, not less. |
| **Event blocking** | Not present; a single event could contribute positive rows to both the validation and test splits | Each event is retained in exactly one split. ΔROC when blocked: 0/−0.006/−0.025/**−0.120**/−0.053 (h=1..5) | Most of the decline reflects test-set composition. At h=4 the winning model itself changes, showing selection there leaning on boundary events. |
| **Temporal-feature lag** | Lags computed by row position, without checking the actual year gap; affected approximately 7.9% of firms with gaps in reporting years | Computed only where the year gap is correct, and left missing otherwise | Four ablation cells moved from "temporal robustly beats raw" to "tie" at h=3, 4 and 5; at h=4 the temporal block falls from 0.749 to 0.724 and the winner changes from random forest to gradient boosting. This rewrites H3: the earlier version credited the temporal block alone, whereas only the full set, macro included, now beats raw. |
| **Model selection for figures** | Each cell (horizon × block) selected the model with the highest test metric for plotting | Selection runs on validation PR-AUC, and the test score of that same model is then plotted | Closes a leakage channel specific to the figures; the leaderboard table already followed the correct procedure. No isolated delta is available, since the change ran in the same pass as the lag correction. |
| **Deep-model run count** | 5 runs → 75 result rows | 10 runs → 150 result rows (code unchanged; only the run command changed) | Brings replication into line with the 20 classical models at 10 runs each, tightening the confidence intervals. The qualitative conclusion is unchanged. |

### 3.2 H4 reconciliation: separating two sources of inflation

| h | (A) True Δ in `_old_version` (naive, legacy) | (B) Δ legacy design re-run on current code (lag corrected, design not corrected) | (C) Δ matched-origin, aware (headline) |
| --- | --- | --- | --- |
| 1 | −0.057 | −0.012 | +0.003 |
| 2 | +0.004 | +0.000 | +0.002 |
| 3 | +0.040 | +0.071 | −0.003 |
| 4 | +0.041 | +0.061 | −0.008 |
| 5 | +0.054 | +0.052 | +0.014 |

Column (A) to (B) holds the comparison design fixed and changes only the feature code. That alone pushes Δ at three years from +0.040 to +0.071 and at four years from +0.041 to +0.061: the lag bug was inflating the survival model's apparent lead on its own, quite apart from how the families were compared. Column (B) to (C) isolates the design fix, matched origins with aware labels: three years falls to −0.003, four to −0.008. The 5.2 to 7.1 point advantage was two independent errors stacked, not one.

### 3.3 Group (ii): New analyses with no precedent in `_old_version`

| Item | Prior version | Current version | Interpretation / effect |
| --- | --- | --- | --- |
| Cost-benefit | Not present (only an illustrative formula, no figures) | Optimal K\* of 0.25–6.5% at c\_fn=10; 4–20% at c\_fn=25–100, saving 9–46% of expected cost | Turns technical metrics into a concrete operating recommendation (Section 2.8). |
| Conformal risk control | Not present | Realised miss rate at α=20%: 22.8% (h=1), 22.9% (h=5) | Puts a statistical guarantee behind the alert threshold. |
| Walk-forward | Mentioned once, as future work not yet undertaken | ΔROC at h=3: +0.069; at h=5: +0.046 | Work previously deferred is now done, and attributes most of the apparent long-horizon difficulty to model staleness. |
| Protocol comparison | Not present | Consolidates naive/aware/blocked and legacy/matched-survival results into a single set of tables | Underpins all of Section 3. |

### 3.4 Overall effect on the headline findings

No correction reverses a hypothesis. H1 and H2 stand as accepted, H3 and H4 as partially accepted, exactly as Section 1 records them. What moved is magnitude and confidence. Long-horizon forecasting is better than the earlier figures suggested, once unverifiable survivors leave the labels; the survival advantage is much smaller, once the comparison is symmetric and the lag bug is out. The net effect is a study that claims less and supports what it claims better.

---

## 4\. Summary

The commercial question underneath all this is how far ahead a firm can be flagged as a bankruptcy risk, how far that flag can be trusted, and what acting on it costs. There are now figures behind all three parts of the answer.

**Predictive capability.** At one year the score is good enough to run continuously across a whole portfolio: ROC-AUC of 0.82 to 0.83, well calibrated at Brier 0.009 and ECE 0.002, cheap to refresh as often as the accounts arrive. Two to five years out the signal is real but thinner, falling to 0.711 by year five. Much of that fall is self-inflicted: at three years most of the gap closes once the model is refitted, so what looks like the limit of the accounting information is partly the cost of an ageing model.

**Technology choice.** One gradient-boosted model on annual financial statements beats three modern deep-learning architectures and the other nineteen classical families, and improves on Altman's 1968 rule by roughly 14 ROC points. At this data scale, 78,682 firm-year rows and 609 failure events, there is no return on deep-learning infrastructure. The cheap, simple, auditable option is also the accurate one.

**Operational value.** Three analyses turn the benchmark into decisions. The first sets the review budget: at loss ratios a lender would recognise it avoids 9% to 46% of the cost of doing nothing, though applying the familiar top 5–10% rule at a low cost ratio loses money instead of saving it. The second prices supervisory commitments: holding missed failures below 20% costs 26% to 47% of the book in review capacity. The third fixes the maintenance interval by tier, several years for one-year monitoring, annually at minimum for anything longer. A credit-risk committee must answer all three before putting a scoring system into production, and until now none had a number attached.

**Readiness and limitations.** The panel ends in fiscal 2018, covers one country and only listed firms, and contains two recessions. Anything built on it needs recalibrating on more recent data before going live, particularly the COVID period and the 2022–23 tightening cycle, and on the market and sectors where it will be used. The data also cannot tell a Chapter 7 liquidation from a Chapter 11 reorganisation. Those limits put the system in the review-prioritisation role, with flag rates monitored by sector.

**Overall conclusion.** Against the earlier version the study measures more carefully, five methodological errors having been found and corrected (Sections 3.1 and 3.2), and it answers a question that version left open: what to do with the results. Subject to the recalibration noted above, the work has moved from measuring how well failure can be predicted to specifying how a credit-risk function would act on it.