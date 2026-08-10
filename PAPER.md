# Horizon-Aware Bankruptcy Early Warning: A Leakage-Safe Benchmark of Machine Learning, Selective Ensembles, Discrete-Time Survival, and Deep Sequence Models on the American Stock Market

## Abstract

Corporate bankruptcy prediction is one of the foundational problems of credit-risk management, yet the empirical literature remains fragmented by inconsistent labelling conventions, information leakage across the train–test boundary, and an over-reliance on a single one-year-ahead classification task evaluated with metrics that are ill-suited to extreme class imbalance. This paper develops and stress-tests a *horizon-aware* early-warning framework on the public American Bankruptcy panel of 8,971 firms and 78,682 firm-year observations spanning 1999–2018. The framework rests on three design commitments that jointly determine the credibility of any reported gain: (i) a corrected, event-based labelling scheme that distinguishes the naïve repeated static status label from a *within-horizon* early-warning target and an *exact-horizon* target; (ii) a strictly chronological, leakage-safe split by *basis year* (the year being predicted), with all preprocessing statistics, calibration maps, operating thresholds, and ensemble weights estimated without ever touching the held-out test years 2015–2018; and (iii) a full evaluation protocol built for imbalance—precision-recall area, prevalence-normalised lift, top-K risk capture, calibration error, and cost-weighted loss—rather than accuracy or raw ROC alone. Within this protocol we benchmark twenty classical model families, four selective ensembles, a discrete-time survival (hazard) reformulation, and three deep sequence architectures (LSTM, GRU, and the inverted-attention iTransformer), across five prediction horizons and five nested feature information sets, with each configuration repeated over ten class-balanced undersampling runs to produce confidence intervals and bootstrap-based paired significance tests. Four robust findings emerge. First, skill decays steeply with horizon: the validation-selected best classical test ROC-AUC falls from 0.823 at one year to 0.711 at five years, and the prevalence-normalised precision-recall lift falls strictly monotonically in lockstep, confirming genuine information decay rather than a base-rate artefact. Second, model complexity does not buy performance: validation-selected tree-ensemble and gradient-boosting models dominate, while every deep sequence model is beaten by the classical benchmark at every horizon with separated 95% confidence intervals, and the modern attention model is the weakest of all—short look-back windows and sparse positive events place attention architectures outside their design regime. Third, engineered information helps only when the warning horizon is genuinely long, and in a specific composition: at four and five years the deterioration-dynamics step over a ratio base (+0.027 and +0.030 test ROC-AUC) and the macro-context step (+0.020 and +0.008) are each robustly positive, yet only the full information set beats raw levels outright, because the static-ratio recoding those steps sit on is itself value-destroying; at one to three years every engineered block is neutral or robustly worse than the raw accounts. Fourth, a discrete-time survival reformulation that models one-period hazards and compounds them into cumulative risk is statistically indistinguishable from binary classification at one to four years and holds a small, statistically supported advantage at five, once the two families are compared on strictly identical training origins, selection splits, and test rows — and we show that the much larger "survival crossover" produced by the naive period-based comparison is mostly an artefact of asymmetric data windows and an unstable comparator, a decomposition we report in full. Four further analyses harden and operationalise these findings. A censoring-aware relabelling shows that the standard convention of treating firms that exit the panel as survivors mislabels up to 43% of five-year rows and systematically understates long-horizon skill (the honest five-year ROC-AUC is 0.752, not 0.711). An expected-cost analysis over analyst review capacity shows that the learned model strictly dominates an Altman-Z review policy at every horizon and cost ratio, but also that large review programmes are cost-justified only when a missed failure is at least ~25 times as costly as a review. A split-conformal alerting rule attaches distribution-free miss-rate guarantees that transport across the 2015–2018 regime shift to within a few percentage points. And a walk-forward study prices model staleness: re-training recovers almost nothing at one year but five to seven ROC points at three-to-five years, flattening the deployable skill term structure to 0.831–0.757. We report every result—including the honest under-performance of the deep models and the deflation of our own initial survival comparison—rather than tuning it away, and we translate the findings into concrete operating guidance for a bank or regulator running a firm-level early-warning desk. The paper's contribution is not a new algorithm but a measurement framework: a reproducible template that separates real predictive signal from methodological artefacts such as label leakage, base-rate confounds, and metric mis-specification.

**Keywords:** bankruptcy prediction; credit risk; early-warning systems; class imbalance; discrete-time survival analysis; right-censoring; gradient boosting; deep learning; model calibration; leakage-safe validation; precision-recall; conformal prediction; decision-curve analysis.

**JEL classification:** G33 (Bankruptcy; Liquidation), G17 (Financial Forecasting and Simulation), C53 (Forecasting and Prediction Methods), C41 (Duration Analysis), M41 (Accounting).

---

## 1. Introduction

The prediction of corporate failure is among the oldest and most economically consequential forecasting problems in finance. Its lineage runs from the univariate ratio analysis of Beaver (1966), through the multiple-discriminant Z-score of Altman (1968) and the logit model of Ohlson (1980), to the hazard-based duration models of Shumway (2001) and the market-based structural models of Campbell, Hilscher, and Szilagyi (2008). Each generation improved on the last by relaxing a binding assumption: Altman relaxed univariate thinking, Ohlson relaxed the joint-normality of discriminant analysis, Shumway relaxed the static single-period frame, and the machine-learning literature of the last decade has relaxed the linear-functional-form assumption entirely. The stakes are large and asymmetric. A bank that fails to anticipate a borrower's default absorbs the full loss-given-default; a regulator that fails to anticipate a cluster of failures faces systemic contagion; an auditor that fails to flag a going-concern problem faces litigation. In every case the cost of a *missed* failure (a false negative) dwarfs the cost of a *false alarm* (a false positive)—an asymmetry that, as we argue below, must be built into the objective function rather than bolted on afterward.

The economic magnitude of the problem is difficult to overstate. Corporate default is the primary channel through which credit risk—the largest single risk category on most banks' balance sheets—converts into realised loss, and the accuracy of the models that price and provision for it feeds directly into loan pricing, regulatory capital under the Basel framework, expected-credit-loss provisioning under IFRS 9 and CECL, and the going-concern opinions that underpin the audit profession. A one-percentage-point improvement in the ability to rank borrowers by failure risk translates, across a large loan book, into materially lower realised loss and lower regulatory capital held against unexpected loss. Yet the same features that make the problem economically central also make it statistically hard: failures are rare, heterogeneous, and clustered in time around macroeconomic downturns, so a model that appears excellent in a benign sample can fail precisely when it is most needed. The forecasting horizon compounds the difficulty. A one-year-ahead warning is useful for provisioning and monitoring, but many credit decisions—loan tenor, covenant structure, lifetime-loss provisioning—require a *multi-year* view of failure risk, and the further ahead one forecasts, the thinner the signal in the current accounts. A serious treatment of bankruptcy prediction must be explicitly *horizon-aware*: it should report a term structure of predictive skill, not a single accuracy number. That is exactly what this paper delivers.

Despite fifty years of research, three methodological pathologies continue to contaminate empirical bankruptcy studies and make cross-paper comparison nearly impossible. We take each as a design constraint rather than a footnote.

**Pathology 1: Label ambiguity.** Public bankruptcy datasets typically ship with a firm-level status flag—"alive" or "failed"—that many studies propagate backward across *every* historical year of a failed firm. A firm that files for bankruptcy in 2010 but has ten years of prior filings then contributes ten "failed" rows. This inflates the apparent positive rate (in our data, from a true event rate of 0.77% to a static rate of 6.63%), teaches the model to recognise firms that are *already* in distress rather than firms that *will become* distressed, and destroys the very notion of a forecast horizon. We treat the labelling decision as a first-class modelling choice and construct four distinct labels—static status (retained only for audit), one-year event, within-horizon, and exact-horizon—whose event rates and business meanings differ by an order of magnitude.

**Pathology 2: Information leakage.** Random train–test splits, k-fold cross-validation over pooled firm-years, and preprocessing fitted on the full sample all leak future information into the past (Kaufman, Rosset, Perlich, & Stitelman, 2012). When a firm contributes correlated observations across years, a random split places some of its years in training and others in test; when winsorisation bounds, imputation medians, or feature-scaling parameters are computed on the pooled sample, the test distribution informs the training transform. Both inflate reported performance in ways that vanish in deployment, where the future is genuinely unknown. We eliminate leakage by splitting strictly on the *basis year*—the calendar year whose outcome is being predicted—and by fitting every learned statistic (imputation, winsorisation, log-transform, scaling, probability calibration, decision threshold, ensemble weights, and stacking coefficients) exclusively on data that precede the test window.

**Pathology 3: Metric mis-specification.** With a positive rate below one percent, a model that predicts "no firm ever fails" achieves 99%+ accuracy and zero economic value. Even ROC-AUC, though threshold-independent, is optimistic under extreme imbalance because it rewards ranking healthy firms correctly—of which there is a vast majority—as much as ranking the rare failures. We therefore lead with precision-recall area and its prevalence-normalised lift, report top-K risk capture (the operationally meaningful question "if analysts can review only the riskiest K% of firms, what fraction of true failures do they catch?"), and add calibration error and a cost-weighted loss that prices false negatives an order of magnitude above false positives.

Against this backdrop, the paper asks four questions that a credit-risk practitioner would actually pose, and answers each with a pre-registered, leakage-safe experiment.

1. **How far ahead can failure be predicted, and does skill decay?** We estimate the same model families at horizons of one to five years and measure whether performance falls, and whether any fall is real signal decay or merely a change in the base rate.
2. **Does model complexity pay?** We benchmark twenty classical families against selective ensembles and three deep sequence models on an identical protocol, asking whether recurrent memory or attention over multi-year histories beats hand-crafted tabular features.
3. **What information matters, and when?** We build five nested feature sets—raw accounting levels, finance-domain ratios, within-firm temporal deterioration, industry-year relative position, and macro-financial context—and test which increments deliver *statistically robust* gains at each horizon.
4. **Does time-to-event structure help?** We reformulate the problem as a discrete-time hazard model, compounding one-period hazards into cumulative multi-year risk, and ask whether this survival framing beats direct binary classification, and at which horizons.

Each question is paired with a falsifiable economic hypothesis, stated here so that the empirical sections can be read as tests rather than as an exploratory trawl:

- **H1 (Horizon decay).** Predictive skill declines with the forecast horizon, and the decline is a genuine loss of information content, not a mechanical consequence of the rising within-horizon base rate. *Test:* both raw ROC-AUC and the prevalence-normalised precision-recall lift should fall monotonically in $h$.
- **H2 (Complexity does not pay).** On a heavy-tailed, sparse-event tabular panel, gradient-boosted and bagged-tree learners weakly dominate both linear models and deep sequence networks. *Test:* the validation-selected tree ensembles should beat every recurrent and attention model at every horizon with separated confidence intervals.
- **H3 (Levels versus trajectories).** Near-term failure is encoded in the *level* of current accounts, so engineered features add little; long-term failure is encoded in the *trajectory*, so within-firm deterioration features add value only at long horizons. *Test:* the temporal block should beat the raw block under paired inference only at $h\ge 4$.
- **H4 (Time-to-event structure).** Modelling *when* a firm fails, and compounding period hazards into cumulative risk, helps only once the horizon is genuinely multi-period. *Test:* under a protocol-fair comparison — identical training origins, selection splits, and evaluation rows for the survival and binary systems — the discrete-time survival system should not lag binary classification at $h=1$ and should hold a positive advantage at the longest horizons.

The answers, previewed in the abstract and detailed in Sections 7–9, confirm H1 and H2 outright, and H3 and H4 in qualified forms that we argue are more informative than the originals. Deterioration dynamics do carry long-horizon signal, but as an increment over a ratio base rather than over raw levels, and only the full information set — dynamics plus macro context — clears a conservative robustness bar (Section 8.2). And once the survival comparison is made protocol-fair, the survival system is statistically indistinguishable from binary classification through four years and holds a small, supported edge at five — while the much larger crossover produced by a naive period-based comparison turns out to be mostly a protocol artefact (Section 7.4), itself a finding about measurement. Together they form a coherent economic narrative. A firm's current accounting *level* already reveals whether it is about to fail, so a simple tabular learner on current-year ratios is hard to beat at short horizons; further out, that level stops being informative and the firm's *trajectory*—its deterioration features and time-to-event structure—starts to carry the signal instead. The contribution is a measurement discipline, not a new estimator. By holding the protocol fixed and letting twenty-plus systems compete on it, we can attribute observed differences to the models and information sets rather than to hidden differences in labelling, splitting, or scoring—differences that, we contend, explain much of the apparent disagreement in the prior literature.

The remainder of the paper is organised as follows. Section 2 reviews the intellectual lineage and positions our contribution. Section 3 describes the data and the labelling problem. Section 4 develops the methodology in full, deriving and explaining every equation. Section 5 specifies the experimental design. Section 6 defines the evaluation metrics. Sections 7 and 8 report the headline and robustness results. Section 9 discusses managerial implications, and Section 10 states limitations and an agenda for future work, and Section 11 concludes.

---

## 2. Related Work and Theoretical Positioning

### 2.1 From ratios to discriminant analysis

The modern literature begins with Beaver (1966), who showed that individual accounting ratios—most notably cash flow to total debt—separate failing from surviving firms years before failure. Altman (1968) generalised this into a multivariate framework using multiple discriminant analysis (MDA), producing the celebrated Z-score:

$$
Z = 1.2\,\frac{WC}{TA} + 1.4\,\frac{RE}{TA} + 3.3\,\frac{EBIT}{TA} + 0.6\,\frac{MVE}{TL} + 1.0\,\frac{S}{TA}. \tag{1}
$$

Here $WC$ is working capital, $TA$ total assets, $RE$ retained earnings, $EBIT$ earnings before interest and taxes, $MVE$ the market value of equity, $TL$ total liabilities, and $S$ sales. Each of the five terms encodes a distinct dimension of financial health—liquidity ($WC/TA$), cumulative profitability and firm age ($RE/TA$), operating productivity of assets ($EBIT/TA$), market-based solvency cushion ($MVE/TL$), and asset turnover ($S/TA$)—and the discriminant weights were estimated to maximise between-group separation under the assumption of multivariate-normal, equal-covariance class distributions. Altman later relaxed the reliance on a public market price with the $Z''$ variant for private and non-manufacturing firms:

$$
Z'' = 6.56\,\frac{WC}{TA} + 3.26\,\frac{RE}{TA} + 6.72\,\frac{EBIT}{TA} + 1.05\,\frac{BVE}{TL}, \tag{2}
$$

where $BVE$ is the book value of equity. We reconstruct both scores from the raw accounting fields (Section 4.4) and use them not as decision rules but as engineered covariates, allowing nonlinear learners to discover interactions the linear discriminant cannot. This choice is empirically motivated: on our panel the fixed Z-score is a weak standalone classifier—it rates 16% of firms in their final pre-bankruptcy year as "Safe" and attains a held-out test ROC-AUC of only 0.686 one year out (Appendix F)—so there is substantial room for learned models to improve on the 1968 weights while retaining the interpretable ratios beneath them.

### 2.2 From discriminant analysis to conditional-probability models

MDA's joint-normality assumption is routinely violated by accounting data, which are heavy-tailed, skewed, and frequently negative (in our sample, retained earnings is negative in 51% of rows, net income in 43%, and EBIT in 36%). Ohlson (1980) replaced MDA with the logit model, estimating

$$
P(y_i = 1 \mid \mathbf{x}_i) = \frac{1}{1 + \exp\!\left(-\boldsymbol{\beta}^\top \mathbf{x}_i\right)}, \tag{3}
$$

which requires no distributional assumption on the covariates and yields a directly interpretable default probability. Zmijewski (1984) added a probit variant and, importantly, drew attention to *choice-based sample bias*—the tendency to over-sample failures relative to their population frequency—which is exactly the imbalance problem we confront with undersampling and prevalence-aware metrics. Logit and probit remain the workhorse baselines of the accounting and banking literatures and appear in our benchmark as `logistic_regression`, `elastic_net_logistic`, and `ridge_classifier`.

### 2.3 From static classification to hazard models

Shumway (2001) made the pivotal observation that bankruptcy is intrinsically a *duration* phenomenon: a firm is at risk in every period it survives, and a static single-period classifier that ignores the timing of failure both wastes data and produces biased, inconsistent estimates. He showed that a discrete-time hazard model is econometrically equivalent to a multiperiod logit fitted on firm-year observations with a carefully constructed baseline hazard, and that it dominates static models out of sample. Campbell, Hilscher, and Szilagyi (2008) extended the hazard specification with market variables and volatility, mapping the empirical determinants of failure over horizons from one month to several years. A parallel structural tradition prices default from the market value and volatility of the firm's assets (Merton, 1974), though reduced-form hazard models forecast at least as well out of sample (Bharath & Shumway, 2008); within the hazard tradition, Chava and Jarrow (2004) established the role of industry effects, and Duffie, Saita, and Wang (2007) extended default prediction to multi-period term structures with stochastic covariates — the closest antecedents of the industry-relative features and horizon-decomposed design used here. Our discrete-time survival benchmark (Section 4.9) operationalises exactly this insight in a machine-learning setting: we expand each firm-year origin into person-period rows, estimate a one-period hazard with flexible learners, and compound the hazards into cumulative multi-year risk. Under a strictly protocol-fair comparison the survival framing matches binary classification through four years and retains a small, statistically supported edge at five (Section 7.4) — a qualified but genuine vindication of Shumway's argument in a modern, leakage-controlled design, and one we show is easily overstated when the two families are benchmarked on asymmetric data windows.

### 2.4 The machine-learning turn and its discontents

The last decade has seen an explosion of machine-learning applications to bankruptcy prediction—random forests (Breiman, 2001), gradient boosting (Friedman, 2001), support vector machines, and deep neural networks—typically reporting large accuracy or AUC gains over logit. Barboza, Kimura, and Altman (2017) documented consistent gains for ensemble trees over MDA and logit; Zięba, Tomczak, and Tomczak (2016) reached the same verdict with boosted trees and synthetic features, Mai, Tian, Lee, and Ma (2019) extended the input space to textual disclosures, and a broad meta-literature has since confirmed that gradient-boosted trees are strong default learners on tabular financial data. However, three concerns recur. First, many studies report accuracy or F1 on artificially balanced samples, obscuring performance at the true base rate. Second, few control rigorously for leakage across correlated firm-years. Third, deep learning results are frequently reported only where they win, creating a publication-selection bias in favour of complex models. Recent tabular-deep-learning benchmarks (Grinsztajn, Oyallon, and Varoquaux, 2022; Shwartz-Ziv & Armon, 2022) find that gradient-boosted trees still outperform deep networks on medium-sized heterogeneous tabular data—precisely the regime of bankruptcy panels. Our results align with this: on an honest protocol, the deep sequence models lose at every horizon, and we report that loss rather than suppress it.

The reasons trees dominate here are structural rather than incidental, and worth making explicit because they motivate our model-space choices. Accounting panels are *heterogeneous* (each feature has its own scale, sign convention, and marginal distribution), *heavy-tailed* (Section 3.2), and *sparse in the target* (fewer than one positive per hundred rows). Axis-aligned recursive partitioning is naturally invariant to monotone per-feature transformations, robust to outliers because a split depends only on rank order, and able to isolate the rare positives in deep, narrow regions of feature space without imposing a global functional form. Gradient boosting further concentrates capacity on the hard, misclassified positives through the stagewise residual fitting of Equation (21). Neural networks, by contrast, must *learn* scale-invariance and interaction structure from data, which is expensive when events are scarce; and attention mechanisms, designed to route information across many dense tokens, have little to attend to when the sequence is five annual snapshots of eighteen variables. These are not tuning failures but regime mismatches, and they frame our central empirical claim (H2) as a statement about the data-generating regime, not about deep learning in the abstract.

### 2.5 Calibration, imbalance, and cost-sensitivity

A parallel methodological literature stresses that a good *ranking* is not the same as a usable *probability*. Platt (1999) and Zadrozny and Elkan (2002) introduced logistic and isotonic post-hoc calibration; Niculescu-Mizil and Caruana (2005) documented that boosted trees and SVMs produce systematically distorted scores that calibration repairs; Guo, Pleiss, Sun, and Weinberger (2017) documented the same for modern neural networks. Under extreme imbalance the distortion is severe and ordinary equal-width reliability diagrams are uninformative because nearly all mass falls in the lowest-probability bin—hence our use of adaptive, equal-mass binning (Equation (34)). On the cost side, Elkan (2001) formalised cost-sensitive classification and showed that the optimal decision threshold is a function of the misclassification-cost ratio, which is exactly why we tune the operating point on an asymmetric $F_2$ objective (Equation (24)) and report a false-negative-weighted loss (Equation (35)). These strands are usually treated as afterthoughts in bankruptcy papers; we treat them as first-class evaluation axes.

### 2.6 The dataset and its benchmark of record

The empirical substrate of this paper is the American Bankruptcy dataset released by Lombardo, Pellegrino, Adosoglou, Cagnoni, Pardalos, and Poggi (2022, *Future Internet* 14(8):244), "Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks." Their central contribution was to make a large, real, multi-year default panel public—thereby enabling the reproducible benchmarking that the field has lacked—and to study both survival-probability estimation and time-series default prediction. We adopt their data and, crucially, their spirit of open benchmarking, but we extend the methodology along the label-correction, leakage-control, horizon-decomposition, and metric axes described above, and we broaden the model space to twenty classical families, four ensembles, five survival learners, and three deep sequence architectures under one protocol. Our reconstruction of their Table 1 bankrupt-firm counts by prediction year matches exactly (Section 3.3), which anchors our pipeline to the published benchmark and lets readers trust that downstream differences are methodological rather than data-processing artefacts.

### 2.7 Positioning

The paper's novelty is therefore integrative and evaluative rather than architectural. We do not propose a new learning algorithm. We propose a *measurement framework*—horizon-aware labels, basis-year chronological splitting, a leakage-safe preprocessing and selection pipeline, and an imbalance-appropriate metric suite—and we use it to adjudicate, on equal terms, the central empirical debates of the field: how far ahead failure is predictable, whether complexity pays, which information matters and when, and whether time-to-event structure helps. By holding the labelling, splitting, and scoring protocol fixed while many systems compete on it, the framework makes observed performance differences attributable to the models and information sets themselves rather than to differences in experimental setup.

A final dimension of the contribution is *reproducibility as a first-class deliverable*. Every result in this paper is generated by a modular pipeline in which each research concern—label construction, leakage-safe preprocessing, macro ingestion, feature engineering, model comparison, ensembling, calibration, and reporting—lives in its own auditable module, and every benchmark run emits a machine-readable metadata file, a data-audit table, per-configuration leaderboards, calibration-curve points, and a quality-check file that hard-fails the run if any invariant is violated (Appendix C). The reconstructed failure counts are checked against the published benchmark on every run, the chronological splits and per-run seeds are fixed in code, and the entire factorial is deterministic. This means a reviewer or a practitioner can re-execute the benchmark, obtain identical numbers, and vary a single design choice—a label, a split boundary, a feature block—to see its isolated effect. Every number reported in this paper can therefore be independently re-executed and verified, and any design choice can be changed in isolation to test its effect.

---

## 3. Data

### 3.1 Source and structure

The dataset is a firm-year panel of publicly listed U.S. companies observed annually from fiscal year 1999 through 2018. After cleaning it contains **78,682 firm-year observations** on **8,971 unique companies**, each described by eighteen anonymised accounting variables $X_1,\dots,X_{18}$, a broad industry code (`Division`, aligned to the SIC one-letter division), a finer `MajorGroup` code, a fiscal year, and a firm-level status label. Firms enter and exit the panel, so the panel is unbalanced: the number of observations per firm ranges from 1 to 20 with a median of 7 and a mean of 8.77. (For reference, the original release of Lombardo et al. (2022) reports 8,262 companies and describes a one-year-ahead prediction task; our cleaned copy carries 8,971 distinct company identifiers over the same 1999–2018 span and a firm-level *static* status label, which we correct to event-based labels in Section 4.3. We anchor our version to the published benchmark by reproducing its Table 1 failure counts exactly—Section 3.3—so that the two remain directly comparable despite the difference in company count.)

The eighteen raw variables are absolute currency amounts (the source release states no unit), not ratios—a fact with decisive modelling consequences, because absolute magnitudes are dominated by firm size and are therefore only weakly comparable across firms until normalised. Table 1 documents the full data dictionary.

**Table 1. Raw accounting variable dictionary.**

| Var | Name | Economic meaning |
|-----|------|------------------|
| $X_1$ | Current Assets | Assets expected to be liquidated or used within one year |
| $X_2$ | Cost of Goods Sold | Direct cost attributable to goods sold |
| $X_3$ | Depreciation & Amortisation | Periodic loss of value of tangible and intangible assets |
| $X_4$ | EBITDA | Earnings before interest, taxes, depreciation, amortisation |
| $X_5$ | Inventory | Raw materials and goods held for production or sale |
| $X_6$ | Net Income | Bottom-line profit after all expenses and taxes |
| $X_7$ | Total Receivables | Money owed by customers for delivered goods/services |
| $X_8$ | Market Value | Market capitalisation of equity |
| $X_9$ | Net Sales | Gross sales net of returns, allowances, discounts |
| $X_{10}$ | Total Assets | Total book value of assets |
| $X_{11}$ | Total Long-Term Debt | Obligations not due within one year |
| $X_{12}$ | EBIT | Earnings before interest and taxes |
| $X_{13}$ | Gross Profit | Sales less cost of goods sold |
| $X_{14}$ | Total Current Liabilities | Obligations due within one year |
| $X_{15}$ | Retained Earnings | Cumulative undistributed profit |
| $X_{16}$ | Total Revenue | Total income before expenses |
| $X_{17}$ | Total Liabilities | All debts and obligations owed externally |
| $X_{18}$ | Total Operating Expenses | Expenses of normal operations |

### 3.2 Distributional properties and their modelling implications

Exploratory analysis reveals three properties that shape every subsequent design choice. First, **extreme skewness and heavy tails**: seventeen of the eighteen variables have absolute skewness above one (the sole exception being retained earnings, $X_{15}$, at $0.54$), with the most extreme reaching about $6.2$—depreciation and amortisation, $X_3$—which also carries the highest excess kurtosis, roughly $51$. The ratio of the maximum to the (strictly positive) minimum total assets is on the order of $1.0\times10^{8}$. This mandates a variance-stabilising transform for scale-sensitive learners and a robust clipping of extreme values. Second, **pervasive negativity**: twelve of the eighteen variables take at least one negative value, and for several the negative share is large—retained earnings ($X_{15}$) is negative in 51.2% of rows, net income ($X_6$) in 43.2%, EBIT ($X_{12}$) in 36.2%, and EBITDA ($X_4$) in 29.2%—whereas long-term debt ($X_{11}$) is effectively never negative (a single row). This economically meaningful negativity rules out a naïve logarithm and motivates the *signed* log transform of Equation (16). Third, **near-duplicate columns**: net sales ($X_9$) and total revenue ($X_{16}$) are perfectly correlated ($\rho = 1.00$) and are therefore genuine duplicates, so we retain $X_9$ for the Altman sales term and treat $X_{16}$ as redundant. We keep the raw columns available to tree learners, which are indifferent to collinearity, while the leakage-safe scaling and winsorisation (Section 4.5) tame the tails for the linear and distance-based learners that are not.

Boxplots of raw levels split by outcome are nearly indistinguishable between surviving and failing firms—a direct visual demonstration that *absolute* accounting magnitudes carry little cross-sectional default signal until they are normalised by firm size. This is the empirical motivation for the ratio and trend feature blocks of Section 4.4: it is the *structure* of the accounts, not their scale, that discriminates.

### 3.3 The labelling problem and reconstruction of the benchmark

The raw status label marks a firm as "failed" and, in the source encoding, that label is associated with the firm's history. Naïvely, 5,220 firm-years carry a failed status (6.63% of rows), but only **609 firms actually fail**, each at a single point in time. Collapsing the firm-level event to its true timing yields a genuine event rate of just **0.77%**. This gap is the crux of the labelling pathology: a model trained on the 6.63% static label learns to recognise firms that are *already* in a failed state, whereas an early-warning system must recognise firms that are *currently solvent but will fail within the horizon*. We therefore construct four labels (Section 4.3) and treat only the horizon-aware ones as the object of study.

As a validation anchor, we reconstruct the bankrupt-firm counts by prediction year from our corrected event labels and compare them to the published benchmark's Table 1. The counts match exactly across all twenty years—3 in 2000, rising to a crisis-era peak of 59 in 2008 and 58 in 2009, then declining to 21 by 2018 (Table 2; the 36 events with prediction year 2019 come from firms last observed in fiscal 2018 and lie beyond the panel's basis-year splits)—and the pipeline emits a hard quality gate (`paper_table1_bankrupt_counts_match = true`) that fails the run if any count diverges. This exact reproduction confirms that our event-timing logic is faithful to the source data and that downstream differences from the published results are attributable to methodology, not to a data discrepancy.

**Table 2. Reconstructed failures by prediction year (abbreviated).**

| Year | Firms | Failures | Year | Firms | Failures |
|------|-------|----------|------|-------|----------|
| 2000 | 5,308 | 3 | 2010 | 3,743 | 23 |
| 2002 | 4,897 | 10 | 2012 | 3,513 | 25 |
| 2004 | 4,417 | 29 | 2014 | 3,484 | 28 |
| 2006 | 4,205 | 40 | 2016 | 3,354 | 33 |
| 2008 | 4,009 | 59 | 2018 | 3,014 | 21 |
| 2009 | 3,857 | 58 | 2019 | 2,723 | 36 |

The temporal pattern is itself economically informative: the failure rate peaks around the 2007–2009 financial crisis and declines through the long post-crisis expansion, a non-stationarity that a random split would silently exploit and that our chronological design deliberately respects.

This non-stationarity is not a nuisance to be averaged away; it is a defining feature of the deployment problem and a stringent test of model robustness. A random cross-validation fold would place crisis-era and expansion-era firm-years in both training and test, so a model could implicitly learn the aggregate failure rate of the pooled period and enjoy an information advantage that no real forecaster possesses. Our design forbids this: models are fitted predominantly on the high-failure crisis window (train core 1999–2009, when annual failure rates ranged from roughly 6% to 9%) and judged on the low-failure late-2010s (test 2015–2018, when rates fell below 4% and reached 1.3% by 2018). The held-out period is not simply *later*; it is *distributionally different*, a covariate and prior shift of exactly the kind that breaks naïvely validated systems. That our best models retain ROC-AUC above 0.80 at one year under this shift is evidence of genuine, transportable signal rather than memorised base rates, and it is a more honest performance figure than any random-split benchmark would report.

The imbalance itself deserves a precise statement because it drives so many downstream choices. At the true event level the minority share is $\pi \approx 0.0077$, a ratio of roughly one failure to one hundred and thirty survivors. Under such imbalance the marginal accuracy-maximising classifier is the trivial one, and even a strong ranker will place most of its probability mass in a narrow band near zero. Three consequences follow, each addressed by a specific design element: (i) the training signal must be re-weighted or re-sampled so learners do not collapse to the majority class, motivating the repeated undersampling of Equation (19); (ii) the reported score must be prevalence-normalised so that gains are not confounded with base-rate differences across horizons, motivating the lift metrics of Equations (31)–(32); and (iii) the probability scale must be explicitly calibrated on an un-resampled window so that predicted probabilities reflect the true operating prevalence rather than the artificial 50/50 of the training subsample, motivating the calibration design of Section 4.8.

### 3.4 Industry composition

Firms are distributed across ten SIC divisions, dominated by Manufacturing (division D, ~49% of rows) and Services (division I, ~22%). Consistent with the event-based view of failure adopted throughout (Section 3.3), we measure each division's failure rate at the *firm* level—the share of a division's distinct firms that ever fail—rather than at the row level. On this basis the highest failure rates are in Mining (16.3%), Retail Trade (11.4%), and Transport & Utilities (8.5%), against a Manufacturing rate of 6.6% and a Services rate of 3.8%. (Public Administration, division J, shows a nominally higher rate but comprises only 13 firm-years from four firms and is far too small to interpret; we exclude it from this comparison.) Because industry base rates differ so sharply, we include an industry-year relative feature block (Section 4.4) that measures each firm's position against the median of its own division and year, testing whether *relative* weakness predicts failure beyond absolute ratios.

---

## 4. Methodology

This section develops the full modelling pipeline. We proceed in the order in which information flows through the system: chronological splitting (4.1–4.2), label construction (4.3), feature engineering (4.4), leakage-safe preprocessing (4.5), class-balanced resampling (4.6), the model zoo (4.7), probability calibration and threshold selection (4.8), the discrete-time survival reformulation (4.9), the deep sequence models (4.10), and the selective ensemble layer (4.11). Every learned quantity is fitted only on data that precede the test window; we make the leakage boundary explicit at each step.

### 4.1 The basis-year principle

The organising principle of the entire design is that splits must be defined by the *year being predicted*, not by the year the features are observed. For a firm-year with fiscal feature year $t$ and a prediction horizon $h$, define the **basis year**

$$
b = t + h. \tag{4}
$$

The basis year is the calendar year whose bankruptcy outcome the model is trying to forecast from information available at $t$. Assigning an observation to train, calibration, validation, or test by $b$ (rather than by $t$) guarantees that no observation whose *outcome year* falls in the test window can influence training—even if its feature year lies in the training period. It is the panel analogue of purging overlapping outcomes from financial cross-validation (López de Prado, 2018). This is a stricter and more honest criterion than the common practice of splitting by feature year, which would allow a 2014 feature row predicting a 2016 outcome to sit in training while a 2016 outcome is also being tested.

### 4.2 Chronological splits

We partition the basis years into four contiguous, non-overlapping blocks:

$$
\underbrace{[1999, 2009]}_{\text{train core}} \;\rightarrow\; \underbrace{[2010, 2011]}_{\text{calibration}} \;\rightarrow\; \underbrace{[2012, 2014]}_{\text{validation}} \;\rightarrow\; \underbrace{[2015, 2018]}_{\text{test}}. \tag{5}
$$

The **train core** fits model parameters and all preprocessing statistics. The **calibration** block fits the score-to-probability maps and the stacking meta-model. The **validation** block selects operating thresholds, the winning model per configuration, and the ensemble membership and weights. The **test** block (2015–2018) is evaluated exactly once, at the very end, and never informs any fitted quantity. This ordering mirrors deployment: a model built today is calibrated on recent history, tuned on the near past, and judged on a genuinely future period. Because failure rates are non-stationary (Section 3.3), this design also stress-tests each model against a *distribution shift*—training predominantly on the high-failure crisis era and testing on the low-failure late-2010s—which is exactly the regime shift a deployed early-warning system must survive.

### 4.3 Horizon-aware labels

Let $e_i$ denote the event (bankruptcy) year of firm $i$ (undefined for firms that never fail), and let $t$ be the feature year of a given firm-year row. We construct four labels.

**(a) Static status** (audit only):

$$
y^{\text{static}}_{it} = \mathbb{1}\{\text{firm } i \text{ ever fails}\}. \tag{6}
$$

This is the naïve label that repeats a firm's terminal status across all its rows; it inflates the positive rate to 6.63% and is retained purely for sensitivity analysis, never for headline results.

**(b) One-year event:**

$$
y^{\text{event1y}}_{it} = \mathbb{1}\{t = e_i - 1\}, \tag{7}
$$

which marks exactly one positive row per failed firm—the final pre-bankruptcy fiscal year—yielding 609 positives (0.77%). It answers "is this firm one year from failure?"

**(c) Within-horizon** (the main early-warning target):

$$
y^{\text{within}}_{it}(h) = \mathbb{1}\{\,t < e_i \le t + h\,\}. \tag{8}
$$

A row is positive if the firm is currently solvent ($t < e_i$) and fails within the next $h$ years. This is the operationally meaningful label: it directly encodes the question a risk desk asks—"will this firm fail sometime in the next $h$ years?" Its positive rate rises with the horizon, from 0.77% at $h=1$ to 3.54% at $h=5$ (Table 3), because a longer window captures more eventual failures.

**(d) Exact-horizon** (sensitivity):

$$
y^{\text{exact}}_{it}(h) = \mathbb{1}\{\,e_i = t + h\,\}, \tag{9}
$$

positive only if the firm fails in precisely year $t+h$. Its positive rate is roughly flat across horizons (~0.6–0.8%) because each firm contributes one positive at each horizon offset. It is less business-realistic (a desk cares about "within" not "exactly at") but is useful for comparison with look-ahead formulations.

**Table 3. Label event rates by strategy and horizon.**

| Label | $h$ | Total positive | Positive rate | Test positive rate |
|-------|-----|----------------|---------------|--------------------|
| static_status | 1 | 5,220 | 6.63% | 3.01% |
| event_1y | 1 | 609 | 0.77% | 0.89% |
| within_horizon | 1 | 609 | 0.77% | 0.89% |
| within_horizon | 2 | 1,203 | 1.53% | 1.74% |
| within_horizon | 3 | 1,768 | 2.25% | 2.52% |
| within_horizon | 4 | 2,292 | 2.91% | 3.20% |
| within_horizon | 5 | 2,788 | 3.54% | 3.86% |
| exact_horizon | 5 | 496 | 0.63% | 0.70% |

All headline results use the `within_horizon` label. The rising positive rate with horizon is why we lead with *prevalence-normalised* metrics: a raw precision-recall gain at $h=5$ could otherwise be confused with the effect of a higher base rate, and our lift measures (Section 6) divide it out.

**Censoring regimes.** One further labelling decision deserves first-class status. An alive firm that leaves the panel (through delisting, acquisition, or loss of coverage) before the outcome window $[t+1, t+h]$ closes was never observed to survive that window, yet the convention above — shared by the source benchmark and most of the literature — silently labels every such row a survivor. We therefore define two regimes: the **naive** regime just described, retained for the headline tables because it is directly comparable to prior work; and a **censoring-aware** regime that drops every row whose outcome window extends past an alive firm's final panel appearance (failed firms are never dropped, since their event timing is fully known). The difference is far from cosmetic: 68% of never-failing firms exit the panel before 2018, and at $h=5$ the aware regime removes 43% of all firm-year rows — every one of them an *assumed*, never *observed*, survivor — raising the overall positive rate from 3.54% to 6.19%. Section 8.5 re-estimates the benchmark under the aware regime, and the protocol-fair survival comparison of Section 7.4 is conducted under it.

### 4.4 Feature engineering: five nested information sets

We construct features in five incremental blocks, each a superset of the previous, so that ablation cleanly attributes marginal value to each additional information type. The block sizes are 18, 41, 58, 74, and 88 features.

**Block 1 — Raw accounting levels (18 features).** The variables $X_1,\dots,X_{18}$ as provided.

**Block 2 — Finance-domain ratios (41 features).** We add 23 interpretable ratios and distress scores. The Altman components map to the raw fields as

$$
\frac{WC}{TA} = \frac{X_1 - X_{14}}{X_{10}}, \quad \frac{RE}{TA} = \frac{X_{15}}{X_{10}}, \quad \frac{EBIT}{TA} = \frac{X_{12}}{X_{10}}, \quad \frac{MVE}{TL} = \frac{X_8}{X_{17}}, \quad \frac{S}{TA} = \frac{X_9}{X_{10}}, \quad \frac{BVE}{TL} = \frac{X_{10} - X_{17}}{X_{17}}, \tag{10}
$$

from which the Z-score of Equation (1) and the $Z''$-score of Equation (2) are computed directly. We further add liquidity ratios (current ratio $X_1/X_{14}$, quick ratio $(X_1-X_5)/X_{14}$), leverage ratios (debt ratio $X_{17}/X_{10}$, equity ratio $(X_{10}-X_{17})/X_{10}$, long-term-debt-to-assets $X_{11}/X_{10}$, current-liabilities-to-assets $X_{14}/X_{10}$), profitability ratios (ROA $X_6/X_{10}$, gross margin $X_{13}/X_9$, net margin $X_6/X_9$, EBITDA margin $X_4/X_9$), efficiency ratios (asset turnover $X_9/X_{10}$, inventory turnover $X_2/X_5$, operating-expense rate $X_{18}/X_9$), and cash-flow and solvency proxies (cash-flow proxy $(X_6+X_3)/X_{17}$, liability-gap ratio $(X_{17}-X_{10})/X_{10}$). Every division uses the safe operator of Equation (11) to avoid division-by-zero. Crucially, the Altman scores enter as *features*, not as decision rules—we let nonlinear learners discover interactions among the five Altman dimensions rather than imposing the 1968 linear weights.

The safe-division operator returns a missing value (later imputed on training data only) whenever the denominator is negligibly small:

$$
\operatorname{safediv}(a, b) = \begin{cases} a / b & \text{if } |b| > \varepsilon, \\ \text{NaN} & \text{otherwise,} \end{cases} \qquad \varepsilon = 10^{-9}. \tag{11}
$$

**Block 3 — Temporal deterioration (58 features).** These within-firm dynamics are the heart of the horizon story. For a variable $x$ observed for a firm at years $\dots, t-2, t-1, t$, we compute:

*Year-over-year change*, capturing the direction and speed of deterioration in earnings, sales, assets, liabilities, gross profit, ROA, and debt ratio:

$$
\Delta^{\text{yoy}} x_t = \frac{x_t - x_{t-1}}{|x_{t-1}|}, \qquad |x_{t-1}| > 10^{-9}. \tag{12}
$$

The denominator uses the *absolute* prior value so that the sign of the change is preserved even when the base is negative (a firm going from $-100$ to $-50$ in net income is improving, and Equation (12) records a positive change).

*Three-year trend* (a two-period slope over a three-year window), a compact medium-term direction indicator that avoids fitting a per-firm regression:

$$
\text{trend}^{3y}_t(x) = \frac{x_t - x_{t-2}}{2}. \tag{13}
$$

The trend is computed only over an unbroken window (both $t{-}1$ and $t{-}2$ observed), a deliberately stricter condition than the volatility of Equation (14), which accepts any two observed years inside the calendar window; the difference affects 0.5% of rows, all within the 7.9% of firms with reporting gaps, and errs on the side of returning a missing value rather than a slope over a gap.

*Three-year rolling volatility*, a proxy for unstable profitability or leverage, computed as the sample standard deviation of the trailing window (minimum two observations):

$$
\sigma^{3y}_t(x) = \sqrt{\frac{1}{n-1}\sum_{s = t-2}^{t}\big(x_s - \bar{x}\big)^2}. \tag{14}
$$

*Binary deterioration flags* that preserve simple, defensible finance interpretations alongside the black-box learners: negative net income $\mathbb{1}\{X_6 < 0\}$, negative equity $\mathbb{1}\{X_{10}-X_{17} < 0\}$, rising leverage $\mathbb{1}\{\text{debt ratio}_t > \text{debt ratio}_{t-1}\}$, declining profitability $\mathbb{1}\{\text{ROA}_t < \text{ROA}_{t-1}\}$, and the Altman distress-zone flag $\mathbb{1}\{Z \le 1.81\}$ (the classic "distress" cutoff). Every temporal feature uses only current and past fiscal years, so it is safe under the horizon prediction protocol: it can never look forward within a firm. Two implementation details matter for correctness on an unbalanced panel and are stated explicitly. First, all lags are *year-indexed rather than row-indexed*: 7.9% of firms have gaps in their reporting years, and a positional lag would silently compare accounts three years apart while labelling the result "year over year"; a lag is therefore valid only when the lagged observation is exactly the required number of fiscal years earlier, and the rolling volatilities are computed over calendar-year windows for the same reason. Second, when a flag's one-year lag is unobserved (a firm's first panel year, or the year after a gap) the flag is set to zero by convention — it encodes "no *observed* deterioration" — a choice we state rather than leave implicit because these indicator columns bypass the imputation step.

**Block 4 — Industry-year relative position (74 features).** For a set of core ratios (working capital, EBIT/TA, debt ratio, equity ratio, ROA, gross margin, operating-expense rate, asset turnover), we measure each firm against the median of its own division $d$ and year $t$:

$$
r^{\text{diff}}_{it} = r_{it} - \operatorname{median}_{j \in d,\, \text{year} = t} r_{jt}, \qquad r^{\text{ratio}}_{it} = \operatorname{safediv}\!\big(r_{it}, \operatorname{median}_{j \in d,\, t} r_{jt}\big). \tag{15}
$$

Because the median uses no bankruptcy labels, this block is free of target leakage; it captures whether a firm is weak *relative to its peers* in the same industry and macro year, testing the hypothesis that relative underperformance predicts failure beyond absolute levels.

**Block 5 — Macro-financial context (88 features).** We enrich the panel with nine annualised FRED macro series joined by feature year only (never by the future outcome year, which would leak future macro conditions): real GDP growth (from GDPC1), unemployment rate (UNRATE), inflation (CPIAUCSL), the federal funds rate (FEDFUNDS), the 10-year-minus-2-year Treasury term spread (T10Y2Y), AAA and BAA corporate yields (AAA, BAA), the derived BAA–AAA credit spread, the NBER recession share and flag (USREC), and industrial-production growth (INDPRO). We add three interpretable firm×macro interactions—$\text{debt ratio}\times\text{credit spread}$, $WC/TA\times\text{recession}$, and $\text{ROA}\times\text{unemployment}$—to test whether firm weakness becomes more diagnostic under tight credit or recession conditions.

The nested structure lets us answer "what information matters, and when?" by comparing each block against the raw baseline at each horizon under paired significance tests (Section 8).

### 4.5 Leakage-safe preprocessing

All scale-dependent transformations are encapsulated in a single stateful preprocessor, fitted on the train-core rows only and then applied unchanged to calibration, validation, and test. The four steps are:

1. **Median imputation.** Non-finite values (including the NaNs produced by Equation (11)) are replaced by the *training* median of each feature. Using the training median—not the pooled median—is what makes imputation leakage-safe.

2. **Signed-log transform.** To compress heavy tails while preserving the sign information that is essential for losses and negative equity, each continuous feature is mapped by

$$
\phi(x) = \operatorname{sign}(x)\,\ln\!\big(1 + |x|\big). \tag{16}
$$

Equation (16) is monotone, defined for all real $x$ (unlike $\ln x$), equals zero at zero, and behaves like $x$ near the origin and like $\pm\ln|x|$ in the tails. Binary indicator features (e.g., recession flag, negative-equity flag) are exempted.

3. **Train-only winsorisation.** Extreme values are clipped to the 1st and 99th percentiles *estimated on training data*:

$$
\tilde{x} = \min\!\big(\max(\phi(x),\, q_{0.01}),\, q_{0.99}\big), \qquad q_\alpha = \text{training quantile at level } \alpha. \tag{17}
$$

Because the clipping bounds come only from training, test outliers cannot leak into the transform.

4. **Standardisation.** Finally each feature is centred and scaled by training moments,

$$
z = \frac{\tilde{x} - \mu_{\text{train}}}{\sigma_{\text{train}}}, \tag{18}
$$

so that linear, kernel, and distance-based learners see comparable scales. Tree ensembles are invariant to Equations (16)–(18), but we apply the shared transform to *all* models so that every family competes on an identical, reproducible feature matrix.

### 4.6 Class-balanced resampling

With a positive rate below 4%, most learners collapse to the majority class. We adopt repeated random undersampling, which mirrors the balanced-sample tradition of the source benchmark while enabling variance estimation. For a given run $r$ we keep *all* $P$ positive training rows and draw $P$ negative rows without replacement:

$$
\mathcal{D}^{(r)}_{\text{train}} = \{\text{all positives}\} \;\cup\; \{\,P \text{ negatives sampled without replacement, seed } = s_0 + r\,\}. \tag{19}
$$

Each of the $R=10$ runs uses a different seed, so the model is trained on ten distinct balanced subsamples. Averaging over runs reduces the variance introduced by discarding negatives, and the run-to-run spread furnishes the bootstrap confidence intervals and paired significance tests of Section 8. Critically, undersampling is applied *only to the training fold*; calibration, validation, and test retain their natural, imbalanced distributions, so that calibration maps, thresholds, and reported metrics reflect the true operating base rate rather than an artificial 50/50 world.

We choose repeated undersampling over the popular synthetic-oversampling alternatives (e.g., SMOTE; Chawla, Bowyer, Hall, & Kegelmeyer, 2002) deliberately. Synthetic oversampling interpolates new positive points between existing failures, which on heavy-tailed accounting data can manufacture economically implausible firms in regions of feature space no real firm occupies, and which risks leaking information across the split boundary if applied before splitting. Undersampling makes no such synthetic assumption: every training row is a real firm-year. Its cost is discarded majority information, but that cost is recovered by *averaging over runs*. If the per-run estimator has an irreducible variance component $\sigma^2_{\text{sub}}$ from the random negative draw, then averaging $R$ independent draws reduces that component to $\sigma^2_{\text{sub}}/R$ (up to the correlation induced by the shared positives), so ten runs materially stabilise the leaderboard while preserving an honest, synthetic-free training set. The same run-to-run variation, as noted, doubles as the resampling distribution for the paired inference of Section 8—a single design choice serving both estimation and inference.

### 4.7 The classical model zoo

We benchmark twenty model families spanning every major inductive-bias class, so that any performance difference can be attributed to inductive bias rather than to an idiosyncratic implementation. The families are:

- **Linear / generalised-linear:** logistic regression, elastic-net logistic, ridge classifier, SGD with log loss.
- **Margin-based:** linear SVM, RBF-kernel SVM.
- **Instance-based:** k-nearest-neighbours ($k=5$).
- **Probabilistic:** Gaussian naïve Bayes, linear discriminant analysis.
- **Single tree:** decision tree.
- **Bagging ensembles:** random forest, extra trees, bagging tree.
- **Boosting ensembles:** AdaBoost, gradient boosting, histogram gradient boosting (abbreviated Hist-GBM in later tables), XGBoost (Chen and Guestrin, 2016), LightGBM, CatBoost.
- **Neural:** multilayer perceptron.

Each is trained on every balanced subsample, at every horizon, for every feature block. The elastic-net logistic model, for instance, minimises the regularised negative log-likelihood

$$
\min_{\boldsymbol{\beta}} \; -\frac{1}{n}\sum_{i=1}^{n}\Big[y_i \log p_i + (1-y_i)\log(1-p_i)\Big] + \lambda\Big[(1-\alpha)\tfrac{1}{2}\|\boldsymbol{\beta}\|_2^2 + \alpha\|\boldsymbol{\beta}\|_1\Big], \tag{20}
$$

with $p_i$ from Equation (3); the $\ell_1$ term induces sparsity and the $\ell_2$ term handles the multicollinearity among the accounting ratios. The gradient-boosting families fit an additive model of shallow trees $F_M(\mathbf{x}) = \sum_{m=1}^{M} \nu\, f_m(\mathbf{x})$ by stagewise functional gradient descent on the logistic loss, where $\nu$ is the learning rate and each $f_m$ is fitted to the pseudo-residuals

$$
g_{im} = -\left.\frac{\partial \mathcal{L}(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)}\right|_{F = F_{m-1}}. \tag{21}
$$

This stagewise fitting of nonlinear interactions is precisely why gradient-boosted trees excel on heterogeneous tabular financial data, and it foreshadows their dominance in our results. All ensembles use $M=100$ estimators in the main run.

### 4.8 Probability calibration and threshold selection

Raw model scores—whether probabilities, margins, or decision-function values—are not directly comparable across families and are rarely well-calibrated under imbalance. We therefore map each model's calibration-split scores to honest probabilities and select an operating threshold on validation.

**Calibration.** We prefer isotonic regression, which fits the monotone non-decreasing step function $g$ minimising squared error,

$$
\hat{g} = \arg\min_{g \,\uparrow} \sum_{i}\big(g(s_i) - y_i\big)^2, \tag{22}
$$

on the calibration split only. Isotonic is flexible and shape-preserving but overfits when a model emits few distinct scores (e.g., a single decision tree whose leaves collapse to a handful of values). When fewer than ten distinct scores or fewer than five positives are available, we fall back to Platt scaling, a two-parameter logistic map

$$
p = \sigma(a\, s + b) = \frac{1}{1 + \exp(-(a s + b))}, \tag{23}
$$

fitted by maximum likelihood, which calibrates even coarse scores into honest probabilities. A min–max passthrough is retained only as a last resort when a class is absent from the calibration window. In the main run, 90% of configurations used isotonic and 10% Platt, with *zero* min–max fallbacks—evidence that calibration is well-behaved. Probabilities are clipped to $[10^{-6}, 1-10^{-6}]$ to keep log-loss finite.

**Threshold.** Because missing a failure is far costlier than a false alarm, we select the decision threshold that maximises the $F_2$ score on validation, which weights recall four times as heavily as precision:

$$
F_\beta = (1 + \beta^2)\,\frac{\text{precision}\cdot\text{recall}}{\beta^2\,\text{precision} + \text{recall}}, \qquad \beta = 2. \tag{24}
$$

We search a grid of validation-score quantiles rather than every unique value, which keeps threshold selection stable across the ten runs, and we reuse the chosen threshold unchanged on test. This is the operating point a recall-oriented early-warning desk would actually deploy.

### 4.9 Discrete-time survival reformulation

To test whether time-to-event structure helps, we recast the problem in the discrete-time hazard framework of Shumway (2001). Rather than predict a within-horizon binary directly, we model the *one-period hazard*—the conditional probability that a firm fails in period $T+j$ given survival through $T+j-1$ and features observed at the origin $T$:

$$
h_j(\mathbf{x}_T) = P\big(\text{fail at } T+j \,\big|\, \text{survived through } T+j-1,\ \mathbf{x}_T\big). \tag{25}
$$

Operationally, each firm-year origin is expanded into a set of **person-period rows** (Allison, 1982), one per future period $j = 1,\dots,H$ up to the maximum horizon, with a hazard target that is one only in the period of failure; the learner's inputs are the origin features augmented with the elapsed-time index $j$ (its square, logarithm, and step dummies) and a centred calendar-year covariate for the period being predicted — all known at origin time. A flexible learner (we benchmark five: logistic regression, elastic-net logistic, random forest, gradient boosting, and histogram gradient boosting) estimates $h_j$ from the origin features augmented with the elapsed-time index $j$. The horizon-$h$ cumulative bankruptcy risk is then obtained by compounding the complementary survival probabilities:

$$
R_h(\mathbf{x}_T) = 1 - \prod_{j=1}^{h}\big(1 - h_j(\mathbf{x}_T)\big). \tag{26}
$$

Equation (26) is the discrete-time analogue of $1 - S(h)$, where $S(h) = \prod_{j\le h}(1-h_j)$ is the survival function; it says a firm has failed by horizon $h$ unless it survived every intermediate period. The cumulative risk $R_h$ is evaluated against the *same* leakage-safe `within_horizon` labels used by the binary benchmark, so the survival system is directly comparable to the classifiers. The pipeline is conservatively leakage-safe throughout: preprocessing is fitted on train-core hazard rows, hazard calibration on calibration hazard rows, horizon-specific cumulative-risk calibration on calibration origin rows, thresholds on validation origin rows, and test is evaluated once.

**Two person-period designs.** How the person-period rows are assigned to chronological splits turns out to matter a great deal, and we implement and compare two designs. The **period-split** design — our first implementation, and the natural reading of Shumway's pooled multiperiod logit — fits a single hazard model whose person-period rows are split by their *period* year (train on periods 1999–2009). This is internally leakage-safe, but it is *asymmetric* against the binary benchmark in two ways: the hazard model's training rows extend to origins as recent as 2008 at every horizon, whereas the binary model at horizon $h$ trains only on origins up to $2009-h$; and at long horizons the calibration and validation *origin* windows reach back into the hazard model's training origins, so model selection is partly in-sample. The **matched-origin** design removes both asymmetries: for each horizon $h$ it fits one hazard model whose person-period rows are generated from *exactly* the binary task's origin rows and inherit the origin's basis-year split, so the survival and binary systems train, calibrate, select, and test on identical origins and identical evaluation rows. Under the matched design the person-period risk sets are also censored at each alive firm's final panel year, consistent with the censoring-aware labels of Section 4.3. Any survival-versus-binary difference that survives the matched design is attributable to the time-to-event *reformulation* itself, not to a data-window advantage — and Section 7.4 shows the distinction is decisive.

### 4.10 Deep sequence models

The classical benchmark flattens each firm's history into static (possibly trend-augmented) features. The deep benchmark instead feeds the *raw multi-year time series* directly into sequence models, letting the network learn temporal structure rather than relying on hand-crafted trends. For each firm-year $(i, T)$ we build a right-aligned window of the raw features over the consecutive years $T-L+1,\dots,T$ with look-back $L=5$: the current year always occupies the last timestep, missing older years are zero-padded at the front, and a boolean mask flags the valid timesteps. Requiring *consecutive* years mirrors the historical-window definition of the source benchmark's time-series task.

We evaluate three architectures. The **LSTM** (Hochreiter & Schmidhuber, 1997) and **GRU** (Cho et al., 2014) are gated recurrent encoders followed by a linear risk head. A GRU, for instance, updates its hidden state $\mathbf{h}_t$ from the input $\mathbf{x}_t$ via

$$
\mathbf{z}_t = \sigma(W_z \mathbf{x}_t + U_z \mathbf{h}_{t-1}), \quad \mathbf{r}_t = \sigma(W_r \mathbf{x}_t + U_r \mathbf{h}_{t-1}), \quad \tilde{\mathbf{h}}_t = \tanh\!\big(W_h \mathbf{x}_t + U_h(\mathbf{r}_t \odot \mathbf{h}_{t-1})\big), \tag{27}
$$

$$
\mathbf{h}_t = (1 - \mathbf{z}_t)\odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t, \tag{28}
$$

where $\mathbf{z}_t$ is the update gate, $\mathbf{r}_t$ the reset gate, $\odot$ elementwise multiplication, and $\sigma$ the logistic function; the update gate lets the network carry or overwrite memory across years, and the final hidden state $\mathbf{h}_L$ feeds a dropout-regularised linear layer producing the bankruptcy logit. The **iTransformer** (Liu et al., ICLR 2024) inverts the usual self-attention layout (Vaswani et al., 2017), treating each *variable's* full time series as a token and applying self-attention across variables rather than across time, which is designed for long multivariate horizons. All three are trained with the identical leakage-safe split, undersampling, calibration, threshold, and metric code as the classical benchmark, so the comparison is exact.

### 4.11 Selective ensembles

Rather than blindly averaging all twenty models, we build a *selective* ensemble layer that chooses high-performing but diverse base models using validation information only. Let $\text{AP}^{\text{val}}_m$ be model $m$'s validation precision-recall area (average precision) and let $\pi$ be the validation prevalence. We greedily add models in descending $\text{AP}^{\text{val}}$, admitting a candidate only if its absolute prediction correlation with every already-selected model is below a threshold $\tau = 0.98$ (or until a minimum count is reached), capping the set at seven models. Selected models receive weights proportional to their lift over the no-skill base rate:

$$
w_m = \frac{\max(\text{AP}^{\text{val}}_m - \pi,\ \epsilon)}{\sum_{k \in \mathcal{S}} \max(\text{AP}^{\text{val}}_k - \pi,\ \epsilon)}, \qquad \epsilon = 10^{-6}. \tag{29}
$$

A model that barely beats the base rate receives negligible weight; strong rankers dominate. We construct four ensembles:

1. **Weighted soft voting:** $\hat{s} = \sum_{m\in\mathcal{S}} w_m\, s_m$, the weighted average of selected calibrated scores.
2. **Rank averaging:** the mean of percentile ranks $\hat{s} = \frac{1}{|\mathcal{S}|}\sum_{m} \text{rank}(s_m)$, which is invariant to calibration scale and useful when top-K capture matters more than absolute probability levels. Exactly tied base scores (common after isotonic calibration, which is piecewise-constant) receive distinct ranks by array order rather than shared mid-ranks — an arbitrary but seed-stable convention.
3. **All-model soft voting:** the unweighted mean of all twenty models, a robustness baseline.
4. **Stacking logistic:** a logistic meta-model $\hat{s} = \sigma(\boldsymbol{\gamma}^\top \mathbf{s} + \gamma_0)$ whose coefficients $\boldsymbol{\gamma}$ are fitted on the *calibration* split's base-model scores and applied to validation and test, so test never influences the meta-model.

Ensemble membership, weights, stacking coefficients, and thresholds are all fitted without test data, preserving the integrity of the final evaluation.

---

## 5. Experimental Design

The full factorial design crosses five prediction horizons ($h \in \{1,2,3,4,5\}$), five nested feature blocks (raw, raw+ratios, +temporal, +industry, +macro), twenty classical models, four ensembles, five survival learners, and three deep architectures, each replicated over ten class-balanced undersampling runs with $M=100$ estimators for the tree ensembles, so cross-family paired tests pair on ten common seeds throughout. The random seed is fixed at 42 and incremented per run for reproducibility; the false-negative cost is set to 10 (Section 6). The main benchmark thus produces 5,000 classical model rows (20 models × 5 blocks × 5 horizons × 10 runs), and a quality-gate file verifies that every expected row is present, that runs per configuration are balanced, that no validation or test PR-AUC is NaN, and that the reconstructed bankrupt counts match the published Table 1. A clean run reports `all_model_rows_complete = true`, equal min/max runs per configuration, zero NaN metrics, and the calibration-curve and SHAP artefacts present—gates that make the benchmark auditable and re-runnable.

Model selection is strictly hierarchical and validation-driven. Within each horizon we select the single best classical model-and-block by validation PR-AUC, the best ensemble by validation PR-AUC, the best survival learner by validation PR-AUC, and the best deep model, and only *then* read their test metrics. This "select on validation, report on test" discipline is what prevents the multiple-comparisons inflation that silently contaminates benchmarks which pick the winner on the test set itself.

Explainability is provided by SHAP (Shapley additive explanations; Lundberg and Lee, 2017) computed post hoc for the best tree-compatible model, decomposing each prediction into additive feature contributions $\hat{f}(\mathbf{x}) = \phi_0 + \sum_j \phi_j$ where $\phi_j$ is the Shapley value of feature $j$; we report the global mean absolute SHAP by feature and a set of high-risk local case explanations.

---

## 6. Evaluation Metrics

Under extreme imbalance, no single number suffices. We report a suite chosen to answer distinct business questions.

**Ranking quality — ROC-AUC.** The area under the receiver-operating curve equals the probability that a randomly chosen failure is scored above a randomly chosen survivor,

$$
\text{ROC-AUC} = P\big(\hat{s}_{\text{pos}} > \hat{s}_{\text{neg}}\big), \tag{30}
$$

and is threshold-independent. It is our primary ranking metric but, being dominated by the abundant negatives, is optimistic under imbalance; we therefore never rely on it alone.

**Imbalance-aware ranking — PR-AUC and lift.** The precision-recall area (average precision) summarises the precision-recall trade-off and is far more sensitive to performance on the rare positives (Davis & Goadrich, 2006; Saito & Rehmsmeier, 2015):

$$
\text{AP} = \sum_k \big(R_k - R_{k-1}\big)\, P_k, \tag{31}
$$

where $P_k$ and $R_k$ are precision and recall at the $k$-th threshold. Because the no-skill AP equals the prevalence $\pi$, we report the prevalence-normalised **lift** $\text{AP}/\pi$, which measures how many times better than random the model ranks and is comparable across horizons despite their differing base rates.

**Operational capture — top-K recall and lift.** The business question "if analysts review only the riskiest K% of firms, what share of failures do they catch?" is answered by top-K recall, and its ratio to $K$ gives the capture lift (probability ties at the $K$ boundary — frequent under piecewise-constant isotonic calibration — are broken by array order, an arbitrary but reproducible convention):

$$
\text{recall@}K = \frac{\#\{\text{true failures in top } K\% \text{ by score}\}}{\#\{\text{true failures}\}}, \qquad \text{lift@}K = \frac{\text{recall@}K}{K}. \tag{32}
$$

We report $K \in \{1\%, 5\%, 10\%\}$.

**Calibration — Brier score and adaptive ECE.** For probabilities to be usable as risk scores, they must be calibrated. The Brier score is the mean squared error of the probability,

$$
\text{Brier} = \frac{1}{n}\sum_{i=1}^{n}\big(p_i - y_i\big)^2, \tag{33}
$$

and the expected calibration error measures the average gap between confidence and accuracy. Because risk scores concentrate near zero under low prevalence, equal-width probability bins are uninformative; we use *adaptive* (equal-mass) binning, sorting by predicted probability and splitting into $B$ bins of equal count:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{n}\,\big|\,\bar{p}_b - \bar{y}_b\,\big|, \tag{34}
$$

where $\bar{p}_b$ and $\bar{y}_b$ are the mean predicted probability and mean outcome in bin $b$ and $n_b$ its count. Equal-mass binning is the standard adaptive-ECE formulation and gives a faithful reliability estimate in the low-probability regime.

**Cost sensitivity.** Finally, because a missed failure is far costlier than a false alarm, we report a cost-weighted loss that prices false negatives at $c = 10$ times a false positive:

$$
\text{Cost} = c \cdot \text{FN} + \text{FP}, \qquad c = 10. \tag{35}
$$

This aligns the reported metric with the asymmetric economics of credit risk and complements the recall-oriented $F_2$ threshold of Equation (24).

---

## 7. Results

### 7.1 Horizon decay is real and monotonic

The first and most robust finding is that predictive skill decays steeply, and essentially monotonically, with the forecast horizon. Table 4 reports, for each horizon, the validation-selected best classical model and its held-out test ROC-AUC with a 95% confidence interval across the ten undersampling runs. The best classical ROC-AUC falls from **0.823 at one year** (CatBoost on the ratio block) to **0.711 at five years** (CatBoost on the temporal-industry block)—a decline of eleven ROC points. Critically, this is not an artefact of the rising base rate: the prevalence-normalised precision-recall lift ($\text{AP}/\pi$) falls strictly monotonically with horizon, from roughly 5.1× at $h=1$ to 2.2× at $h=5$, confirming a genuine decay in information content rather than a change in the denominator. One honest qualification belongs here rather than in a footnote: the selected systems' ROC-AUC flattens into a plateau at three and four years (0.716 vs 0.719, a 0.003 gap inside the run-level intervals), because validation PR-AUC near-ties of 0.0003–0.0005 at those horizons make the identity of the "winner" unstable even though the level of achievable skill is stable. Under the censoring-aware labels of Section 8.5 the selected-system ROC sequence is strictly monotone (0.826 to 0.752), so the decay itself is not in doubt; what the plateau illustrates is selection noise, not information recovery. Failure is simply harder to foresee five years out than one year out—and by a large, statistically clean margin.

The economic interpretation of H1 is worth drawing out. A firm one year from bankruptcy is, in most cases, already visibly distressed: its liquidity is impaired, its leverage elevated, its market value depressed, and these conditions are legible in the current-year accounts. A firm five years from bankruptcy, by contrast, is often still operationally ordinary; the causal chain that will end in failure has barely begun, and the accounting statements reflect a going concern whose future deterioration is not yet written into its current ratios. The monotone decay of both ROC-AUC and prevalence-normalised lift is the quantitative signature of this widening gap between present observables and future outcomes. That the *lift* decays in lockstep with ROC-AUC is the decisive control: had only ROC-AUC fallen while lift held constant, we could have attributed the pattern to the mechanically rising base rate; the joint decay rules that explanation out and confirms genuine information loss.

**Table 4. Validation-selected best systems by horizon (held-out test ROC-AUC, 95% CI). The survival column shows the legacy period-split system; Section 7.4 presents the protocol-fair comparison that supersedes it.**

| $h$ | Best classical | Block | Classical ROC | Ensemble ROC | Deep (GRU) ROC | Survival ROC | Survival − classical |
|-----|----------------|-------|---------------|--------------|----------------|--------------|----------------------|
| 1 | CatBoost | ratios | 0.823 [0.813, 0.832] | 0.828 | 0.665 [0.596, 0.734] | 0.811 | −0.012 |
| 2 | CatBoost | raw | 0.804 [0.798, 0.810] | 0.761 | 0.655 [0.606, 0.704] | 0.804 | +0.000 |
| 3 | Gradient boosting | temp-industry | 0.716 [0.705, 0.728] | 0.734 | 0.637 [0.600, 0.674] | 0.787 | +0.071 |
| 4 | Gradient boosting | temp-industry | 0.719 [0.712, 0.726] | 0.745 | 0.622 [0.587, 0.656] | 0.780 | +0.061 |
| 5 | CatBoost | temp-industry | 0.711 [0.705, 0.717] | 0.724 | 0.619 [0.589, 0.649] | 0.763 | +0.052 |

### 7.2 Model complexity does not buy performance

A note on how to read Tables 4 and 5 together, since they answer different questions and their headline cells differ by construction. Table 4 reports, for each horizon, the *single* best model-and-block chosen by validation PR-AUC (at one year, CatBoost on the ratio block, test ROC 0.823). Table 5 reports, for *each* model separately, that model's validation-selected best feature block at every horizon (so Random Forest shows 0.830 at one year), with the final column averaging across horizons. Both obey the same "select on validation, report on test" discipline; the reason Random Forest's one-year test ROC (0.830) exceeds the Table 4 winner's (0.823) is precisely that selection is made on validation PR-AUC, not on test ROC—so the model with the highest test ROC at a horizon need not be the validation-chosen winner. The two tables are therefore consistent, not contradictory.

The full single-model leaderboard (Table 5) is dominated by *bagging and boosting trees*. Random forest leads with a mean ROC-AUC of 0.771, followed by extra trees (0.765), CatBoost (0.764), bagging tree (0.759), histogram gradient boosting and LightGBM (both 0.756). The linear and probabilistic learners cluster in the low 0.71–0.72 range, k-nearest-neighbours trails at 0.690, and a single decision tree is worst at 0.596—confirming that the gain comes from *ensembling* trees, not from tree structure per se. The RBF-SVM (0.743) is the strongest non-tree learner, but no linear or kernel model reaches the tree-ensemble frontier. As an even simpler reference point, the canonical 1968 Altman Z-score used directly as a risk score—with no training whatsoever—achieves a held-out test ROC-AUC of only 0.686 at one year, falling to 0.610 at five (Appendix F). The best machine-learning model therefore improves on the classic rule by roughly fourteen ROC points at one year, a concrete measure of what half a century of methodological progress buys on this panel.

**Table 5. Full classical single-model leaderboard (mean test ROC-AUC across horizons; abbreviated).**

| Model | h1 | h2 | h3 | h4 | h5 | Mean |
|-------|----|----|----|----|----|------|
| Random forest | 0.830 | 0.801 | 0.764 | 0.744 | 0.716 | **0.771** |
| Extra trees | 0.821 | 0.799 | 0.752 | 0.735 | 0.721 | 0.765 |
| CatBoost | 0.823 | 0.804 | 0.757 | 0.725 | 0.711 | 0.764 |
| Bagging tree | 0.814 | 0.786 | 0.754 | 0.729 | 0.713 | 0.759 |
| Hist-GBM | 0.807 | 0.778 | 0.753 | 0.739 | 0.705 | 0.756 |
| LightGBM | 0.810 | 0.779 | 0.748 | 0.739 | 0.704 | 0.756 |
| XGBoost | 0.804 | 0.750 | 0.737 | 0.731 | 0.695 | 0.744 |
| RBF-SVM | 0.782 | 0.766 | 0.738 | 0.717 | 0.713 | 0.743 |
| Gradient boosting | 0.785 | 0.747 | 0.716 | 0.719 | 0.709 | 0.735 |
| Logistic regression | 0.736 | 0.738 | 0.687 | 0.697 | 0.696 | 0.711 |
| k-NN (k=5) | 0.759 | 0.715 | 0.681 | 0.647 | 0.650 | 0.690 |
| Decision tree | 0.616 | 0.613 | 0.589 | 0.580 | 0.579 | 0.596 |

The deep sequence models (Table 6) tell a stark story: the best of them, the GRU, achieves a mean ROC-AUC of just 0.640, the LSTM 0.620, and the iTransformer only 0.537—barely above random at long horizons. That the GRU edges out the LSTM here is consistent with its simpler gating: a GRU has two gates and one recurrent state (Equations (27)–(28)), while an LSTM adds a third gate and a separate cell state, roughly a third more recurrent parameters for the same hidden size. With five-year sequences and a training set of only a few hundred positive firms after undersampling, that extra capacity has little genuine temporal structure to fit and mostly adds variance, so the more parsimonious GRU generalises slightly better. At *every* horizon the deep models lose to the classical benchmark with separated 95% confidence intervals (in Table 4, the classical and deep-GRU intervals are disjoint at all five horizons), and the paired classical-versus-deep differences survive FDR control at every horizon (BH $q \le 0.006$), so H2 clears the paper's own robustness bar in full. The modern attention model is the weakest of all, which is the expected consequence of its design regime: iTransformer was built for long, dense, multivariate horizons, whereas our task has a short five-year look-back and desperately sparse positive events. We report this under-performance honestly rather than tuning it away; on this data, recurrent memory and attention over multi-year histories do not beat gradient-boosted trees on hand-crafted tabular features.

**Table 6. Deep sequence model leaderboard (mean test ROC-AUC).**

| Model | h1 | h2 | h3 | h4 | h5 | Mean |
|-------|----|----|----|----|----|------|
| GRU | 0.665 | 0.655 | 0.637 | 0.622 | 0.619 | 0.640 |
| LSTM | 0.646 | 0.625 | 0.618 | 0.604 | 0.605 | 0.620 |
| iTransformer | 0.566 | 0.541 | 0.524 | 0.531 | 0.524 | 0.537 |

### 7.3 Selective ensembles: competitive but not a free lunch

The four ensembles (Table 7) match the best single model but do not beat it. Stacking-logistic leads the ensembles with a mean ROC-AUC of 0.768 and weighted soft voting reaches 0.764 — both now slightly *below* the best single family (random forest, 0.771). At one year, the paired test of the best ensemble against the best single model is *inconclusive*, so no ensemble advantage can be claimed there either. The ensembles' residual value is smoothness: the all-20 soft-voting baseline is volatile across horizons (0.821 at h1 but only 0.739 at h2), whereas the *selective* ensembles, by dropping correlated members and weighting the survivors by their validation lift (Equation (29)), deliver a steadier horizon profile. Rank averaging remains attractive when top-K capture matters, being invariant to calibration scale — though its rank outputs are not probabilities and must never be read as such.

**Table 7. Ensemble leaderboard (mean test ROC-AUC).**

| Ensemble | h1 | h2 | h3 | h4 | h5 | Mean |
|----------|----|----|----|----|----|------|
| Stacking-logistic | 0.829 | 0.767 | 0.764 | 0.748 | 0.733 | 0.768 |
| Weighted soft voting | 0.828 | 0.761 | 0.763 | 0.745 | 0.724 | 0.764 |
| All-20 soft voting | 0.821 | 0.739 | 0.744 | 0.748 | 0.741 | 0.759 |
| Rank averaging | 0.807 | 0.777 | 0.734 | 0.741 | 0.723 | 0.757 |

### 7.4 Survival framing: a fair comparison changes the story

The discrete-time survival benchmark is where the measurement discipline of this paper earns its keep twice over — first against the literature, and then against our own initial design. The *period-split* implementation of Section 4.9 (Table 8; the survival column of Table 4) appears to exhibit a dramatic crossover: the survival system trails the binary classifier by 1.2 ROC points at one year, then overtakes it by +5.2 to +7.1 points at three to five years, with the random-forest hazard reaching a mean ROC-AUC of 0.794. Taken at face value this is a striking vindication of Shumway's (2001) duration view.

**Table 8. Survival (discrete-time hazard) leaderboard under the legacy period-split design (mean test ROC-AUC).**

| Survival model | h1 | h2 | h3 | h4 | h5 | Mean |
|----------------|----|----|----|----|----|------|
| Random forest hazard | 0.819 | 0.811 | 0.798 | 0.780 | 0.763 | **0.794** |
| Hist-GBM hazard | 0.812 | 0.808 | 0.792 | 0.776 | 0.761 | 0.790 |
| Gradient boosting hazard | 0.811 | 0.804 | 0.787 | 0.773 | 0.754 | 0.786 |
| Elastic-net logistic hazard | 0.763 | 0.756 | 0.744 | 0.731 | 0.718 | 0.742 |
| Logistic regression hazard | 0.763 | 0.755 | 0.744 | 0.729 | 0.717 | 0.741 |

Auditing our own protocol, however, revealed that most of that crossover is an artefact of three asymmetries, each favouring one side at a different point of the horizon axis. First, the period-split hazard model trains on origins up to 2008 at every horizon, whereas the binary model at $h=5$ trains on origins only up to 2004; part of the long-horizon "survival advantage" is simply four extra years of training data. Second, at long horizons the validation origins used to select the survival system overlap its own training origins, biasing selection optimistically. Third, the comparison's *binary* side is fragile exactly where the survival side looks strongest: the naive mid-horizon binary winners are chosen on validation ties of a few ten-thousandths (Section 7.1), so at $h=3$ the hazard system is measured against a comparator that validation noise happened to pick badly, and a large share of the +7.1-point gap there reflects the comparator's instability rather than the hazard model's strength. None of these is a bug in the ordinary sense — each follows from a defensible reading of the pooled-logit tradition — but together they mean the period-split comparison does not isolate the time-to-event *reformulation*.

The matched-origin design of Section 4.9 removes all three asymmetries at once: one hazard model per horizon, trained, calibrated, selected, and tested on exactly the binary task's origin splits, under censoring-aware labels (Section 4.3), against the censoring-aware binary benchmark on identical test rows, paired by undersampling seed. Table 9 reports the outcome.

**Table 9. Protocol-fair survival vs binary comparison (matched origins, censoring-aware labels, identical test rows; paired per-run $\Delta$ROC with 95% CI over ten runs).**

| $h$ | Survival (validation-selected) | Survival ROC | Binary (validation-selected) | Binary ROC | Paired $\Delta$ [95% CI] |
|-----|-------------------------------|--------------|------------------------------|------------|--------------------------|
| 1 | GB hazard (temporal) | 0.828 | CatBoost (macro) | 0.826 | +0.003 [−0.010, +0.016] |
| 2 | GB hazard (macro) | 0.813 | CatBoost (temporal) | 0.811 | +0.002 [−0.008, +0.012] |
| 3 | GB hazard (macro) | 0.786 | Gradient boosting (macro) | 0.789 | −0.003 [−0.015, +0.010] |
| 4 | GB hazard (macro) | 0.780 | Gradient boosting (macro) | 0.788 | −0.008 [−0.020, +0.004] |
| 5 | GB hazard (macro) | 0.766 | Gradient boosting (temporal) | 0.752 | +0.014 [+0.004, +0.024] |

The fair verdict is far more temperate and, we argue, far more credible. Across one to four years the survival and binary systems are statistically indistinguishable — every paired interval covers zero — so the dramatic mid-horizon gaps of the period-split comparison were protocol, not economics. What survives is a small, statistically supported advantage at the five-year end (+1.4 ROC points, CI [+0.4, +2.4]), precisely the horizon where pooling five conditional one-period problems into a single within-horizon event costs the binary formulation most. H4 is therefore confirmed only in this narrow form: time-to-event structure never hurts, and it helps detectably at the longest horizon studied. We regard the decomposition of the legacy gap — how much of an apparent methodological "win" survives a strictly symmetric benchmark — as one of the paper's more useful contributions, precisely because both versions were produced by the same author on the same data with the same code discipline.

The practical reading for a risk desk is correspondingly simple: the hazard formulation remains attractive as the *default* engine for multi-year risk, not because it ranks better — through four years it does not — but because it supplies the full, internally coherent term structure $R_1,\dots,R_5$ of Equation (26) from one model, costs nothing in accuracy anywhere, and adds a detectable edge at the far end of the curve.

### 7.5 Calibration and operational capture

The winning models are well-calibrated and operationally useful. At one year the best boosting models achieve a Brier score of ~0.009 and an adaptive ECE of ~0.002—both tiny, indicating that predicted probabilities can be used directly as risk scores rather than mere rankings. On the capture side, for the macro-block CatBoost that Section 7.6 explains, reviewing only the riskiest 5% of firms recovers roughly 28% of all one-year failures (a 5.6× lift over random), and the top-1% bucket concentrates failures at an 8.9× lift; extending review to the top 10% captures ~44% of failures. The validation-selected best classical system per horizon (Table 10) is stronger still at one year—capturing 33% of failures in the top 5% (a 6.6× lift) and 49% in the top 10%—and its capture degrades gracefully but monotonically with horizon, in line with the ROC decay of Section 7.1. For a risk desk with finite analyst capacity, these lifts translate directly into caught failures per unit of review effort.

**Table 10. Operating characteristics of the validation-selected best classical system by horizon (held-out test 2015–2018). Recall@K = share of true failures captured in the riskiest K% by score; lift@K = recall@K / K; Brier and ECE are calibration errors (lower is better).**

| $h$ | Model (block) | rec@1% | lift@1% | rec@5% | lift@5% | rec@10% | lift@10% | PR-AUC | Brier | ECE |
|-----|---------------|--------|---------|--------|---------|---------|----------|--------|-------|-----|
| 1 | CatBoost (raw_ratios) | 0.091 | 9.11 | 0.330 | 6.59 | 0.492 | 4.92 | 0.045 | 0.009 | 0.002 |
| 2 | CatBoost (raw) | 0.063 | 6.24 | 0.236 | 4.72 | 0.403 | 4.03 | 0.063 | 0.017 | 0.003 |
| 3 | Gradient boosting (temp-industry) | 0.052 | 5.19 | 0.193 | 3.86 | 0.306 | 3.06 | 0.065 | 0.024 | 0.009 |
| 4 | Gradient boosting (temp-industry) | 0.046 | 4.62 | 0.184 | 3.68 | 0.304 | 3.03 | 0.079 | 0.031 | 0.013 |
| 5 | CatBoost (temp-industry) | 0.039 | 3.87 | 0.151 | 3.02 | 0.269 | 2.69 | 0.084 | 0.037 | 0.015 |

The table makes the operational cost of horizon decay concrete: the same top-5% analyst budget that catches a third of failures one year out catches only 15% five years out, and the capture lift falls to less than half, from 6.6× to 3.0×. Calibration remains good throughout (Brier and ECE stay small), so the probabilities are usable as risk scores at every horizon even as their discriminative power fades.

It is worth dwelling on why calibration quality is as important as ranking quality for the operational use case. Two models can share an identical ROC-AUC yet differ sharply in the usability of their scores: one may output probabilities that track the true failure frequency (so that firms assigned a 3% risk fail about 3% of the time), while the other outputs a distorted score that ranks correctly but whose numerical value is meaningless. Only the former can be summed into an expected-loss figure, thresholded at a cost-justified operating point, or aggregated across a portfolio. Our pipeline's insistence on a dedicated, leakage-safe calibration window (Section 4.8) is what secures the near-perfect reliability we observe (ECE ~0.002 at one year); a model calibrated on the same data it was trained on, or on data contaminated by the test window, would report optimistic reliability that evaporates in deployment. Strong ranking, honest calibration, and high top-K capture together turn the one-year gradient-boosting system into something more than a good classifier: a deployable risk instrument.

### 7.6 What the model looks at

Global SHAP importances for the one-year CatBoost fitted on the full-information (macro) block — the variant that sees every feature family, explained so the macro-attribution contrast below can be drawn — place the macro credit-quality yields first—the AAA and BAA corporate-bond yields dominate—followed by market value ($X_8$), market-cap-to-liabilities ($MVE/TL$), the quick ratio, the industry-relative ROA ratio, and a cluster of year-indexed deterioration features: the one-year debt-ratio change, the three-year ROA trend, and asset growth. The picture is economically coherent: near-term default risk is priced by a combination of the *macro credit environment*, a firm's *market-based solvency cushion*, its *liquidity*, and its *profitability level and stability relative to peers*. That the macro yields rank so highly at $h=1$—the very horizon at which the macro block is robustly *worse* than raw levels in the ablation (Section 8)—illustrates an important subtlety: a feature can be locally influential in a fitted model yet fail to improve held-out ranking, because its information is partly redundant with firm-level signals and partly a fitted response to the crisis-era training distribution. This is a caution against reading global SHAP as a causal or a transportable importance ranking. SHAP decomposes a *particular fitted model's* behaviour on a *particular sample*; a feature that the model leans on heavily can nonetheless be a liability out of sample if its apparent importance was inflated by the training distribution. Reconciling "high SHAP" with "no robust ablation gain" for the macro block is not difficult once this is understood: it illustrates why local attribution and out-of-sample ablation must both be reported. One explains the model; the other validates the information.

The same block-versus-feature tension has a second, sharper instance. In the feature-block ablation (Table 11), the ratio block `raw_ratios` does not robustly beat the raw baseline at short horizons—the verdict is inconclusive at $h=1$ and favours the baseline at $h=2$. Yet market-cap-to-liabilities ($MVE/TL$), a constituent of that very block, is the fourth-ranked global SHAP driver in the macro-block one-year model, accounting for about 3.9% of total attribution. The two observations are reconciled exactly as above: block-level ablation asks whether adding the *whole* block improves held-out ranking beyond what the raw accounting levels already encode, and that answer can be "no" even when an individual engineered feature is locally influential, because the feature's signal is largely redundant with the raw variables the model already possesses. Ablation at the block granularity can thus mask the value of particular sub-features—an argument for reporting feature-level attribution and block-level ablation side by side, and against discarding an engineered feature merely because the block that contains it fails a robustness test.

### 7.7 Error structure and local case analysis

Beyond global importance, we inspect the highest-risk local cases—the firms the one-year model scores as most likely to fail—and decompose their individual SHAP contributions. The recurring signature of a high-risk case is a *conjunction* rather than any single red flag: depressed market value ($X_8$) and market-cap-to-liabilities ($MVE/TL$) signalling an eroded solvency cushion, a weak or negative quick ratio signalling a liquidity squeeze, and negative or declining ROA relative to industry peers signalling operating distress, often amplified by an adverse macro yield environment. No individual ratio crossing a threshold suffices; it is the coincidence of solvency, liquidity, and profitability weakness—precisely the multivariate insight that motivated Altman's move from Beaver's univariate ratios—that drives the top scores. This is reassuring for a supervisory use case, because it means the model's most confident alarms are economically legible and can be defended to a credit committee in the language of the underlying accounts.

The error structure is equally instructive. The residual *false negatives*—true failures the model ranks low—cluster among firms that failed abruptly with clean prior-year financials, consistent with fraud, sudden litigation, or an exogenous shock that no accounting-based system could foresee from lagged statements. The residual *false positives*—healthy firms the model flags—cluster among genuinely weak but ultimately surviving firms, many of which were recapitalised or acquired; these are arguably not model errors at all but correct assessments of elevated risk that did not, in the event, crystallise into bankruptcy. This asymmetry matters for the cost calculus of Equation (35): a false positive that flags a firm which is later rescued is far less costly than the loss-given-default of a missed failure, which is precisely why the $F_2$-weighted, recall-oriented operating point of Equation (24) is the economically correct choice.

---

## 8. Robustness and Statistical Inference

### 8.1 Inference protocol

Because each configuration is replicated over ten class-balanced runs paired by seed, we can conduct proper paired inference rather than relying on a single point estimate. For every headline, feature-block, and ensemble comparison we report the paired mean difference, a percentile bootstrap 95% confidence interval on the improvement (10,000 resamples, 2.5th/97.5th percentiles of the resampled mean), a paired $t$-test $p$-value, a sign-flip permutation $p$-value, and Cohen's $d_z$ effect size,

$$
d_z = \frac{\overline{\Delta}}{s_\Delta}, \qquad \Delta_r = m^{(r)}_{\text{candidate}} - m^{(r)}_{\text{baseline}}, \tag{36}
$$

where $\overline{\Delta}$ and $s_\Delta$ are the mean and standard deviation of the paired per-run differences. To control the false-discovery rate across the many comparisons, we report Benjamini–Hochberg $q$-values and declare a result robust only when the bootstrap CI excludes zero *and* the BH-adjusted $q<0.05$. This is deliberately conservative; it is the reason several nominally positive differences are reported as "inconclusive." (Note that because the benchmark stores run-level metric summaries rather than per-firm prediction vectors, these are paired-run tests, not DeLong ROC-curve tests—a limitation we state plainly in Section 10.)

### 8.2 Feature blocks: temporal trends help, and only late

The feature-block ablation (Table 11, each block versus the raw baseline) delivers the paper's most nuanced result — and it became more nuanced still when the temporal lags were made strictly year-indexed (Section 4.4). **At one to three years, no engineered block robustly beats raw accounting levels, and most are robustly worse.** At four and five years only the *full* information set clears the robustness bar against raw (+0.020 test ROC-AUC at $h{=}4$, $q=0.003$; +0.012 at $h{=}5$, $q=0.017$); the temporal and industry blocks end at a wash. The block-versus-raw totals, however, conceal the mechanism, which the incremental step tests recover. Relative to a ratio base, the temporal-deterioration step is *strongly and robustly positive* at long horizons (+0.027 at $h{=}4$, $q=0.004$; +0.030 at $h{=}5$, $q=0.0004$) — but the static-ratio step it sits on is comparably negative (−0.022 and −0.025), so the two cancel in the raw-baseline comparison; industry adjustment adds nothing anywhere; and the macro step contributes a further robust +0.020 at $h{=}4$ and +0.008 at $h{=}5$. The economic reading survives in sharpened form: current-year *levels* already contain what a short-horizon forecast needs; at four and five years the genuinely additive information is within-firm *deterioration dynamics* (measured against a ratio base) and *macro-credit context*, while static ratio recodings and peer-relative adjustment add nothing that the raw accounts and the other blocks do not already carry.

A methodological footnote belongs in the main text because it changed this table. In an earlier version of the pipeline the temporal lags were positional rather than year-indexed, so for the 7.9% of firms with reporting gaps a "year-over-year" change silently spanned up to nine years — and the temporal block appeared to beat raw outright at $h \ge 4$. Correcting the lags attenuated that advantage into the step-level pattern above: part of the apparent power of "deterioration features" was accidental multi-year windows created by panel gaps. We report the corrected result, and note the episode as a further instance of the paper's central theme — measurement detail moves conclusions.

**Table 11. Feature-block robustness versus raw baseline (test ROC-AUC; a verdict is "robust" only when the bootstrap 95% CI excludes zero *and* the BH-adjusted $q<0.05$, per Section 8.1; ✓ = candidate robustly better, ✗ = baseline robustly better, ~ = inconclusive).**

| Block | h1 | h2 | h3 | h4 | h5 |
|-------|----|----|----|----|----|
| raw_ratios | ~ | ✗ | ✗ | ✗ | ✗ |
| raw_ratios_temporal | ✗ | ✗ | ✗ | ~ | ~ |
| raw_ratios_temporal_industry | ✗ | ✗ | ✗ | ~ | ~ |
| full_macro | ✗ | ✗ | ✗ | ✓ | ✓ |

The practical lesson is a caution against feature-kitchen-sink engineering: adding ratios, industry adjustments, and macro variables *by default* does not improve out-of-sample ranking and can dilute it. The marginal value of engineered information is horizon-specific and composition-specific: deterioration dynamics and macro context earn their place only for multi-year warnings, and only together do they clear a conservative robustness bar.

### 8.3 Ensembles versus the all-model baseline

Comparing the selective ensembles with the all-20 soft-voting baseline confirms that *selection* matters more than *averaging*: choosing a diverse, high-AP subset and weighting it by Equation (29) yields a more stable horizon profile, but the mean-ROC advantage over the best single model is not statistically robust at short horizons. The honest summary is that ensembles are a variance-reduction and robustness device here, not a source of new signal.

### 8.4 Rank stability

Finally, the model-rank stability analysis across horizons and feature blocks shows that the tree-ensemble families (random forest, extra trees, CatBoost, and the gradient-boosting variants) occupy the top ranks with high consistency, while the linear, instance-based, and deep models are consistently mid-to-low. Tree ensembles do not win by luck at one horizon or one feature block; the pattern holds everywhere, pointing to a stable property of this tabular, imbalanced, heavy-tailed prediction problem.

This stability has a direct methodological payoff: it means a practitioner need not run the full twenty-model tournament in production. Having established, under conservative inference, that the tree-ensemble frontier is robust across horizons and information sets, one can deploy a single well-regularised gradient-boosting or random-forest learner with confidence that the exhaustive benchmark would not have found a materially better classical alternative. The value of the twenty-model comparison is thus *diagnostic*—it certifies the frontier—rather than *operational*; once certified, the frontier is narrow and cheap to serve. This is the opposite of the common practice of shipping ever-larger model zoos, and it follows directly from taking the stability evidence seriously rather than chasing the single best number on a single split.

### 8.5 Censoring-aware labels: stress-testing the survivor assumption

The naive labelling convention shared with the source benchmark asserts that a firm which disappears from the panel survived every subsequent horizon window — an assertion the data cannot support, since firms exit through acquisition, delisting, and coverage loss, states that are often anything but healthy. Section 4.3's censoring-aware regime deletes those unverifiable rows (never a positive), and we re-estimated the benchmark under it: the five representative classical families spanning the leaderboard (CatBoost, random forest, histogram and classical gradient boosting, logistic regression) across all five feature blocks, horizons, and the usual ten runs. Table 12 compares the validation-selected winners under the two regimes; because the aware test sets are strict subsets with higher prevalence, the comparison measures the *effect of the labelling protocol*, and lift is the cross-regime comparable metric.

**Table 12. Validation-selected best classical system under naive vs censoring-aware labels (held-out test).**

| $h$ | Naive ROC | Aware ROC | $\Delta$ROC | Naive AP-lift | Aware AP-lift | Rows removed |
|-----|-----------|-----------|-------------|----------------|----------------|---------------|
| 1 | 0.823 | 0.826 | +0.003 | 5.06× | 5.87× | 11% |
| 2 | 0.804 | 0.811 | +0.007 | 3.59× | 4.66× | 20% |
| 3 | 0.716 | 0.789 | +0.073 | 2.57× | 3.51× | 29% |
| 4 | 0.719 | 0.788 | +0.069 | 2.46× | 3.56× | 36% |
| 5 | 0.711 | 0.752 | +0.041 | 2.17× | 2.91× | 43% |

Three conclusions follow. First, and most importantly, *every headline finding survives*: tree-boosting families still win, horizon decay remains steep and clean, and the linear baseline still trails — so the paper's conclusions do not rest on the survivor assumption. Second, the naive convention systematically *understates* long-horizon skill: cleansing the negative class of assumed survivors raises the best five-year test ROC-AUC by 4.1 points and the five-year lift from 2.17× to 2.91×, with the gain growing exactly where the assumption bites hardest (43% of five-year rows are assumed, never observed, survivors). The very large mid-horizon deltas (+0.073 at $h{=}3$, +0.069 at $h{=}4$) partly reflect a second mechanism working in the same direction: the naive mid-horizon winners are chosen on razor-thin validation ties (Section 7.1), and cleaner labels stabilise that selection as well as cleaning the evaluation. Third, the horizon-decay narrative becomes cleaner, not weaker, under honest labels — a strictly monotone decay from 0.826 to 0.752, against 0.823 to 0.711 with a mid-horizon plateau under the naive convention. We therefore recommend that future work on this dataset report the aware regime alongside the conventional one; the two bracket the truth from below and above, and the bracket is widest precisely at the horizons the early-warning literature cares most about.

**Event-level split blocking.** A subtler property of within-horizon labelling deserves the same first-class scrutiny. At $h \ge 2$ a single bankruptcy generates positive rows whose basis years span $h$ consecutive calendar years, so one event can contribute positives to two adjacent splits: under the main protocol 28, 51, 74, and 107 events are positive in *both* validation and test at $h = 2, 3, 4, 5$ respectively (none at $h=1$). Because validation drives model, block, and threshold selection, selection could in principle "preview" part of the test outcome distribution through these shared events. To bound the effect we re-ran the censoring-aware benchmark under an *event-blocked* protocol that keeps each event's positive rows only in the split containing the event year, guaranteeing zero event sharing by construction (negatives are untouched). Table 12b decomposes the outcome by also scoring the aware regime's winning configuration, unchanged, on the blocked test sets — a comparison in which no selection is involved at all.

**Table 12b. Event-blocked robustness (censoring-aware labels throughout; held-out test ROC-AUC).**

| $h$ | Shared events removed | Aware headline | Same configuration on blocked test | Blocked, re-selected | Selection residual |
|-----|------------------------|----------------|--------------------------------------|----------------------|---------------------|
| 1 | 0 | 0.826 | 0.826 | 0.826 | 0.000 |
| 2 | 28 | 0.811 | 0.805 | 0.805 | 0.000 |
| 3 | 51 | 0.789 | 0.764 | 0.764 | 0.000 |
| 4 | 74 | 0.788 | 0.742 | 0.668 | −0.074 |
| 5 | 107 | 0.752 | 0.685 | 0.699 | +0.013 |

The decomposition shows that the headline numbers are *not* materially inflated through the selection channel. The gap between the aware headline and the fixed-configuration blocked score (−0.0 to −6.7 points, growing with $h$) is a *composition* effect, not a contamination effect: blocking restricts test positives to events falling inside 2015–2018, which at long horizons mechanically removes the near-event, easy-to-rank positives from early test origins and leaves predominantly long-lead cases — a strictly harder and differently defined task. The selection residual — what re-selecting on clean validation adds or subtracts relative to the fixed configuration — is exactly zero at $h \le 3$ (blocked validation picks the same winners) and slightly *positive* at $h=5$; the one large negative residual, at $h=4$, is blocking-induced selection *variance* rather than evidence of contamination: the blocked validation window retains so few positives that the linear model was selected over CatBoost on a 0.0015 validation PR-AUC gap and then underperformed it by 7.4 points on test. The practical reading is symmetric and honest: event sharing across the validation–test boundary exists and should be disclosed, but on this panel its selection effect is negligible; blocking, conversely, is not a free fix — it redefines the long-horizon task and destabilises selection by thinning validation — so we report it as a bound rather than adopting it as the headline protocol.

### 8.6 Distribution-free miss-rate guarantees under regime shift

The $F_2$-optimal threshold of Equation (24) is an operating point, not a promise: on the held-out test years it misses 50–69% of failures depending on the horizon, and nothing in its construction bounds that number. For a supervisory use case one wants the converse — fix the tolerable miss rate first, and let the review burden follow. Split-conformal inference (Vovk, Gammerman, and Shafer, 2005), in the risk-control form of Angelopoulos, Bates, Fisch, Lei, and Schuster (2024; see also Shafer & Vovk, 2008), provides exactly this. Taking each failing firm's calibrated risk score on the validation window (2012–2014, disjoint from the 2010–2011 probability-calibration window) as a conformity score, the threshold $t_\alpha$ set at the $\lfloor\alpha(n{+}1)\rfloor$-th smallest of the $n$ positive-class scores guarantees, under exchangeability, that a new failing firm is missed with probability at most $\alpha$ — with no assumption on the model, the features, or the score distribution. Bankruptcy panels are not exchangeable across time, however, so the empirical question is how well the guarantee *transports* into the shifted 2015–2018 test regime. Table 13 answers it.

**Table 13. Conformal miss-rate control: target vs realized test miss rate (mean over ten runs, 95% CI) and implied review burden (share of firms flagged).**

| $h$ | $\alpha=5\%$ | $\alpha=10\%$ | $\alpha=20\%$ | $\alpha=30\%$ | Flagged at $\alpha=20\%$ | $F_2$ miss rate |
|-----|--------------|---------------|----------------|----------------|--------------------------|------------------|
| 1 | 5.9 [4.5, 7.2] | 11.6 [7.6, 15.5] | 22.8 [20.0, 25.5] | 31.8 [29.1, 34.5] | 26% | 69% |
| 2 | 5.1 [4.2, 6.0] | 11.0 [9.1, 12.9] | 18.4 [13.4, 23.4] | 30.7 [27.5, 33.9] | 35% | 64% |
| 3 | 10.5 [8.6, 12.4] | 17.1 [15.1, 19.1] | 31.3 [26.9, 35.8] | 40.5 [36.0, 45.0] | 38% | 65% |
| 4 | 6.2 [5.3, 7.2] | 10.9 [8.1, 13.7] | 24.2 [20.2, 28.3] | 37.3 [33.3, 41.3] | 46% | 60% |
| 5 | 5.0 [3.4, 6.6] | 9.1 [6.9, 11.4] | 22.9 [20.8, 24.9] | 34.3 [31.1, 37.5] | 47% | 50% |

The transport picture is honest rather than uniformly rosy, and the pattern is informative. At one, two, and five years — horizons where the selected system is stable — realized miss rates track their targets to within one to five percentage points, with mild, non-monotone year-to-year drift. At the mid horizons the exceedances grow (up to eleven points at $h{=}3$, $\alpha=20\%$), and they grow exactly where Section 7.1 located the selection instability: the guarantee is only as exchangeable as the score distribution of the model it wraps, and a winner chosen on a validation coin-flip carries a shakier score distribution into test. The censoring-aware regime makes the point from the other side — with cleaner labels and steadier winners, its mid-horizon guarantees transport to within one or two points ($h{=}4$, $\alpha=20\%$: realized 18.0%) while its one-year guarantee overshoots moderately instead. The price of a guarantee is stated in the same table: capping misses at 20% of failures requires reviewing roughly a quarter of all firms at one year and nearly half at five — far above the 5–10% budgets of Section 9.2, which is the honest quantification of how expensive *guaranteed* recall is relative to *expected* recall on this problem. Conformal methods have recently begun to appear in adjacent territory — consumer credit scoring and general finance applications — but to our knowledge this is their first application to corporate bankruptcy early warning, and the main value is exactly this explicit, distribution-free price list connecting tolerated miss rates to review capacity.

### 8.7 Frozen versus walk-forward deployment: pricing model staleness

The main benchmark freezes training at 2009 and judges the frozen model on 2015–2018 — a deliberately severe transportability test, but not how anyone would run the system. To price the difference we re-estimated the validation-selected winner per horizon under a walk-forward protocol: for each test basis year $Y$, train on basis years up to $Y-3$ and calibrate on $\{Y-2, Y-1\}$ — the same two-year calibration-gap structure as the frozen design, rolled forward — then evaluate on year $Y$ only, on identical rows and undersampling seeds as the frozen system. Table 14 reports the pooled comparison.

**Table 14. Frozen (train ≤ 2009) vs walk-forward re-trained deployment, pooled held-out test 2015–2018 (paired per-run $\Delta$ROC, 95% CI over ten runs).**

| $h$ | Frozen ROC | Walk-forward ROC | $\Delta$ [95% CI] |
|-----|------------|-------------------|--------------------|
| 1 | 0.823 | 0.831 | +0.008 [−0.004, +0.020] |
| 2 | 0.804 | 0.823 | +0.019 [+0.013, +0.025] |
| 3 | 0.716 | 0.785 | +0.069 [+0.059, +0.079] |
| 4 | 0.719 | 0.782 | +0.063 [+0.056, +0.070] |
| 5 | 0.711 | 0.757 | +0.046 [+0.039, +0.054] |

Two findings emerge, both economically legible. First, **staleness is horizon-dependent in exactly the direction the feature-block results predict**: at one year, where the signal lives in current-account *levels* whose meaning is stable, freezing the model for up to nine years costs less than one ROC point and the difference is not statistically distinguishable; at three to five years, where the signal lives in *trajectories* interacting with a changing macro-credit environment, freezing costs four-and-a-half to seven ROC points — up to a majority of the entire measured horizon decay. (Two qualifications are owed. The walk-forward system re-estimates the frozen design's validation-selected configuration per horizon rather than re-running model selection, so the gain is attributable to fresher training and calibration data, not different models. And because a basis-year-$Y$ forecast at horizon $h$ is issued at feature time $Y-h$, the refreshed windows at $h \ge 3$ use outcomes not yet observable at issue time — the exercise prices the value of freshness rather than simulating a strictly real-time desk.) Under annual re-training the skill term structure flattens from 0.823→0.711 to 0.831→0.757, so a substantial part of what Section 7.1 measures as "information decay" is, more precisely, *decay of a 2009-vintage model's information* — the five-year forecast is hard, but not as hard as the frozen design makes it look. Second, **the gap widens with distance from the training window** (at $h=5$: +2.4 points on the 2015 cohort, +5.1 on 2016, +5.2 on 2017, +6.3 on 2018; the same pattern holds at $h=3$ and $h=4$), which converts "models should be re-trained periodically" from folklore into a measured depreciation schedule: on this panel, a long-horizon early-warning model loses roughly one to two ROC points per year of staleness. The frozen headline numbers of Section 7 therefore stand as the honest lower bound they were designed to be, and Table 14 supplies the upper envelope a maintained system can expect, read with the freshness-not-real-time caveat above.

---

## 9. Discussion and Managerial Implications

### 9.1 A horizon-contingent model-selection policy

The results imply a concrete, horizon-contingent policy for a bank, auditor, or regulator operating a firm-level early-warning desk. For **near-term (1–2 year) warnings**, deploy a validation-selected gradient-boosted or bagged-tree classifier on current-year raw accounting variables (optionally augmented with ratios): it is accurate (ROC ~0.80–0.83), well-calibrated (Brier 0.009 at one year, 0.017 at two), cheap to train, and directly interpretable via SHAP. Do not reach for deep sequence models or elaborate feature engineering; on this data they add cost without adding skill. For **multi-year risk**, adopt the discrete-time hazard formulation as the default term-structure engine: under the protocol-fair comparison of Section 7.4 it costs nothing anywhere (statistical ties through four years), supplies the full cumulative-risk curve $R_1,\dots,R_5$ of Equation (26) from a single model, and adds a small, statistically supported edge of about +1.4 ROC points at five years. We deliberately no longer describe this as a "crossover": the fair-protocol advantage is real but confined to the far end of the curve, and the recommendation rests primarily on the hazard model's architectural convenience — one model, coherent term structure, monotone cumulative risk — with the five-year edge as a bonus.

### 9.2 The economics of the operating point: expected-cost curves over review capacity

Because analyst capacity is finite, the operationally decisive question is not accuracy but *money*: given a review budget, what does each policy cost in expectation? We answer it directly. For each horizon we re-fit the validation-selected winner under the pipeline's leakage discipline, price a review at one unit and a missed failure at $c_{fn}$ units (a reviewed failure is caught), and trace the expected cost per 1,000 firms over the full capacity grid — against an *untrained* Altman-Z review policy, random review, and the two degenerate policies review-nobody and review-everybody. Table 15 condenses the result; three lessons emerge that the raw capture tables of Section 7.5 cannot show.

**Table 15. Cost-minimising review capacity $K^*$ and expected savings, by false-negative cost ratio $c_{fn}$ (held-out test; savings relative to reviewing nobody / to the Altman-Z policy at its own optimum; $K^*$ capped at the 20% grid edge).**

| $h$ | $c_{fn}=10$: $K^*$, savings | $c_{fn}=25$: $K^*$, savings, vs Altman | $c_{fn}=100$: $K^*$, savings, vs Altman |
|-----|------------------------------|------------------------------------------|-------------------------------------------|
| 1 | 0.25%, ~0% | 4.0%, 9.4%, 9.8% | 19%, 46.3%, 36.3% |
| 2 | 0.5%, 0.4% | 14%, 18.4%, 17.6% | ≥20%, 49.4%, 32.2% |
| 3 | 2.0%, 1.3% | 15.5%, 16.2%, 12.6% | ≥20%, 39.4%, 15.9% |
| 4 | 3.5%, 3.1% | ≥20%, 21.9%, 13.6% | ≥20%, 40.7%, 17.2% |
| 5 | 6.5%, 2.2% | ≥20%, 23.6%, 13.0% | ≥20%, 39.2%, 15.8% |

First, **the standard 10:1 cost ratio does not justify a large review programme.** At $c_{fn}=10$ the cost-minimising capacity is a fraction of one percent of firms at short horizons, and reviewing the "top 5–10%" — the framing tacitly encouraged by top-K tables, ours included — costs *more* than reviewing nobody at $h\le 2$. The intuition is base-rate arithmetic: at a 0.9% one-year failure rate, fifty reviews per thousand firms catch only about three of the nine expected failures — roughly 29 units of prevented miss-cost at $c_{fn}=10$ against 50 units of review cost. Second, **at realistic loss ratios the model's value is large**: a missed corporate failure plausibly costs its lender two orders of magnitude more than an analyst-day, and at $c_{fn}=25$–$100$ the optimal programme widens to 4–20%+ of firms and avoids 9–49% of the expected cost of doing nothing. Third, **the learned model strictly dominates the 1968 rule as a review policy at every horizon and every cost ratio** — by 10–36% of total expected cost at the lender-realistic ratios ($c_{fn}=25$–$100$), and by a slimmer 1.0–3.4% at 10:1 — which converts the fourteen ROC points of Appendix F into a number a budget owner can act on. The full curves, per-budget savings tables, and Vickers–Elkin (2006) net-benefit (decision-curve) analysis, which reaches the same conclusions from the threshold rather than the capacity side, are reproduced in the released artifacts.

For triage purposes the capture facts of Table 10 still stand — the one-year system recovers ~33% of failures in the riskiest 5% of firms and ~49% in the riskiest decile — and the calibrated probabilities support portfolio-level aggregation (expected number of failures, capital at risk) rather than mere flagging, which is what a Basel-style economic-capital calculation requires. What the cost curves add is the discipline of saying *when that triage is worth paying for*.

Concretely, because the probabilities are well-calibrated (Brier ~0.009, ECE ~0.002 at one year), the expected number of failures in a portfolio of $N$ firms is simply $\mathbb{E}[\text{failures}] = \sum_{i=1}^{N} p_i$, and the variance of that count, under an assumption of conditional independence, is $\sum_i p_i(1-p_i)$. A risk manager can therefore attach a confidence band to a forward failure forecast, stress it by shifting the macro block (Section 4.4) to a recession scenario, and feed the resulting probabilities into an expected-loss calculation $\text{EL} = \sum_i p_i \cdot \text{EAD}_i \cdot \text{LGD}_i$, where EAD is exposure at default and LGD loss given default. None of this works with an uncalibrated ranking score. The leakage-safe calibration window of Section 4.8 is not a procedural nicety; it is what makes the model usable for these economic decisions at all.

### 9.3 A two-tier deployment architecture

The horizon-contingent policy and the top-K economics combine naturally into a two-tier early-warning architecture. The *first tier* is a fast, calibrated one-year gradient-boosting classifier scoring the entire book nightly; its top-decile flags drive analyst triage and its calibrated probabilities feed the expected-loss engine. The *second tier* is a discrete-time survival model refreshed less frequently (quarterly or on new financials) that produces the full one-to-five-year cumulative-risk curve $R_1,\dots,R_5$ of Equation (26) for each firm, supporting term-structure decisions such as loan tenor, covenant design, and provisioning under IFRS 9 or CECL, which are inherently multi-horizon. The two tiers share the same leakage-safe feature pipeline and calibration discipline, differ only in their labelling and compounding logic, and together cover the near-term flagging and long-term term-structure needs that a single static classifier cannot serve. The walk-forward results of Section 8.7 set the refresh cadence: the nightly tier can tolerate a stale model for years, while the term-structure tier should be re-trained at least annually, since its skill depreciates by one to two ROC points per year of staleness. This architecture is a direct, falsifiable consequence of the paper's findings rather than a generic recommendation.

### 9.4 Why complexity failed, and when it might not

The defeat of the deep sequence models is not a claim that deep learning is useless for credit risk; it is a claim about *regime*. With only ~600 distinct failure events, a five-year look-back, and eighteen raw variables, the sample is small and sparse relative to the parameter counts of recurrent and attention networks, and the hand-crafted trend features of Equations (12)–(14) already encode the temporal signal that a network would have to *learn* from scarce data. In a richer regime—longer histories, higher-frequency data, text or transaction streams, and orders of magnitude more events—the conclusion could reverse. But absent that regime, the finding stands: complexity must earn its keep against an honest tabular baseline, and here it does not.

### 9.5 Contribution to the measurement debate

The broader contribution is methodological. Much of the apparent disagreement in the bankruptcy-prediction literature—dramatic AUC gains for one method in one paper, none in the next—dissolves once labelling, splitting, and scoring are held fixed. By reconstructing the published benchmark's failure counts exactly, splitting on the basis year, fitting every learned quantity behind the leakage boundary, replicating over undersampling runs, and reporting prevalence-normalised and cost-aware metrics with paired inference and FDR control, we produce comparisons whose differences can be *attributed* to models and information rather than to protocol.

---

## 10. Limitations and Future Work

Several limitations bound our claims and define an agenda.

First, the dataset is a single-country (U.S.), public-firm, annual-frequency panel with anonymised accounting fields. Generalisation to private firms, other markets, or higher-frequency data is untested, and the anonymisation rules out linking to market microstructure or textual disclosure. The sample also ends in fiscal year 2018, predating both the COVID-19 shock of 2020 and the 2022–2023 high-interest-rate cycle. Our macro-conditioned and survival results come from a 1999–2018 window that contains only two NBER recessions, 2001 and 2007–2009, and neither resembles a pandemic-driven demand shock or a rapid monetary-tightening cycle. They may not transport to those structurally different regimes, and the macro-block findings in particular should be read as specific to the sample period.

Second, our statistical tests are paired-run comparisons on stored metric summaries. The main benchmark does not retain per-firm prediction vectors, so we cannot compute DeLong ROC-curve tests on it; the run-level pairing used instead is valid but coarser. (The cost, conformal, and walk-forward analyses of Sections 8.6–8.7 and 9.2 do re-fit the winners and operate on per-firm score vectors, but only for the selected systems, not the full factorial.) Relatedly, the run-level confidence intervals in the leaderboard tables are normal approximations over undersampling seeds evaluated on one fixed test set; they quantify seed-to-seed stability, not test-set sampling variation.

Third, the deep models were trained under a fixed, modest architecture and budget in a separate environment. A much larger hyper-parameter search or a pre-training regime could narrow their gap to the classical benchmark, though given the sample size it would likely not close it.

Fourth, the macro block uses annual FRED series joined by feature year. Richer, higher-frequency, or forward-looking macro conditioning might extract signal that the annual join cannot.

Fifth, bankruptcy is only one definition of "failure." Delisting, distressed restructuring, and going-concern qualifications are related events with different economics that a multi-state hazard model could jointly address. Relatedly, the dataset does not distinguish the *type* of filing, which matters for the labelling debate of Section 3.3: a Chapter 7 liquidation is a genuine terminal, point-in-time event, whereas a Chapter 11 reorganisation can leave a firm operating and reporting for several years, so a repeated "failed" status label is not always as wrong as the general critique implies. Because we cannot separate the two filing types, we treat all failures as point-in-time terminal events; a data source that flagged Chapter 7 versus Chapter 11 would allow more faithful, filing-type-specific labelling. The censoring-aware regime of Sections 4.3 and 8.5 addresses the complementary half of this problem — firms that exit the panel *without* failing are no longer asserted to have survived windows nobody observed — but it treats all exits alike; distinguishing exit routes remains open.

A sixth consideration concerns the very distribution shift we designed the protocol to respect. Because the training window is dominated by the high-failure crisis era and the test window by the low-failure expansion, the frozen test performance is a *conservative* lower bound — and Section 8.7 now quantifies exactly how conservative: walk-forward re-training recovers essentially nothing at one year but four-and-a-half to seven ROC points at three-to-five years, with the gap growing by roughly one to two points per year of model staleness. The frozen and walk-forward figures should be read together as the floor and ceiling of the deployable system.

Future work should pursue four directions suggested by the findings: (i) a full multi-state, competing-risks survival model that distinguishes bankruptcy from acquisition and delisting — the natural completion of the censoring-aware regime of Section 8.5, which currently treats all non-failure exits alike; (ii) cost-sensitive learning that optimises the asymmetric loss of Equation (35) *during* training rather than only at the threshold, closing the loop that the expected-cost evaluation of Section 9.2 opens; (iii) transfer and pre-training across markets to relieve the small-sample constraint that handicaps the deep models; and (iv) adaptive conformal methods that re-weight or re-estimate the miss-rate guarantee of Section 8.6 online, tightening the small transport gaps that fixed split-conformal leaves under drift.

---

## 11. Conclusion

We have developed and stress-tested a horizon-aware, leakage-safe early-warning framework for corporate bankruptcy on a large public U.S. panel, and used it to adjudicate the field's central empirical questions on equal terms. Four findings survive conservative, FDR-controlled inference. Predictive skill decays steeply and genuinely with the forecast horizon — from a validation-selected test ROC-AUC of 0.823 at one year to 0.711 at five under the conventional labels, and strictly monotonically from 0.826 to 0.752 under censoring-aware labels that stop asserting survival for firms nobody observed. Model complexity does not pay: gradient-boosted and bagged-tree classifiers dominate, and every deep sequence model—including a modern attention architecture—loses at every horizon with separated confidence intervals. What genuinely adds skill at long horizons is the combination of within-firm deterioration dynamics and macro-credit context — each incremental step robustly positive in its own right — while static ratio recodings and industry adjustment add nothing anywhere, and no engineered information helps within three years. And the time-to-event view of failure is vindicated in a qualified form that we regard as more valuable than the dramatic version: under a strictly protocol-fair comparison the discrete-time hazard system is statistically indistinguishable from binary classification through four years and holds a small, supported edge at five, while the large crossover produced by the naive comparison is shown to be mostly measurement artefact. The revision analyses push the framework from measurement to operation: expected-cost curves identify when a review programme is worth funding at all and show the learned model strictly dominating the Altman-Z policy at every cost ratio; split-conformal thresholds attach distribution-free miss-rate guarantees that transport, to within a few percentage points, across the 2015–2018 regime shift; and a walk-forward study prices the value of periodic re-training against the frozen deployment evaluated here. The unifying economic message is simple and, we believe, durable: *a firm's current accounts reveal near-term failure; its trajectory over several years reveals the long-term kind.* The framework that produced these results—horizon-aware labels with explicit censoring regimes, basis-year chronological splitting, a leakage-safe pipeline, imbalance-appropriate metrics, paired inference, and protocol-fair cross-family comparisons—is offered not as a new algorithm but as a reproducible measurement discipline, one that separates real predictive signal from the methodological artefacts that have long clouded the bankruptcy-prediction literature.

---

## Appendix A. Notation

| Symbol | Meaning |
|--------|---------|
| $X_1,\dots,X_{18}$ | Raw anonymised accounting variables (absolute USD amounts) |
| $t$ | Fiscal feature year of an observation |
| $h$ | Prediction horizon (years ahead), $h\in\{1,\dots,5\}$ |
| $b = t+h$ | Basis year: the calendar year whose outcome is predicted |
| $e_i$ | Bankruptcy (event) year of firm $i$ |
| $y_{it}$ | Binary target for firm $i$ at year $t$ |
| $\pi$ | Prevalence (base failure rate) on a split |
| $s_m,\ p_i$ | Raw model score; calibrated probability |
| $h_j(\mathbf{x})$ | One-period discrete-time hazard at future period $j$ |
| $R_h(\mathbf{x})$ | Cumulative bankruptcy risk by horizon $h$ |
| $w_m$ | Ensemble weight for base model $m$ |
| $\phi_j$ | SHAP value of feature $j$ |
| $c$ | False-negative cost multiplier ($=10$) |
| $R$ | Number of undersampling runs ($=10$) |
| $M$ | Number of estimators in tree ensembles ($=100$) |

## Appendix B. Feature-block sizes

| Block | # features | Adds |
|-------|-----------|------|
| raw | 18 | Raw accounting levels $X_1$–$X_{18}$ |
| raw_ratios | 41 | +23 finance ratios and Altman $Z$, $Z''$ |
| raw_ratios_temporal | 58 | +17 within-firm YoY, trend, volatility, deterioration flags |
| raw_ratios_temporal_industry | 74 | +16 industry-year diff/ratio features |
| full_macro | 88 | +11 FRED macro series + 3 firm×macro interactions |

For completeness, the exact members added by each engineered block are as follows.

**Block 2 — finance ratios (23 added):** `WC_TA`, `RE_TA`, `EBIT_TA`, `MktCap_TL`, `Sales_TA`, `BVE_TL`, `altman_z`, `altman_z_pp`, `current_ratio`, `quick_ratio`, `debt_ratio`, `equity_ratio`, `roa`, `gross_margin`, `net_margin`, `ebitda_margin`, `operating_expense_rate`, `inventory_turnover`, `asset_turnover`, `liability_gap_ratio`, `cash_flow_proxy`, `current_liabilities_to_assets`, `long_term_debt_to_assets`.

**Block 3 — temporal deterioration (17 added):** `net_income_yoy`, `sales_yoy`, `assets_yoy`, `liabilities_yoy`, `gross_profit_yoy`, `roa_yoy`, `debt_ratio_yoy` (year-over-year changes); `roa_trend_3y`, `debt_ratio_trend_3y`, `WC_TA_trend_3y` (three-year slopes); `roa_volatility_3y`, `debt_ratio_volatility_3y` (three-year volatilities); `neg_net_income`, `negative_equity`, `debt_increasing_1y`, `profit_declining_1y`, `altman_distress_zone` (binary deterioration flags).

**Block 4 — industry-year relative position (16 added):** for each of `WC_TA`, `EBIT_TA`, `debt_ratio`, `equity_ratio`, `roa`, `gross_margin`, `operating_expense_rate`, `asset_turnover`, both a `_industry_diff` and a `_industry_ratio` feature (difference from, and ratio to, the same-division same-year median).

**Block 5 — macro-financial context (14 added):** `real_gdp_growth`, `unemployment_rate`, `inflation_rate`, `fed_funds_rate`, `term_spread`, `aaa_yield`, `baa_yield`, `credit_spread`, `recession_share`, `recession_flag`, `industrial_production_growth` (11 annual features derived from the nine FRED source series, the credit spread and recession flag being derived), plus the three firm×macro interactions `debt_ratio_x_credit_spread`, `WC_TA_x_recession`, and `roa_x_unemployment`.

## Appendix C. Reproducibility and quality gates

Every benchmark run emits a machine-readable quality-check file that must satisfy: all expected model rows present; equal replication count per configuration; zero NaN validation/test PR-AUC; zero NaN top-K metric; reconstructed Table 1 bankrupt counts matching the published benchmark; and calibration-curve and SHAP artefacts present. The main run reported here satisfies all gates (5,000 classical model rows; isotonic calibration in 90% and Platt in 10% of configurations; zero min–max fallbacks). Chronological splits, per-run seeds, feature definitions, and model aliases are fixed in code, so the entire benchmark is deterministic and re-runnable. The revision analyses follow the same contract: the censoring-aware benchmark (1,250 model rows) and the matched-origin survival benchmark (500 rows) each pass their own quality gates, and the protocol-comparison, expected-cost, conformal, and walk-forward analyses each emit their inputs, outputs, and configuration to dedicated metadata files alongside their tables and figures.

## Appendix D. Model-family objective functions

For completeness and to make the inductive biases of the benchmark explicit, we state and explain the training objective of each major model family. All are fitted on the class-balanced training subsample of Equation (19) after the leakage-safe transform of Equations (16)–(18); probabilities are calibrated post hoc per Section 4.8.

**Regularised logistic regression** minimises the penalised negative log-likelihood already given in Equation (20). Its decision boundary is a hyperplane in feature space; it is fast, interpretable, and—crucially under imbalance—produces reasonably calibrated scores before any post-hoc correction. It anchors the "does complexity pay?" comparison as the canonical linear baseline.

**Linear support vector machine.** The linear SVM seeks the maximum-margin separating hyperplane, minimising a hinge loss with an $\ell_2$ penalty:

$$
\min_{\mathbf{w}, b} \; \frac{1}{2}\|\mathbf{w}\|_2^2 + C\sum_{i=1}^{n}\max\!\big(0,\; 1 - \tilde{y}_i(\mathbf{w}^\top \mathbf{x}_i + b)\big), \qquad \tilde{y}_i \in \{-1, +1\}. \tag{37}
$$

The hinge loss penalises only points inside the margin or misclassified, so the fitted boundary depends on the support vectors—the hard cases near the frontier. Because bankrupt firms sit in a thin, hard-to-separate region, the margin formulation is a natural fit, and $C$ trades off margin width against training error.

**Kernel (RBF) SVM.** Replacing the inner product with a radial-basis kernel

$$
k(\mathbf{x}_i, \mathbf{x}_j) = \exp\!\big(-\gamma\,\|\mathbf{x}_i - \mathbf{x}_j\|_2^2\big) \tag{38}
$$

lifts the linear SVM into an implicit infinite-dimensional feature space, letting it carve nonlinear default regions. The bandwidth $\gamma$ controls locality: large $\gamma$ yields tight, flexible regions prone to overfitting the sparse positives, small $\gamma$ a smoother boundary. On our data the RBF-SVM is the strongest non-tree learner (mean ROC-AUC 0.743), confirming that nonlinearity, not merely ensembling, carries part of the signal.

**k-nearest-neighbours.** The kNN classifier is non-parametric, estimating the local positive rate among the $k$ closest training points:

$$
\hat{p}(\mathbf{x}) = \frac{1}{k}\sum_{i \in \mathcal{N}_k(\mathbf{x})} y_i, \qquad k = 5. \tag{39}
$$

Its weakness on this problem—mean ROC-AUC 0.690—is diagnostic: in a high-dimensional, heavy-tailed space the Euclidean neighbourhood of a firm is dominated by scale artefacts and the curse of dimensionality, so local averaging is a poor default estimator even after standardisation.

**Gaussian naïve Bayes** assumes conditional feature independence given the class and Gaussian class-conditional densities, producing

$$
P(y=1\mid \mathbf{x}) \propto P(y=1)\prod_{j=1}^{d} \mathcal{N}\!\big(x_j;\, \mu_{j1}, \sigma_{j1}^2\big). \tag{40}
$$

The independence assumption is badly violated by the tightly coupled accounting ratios (e.g., the income-statement cluster of EBIT, EBITDA, gross profit, net income), which is why it trails the tree ensembles; it is included as a probabilistic reference point.

**Linear discriminant analysis** is the direct descendant of Altman's MDA, assuming shared-covariance Gaussian classes and yielding a linear discriminant score

$$
\delta(\mathbf{x}) = \mathbf{x}^\top \Sigma^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0) - \tfrac{1}{2}(\boldsymbol{\mu}_1 + \boldsymbol{\mu}_0)^\top \Sigma^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0) + \log\frac{\pi_1}{\pi_0}. \tag{41}
$$

Its inclusion lets us quantify exactly how much modern learners gain over the 1968-vintage discriminant approach on the same data: random forest's mean ROC-AUC (0.771) exceeds LDA's (0.713) by roughly six points averaged across horizons, though the gap is narrower at one year specifically (0.830 vs 0.781, about five points).

**Random forest** reduces variance by averaging $B$ de-correlated deep trees grown on bootstrap samples with random feature subsets at each split:

$$
\hat{p}_{\text{RF}}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x}). \tag{42}
$$

If each tree has variance $\sigma^2$ and pairwise correlation $\rho$, the ensemble variance is $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$; the random feature subsetting lowers $\rho$ and hence the floor $\rho\sigma^2$. This bias-preserving variance reduction is why the random forest tops the single-model leaderboard on this noisy, sparse-event panel.

**AdaBoost** fits an additive model by minimising an exponential loss, re-weighting misclassified examples at each round:

$$
\min \; \sum_{i=1}^{n} \exp\!\big(-\tilde{y}_i F(\mathbf{x}_i)\big), \qquad F(\mathbf{x}) = \sum_{m=1}^{M}\alpha_m f_m(\mathbf{x}). \tag{43}
$$

The exponential loss places rapidly growing weight on hard, misclassified positives—useful under imbalance—but is sensitive to label noise, which tempers its ranking relative to the gradient-boosting variants that use the gentler logistic loss of Equations (20)–(21).

**Why CatBoost, specifically, leads the classical leaderboard.** XGBoost (Chen & Guestrin, 2016), LightGBM (Ke et al., 2017), and CatBoost (Prokhorenkova et al., 2018) all implement the same additive gradient-boosting objective of Equations (20)–(21); their differences are in how each tree is grown and how overfitting is controlled, and those differences matter on a panel this sparse in positives. CatBoost's distinguishing mechanism is *ordered boosting*: rather than computing each tree's gradients using a model that has already seen the very row being fitted (which lets a boosted ensemble subtly overfit to its own training targets, a bias sometimes called prediction shift), CatBoost estimates the residual for each row using only a model trained on rows that precede it in a random ordering, refreshed across several such orderings. With only 609 failed firms and undersampled negatives on the order of a few thousand, prediction shift is a real risk for the other boosters, and ordered boosting is a plausible mechanistic reason CatBoost edges out XGBoost and LightGBM at one and two years (Table 5) even though all three share the same underlying loss function. CatBoost's oblivious (symmetric) trees, in which every node at a given depth splits on the same feature and threshold, are a second, complementary source of regularisation: they are a more restricted hypothesis class than the asymmetric trees XGBoost and LightGBM grow, which trades some flexibility for variance reduction under scarce positives.

**Multilayer perceptron.** The neural baseline composes affine maps and nonlinear activations,

$$
\mathbf{a}^{(\ell)} = \varphi\!\big(W^{(\ell)}\mathbf{a}^{(\ell-1)} + \mathbf{b}^{(\ell)}\big), \qquad \hat{p} = \sigma\!\big(\mathbf{w}^\top \mathbf{a}^{(L)} + b\big), \tag{44}
$$

with $\varphi$ a ReLU activation, trained by back-propagation on the log loss. (The bias terms $\mathbf{b}^{(\ell)}$ and $b$ here are local to this layer-wise formula and are unrelated to the basis year $b$ of Equation (4).) On tabular data of this size it is competitive with the linear models but well short of the tree ensembles, echoing the deep-sequence result at the static level: without abundant data, learned representations do not beat axis-aligned partitioning here.

## Appendix E. Worked example of the cumulative-risk recursion

To make Equation (26) concrete, consider a firm whose fitted one-period hazards from a single origin are $h_1 = 0.02$, $h_2 = 0.03$, $h_3 = 0.04$, $h_4 = 0.05$, $h_5 = 0.06$. The survival function compounds the complements: $S_1 = 0.98$, $S_2 = 0.98\times0.97 = 0.9506$, $S_3 = 0.9506\times0.96 = 0.9126$, $S_4 = 0.9126\times0.95 = 0.8670$, $S_5 = 0.8670\times0.94 = 0.8150$. The cumulative failure risks $R_h = 1 - S_h$ are therefore $R_1 = 0.020$, $R_2 = 0.049$, $R_3 = 0.087$, $R_4 = 0.133$, and $R_5 = 0.185$. Two properties are visible. First, $R_h$ is monotone increasing in $h$ by construction, as any cumulative-incidence curve must be—there is no way for a firm's five-year failure risk to be below its one-year risk. Second, even modest per-period hazards accumulate to a substantial multi-year risk (here 18.5% over five years), which is exactly the long-horizon structure that a one-shot binary classifier, forced to learn the pooled five-year event directly, estimates less efficiently. This worked example is the numerical intuition behind the long-horizon survival advantage of Section 7.4.

## Appendix F. The Altman Z-score as a standalone baseline

To quantify what modern learning adds over the canonical 1968 rule, we evaluate the Altman Z-score of Equation (1)—reconstructed from the raw accounting fields per Equation (10)—directly as a risk score (higher $Z$ = safer, so the risk score is $-Z$), with no training of any kind. It is scored on exactly the same held-out test split (basis years 2015–2018) and `within_horizon` labels as the main benchmark, so the numbers are directly comparable to Tables 4–5.

**Table F1. Standalone Altman Z-score, held-out test performance by horizon.**

| $h$ | Test $n$ | Test positives | ROC-AUC | PR-AUC | PR-lift |
|-----|----------|----------------|---------|--------|---------|
| 1 | 13,063 | 116 | 0.686 | 0.018 | 1.98× |
| 2 | 13,533 | 236 | 0.658 | 0.031 | 1.78× |
| 3 | 13,827 | 349 | 0.630 | 0.040 | 1.57× |
| 4 | 13,986 | 448 | 0.621 | 0.049 | 1.51× |
| 5 | 14,107 | 544 | 0.610 | 0.056 | 1.44× |

The Altman score alone ranks failing firms only modestly better than chance (ROC-AUC 0.686 at one year, decaying to 0.610 at five), and its prevalence-normalised precision-recall lift is roughly 2× at one year against the machine-learning frontier's ~5×. The gap—about fourteen ROC points and more than two-fold in PR-lift at one year—is the empirical value of moving from the fixed 1968 discriminant weights to validation-selected nonlinear learners on the same information.

A complementary and more interpretable view bins firms into the classic Altman zones—Safe ($Z>2.99$), Grey ($1.81\le Z\le 2.99$), and Distress ($Z<1.81$)—and cross-tabulates them against outcome (Table F2). Using the event-based label (each failed firm's final pre-bankruptcy year), only 77.0% of firms about to fail fall in the Distress zone, while 16.1% are still rated "Safe" and 6.9% "Grey"; meanwhile 34.4% of healthy (alive) firm-years are rated "Safe". The fixed rule therefore places roughly one in six imminently-bankrupt firms in its safest category, and rates barely half of healthy firms as Distress-free—a poor separation that directly motivates the move to learned models.

**Table F2. Classic Altman zone membership by outcome (column-normalised, %).**

| Zone | Failing firms (final pre-bankruptcy year) | Alive firm-years |
|------|-------------------------------------------|------------------|
| Safe ($Z>2.99$) | 16.1 | 34.4 |
| Grey ($1.81\le Z\le 2.99$) | 6.9 | 14.4 |
| Distress ($Z<1.81$) | 77.0 | 51.2 |

We deliberately report this crosstab under the *event-based* label. Had we instead used the discredited static label—counting every historical year of a failed firm as a positive—the "Safe" share of failures would read 27.6% rather than 16.1%. That the figure nearly doubles with the labelling choice is itself a concrete illustration of the labelling problem of Section 3.3: the static convention makes the classic rule look almost twice as forgiving of imminent failures as it actually is when failure is dated correctly.

## Selected References

Allison, P. D. (1982). Discrete-time methods for the analysis of event histories. *Sociological Methodology*, 13, 61–98.

Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *Journal of Finance*, 23(4), 589–609.

Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). Conformal risk control. *ICLR 2024* (arXiv:2208.02814).

Barboza, F., Kimura, H., & Altman, E. (2017). Machine learning models and bankruptcy prediction. *Expert Systems with Applications*, 83, 405–417.

Beaver, W. H. (1966). Financial ratios as predictors of failure. *Journal of Accounting Research*, 4, 71–111.

Bharath, S. T., & Shumway, T. (2008). Forecasting default with the Merton distance to default model. *Review of Financial Studies*, 21(3), 1339–1369.

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

Campbell, J. Y., Hilscher, J., & Szilagyi, J. (2008). In search of distress risk. *Journal of Finance*, 63(6), 2899–2939.

Chava, S., & Jarrow, R. A. (2004). Bankruptcy prediction with industry effects. *Review of Finance*, 8(4), 537–569.

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD '16*, 785–794.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of EMNLP*, 1724–1734.

Davis, J., & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. *Proceedings of ICML*, 233–240.

Duffie, D., Saita, L., & Wang, K. (2007). Multi-period corporate default prediction with stochastic covariates. *Journal of Financial Economics*, 83(3), 635–665.

Elkan, C. (2001). The foundations of cost-sensitive learning. *Proceedings of IJCAI*, 973–978.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS Datasets and Benchmarks*.

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of ICML*, 1321–1330.

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), Article 15.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS 2017*.

Liu, Y., et al. (2024). iTransformer: Inverted transformers are effective for time series forecasting. *ICLR 2024*.

Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). Machine learning for bankruptcy prediction in the American stock market: Dataset and benchmarks. *Future Internet*, 14(8), 244.

López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*.

Mai, F., Tian, S., Lee, C., & Ma, L. (2019). Deep learning models for bankruptcy prediction using textual disclosures. *European Journal of Operational Research*, 274(2), 743–758.

Merton, R. C. (1974). On the pricing of corporate debt: The risk structure of interest rates. *Journal of Finance*, 29(2), 449–470.

Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of ICML*, 625–632.

Ohlson, J. A. (1980). Financial ratios and the probabilistic prediction of bankruptcy. *Journal of Accounting Research*, 18(1), 109–131.

Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In A. J. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), *Advances in Large Margin Classifiers* (pp. 61–74). MIT Press.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS 2018*.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*, 10(3), e0118432.

Shafer, G., & Vovk, V. (2008). A tutorial on conformal prediction. *Journal of Machine Learning Research*, 9, 371–421.

Shumway, T. (2001). Forecasting bankruptcy more accurately: A simple hazard model. *Journal of Business*, 74(1), 101–124.

Shwartz-Ziv, R., & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion*, 81, 84–90.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*.

Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: A novel method for evaluating prediction models. *Medical Decision Making*, 26(6), 565–574.

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.

Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of KDD*, 694–699.

Zięba, M., Tomczak, S. K., & Tomczak, J. M. (2016). Ensemble boosted trees with synthetic features generation in application to bankruptcy prediction. *Expert Systems with Applications*, 58, 93–101.

Zmijewski, M. E. (1984). Methodological issues related to the estimation of financial distress prediction models. *Journal of Accounting Research*, 22, 59–82.
