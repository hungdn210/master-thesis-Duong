"""Project constants and experiment defaults.

This file is intentionally declarative: it defines feature groups, model aliases,
chronological split years, and reference paper counts.  Keeping these values in
one place makes the experiment design easy to audit and prevents hidden
configuration from being scattered across training code.
"""

from __future__ import annotations

from pathlib import Path

RAW_FEATURES = [f"X{i}" for i in range(1, 19)]
DEFAULT_DATA_PATH = Path("data/raw/american_bankruptcy_clean.csv")

# Horizon experiments split by the year being predicted.  The train-core period
# fits models/preprocessing, the calibration period fits probability mappings
# and stacking, validation selects thresholds/ensembles, and test is held out.
SPLITS = {
    "train_core": (1999, 2009),
    "calibration": (2010, 2011),
    "validation": (2012, 2014),
    "test": (2015, 2018),
}

# Reference counts from the paper's Table 1.  data.py reconstructs these counts
# from corrected event labels and writes a quality gate for every run.
PAPER_TABLE1_BANKRUPT = {
    2000: 3,
    2001: 7,
    2002: 10,
    2003: 17,
    2004: 29,
    2005: 46,
    2006: 40,
    2007: 51,
    2008: 59,
    2009: 58,
    2010: 23,
    2011: 35,
    2012: 25,
    2013: 26,
    2014: 28,
    2015: 33,
    2016: 33,
    2017: 29,
    2018: 21,
    2019: 36,
}

# FRED series used for macro feature enrichment.  Annual features are produced
# in macro.py and joined by fiscal feature year only.
FRED_SERIES = {
    "GDPC1": "Real GDP",
    "UNRATE": "Unemployment rate",
    "CPIAUCSL": "Consumer Price Index",
    "FEDFUNDS": "Effective federal funds rate",
    "T10Y2Y": "10-year minus 2-year Treasury spread",
    "AAA": "Moody's seasoned AAA corporate bond yield",
    "BAA": "Moody's seasoned BAA corporate bond yield",
    "USREC": "NBER recession indicator",
    "INDPRO": "Industrial production index",
}

# CLI alias for the full benchmark model zoo.
MODEL_ALIASES = {
    "research20": [
        "logistic_regression",
        "elastic_net_logistic",
        "ridge_classifier",
        "sgd_log_loss",
        "linear_svm",
        "rbf_svm",
        "knn_5",
        "gaussian_nb",
        "lda",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "bagging_tree",
        "adaboost",
        "gradient_boosting",
        "hist_gradient_boosting",
        "xgboost",
        "lightgbm",
        "catboost",
        "mlp",
    ],
}

# Tree-compatible models are candidates for SHAP explanation.
TREE_MODELS = {
    "decision_tree",
    "random_forest",
    "extra_trees",
    "bagging_tree",
    "adaboost",
    "gradient_boosting",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
}

# Finance ratios are grouped here so feature block definitions and feature
# summaries remain consistent across experiments.
FINANCE_RATIO_FEATURES = [
    "WC_TA",
    "RE_TA",
    "EBIT_TA",
    "MktCap_TL",
    "Sales_TA",
    "BVE_TL",
    "altman_z",
    "altman_z_pp",
    "current_ratio",
    "quick_ratio",
    "debt_ratio",
    "equity_ratio",
    "roa",
    "gross_margin",
    "net_margin",
    "ebitda_margin",
    "operating_expense_rate",
    "inventory_turnover",
    "asset_turnover",
    "liability_gap_ratio",
    "cash_flow_proxy",
    "current_liabilities_to_assets",
    "long_term_debt_to_assets",
]

# Company-history features computed from current and past fiscal years only.
TEMPORAL_FEATURES = [
    "net_income_yoy",
    "sales_yoy",
    "assets_yoy",
    "liabilities_yoy",
    "gross_profit_yoy",
    "roa_yoy",
    "debt_ratio_yoy",
    "roa_trend_3y",
    "debt_ratio_trend_3y",
    "WC_TA_trend_3y",
    "roa_volatility_3y",
    "debt_ratio_volatility_3y",
    "neg_net_income",
    "negative_equity",
    "debt_increasing_2y",
    "profit_declining_2y",
    "altman_distress_zone",
]

# Ratios used for industry-year median adjustments.
INDUSTRY_BASE_FEATURES = [
    "WC_TA",
    "EBIT_TA",
    "debt_ratio",
    "equity_ratio",
    "roa",
    "gross_margin",
    "operating_expense_rate",
    "asset_turnover",
]

# Annual macro variables plus selected firm-macro interactions.
MACRO_FEATURES = [
    "real_gdp_growth",
    "unemployment_rate",
    "inflation_rate",
    "fed_funds_rate",
    "term_spread",
    "aaa_yield",
    "baa_yield",
    "credit_spread",
    "recession_share",
    "recession_flag",
    "industrial_production_growth",
    "debt_ratio_x_credit_spread",
    "WC_TA_x_recession",
    "roa_x_unemployment",
]

# Incremental feature blocks used for ablation tables.
FEATURE_BLOCKS = {
    "raw": RAW_FEATURES,
    "raw_ratios": RAW_FEATURES + FINANCE_RATIO_FEATURES,
    "raw_ratios_temporal": RAW_FEATURES + FINANCE_RATIO_FEATURES + TEMPORAL_FEATURES,
    "raw_ratios_temporal_industry": RAW_FEATURES
    + FINANCE_RATIO_FEATURES
    + TEMPORAL_FEATURES,
    "full_macro": RAW_FEATURES + FINANCE_RATIO_FEATURES + TEMPORAL_FEATURES + MACRO_FEATURES,
}
