"""Feature engineering blocks for bankruptcy prediction.

Feature construction is organized as incremental blocks so dissertation tables
can show whether each additional information set helps:

1. raw accounting variables X1-X18;
2. finance-domain ratios and Altman-style distress scores;
3. temporal deterioration features within each company;
4. target-free industry-year adjustment;
5. macro variables and selected firm-macro interactions.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from .constants import (
    FEATURE_BLOCKS,
    FINANCE_RATIO_FEATURES,
    INDUSTRY_BASE_FEATURES,
    MACRO_FEATURES,
    RAW_FEATURES,
    TEMPORAL_FEATURES,
)
from .utils import safe_div


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add finance-domain ratios derived from the raw accounting variables."""

    out = df.copy()

    # Altman-style components.  The public dataset uses anonymized firms but
    # provides enough accounting fields to compute interpretable distress ratios.
    out["WC_TA"] = safe_div(out["X1"] - out["X14"], out["X10"])
    out["RE_TA"] = safe_div(out["X15"], out["X10"])
    out["EBIT_TA"] = safe_div(out["X12"], out["X10"])
    out["MktCap_TL"] = safe_div(out["X8"], out["X17"])
    out["Sales_TA"] = safe_div(out["X9"], out["X10"])
    out["BVE_TL"] = safe_div(out["X10"] - out["X17"], out["X17"])
    out["altman_z"] = (
        1.2 * out["WC_TA"]
        + 1.4 * out["RE_TA"]
        + 3.3 * out["EBIT_TA"]
        + 0.6 * out["MktCap_TL"]
        + out["Sales_TA"]
    )
    out["altman_z_pp"] = 6.56 * out["WC_TA"] + 3.26 * out["RE_TA"] + 6.72 * out["EBIT_TA"] + 1.05 * out["BVE_TL"]

    # Liquidity, leverage, profitability, efficiency, and cash-flow proxies.
    # These are included as engineered covariates rather than hand-coded rules
    # so modern ML models can learn nonlinear interactions among them.
    out["current_ratio"] = safe_div(out["X1"], out["X14"])
    out["quick_ratio"] = safe_div(out["X1"] - out["X5"], out["X14"])
    out["debt_ratio"] = safe_div(out["X17"], out["X10"])
    out["equity_ratio"] = safe_div(out["X10"] - out["X17"], out["X10"])
    out["roa"] = safe_div(out["X6"], out["X10"])
    out["gross_margin"] = safe_div(out["X13"], out["X9"])
    out["net_margin"] = safe_div(out["X6"], out["X9"])
    out["ebitda_margin"] = safe_div(out["X4"], out["X9"])
    out["operating_expense_rate"] = safe_div(out["X18"], out["X9"])
    out["inventory_turnover"] = safe_div(out["X2"], out["X5"])
    out["asset_turnover"] = safe_div(out["X9"], out["X10"])
    out["liability_gap_ratio"] = safe_div(out["X17"] - out["X10"], out["X10"])
    out["cash_flow_proxy"] = safe_div(out["X6"] + out["X3"], out["X17"])
    out["current_liabilities_to_assets"] = safe_div(out["X14"], out["X10"])
    out["long_term_debt_to_assets"] = safe_div(out["X11"], out["X10"])
    return out


def _year_windowed_std(g: pd.DataFrame, col: str, window: int = 3) -> pd.Series:
    """Trailing std over a CALENDAR-year window, robust to panel gaps.

    The company's series is reindexed onto its full year range before rolling,
    so missing fiscal years enter the window as NaN and ``min_periods`` counts
    only genuinely observed years.
    """

    s = pd.Series(g[col].to_numpy(), index=g["year"].to_numpy(dtype=int))
    full = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
    rolled = full.rolling(window, min_periods=2).std()
    return pd.Series(rolled.reindex(g["year"].to_numpy(dtype=int)).to_numpy(), index=g.index)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add within-company deterioration and volatility features.

    All temporal features use current or past fiscal years only.  They are safe
    for horizon prediction because they are computed before the label split and
    never look forward within a company.

    Lags are YEAR-indexed, not row-indexed: 7.9% of firms have gaps in their
    panel years, and a positional shift would silently compare e.g. 2003 with
    2006 while calling it "year over year".  A lag is therefore valid only when
    the lagged row is exactly the required number of fiscal years earlier;
    otherwise the feature is NaN and later handled by train-only imputation.
    """

    out = df.sort_values(["company_name", "year"]).copy()
    group = out.groupby("company_name", sort=False)

    # Gap masks: previous row exactly 1 year earlier / two rows exactly 2 years.
    gap1 = group["year"].diff().eq(1)
    gap2 = (out["year"] - group["year"].shift(2)).eq(2)

    def lag1(source: str) -> pd.Series:
        return group[source].shift(1).where(gap1)

    def lag2(source: str) -> pd.Series:
        return group[source].shift(2).where(gap2)

    # Year-over-year changes identify deterioration in earnings, sales, assets,
    # liabilities, and margins.  A zero previous denominator becomes NaN and is
    # handled later by train-only imputation.
    yoy_pairs = {
        "X6": "net_income_yoy",
        "X9": "sales_yoy",
        "X10": "assets_yoy",
        "X17": "liabilities_yoy",
        "X13": "gross_profit_yoy",
        "roa": "roa_yoy",
        "debt_ratio": "debt_ratio_yoy",
    }
    for source, target in yoy_pairs.items():
        prev = lag1(source)
        out[target] = (out[source] - prev) / prev.abs().where(prev.abs() > 1e-9, np.nan)

    # Simple two-year slope over a three-year window.  This avoids fitting a
    # regression per company while still capturing medium-term direction.
    for source, target in [
        ("roa", "roa_trend_3y"),
        ("debt_ratio", "debt_ratio_trend_3y"),
        ("WC_TA", "WC_TA_trend_3y"),
    ]:
        out[target] = (out[source] - lag2(source)) / 2.0

    # Rolling volatility is a compact proxy for unstable profitability/leverage,
    # computed over calendar-year windows so panel gaps cannot widen the window.
    for source, target in [("roa", "roa_volatility_3y"), ("debt_ratio", "debt_ratio_volatility_3y")]:
        out[target] = (
            out.groupby("company_name", sort=False, group_keys=False)
            .apply(lambda g, c=source: _year_windowed_std(g, c))
        )

    # Binary deterioration flags preserve simple finance interpretations that
    # can be discussed alongside black-box model results.  When the one-year
    # lag is unobserved the flag is 0 by explicit convention: it encodes "no
    # OBSERVED deterioration", which is stated in the paper rather than left
    # implicit.  Names carry the true comparison window (one year).
    out["neg_net_income"] = out["X6"].lt(0).astype(int)
    out["negative_equity"] = (out["X10"] - out["X17"]).lt(0).astype(int)
    out["debt_increasing_1y"] = (out["debt_ratio"] > lag1("debt_ratio")).astype(int)
    out["profit_declining_1y"] = (out["roa"] < lag1("roa")).astype(int)
    out["altman_distress_zone"] = out["altman_z"].le(1.81).astype(int)
    return out


def add_industry_adjusted_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add target-free industry-year relative features.

    Each selected ratio is compared with the median of its ``Division`` and
    fiscal year.  No bankruptcy labels are used here, so this block is safe from
    target leakage.  It captures whether a firm is weak relative to peers in the
    same broad industry and macro year.
    """

    out = df.copy()
    new_cols: list[str] = []
    for feature in INDUSTRY_BASE_FEATURES:
        # ``transform`` returns one median per original row, preserving row
        # order and avoiding a manual merge.
        med = out.groupby(["Division", "year"])[feature].transform("median")
        diff_col = f"{feature}_industry_diff"
        ratio_col = f"{feature}_industry_ratio"
        out[diff_col] = out[feature] - med
        out[ratio_col] = safe_div(out[feature], med)
        new_cols.extend([diff_col, ratio_col])

    # Update feature block definitions after the generated industry columns are
    # known.  This keeps constants.py readable while allowing dynamic names.
    FEATURE_BLOCKS["raw_ratios_temporal_industry"] = (
        RAW_FEATURES + FINANCE_RATIO_FEATURES + TEMPORAL_FEATURES + new_cols
    )
    FEATURE_BLOCKS["full_macro"] = (
        RAW_FEATURES + FINANCE_RATIO_FEATURES + TEMPORAL_FEATURES + new_cols + MACRO_FEATURES
    )
    return out, new_cols


def build_feature_frame(df: pd.DataFrame, macro: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the full feature frame and a machine-readable block summary."""

    # Feature blocks are constructed incrementally.  This mirrors the ablation
    # design: each block can be benchmarked alone or compared against larger
    # blocks to quantify marginal value.
    out = add_financial_features(df)
    out = add_temporal_features(out)
    out, _ = add_industry_adjusted_features(out)
    if macro is not None:
        # Join macro variables by the fiscal feature year only.  We never join
        # by the future event year, which would leak future macro conditions.
        out = out.merge(macro, on="year", how="left", validate="many_to_one")

        # A small set of interpretable interactions tests whether firm weakness
        # becomes more informative under tight credit or recession conditions.
        out["debt_ratio_x_credit_spread"] = out["debt_ratio"] * out["credit_spread"]
        out["WC_TA_x_recession"] = out["WC_TA"] * out["recession_flag"]
        out["roa_x_unemployment"] = out["roa"] * out["unemployment_rate"]

    # Write a summary that documents exactly which variables entered each block.
    # This becomes a dissertation-ready feature definition table.
    summary_rows = []
    for block, features in FEATURE_BLOCKS.items():
        present = [f for f in features if f in out.columns]
        summary_rows.append(
            {
                "feature_block": block,
                "n_features": len(present),
                "missing_features": ",".join(sorted(set(features) - set(present))),
                "features": ",".join(present),
            }
        )
    return out, pd.DataFrame(summary_rows)
