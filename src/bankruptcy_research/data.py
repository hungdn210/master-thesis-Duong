"""Dataset loading and audit tables.

This module is intentionally small and conservative.  Its job is not to build
features or train models; it only normalizes the raw bankruptcy panel and writes
audit tables that prove the local CSV matches the paper-level bankruptcy counts.

The most important derived fields are:

- ``event_year``: the inferred calendar year in which a failed company enters
  bankruptcy.  In this dataset a failed firm appears in the panel up to the
  final pre-bankruptcy fiscal year, so the event year is ``max(fiscal_year)+1``.
- ``event_1y``: one positive row per failed company, marking only the final
  observed pre-bankruptcy fiscal year.  This is the corrected event label used
  for leakage-safe horizon experiments.
- ``static_status``: the raw repeated company-level failure status.  It is kept
  for audit/sensitivity only because it marks every historical row of a failed
  company as positive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import PAPER_TABLE1_BANKRUPT, RAW_FEATURES


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the bankruptcy CSV and add core event metadata.

    Parameters
    ----------
    path:
        Location of the raw/cleaned American bankruptcy CSV.

    Returns
    -------
    pd.DataFrame
        A chronologically sorted panel with normalized column names and the
        derived event fields required by downstream label strategies.

    Notes
    -----
    The original public data sometimes uses ``fyear`` while the local cleaned
    file uses ``year``.  The loader accepts both names so reproduction and
    research commands can share the same code path.
    """

    df = pd.read_csv(path)

    # Normalize the fiscal-year column name used by different releases of the
    # same dataset.  All downstream modules assume the shorter ``year`` name.
    if "fyear" in df.columns and "year" not in df.columns:
        df = df.rename(columns={"fyear": "year"})

    # Fail early if any core columns are absent.  This prevents silent changes
    # in the data source from propagating into incorrect experiments.
    required = {"company_name", "status_label", "year", "Division", "MajorGroup", *RAW_FEATURES}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    df["year"] = df["year"].astype(int)
    df["status_label"] = df["status_label"].astype(str).str.lower()
    df["Division"] = df["Division"].astype(str)

    # Sorting by company and fiscal year makes lagged features deterministic
    # later and gives event reconstruction a clear chronological order.
    df = df.sort_values(["company_name", "year"]).reset_index(drop=True)

    # The paper's Table 1 bankruptcy counts are recovered by treating each
    # failed firm's final observed fiscal year as the last pre-bankruptcy year.
    max_year = df.groupby("company_name")["year"].transform("max")
    failed = df["status_label"].eq("failed")
    df["event_year"] = np.where(failed, max_year + 1, np.nan)
    df["event_1y"] = (failed & df["year"].eq(max_year)).astype(int)

    # ``last_observed_year`` supports censoring-aware labels: an alive firm's
    # survival through a future window is only verifiable while the firm is
    # still observed in the panel.
    df["last_observed_year"] = max_year.astype(int)

    # Keep the raw repeated status as an audit/sensitivity label.  It is not the
    # main event label because it labels many pre-event historical rows positive.
    df["static_status"] = failed.astype(int)

    # ``prediction_year`` is the one-year-ahead target year used by the original
    # paper-style reconstruction.  Horizon experiments use ``basis_year`` in
    # labels.py because basis year changes with the selected horizon.
    df["prediction_year"] = df["year"] + 1
    return df


def reconstruct_table1(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the paper's annual firm-count table from corrected event labels."""

    # A bankruptcy counted in calendar year Y is represented by a positive
    # pre-bankruptcy fiscal row in year Y-1.
    table = (
        df.assign(bankrupt=df["event_1y"])
        .groupby(df["year"] + 1)
        .agg(total_firms=("company_name", "size"), bankrupt_firms=("bankrupt", "sum"))
        .reset_index()
        .rename(columns={"year": "prediction_year"})
    )
    table.columns = ["prediction_year", "total_firms", "bankrupt_firms"]
    return table


def write_data_audit(df: pd.DataFrame, out_dir: Path) -> None:
    """Write reproducibility/audit artifacts for the loaded dataset.

    The audit table is intentionally simple CSV rather than a Python-only data
    structure so it can be inspected by supervisors, external reviewers, or a
    second model-checking agent without executing code.
    """

    table1 = reconstruct_table1(df)

    # This is the key reproduction gate: if the reconstructed event counts do
    # not match the paper, later research results would be built on the wrong
    # target construction.
    table1_match = all(
        int(table1.loc[table1["prediction_year"].eq(year), "bankrupt_firms"].iloc[0]) == count
        for year, count in PAPER_TABLE1_BANKRUPT.items()
    )
    rows = [
        {"item": "rows", "value": len(df)},
        {"item": "columns_original_plus_derived", "value": len(df.columns)},
        {"item": "companies", "value": df["company_name"].nunique()},
        {"item": "failed_companies", "value": df.loc[df["static_status"].eq(1), "company_name"].nunique()},
        {"item": "static_failed_rows", "value": int(df["static_status"].sum())},
        {"item": "event_1y_rows", "value": int(df["event_1y"].sum())},
        {"item": "feature_year_min", "value": int(df["year"].min())},
        {"item": "feature_year_max", "value": int(df["year"].max())},
        {"item": "missing_raw_features", "value": int(df[RAW_FEATURES].isna().sum().sum())},
        {"item": "paper_table1_bankrupt_counts_match", "value": bool(table1_match)},
    ]
    pd.DataFrame(rows).to_csv(out_dir / "data_audit_table.csv", index=False)
    table1.to_csv(out_dir / "table1_reconstructed.csv", index=False)
