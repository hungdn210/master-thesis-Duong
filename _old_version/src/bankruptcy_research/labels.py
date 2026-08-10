"""Horizon-aware label construction and chronological split masks.

The label definitions are the core methodological difference between this
research pipeline and a naive static-status classifier.  All labels are derived
from the event metadata produced in ``data.py`` and then split by ``basis_year``,
which represents the year being predicted for a given horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import SPLITS


def build_samples(df: pd.DataFrame, horizon: int, label_strategy: str) -> tuple[pd.DataFrame, pd.Series]:
    """Construct a binary target and split flags for one prediction horizon.

    Parameters
    ----------
    df:
        Feature frame containing the event metadata from ``load_dataset``.
    horizon:
        Number of years ahead being predicted.  A horizon of 3 means features
        from fiscal year T are evaluated against events up to T+3 when using the
        ``within_horizon`` strategy.
    label_strategy:
        One of:

        - ``static_status``: raw repeated company status; audit only.
        - ``event_1y``: final pre-bankruptcy row; one positive per failed firm.
        - ``within_horizon``: positive if bankruptcy occurs within ``horizon`` years.
        - ``exact_horizon``: positive if bankruptcy occurs exactly at T+horizon.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        The samples frame with boolean split columns and the binary target.
    """

    samples = df.copy()

    # For horizon-aware tasks, split membership must be based on the year being
    # predicted, not merely the feature fiscal year.  This avoids training on
    # rows whose target year should belong to validation or test.
    samples["basis_year"] = samples["year"] + horizon

    if label_strategy == "static_status":
        # Raw dataset label.  This intentionally repeats the positive label
        # across all historical rows of failed companies and is therefore kept
        # for sensitivity analysis rather than main results.
        y = samples["static_status"].astype(int)
    elif label_strategy == "event_1y":
        # Corrected one-year event label.  This collapses each failed company to
        # exactly one positive row: its final observed pre-bankruptcy year.
        y = samples["event_1y"].astype(int)
        samples["basis_year"] = samples["year"] + 1
    elif label_strategy == "within_horizon":
        # Main early-warning task: a row is positive if bankruptcy happens after
        # the feature year and no later than the selected horizon.
        y = (samples["event_year"].gt(samples["year"]) & samples["event_year"].le(samples["year"] + horizon)).astype(int)
    elif label_strategy == "exact_horizon":
        # Sensitivity task: predict the exact future event year.  This is less
        # business-realistic but helps compare against look-ahead formulations.
        y = samples["event_year"].eq(samples["year"] + horizon).astype(int)
    else:
        raise ValueError(f"Unknown label strategy: {label_strategy}")

    # SPLITS contains inclusive year ranges.  Each row receives one boolean flag
    # per phase so downstream code can subset by phase without recomputing
    # horizon-specific dates.
    for split, (start, end) in SPLITS.items():
        samples[split] = samples["basis_year"].between(start, end)

    # Stable row id is useful when debugging or joining predictions back to the
    # original feature frame.
    samples["row_id"] = np.arange(len(samples))
    return samples.reset_index(drop=True), y.reset_index(drop=True).rename("target")


def phase_mask(samples: pd.DataFrame, phase: str) -> np.ndarray:
    """Return the boolean mask for one chronological split phase."""

    return samples[phase].to_numpy(dtype=bool)
