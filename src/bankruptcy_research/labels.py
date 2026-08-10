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


def _split_of_year(years: pd.Series) -> pd.Series:
    """Map calendar years to split names (NaN/outside years map to '')."""

    out = pd.Series("", index=years.index, dtype=object)
    for split, (start, end) in SPLITS.items():
        out = out.mask(years.between(start, end), split)
    return out


def build_samples(
    df: pd.DataFrame,
    horizon: int,
    label_strategy: str,
    censoring: str = "naive",
    event_blocking: str = "none",
) -> tuple[pd.DataFrame, pd.Series]:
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
    censoring:
        ``naive`` (default, legacy behaviour) keeps every row: an alive firm
        that leaves the panel before ``T + horizon`` is silently treated as a
        survivor even though its outcome window was never observed.  ``aware``
        drops those unverifiable rows: an alive firm's row is kept only when
        ``last_observed_year >= T + horizon``, so every retained negative is a
        firm actually observed to survive the full window.  Failed firms are
        never censored because their event timing is fully known.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        The samples frame with boolean split columns and the binary target.
    """

    if censoring not in {"naive", "aware"}:
        raise ValueError(f"Unknown censoring mode: {censoring}")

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

    # Censoring-aware filtering drops rows whose outcome window extends past an
    # alive firm's final panel appearance.  The static label is a firm-level
    # audit label with no outcome window, so it is exempt.
    if censoring == "aware" and label_strategy != "static_status":
        window_years = 1 if label_strategy == "event_1y" else horizon
        window_end = samples["year"] + window_years
        observable = samples["event_year"].notna() | samples["last_observed_year"].ge(window_end)
        samples = samples.loc[observable].copy()
        y = y.loc[observable]

    # At horizons >= 2 one bankruptcy event generates positive rows whose basis
    # years span h consecutive calendar years, so the same event can contribute
    # positives to two adjacent splits (e.g. validation AND test).  The
    # ``blocked`` mode keeps each event's positive rows only in the split that
    # contains the event year itself, so no event informs model/threshold
    # selection and final evaluation simultaneously.  Negative rows carry no
    # event information and are untouched.
    if event_blocking not in {"none", "blocked"}:
        raise ValueError(f"Unknown event_blocking mode: {event_blocking}")
    if event_blocking == "blocked" and label_strategy != "static_status":
        event_split = _split_of_year(samples["event_year"])
        row_split = _split_of_year(samples["basis_year"])
        keep = ~((y.to_numpy() == 1) & (event_split != row_split).to_numpy())
        samples = samples.loc[keep].copy()
        y = y.loc[keep]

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
