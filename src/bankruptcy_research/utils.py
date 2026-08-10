"""Small shared utilities used across the research package."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def safe_div(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray, eps: float = 1e-9) -> pd.Series:
    """Divide two arrays/Series while treating near-zero denominators as missing."""

    # Preserve the left-hand index when possible so engineered features align
    # correctly with the original dataframe after assignment.
    if isinstance(a, pd.Series):
        a_series = a.astype(float)
    else:
        a_series = pd.Series(a, dtype=float)
    if isinstance(b, pd.Series):
        b_series = b.astype(float).reindex(a_series.index)
    else:
        b_series = pd.Series(b, index=a_series.index, dtype=float)

    # Ratios with near-zero denominators are not reliable financial signals.
    # They become NaN here and are later imputed using train-only medians.
    denom = b_series.where(b_series.abs() > eps, np.nan)
    return a_series / denom


def resolve_list(value: str, aliases: dict[str, list[str]], valid: set[str] | None = None) -> list[str]:
    """Parse comma-separated CLI lists and named aliases."""

    normalized = value.strip().lower()
    if normalized in aliases:
        return list(aliases[normalized])
    items = [item.strip() for item in value.split(",") if item.strip()]
    if valid is not None:
        unknown = sorted(set(items) - valid)
        if unknown:
            raise ValueError(f"Unknown values {unknown}. Valid values: {sorted(valid)}")
    return items


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to a CSV checkpoint, writing a header only once."""

    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def completed_run_keys(path: Path) -> set[tuple[str, int, str, int]]:
    """Return completed label/horizon/block/run keys from an existing checkpoint."""

    if not path.exists():
        return set()

    # A run key is considered complete only after all model rows were appended
    # for that run.  The experiment writes all model rows for a run in one call.
    usecols = ["label_strategy", "horizon", "feature_block", "run"]
    frame = pd.read_csv(path, usecols=usecols)
    grouped = frame.groupby(usecols).size().reset_index()
    return {
        (str(r.label_strategy), int(r.horizon), str(r.feature_block), int(r.run))
        for r in grouped.itertuples(index=False)
    }
