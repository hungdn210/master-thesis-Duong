"""Experiment configuration dataclasses.

Dataclasses in this module are serialized to run metadata files.  They are kept
separate from CLI code so future notebooks, tests, or orchestration scripts can
reuse the same metadata structure.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ResearchMetadata:
    """Serializable configuration snapshot for one benchmark output directory."""

    data: str
    output_dir: str
    models: list[str]
    feature_blocks: list[str]
    label_strategies: list[str]
    horizons: list[int]
    runs: int
    estimators: int
    seed: int
    max_ensemble_models: int
    diversity_corr_threshold: float
    false_negative_cost: float
    generated_at: str
    censoring: str = "naive"
    event_blocking: str = "none"
