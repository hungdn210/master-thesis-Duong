"""Selective ensemble construction.

The ensemble layer is selective rather than blindly averaging every available
model.  Candidate models are chosen using validation PR-AUC and a simple
diversity filter based on prediction correlation.  Test data is never used for
ensemble selection, weighting, stacking, or threshold choice.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .metrics import calibration_curve_rows, evaluate_scores, metrics_row, select_threshold


def select_diverse_models(
    validation_predictions: dict[str, np.ndarray],
    validation_pr_auc: dict[str, float],
    prevalence: float,
    max_models: int,
    corr_threshold: float,
    min_models: int = 3,
) -> tuple[list[str], dict[str, float]]:
    """Select high-performing but not perfectly redundant base models.

    Parameters
    ----------
    validation_predictions:
        Model risk scores on the validation split only.
    validation_pr_auc:
        Validation PR-AUC for each candidate model.
    prevalence:
        Validation event rate.  Used as the no-skill PR-AUC baseline.
    max_models:
        Maximum number of base models retained in the selective ensemble.
    corr_threshold:
        Maximum absolute correlation allowed against already selected models,
        unless the minimum model count has not yet been reached.
    min_models:
        Lower bound for ensemble size when enough models are available.
    """

    # Start with the strongest validation PR-AUC models, then keep adding models
    # only when they contribute diversity or are needed to satisfy min_models.
    ordered = sorted(validation_pr_auc, key=validation_pr_auc.get, reverse=True)
    selected: list[str] = []
    for model in ordered:
        if not selected:
            selected.append(model)
        else:
            correlations = []
            for kept in selected:
                corr = np.corrcoef(validation_predictions[model], validation_predictions[kept])[0, 1]
                correlations.append(abs(corr) if np.isfinite(corr) else 1.0)
            if max(correlations) < corr_threshold or len(selected) < min_models:
                selected.append(model)
        if len(selected) >= max_models:
            break
    if len(selected) < min_models:
        selected = ordered[: min(min_models, len(ordered))]

    # Weight by PR-AUC lift over prevalence.  A model that barely beats the base
    # event rate receives very little weight, while strong rankers dominate.
    weights = {model: max(validation_pr_auc[model] - prevalence, 1e-6) for model in selected}
    total = sum(weights.values()) or 1.0
    weights = {model: value / total for model, value in weights.items()}
    return selected, weights


def percentile_rank(values: np.ndarray) -> np.ndarray:
    """Convert arbitrary risk scores to percentile ranks in [0, 1]."""

    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.linspace(0, 1, len(values), endpoint=True)
    return ranks


def build_ensembles(
    base_predictions: dict[str, dict[str, np.ndarray]],
    y_cal: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
    id_fields: dict[str, Any],
    max_models: int,
    corr_threshold: float,
    false_negative_cost: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ensemble predictions and evaluation rows for one experiment window."""

    # Validation PR-AUC is the sole performance signal used for selection.
    # This preserves the final test split as an untouched evaluation set.
    val_pr = {model: average_precision_score(y_val, preds["validation"]) for model, preds in base_predictions.items()}
    prevalence = float(y_val.mean())
    selected, weights = select_diverse_models(
        {m: p["validation"] for m, p in base_predictions.items()},
        val_pr,
        prevalence,
        max_models,
        corr_threshold,
    )
    all_voting_name = "all20_soft_voting" if len(base_predictions) == 20 else "all_models_soft_voting"
    ensembles: dict[str, dict[str, np.ndarray]] = {}
    for split in ["calibration", "validation", "test"]:
        # Weighted voting uses only the selected diverse subset.
        weighted = sum(weights[m] * base_predictions[m][split] for m in selected)

        # This is the robustness baseline: average every model supplied to the
        # run.  In full research20 runs it is exactly the all-20 voting baseline.
        all_models = np.mean([preds[split] for preds in base_predictions.values()], axis=0)

        # Rank averaging is insensitive to calibration scale and is useful when
        # top-K capture matters more than absolute probability levels.
        ranks = np.mean([percentile_rank(base_predictions[m][split]) for m in selected], axis=0)
        ensembles.setdefault("weighted_soft_voting", {})[split] = weighted
        ensembles.setdefault(all_voting_name, {})[split] = all_models
        ensembles.setdefault("rank_averaging", {})[split] = ranks
    try:
        # Stacking meta-model is trained on the chronological calibration split.
        # It is evaluated on validation/test, so test data never influences meta
        # coefficients or base-model selection.
        X_meta_cal = np.column_stack([base_predictions[m]["calibration"] for m in selected])
        meta = LogisticRegression(max_iter=1000)
        meta.fit(X_meta_cal, y_cal)
        for split in ["calibration", "validation", "test"]:
            X_meta = np.column_stack([base_predictions[m][split] for m in selected])
            ensembles.setdefault("stacking_logistic", {})[split] = meta.predict_proba(X_meta)[:, 1]
    except Exception as exc:
        # Some tiny smoke tests or degenerate calibration windows can make
        # stacking infeasible.  Other ensembles are still valid, so we continue,
        # but the failure is surfaced rather than silently swallowed so that a
        # systematically missing stacking column is not mistaken for a clean run.
        warnings.warn(
            f"stacking_logistic skipped for {id_fields}: {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    for ensemble_name, preds in ensembles.items():
        # Threshold is selected on validation and reused unchanged on test.
        threshold = select_threshold(y_val, preds["validation"])
        val_metrics = evaluate_scores(y_val, preds["validation"], threshold, false_negative_cost)
        test_metrics = evaluate_scores(y_test, preds["test"], threshold, false_negative_cost)
        row = {
            **id_fields,
            "ensemble": ensemble_name,
            "selected_models": ",".join(selected),
            "weights_json": json.dumps(weights, sort_keys=True),
            "n_selected_models": len(selected),
        }
        row.update(metrics_row("validation", val_metrics))
        row.update(metrics_row("test", test_metrics))
        rows.append(row)
        calibration_rows.extend(
            calibration_curve_rows(y_val, preds["validation"], id_fields, "ensemble", ensemble_name, "validation")
        )
        calibration_rows.extend(
            calibration_curve_rows(y_test, preds["test"], id_fields, "ensemble", ensemble_name, "test")
        )
    return rows, calibration_rows
