"""Single-run experiment execution.

This module is the bridge between data preparation and result reporting.  It
executes one combination of:

``label_strategy x horizon x feature_block x random undersampling run``.

Every learned object inside this function respects the chronological split:
preprocessing is fit on train-core, calibration is fit on calibration years,
thresholds and ensemble selection use validation years, and test rows are only
evaluated at the end.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .constants import SPLITS
from .ensembles import build_ensembles
from .labels import phase_mask
from .metrics import (
    apply_calibrator,
    calibration_curve_rows,
    evaluate_scores,
    fit_calibrator,
    metrics_row,
    select_threshold,
)
from .models import balanced_train_indices, make_model, model_score
from .preprocessing import LeakageSafePreprocessor

BINARY_LIKE_FEATURES = {
    "neg_net_income",
    "negative_equity",
    "debt_increasing_2y",
    "profit_declining_2y",
    "altman_distress_zone",
    "recession_flag",
}
# Features that should skip the signed-log transform in preprocessing.


def run_one_research_run(
    samples: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    models: list[str],
    label_strategy: str,
    horizon: int,
    feature_block: str,
    run: int,
    seed: int,
    estimators: int,
    n_jobs: int,
    max_ensemble_models: int,
    diversity_corr_threshold: float,
    false_negative_cost: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit all requested models and ensembles for one experimental window.

    Returns three lists of dictionaries:

    - individual model metric rows for ``all_model_runs.csv``;
    - ensemble metric rows for ``ensemble_results.csv``;
    - calibration-bin rows for ``calibration_curve_points.csv``.
    """

    # Convert split flags into boolean masks once.  The split flags were already
    # constructed from horizon-aware basis years in labels.py.
    masks = {phase: phase_mask(samples, phase) for phase in SPLITS}

    # Train-core fits models and preprocessing.  Calibration fits score
    # calibrators and the stacking meta-model.  Validation selects thresholds
    # and ensembles.  Test is untouched until final evaluation.
    X_train = samples.loc[masks["train_core"], features]
    y_train = y.loc[masks["train_core"]].reset_index(drop=True)
    X_cal = samples.loc[masks["calibration"], features]
    y_cal = y.loc[masks["calibration"]].reset_index(drop=True)
    X_val = samples.loc[masks["validation"], features]
    y_val = y.loc[masks["validation"]].reset_index(drop=True)
    X_test = samples.loc[masks["test"], features]
    y_test = y.loc[masks["test"]].reset_index(drop=True)
    if min(y_train.sum(), y_cal.sum(), y_val.sum(), y_test.sum()) <= 0:
        raise ValueError(f"One split has no positives for {label_strategy} horizon={horizon} block={feature_block}")

    # Fit preprocessing only on train-core data.  The same fitted object is then
    # applied to calibration, validation, and test without refitting.
    binary_like = {c for c in features if c in BINARY_LIKE_FEATURES}
    pre = LeakageSafePreprocessor(binary_like=binary_like)
    pre.fit(X_train)
    Xt_train = pre.transform(X_train).reset_index(drop=True)
    Xt_cal = pre.transform(X_cal).reset_index(drop=True)
    Xt_val = pre.transform(X_val).reset_index(drop=True)
    Xt_test = pre.transform(X_test).reset_index(drop=True)

    # Each run uses a different random undersample of healthy train rows while
    # keeping all bankrupt train rows.
    train_idx = balanced_train_indices(y_train, seed + run)

    model_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    base_preds: dict[str, dict[str, Any]] = {}
    split_stats = {
        "train_core_n": int(len(y_train)),
        "train_core_positive": int(y_train.sum()),
        "calibration_n": int(len(y_cal)),
        "calibration_positive": int(y_cal.sum()),
        "validation_n": int(len(y_val)),
        "validation_positive": int(y_val.sum()),
        "test_n": int(len(y_test)),
        "test_positive": int(y_test.sum()),
    }

    for model_name in models:
        start = time.perf_counter()
        model = make_model(model_name, seed + run, estimators, n_jobs)

        # Fit only on the balanced train-core subset.  Warnings are suppressed
        # here because repeated smoke/final runs can otherwise produce noisy but
        # non-actionable convergence/deprecation messages.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            warnings.simplefilter("ignore", category=FutureWarning)
            model.fit(Xt_train.iloc[train_idx], y_train.iloc[train_idx])

        # Calibrate every model through the same calibration split so PR-AUC,
        # Brier score, ECE, top-K, and ensembles all receive comparable scores.
        raw_cal = model_score(model, Xt_cal)
        calibrator, calibrator_kind = fit_calibrator(raw_cal, y_cal)
        probs = {
            "calibration": apply_calibrator(calibrator, calibrator_kind, raw_cal),
            "validation": apply_calibrator(calibrator, calibrator_kind, model_score(model, Xt_val)),
            "test": apply_calibrator(calibrator, calibrator_kind, model_score(model, Xt_test)),
        }

        # Threshold is selected on validation only and reused unchanged for test.
        threshold = select_threshold(y_val, probs["validation"])
        val_metrics = evaluate_scores(y_val, probs["validation"], threshold, false_negative_cost)
        test_metrics = evaluate_scores(y_test, probs["test"], threshold, false_negative_cost)
        id_fields = {
            "label_strategy": label_strategy,
            "horizon": horizon,
            "feature_block": feature_block,
            "run": run,
            "seed": seed + run,
        }
        row = {
            **id_fields,
            "model": model_name,
            "calibrator": calibrator_kind,
            "fit_seconds": round(time.perf_counter() - start, 4),
            "n_features": len(features),
            "balanced_train_n": int(len(train_idx)),
            **split_stats,
        }
        row.update(metrics_row("validation", val_metrics))
        row.update(metrics_row("test", test_metrics))
        model_rows.append(row)

        # Store calibration curve points for both validation and test.  These
        # are generated from predictions, not by refitting any object.
        calibration_rows.extend(
            calibration_curve_rows(y_val, probs["validation"], id_fields, "model", model_name, "validation")
        )
        calibration_rows.extend(
            calibration_curve_rows(y_test, probs["test"], id_fields, "model", model_name, "test")
        )
        base_preds[model_name] = probs

    # Ensembles consume calibrated base predictions and follow the same split
    # discipline: validation for selection/thresholds, test for final metrics.
    id_fields = {
        "label_strategy": label_strategy,
        "horizon": horizon,
        "feature_block": feature_block,
        "run": run,
        "seed": seed + run,
    }
    ensemble_rows, ensemble_calibration_rows = build_ensembles(
        base_preds,
        y_cal,
        y_val,
        y_test,
        id_fields,
        max_ensemble_models,
        diversity_corr_threshold,
        false_negative_cost,
    )
    calibration_rows.extend(ensemble_calibration_rows)
    return model_rows, ensemble_rows, calibration_rows
