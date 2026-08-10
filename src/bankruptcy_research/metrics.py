"""Calibration, classification metrics, and top-K business metrics.

Bankruptcy prediction is highly imbalanced, so this module reports more than
plain accuracy.  PR-AUC, top-K capture, calibration quality, and cost-weighted
errors are all designed to answer different dissertation questions:

- Can the model rank bankrupt firms above healthy firms?
- Are predicted probabilities usable as risk scores?
- How many bankruptcies are captured if analysts review only the riskiest firms?
- What happens when false negatives are more expensive than false positives?
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def fit_calibrator(scores: np.ndarray, y: pd.Series) -> tuple[Any, str]:
    """Fit a one-dimensional score-to-probability calibrator.

    The raw model score can be a probability, margin, or decision function.
    Calibration is fitted on the chronological calibration split only, not on
    validation or test.  Isotonic regression is preferred because it is flexible
    and monotonic; Platt/logistic calibration is used as a fallback.
    """

    y_arr = y.to_numpy()
    n_unique_scores = len(np.unique(scores))

    # Without both classes present in the calibration split no mapping can be
    # learned.  The min-max passthrough only keeps probabilities finite and is a
    # genuine last resort, not a calibration.
    if len(np.unique(y_arr)) < 2:
        return {"min": float(np.nanmin(scores)), "max": float(np.nanmax(scores))}, "minmax"

    # Isotonic regression needs a reasonably rich score distribution.  Models
    # that emit only a handful of distinct scores - most notably a single
    # decision tree whose leaf frequencies collapse to a few values - make
    # isotonic overfit and previously fell back to min-max, which stretched
    # near-0/1 scores across the whole interval and produced catastrophic
    # Brier/ECE (~0.39).  Platt scaling calibrates even coarse scores into
    # honest probabilities, so it is the correct fallback here.
    if n_unique_scores >= 10 and y_arr.sum() >= 5:
        try:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(scores, y_arr)
            return iso, "isotonic"
        except Exception:
            pass
    try:
        lr = LogisticRegression(max_iter=1000)
        lr.fit(scores.reshape(-1, 1), y_arr)
        return lr, "platt"
    except Exception:
        return {"min": float(np.nanmin(scores)), "max": float(np.nanmax(scores))}, "minmax"


def apply_calibrator(calibrator: Any, kind: str, scores: np.ndarray) -> np.ndarray:
    """Transform raw scores into clipped probabilities."""

    if kind == "isotonic":
        proba = calibrator.predict(scores)
    elif kind == "platt":
        proba = calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]
    else:
        denom = max(calibrator["max"] - calibrator["min"], 1e-12)
        proba = (scores - calibrator["min"]) / denom

    # Clipping avoids undefined log-loss for exactly 0 or 1 probabilities.
    return np.clip(np.asarray(proba, dtype=float), 1e-6, 1 - 1e-6)


def expected_calibration_error(y_true: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    """Compute adaptive (equal-mass) Expected Calibration Error.

    Bankruptcy risk scores are concentrated near zero because the event rate is
    low, so equal-width probability bins place almost all mass in the first bin
    and make ECE nearly meaningless.  Equal-mass (quantile) bins instead put the
    same number of observations in each bin, which is the standard adaptive-ECE
    formulation and gives a faithful reliability estimate in low-probability
    regimes.
    """

    n = len(y_true)
    if n == 0:
        return 0.0

    order = np.argsort(prob)
    prob_sorted = np.asarray(prob)[order]
    y_sorted = np.asarray(y_true)[order]

    edges = np.linspace(0, n, bins + 1).astype(int)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper <= lower:
            continue
        bin_prob = prob_sorted[lower:upper]
        bin_y = y_sorted[lower:upper]
        ece += (upper - lower) / n * abs(bin_prob.mean() - bin_y.mean())
    return float(ece)


def select_threshold(y_true: pd.Series, prob: np.ndarray) -> float:
    """Select an operating threshold on validation data by maximizing F2.

    F2 weights recall more heavily than precision.  That is appropriate for
    bankruptcy early-warning systems where missing a failing firm is usually
    more costly than sending a healthy firm for analyst review.
    """

    y_arr = y_true.to_numpy()
    if len(np.unique(y_arr)) < 2:
        return 0.5

    # Searching quantiles rather than every unique probability keeps threshold
    # selection stable and fast across many repeated runs.
    candidates = np.unique(np.quantile(prob, np.linspace(0.01, 0.99, 99)))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        pred = (prob >= threshold).astype(int)
        score = fbeta_score(y_arr, pred, beta=2, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def topk_metrics(y_true: np.ndarray, prob: np.ndarray, ks: tuple[float, ...] = (0.01, 0.05, 0.10)) -> dict[str, float]:
    """Measure bankruptcy capture inside the highest-risk percentiles."""

    order = np.argsort(-prob)
    total_pos = max(float(y_true.sum()), 1.0)
    prevalence = float(y_true.mean()) if len(y_true) else 0.0
    out: dict[str, float] = {}
    for frac in ks:
        # ``ceil`` ensures small test sets still evaluate at least one company.
        n_top = max(1, int(math.ceil(len(y_true) * frac)))
        selected = order[:n_top]
        precision = float(y_true[selected].mean()) if len(selected) else 0.0
        recall = float(y_true[selected].sum() / total_pos)
        lift = float(precision / prevalence) if prevalence > 0 else 0.0
        suffix = str(int(frac * 100))
        out[f"top{suffix}_precision"] = precision
        out[f"top{suffix}_recall"] = recall
        out[f"top{suffix}_lift"] = lift
    return out


def evaluate_scores(
    y_true: pd.Series,
    prob: np.ndarray,
    threshold: float,
    false_negative_cost: float,
) -> dict[str, float | int]:
    """Evaluate a calibrated risk score at both ranking and decision levels."""

    y_arr = y_true.to_numpy(dtype=int)
    pred = (prob >= threshold).astype(int)

    # Labels are ordered explicitly so unpacking remains correct even when one
    # class is rare in a small validation/test slice.
    tn, fp, fn, tp = confusion_matrix(y_arr, pred, labels=[0, 1]).ravel()
    out: dict[str, float | int] = {
        # Undefined when a split is single-class: use NaN, not 0.0, so that
        # averaging across runs is not silently dragged toward zero by a
        # degenerate slice.  Quality gates count these NaNs explicitly.
        "roc_auc": float(roc_auc_score(y_arr, prob)) if len(np.unique(y_arr)) == 2 else float("nan"),
        "pr_auc": float(average_precision_score(y_arr, prob)) if len(np.unique(y_arr)) == 2 else float("nan"),
        "brier": float(brier_score_loss(y_arr, prob)),
        "log_loss": float(log_loss(y_arr, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "ece": expected_calibration_error(y_arr, prob),
        "threshold": float(threshold),
        "macro_f1": float(f1_score(y_arr, pred, average="macro", zero_division=0)),
        "f2": float(fbeta_score(y_arr, pred, beta=2, zero_division=0)),
        "bankruptcy_precision": float(precision_score(y_arr, pred, zero_division=0)),
        "bankruptcy_recall": float(recall_score(y_arr, pred, zero_division=0)),
        "type_i_error_pct": float(100 * fp / (tn + fp)) if (tn + fp) else 0.0,
        "type_ii_error_pct": float(100 * fn / (tp + fn)) if (tp + fn) else 0.0,
        "cost_weighted_error": float((false_negative_cost * fn + fp) / max(len(y_arr), 1)),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
    }
    out.update(topk_metrics(y_arr, prob))
    return out


def calibration_curve_rows(
    y_true: pd.Series,
    prob: np.ndarray,
    id_fields: dict[str, Any],
    system: str,
    name: str,
    split: str,
    bins: int = 10,
) -> list[dict[str, Any]]:
    """Return bin-level calibration rows suitable for CSV storage and plotting."""

    y_arr = y_true.to_numpy(dtype=int)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for bin_id, (lower, upper) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        # Include the right edge for the final bin so probability 1.0 is not
        # dropped.  Earlier bins are half-open to avoid double-counting.
        mask = (prob >= lower) & (prob < upper if upper < 1 else prob <= upper)
        rows.append(
            {
                **id_fields,
                "system": system,
                "name": name,
                "split": split,
                "bin": bin_id,
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "n": int(mask.sum()),
                "mean_predicted_risk": float(prob[mask].mean()) if np.any(mask) else np.nan,
                "observed_event_rate": float(y_arr[mask].mean()) if np.any(mask) else np.nan,
            }
        )
    return rows


def metrics_row(prefix: str, metrics: dict[str, float | int]) -> dict[str, float | int]:
    """Prefix metric names with split names such as validation_ or test_."""

    return {f"{prefix}_{key}": value for key, value in metrics.items()}
