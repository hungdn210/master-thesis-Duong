#!/usr/bin/env python3
"""Discrete-time survival benchmark for bankruptcy early warning.

This script adds a time-to-event framing without requiring heavyweight survival
packages.  It fits discrete-time hazard models on person-period rows:

``P(bankruptcy at T + j | survived through T + j - 1, features observed at T)``.

For a prediction horizon ``h``, the model converts the one-period hazards into
cumulative bankruptcy risk:

``risk_h = 1 - product_j<=h(1 - hazard_j)``.

That cumulative risk is then evaluated against the same leakage-safe
``within_horizon`` labels used by the main benchmark, so the survival results
can be compared directly with the classical binary classifiers and ensembles.

The implementation is intentionally conservative:

- preprocessing is fitted only on train-core hazard rows;
- hazard calibration is fitted only on calibration hazard rows;
- horizon-specific cumulative-risk calibration is fitted only on calibration
  origin rows;
- operating thresholds are selected only on validation origin rows;
- test rows are evaluated once at the end.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bankruptcy_research.constants import DEFAULT_DATA_PATH, FEATURE_BLOCKS, MACRO_FEATURES, SPLITS  # noqa: E402
from bankruptcy_research.data import load_dataset  # noqa: E402
from bankruptcy_research.experiment import BINARY_LIKE_FEATURES  # noqa: E402
from bankruptcy_research.features import build_feature_frame  # noqa: E402
from bankruptcy_research.labels import build_samples, phase_mask  # noqa: E402
from bankruptcy_research.macro import build_macro_features  # noqa: E402
from bankruptcy_research.metrics import (  # noqa: E402
    apply_calibrator,
    calibration_curve_rows,
    evaluate_scores,
    fit_calibrator,
    metrics_row,
    select_threshold,
)
from bankruptcy_research.models import balanced_train_indices, make_model, model_score  # noqa: E402
from bankruptcy_research.preprocessing import LeakageSafePreprocessor  # noqa: E402


TIME_FEATURES = [
    "duration_step",
    "duration_step_sq",
    "duration_log1p",
    "period_year_centered",
    "duration_is_1",
    "duration_is_2",
    "duration_is_3",
    "duration_is_4",
    "duration_is_5",
]

SURVIVAL_MODEL_ALIASES = {
    "survival5": [
        "logistic_regression",
        "elastic_net_logistic",
        "random_forest",
        "gradient_boosting",
        "hist_gradient_boosting",
    ],
    "survival_fast": [
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    ],
}


@dataclass
class SurvivalMetadata:
    """Serializable run metadata for auditability."""

    data: str
    output_dir: str
    models: list[str]
    feature_blocks: list[str]
    horizons: list[int]
    runs: int
    estimators: int
    seed: int
    max_horizon: int
    false_negative_cost: float
    generated_at: str
    censoring: str = "naive"
    origin_split: str = "legacy"


def _resolve_list(value: str, aliases: dict[str, list[str]], valid: set[str] | None = None) -> list[str]:
    """Parse comma-separated lists and named aliases."""

    normalized = value.strip()
    if normalized in aliases:
        return list(aliases[normalized])
    items = [item.strip() for item in value.split(",") if item.strip()]
    if valid is not None:
        unknown = sorted(set(items) - valid)
        if unknown:
            raise ValueError(f"Unknown values {unknown}. Valid values: {sorted(valid)}")
    return items


def _append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Append rows to a checkpoint CSV."""

    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def _completed_survival_keys(path: Path) -> set[tuple[str, str, int]]:
    """Return completed feature-block/model/run keys from a checkpoint."""

    if not path.exists():
        return set()
    usecols = ["feature_block", "survival_model", "run", "horizon"]
    frame = pd.read_csv(path, usecols=usecols)
    expected_horizons = frame["horizon"].nunique()
    counts = frame.groupby(["feature_block", "survival_model", "run"])["horizon"].nunique().reset_index()
    complete = counts[counts["horizon"] >= expected_horizons]
    return {
        (str(r.feature_block), str(r.survival_model), int(r.run))
        for r in complete.itertuples(index=False)
    }


def _add_time_features(frame: pd.DataFrame, step: int | pd.Series) -> pd.DataFrame:
    """Add duration and target-year features to a feature frame."""

    out = frame.copy()
    step_series = pd.Series(step, index=out.index, dtype=float) if np.isscalar(step) else step.astype(float).reindex(out.index)
    period_year = out["year"].astype(float) + step_series
    out["duration_step"] = step_series
    out["duration_step_sq"] = step_series**2
    out["duration_log1p"] = np.log1p(step_series)
    out["period_year_centered"] = period_year - 2009.0
    for value in range(1, 6):
        out[f"duration_is_{value}"] = step_series.eq(value).astype(int)
    return out


def build_person_period_frame(
    features_df: pd.DataFrame,
    features: list[str],
    max_horizon: int,
    censoring: str = "naive",
) -> tuple[pd.DataFrame, pd.Series]:
    """Construct person-period hazard rows from origin firm-year rows.

    Legacy behaviour (``origin_split=legacy``): person-period rows are assigned
    to chronological splits by their PERIOD year, and (under ``naive``
    censoring) alive firms remain in the risk set even after their final panel
    appearance.
    """

    base = features_df.reset_index(drop=True).copy()
    base["origin_id"] = np.arange(len(base))
    rows: list[pd.DataFrame] = []
    min_split_year = min(start for start, _end in SPLITS.values())
    max_split_year = max(end for _start, end in SPLITS.values())

    for step in range(1, max_horizon + 1):
        period = base[["origin_id", "company_name", "year", "event_year", "last_observed_year", *features]].copy()
        period = _add_time_features(period, step)
        period["period_year"] = period["year"] + step

        # A row is in the risk set only until the event has occurred.  Active
        # firms have missing event_year and remain at risk through the observed
        # benchmark window.
        at_risk = period["event_year"].isna() | period["event_year"].ge(period["period_year"])
        # Censoring-aware risk sets additionally require that an alive firm was
        # still observed in the panel during the period: survival through a
        # period after the firm's final appearance is unverifiable.
        if censoring == "aware":
            at_risk &= period["event_year"].notna() | period["last_observed_year"].ge(period["period_year"])
        in_window = period["period_year"].between(min_split_year, max_split_year)
        period = period.loc[at_risk & in_window].copy()
        period["hazard_target"] = period["event_year"].eq(period["period_year"]).astype(int)
        for split, (start, end) in SPLITS.items():
            period[split] = period["period_year"].between(start, end)
        rows.append(period)

    person_period = pd.concat(rows, ignore_index=True)
    hazard_y = person_period["hazard_target"].astype(int).rename("hazard_target")
    model_features = [*features, *TIME_FEATURES]
    return person_period[["origin_id", "period_year", "hazard_target", *SPLITS.keys(), *model_features]], hazard_y


def build_person_period_frame_matched(
    samples: pd.DataFrame,
    features: list[str],
    horizon: int,
    censoring: str = "naive",
) -> tuple[pd.DataFrame, pd.Series]:
    """Construct person-period rows whose split membership matches the binary task.

    In ``matched`` origin-split mode the hazard model for horizon ``h`` is
    trained, calibrated, and selected on person-period rows generated from
    exactly the same origin rows (split by ``basis_year = year + h``) as the
    binary within-horizon benchmark.  This removes two asymmetries of the
    legacy period-year split: (i) calibration/validation origins can no longer
    overlap hazard-training origins at long horizons, and (ii) the hazard model
    no longer trains on more recent origins than its binary competitor.
    """

    base = samples.reset_index(drop=True).copy()
    base["origin_id"] = np.arange(len(base))
    rows: list[pd.DataFrame] = []
    min_split_year = min(start for start, _end in SPLITS.values())
    max_split_year = max(end for _start, end in SPLITS.values())

    for step in range(1, horizon + 1):
        period = base[
            ["origin_id", "company_name", "year", "event_year", "last_observed_year", *SPLITS.keys(), *features]
        ].copy()
        period = _add_time_features(period, step)
        period["period_year"] = period["year"] + step

        at_risk = period["event_year"].isna() | period["event_year"].ge(period["period_year"])
        if censoring == "aware":
            at_risk &= period["event_year"].notna() | period["last_observed_year"].ge(period["period_year"])
        in_window = period["period_year"].between(min_split_year, max_split_year)
        # Split flags are inherited from the ORIGIN row (basis-year split), not
        # recomputed from the period year; that is the whole point of matching.
        period = period.loc[at_risk & in_window].copy()
        period["hazard_target"] = period["event_year"].eq(period["period_year"]).astype(int)
        rows.append(period)

    person_period = pd.concat(rows, ignore_index=True)
    hazard_y = person_period["hazard_target"].astype(int).rename("hazard_target")
    model_features = [*features, *TIME_FEATURES]
    return person_period[["origin_id", "period_year", "hazard_target", *SPLITS.keys(), *model_features]], hazard_y


def _origin_split_data(
    features_df: pd.DataFrame, horizon: int, censoring: str = "naive"
) -> tuple[pd.DataFrame, pd.Series, dict[str, np.ndarray]]:
    """Return origin rows, within-horizon labels, and split masks."""

    samples, y = build_samples(features_df, horizon, "within_horizon", censoring=censoring)
    masks = {phase: phase_mask(samples, phase) for phase in SPLITS}
    return samples, y, masks


def _cumulative_risk(
    model: Any,
    preprocessor: LeakageSafePreprocessor,
    hazard_calibrator: Any,
    hazard_calibrator_kind: str,
    origin_rows: pd.DataFrame,
    features: list[str],
    horizon: int,
) -> np.ndarray:
    """Convert stepwise hazards into cumulative horizon risk."""

    survival = np.ones(len(origin_rows), dtype=float)
    for step in range(1, horizon + 1):
        step_frame = _add_time_features(origin_rows[["year", *features]], step)
        Xt = preprocessor.transform(step_frame[[*features, *TIME_FEATURES]])
        raw = model_score(model, Xt)
        hazard = apply_calibrator(hazard_calibrator, hazard_calibrator_kind, raw)
        survival *= 1.0 - hazard
    return np.clip(1.0 - survival, 1e-6, 1 - 1e-6)


def _fit_one_survival_model(
    person_period: pd.DataFrame,
    hazard_y: pd.Series,
    features: list[str],
    model_name: str,
    run: int,
    seed: int,
    estimators: int,
    n_jobs: int,
) -> tuple[Any, LeakageSafePreprocessor, Any, str, dict[str, int], float]:
    """Fit one discrete-time hazard model and its hazard calibrator."""

    start = time.perf_counter()
    model_features = [*features, *TIME_FEATURES]
    masks = {phase: person_period[phase].to_numpy(dtype=bool) for phase in SPLITS}
    X_train = person_period.loc[masks["train_core"], model_features]
    y_train = hazard_y.loc[masks["train_core"]].reset_index(drop=True)
    X_cal = person_period.loc[masks["calibration"], model_features]
    y_cal = hazard_y.loc[masks["calibration"]].reset_index(drop=True)

    if min(y_train.sum(), y_cal.sum()) <= 0:
        raise ValueError(f"Survival hazard split has no positives for model={model_name} run={run}")

    binary_like = {c for c in model_features if c in BINARY_LIKE_FEATURES or c.startswith("duration_is_")}
    preprocessor = LeakageSafePreprocessor(binary_like=binary_like)
    preprocessor.fit(X_train)
    Xt_train = preprocessor.transform(X_train).reset_index(drop=True)
    Xt_cal = preprocessor.transform(X_cal).reset_index(drop=True)

    train_idx = balanced_train_indices(y_train, seed + run)
    model = make_model(model_name, seed + run, estimators, n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        model.fit(Xt_train.iloc[train_idx], y_train.iloc[train_idx])

    raw_cal = model_score(model, Xt_cal)
    hazard_calibrator, hazard_calibrator_kind = fit_calibrator(raw_cal, y_cal)
    split_stats = {
        "hazard_train_core_n": int(len(y_train)),
        "hazard_train_core_positive": int(y_train.sum()),
        "hazard_balanced_train_n": int(len(train_idx)),
        "hazard_calibration_n": int(len(y_cal)),
        "hazard_calibration_positive": int(y_cal.sum()),
    }
    return model, preprocessor, hazard_calibrator, hazard_calibrator_kind, split_stats, time.perf_counter() - start


def _evaluate_survival_model(
    model: Any,
    preprocessor: LeakageSafePreprocessor,
    hazard_calibrator: Any,
    hazard_calibrator_kind: str,
    features_df: pd.DataFrame,
    features: list[str],
    model_name: str,
    feature_block: str,
    run: int,
    seed: int,
    horizons: list[int],
    split_stats: dict[str, int],
    fit_seconds: float,
    false_negative_cost: float,
    censoring: str = "naive",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate one fitted hazard model across cumulative-risk horizons."""

    rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    for horizon in horizons:
        samples, y, masks = _origin_split_data(features_df, horizon, censoring)
        X_cal = samples.loc[masks["calibration"], ["year", *features]]
        y_cal = y.loc[masks["calibration"]].reset_index(drop=True)
        X_val = samples.loc[masks["validation"], ["year", *features]]
        y_val = y.loc[masks["validation"]].reset_index(drop=True)
        X_test = samples.loc[masks["test"], ["year", *features]]
        y_test = y.loc[masks["test"]].reset_index(drop=True)

        if min(y_cal.sum(), y_val.sum(), y_test.sum()) <= 0:
            raise ValueError(f"One origin split has no positives for survival horizon={horizon} block={feature_block}")

        # First compute cumulative risk from calibrated one-period hazards.
        cal_risk_raw = _cumulative_risk(model, preprocessor, hazard_calibrator, hazard_calibrator_kind, X_cal, features, horizon)
        val_risk_raw = _cumulative_risk(model, preprocessor, hazard_calibrator, hazard_calibrator_kind, X_val, features, horizon)
        test_risk_raw = _cumulative_risk(model, preprocessor, hazard_calibrator, hazard_calibrator_kind, X_test, features, horizon)

        # Then fit a horizon-specific cumulative-risk calibrator on calibration
        # origin rows.  This keeps Brier/ECE comparable with the binary pipeline.
        cumulative_calibrator, cumulative_calibrator_kind = fit_calibrator(cal_risk_raw, y_cal)
        risks = {
            "calibration": apply_calibrator(cumulative_calibrator, cumulative_calibrator_kind, cal_risk_raw),
            "validation": apply_calibrator(cumulative_calibrator, cumulative_calibrator_kind, val_risk_raw),
            "test": apply_calibrator(cumulative_calibrator, cumulative_calibrator_kind, test_risk_raw),
        }

        threshold = select_threshold(y_val, risks["validation"])
        val_metrics = evaluate_scores(y_val, risks["validation"], threshold, false_negative_cost)
        test_metrics = evaluate_scores(y_test, risks["test"], threshold, false_negative_cost)
        id_fields = {
            "label_strategy": "survival_within_horizon",
            "horizon": horizon,
            "feature_block": feature_block,
            "run": run,
            "seed": seed + run,
        }
        row = {
            **id_fields,
            "survival_model": model_name,
            "hazard_calibrator": hazard_calibrator_kind,
            "cumulative_calibrator": cumulative_calibrator_kind,
            "fit_seconds": round(fit_seconds, 4),
            "n_origin_features": len(features),
            "n_hazard_features": len(features) + len(TIME_FEATURES),
            **split_stats,
            "calibration_n": int(len(y_cal)),
            "calibration_positive": int(y_cal.sum()),
            "validation_n": int(len(y_val)),
            "validation_positive": int(y_val.sum()),
            "test_n": int(len(y_test)),
            "test_positive": int(y_test.sum()),
        }
        row.update(metrics_row("validation", val_metrics))
        row.update(metrics_row("test", test_metrics))
        rows.append(row)
        calibration_rows.extend(
            calibration_curve_rows(y_val, risks["validation"], id_fields, "survival", model_name, "validation")
        )
        calibration_rows.extend(
            calibration_curve_rows(y_test, risks["test"], id_fields, "survival", model_name, "test")
        )
    return rows, calibration_rows


def _add_uncertainty_and_lift(table: pd.DataFrame) -> pd.DataFrame:
    """Add AP lift and normal-approximation CIs across runs."""

    if "test_positive_mean" in table and "test_n_mean" in table:
        prevalence = table["test_positive_mean"] / table["test_n_mean"].where(table["test_n_mean"] > 0, np.nan)
        table["test_prevalence"] = prevalence
        table["test_pr_auc_ap_lift_mean"] = table["test_pr_auc_mean"] / prevalence.where(prevalence > 0, np.nan)
    for metric in ["test_roc_auc", "test_pr_auc"]:
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        if mean_col in table and std_col in table:
            n = table["runs"].clip(lower=1)
            half = 1.96 * table[std_col] / np.sqrt(n)
            half = half.where(table["runs"] > 1, 0.0).fillna(0.0)
            table[f"{metric}_ci95_low"] = table[mean_col] - half
            table[f"{metric}_ci95_high"] = table[mean_col] + half
    return table


def summarize_survival_outputs(out_dir: Path) -> None:
    """Aggregate survival runs and write comparison tables."""

    runs_path = out_dir / "survival_model_runs.csv"
    if not runs_path.exists():
        return
    runs = pd.read_csv(runs_path)
    grouped = ["label_strategy", "horizon", "feature_block", "survival_model"]
    leaderboard = (
        runs.groupby(grouped)
        .agg(
            validation_pr_auc_mean=("validation_pr_auc", "mean"),
            validation_pr_auc_std=("validation_pr_auc", "std"),
            validation_roc_auc_mean=("validation_roc_auc", "mean"),
            test_pr_auc_mean=("test_pr_auc", "mean"),
            test_pr_auc_std=("test_pr_auc", "std"),
            test_roc_auc_mean=("test_roc_auc", "mean"),
            test_roc_auc_std=("test_roc_auc", "std"),
            test_brier_mean=("test_brier", "mean"),
            test_ece_mean=("test_ece", "mean"),
            test_top1_recall_mean=("test_top1_recall", "mean"),
            test_top1_lift_mean=("test_top1_lift", "mean"),
            test_top5_recall_mean=("test_top5_recall", "mean"),
            test_top5_lift_mean=("test_top5_lift", "mean"),
            test_top10_recall_mean=("test_top10_recall", "mean"),
            test_top10_lift_mean=("test_top10_lift", "mean"),
            test_positive_mean=("test_positive", "mean"),
            test_n_mean=("test_n", "mean"),
            runs=("run", "count"),
        )
        .reset_index()
        .sort_values(["horizon", "feature_block", "validation_pr_auc_mean"], ascending=[True, True, False])
    )
    leaderboard = _add_uncertainty_and_lift(leaderboard)
    leaderboard.to_csv(out_dir / "survival_leaderboard.csv", index=False)

    # Presentation/dissertation matrix: for each model and horizon, select the
    # best feature block by validation PR-AUC, then report held-out test ROC.
    selected_by_model = (
        leaderboard.sort_values("validation_pr_auc_mean", ascending=False)
        .groupby(["survival_model", "horizon"], as_index=False)
        .head(1)
    )
    matrix = selected_by_model.pivot(index="survival_model", columns="horizon", values="test_roc_auc_mean")
    horizons = sorted(matrix.columns)
    matrix = matrix[horizons].rename(columns={h: f"h{int(h)}" for h in horizons})
    horizon_cols = [f"h{int(h)}" for h in horizons]
    matrix["mean"] = matrix[horizon_cols].mean(axis=1)
    matrix = matrix.sort_values("mean", ascending=False).round(3).reset_index()
    dissertation = out_dir / "dissertation"
    dissertation.mkdir(exist_ok=True)
    matrix.to_csv(dissertation / "table_survival_roc.csv", index=False)

    best_survival = (
        leaderboard.sort_values("validation_pr_auc_mean", ascending=False)
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
    )
    comparison_rows = []
    binary_path = out_dir / "model_leaderboard.csv"
    ensemble_path = out_dir / "ensemble_summary.csv"
    binary = pd.read_csv(binary_path) if binary_path.exists() else None
    ensemble = pd.read_csv(ensemble_path) if ensemble_path.exists() else None
    for _, surv in best_survival.iterrows():
        row = {
            "horizon": int(surv["horizon"]),
            "survival_model": surv["survival_model"],
            "survival_block": surv["feature_block"],
            "survival_validation_pr_auc": surv["validation_pr_auc_mean"],
            "survival_test_roc_auc": surv["test_roc_auc_mean"],
            "survival_test_pr_auc": surv["test_pr_auc_mean"],
            "survival_test_top5_recall": surv["test_top5_recall_mean"],
        }
        if binary is not None:
            b = (
                binary[binary.horizon.eq(surv["horizon"])]
                .sort_values("validation_pr_auc_mean", ascending=False)
                .head(1)
                .iloc[0]
            )
            row.update(
                {
                    "binary_model": b["model"],
                    "binary_block": b["feature_block"],
                    "binary_validation_pr_auc": b["validation_pr_auc_mean"],
                    "binary_test_roc_auc": b["test_roc_auc_mean"],
                    "binary_test_pr_auc": b["test_pr_auc_mean"],
                    "binary_test_top5_recall": b["test_top5_recall_mean"],
                    "survival_minus_binary_roc_auc": surv["test_roc_auc_mean"] - b["test_roc_auc_mean"],
                    "survival_minus_binary_pr_auc": surv["test_pr_auc_mean"] - b["test_pr_auc_mean"],
                }
            )
        if ensemble is not None:
            e = (
                ensemble[ensemble.horizon.eq(surv["horizon"])]
                .sort_values("validation_pr_auc_mean", ascending=False)
                .head(1)
                .iloc[0]
            )
            row.update(
                {
                    "ensemble_model": e["ensemble"],
                    "ensemble_block": e["feature_block"],
                    "ensemble_validation_pr_auc": e["validation_pr_auc_mean"],
                    "ensemble_test_roc_auc": e["test_roc_auc_mean"],
                    "ensemble_test_pr_auc": e["test_pr_auc_mean"],
                    "ensemble_test_top5_recall": e["test_top5_recall_mean"],
                    "survival_minus_ensemble_roc_auc": surv["test_roc_auc_mean"] - e["test_roc_auc_mean"],
                    "survival_minus_ensemble_pr_auc": surv["test_pr_auc_mean"] - e["test_pr_auc_mean"],
                }
            )
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(out_dir / "survival_vs_binary.csv", index=False)
    comparison.to_csv(dissertation / "survival_vs_binary.csv", index=False)

    _write_survival_quality_checks(out_dir, runs, leaderboard)
    _write_survival_readme(out_dir, leaderboard, comparison)


def _write_survival_quality_checks(out_dir: Path, runs: pd.DataFrame, leaderboard: pd.DataFrame) -> None:
    """Write machine-readable completion checks for the survival benchmark."""

    expected_rows = None
    metadata_path = out_dir / "survival_run_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        expected_rows = (
            len(metadata["models"])
            * len(metadata["feature_blocks"])
            * int(metadata["runs"])
            * len(metadata["horizons"])
        )

    grouped_runs = runs.groupby(["feature_block", "survival_model", "horizon"]).size()
    checks = {
        "actual_survival_rows": int(len(runs)),
        "expected_survival_rows": int(expected_rows) if expected_rows is not None else None,
        "all_survival_rows_complete": bool(expected_rows is not None and len(runs) == expected_rows),
        "runs_per_model_block_horizon_min": int(grouped_runs.min()) if len(grouped_runs) else 0,
        "runs_per_model_block_horizon_max": int(grouped_runs.max()) if len(grouped_runs) else 0,
        "validation_pr_auc_nan": int(runs["validation_pr_auc"].isna().sum()),
        "test_pr_auc_nan": int(runs["test_pr_auc"].isna().sum()),
        "test_roc_auc_nan": int(runs["test_roc_auc"].isna().sum()),
        "test_topk_metric_nan": int(
            runs[["test_top1_recall", "test_top5_recall", "test_top10_recall"]].isna().sum().sum()
        ),
        "survival_leaderboard_rows": int(len(leaderboard)),
        "survival_leaderboard_nan": int(leaderboard.isna().sum().sum()),
        "table_survival_roc_file_exists": bool((out_dir / "dissertation" / "table_survival_roc.csv").exists()),
    }
    (out_dir / "survival_quality_checks.json").write_text(json.dumps(checks, indent=2) + "\n")


def _write_survival_readme(out_dir: Path, leaderboard: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Write a concise methods/results note for the survival benchmark."""

    best = (
        leaderboard.sort_values("validation_pr_auc_mean", ascending=False)
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
    )
    lines = [
        "# Discrete-Time Survival Benchmark",
        "",
        "Generated by `survival_benchmark.py`.",
        "",
        "## Method",
        "- Fits discrete-time hazard models on person-period rows.",
        "- Converts hazards to cumulative horizon risk: `1 - product(1 - hazard_j)`.",
        "- Uses the same chronological train/calibration/validation/test windows as the main benchmark.",
        "- Hazard calibration and horizon-specific cumulative-risk calibration use calibration years only.",
        "- Model/feature-block selection uses validation PR-AUC; test metrics are final held-out evidence.",
        "",
        "## Best Survival System by Horizon",
    ]
    for r in best.itertuples(index=False):
        lines.append(
            f"- h{int(r.horizon)}: `{r.survival_model}` on `{r.feature_block}` "
            f"ROC-AUC={r.test_roc_auc_mean:.3f}, PR-AUC={r.test_pr_auc_mean:.3f}."
        )
    if not comparison.empty and "survival_minus_binary_roc_auc" in comparison.columns:
        lines += [
            "",
            "## Comparison with Binary Benchmark",
            "- Positive deltas mean the survival system is better; negative deltas mean the validation-selected binary benchmark is better.",
        ]
        for r in comparison.itertuples(index=False):
            lines.append(
                f"- h{int(r.horizon)}: survival minus binary ROC-AUC={r.survival_minus_binary_roc_auc:+.3f}, "
                f"PR-AUC={r.survival_minus_binary_pr_auc:+.3f}."
            )
    lines += [
        "",
        "## Files",
        "- `survival_model_runs.csv`: per-run, per-horizon survival metrics.",
        "- `survival_leaderboard.csv`: aggregated survival leaderboard.",
        "- `survival_vs_binary.csv`: validation-selected survival vs binary/ensemble comparison.",
        "- `survival_calibration_curve_points.csv`: calibration-curve bins for survival risk scores.",
        "- `dissertation/table_survival_roc.csv`: model-by-horizon ROC matrix.",
    ]
    (out_dir / "SURVIVAL_README.md").write_text("\n".join(lines) + "\n")


def run(args: argparse.Namespace) -> None:
    """Run the discrete-time survival benchmark."""

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models = _resolve_list(args.models, SURVIVAL_MODEL_ALIASES)
    feature_blocks = _resolve_list(args.feature_blocks, {}, set(FEATURE_BLOCKS))
    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    max_horizon = max(horizons)

    from datetime import datetime

    metadata = SurvivalMetadata(
        data=str(args.data),
        output_dir=str(out_dir),
        models=models,
        feature_blocks=feature_blocks,
        horizons=horizons,
        runs=args.runs,
        estimators=args.estimators,
        seed=args.seed,
        max_horizon=max_horizon,
        false_negative_cost=args.false_negative_cost,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        censoring=args.censoring,
        origin_split=args.origin_split,
    )
    (out_dir / "survival_run_metadata.json").write_text(json.dumps(asdict(metadata), indent=2) + "\n")

    df = load_dataset(args.data)
    if args.macro_path and args.macro_path.exists():
        macro = pd.read_csv(args.macro_path)
    else:
        macro, _dictionary = build_macro_features(args.cache_dir, args.refresh_macro)
    macro_1999_2018 = macro[(macro["year"] >= 1999) & (macro["year"] <= 2018)]
    macro_cols = ["year", *[c for c in MACRO_FEATURES if c in macro_1999_2018.columns]]
    if macro_1999_2018[macro_cols].isna().sum().sum() > 0:
        raise ValueError("FRED macro features contain missing values for 1999-2018.")
    features_df, feature_summary = build_feature_frame(df, macro)
    feature_summary.to_csv(out_dir / "survival_feature_block_summary.csv", index=False)

    runs_path = out_dir / "survival_model_runs.csv"
    curves_path = out_dir / "survival_calibration_curve_points.csv"
    if not args.resume:
        for path in [runs_path, curves_path]:
            if path.exists():
                path.unlink()

    completed = _completed_survival_keys(runs_path) if args.resume else set()
    for block in feature_blocks:
        features = [f for f in FEATURE_BLOCKS[block] if f in features_df.columns]
        if not features:
            raise ValueError(f"Feature block {block} has no available features.")
        if args.origin_split == "legacy":
            person_period, hazard_y = build_person_period_frame(
                features_df, features, max_horizon, censoring=args.censoring
            )
        else:
            # Matched frames depend only on (block, horizon); build once per
            # block instead of once per model/run.
            matched_frames = {}
            for horizon in horizons:
                samples, _y, _masks = _origin_split_data(features_df, horizon, args.censoring)
                matched_frames[horizon] = build_person_period_frame_matched(
                    samples, features, horizon, censoring=args.censoring
                )
        for model_name in models:
            for run_id in range(args.runs):
                key = (block, model_name, run_id)
                if key in completed:
                    continue
                print(f"[survival block={block} model={model_name}] run {run_id + 1}/{args.runs}", flush=True)
                if args.origin_split == "matched":
                    # One hazard fit per horizon, trained/calibrated/selected on
                    # person-period rows from exactly the binary task's origins.
                    for horizon in horizons:
                        person_period, hazard_y = matched_frames[horizon]
                        model, pre, hazard_cal, hazard_kind, split_stats, fit_seconds = _fit_one_survival_model(
                            person_period,
                            hazard_y,
                            features,
                            model_name,
                            run_id,
                            args.seed,
                            args.estimators,
                            args.n_jobs,
                        )
                        rows, curve_rows = _evaluate_survival_model(
                            model,
                            pre,
                            hazard_cal,
                            hazard_kind,
                            features_df,
                            features,
                            model_name,
                            block,
                            run_id,
                            args.seed,
                            [horizon],
                            split_stats,
                            fit_seconds,
                            args.false_negative_cost,
                            censoring=args.censoring,
                        )
                        _append_csv(runs_path, rows)
                        _append_csv(curves_path, curve_rows)
                else:
                    model, pre, hazard_cal, hazard_kind, split_stats, fit_seconds = _fit_one_survival_model(
                        person_period,
                        hazard_y,
                        features,
                        model_name,
                        run_id,
                        args.seed,
                        args.estimators,
                        args.n_jobs,
                    )
                    rows, curve_rows = _evaluate_survival_model(
                        model,
                        pre,
                        hazard_cal,
                        hazard_kind,
                        features_df,
                        features,
                        model_name,
                        block,
                        run_id,
                        args.seed,
                        horizons,
                        split_stats,
                        fit_seconds,
                        args.false_negative_cost,
                        censoring=args.censoring,
                    )
                    _append_csv(runs_path, rows)
                    _append_csv(curves_path, curve_rows)
                summarize_survival_outputs(out_dir)
                completed.add(key)
    summarize_survival_outputs(out_dir)
    print(f"Saved survival benchmark to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    """Create command-line parser."""

    parser = argparse.ArgumentParser(description="Discrete-time survival benchmark for bankruptcy early warning.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    parser.add_argument("--macro-path", type=Path, default=Path("results/research_horizon_ensemble_main/fred_macro_annual.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    parser.add_argument("--refresh-macro", action="store_true")
    parser.add_argument("--models", default="survival5")
    parser.add_argument("--feature-blocks", default="raw_ratios_temporal,full_macro")
    parser.add_argument("--horizons", default="1,2,3,4,5")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--false-negative-cost", type=float, default=10.0)
    parser.add_argument(
        "--censoring",
        choices=["naive", "aware"],
        default="naive",
        help=(
            "naive: legacy risk sets that keep alive firms at risk after their final panel year; "
            "aware: censor person-period rows (and origin labels) at the firm's last observed year."
        ),
    )
    parser.add_argument(
        "--origin-split",
        choices=["legacy", "matched"],
        default="legacy",
        help=(
            "legacy: one hazard model split by period year (trains on origins up to 2008 for every horizon); "
            "matched: one hazard model per horizon, trained/calibrated/selected on the binary task's exact origin splits."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
