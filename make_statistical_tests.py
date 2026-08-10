#!/usr/bin/env python3
"""Generate statistical tests and robustness tables for the dissertation.

The main benchmark already stores per-run metrics for every classical model,
ensemble, and sequence model.  This script converts those repeated-run outputs
into dissertation-ready evidence:

- paired run-level tests for headline comparisons;
- bootstrap confidence intervals for metric improvements;
- feature-block and ensemble-family robustness tables;
- model-rank stability tables across horizons and feature blocks.

Important limitation: the saved artifacts contain run-level metrics, not the
per-company prediction vectors.  These are therefore paired run-level tests
over repeated undersampling seeds, not DeLong tests over individual ROC curves.
The script states that limitation in the generated README so the statistical
claims stay honest.
"""

from __future__ import annotations

import argparse
import itertools
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


HIGHER_IS_BETTER = {
    "test_roc_auc": True,
    "test_pr_auc": True,
    "test_pr_auc_ap_lift": True,
    "test_top5_recall": True,
    "test_top10_recall": True,
    "test_brier": False,
    "test_ece": False,
    "test_cost_weighted_error": False,
}

TEST_METRICS = list(HIGHER_IS_BETTER)

SUMMARY_COLUMNS = [
    "validation_pr_auc_mean",
    "test_roc_auc_mean",
    "test_pr_auc_mean",
    "test_pr_auc_ap_lift_mean",
    "test_top5_recall_mean",
    "test_top10_recall_mean",
    "test_brier_mean",
    "test_ece_mean",
]


def _add_run_level_derivatives(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived metrics that are needed for paired tests."""

    out = df.copy()
    if "test_pr_auc_ap_lift" not in out.columns and {"test_pr_auc", "test_positive", "test_n"}.issubset(out.columns):
        prevalence = out["test_positive"] / out["test_n"]
        out["test_pr_auc_ap_lift"] = out["test_pr_auc"] / prevalence.replace(0, np.nan)
    return out


def _selection_metric(df: pd.DataFrame) -> str:
    """Use validation PR-AUC for honest model/configuration selection."""

    if "validation_pr_auc_mean" in df.columns:
        return "validation_pr_auc_mean"
    return "test_roc_auc_mean"


def _best_by_validation(df: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """Pick one row per group by the pre-test selection metric."""

    metric = _selection_metric(df)
    return df.sort_values(metric, ascending=False).groupby(group, as_index=False).head(1)


def _stable_seed(*parts: object) -> int:
    """Create a deterministic RNG seed from comparison identifiers."""

    text = "|".join(str(p) for p in parts)
    return zlib.adler32(text.encode("utf-8")) & 0xFFFFFFFF


def _bootstrap_ci(values: np.ndarray, seed: int, samples: int) -> tuple[float, float]:
    """Return a percentile bootstrap CI for the mean improvement."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def _signflip_p_value(values: np.ndarray, seed: int, samples: int = 100_000) -> float:
    """Two-sided paired randomization test using sign flips.

    For the small repeated-run counts in this project (5 or 10), the exact test
    is cheap.  A Monte Carlo fallback is kept for completeness.
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    values = values[np.abs(values) > 1e-15]
    n = len(values)
    if n == 0:
        return 1.0

    observed = abs(values.mean())
    if n <= 20:
        means = []
        for signs in itertools.product([-1.0, 1.0], repeat=n):
            means.append(abs((values * np.asarray(signs)).mean()))
        return float(np.mean(np.asarray(means) >= observed - 1e-15))

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(samples, n), replace=True)
    means = abs((signs * values).mean(axis=1))
    return float(np.mean(means >= observed - 1e-15))


def _paired_t_p_value(values: np.ndarray) -> float:
    """Two-sided paired t-test of mean improvement against zero."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2 or np.nanstd(values, ddof=1) == 0:
        return 1.0 if np.allclose(values, 0) else 0.0
    return float(stats.ttest_1samp(values, popmean=0.0).pvalue)


def _cohen_dz(values: np.ndarray) -> float:
    """Standardized paired effect size: mean(diff) / sd(diff)."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan")
    sd = values.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(values.mean() / sd)


def _bh_q_values(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg false-discovery-rate adjustment."""

    p = p_values.astype(float)
    q = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if valid.empty:
        return q

    order = valid.sort_values().index
    ranked = valid.loc[order].to_numpy()
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q.loc[order] = np.clip(adjusted, 0.0, 1.0)
    return q


def _filter_config(runs: pd.DataFrame, row: pd.Series, name_col: str) -> pd.DataFrame:
    """Return the raw per-run rows matching one selected leaderboard row."""

    mask = (
        (runs["horizon"] == row["horizon"])
        & (runs["feature_block"] == row["feature_block"])
        & (runs[name_col] == row[name_col])
    )
    if "label_strategy" in row.index and "label_strategy" in runs.columns:
        mask &= runs["label_strategy"] == row["label_strategy"]
    return runs.loc[mask].copy()


def _description(row: pd.Series, name_col: str) -> str:
    """Human-readable config label for CSV tables."""

    return f"{row[name_col]} | {row['feature_block']}"


def _paired_test_row(
    comparison_type: str,
    horizon: int,
    candidate_label: str,
    baseline_label: str,
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    metric: str,
    bootstrap_samples: int,
    notes: str = "",
) -> dict[str, object]:
    """Build one paired statistical-test row for one metric."""

    paired = candidate[["run", metric]].merge(
        baseline[["run", metric]],
        on="run",
        suffixes=("_candidate", "_baseline"),
        how="inner",
    )
    if paired.empty:
        return {
            "comparison_type": comparison_type,
            "horizon": horizon,
            "metric": metric,
            "candidate": candidate_label,
            "baseline": baseline_label,
            "higher_is_better": HIGHER_IS_BETTER[metric],
            "n_pairs": 0,
            "notes": "no common run ids",
        }

    raw_diff = paired[f"{metric}_candidate"] - paired[f"{metric}_baseline"]
    sign = 1.0 if HIGHER_IS_BETTER[metric] else -1.0
    improvement = sign * raw_diff.to_numpy(dtype=float)
    seed = _stable_seed(comparison_type, horizon, candidate_label, baseline_label, metric)
    ci_low, ci_high = _bootstrap_ci(improvement, seed=seed, samples=bootstrap_samples)
    t_p = _paired_t_p_value(improvement)
    signflip_p = _signflip_p_value(improvement, seed=seed)
    mean_improvement = float(np.nanmean(improvement))
    mean_diff = float(np.nanmean(raw_diff))

    if mean_improvement > 0 and ci_low > 0:
        conclusion = "candidate better"
    elif mean_improvement < 0 and ci_high < 0:
        conclusion = "baseline better"
    else:
        conclusion = "inconclusive"

    return {
        "comparison_type": comparison_type,
        "horizon": horizon,
        "metric": metric,
        "candidate": candidate_label,
        "baseline": baseline_label,
        "higher_is_better": HIGHER_IS_BETTER[metric],
        "n_pairs": int(len(paired)),
        "candidate_mean": float(paired[f"{metric}_candidate"].mean()),
        "baseline_mean": float(paired[f"{metric}_baseline"].mean()),
        "mean_raw_difference_candidate_minus_baseline": mean_diff,
        "mean_improvement_positive_favors_candidate": mean_improvement,
        "bootstrap_ci95_low_improvement": ci_low,
        "bootstrap_ci95_high_improvement": ci_high,
        "paired_t_p_value": t_p,
        "signflip_p_value": signflip_p,
        "cohen_dz_improvement": _cohen_dz(improvement),
        "conclusion_from_bootstrap_ci": conclusion,
        "notes": notes,
    }


def _comparison_rows(
    comparison_type: str,
    horizon: int,
    candidate_label: str,
    baseline_label: str,
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    bootstrap_samples: int,
    notes: str = "",
) -> list[dict[str, object]]:
    """Build test rows for all metrics available in both run tables."""

    rows = []
    for metric in TEST_METRICS:
        if metric not in candidate.columns or metric not in baseline.columns:
            continue
        rows.append(
            _paired_test_row(
                comparison_type,
                horizon,
                candidate_label,
                baseline_label,
                candidate,
                baseline,
                metric,
                bootstrap_samples,
                notes,
            )
        )
    return rows


def _headline_tests(
    model_runs: pd.DataFrame,
    model_lb: pd.DataFrame,
    ensemble_runs: pd.DataFrame,
    ensemble_lb: pd.DataFrame,
    sequence_runs: pd.DataFrame,
    sequence_lb: pd.DataFrame,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    """Compare the validation-selected headline systems per horizon."""

    rows: list[dict[str, object]] = []
    best_single = _best_by_validation(model_lb, ["horizon"])
    best_ensemble = _best_by_validation(ensemble_lb, ["horizon"])
    best_deep = _best_by_validation(sequence_lb, ["horizon"])

    for horizon in sorted(best_single["horizon"].unique()):
        single_row = best_single[best_single.horizon == horizon].iloc[0]
        ensemble_row = best_ensemble[best_ensemble.horizon == horizon].iloc[0]
        deep_row = best_deep[best_deep.horizon == horizon].iloc[0]

        single = _filter_config(model_runs, single_row, "model")
        ensemble = _filter_config(ensemble_runs, ensemble_row, "ensemble")
        deep = _filter_config(sequence_runs, deep_row, "model")

        rows.extend(
            _comparison_rows(
                "best_ensemble_vs_best_single",
                int(horizon),
                _description(ensemble_row, "ensemble"),
                _description(single_row, "model"),
                ensemble,
                single,
                bootstrap_samples,
                "Both systems selected by validation PR-AUC; paired by common run id.",
            )
        )
        rows.extend(
            _comparison_rows(
                "best_classical_vs_best_deep_sequence",
                int(horizon),
                _description(single_row, "model"),
                _description(deep_row, "model"),
                single,
                deep,
                bootstrap_samples,
                "Classical and deep systems are paired on common run ids (both use 10 runs).",
            )
        )
        rows.extend(
            _comparison_rows(
                "best_ensemble_vs_best_deep_sequence",
                int(horizon),
                _description(ensemble_row, "ensemble"),
                _description(deep_row, "model"),
                ensemble,
                deep,
                bootstrap_samples,
                "Classical and deep systems are paired on common run ids (both use 10 runs).",
            )
        )
    return rows


def _survival_tests(
    model_runs: pd.DataFrame,
    model_lb: pd.DataFrame,
    ensemble_runs: pd.DataFrame,
    ensemble_lb: pd.DataFrame,
    survival_runs: pd.DataFrame,
    survival_lb: pd.DataFrame,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    """Compare validation-selected survival systems with binary benchmarks."""

    rows: list[dict[str, object]] = []
    best_single = _best_by_validation(model_lb, ["horizon"])
    best_ensemble = _best_by_validation(ensemble_lb, ["horizon"])
    best_survival = _best_by_validation(survival_lb, ["horizon"])

    for horizon in sorted(best_survival["horizon"].unique()):
        survival_row = best_survival[best_survival.horizon == horizon].iloc[0]
        single_row = best_single[best_single.horizon == horizon].iloc[0]
        ensemble_row = best_ensemble[best_ensemble.horizon == horizon].iloc[0]

        survival = _filter_config(survival_runs, survival_row, "survival_model")
        single = _filter_config(model_runs, single_row, "model")
        ensemble = _filter_config(ensemble_runs, ensemble_row, "ensemble")
        survival_label = _description(survival_row, "survival_model")

        rows.extend(
            _comparison_rows(
                "best_survival_vs_best_binary_single",
                int(horizon),
                survival_label,
                _description(single_row, "model"),
                survival,
                single,
                bootstrap_samples,
                "Both systems selected by validation PR-AUC; paired by common run id.",
            )
        )
        rows.extend(
            _comparison_rows(
                "best_survival_vs_best_ensemble",
                int(horizon),
                survival_label,
                _description(ensemble_row, "ensemble"),
                survival,
                ensemble,
                bootstrap_samples,
                "Both systems selected by validation PR-AUC; paired by common run id.",
            )
        )
    return rows


def _feature_block_tests(
    model_runs: pd.DataFrame,
    model_lb: pd.DataFrame,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    """Compare validation-selected feature blocks against raw and increments."""

    rows: list[dict[str, object]] = []
    selected = _best_by_validation(model_lb, ["horizon", "feature_block"])
    increments = [
        ("raw_ratios", "raw"),
        ("raw_ratios_temporal", "raw_ratios"),
        ("raw_ratios_temporal_industry", "raw_ratios_temporal"),
        ("full_macro", "raw_ratios_temporal_industry"),
    ]

    for horizon in sorted(selected["horizon"].unique()):
        sub = selected[selected.horizon == horizon]
        raw_row = sub[sub.feature_block == "raw"].iloc[0]
        raw_runs = _filter_config(model_runs, raw_row, "model")

        for _, candidate_row in sub.iterrows():
            if candidate_row["feature_block"] == "raw":
                continue
            candidate_runs = _filter_config(model_runs, candidate_row, "model")
            rows.extend(
                _comparison_rows(
                    "feature_block_vs_raw",
                    int(horizon),
                    _description(candidate_row, "model"),
                    _description(raw_row, "model"),
                    candidate_runs,
                    raw_runs,
                    bootstrap_samples,
                    "Best model within each feature block selected by validation PR-AUC.",
                )
            )

        for candidate_block, baseline_block in increments:
            if candidate_block not in set(sub["feature_block"]) or baseline_block not in set(sub["feature_block"]):
                continue
            candidate_row = sub[sub.feature_block == candidate_block].iloc[0]
            baseline_row = sub[sub.feature_block == baseline_block].iloc[0]
            rows.extend(
                _comparison_rows(
                    "feature_block_incremental",
                    int(horizon),
                    _description(candidate_row, "model"),
                    _description(baseline_row, "model"),
                    _filter_config(model_runs, candidate_row, "model"),
                    _filter_config(model_runs, baseline_row, "model"),
                    bootstrap_samples,
                    f"Incremental feature-block step: {candidate_block} vs {baseline_block}.",
                )
            )
    return rows


def _ensemble_family_tests(
    ensemble_runs: pd.DataFrame,
    ensemble_lb: pd.DataFrame,
    bootstrap_samples: int,
) -> list[dict[str, object]]:
    """Compare each selective ensemble family with all-20 soft voting."""

    rows: list[dict[str, object]] = []
    selected = _best_by_validation(ensemble_lb, ["horizon", "ensemble"])
    for horizon in sorted(selected["horizon"].unique()):
        sub = selected[selected.horizon == horizon]
        if "all20_soft_voting" not in set(sub["ensemble"]):
            continue
        baseline_row = sub[sub.ensemble == "all20_soft_voting"].iloc[0]
        baseline_runs = _filter_config(ensemble_runs, baseline_row, "ensemble")
        for _, candidate_row in sub.iterrows():
            if candidate_row["ensemble"] == "all20_soft_voting":
                continue
            rows.extend(
                _comparison_rows(
                    "selective_ensemble_vs_all20",
                    int(horizon),
                    _description(candidate_row, "ensemble"),
                    _description(baseline_row, "ensemble"),
                    _filter_config(ensemble_runs, candidate_row, "ensemble"),
                    baseline_runs,
                    bootstrap_samples,
                    "Each ensemble family uses its validation-selected feature block.",
                )
            )
    return rows


def _apply_multiple_testing(tests: pd.DataFrame) -> pd.DataFrame:
    """Add q-values and significance flags to a long-form test table."""

    out = tests.copy()
    out["primary_p_value"] = out["paired_t_p_value"]
    out["q_value_bh_global"] = _bh_q_values(out["primary_p_value"])
    out["significant_primary_p05"] = out["primary_p_value"] < 0.05
    out["significant_bh_q05"] = out["q_value_bh_global"] < 0.05
    return out


def _merge_metric_p_values(summary: pd.DataFrame, tests: pd.DataFrame, comparison_type: str, metric: str) -> pd.DataFrame:
    """Attach selected p-values/CI labels to a robustness summary table."""

    cols = [
        "horizon",
        "candidate",
        "baseline",
        "primary_p_value",
        "q_value_bh_global",
        "mean_improvement_positive_favors_candidate",
        "bootstrap_ci95_low_improvement",
        "bootstrap_ci95_high_improvement",
        "conclusion_from_bootstrap_ci",
    ]
    sub = tests[(tests.comparison_type == comparison_type) & (tests.metric == metric)][cols].copy()
    sub = sub.rename(
        columns={
            "primary_p_value": f"{metric}_p_value",
            "q_value_bh_global": f"{metric}_q_value_bh_global",
            "mean_improvement_positive_favors_candidate": f"{metric}_improvement",
            "bootstrap_ci95_low_improvement": f"{metric}_ci95_low_improvement",
            "bootstrap_ci95_high_improvement": f"{metric}_ci95_high_improvement",
            "conclusion_from_bootstrap_ci": f"{metric}_conclusion",
        }
    )
    return summary.merge(sub, on=["horizon", "candidate", "baseline"], how="left")


def _feature_block_summary(model_lb: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    """Feature-block robustness table with deltas against raw."""

    selected = _best_by_validation(model_lb, ["horizon", "feature_block"]).copy()
    selected["candidate"] = selected.apply(lambda r: _description(r, "model"), axis=1)
    raw = selected[selected.feature_block == "raw"][
        ["horizon", "candidate", *SUMMARY_COLUMNS]
    ].rename(
        columns={
            "candidate": "baseline",
            **{col: f"raw_{col}" for col in SUMMARY_COLUMNS},
        }
    )
    summary = selected.merge(raw, on="horizon", how="left")
    summary = summary[summary.feature_block != "raw"].copy()
    for col in SUMMARY_COLUMNS:
        if col in summary.columns and f"raw_{col}" in summary.columns:
            summary[f"{col}_minus_raw"] = summary[col] - summary[f"raw_{col}"]
    summary = _merge_metric_p_values(summary, tests, "feature_block_vs_raw", "test_roc_auc")
    summary = _merge_metric_p_values(summary, tests, "feature_block_vs_raw", "test_pr_auc")
    keep = [
        "horizon",
        "feature_block",
        "model",
        "candidate",
        "baseline",
        *SUMMARY_COLUMNS,
        "test_roc_auc_mean_minus_raw",
        "test_pr_auc_mean_minus_raw",
        "test_top5_recall_mean_minus_raw",
        "test_roc_auc_p_value",
        "test_roc_auc_q_value_bh_global",
        "test_roc_auc_improvement",
        "test_roc_auc_ci95_low_improvement",
        "test_roc_auc_ci95_high_improvement",
        "test_roc_auc_conclusion",
        "test_pr_auc_p_value",
        "test_pr_auc_q_value_bh_global",
        "test_pr_auc_improvement",
        "test_pr_auc_ci95_low_improvement",
        "test_pr_auc_ci95_high_improvement",
        "test_pr_auc_conclusion",
    ]
    return summary[[c for c in keep if c in summary.columns]].sort_values(["horizon", "feature_block"])


def _ensemble_summary(ensemble_lb: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    """Ensemble-family robustness table with deltas against all-20 voting."""

    selected = _best_by_validation(ensemble_lb, ["horizon", "ensemble"]).copy()
    selected["candidate"] = selected.apply(lambda r: _description(r, "ensemble"), axis=1)
    all20 = selected[selected.ensemble == "all20_soft_voting"][
        ["horizon", "candidate", *SUMMARY_COLUMNS]
    ].rename(
        columns={
            "candidate": "baseline",
            **{col: f"all20_{col}" for col in SUMMARY_COLUMNS},
        }
    )
    summary = selected.merge(all20, on="horizon", how="left")
    summary = summary[summary.ensemble != "all20_soft_voting"].copy()
    for col in SUMMARY_COLUMNS:
        if col in summary.columns and f"all20_{col}" in summary.columns:
            summary[f"{col}_minus_all20"] = summary[col] - summary[f"all20_{col}"]
    summary = _merge_metric_p_values(summary, tests, "selective_ensemble_vs_all20", "test_roc_auc")
    summary = _merge_metric_p_values(summary, tests, "selective_ensemble_vs_all20", "test_pr_auc")
    keep = [
        "horizon",
        "ensemble",
        "feature_block",
        "candidate",
        "baseline",
        *SUMMARY_COLUMNS,
        "test_roc_auc_mean_minus_all20",
        "test_pr_auc_mean_minus_all20",
        "test_top5_recall_mean_minus_all20",
        "test_roc_auc_p_value",
        "test_roc_auc_q_value_bh_global",
        "test_roc_auc_improvement",
        "test_roc_auc_ci95_low_improvement",
        "test_roc_auc_ci95_high_improvement",
        "test_roc_auc_conclusion",
        "test_pr_auc_p_value",
        "test_pr_auc_q_value_bh_global",
        "test_pr_auc_improvement",
        "test_pr_auc_ci95_low_improvement",
        "test_pr_auc_ci95_high_improvement",
        "test_pr_auc_conclusion",
    ]
    return summary[[c for c in keep if c in summary.columns]].sort_values(["horizon", "ensemble"])


def _family_summary(
    model_lb: pd.DataFrame,
    ensemble_lb: pd.DataFrame,
    sequence_lb: pd.DataFrame,
    survival_lb: pd.DataFrame | None,
    tests: pd.DataFrame,
) -> pd.DataFrame:
    """Headline family robustness table: single, ensemble, and sequence."""

    single = _best_by_validation(model_lb, ["horizon"]).copy()
    single["family"] = "classical_single"
    single["name"] = single["model"]
    ensemble = _best_by_validation(ensemble_lb, ["horizon"]).copy()
    ensemble["family"] = "ensemble"
    ensemble["name"] = ensemble["ensemble"]
    sequence = _best_by_validation(sequence_lb, ["horizon"]).copy()
    sequence["family"] = "deep_sequence"
    sequence["name"] = sequence["model"]
    frames = [single, ensemble, sequence]
    if survival_lb is not None:
        survival = _best_by_validation(survival_lb, ["horizon"]).copy()
        survival["family"] = "discrete_time_survival"
        survival["name"] = survival["survival_model"]
        frames.append(survival)

    cols = ["horizon", "family", "name", "feature_block", *SUMMARY_COLUMNS]
    # Classical and ensemble summaries already contain the full summary column
    # set.  Older sequence leaderboards may omit top-10 recall, so reindexing
    # keeps the cross-family table rectangular without forcing a refit.
    for frame in frames:
        for col in cols:
            if col not in frame.columns:
                frame[col] = np.nan
    out = pd.concat([frame[cols] for frame in frames], ignore_index=True)
    return out.sort_values(["horizon", "family"])


def _rank_stability(model_lb: pd.DataFrame) -> pd.DataFrame:
    """Measure how stable each classical model's rank is across tasks."""

    ranked = model_lb.copy()
    ranked["validation_pr_auc_rank"] = ranked.groupby(["horizon", "feature_block"])["validation_pr_auc_mean"].rank(
        ascending=False,
        method="min",
    )
    ranked["test_roc_auc_rank"] = ranked.groupby(["horizon", "feature_block"])["test_roc_auc_mean"].rank(
        ascending=False,
        method="min",
    )
    ranked["test_pr_auc_rank"] = ranked.groupby(["horizon", "feature_block"])["test_pr_auc_mean"].rank(
        ascending=False,
        method="min",
    )
    return (
        ranked.groupby("model")
        .agg(
            tasks=("model", "count"),
            validation_pr_auc_rank_mean=("validation_pr_auc_rank", "mean"),
            validation_pr_auc_rank_std=("validation_pr_auc_rank", "std"),
            test_roc_auc_rank_mean=("test_roc_auc_rank", "mean"),
            test_roc_auc_rank_std=("test_roc_auc_rank", "std"),
            test_pr_auc_rank_mean=("test_pr_auc_rank", "mean"),
            test_pr_auc_rank_std=("test_pr_auc_rank", "std"),
            top1_test_roc_count=("test_roc_auc_rank", lambda s: int((s == 1).sum())),
            top3_test_roc_count=("test_roc_auc_rank", lambda s: int((s <= 3).sum())),
            mean_test_roc_auc=("test_roc_auc_mean", "mean"),
            mean_test_pr_auc=("test_pr_auc_mean", "mean"),
        )
        .reset_index()
        .sort_values(["test_roc_auc_rank_mean", "validation_pr_auc_rank_mean"])
    )


def _write_readme(out: Path, tests: pd.DataFrame) -> None:
    """Write a concise statistical-methods note for dissertation traceability."""

    headline = tests[tests["comparison_type"].isin(
        [
            "best_ensemble_vs_best_single",
            "best_classical_vs_best_deep_sequence",
            "best_survival_vs_best_binary_single",
            "best_survival_vs_best_ensemble",
            "selective_ensemble_vs_all20",
        ]
    )]
    sig = headline[(headline["metric"] == "test_roc_auc") & (headline["significant_primary_p05"])]
    lines = [
        "# Statistical Tests and Robustness Tables",
        "",
        "These artifacts are generated by `make_statistical_tests.py` from saved per-run metrics.",
        "They do not refit models and they do not modify the PowerPoint deck.",
        "",
        "## Test design",
        "- Selection rule: model, feature-block, ensemble, and sequence configurations are selected by validation PR-AUC.",
        "- Evaluation metric values are taken from the held-out 2015-2018 test split.",
        "- Tests are paired by common repeated-run id / undersampling seed where possible.",
        "- Primary p-value: paired t-test on the run-level improvement.",
        "- Robustness p-value: exact paired sign-flip randomization test.",
        "- Effect interval: percentile bootstrap 95% CI for mean improvement.",
        "- Multiple testing: Benjamini-Hochberg q-values across all generated tests.",
        "",
        "## Important limitation",
        "The benchmark saved run-level metrics, not per-company prediction vectors. Therefore these are repeated-run paired tests, not DeLong ROC tests. For publication, saving prediction vectors would allow per-instance paired tests.",
        "",
        "## Files",
        "- `statistical_tests.csv`: long-form paired tests for all headline, survival, and ablation comparisons.",
        "- `robustness_feature_blocks.csv`: validation-selected feature-block comparison against raw features.",
        "- `robustness_ensemble_families.csv`: selective ensembles compared with all-20 voting.",
        "- `robustness_family_comparison.csv`: selected classical, ensemble, deep-sequence, and survival systems by horizon when available.",
        "- `robustness_model_rank_stability.csv`: stability of classical model ranks across horizons and feature blocks.",
        "",
        "## Quick counts",
        f"- Total generated tests: {len(tests)}.",
        f"- Headline ROC-AUC tests with primary p < 0.05: {len(sig)}.",
    ]
    (out / "STATISTICAL_TESTS_README.md").write_text("\n".join(lines) + "\n")


def build(results_dir: Path, bootstrap_samples: int) -> None:
    """Build all statistical and robustness artifacts."""

    out = results_dir / "dissertation"
    out.mkdir(parents=True, exist_ok=True)

    model_runs = _add_run_level_derivatives(pd.read_csv(results_dir / "all_model_runs.csv"))
    ensemble_runs = _add_run_level_derivatives(pd.read_csv(results_dir / "ensemble_results.csv"))
    sequence_runs = _add_run_level_derivatives(pd.read_csv(results_dir / "sequence_model_runs.csv"))
    model_lb = pd.read_csv(results_dir / "model_leaderboard.csv")
    ensemble_lb = pd.read_csv(results_dir / "ensemble_summary.csv")
    sequence_lb = pd.read_csv(results_dir / "sequence_leaderboard.csv")
    survival_runs = None
    survival_lb = None
    survival_runs_path = results_dir / "survival_model_runs.csv"
    survival_lb_path = results_dir / "survival_leaderboard.csv"
    if survival_runs_path.exists() and survival_lb_path.exists():
        survival_runs = _add_run_level_derivatives(pd.read_csv(survival_runs_path))
        survival_lb = pd.read_csv(survival_lb_path)

    rows: list[dict[str, object]] = []
    rows.extend(_headline_tests(model_runs, model_lb, ensemble_runs, ensemble_lb, sequence_runs, sequence_lb, bootstrap_samples))
    if survival_runs is not None and survival_lb is not None:
        rows.extend(
            _survival_tests(
                model_runs,
                model_lb,
                ensemble_runs,
                ensemble_lb,
                survival_runs,
                survival_lb,
                bootstrap_samples,
            )
        )
    rows.extend(_feature_block_tests(model_runs, model_lb, bootstrap_samples))
    rows.extend(_ensemble_family_tests(ensemble_runs, ensemble_lb, bootstrap_samples))
    tests = _apply_multiple_testing(pd.DataFrame(rows))

    tests.to_csv(out / "statistical_tests.csv", index=False)
    _feature_block_summary(model_lb, tests).to_csv(out / "robustness_feature_blocks.csv", index=False)
    _ensemble_summary(ensemble_lb, tests).to_csv(out / "robustness_ensemble_families.csv", index=False)
    _family_summary(model_lb, ensemble_lb, sequence_lb, survival_lb, tests).to_csv(out / "robustness_family_comparison.csv", index=False)
    _rank_stability(model_lb).to_csv(out / "robustness_model_rank_stability.csv", index=False)
    _write_readme(out, tests)
    print(f"Saved statistical tests and robustness tables to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    build(args.results_dir, args.bootstrap_samples)
