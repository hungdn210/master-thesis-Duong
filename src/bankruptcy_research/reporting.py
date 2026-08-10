"""Result summaries, quality gates, generated README files, and figures.

The experiment runner appends low-level CSV checkpoints after each run.  This
module turns those raw checkpoints into dissertation-ready artifacts:

- leaderboards and ensemble comparisons;
- calibration and top-K summary tables;
- quality gates that make incomplete/leaky-looking runs obvious;
- figures for event rates, PR-AUC, calibration, top-K capture, and SHAP;
- a generated README inside every result directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .labels import build_samples, phase_mask


def _add_uncertainty_and_lift(table: pd.DataFrame) -> pd.DataFrame:
    """Add prevalence-normalised PR-AUC and 95% CIs across repeated runs.

    PR-AUC is not comparable across horizons because the ``within_horizon``
    positive rate (prevalence) grows with the horizon.  ``ap_lift`` divides
    test PR-AUC by the test prevalence so different horizons share a common
    no-skill baseline of 1.0.  Confidence intervals are a normal approximation
    over the repeated undersampling runs (not a test-set bootstrap), so they
    capture run-to-run variability of the estimate.
    """

    if "test_positive_mean" in table and "test_n_mean" in table:
        prevalence = table["test_positive_mean"] / table["test_n_mean"].where(table["test_n_mean"] > 0, np.nan)
        table["test_prevalence"] = prevalence
        table["test_pr_auc_ap_lift_mean"] = table["test_pr_auc_mean"] / prevalence.where(prevalence > 0, np.nan)
    for metric in ["test_roc_auc", "test_pr_auc"]:
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        if mean_col in table and std_col in table and "runs" in table:
            n = table["runs"].clip(lower=1)
            half = 1.96 * table[std_col] / np.sqrt(n)
            half = half.where(table["runs"] > 1, 0.0).fillna(0.0)
            table[f"{metric}_ci95_low"] = table[mean_col] - half
            table[f"{metric}_ci95_high"] = table[mean_col] + half
    return table


def summarize_outputs(out_dir: Path) -> None:
    """Build all derived result tables and figures for a run directory."""

    model_path = out_dir / "all_model_runs.csv"
    ensemble_path = out_dir / "ensemble_results.csv"
    if not model_path.exists():
        return

    # Individual model checkpoint rows are aggregated by label/horizon/block and
    # model name.  Validation metrics are used for selection; test metrics remain
    # final held-out evidence.
    model_runs = pd.read_csv(model_path)
    grouped = ["label_strategy", "horizon", "feature_block", "model"]
    leaderboard = (
        model_runs.groupby(grouped)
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
        .sort_values(["label_strategy", "horizon", "feature_block", "validation_pr_auc_mean"], ascending=[True, True, True, False])
    )
    leaderboard = _add_uncertainty_and_lift(leaderboard)
    leaderboard.to_csv(out_dir / "model_leaderboard.csv", index=False)

    # Best single models are selected using validation PR-AUC, not test PR-AUC.
    best_single = (
        leaderboard.sort_values(["label_strategy", "horizon", "feature_block", "validation_pr_auc_mean"], ascending=[True, True, True, False])
        .groupby(["label_strategy", "horizon", "feature_block"], as_index=False)
        .head(1)
    )
    best_single.to_csv(out_dir / "best_single_models.csv", index=False)

    # These two lists become standalone CSVs that combine model and ensemble
    # systems into common table formats for dissertation reporting.
    topk_rows = []
    calibration_summary_rows = []
    for _, row in leaderboard.iterrows():
        topk_rows.append(
            {
                "system": "model",
                "name": row["model"],
                "label_strategy": row["label_strategy"],
                "horizon": row["horizon"],
                "feature_block": row["feature_block"],
                "test_top1_recall_mean": row["test_top1_recall_mean"],
                "test_top1_lift_mean": row["test_top1_lift_mean"],
                "test_top5_recall_mean": row["test_top5_recall_mean"],
                "test_top5_lift_mean": row["test_top5_lift_mean"],
                "test_top10_recall_mean": row["test_top10_recall_mean"],
                "test_top10_lift_mean": row["test_top10_lift_mean"],
                "test_pr_auc_mean": row["test_pr_auc_mean"],
                "validation_pr_auc_mean": row["validation_pr_auc_mean"],
            }
        )
        calibration_summary_rows.append(
            {
                "system": "model",
                "name": row["model"],
                "label_strategy": row["label_strategy"],
                "horizon": row["horizon"],
                "feature_block": row["feature_block"],
                "test_brier_mean": row["test_brier_mean"],
                "test_ece_mean": row["test_ece_mean"],
                "test_pr_auc_mean": row["test_pr_auc_mean"],
                "validation_pr_auc_mean": row["validation_pr_auc_mean"],
            }
        )
    if ensemble_path.exists():
        # Ensemble summaries mirror the individual model leaderboard so best
        # single-vs-ensemble comparisons are a simple merge.
        ens = pd.read_csv(ensemble_path)
        ens_grouped = ["label_strategy", "horizon", "feature_block", "ensemble"]
        ens_summary = (
            ens.groupby(ens_grouped)
            .agg(
                validation_pr_auc_mean=("validation_pr_auc", "mean"),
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
                runs=("run", "count"),
            )
            .reset_index()
            .sort_values(["label_strategy", "horizon", "feature_block", "validation_pr_auc_mean"], ascending=[True, True, True, False])
        )
        # Prevalence is identical for every system within a cell, so reuse the
        # values already computed for the model leaderboard to derive ap_lift.
        prevalence_lookup = leaderboard[
            ["label_strategy", "horizon", "feature_block", "test_prevalence", "test_positive_mean", "test_n_mean"]
        ].drop_duplicates(["label_strategy", "horizon", "feature_block"])
        ens_summary = ens_summary.merge(
            prevalence_lookup, on=["label_strategy", "horizon", "feature_block"], how="left"
        )
        ens_summary = _add_uncertainty_and_lift(ens_summary)
        ens_summary.to_csv(out_dir / "ensemble_summary.csv", index=False)
        for _, row in ens_summary.iterrows():
            topk_rows.append(
                {
                    "system": "ensemble",
                    "name": row["ensemble"],
                    "label_strategy": row["label_strategy"],
                    "horizon": row["horizon"],
                    "feature_block": row["feature_block"],
                    "test_top1_recall_mean": row["test_top1_recall_mean"],
                    "test_top1_lift_mean": row["test_top1_lift_mean"],
                    "test_top5_recall_mean": row["test_top5_recall_mean"],
                    "test_top5_lift_mean": row["test_top5_lift_mean"],
                    "test_top10_recall_mean": row["test_top10_recall_mean"],
                    "test_top10_lift_mean": row["test_top10_lift_mean"],
                    "test_pr_auc_mean": row["test_pr_auc_mean"],
                    "validation_pr_auc_mean": row["validation_pr_auc_mean"],
                }
            )
            calibration_summary_rows.append(
                {
                    "system": "ensemble",
                    "name": row["ensemble"],
                    "label_strategy": row["label_strategy"],
                    "horizon": row["horizon"],
                    "feature_block": row["feature_block"],
                    "test_brier_mean": row["test_brier_mean"],
                    "test_ece_mean": row["test_ece_mean"],
                    "test_pr_auc_mean": row["test_pr_auc_mean"],
                    "validation_pr_auc_mean": row["validation_pr_auc_mean"],
                }
            )
        best_ensemble = (
            ens_summary.sort_values(["label_strategy", "horizon", "feature_block", "validation_pr_auc_mean"], ascending=[True, True, True, False])
            .groupby(["label_strategy", "horizon", "feature_block"], as_index=False)
            .head(1)
        )
        merged = best_single.merge(
            best_ensemble,
            on=["label_strategy", "horizon", "feature_block"],
            suffixes=("_single", "_ensemble"),
            how="left",
        )
        merged["test_pr_auc_lift_ensemble_minus_single"] = merged["test_pr_auc_mean_ensemble"] - merged["test_pr_auc_mean_single"]
        merged.to_csv(out_dir / "ablation_results.csv", index=False)

    pd.DataFrame(topk_rows).to_csv(out_dir / "topk_risk_results.csv", index=False)
    pd.DataFrame(calibration_summary_rows).to_csv(out_dir / "calibration_results.csv", index=False)

    # The output contract is enforced before checks/readme/figures so generated
    # documentation can rely on expected files existing.
    ensure_output_contract(out_dir)
    write_quality_checks(out_dir)
    write_readme(out_dir)
    make_figures(out_dir)


def ensure_output_contract(out_dir: Path) -> None:
    """Create placeholder files required by the documented output contract."""

    shap_path = out_dir / "shap_global_importance.csv"
    if not shap_path.exists():
        pd.DataFrame(
            columns=[
                "feature",
                "mean_abs_shap",
                "model",
                "horizon",
                "feature_block",
            ]
        ).to_csv(shap_path, index=False)


def write_quality_checks(out_dir: Path) -> None:
    """Write machine-readable quality gates for a result directory."""

    metadata = json.loads((out_dir / "run_metadata.json").read_text())
    model_runs = pd.read_csv(out_dir / "all_model_runs.csv") if (out_dir / "all_model_runs.csv").exists() else pd.DataFrame()

    # Static status and event_1y are only run at horizon 1.  Effective windows
    # therefore count the windows actually attempted, not every raw combination
    # in run_metadata.json.
    effective_windows = [
        (label_strategy, horizon)
        for label_strategy in metadata["label_strategies"]
        for horizon in metadata["horizons"]
        if not (label_strategy in {"static_status", "event_1y"} and horizon != 1)
    ]
    expected = (
        len(effective_windows)
        * len(metadata["feature_blocks"])
        * metadata["runs"]
        * len(metadata["models"])
    )
    checks = {
        "expected_model_rows": expected,
        "actual_model_rows": int(len(model_runs)),
        "all_model_rows_complete": bool(len(model_runs) == expected),
        "effective_label_horizon_windows": len(effective_windows),
        "validation_pr_auc_nan": int(model_runs["validation_pr_auc"].isna().sum()) if not model_runs.empty else 0,
        "test_pr_auc_nan": int(model_runs["test_pr_auc"].isna().sum()) if not model_runs.empty else 0,
        "shap_global_importance_file_exists": bool((out_dir / "shap_global_importance.csv").exists()),
        "calibration_curve_points_file_exists": bool((out_dir / "calibration_curve_points.csv").exists()),
    }
    if not model_runs.empty:
        # Equal min/max run counts confirms there are no partially missing
        # model-window repetitions.
        counts = model_runs.groupby(["label_strategy", "horizon", "feature_block", "model"]).size()
        checks["runs_per_model_window_min"] = int(counts.min())
        checks["runs_per_model_window_max"] = int(counts.max())
        checks["test_topk_metric_nan"] = int(
            model_runs[
                [
                    "test_top1_recall",
                    "test_top5_recall",
                    "test_top10_recall",
                    "test_top1_lift",
                    "test_top5_lift",
                    "test_top10_lift",
                ]
            ]
            .isna()
            .sum()
            .sum()
        )
        # Transparency on calibration quality: a "minmax" calibrator is only a
        # monotonic rescale, not a true probability calibration.  A high minmax
        # share means probability-level metrics (Brier/ECE) should be read with
        # caution for those cells, even though ranking metrics remain valid.
        if "calibrator" in model_runs.columns:
            kind_counts = model_runs["calibrator"].value_counts()
            checks["calibrator_kind_counts"] = {str(k): int(v) for k, v in kind_counts.items()}
            checks["calibrator_minmax_share"] = round(
                float((model_runs["calibrator"] == "minmax").mean()), 4
            )
    audit_path = out_dir / "data_audit_table.csv"
    if audit_path.exists():
        # This gate keeps the original paper count reconstruction visible in
        # every downstream benchmark directory.
        audit = pd.read_csv(audit_path)
        match = audit.loc[audit["item"].eq("paper_table1_bankrupt_counts_match"), "value"]
        checks["paper_table1_bankrupt_counts_match"] = bool(str(match.iloc[0]).lower() == "true") if not match.empty else False
    (out_dir / "quality_checks.json").write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n")


def make_figures(out_dir: Path) -> None:
    """Generate dissertation-ready PNG figures from summary CSVs."""

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    audit_path = out_dir / "label_event_rates.csv"
    if audit_path.exists():
        # Label strategy event rates make the static-status vs event-label issue
        # visible at a glance.
        audit = pd.read_csv(audit_path)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(audit["label_strategy"], audit["positive_rate"], color="#3366aa")
        ax.set_ylabel("Positive rate")
        ax.set_title("Event rate by label strategy")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        fig.savefig(fig_dir / "event_rate_by_label_strategy.png", dpi=220)
        plt.close(fig)
    leaderboard_path = out_dir / "model_leaderboard.csv"
    if leaderboard_path.exists():
        lb = pd.read_csv(leaderboard_path)

        # Figures follow the same "select on validation, report on test"
        # discipline as the tables: within each (horizon, block) cell the model
        # is chosen by validation PR-AUC, and its TEST metrics are plotted.
        # Selecting the max test metric per cell instead would leak the test
        # set into presentation.
        sel_col = "validation_pr_auc_mean" if "validation_pr_auc_mean" in lb.columns else "test_pr_auc_mean"
        selected_rows = (
            lb.sort_values(sel_col, ascending=False)
            .groupby(["horizon", "feature_block"], as_index=False)
            .head(1)
        )

        # Feature-block curve: validation-selected PR-AUC after adding each
        # feature family.  This supports the ablation narrative.
        best_by_block = selected_rows[["horizon", "feature_block", "test_pr_auc_mean"]].sort_values(
            ["feature_block", "horizon"]
        )
        if not best_by_block.empty:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for block, block_data in best_by_block.groupby("feature_block"):
                ax.plot(block_data["horizon"], block_data["test_pr_auc_mean"], marker="o", label=block)
            ax.set_xlabel("Prediction horizon")
            ax.set_ylabel("Validation-selected test PR-AUC")
            ax.set_title("PR-AUC by horizon and feature block")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / "pr_auc_by_horizon_feature_block.png", dpi=220)
            plt.close(fig)

        # ROC-AUC decay: unlike raw PR-AUC, ROC-AUC is not inflated by the rising
        # positive rate at longer horizons, so this is the clean view of how
        # discrimination degrades as the prediction horizon lengthens.
        roc_by_block = selected_rows[["horizon", "feature_block", "test_roc_auc_mean"]].sort_values(
            ["feature_block", "horizon"]
        )
        if not roc_by_block.empty:
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for block, block_data in roc_by_block.groupby("feature_block"):
                ax.plot(block_data["horizon"], block_data["test_roc_auc_mean"], marker="o", label=block)
            ax.set_xlabel("Prediction horizon")
            ax.set_ylabel("Validation-selected test ROC-AUC")
            ax.set_title("ROC-AUC decay by horizon and feature block")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / "roc_auc_by_horizon_feature_block.png", dpi=220)
            plt.close(fig)

        # Prevalence-normalised PR-AUC (ap_lift): PR-AUC divided by the test
        # event rate so a no-skill model scores ~1.0 at every horizon.  This is
        # the horizon-comparable version of the PR-AUC figure above.
        if "test_pr_auc_ap_lift_mean" in lb.columns:
            lift_by_block = selected_rows[["horizon", "feature_block", "test_pr_auc_ap_lift_mean"]].sort_values(
                ["feature_block", "horizon"]
            )
            if not lift_by_block["test_pr_auc_ap_lift_mean"].dropna().empty:
                fig, ax = plt.subplots(figsize=(8, 4.8))
                for block, block_data in lift_by_block.groupby("feature_block"):
                    ax.plot(block_data["horizon"], block_data["test_pr_auc_ap_lift_mean"], marker="o", label=block)
                ax.axhline(1.0, color="black", linewidth=1, linestyle="--", label="No skill")
                ax.set_xlabel("Prediction horizon")
                ax.set_ylabel("Best PR-AUC lift over prevalence")
                ax.set_title("Prevalence-normalised PR-AUC by horizon and feature block")
                ax.legend(fontsize=7)
                fig.tight_layout()
                fig.savefig(fig_dir / "pr_auc_lift_by_horizon_feature_block.png", dpi=220)
                plt.close(fig)
        heatmap_data = lb[lb["feature_block"].eq("full_macro")]
        if heatmap_data.empty:
            heatmap_data = lb

        # Heatmap is useful for quickly spotting model families that dominate or
        # fail across horizons.
        pivot = heatmap_data.pivot_table(index="model", columns="horizon", values="test_pr_auc_mean", aggfunc="mean")
        if not pivot.empty:
            pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
            fig, ax = plt.subplots(figsize=(8, max(6, len(pivot) * 0.3)))
            im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index)
            ax.set_title("Model benchmark test PR-AUC")
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
            fig.tight_layout()
            fig.savefig(fig_dir / "model_benchmark_test_pr_auc.png", dpi=220)
            plt.close(fig)
    ablation_path = out_dir / "ablation_results.csv"
    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)
        plot_data = ablation[ablation["feature_block"].eq("full_macro")]
        if plot_data.empty:
            # Smoke tests often run only raw features.  In that case choose the
            # best available feature block rather than skipping the figure.
            plot_data = (
                ablation.sort_values(["horizon", "test_pr_auc_mean_ensemble"], ascending=[True, False])
                .groupby("horizon", as_index=False)
                .head(1)
            )
        if not plot_data.empty:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(plot_data["horizon"], plot_data["test_pr_auc_mean_single"], marker="o", label="Best single")
            ax.plot(plot_data["horizon"], plot_data["test_pr_auc_mean_ensemble"], marker="o", label="Best ensemble")
            ax.set_xlabel("Horizon")
            ax.set_ylabel("Test PR-AUC")
            ax.set_title("Best single model vs ensemble")
            ax.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / "best_single_vs_ensemble.png", dpi=220)
            plt.close(fig)
    curve_path = out_dir / "calibration_curve_points.csv"
    calibration_path = out_dir / "calibration_results.csv"
    if curve_path.exists() and calibration_path.exists():
        points = pd.read_csv(curve_path)
        calibration = pd.read_csv(calibration_path)
        if not points.empty and not calibration.empty:
            # Plot only a small set of top systems to keep calibration figures
            # readable in dissertation appendices.  Selection uses validation
            # PR-AUC when available, mirroring the leaderboard discipline.
            cal_sel = "validation_pr_auc_mean" if "validation_pr_auc_mean" in calibration.columns else "test_pr_auc_mean"
            selected = (
                calibration.sort_values(cal_sel, ascending=False)
                .groupby(["label_strategy", "horizon", "feature_block"], as_index=False)
                .head(1)
                .head(5)
            )
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.plot([0, 1], [0, 1], color="black", linewidth=1, linestyle="--", label="Perfect calibration")
            for row in selected.itertuples(index=False):
                mask = (
                    points["system"].eq(row.system)
                    & points["name"].eq(row.name)
                    & points["label_strategy"].eq(row.label_strategy)
                    & points["horizon"].eq(row.horizon)
                    & points["feature_block"].eq(row.feature_block)
                    & points["split"].eq("test")
                    & points["n"].gt(0)
                )
                data = points.loc[mask].sort_values("mean_predicted_risk")
                if data.empty:
                    continue
                label = f"{row.name} h={row.horizon} {row.feature_block}"
                ax.plot(data["mean_predicted_risk"], data["observed_event_rate"], marker="o", label=label)
            ax.set_xlabel("Mean predicted risk")
            ax.set_ylabel("Observed event rate")
            ax.set_title("Calibration curves")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / "calibration_curves.png", dpi=220)
            plt.close(fig)
    topk_path = out_dir / "topk_risk_results.csv"
    if topk_path.exists():
        topk = pd.read_csv(topk_path)
        if not topk.empty:
            # Top-K curves show the practical analyst-review tradeoff: how many
            # future bankruptcies are captured by reviewing the riskiest firms.
            topk_sel = "validation_pr_auc_mean" if "validation_pr_auc_mean" in topk.columns else "test_pr_auc_mean"
            best_topk = (
                topk.sort_values(topk_sel, ascending=False)
                .groupby(["label_strategy", "horizon"], as_index=False)
                .head(1)
                .sort_values("horizon")
            )
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for row in best_topk.itertuples(index=False):
                x = [1, 5, 10]
                recall = [row.test_top1_recall_mean, row.test_top5_recall_mean, row.test_top10_recall_mean]
                lift = [row.test_top1_lift_mean, row.test_top5_lift_mean, row.test_top10_lift_mean]
                label = f"h={row.horizon} {row.name}"
                axes[0].plot(x, recall, marker="o", label=label)
                axes[1].plot(x, lift, marker="o", label=label)
            axes[0].set_xlabel("Top risk percentile")
            axes[0].set_ylabel("Recall")
            axes[0].set_title("Top-K recall")
            axes[1].set_xlabel("Top risk percentile")
            axes[1].set_ylabel("Lift")
            axes[1].set_title("Top-K lift")
            axes[1].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / "topk_recall_lift_curves.png", dpi=220)
            plt.close(fig)
    shap_path = out_dir / "shap_global_importance.csv"
    if shap_path.exists():
        shap_importance = pd.read_csv(shap_path)
        if not shap_importance.empty:
            # SHAP figure is regenerated here when SHAP data is already present.
            top = shap_importance.sort_values("mean_abs_shap", ascending=False).head(20).iloc[::-1]
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(top["feature"], top["mean_abs_shap"], color="#3366aa")
            ax.set_title("SHAP global feature importance")
            ax.set_xlabel("Mean absolute SHAP")
            fig.tight_layout()
            fig.savefig(fig_dir / "shap_global_importance.png", dpi=220)
            plt.close(fig)


def write_readme(out_dir: Path) -> None:
    """Write a human-readable README inside one result directory."""

    metadata = json.loads((out_dir / "run_metadata.json").read_text())
    checks = json.loads((out_dir / "quality_checks.json").read_text()) if (out_dir / "quality_checks.json").exists() else {}
    shap_path = out_dir / "shap_global_importance.csv"
    shap_status = "empty placeholder until `explain` is run"
    if shap_path.exists():
        try:
            if not pd.read_csv(shap_path).empty:
                shap_status = "populated by `explain`"
        except pd.errors.EmptyDataError:
            shap_status = "empty placeholder until `explain` is run"
    lines = [
        "# Research Bankruptcy Early-Warning Results",
        "",
        "This directory was generated by `bankruptcy_research.py`.",
        "",
        "## Configuration",
        "",
        f"- Models: {len(metadata['models'])}",
        f"- Feature blocks: {', '.join(metadata['feature_blocks'])}",
        f"- Label strategies: {', '.join(metadata['label_strategies'])}",
        f"- Horizons: {metadata['horizons']}",
        f"- Runs: {metadata['runs']}",
        f"- Estimators: {metadata['estimators']}",
        "",
        "## Quality Checks",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Main Files",
            "",
            "- `data_audit_table.csv`",
            "- `macro_data_dictionary.csv`",
            "- `feature_block_summary.csv`",
            "- `all_model_runs.csv`",
            "- `model_leaderboard.csv`",
            "- `ensemble_results.csv`",
            "- `ensemble_summary.csv`",
            "- `ablation_results.csv`",
            "- `calibration_results.csv`",
            "- `calibration_curve_points.csv`",
            "- `topk_risk_results.csv`",
            f"- `shap_global_importance.csv` ({shap_status})",
            "",
            "## External Data Sources",
            "",
            "- FRED API documentation: https://fred.stlouisfed.org/docs/api/fred/",
            "- FRED observations endpoint: https://fred.stlouisfed.org/docs/api/fred/series_observations.html",
            "- Public CSV fallback: https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>",
            "",
            "## Limitations",
            "",
            "- Firm identifiers are anonymized, so no SEC/WRDS/CRSP firm-level joins are attempted.",
            "- Industry-year adjustment is target-free but uses contemporaneous peer medians for the",
            "  same Division and fiscal year, i.e. it borrows cross-sectional information from other",
            "  firms observed in that year (this is available at prediction time and uses no labels).",
            "- Entity overlap across splits: the temporal split is by predicted (basis) year, so a firm",
            "  that fails can contribute earlier feature rows to train and later feature rows to",
            "  validation/test at different ages. This is inherent to a chronological panel split and is",
            "  standard in this literature, but it means splits are not firm-disjoint.",
            "- Macro (FRED) variables are identical for every firm within a year and the test years lie",
            "  outside the training macro regime, so macro features have very few effective degrees of",
            "  freedom under this temporal split and should not be expected to generalise as firm signals.",
            "- PR-AUC is not comparable across horizons because the within-horizon prevalence grows with",
            "  the horizon; use `test_pr_auc_ap_lift_mean` (PR-AUC over prevalence) or ROC-AUC instead.",
            "- Confidence intervals in the leaderboard are a normal approximation across the repeated",
            "  undersampling runs; they capture run-to-run variability, not test-set sampling uncertainty.",
            "- Reported ECE uses adaptive equal-mass bins; the `calibrator_minmax_share` quality check",
            "  flags any cells where probability calibration fell back to a non-calibrated rescale.",
            "- Validation is used for model/threshold/ensemble selection; test metrics are the final",
            "  held-out evidence.",
        ]
    )
    (out_dir / "README_RESULTS.md").write_text("\n".join(lines) + "\n")


def write_label_event_rates(df: pd.DataFrame, out_dir: Path, censoring: str = "naive") -> None:
    """Write event-rate diagnostics for all supported label definitions."""

    rows = []
    for strategy in ["static_status", "event_1y", "within_horizon", "exact_horizon"]:
        horizons = [1] if strategy in {"static_status", "event_1y"} else [1, 2, 3, 4, 5]
        for horizon in horizons:
            samples, y = build_samples(df, horizon, strategy, censoring=censoring)
            test_mask = phase_mask(samples, "test")
            rows.append(
                {
                    "label_strategy": f"{strategy}_{horizon}",
                    "horizon": horizon,
                    "total_positive": int(y.sum()),
                    "positive_rate": float(y.mean()),
                    "test_positive": int(y.loc[test_mask].sum()),
                    "test_positive_rate": float(y.loc[test_mask].mean()) if test_mask.any() else 0.0,
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "label_event_rates.csv", index=False)
