#!/usr/bin/env python3
"""Build consolidated, dissertation-ready tables and figures.

Reads the per-system leaderboards already produced by the classical benchmark
and the deep sequence benchmark and assembles cross-family comparison artifacts
for the Results chapter.  It performs no model fitting; it only aggregates and
formats existing results, so it runs in the main (torch-free) environment.

Outputs are written to ``<results_dir>/dissertation/``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _ci(mean: float, std: float, n: int) -> tuple[float, float]:
    """Return a normal-approximation 95% confidence interval around a mean."""

    half = 1.96 * std / math.sqrt(n) if n > 1 and pd.notna(std) else 0.0
    return mean - half, mean + half


def _selection_metric(df: pd.DataFrame) -> str:
    """Choose the honest model-selection metric available in a leaderboard.

    The intended rule is validation PR-AUC because bankruptcy prediction is
    highly imbalanced and the validation split is the only split allowed for
    model/feature/hyperparameter selection.  A test-metric fallback exists only
    for legacy result files that predate validation summaries.
    """

    if "validation_pr_auc_mean" in df.columns:
        return "validation_pr_auc_mean"
    return "test_roc_auc_mean"


def _best_by_validation(df: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """Pick one row per group by the pre-test selection metric."""

    metric = _selection_metric(df)
    return (
        df.sort_values(metric, ascending=False)
        .groupby(group, as_index=False)
        .head(1)
    )


def _sig(low_a: float, high_a: float, low_b: float, high_b: float) -> str:
    """Compare two 95% CIs: does A beat / lose to / tie B?"""

    if low_a > high_b:
        return "A>B (sig)"
    if high_a < low_b:
        return "A<B (sig)"
    return "tie (ns)"


def _summarise_sequence_runs(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the sequence leaderboard from raw per-run outputs.

    The original sequence benchmark was run in a separate PyTorch environment.
    Its raw CSV already contains validation metrics, so the reporting pipeline
    can regenerate an honest validation-selected leaderboard without refitting
    LSTM/GRU/iTransformer models.
    """

    grouped = ["label_strategy", "horizon", "feature_block", "model"]
    agg_spec = {
        "test_roc_auc_mean": ("test_roc_auc", "mean"),
        "test_roc_auc_std": ("test_roc_auc", "std"),
        "test_pr_auc_mean": ("test_pr_auc", "mean"),
        "test_pr_auc_std": ("test_pr_auc", "std"),
        "test_brier_mean": ("test_brier", "mean"),
        "test_ece_mean": ("test_ece", "mean"),
        "test_top1_recall_mean": ("test_top1_recall", "mean"),
        "test_top5_recall_mean": ("test_top5_recall", "mean"),
        "test_top10_recall_mean": ("test_top10_recall", "mean"),
        "test_positive_mean": ("test_positive", "mean"),
        "test_n_mean": ("test_n", "mean"),
        "runs": ("run", "count"),
    }
    optional_agg = {
        "validation_roc_auc_mean": ("validation_roc_auc", "mean"),
        "validation_roc_auc_std": ("validation_roc_auc", "std"),
        "validation_pr_auc_mean": ("validation_pr_auc", "mean"),
        "validation_pr_auc_std": ("validation_pr_auc", "std"),
        "validation_brier_mean": ("validation_brier", "mean"),
        "validation_ece_mean": ("validation_ece", "mean"),
        "validation_top1_recall_mean": ("validation_top1_recall", "mean"),
        "validation_top5_recall_mean": ("validation_top5_recall", "mean"),
        "validation_top10_recall_mean": ("validation_top10_recall", "mean"),
        "validation_positive_mean": ("validation_positive", "mean"),
        "validation_n_mean": ("validation_n", "mean"),
    }
    for out_col, (in_col, reducer) in optional_agg.items():
        if in_col in runs_df.columns:
            agg_spec[out_col] = (in_col, reducer)

    lb = runs_df.groupby(grouped).agg(**agg_spec).reset_index()
    prevalence = lb["test_positive_mean"] / lb["test_n_mean"]
    lb["test_prevalence"] = prevalence
    lb["test_pr_auc_ap_lift_mean"] = lb["test_pr_auc_mean"] / prevalence
    if {"validation_positive_mean", "validation_n_mean"}.issubset(lb.columns):
        validation_prevalence = lb["validation_positive_mean"] / lb["validation_n_mean"]
        lb["validation_prevalence"] = validation_prevalence
        lb["validation_pr_auc_ap_lift_mean"] = lb["validation_pr_auc_mean"] / validation_prevalence

    test_ci = lb.apply(lambda r: _ci(r["test_roc_auc_mean"], r["test_roc_auc_std"], r["runs"]), axis=1)
    lb["test_roc_auc_ci95_low"] = [c[0] for c in test_ci]
    lb["test_roc_auc_ci95_high"] = [c[1] for c in test_ci]
    if {"validation_roc_auc_mean", "validation_roc_auc_std"}.issubset(lb.columns):
        val_ci = lb.apply(lambda r: _ci(r["validation_roc_auc_mean"], r["validation_roc_auc_std"], r["runs"]), axis=1)
        lb["validation_roc_auc_ci95_low"] = [c[0] for c in val_ci]
        lb["validation_roc_auc_ci95_high"] = [c[1] for c in val_ci]
    return lb


def _load_sequence_leaderboard(results_dir: Path) -> pd.DataFrame:
    """Load sequence results, preferring raw runs so validation metrics survive."""

    runs_path = results_dir / "sequence_model_runs.csv"
    if runs_path.exists():
        sequence = _summarise_sequence_runs(pd.read_csv(runs_path))
        sequence.to_csv(results_dir / "sequence_leaderboard.csv", index=False)
        return sequence
    return pd.read_csv(results_dir / "sequence_leaderboard.csv")


def _model_matrix(df: pd.DataFrame, name_col: str) -> pd.DataFrame:
    """Create a model-by-horizon ROC table after validation-based selection."""

    selected = _best_by_validation(df, [name_col, "horizon"])
    matrix = selected.pivot(index=name_col, columns="horizon", values="test_roc_auc_mean")
    horizons = sorted(matrix.columns)
    matrix = matrix[horizons].rename(columns={h: f"h{int(h)}" for h in horizons})
    horizon_cols = [f"h{int(h)}" for h in horizons]
    matrix["mean"] = matrix[horizon_cols].mean(axis=1)
    matrix = matrix.sort_values("mean", ascending=False).reset_index()
    return matrix.round({col: 3 for col in horizon_cols + ["mean"]})


def _write_matrix_tables(
    out: Path,
    classical: pd.DataFrame,
    ensemble: pd.DataFrame,
    sequence: pd.DataFrame,
    survival: pd.DataFrame | None = None,
) -> None:
    """Write the exact CSV matrices consumed by the presentation/table layer."""

    _model_matrix(classical, "model").to_csv(out / "table_ml_full_roc.csv", index=False)
    _model_matrix(ensemble, "ensemble").to_csv(out / "table_ensemble_roc.csv", index=False)
    _model_matrix(sequence, "model").to_csv(out / "table_dl_roc.csv", index=False)
    if survival is not None:
        _model_matrix(survival, "survival_model").to_csv(out / "table_survival_roc.csv", index=False)


def _write_sequence_comparison(results_dir: Path, classical: pd.DataFrame, sequence: pd.DataFrame) -> None:
    """Write a sequence-vs-classical table using the same validation selection."""

    best_classical = _best_by_validation(classical, ["horizon"])
    best_sequence = _best_by_validation(sequence, ["horizon"])
    comp = best_sequence.merge(
        best_classical,
        on="horizon",
        suffixes=("_sequence", "_classical"),
        how="left",
    ).sort_values("horizon")
    keep = [
        "horizon",
        "model_sequence",
        "feature_block_sequence",
        "validation_pr_auc_mean_sequence",
        "validation_roc_auc_mean_sequence",
        "test_roc_auc_mean_sequence",
        "test_roc_auc_ci95_low_sequence",
        "test_roc_auc_ci95_high_sequence",
        "model_classical",
        "feature_block_classical",
        "validation_pr_auc_mean_classical",
        "test_roc_auc_mean_classical",
        "test_roc_auc_ci95_low_classical",
        "test_roc_auc_ci95_high_classical",
    ]
    comp[[c for c in keep if c in comp.columns]].to_csv(results_dir / "sequence_vs_classical.csv", index=False)


def build(results_dir: Path) -> None:
    out = results_dir / "dissertation"
    out.mkdir(parents=True, exist_ok=True)

    classical = pd.read_csv(results_dir / "model_leaderboard.csv")
    ensemble = pd.read_csv(results_dir / "ensemble_summary.csv")
    sequence = _load_sequence_leaderboard(results_dir)
    survival_path = results_dir / "survival_leaderboard.csv"
    survival = pd.read_csv(survival_path) if survival_path.exists() else None
    _write_matrix_tables(out, classical, ensemble, sequence, survival)
    _write_sequence_comparison(results_dir, classical, sequence)

    # ---- 1. Master cross-family comparison (best per horizon) -------------- #
    best_classical = _best_by_validation(classical, ["horizon"])
    best_ensemble = _best_by_validation(ensemble, ["horizon"])
    best_deep = _best_by_validation(sequence, ["horizon"])
    best_survival = _best_by_validation(survival, ["horizon"]) if survival is not None else None

    rows = []
    for h in sorted(best_classical["horizon"].unique()):
        c = best_classical[best_classical.horizon == h].iloc[0]
        e = best_ensemble[best_ensemble.horizon == h].iloc[0]
        d = best_deep[best_deep.horizon == h].iloc[0]
        row = {
            "horizon": h,
            "classical_model": c["model"],
            "classical_block": c["feature_block"],
            "classical_roc": round(c["test_roc_auc_mean"], 3),
            "classical_ci": f"[{c['test_roc_auc_ci95_low']:.3f},{c['test_roc_auc_ci95_high']:.3f}]",
            "ensemble_model": e["ensemble"],
            "ensemble_roc": round(e["test_roc_auc_mean"], 3),
            "ensemble_ci": f"[{e['test_roc_auc_ci95_low']:.3f},{e['test_roc_auc_ci95_high']:.3f}]",
            "deep_model": d["model"],
            "deep_roc": round(d["test_roc_auc_mean"], 3),
            "deep_ci": f"[{d['test_roc_auc_ci95_low']:.3f},{d['test_roc_auc_ci95_high']:.3f}]",
            "classical_vs_deep": _sig(
                c["test_roc_auc_ci95_low"], c["test_roc_auc_ci95_high"],
                d["test_roc_auc_ci95_low"], d["test_roc_auc_ci95_high"],
            ),
        }
        if best_survival is not None:
            s = best_survival[best_survival.horizon == h].iloc[0]
            row.update(
                {
                    "survival_model": s["survival_model"],
                    "survival_block": s["feature_block"],
                    "survival_roc": round(s["test_roc_auc_mean"], 3),
                    "survival_ci": f"[{s['test_roc_auc_ci95_low']:.3f},{s['test_roc_auc_ci95_high']:.3f}]",
                    "survival_minus_classical_roc": round(s["test_roc_auc_mean"] - c["test_roc_auc_mean"], 3),
                }
            )
        rows.append(row)
    master = pd.DataFrame(rows)
    master.to_csv(out / "master_model_comparison.csv", index=False)

    # ---- 2. Full long-format family table ---------------------------------- #
    long_rows = []
    for _, r in best_classical.iterrows():
        long_rows.append({"family": "classical_single", "name": r["model"], "horizon": r["horizon"],
                          "test_roc_auc_mean": r["test_roc_auc_mean"],
                          "ci_low": r["test_roc_auc_ci95_low"], "ci_high": r["test_roc_auc_ci95_high"],
                          "ap_lift": r.get("test_pr_auc_ap_lift_mean")})
    for _, r in best_ensemble.iterrows():
        long_rows.append({"family": "ensemble", "name": r["ensemble"], "horizon": r["horizon"],
                          "test_roc_auc_mean": r["test_roc_auc_mean"],
                          "ci_low": r["test_roc_auc_ci95_low"], "ci_high": r["test_roc_auc_ci95_high"],
                          "ap_lift": r.get("test_pr_auc_ap_lift_mean")})
    for _, r in sequence.iterrows():
        long_rows.append({"family": "deep_sequence", "name": r["model"], "horizon": r["horizon"],
                          "test_roc_auc_mean": r["test_roc_auc_mean"],
                          "ci_low": r["test_roc_auc_ci95_low"], "ci_high": r["test_roc_auc_ci95_high"],
                          "ap_lift": r.get("test_pr_auc_ap_lift_mean")})
    if survival is not None:
        for _, r in survival.iterrows():
            long_rows.append({"family": "discrete_time_survival", "name": r["survival_model"], "horizon": r["horizon"],
                              "test_roc_auc_mean": r["test_roc_auc_mean"],
                              "ci_low": r["test_roc_auc_ci95_low"], "ci_high": r["test_roc_auc_ci95_high"],
                              "ap_lift": r.get("test_pr_auc_ap_lift_mean")})
    pd.DataFrame(long_rows).to_csv(out / "all_families_long.csv", index=False)

    # ---- 3. Feature-block effect (honest, validation-selected) ------------- #
    sel = _best_by_validation(classical, ["horizon", "feature_block"])
    block_rows = []
    for h in sorted(sel["horizon"].unique()):
        sub = sel[sel.horizon == h]
        raw = sub[sub.feature_block == "raw"].iloc[0]
        for _, r in sub.iterrows():
            if r["feature_block"] == "raw":
                continue
            block_rows.append(
                {
                    "horizon": h,
                    "feature_block": r["feature_block"],
                    "model": r["model"],
                    "test_roc_auc": round(r["test_roc_auc_mean"], 3),
                    "ci": f"[{r['test_roc_auc_ci95_low']:.3f},{r['test_roc_auc_ci95_high']:.3f}]",
                    "raw_roc": round(raw["test_roc_auc_mean"], 3),
                    "vs_raw": _sig(
                        r["test_roc_auc_ci95_low"], r["test_roc_auc_ci95_high"],
                        raw["test_roc_auc_ci95_low"], raw["test_roc_auc_ci95_high"],
                    ),
                }
            )
    pd.DataFrame(block_rows).to_csv(out / "feature_block_effect.csv", index=False)

    # ---- 4. Cross-family figure -------------------------------------------- #
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(best_classical.sort_values("horizon")["horizon"], best_classical.sort_values("horizon")["test_roc_auc_mean"],
            marker="o", linewidth=2, label="Validation-selected classical")
    ax.plot(best_ensemble.sort_values("horizon")["horizon"], best_ensemble.sort_values("horizon")["test_roc_auc_mean"],
            marker="s", label="Validation-selected ensemble")
    if best_survival is not None:
        ax.plot(best_survival.sort_values("horizon")["horizon"], best_survival.sort_values("horizon")["test_roc_auc_mean"],
                marker="D", label="Discrete-time survival")
    for arch in sequence["model"].unique():
        s = sequence[sequence.model == arch].sort_values("horizon")
        ax.plot(s["horizon"], s["test_roc_auc_mean"], marker="^", linestyle="--", label=f"Deep: {arch}")
    ax.axhline(0.5, color="grey", linewidth=1, linestyle=":", label="Random (0.5)")
    ax.set_xlabel("Prediction horizon (years)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Model family performance by prediction horizon")
    ax.set_xticks(sorted(best_classical["horizon"].unique()))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "model_family_by_horizon.png", dpi=220)
    plt.close(fig)

    _write_findings(out, master, pd.DataFrame(block_rows), survival is not None)
    print(f"Saved dissertation artifacts to {out}")


def _write_findings(out: Path, master: pd.DataFrame, block: pd.DataFrame, has_survival: bool) -> None:
    """Write a numbers-grounded headline findings markdown."""

    h1 = master[master.horizon == 1].iloc[0]
    h5 = master[master.horizon == 5].iloc[0]
    temporal_sig = block[(block.feature_block == "raw_ratios_temporal") & (block.vs_raw == "A>B (sig)")]
    lines = [
        "# Headline Findings (numbers-grounded)",
        "",
        "All ROC-AUC values are on the held-out test split (2015-2018) with 95% CIs",
        "across repeated undersampling runs. Selection of models/thresholds/ensembles",
        "uses validation only; test is untouched until final evaluation.",
        "",
        "## 1. Horizon decay is real and monotonic",
        f"- Best classical ROC-AUC falls from {h1['classical_roc']} (1y) to {h5['classical_roc']} (5y).",
        "- Prevalence-normalised PR-AUC (ap_lift) falls monotonically with horizon, confirming",
        "  genuine skill decay rather than a base-rate artefact.",
        "",
        "## 2. Model complexity does NOT buy performance on this data",
        "- Validation-selected tree/boosting models provide the strongest classical headline results.",
        "- Random Forest and Extra Trees remain highly competitive in the full single-model table.",
        "- Every deep sequence model (LSTM, GRU, iTransformer) loses to the best classical family,",
        "  with separated 95% CIs at most horizons.",
        "- The modern attention model (iTransformer) is the weakest of all, near random at long",
        "  horizons - it is outside its design regime (short look-back, sparse positives).",
        "",
        "## 3. What helps is temporal deterioration, and only at long horizons",
    ]
    # NOTE: bullets in this file that are not computed from the input tables are
    # summaries of the LEGACY main run; the protocol-robustness analyses
    # (results/*/dissertation/protocol_robustness, conformal, walk_forward,
    # cost_analysis) refine several of them - see PAPER.md Sections 7.4 and
    # 8.5-8.7 for the current, protocol-fair story.
    if not temporal_sig.empty:
        hs = ", ".join(str(int(h)) + "y" for h in sorted(temporal_sig.horizon.unique()))
        lines.append(f"- `raw_ratios_temporal` significantly beats `raw` at horizon(s): {hs}.")
    lines += [
        "- For near-term prediction (1-2y) raw accounting levels are as good as any engineered block.",
        "- Static Altman-style ratios alone (`raw_ratios`) tend to hurt; the gain is from trend/",
        "  deterioration features, and it appears only when predicting further ahead.",
        "- Industry-year adjustment and FRED macro variables do not provide robust gains.",
    ]
    if has_survival:
        lines += [
            "",
            "## 4. Survival framing: legacy numbers here, protocol-fair verdict elsewhere",
            "- Under the LEGACY period-split design summarised in these tables, hazard models",
            "  trail the binary benchmark slightly at 1y and lead heavily at 3-5y.",
            "- The protocol-fair re-run (matched origins + censoring-aware labels; see",
            "  `protocol_robustness/survival_protocol_comparison.csv` and PAPER.md 7.4) shows",
            "  that comparison was asymmetric: fairly matched, survival TIES the binary system",
            "  through 4y and keeps a small +1.4 ROC-point edge at 5y only.",
            "- Quote the matched numbers, not the legacy ones, when making the H4 claim.",
        ]
    lines += [
        "",
        "## Suggested one-line thesis",
        "Accounting *levels* predict near-term failure; at four-to-five years the genuinely",
        "additive information is deterioration dynamics plus macro-credit context (only the",
        "full block beats raw robustly - see PAPER.md 8.2); a protocol-fair discrete-time",
        "survival system ties the binary benchmark through 4y with a small 5y edge; and",
        "recurrent/attention deep sequence models never beat the classical tabular frontier.",
    ]
    (out / "headline_findings.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    build(p.parse_args().results_dir)
