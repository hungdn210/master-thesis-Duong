#!/usr/bin/env python3
"""Compare benchmark results across labelling/split protocols.

Assembles the robustness evidence for the two protocol upgrades:

1. **Censoring-aware labels** (``--censoring aware``): naive vs aware headline
   numbers per horizon.  The naive side is restricted to the model subset that
   was re-run under the aware protocol, so the comparison is apples-to-apples.
2. **Matched-origin survival** (``--origin-split matched``): the legacy survival
   result (period-year split, naive labels) vs the fully honest survival system
   (matched origins + aware labels) vs the aware binary benchmark on the SAME
   test rows — the honest re-test of the survival-crossover hypothesis (H4).

Run from the repo root after the aware benchmark and matched survival runs:

    .venv/bin/python make_protocol_comparison.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _best_per_horizon(leaderboard: pd.DataFrame, models: list[str] | None = None) -> pd.DataFrame:
    """Validation-selected best row per horizon, optionally within a model subset."""

    lb = leaderboard[leaderboard["label_strategy"].isin(["within_horizon", "survival_within_horizon"])]
    if models is not None and "model" in lb.columns:
        lb = lb[lb["model"].isin(models)]
    return (
        lb.sort_values("validation_pr_auc_mean", ascending=False)
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
        .reset_index(drop=True)
    )


def _paired_delta(runs_a: pd.DataFrame, runs_b: pd.DataFrame, key_a: dict, key_b: dict, metric: str) -> dict:
    """Paired per-run delta (a minus b) for one metric, matched on run id."""

    a = runs_a.copy()
    b = runs_b.copy()
    for col, val in key_a.items():
        a = a[a[col].eq(val)]
    for col, val in key_b.items():
        b = b[b[col].eq(val)]
    merged = a[["run", metric]].merge(b[["run", metric]], on="run", suffixes=("_a", "_b"))
    if merged.empty:
        return {"n_pairs": 0, "delta_mean": np.nan, "delta_ci_low": np.nan, "delta_ci_high": np.nan}
    delta = merged[f"{metric}_a"] - merged[f"{metric}_b"]
    half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else 0.0
    return {
        "n_pairs": int(len(delta)),
        "delta_mean": float(delta.mean()),
        "delta_ci_low": float(delta.mean() - half),
        "delta_ci_high": float(delta.mean() + half),
    }


def run(args: argparse.Namespace) -> None:
    out_dir = args.naive_dir / "dissertation" / "protocol_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    naive_lb = pd.read_csv(args.naive_dir / "model_leaderboard.csv")
    aware_lb = pd.read_csv(args.aware_dir / "model_leaderboard.csv")
    aware_models = sorted(aware_lb["model"].unique())

    # ------------------------------------------------------------------ 1
    naive_best = _best_per_horizon(naive_lb, aware_models)
    aware_best = _best_per_horizon(aware_lb)
    rows = []
    for h in sorted(set(naive_best["horizon"]) & set(aware_best["horizon"])):
        n = naive_best[naive_best["horizon"].eq(h)].iloc[0]
        a = aware_best[aware_best["horizon"].eq(h)].iloc[0]
        rows.append(
            {
                "horizon": int(h),
                "naive_model": n["model"],
                "naive_block": n["feature_block"],
                "naive_test_roc_auc": n["test_roc_auc_mean"],
                "naive_test_pr_auc": n["test_pr_auc_mean"],
                "naive_test_ap_lift": n.get("test_pr_auc_ap_lift_mean", np.nan),
                "naive_test_n": n["test_n_mean"],
                "naive_test_positive": n["test_positive_mean"],
                "aware_model": a["model"],
                "aware_block": a["feature_block"],
                "aware_test_roc_auc": a["test_roc_auc_mean"],
                "aware_test_pr_auc": a["test_pr_auc_mean"],
                "aware_test_ap_lift": a.get("test_pr_auc_ap_lift_mean", np.nan),
                "aware_test_n": a["test_n_mean"],
                "aware_test_positive": a["test_positive_mean"],
                "aware_minus_naive_roc": a["test_roc_auc_mean"] - n["test_roc_auc_mean"],
                "aware_minus_naive_ap_lift": a.get("test_pr_auc_ap_lift_mean", np.nan)
                - n.get("test_pr_auc_ap_lift_mean", np.nan),
            }
        )
    censoring_cmp = pd.DataFrame(rows)
    censoring_cmp.to_csv(out_dir / "censoring_comparison.csv", index=False)

    # ------------------------------------------------------------------ 2
    survival_rows = []
    legacy_surv_path = args.naive_dir / "survival_leaderboard.csv"
    matched_surv_path = args.matched_survival_dir / "survival_leaderboard.csv"
    if legacy_surv_path.exists() and matched_surv_path.exists():
        legacy_surv = _best_per_horizon(pd.read_csv(legacy_surv_path))
        matched_surv = _best_per_horizon(pd.read_csv(matched_surv_path))
        aware_runs = pd.read_csv(args.aware_dir / "all_model_runs.csv")
        matched_runs = pd.read_csv(args.matched_survival_dir / "survival_model_runs.csv")
        for h in sorted(set(matched_surv["horizon"])):
            m = matched_surv[matched_surv["horizon"].eq(h)].iloc[0]
            a = aware_best[aware_best["horizon"].eq(h)].iloc[0]
            row = {
                "horizon": int(h),
                "matched_survival_model": m["survival_model"],
                "matched_survival_block": m["feature_block"],
                "matched_survival_test_roc_auc": m["test_roc_auc_mean"],
                "matched_survival_test_pr_auc": m["test_pr_auc_mean"],
                "aware_binary_model": a["model"],
                "aware_binary_test_roc_auc": a["test_roc_auc_mean"],
                "matched_minus_aware_binary_roc": m["test_roc_auc_mean"] - a["test_roc_auc_mean"],
            }
            if h in set(legacy_surv["horizon"]):
                l = legacy_surv[legacy_surv["horizon"].eq(h)].iloc[0]
                row["legacy_survival_model"] = l["survival_model"]
                row["legacy_survival_test_roc_auc"] = l["test_roc_auc_mean"]
                row["matched_minus_legacy_roc"] = m["test_roc_auc_mean"] - l["test_roc_auc_mean"]
            # Same test rows (aware origins at horizon h) -> paired by run seed.
            delta = _paired_delta(
                matched_runs,
                aware_runs,
                {"survival_model": m["survival_model"], "feature_block": m["feature_block"], "horizon": h},
                {"model": a["model"], "feature_block": a["feature_block"], "horizon": h},
                "test_roc_auc",
            )
            row.update({f"paired_roc_{k}": v for k, v in delta.items()})
            survival_rows.append(row)
    survival_cmp = pd.DataFrame(survival_rows)
    if not survival_cmp.empty:
        survival_cmp.to_csv(out_dir / "survival_protocol_comparison.csv", index=False)

    # ------------------------------------------------------------------ 3
    # Event blocking: at h>=2 one bankruptcy can contribute positives to two
    # adjacent splits; the blocked run keeps each event's positives only in the
    # split containing the event year, so selection and evaluation never see
    # the same event.  Comparing aware vs aware+blocked winners bounds how much
    # of the headline rests on that contamination.
    blocking_rows = []
    blocked_lb_path = args.blocked_dir / "model_leaderboard.csv"
    if blocked_lb_path.exists():
        blocked_best = _best_per_horizon(pd.read_csv(blocked_lb_path))
        for h in sorted(set(aware_best["horizon"]) & set(blocked_best["horizon"])):
            a = aware_best[aware_best["horizon"].eq(h)].iloc[0]
            b = blocked_best[blocked_best["horizon"].eq(h)].iloc[0]
            blocking_rows.append(
                {
                    "horizon": int(h),
                    "aware_model": a["model"],
                    "aware_block": a["feature_block"],
                    "aware_test_roc_auc": a["test_roc_auc_mean"],
                    "aware_test_ap_lift": a.get("test_pr_auc_ap_lift_mean", np.nan),
                    "aware_test_positive": a["test_positive_mean"],
                    "blocked_model": b["model"],
                    "blocked_block": b["feature_block"],
                    "blocked_test_roc_auc": b["test_roc_auc_mean"],
                    "blocked_test_ap_lift": b.get("test_pr_auc_ap_lift_mean", np.nan),
                    "blocked_test_positive": b["test_positive_mean"],
                    "blocked_minus_aware_roc": b["test_roc_auc_mean"] - a["test_roc_auc_mean"],
                }
            )
    blocking_cmp = pd.DataFrame(blocking_rows)
    if not blocking_cmp.empty:
        blocking_cmp.to_csv(out_dir / "event_blocking_comparison.csv", index=False)

    _write_readme(out_dir, censoring_cmp, survival_cmp, aware_models, blocking_cmp)
    print(f"Saved protocol robustness tables to {out_dir}")


def _write_readme(
    out_dir: Path,
    censoring_cmp: pd.DataFrame,
    survival_cmp: pd.DataFrame,
    aware_models: list[str],
    blocking_cmp: pd.DataFrame | None = None,
) -> None:
    lines = [
        "# Protocol Robustness: Censoring-Aware Labels and Matched-Origin Survival",
        "",
        "Generated by `make_protocol_comparison.py`.",
        "",
        "## 1. Censoring-aware labels",
        "",
        "`naive` treats firms that leave the panel before the outcome window closes as",
        "survivors; `aware` drops those unverifiable negatives (positives are never dropped).",
        f"The naive side is restricted to the re-run model subset: {', '.join(aware_models)}.",
        "Note the two regimes are evaluated on different (nested) test sets by construction;",
        "deltas therefore measure the effect of the labelling protocol, not model skill alone.",
        "",
        "| h | naive winner | naive ROC | aware winner | aware ROC | delta ROC | naive lift | aware lift |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in censoring_cmp.itertuples(index=False):
        lines.append(
            f"| {r.horizon} | {r.naive_model}/{r.naive_block} | {r.naive_test_roc_auc:.3f} "
            f"| {r.aware_model}/{r.aware_block} | {r.aware_test_roc_auc:.3f} "
            f"| {r.aware_minus_naive_roc:+.3f} | {r.naive_test_ap_lift:.2f}x | {r.aware_test_ap_lift:.2f}x |"
        )
    if not survival_cmp.empty:
        lines += [
            "",
            "## 2. Survival under the honest protocol (matched origins + aware labels)",
            "",
            "The matched survival system trains, calibrates, and selects on exactly the aware",
            "binary benchmark's origin splits, so the survival-vs-binary delta is evaluated on",
            "identical test rows and paired by undersampling seed.",
            "",
            "| h | matched survival | ROC | aware binary | ROC | delta | paired delta [95% CI] |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in survival_cmp.itertuples(index=False):
            ci = (
                f"{r.paired_roc_delta_mean:+.3f} [{r.paired_roc_delta_ci_low:+.3f}, {r.paired_roc_delta_ci_high:+.3f}]"
                if r.paired_roc_n_pairs
                else "n/a"
            )
            lines.append(
                f"| {r.horizon} | {r.matched_survival_model}/{r.matched_survival_block} "
                f"| {r.matched_survival_test_roc_auc:.3f} | {r.aware_binary_model} "
                f"| {r.aware_binary_test_roc_auc:.3f} | {r.matched_minus_aware_binary_roc:+.3f} | {ci} |"
            )
    if blocking_cmp is not None and not blocking_cmp.empty:
        lines += [
            "",
            "## 3. Event blocking (aware vs aware+blocked)",
            "",
            "Blocked labels keep each bankruptcy's positive rows only in the split containing the",
            "event year, so no event informs selection and final evaluation simultaneously.",
            "Blocked test sets have fewer positives by construction; deltas measure the protocol",
            "effect (selection contamination + evaluation-population change), not model skill.",
            "",
            "| h | aware ROC (pos) | blocked ROC (pos) | delta ROC | aware lift | blocked lift |",
            "|---|---|---|---|---|---|",
        ]
        for r in blocking_cmp.itertuples(index=False):
            lines.append(
                f"| {r.horizon} | {r.aware_test_roc_auc:.3f} ({r.aware_test_positive:.0f}) "
                f"| {r.blocked_test_roc_auc:.3f} ({r.blocked_test_positive:.0f}) "
                f"| {r.blocked_minus_aware_roc:+.3f} | {r.aware_test_ap_lift:.2f}x | {r.blocked_test_ap_lift:.2f}x |"
            )
    (out_dir / "PROTOCOL_ROBUSTNESS_README.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cross-protocol robustness tables.")
    parser.add_argument("--naive-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    parser.add_argument("--aware-dir", type=Path, default=Path("results/research_censoring_aware"))
    parser.add_argument("--matched-survival-dir", type=Path, default=Path("results/research_survival_matched"))
    parser.add_argument("--blocked-dir", type=Path, default=Path("results/research_aware_blocked"))
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
