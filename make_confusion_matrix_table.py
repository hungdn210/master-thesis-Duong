#!/usr/bin/env python3
"""Build a confusion-matrix table for the validation-selected winner per horizon.

The main benchmark (``results/research_horizon_ensemble_main``) already stores
raw test-set confusion counts (``test_tp``, ``test_fn``, ``test_fp``,
``test_tn``) for every model/block/run in ``all_model_runs.csv``, but no
dissertation table renders them as a 2x2 confusion matrix -- Table 1 of
``docs/Research_Report.md`` reports only the derived recall/precision/lift
metrics. This script re-derives the confusion matrix for the same
validation-selected winners already reported in
``dissertation/master_model_comparison.csv`` (naive ``within_horizon`` label,
main benchmark), so the table is traceable to an existing, already-reported
row rather than a new model-selection decision.

Confusion counts are averaged across the ten undersampling runs (the test
fold is fixed; only the fitted threshold varies by run), then rounded to the
nearest integer for display. Precision/recall/F2 are recomputed from the
averaged counts and cross-checked against the pipeline's own
``test_bankruptcy_precision`` / ``test_bankruptcy_recall`` / ``test_f2``
columns as a correctness check.

This script only reads existing result files and writes one new CSV; it does
not modify any existing file.

Usage:
    python make_confusion_matrix_table.py \
        --results-dir results/research_horizon_ensemble_main \
        --out results/research_horizon_ensemble_main/dissertation/confusion_matrix_by_horizon.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_confusion_table(results_dir: Path) -> pd.DataFrame:
    winners = pd.read_csv(results_dir / "dissertation" / "master_model_comparison.csv")
    runs = pd.read_csv(results_dir / "all_model_runs.csv")
    runs = runs[runs["label_strategy"] == "within_horizon"]

    rows = []
    for _, w in winners.iterrows():
        h = int(w["horizon"])
        model = w["classical_model"]
        block = w["classical_block"]
        subset = runs[
            (runs["horizon"] == h)
            & (runs["model"] == model)
            & (runs["feature_block"] == block)
        ]
        if subset.empty:
            raise ValueError(f"No matching runs for h={h}, model={model}, block={block}")

        n_runs = len(subset)
        tp = subset["test_tp"].mean()
        fn = subset["test_fn"].mean()
        fp = subset["test_fp"].mean()
        tn = subset["test_tn"].mean()
        test_n = subset["test_n"].iloc[0]
        test_positive = subset["test_positive"].iloc[0]

        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        f2 = (5 * precision * recall) / (4 * precision + recall) if (precision + recall) > 0 else float("nan")

        reported_precision = subset["test_bankruptcy_precision"].mean()
        reported_recall = subset["test_bankruptcy_recall"].mean()
        reported_f2 = subset["test_f2"].mean()

        rows.append(
            {
                "horizon": h,
                "model": model,
                "feature_block": block,
                "n_runs_averaged": n_runs,
                "test_n": test_n,
                "test_positive": test_positive,
                "tp_mean": round(tp, 1),
                "fn_mean": round(fn, 1),
                "fp_mean": round(fp, 1),
                "tn_mean": round(tn, 1),
                "tp_round": round(tp),
                "fn_round": round(fn),
                "fp_round": round(fp),
                "tn_round": round(tn),
                "derived_precision": round(precision, 4),
                "derived_recall": round(recall, 4),
                "derived_specificity": round(specificity, 4),
                "derived_f2": round(f2, 4),
                "reported_precision_mean": round(reported_precision, 4),
                "reported_recall_mean": round(reported_recall, 4),
                "reported_f2_mean": round(reported_f2, 4),
                "precision_check_abs_diff": round(abs(precision - reported_precision), 4),
                "recall_check_abs_diff": round(abs(recall - reported_recall), 4),
                "f2_check_abs_diff": round(abs(f2 - reported_f2), 4),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/research_horizon_ensemble_main"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/research_horizon_ensemble_main/dissertation/confusion_matrix_by_horizon.csv"),
    )
    args = parser.parse_args()

    table = build_confusion_table(args.results_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    max_diff = table[["precision_check_abs_diff", "recall_check_abs_diff", "f2_check_abs_diff"]].max().max()
    print(table.to_string(index=False))
    print(f"\nWrote {args.out}")
    print(f"Max abs diff between derived and pipeline-reported metrics: {max_diff:.4f}")


if __name__ == "__main__":
    main()
