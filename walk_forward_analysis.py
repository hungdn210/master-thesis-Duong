#!/usr/bin/env python3
"""Walk-forward re-training analysis: frozen vs refreshed deployment.

The main benchmark freezes training at basis years <= 2009 and tests once on
2015-2018 — deliberately conservative, but Section 10 of the paper notes that a
deployed system would be re-fitted as new years arrive.  This script quantifies
that gap:

- **frozen**: the paper's split (train <= 2009, calibrate 2010-2011), evaluated
  separately on each test basis year 2015..2018;
- **refreshed**: for each test basis year Y, train on basis years <= Y-3 and
  calibrate on {Y-2, Y-1} (the same 2-year calibration gap structure as the
  frozen design, rolled forward), then evaluate on year Y.

Both systems use the validation-selected winner model/block per horizon, the
same undersampling seeds, and identical evaluation rows per year, so per-run
deltas are paired.  Pooled test metrics concatenate each year's predictions
(each from its own refreshed model) into one 2015-2018 score vector.

Run from the repo root:

    .venv/bin/python walk_forward_analysis.py \
        --results-dir results/research_horizon_ensemble_main
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from bankruptcy_research.constants import DEFAULT_DATA_PATH, FEATURE_BLOCKS, SPLITS  # noqa: E402
from bankruptcy_research.data import load_dataset  # noqa: E402
from bankruptcy_research.experiment import BINARY_LIKE_FEATURES  # noqa: E402
from bankruptcy_research.features import build_feature_frame  # noqa: E402
from bankruptcy_research.labels import build_samples  # noqa: E402
from bankruptcy_research.macro import build_macro_features  # noqa: E402
from bankruptcy_research.metrics import apply_calibrator, fit_calibrator  # noqa: E402
from bankruptcy_research.models import balanced_train_indices, make_model, model_score  # noqa: E402
from bankruptcy_research.preprocessing import LeakageSafePreprocessor  # noqa: E402

from cost_benefit_analysis import COLORS, select_winners  # noqa: E402

REFRESH_COLOR = "#059669"  # validated categorical slot 3 (drawn solid vs frozen dashed)


@dataclass
class WalkForwardMetadata:
    results_dir: str
    censoring: str
    winners: dict
    test_years: list
    runs: int
    estimators: int
    seed: int
    generated_at: str


def _fit_probs_for_masks(
    samples: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    model_name: str,
    train_mask: np.ndarray,
    cal_mask: np.ndarray,
    eval_mask: np.ndarray,
    runs: int,
    seed: int,
    estimators: int,
    n_jobs: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit winner over runs with explicit split masks; return eval labels and per-run probabilities."""

    X_train = samples.loc[train_mask, features]
    y_train = y.loc[train_mask].reset_index(drop=True)
    X_cal = samples.loc[cal_mask, features]
    y_cal = y.loc[cal_mask].reset_index(drop=True)
    X_eval = samples.loc[eval_mask, features]
    y_eval = y.loc[eval_mask].reset_index(drop=True)
    if min(y_train.sum(), y_cal.sum(), y_eval.sum()) <= 0:
        raise ValueError("A walk-forward split has no positives.")

    binary_like = {c for c in features if c in BINARY_LIKE_FEATURES}
    pre = LeakageSafePreprocessor(binary_like=binary_like)
    pre.fit(X_train)
    Xt_train = pre.transform(X_train).reset_index(drop=True)
    Xt_cal = pre.transform(X_cal).reset_index(drop=True)
    Xt_eval = pre.transform(X_eval).reset_index(drop=True)

    probs = []
    for run in range(runs):
        train_idx = balanced_train_indices(y_train, seed + run)
        model = make_model(model_name, seed + run, estimators, n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            warnings.simplefilter("ignore", category=FutureWarning)
            model.fit(Xt_train.iloc[train_idx], y_train.iloc[train_idx])
        raw_cal = model_score(model, Xt_cal)
        calibrator, kind = fit_calibrator(raw_cal, y_cal)
        probs.append(apply_calibrator(calibrator, kind, model_score(model, Xt_eval)))
    return y_eval.to_numpy(), probs


def run(args: argparse.Namespace) -> None:
    results_dir: Path = args.results_dir
    out_dir = results_dir / "dissertation" / "walk_forward"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    censoring = "naive"
    metadata_path = results_dir / "run_metadata.json"
    if metadata_path.exists():
        censoring = json.loads(metadata_path.read_text()).get("censoring", "naive")

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    test_start, test_end = SPLITS["test"]
    test_years = list(range(test_start, test_end + 1))
    winners = select_winners(results_dir)
    winners = {h: winners[h] for h in horizons if h in winners}

    df = load_dataset(args.data)
    macro_path = results_dir / "fred_macro_annual.csv"
    macro = pd.read_csv(macro_path) if macro_path.exists() else build_macro_features(args.cache_dir, False)[0]
    features_df, _ = build_feature_frame(df, macro)

    run_rows = []
    for horizon in horizons:
        model_name, block = winners[horizon]
        samples, y = build_samples(features_df, horizon, "within_horizon", censoring=censoring)
        features = [f for f in FEATURE_BLOCKS[block] if f in samples.columns]
        basis = samples["basis_year"].to_numpy()

        # Frozen: one system, predicted on the whole test window, sliced by year.
        print(f"[walk-forward h={horizon}] frozen {model_name}/{block}", flush=True)
        frozen_train = basis <= SPLITS["train_core"][1]
        frozen_cal = (basis >= SPLITS["calibration"][0]) & (basis <= SPLITS["calibration"][1])
        test_mask = (basis >= test_start) & (basis <= test_end)
        y_test_all, frozen_probs = _fit_probs_for_masks(
            samples, y, features, model_name, frozen_train, frozen_cal, test_mask,
            args.runs, args.seed, args.estimators, args.n_jobs,
        )
        test_year_vec = basis[test_mask]

        refreshed_year_probs: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
        for year in test_years:
            print(f"[walk-forward h={horizon}] refreshed for {year} (train<= {year - 3})", flush=True)
            r_train = basis <= year - 3
            r_cal = (basis >= year - 2) & (basis <= year - 1)
            r_eval = basis == year
            refreshed_year_probs[year] = _fit_probs_for_masks(
                samples, y, features, model_name, r_train, r_cal, r_eval,
                args.runs, args.seed, args.estimators, args.n_jobs,
            )

        for run_id in range(args.runs):
            pooled_ref_y, pooled_ref_p = [], []
            for year in test_years:
                m = test_year_vec == year
                y_year = y_test_all[m]
                fz = frozen_probs[run_id][m]
                y_ref, ref_probs = refreshed_year_probs[year]
                rf = ref_probs[run_id]
                pooled_ref_y.append(y_ref)
                pooled_ref_p.append(rf)
                if y_year.sum() and (1 - y_year).sum():
                    run_rows.append(
                        {
                            "horizon": horizon,
                            "test_basis_year": year,
                            "run": run_id,
                            "n": int(len(y_year)),
                            "positives": int(y_year.sum()),
                            "frozen_roc_auc": float(roc_auc_score(y_year, fz)),
                            "refreshed_roc_auc": float(roc_auc_score(y_ref, rf)),
                            "frozen_pr_auc": float(average_precision_score(y_year, fz)),
                            "refreshed_pr_auc": float(average_precision_score(y_ref, rf)),
                        }
                    )
            y_pool = np.concatenate(pooled_ref_y)
            p_pool = np.concatenate(pooled_ref_p)
            run_rows.append(
                {
                    "horizon": horizon,
                    "test_basis_year": 0,  # 0 = pooled 2015-2018
                    "run": run_id,
                    "n": int(len(y_test_all)),
                    "positives": int(y_test_all.sum()),
                    "frozen_roc_auc": float(roc_auc_score(y_test_all, frozen_probs[run_id])),
                    "refreshed_roc_auc": float(roc_auc_score(y_pool, p_pool)),
                    "frozen_pr_auc": float(average_precision_score(y_test_all, frozen_probs[run_id])),
                    "refreshed_pr_auc": float(average_precision_score(y_pool, p_pool)),
                }
            )

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(out_dir / "walk_forward_runs.csv", index=False)

    summary_rows = []
    for (horizon, year), grp in runs_df.groupby(["horizon", "test_basis_year"]):
        delta = grp["refreshed_roc_auc"] - grp["frozen_roc_auc"]
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else 0.0
        summary_rows.append(
            {
                "horizon": int(horizon),
                "test_basis_year": int(year),
                "n": int(grp["n"].iloc[0]),
                "positives": int(grp["positives"].iloc[0]),
                "frozen_roc_auc_mean": float(grp["frozen_roc_auc"].mean()),
                "refreshed_roc_auc_mean": float(grp["refreshed_roc_auc"].mean()),
                "delta_roc_mean": float(delta.mean()),
                "delta_roc_ci_low": float(delta.mean() - half),
                "delta_roc_ci_high": float(delta.mean() + half),
                "frozen_pr_auc_mean": float(grp["frozen_pr_auc"].mean()),
                "refreshed_pr_auc_mean": float(grp["refreshed_pr_auc"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["horizon", "test_basis_year"])
    summary.to_csv(out_dir / "walk_forward_summary.csv", index=False)

    _make_figure(summary, winners, fig_dir)
    _write_readme(out_dir, summary, winners, censoring)

    from datetime import datetime

    meta = WalkForwardMetadata(
        results_dir=str(results_dir),
        censoring=censoring,
        winners={str(h): list(w) for h, w in winners.items()},
        test_years=test_years,
        runs=args.runs,
        estimators=args.estimators,
        seed=args.seed,
        generated_at=datetime.now().isoformat(timespec="seconds"),
    )
    (out_dir / "walk_forward_metadata.json").write_text(json.dumps(asdict(meta), indent=2) + "\n")
    print(f"Saved walk-forward analysis to {out_dir}")


def _make_figure(summary: pd.DataFrame, winners: dict, fig_dir: Path) -> None:
    horizons = sorted(summary["horizon"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(3.9 * len(horizons), 4.0), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        sub = summary[(summary["horizon"].eq(h)) & (summary["test_basis_year"] > 0)].sort_values("test_basis_year")
        ax.plot(
            sub["test_basis_year"], sub["frozen_roc_auc_mean"],
            color=COLORS["model"], lw=2, ls="--", marker="o", ms=5, label="Frozen (2009)",
        )
        ax.plot(
            sub["test_basis_year"], sub["refreshed_roc_auc_mean"],
            color=REFRESH_COLOR, lw=2, marker="o", ms=5, label="Walk-forward",
        )
        model_name, _block = winners[h]
        ax.set_title(f"h={h} ({model_name})", fontsize=11)
        ax.set_xlabel("Test basis year")
        ax.set_xticks(sub["test_basis_year"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Test ROC-AUC")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Frozen vs walk-forward re-trained deployment, by test year", y=1.03, fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "walk_forward_roc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_readme(out_dir: Path, summary: pd.DataFrame, winners: dict, censoring: str) -> None:
    pooled = summary[summary["test_basis_year"].eq(0)]
    lines = [
        "# Walk-Forward Re-Training Analysis",
        "",
        "Generated by `walk_forward_analysis.py`.",
        "",
        f"- Labelling regime: `{censoring}`.  Winner model/block per horizon as in Table 4.",
        "- frozen: train <= 2009, calibrate 2010-2011 (the paper's split), sliced by test year.",
        "- refreshed: per test year Y, train <= Y-3, calibrate {Y-2, Y-1}, evaluate on Y.",
        "- Identical evaluation rows and undersampling seeds -> paired per-run deltas.",
        "",
        "## Pooled test window 2015-2018",
        "",
        "| h | frozen ROC | walk-forward ROC | delta [95% CI] |",
        "|---|---|---|---|",
    ]
    for r in pooled.itertuples(index=False):
        lines.append(
            f"| {r.horizon} | {r.frozen_roc_auc_mean:.3f} | {r.refreshed_roc_auc_mean:.3f} "
            f"| {r.delta_roc_mean:+.3f} [{r.delta_roc_ci_low:+.3f}, {r.delta_roc_ci_high:+.3f}] |"
        )
    lines += [
        "",
        "Per-year detail in `walk_forward_summary.csv`; per-run rows in `walk_forward_runs.csv`",
        "(`test_basis_year = 0` marks the pooled window).",
    ]
    (out_dir / "WALK_FORWARD_README.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Frozen vs walk-forward re-training comparison.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    parser.add_argument("--horizons", default="1,2,3,4,5")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
