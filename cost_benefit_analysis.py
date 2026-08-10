#!/usr/bin/env python3
"""Cost and decision-curve analysis for the bankruptcy early-warning benchmark.

Turns the benchmark's top-K capture numbers into the quantities a credit-risk
desk actually budgets with:

- expected-cost curves over the analyst review capacity K (``cost = c_fn x
  missed failures + 1 x reviews``, in review-cost units), for the
  validation-selected best classical system per horizon, against an untrained
  Altman-Z ranking, a random-review baseline, and the two degenerate policies
  review-nobody / review-everybody;
- optimal operating capacity K* per false-negative cost ratio;
- capacity savings tables at the 1% / 5% / 10% budgets used in the paper;
- Vickers-Elkin net-benefit (decision-curve) analysis of the calibrated
  probabilities against treat-all / treat-none.

Assumption stated up front: reviewing a firm costs 1 unit and catches the
distress if present (a reviewed failure is not missed); a missed failure costs
``c_fn`` units.  ``c_fn = 10`` mirrors the benchmark's cost-weighted metric.

The winners are re-fitted with exactly the pipeline's leakage discipline
(train-core fit, calibration-split isotonic/Platt map, test scored once), over
the same 10 undersampling seeds, because the benchmark stores only summary
metrics, not per-firm scores.

Run from the repo root:

    .venv/bin/python cost_benefit_analysis.py \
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

from bankruptcy_research.constants import DEFAULT_DATA_PATH, FEATURE_BLOCKS, MACRO_FEATURES, SPLITS  # noqa: E402
from bankruptcy_research.data import load_dataset  # noqa: E402
from bankruptcy_research.experiment import BINARY_LIKE_FEATURES  # noqa: E402
from bankruptcy_research.features import build_feature_frame  # noqa: E402
from bankruptcy_research.labels import build_samples, phase_mask  # noqa: E402
from bankruptcy_research.macro import build_macro_features  # noqa: E402
from bankruptcy_research.metrics import apply_calibrator, fit_calibrator  # noqa: E402
from bankruptcy_research.models import balanced_train_indices, make_model, model_score  # noqa: E402
from bankruptcy_research.preprocessing import LeakageSafePreprocessor  # noqa: E402

# Categorical palette validated with the dataviz six-check script (light mode).
# The amber series is always drawn dashed and direct-labeled, so the green/amber
# CVD floor band is covered by secondary encoding.
COLORS = {
    "model": "#2563EB",
    "altman": "#D97706",
    "random": "#6B7280",
    "reference": "#111827",
}


@dataclass
class CostAnalysisMetadata:
    results_dir: str
    data: str
    censoring: str
    winners: dict
    runs: int
    estimators: int
    seed: int
    fn_cost_ratios: list
    headline_fn_cost: float
    generated_at: str


def select_winners(results_dir: Path) -> dict[int, tuple[str, str]]:
    """Validation-selected best classical (model, block) per horizon."""

    leaderboard = pd.read_csv(results_dir / "model_leaderboard.csv")
    leaderboard = leaderboard[leaderboard["label_strategy"].eq("within_horizon")]
    best = (
        leaderboard.sort_values("validation_pr_auc_mean", ascending=False)
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
    )
    return {int(r.horizon): (str(r.model), str(r.feature_block)) for r in best.itertuples(index=False)}


def capacity_curve(y: np.ndarray, score: np.ndarray, k_grid: np.ndarray) -> pd.DataFrame:
    """Caught/missed failures when reviewing the top K% by score.

    Ties are broken by a stable sort on the underlying row order, which is
    deterministic for a fixed input frame.
    """

    order = np.argsort(-score, kind="stable")
    sorted_y = y[order]
    cum_caught = np.cumsum(sorted_y)
    n, positives = len(y), int(y.sum())
    rows = []
    for k in k_grid:
        n_top = max(1, int(np.ceil(k * n)))
        caught = int(cum_caught[n_top - 1])
        rows.append(
            {
                "k_pct": 100 * k,
                "review_n": n_top,
                "caught": caught,
                "missed": positives - caught,
                "recall": caught / positives if positives else np.nan,
                "precision": caught / n_top,
            }
        )
    return pd.DataFrame(rows)


def expected_cost_per_1000(review_n: np.ndarray, missed: np.ndarray, n: int, c_fn: float) -> np.ndarray:
    """Expected cost of the review policy, normalised per 1,000 firms."""

    return (c_fn * missed + review_n) / n * 1000.0


def net_benefit_curve(y: np.ndarray, prob: np.ndarray, pt_grid: np.ndarray) -> pd.DataFrame:
    """Vickers-Elkin net benefit of thresholding calibrated probabilities."""

    n, positives = len(y), int(y.sum())
    rows = []
    for pt in pt_grid:
        flag = prob >= pt
        tp = int((flag & (y == 1)).sum())
        fp = int((flag & (y == 0)).sum())
        odds = pt / (1 - pt)
        rows.append(
            {
                "threshold_pct": 100 * pt,
                "net_benefit_model": (tp - fp * odds) / n,
                "net_benefit_treat_all": (positives - (n - positives) * odds) / n,
            }
        )
    return pd.DataFrame(rows)


def fit_winner_probs(
    samples: pd.DataFrame,
    y: pd.Series,
    features: list[str],
    model_name: str,
    runs: int,
    seed: int,
    estimators: int,
    n_jobs: int,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Refit the winning model over the undersampling runs.

    Returns validation labels, per-run calibrated validation probabilities,
    test labels, and per-run calibrated test probabilities — all under the
    pipeline's leakage discipline (train-core fit, calibration-split map).
    """

    masks = {phase: phase_mask(samples, phase) for phase in SPLITS}
    X_train = samples.loc[masks["train_core"], features]
    y_train = y.loc[masks["train_core"]].reset_index(drop=True)
    X_cal = samples.loc[masks["calibration"], features]
    y_cal = y.loc[masks["calibration"]].reset_index(drop=True)
    X_val = samples.loc[masks["validation"], features]
    y_val = y.loc[masks["validation"]].reset_index(drop=True)
    X_test = samples.loc[masks["test"], features]
    y_test = y.loc[masks["test"]].reset_index(drop=True)

    binary_like = {c for c in features if c in BINARY_LIKE_FEATURES}
    pre = LeakageSafePreprocessor(binary_like=binary_like)
    pre.fit(X_train)
    Xt_train = pre.transform(X_train).reset_index(drop=True)
    Xt_cal = pre.transform(X_cal).reset_index(drop=True)
    Xt_val = pre.transform(X_val).reset_index(drop=True)
    Xt_test = pre.transform(X_test).reset_index(drop=True)

    val_probs, test_probs = [], []
    for run in range(runs):
        train_idx = balanced_train_indices(y_train, seed + run)
        model = make_model(model_name, seed + run, estimators, n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            warnings.simplefilter("ignore", category=FutureWarning)
            model.fit(Xt_train.iloc[train_idx], y_train.iloc[train_idx])
        raw_cal = model_score(model, Xt_cal)
        calibrator, calibrator_kind = fit_calibrator(raw_cal, y_cal)
        val_probs.append(apply_calibrator(calibrator, calibrator_kind, model_score(model, Xt_val)))
        test_probs.append(apply_calibrator(calibrator, calibrator_kind, model_score(model, Xt_test)))
    return y_val.to_numpy(), val_probs, y_test.to_numpy(), test_probs


def run(args: argparse.Namespace) -> None:
    results_dir: Path = args.results_dir
    out_dir = results_dir / "dissertation" / "cost_analysis"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    # Inherit the labelling regime of the benchmark being analysed so the same
    # script serves both the naive and the censoring-aware results directories.
    censoring = "naive"
    metadata_path = results_dir / "run_metadata.json"
    if metadata_path.exists():
        censoring = json.loads(metadata_path.read_text()).get("censoring", "naive")

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    fn_ratios = [float(x) for x in args.fn_cost_ratios.split(",") if x.strip()]
    winners = select_winners(results_dir)
    winners = {h: winners[h] for h in horizons if h in winners}

    df = load_dataset(args.data)
    macro_path = results_dir / "fred_macro_annual.csv"
    if macro_path.exists():
        macro = pd.read_csv(macro_path)
    else:
        macro, _ = build_macro_features(args.cache_dir, refresh=False)
    features_df, _summary = build_feature_frame(df, macro)

    # Extend below 0.5% so the low-cost-ratio optimum is interior, not a grid edge.
    k_grid = np.concatenate([[0.001, 0.0025], np.linspace(0.005, 0.20, 40)])
    pt_grid = np.linspace(0.005, 0.20, 40)
    capacity_budgets = [0.01, 0.05, 0.10]

    cost_rows, nb_rows, savings_rows, optimal_rows = [], [], [], []

    for horizon in horizons:
        model_name, block = winners[horizon]
        print(f"[cost h={horizon}] refitting {model_name} on {block} x {args.runs} runs", flush=True)
        samples, y = build_samples(features_df, horizon, "within_horizon", censoring=censoring)
        features = [f for f in FEATURE_BLOCKS[block] if f in samples.columns]
        _y_val, _val_probs, y_test, per_run_probs = fit_winner_probs(
            samples, y, features, model_name, args.runs, args.seed, args.estimators, args.n_jobs
        )
        n, positives = len(y_test), int(y_test.sum())

        # Altman-Z is reconstructed inside the feature frame; higher Z = safer,
        # so the untrained risk ranking is -Z.  NaN ratios (safe-division) get
        # the median score, i.e. a neutral rank.
        test_mask = phase_mask(samples, "test")
        altman = -samples.loc[test_mask, "altman_z"].to_numpy(dtype=float)
        altman = np.where(np.isfinite(altman), altman, np.nanmedian(altman))

        model_curves = [capacity_curve(y_test, p, k_grid) for p in per_run_probs]
        altman_curve = capacity_curve(y_test, altman, k_grid)

        for i, k in enumerate(k_grid):
            review_n = model_curves[0]["review_n"].iloc[i]
            caught = np.array([c["caught"].iloc[i] for c in model_curves], dtype=float)
            missed = positives - caught
            base = {
                "horizon": horizon,
                "model": model_name,
                "feature_block": block,
                "k_pct": 100 * k,
                "review_n": int(review_n),
                "test_n": n,
                "test_positive": positives,
            }
            row = {
                **base,
                "strategy": "model",
                "recall_mean": float(np.mean(caught) / positives),
                "recall_std": float(np.std(caught, ddof=1) / positives) if len(caught) > 1 else 0.0,
            }
            for c_fn in fn_ratios:
                costs = expected_cost_per_1000(review_n, missed, n, c_fn)
                row[f"cost{c_fn:g}_per_1000_mean"] = float(np.mean(costs))
                row[f"cost{c_fn:g}_per_1000_std"] = float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0
            cost_rows.append(row)

            alt_missed = positives - altman_curve["caught"].iloc[i]
            alt_row = {**base, "strategy": "altman_z", "recall_mean": float(altman_curve["recall"].iloc[i]), "recall_std": 0.0}
            rand_missed = positives * (1 - k)
            rand_row = {**base, "strategy": "random", "recall_mean": float(k), "recall_std": 0.0}
            for c_fn in fn_ratios:
                alt_row[f"cost{c_fn:g}_per_1000_mean"] = float(expected_cost_per_1000(review_n, alt_missed, n, c_fn))
                alt_row[f"cost{c_fn:g}_per_1000_std"] = 0.0
                rand_row[f"cost{c_fn:g}_per_1000_mean"] = float(expected_cost_per_1000(review_n, rand_missed, n, c_fn))
                rand_row[f"cost{c_fn:g}_per_1000_std"] = 0.0
            cost_rows.append(alt_row)
            cost_rows.append(rand_row)

        # Net benefit uses the calibrated probabilities directly.
        nb_curves = [net_benefit_curve(y_test, p, pt_grid) for p in per_run_probs]
        for i, pt in enumerate(pt_grid):
            nb_vals = np.array([c["net_benefit_model"].iloc[i] for c in nb_curves])
            nb_rows.append(
                {
                    "horizon": horizon,
                    "threshold_pct": 100 * pt,
                    "net_benefit_model_mean": float(np.mean(nb_vals)),
                    "net_benefit_model_std": float(np.std(nb_vals, ddof=1)) if len(nb_vals) > 1 else 0.0,
                    "net_benefit_treat_all": float(nb_curves[0]["net_benefit_treat_all"].iloc[i]),
                    "net_benefit_treat_none": 0.0,
                }
            )

        # Capacity savings at the paper's budgets, headline cost ratio.
        c_fn = args.headline_fn_cost
        cost_none = c_fn * positives / n * 1000.0
        for budget in capacity_budgets:
            idx = int(np.argmin(np.abs(k_grid - budget)))
            review_n = model_curves[0]["review_n"].iloc[idx]
            caught = np.array([c["caught"].iloc[idx] for c in model_curves], dtype=float)
            cost_model = float(np.mean(expected_cost_per_1000(review_n, positives - caught, n, c_fn)))
            alt_caught = altman_curve["caught"].iloc[idx]
            cost_alt = float(expected_cost_per_1000(review_n, positives - alt_caught, n, c_fn))
            savings_rows.append(
                {
                    "horizon": horizon,
                    "k_pct": 100 * k_grid[idx],
                    "model_recall": float(np.mean(caught) / positives),
                    "altman_recall": float(alt_caught / positives),
                    "cost_model_per_1000": cost_model,
                    "cost_altman_per_1000": cost_alt,
                    "cost_review_none_per_1000": cost_none,
                    "savings_vs_none_pct": 100 * (cost_none - cost_model) / cost_none,
                    "savings_vs_altman_pct": 100 * (cost_alt - cost_model) / cost_alt,
                }
            )

        # Optimal operating capacity per cost ratio (mean cost across runs).
        for c_fn in fn_ratios:
            mean_costs = np.array(
                [
                    np.mean(
                        expected_cost_per_1000(
                            model_curves[0]["review_n"].iloc[i],
                            positives - np.array([c["caught"].iloc[i] for c in model_curves], dtype=float),
                            n,
                            c_fn,
                        )
                    )
                    for i in range(len(k_grid))
                ]
            )
            alt_costs = np.array(
                [
                    expected_cost_per_1000(
                        altman_curve["review_n"].iloc[i], positives - altman_curve["caught"].iloc[i], n, c_fn
                    )
                    for i in range(len(k_grid))
                ]
            )
            best_i, alt_i = int(np.argmin(mean_costs)), int(np.argmin(alt_costs))
            cost_none = c_fn * positives / n * 1000.0
            optimal_rows.append(
                {
                    "horizon": horizon,
                    "fn_cost_ratio": c_fn,
                    "optimal_k_pct_model": 100 * k_grid[best_i],
                    "optimal_cost_model_per_1000": float(mean_costs[best_i]),
                    "optimal_k_pct_altman": 100 * k_grid[alt_i],
                    "optimal_cost_altman_per_1000": float(alt_costs[alt_i]),
                    "cost_review_none_per_1000": cost_none,
                    "cost_review_all_per_1000": 1000.0,
                    "savings_vs_none_pct": 100 * (cost_none - mean_costs[best_i]) / cost_none,
                    "savings_vs_altman_pct": 100 * (alt_costs[alt_i] - mean_costs[best_i]) / alt_costs[alt_i],
                }
            )

    cost_df = pd.DataFrame(cost_rows)
    nb_df = pd.DataFrame(nb_rows)
    savings_df = pd.DataFrame(savings_rows)
    optimal_df = pd.DataFrame(optimal_rows)
    cost_df.to_csv(out_dir / "cost_curves.csv", index=False)
    nb_df.to_csv(out_dir / "net_benefit_curves.csv", index=False)
    savings_df.to_csv(out_dir / "capacity_savings.csv", index=False)
    optimal_df.to_csv(out_dir / "optimal_operating_points.csv", index=False)

    _make_figures(cost_df, nb_df, savings_df, winners, args.headline_fn_cost, fig_dir, n_runs=args.runs)
    _write_readme(out_dir, savings_df, optimal_df, winners, args.headline_fn_cost, censoring)

    from datetime import datetime

    meta = CostAnalysisMetadata(
        results_dir=str(results_dir),
        data=str(args.data),
        censoring=censoring,
        winners={str(h): list(w) for h, w in winners.items()},
        runs=args.runs,
        estimators=args.estimators,
        seed=args.seed,
        fn_cost_ratios=fn_ratios,
        headline_fn_cost=args.headline_fn_cost,
        generated_at=datetime.now().isoformat(timespec="seconds"),
    )
    (out_dir / "cost_analysis_metadata.json").write_text(json.dumps(asdict(meta), indent=2) + "\n")
    print(f"Saved cost analysis to {out_dir}")


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)


def _make_figures(cost_df, nb_df, savings_df, winners, c_fn, fig_dir: Path, n_runs: int = 10) -> None:
    horizons = sorted(cost_df["horizon"].unique())
    cost_col = f"cost{c_fn:g}_per_1000_mean"
    std_col = f"cost{c_fn:g}_per_1000_std"

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 4.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        sub = cost_df[cost_df["horizon"].eq(h)]
        m = sub[sub["strategy"].eq("model")]
        a = sub[sub["strategy"].eq("altman_z")]
        r = sub[sub["strategy"].eq("random")]
        none_cost = c_fn * m["test_positive"].iloc[0] / m["test_n"].iloc[0] * 1000.0
        band = 1.96 * m[std_col] / np.sqrt(max(1, n_runs))
        ax.plot(m["k_pct"], m[cost_col], color=COLORS["model"], lw=2, label="ML model")
        ax.fill_between(m["k_pct"], m[cost_col] - band, m[cost_col] + band, color=COLORS["model"], alpha=0.15, lw=0)
        ax.plot(a["k_pct"], a[cost_col], color=COLORS["altman"], lw=2, ls="--", label="Altman Z (1968)")
        ax.plot(r["k_pct"], r[cost_col], color=COLORS["random"], lw=1.5, ls=":", label="Random review")
        ax.axhline(none_cost, color=COLORS["reference"], lw=1, ls=(0, (1, 3)), label="Review nobody")
        best_i = int(np.argmin(m[cost_col].to_numpy()))
        ax.plot(m["k_pct"].iloc[best_i], m[cost_col].iloc[best_i], "o", color=COLORS["model"], ms=6)
        model_name, block = winners[h]
        ax.set_title(f"h={h} ({model_name})", fontsize=11)
        ax.set_xlabel("Review capacity K (% of firms)")
        _style_axis(ax)
    axes[0].set_ylabel(f"Expected cost per 1,000 firms\n(FN = {c_fn:g}x review cost)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Expected cost vs analyst review capacity (held-out test 2015-2018)", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "cost_vs_capacity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 4.0))
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        sub = nb_df[nb_df["horizon"].eq(h)]
        band = 1.96 * sub["net_benefit_model_std"] / np.sqrt(10)
        ax.plot(sub["threshold_pct"], 1000 * sub["net_benefit_model_mean"], color=COLORS["model"], lw=2, label="ML model")
        ax.fill_between(
            sub["threshold_pct"],
            1000 * (sub["net_benefit_model_mean"] - band),
            1000 * (sub["net_benefit_model_mean"] + band),
            color=COLORS["model"],
            alpha=0.15,
            lw=0,
        )
        ax.plot(
            sub["threshold_pct"], 1000 * sub["net_benefit_treat_all"], color=COLORS["altman"], lw=2, ls="--", label="Review everybody"
        )
        ax.axhline(0, color=COLORS["reference"], lw=1, ls=(0, (1, 3)), label="Review nobody")
        ax.set_ylim(bottom=max(-5, ax.get_ylim()[0]))
        ax.set_title(f"h={h}", fontsize=11)
        ax.set_xlabel("Risk threshold (%)")
        _style_axis(ax)
    axes[0].set_ylabel("Net benefit per 1,000 firms")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Decision-curve (net benefit) analysis of calibrated risk scores", y=1.02, fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "net_benefit.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    at5 = savings_df[np.isclose(savings_df["k_pct"], savings_df["k_pct"].unique()[np.argmin(np.abs(savings_df["k_pct"].unique() - 5.0))])]
    x = np.arange(len(at5))
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - width / 2, at5["savings_vs_none_pct"], width, color=COLORS["model"], label="ML model")
    alt_savings = 100 * (at5["cost_review_none_per_1000"] - at5["cost_altman_per_1000"]) / at5["cost_review_none_per_1000"]
    ax.bar(x + width / 2, alt_savings, width, color=COLORS["altman"], hatch="//", label="Altman Z (1968)")
    for xi, v in zip(x - width / 2, at5["savings_vs_none_pct"]):
        ax.text(xi, v + 0.5, f"{v:.0f}%", ha="center", fontsize=9)
    for xi, v in zip(x + width / 2, alt_savings):
        ax.text(xi, v + 0.5, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [f"h={h}" for h in at5["horizon"]])
    ax.set_ylabel("Expected cost avoided vs reviewing nobody (%)")
    ax.set_title("Value of the model at a 5% analyst review budget (FN = 10x review cost)")
    ax.legend(frameon=False)
    _style_axis(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "savings_at_5pct.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_readme(out_dir: Path, savings_df, optimal_df, winners, c_fn, censoring: str) -> None:
    lines = [
        "# Cost / Decision-Curve Analysis",
        "",
        "Generated by `cost_benefit_analysis.py`.",
        "",
        "## Setup",
        f"- Labelling regime of the analysed benchmark: `{censoring}`.",
        "- Systems: the validation-selected best classical model per horizon, re-fitted with the",
        "  pipeline's leakage discipline over the same undersampling seeds; an untrained Altman-Z",
        "  ranking; random review; review-nobody; review-everybody.",
        "- Cost model: reviewing a firm costs 1 unit and prevents a miss; a missed failure costs",
        f"  `c_fn` units (headline `c_fn = {c_fn:g}`, matching the benchmark's cost-weighted metric).",
        "- All curves are computed on the held-out test years (2015-2018) only.",
        "",
        "## Winners analysed",
    ]
    for h, (m, b) in sorted(winners.items()):
        lines.append(f"- h={h}: `{m}` on `{b}`.")
    lines += ["", "## Headline numbers (5% review budget, cost ratio 10)"]
    at5 = savings_df[np.isclose(savings_df["k_pct"], 5.0, atol=0.5)]
    for r in at5.itertuples(index=False):
        lines.append(
            f"- h={int(r.horizon)}: model catches {100 * r.model_recall:.0f}% of failures "
            f"(Altman {100 * r.altman_recall:.0f}%), avoiding {r.savings_vs_none_pct:.0f}% of the "
            f"review-nobody cost and {r.savings_vs_altman_pct:.0f}% of the Altman-policy cost."
        )
    lines += ["", "## Optimal capacity by cost ratio (model)"]
    for r in optimal_df.itertuples(index=False):
        lines.append(
            f"- h={int(r.horizon)}, c_fn={r.fn_cost_ratio:g}: K* = {r.optimal_k_pct_model:.1f}% "
            f"of firms, expected cost {r.optimal_cost_model_per_1000:.0f}/1,000 firms "
            f"({r.savings_vs_none_pct:.0f}% below review-nobody)."
        )
    lines += [
        "",
        "## Files",
        "- `cost_curves.csv`: expected cost and recall over the capacity grid, per strategy.",
        "- `capacity_savings.csv`: savings at the 1% / 5% / 10% budgets.",
        "- `optimal_operating_points.csv`: cost-minimising capacity per cost ratio.",
        "- `net_benefit_curves.csv`: decision-curve net benefit vs treat-all / treat-none.",
        "- `figures/`: cost-vs-capacity, net-benefit, and savings figures.",
        "",
        "## Caveats",
        "- The 1-unit review cost and the assumption that review prevents a miss are stated",
        "  modelling choices; results scale linearly in the cost ratio and are reported for",
        "  several ratios in `optimal_operating_points.csv`.",
        "- Top-K selections inherit the pipeline's deterministic tie-breaking on isotonic",
        "  probability plateaus.",
    ]
    (out_dir / "COST_ANALYSIS_README.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cost / decision-curve analysis for the bankruptcy benchmark.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    parser.add_argument("--horizons", default="1,2,3,4,5")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--fn-cost-ratios", default="5,10,25,50,100")
    parser.add_argument("--headline-fn-cost", type=float, default=10.0)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
