#!/usr/bin/env python3
"""Conformal false-negative-rate control for bankruptcy early warning.

The pipeline's F2-threshold gives a recall-oriented operating point but no
guarantee.  This script adds a **split-conformal miss-rate guarantee**: choose
the alert threshold as a conformal quantile of the *failing firms'* calibrated
risk scores on a held-out calibration-for-conformal window, so that — under
exchangeability — a new failing firm is missed with probability at most
``alpha``:

    t_alpha = the k-th smallest positive-class score, k = floor(alpha * (n+1)),

flag every firm with ``p >= t_alpha``.  With k = 0 the threshold is 0 (flag
everyone).  Because bankruptcy panels are NOT exchangeable across time (the
2015-2018 test window is a different regime from 2012-2014), the empirical
question this script answers is: *how well does the distribution-free
guarantee transport across the regime shift, and what review burden does it
imply?*  Realized miss rates are reported per horizon, per target alpha, and
per test year, next to the pipeline's F2 threshold for context.

Design choices:

- Conformal calibration uses the VALIDATION window (2012-2014): the
  probability calibrator is fitted on 2010-2011 (as in the pipeline), so the
  conformal quantile is computed on scores the calibrator never saw.
- The winner model per horizon is re-fitted with the pipeline's leakage
  discipline over the same undersampling seeds (via
  ``cost_benefit_analysis.fit_winner_probs``).

Run from the repo root:

    .venv/bin/python conformal_risk_analysis.py \
        --results-dir results/research_horizon_ensemble_main
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bankruptcy_research.constants import DEFAULT_DATA_PATH, FEATURE_BLOCKS  # noqa: E402
from bankruptcy_research.data import load_dataset  # noqa: E402
from bankruptcy_research.features import build_feature_frame  # noqa: E402
from bankruptcy_research.labels import build_samples, phase_mask  # noqa: E402
from bankruptcy_research.macro import build_macro_features  # noqa: E402
from bankruptcy_research.metrics import select_threshold  # noqa: E402

from cost_benefit_analysis import COLORS, fit_winner_probs, select_winners  # noqa: E402


@dataclass
class ConformalMetadata:
    results_dir: str
    censoring: str
    winners: dict
    alphas: list
    runs: int
    estimators: int
    seed: int
    generated_at: str


def conformal_threshold(pos_scores: np.ndarray, alpha: float) -> float:
    """Split-conformal miss-rate threshold from positive-class scores."""

    n = len(pos_scores)
    k = int(np.floor(alpha * (n + 1)))
    if k <= 0:
        return 0.0
    return float(np.sort(pos_scores)[k - 1])


def run(args: argparse.Namespace) -> None:
    results_dir: Path = args.results_dir
    out_dir = results_dir / "dissertation" / "conformal"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    censoring = "naive"
    metadata_path = results_dir / "run_metadata.json"
    if metadata_path.exists():
        censoring = json.loads(metadata_path.read_text()).get("censoring", "naive")

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    winners = select_winners(results_dir)
    winners = {h: winners[h] for h in horizons if h in winners}

    df = load_dataset(args.data)
    macro_path = results_dir / "fred_macro_annual.csv"
    macro = pd.read_csv(macro_path) if macro_path.exists() else build_macro_features(args.cache_dir, False)[0]
    features_df, _ = build_feature_frame(df, macro)

    rows, year_rows = [], []
    for horizon in horizons:
        model_name, block = winners[horizon]
        print(f"[conformal h={horizon}] refitting {model_name} on {block} x {args.runs} runs", flush=True)
        samples, y = build_samples(features_df, horizon, "within_horizon", censoring=censoring)
        features = [f for f in FEATURE_BLOCKS[block] if f in samples.columns]
        y_val, val_probs, y_test, test_probs = fit_winner_probs(
            samples, y, features, model_name, args.runs, args.seed, args.estimators, args.n_jobs
        )
        test_years = samples.loc[phase_mask(samples, "test"), "basis_year"].to_numpy()
        n_val_pos = int(y_val.sum())

        for alpha in alphas:
            per_run = {"fnr": [], "flag": [], "fnr_naive": [], "flag_naive": [], "fnr_f2": [], "flag_f2": []}
            per_year_fnr: dict[int, list[float]] = {int(yy): [] for yy in np.unique(test_years)}
            for p_val, p_test in zip(val_probs, test_probs):
                pos_scores = p_val[y_val == 1]
                t_conf = conformal_threshold(pos_scores, alpha)
                # Naive quantile with no finite-sample correction, for contrast.
                t_naive = float(np.quantile(pos_scores, alpha)) if len(pos_scores) else 0.0
                t_f2 = select_threshold(pd.Series(y_val), p_val)
                for key, t in [("", t_conf), ("_naive", t_naive), ("_f2", t_f2)]:
                    flagged = p_test >= t
                    missed = int(((~flagged) & (y_test == 1)).sum())
                    per_run[f"fnr{key}"].append(missed / max(1, int(y_test.sum())))
                    per_run[f"flag{key}"].append(float(flagged.mean()))
                for yy in per_year_fnr:
                    m = test_years == yy
                    pos_y = int(y_test[m].sum())
                    if pos_y:
                        per_year_fnr[yy].append(int(((p_test[m] < t_conf) & (y_test[m] == 1)).sum()) / pos_y)

            def _ci(vals: list[float]) -> tuple[float, float, float]:
                arr = np.asarray(vals, dtype=float)
                half = 1.96 * arr.std(ddof=1) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
                return float(arr.mean()), float(arr.mean() - half), float(arr.mean() + half)

            fnr_m, fnr_lo, fnr_hi = _ci(per_run["fnr"])
            flag_m, _, _ = _ci(per_run["flag"])
            rows.append(
                {
                    "horizon": horizon,
                    "model": model_name,
                    "feature_block": block,
                    "alpha_target_fnr": alpha,
                    "n_conformal_positives": n_val_pos,
                    "realized_fnr_mean": fnr_m,
                    "realized_fnr_ci_low": fnr_lo,
                    "realized_fnr_ci_high": fnr_hi,
                    "flagged_share_mean": flag_m,
                    "naive_quantile_fnr_mean": float(np.mean(per_run["fnr_naive"])),
                    "naive_quantile_flagged_mean": float(np.mean(per_run["flag_naive"])),
                    "f2_threshold_fnr_mean": float(np.mean(per_run["fnr_f2"])),
                    "f2_threshold_flagged_mean": float(np.mean(per_run["flag_f2"])),
                    "guarantee_held": bool(fnr_m <= alpha),
                }
            )
            for yy, vals in per_year_fnr.items():
                if vals:
                    year_rows.append(
                        {
                            "horizon": horizon,
                            "alpha_target_fnr": alpha,
                            "test_basis_year": yy,
                            "realized_fnr_mean": float(np.mean(vals)),
                        }
                    )

    fnr_df = pd.DataFrame(rows)
    year_df = pd.DataFrame(year_rows)
    fnr_df.to_csv(out_dir / "conformal_fnr.csv", index=False)
    year_df.to_csv(out_dir / "conformal_fnr_by_year.csv", index=False)
    _make_figure(fnr_df, fig_dir)
    _write_readme(out_dir, fnr_df, winners, censoring)

    from datetime import datetime

    meta = ConformalMetadata(
        results_dir=str(results_dir),
        censoring=censoring,
        winners={str(h): list(w) for h, w in winners.items()},
        alphas=alphas,
        runs=args.runs,
        estimators=args.estimators,
        seed=args.seed,
        generated_at=datetime.now().isoformat(timespec="seconds"),
    )
    (out_dir / "conformal_metadata.json").write_text(json.dumps(asdict(meta), indent=2) + "\n")
    print(f"Saved conformal analysis to {out_dir}")


def _make_figure(fnr_df: pd.DataFrame, fig_dir: Path) -> None:
    horizons = sorted(fnr_df["horizon"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ax = axes[0]
    for i, h in enumerate(horizons):
        sub = fnr_df[fnr_df["horizon"].eq(h)].sort_values("alpha_target_fnr")
        shade = 0.35 + 0.65 * (i + 1) / len(horizons)
        ax.errorbar(
            100 * sub["alpha_target_fnr"],
            100 * sub["realized_fnr_mean"],
            yerr=[
                100 * (sub["realized_fnr_mean"] - sub["realized_fnr_ci_low"]),
                100 * (sub["realized_fnr_ci_high"] - sub["realized_fnr_mean"]),
            ],
            marker="o",
            ms=4,
            lw=1.8,
            color=COLORS["model"],
            alpha=shade,
            label=f"h={h}",
        )
    lim = 100 * fnr_df["alpha_target_fnr"].max() * 1.15
    ax.plot([0, lim], [0, lim], color=COLORS["reference"], lw=1, ls=(0, (1, 3)), label="Guarantee bound")
    ax.set_xlabel("Target miss rate α (%)")
    ax.set_ylabel("Realized test miss rate (%)")
    ax.set_title("Conformal FNR guarantee vs held-out reality")
    ax.legend(frameon=False, fontsize=8, ncols=2)

    ax = axes[1]
    for i, h in enumerate(horizons):
        sub = fnr_df[fnr_df["horizon"].eq(h)].sort_values("alpha_target_fnr")
        shade = 0.35 + 0.65 * (i + 1) / len(horizons)
        ax.plot(
            100 * sub["alpha_target_fnr"],
            100 * sub["flagged_share_mean"],
            marker="o",
            ms=4,
            lw=1.8,
            color=COLORS["altman"],
            alpha=shade,
            label=f"h={h}",
        )
    ax.set_xlabel("Target miss rate α (%)")
    ax.set_ylabel("Firms flagged for review (%)")
    ax.set_title("Review burden of the guarantee")
    ax.legend(frameon=False, fontsize=8, ncols=2)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(fig_dir / "conformal_fnr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_readme(out_dir: Path, fnr_df: pd.DataFrame, winners: dict, censoring: str) -> None:
    lines = [
        "# Conformal Miss-Rate Control",
        "",
        "Generated by `conformal_risk_analysis.py`.",
        "",
        f"- Labelling regime: `{censoring}`; conformal calibration on validation (2012-2014)",
        "  positive-class scores; probability calibration on 2010-2011 as in the pipeline.",
        "- Threshold: k-th smallest failing-firm score, k = floor(alpha*(n+1)) — a",
        "  distribution-free FNR <= alpha guarantee under exchangeability.",
        "- Test years 2015-2018 are a different regime, so realized miss rates measure how",
        "  the guarantee transports across temporal shift.",
        "",
        "| h | alpha | realized FNR [95% CI] | flagged | guarantee held |",
        "|---|---|---|---|---|",
    ]
    for r in fnr_df.itertuples(index=False):
        lines.append(
            f"| {r.horizon} | {r.alpha_target_fnr:.0%} | {r.realized_fnr_mean:.1%} "
            f"[{r.realized_fnr_ci_low:.1%}, {r.realized_fnr_ci_high:.1%}] "
            f"| {r.flagged_share_mean:.1%} | {'yes' if r.guarantee_held else 'NO'} |"
        )
    lines += [
        "",
        "Files: `conformal_fnr.csv`, `conformal_fnr_by_year.csv`, `figures/conformal_fnr.png`.",
    ]
    (out_dir / "CONFORMAL_README.md").write_text("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Conformal FNR control for the bankruptcy benchmark.")
    parser.add_argument("--results-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    parser.add_argument("--horizons", default="1,2,3,4,5")
    parser.add_argument("--alphas", default="0.05,0.10,0.20,0.30")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
