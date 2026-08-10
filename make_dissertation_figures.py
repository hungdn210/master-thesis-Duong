#!/usr/bin/env python3
"""Publication-quality figures for the Research Report.

Generates seven dissertation figures from the saved benchmark CSVs, one per
core claim, with a single shared visual system (validated colour palette,
consistent typography, no chartjunk). Each figure is written as 300-dpi PNG
and vector PDF into --out (default docs/figures/), so re-running after a
benchmark refresh updates every figure in one command:

    .venv/bin/python make_dissertation_figures.py

Figures (numbered by order of appearance in the Research Report)
  01 failures by prediction year with the chronological split bands
  02 horizon decay: ROC-AUC and AP-lift by horizon, naive vs censoring-aware
  03 reliability (calibration) curves for the per-horizon winners
  04 model families: mean test ROC-AUC per model, coloured by family
  05 feature blocks: delta ROC vs raw baseline per block and horizon, with CIs
  06 survival deflation: legacy vs protocol-fair survival-minus-binary deltas
  07 SHAP global importance for the best one-year tree model
  08 expected cost vs review capacity (h = 1, 3, 5)
  09 conformal miss-rate guarantee: target vs realized, and review burden
  10 frozen vs walk-forward deployment (h = 1, 3, 5)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Categorical palette validated with the dataviz six-check script (light mode).
BLUE = "#2563EB"      # primary system / model under study
AMBER = "#D97706"     # comparison / legacy / baseline policy
GREEN = "#059669"     # alternative regime (aware, walk-forward, survival-fair)
GRAY = "#6B7280"      # neutral references
INK = "#111827"       # reference lines, text emphasis
LIGHT = "#9CA3AF"

plt.rcParams.update(
    {
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.22,
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


def _best_per_horizon(lb: pd.DataFrame) -> pd.DataFrame:
    lb = lb[lb["label_strategy"].eq("within_horizon")]
    return (
        lb.sort_values("validation_pr_auc_mean", ascending=False)
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------- figure 01
def fig01_failures_by_year(main_dir: Path, out: Path) -> None:
    t1 = pd.read_csv(main_dir / "table1_reconstructed.csv")
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    bands = [
        (1999.5, 2009.5, "Train core", "#DBEAFE"),
        (2009.5, 2011.5, "Calibrate", "#FEF3C7"),
        (2011.5, 2014.5, "Validate", "#E5E7EB"),
        (2014.5, 2018.5, "Test", "#D1FAE5"),
    ]
    for x0, x1, label, color in bands:
        ax.axvspan(x0, x1, color=color, alpha=0.8, lw=0, zorder=0)
        ax.annotate(label, xy=((x0 + x1) / 2, 61), ha="center", fontsize=8.5, color=INK)
    ax.bar(t1["prediction_year"], t1["bankrupt_firms"], color=BLUE, width=0.72, zorder=3)
    for _, r in t1.iterrows():
        if r["bankrupt_firms"] >= 40 or r["prediction_year"] in (2000, 2018, 2019):
            ax.annotate(int(r["bankrupt_firms"]), xy=(r["prediction_year"], r["bankrupt_firms"]),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, 66)
    ax.set_xticks(range(2000, 2020, 2))
    ax.set_xlabel("Prediction (basis) year")
    ax.set_ylabel("Bankruptcies")
    ax.set_title("Failures cluster in the crisis; the test window is a calmer regime")
    _save(fig, out, "fig01_failures_by_year")


# ---------------------------------------------------------------- figure 02
def fig02_horizon_decay(main_dir: Path, aware_dir: Path, out: Path) -> None:
    naive = _best_per_horizon(pd.read_csv(main_dir / "model_leaderboard.csv"))
    aware = _best_per_horizon(pd.read_csv(aware_dir / "model_leaderboard.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax = axes[0]
    for df, color, label in [(naive, BLUE, "Conventional labels"), (aware, GREEN, "Censoring-aware labels")]:
        ax.plot(df["horizon"], df["test_roc_auc_mean"], color=color, lw=2, marker="o", ms=5, label=label)
        if {"test_roc_auc_ci95_low", "test_roc_auc_ci95_high"} <= set(df.columns):
            ax.fill_between(
                df["horizon"], df["test_roc_auc_ci95_low"], df["test_roc_auc_ci95_high"],
                color=color, alpha=0.14, lw=0,
            )
    ax.set_xticks(naive["horizon"])
    ax.set_xlabel("Prediction horizon (years)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("(a) Discrimination decays with horizon")
    ax.legend(loc="lower left", fontsize=9)

    ax = axes[1]
    for df, color in [(naive, BLUE), (aware, GREEN)]:
        ax.plot(df["horizon"], df["test_pr_auc_ap_lift_mean"], color=color, lw=2, marker="o", ms=5)
    ax.axhline(1.0, color=INK, lw=1, ls=(0, (1, 3)))
    ax.annotate("no skill", xy=(4.6, 1.0), xytext=(0, 4), textcoords="offset points",
                fontsize=8.5, color=INK, ha="center")
    ax.set_xticks(naive["horizon"])
    ax.set_xlabel("Prediction horizon (years)")
    ax.set_ylabel("PR-AUC lift over prevalence (x)")
    ax.set_title("(b) Prevalence-normalised lift decays in lockstep")

    _save(fig, out, "fig02_horizon_decay")


# ---------------------------------------------------------------- figure 03
def fig03_calibration(main_dir: Path, out: Path) -> None:
    pts = pd.read_csv(main_dir / "calibration_curve_points.csv")
    winners = _best_per_horizon(pd.read_csv(main_dir / "model_leaderboard.csv"))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    top = 0.0
    for i, w in winners.iterrows():
        sub = pts[
            pts["system"].eq("model") & pts["split"].eq("test")
            & pts["name"].eq(w["model"]) & pts["feature_block"].eq(w["feature_block"])
            & pts["horizon"].eq(w["horizon"]) & pts["n"].gt(0)
        ]
        if sub.empty:
            continue
        agg = (
            sub.assign(pw=sub["mean_predicted_risk"] * sub["n"], ow=sub["observed_event_rate"] * sub["n"])
            .groupby("bin")
            .agg(n=("n", "sum"), pw=("pw", "sum"), ow=("ow", "sum"))
        )
        agg = agg[agg["n"] >= 100]
        x = (agg["pw"] / agg["n"]).clip(lower=4e-3)
        y = (agg["ow"] / agg["n"]).clip(lower=4e-3)
        shade = 0.35 + 0.65 * (i + 1) / len(winners)
        ax.plot(x, y, lw=1.6, color=BLUE, alpha=shade, zorder=2, label=f"h = {int(w['horizon'])}")
        ax.scatter(x, y, s=8 + 65 * np.sqrt(agg["n"] / agg["n"].max()), color=BLUE,
                   alpha=shade, zorder=3, edgecolors="white", linewidths=0.6)
        top = max(top, x.max(), y.max())
    lo, hi = 4e-3, top * 1.5
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1, ls=(0, (1, 3)), zorder=1)
    ax.annotate("perfect calibration", xy=(0.013, 0.019), rotation=38, fontsize=8.5, color=INK, ha="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Mean predicted risk (log scale)")
    ax.set_ylabel("Observed failure rate (log scale)")
    ax.set_title("Where the firms are, probabilities are honest\n(marker size = number of test firms in bin)")
    ax.legend(fontsize=8.5, loc="upper left")
    _save(fig, out, "fig03_calibration")


# ---------------------------------------------------------------- figure 04
FAMILY = {
    "random_forest": ("Random forest", "Tree-based"),
    "extra_trees": ("Extra trees", "Tree-based"),
    "bagging_tree": ("Bagged trees", "Tree-based"),
    "catboost": ("CatBoost", "Tree-based"),
    "lightgbm": ("LightGBM", "Tree-based"),
    "hist_gradient_boosting": ("Hist-GBM", "Tree-based"),
    "gradient_boosting": ("Gradient boosting", "Tree-based"),
    "xgboost": ("XGBoost", "Tree-based"),
    "adaboost": ("AdaBoost", "Tree-based"),
    "decision_tree": ("Single decision tree", "Tree-based"),
    "logistic_regression": ("Logistic regression", "Linear / probabilistic"),
    "elastic_net_logistic": ("Elastic-net logistic", "Linear / probabilistic"),
    "ridge_classifier": ("Ridge classifier", "Linear / probabilistic"),
    "sgd_log_loss": ("SGD (log loss)", "Linear / probabilistic"),
    "gaussian_nb": ("Gaussian naive Bayes", "Linear / probabilistic"),
    "lda": ("LDA", "Linear / probabilistic"),
    "linear_svm": ("Linear SVM", "Kernel / instance / NN"),
    "rbf_svm": ("RBF-SVM", "Kernel / instance / NN"),
    "knn_5": ("k-NN (k=5)", "Kernel / instance / NN"),
    "mlp": ("MLP", "Kernel / instance / NN"),
    "gru": ("GRU", "Deep sequence"),
    "lstm": ("LSTM", "Deep sequence"),
    "itransformer": ("iTransformer", "Deep sequence"),
}
FAMILY_COLOR = {
    "Tree-based": BLUE,
    "Linear / probabilistic": AMBER,
    "Kernel / instance / NN": GRAY,
    "Deep sequence": GREEN,
}


def fig04_model_families(main_dir: Path, out: Path) -> None:
    ml = pd.read_csv(main_dir / "dissertation" / "table_ml_full_roc.csv")
    ml = ml.rename(columns={ml.columns[0]: "model"})
    rows = [(m, float(v)) for m, v in zip(ml["model"], ml["mean"])]
    seq = pd.read_csv(main_dir / "sequence_leaderboard.csv")
    seq_mean = seq.groupby("model")["test_roc_auc_mean"].mean()
    rows += [(m, float(v)) for m, v in seq_mean.items()]

    rows = [(m, v) for m, v in rows if m in FAMILY]
    rows.sort(key=lambda r: r[1])
    labels = [FAMILY[m][0] for m, _ in rows]
    fams = [FAMILY[m][1] for m, _ in rows]
    vals = [v for _, v in rows]
    colors = [FAMILY_COLOR[f] for f in fams]

    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    y = np.arange(len(rows))
    ax.hlines(y, 0.5, vals, color=colors, alpha=0.28, lw=1.4)
    ax.scatter(vals, y, s=42, color=colors, zorder=3)
    for yi, v in zip(y, vals):
        ax.annotate(f"{v:.3f}", xy=(v, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0.5, max(vals) + 0.05)
    ax.set_xlabel("Mean held-out test ROC-AUC across horizons")
    ax.set_title("Tree ensembles dominate; deep sequence models trail")
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", alpha=0)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAMILY_COLOR.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=9)
    _save(fig, out, "fig04_model_families")


# ----------------------------------------------------------------- figure 3
def fig05_feature_blocks(main_dir: Path, out: Path) -> None:
    fb = pd.read_csv(main_dir / "dissertation" / "robustness_feature_blocks.csv")
    block_names = {
        "raw_ratios": "+ finance ratios",
        "raw_ratios_temporal": "+ temporal deterioration",
        "raw_ratios_temporal_industry": "+ industry position",
        "full_macro": "+ macro context",
    }
    delta_col = "test_roc_auc_improvement"
    lo_col = "test_roc_auc_ci95_low_improvement"
    hi_col = "test_roc_auc_ci95_high_improvement"
    q_col = "test_roc_auc_q_value_bh_global"

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.3), sharey=True)
    for ax, (key, title) in zip(axes, block_names.items()):
        sub = fb[fb["feature_block"].eq(key)].sort_values("horizon")
        for _, r in sub.iterrows():
            h = r["horizon"]
            d = r[delta_col]
            lo = r[lo_col] if lo_col else np.nan
            hi = r[hi_col] if hi_col else np.nan
            robust = pd.notna(lo) and pd.notna(hi) and (lo > 0 or hi < 0)
            if q_col and pd.notna(r[q_col]):
                robust = robust and r[q_col] < 0.05
            color = BLUE if (robust and d > 0) else AMBER if (robust and d < 0) else LIGHT
            face = color if robust else "white"
            ax.errorbar(h, d, yerr=[[d - lo], [hi - d]] if lo_col else None,
                        fmt="o", ms=6, color=color, mfc=face, mew=1.6, capsize=3, lw=1.4)
        ax.axhline(0, color=INK, lw=1, ls=(0, (1, 3)))
        ax.set_title(title, fontsize=10)
        ax.set_xticks(sorted(sub["horizon"].unique()))
        ax.set_xlabel("Horizon")
    axes[0].set_ylabel("Δ test ROC-AUC vs raw block")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=BLUE, label="Robustly better"),
        plt.Line2D([], [], marker="o", ls="", color=AMBER, label="Robustly worse"),
        plt.Line2D([], [], marker="o", ls="", color=LIGHT, mfc="white", label="Inconclusive"),
    ]
    axes[3].legend(handles=handles, loc="upper left", fontsize=8.5)
    fig.suptitle("Engineered information helps only late: block-vs-raw ablation with 95% CIs", y=1.04, fontsize=11.5)
    _save(fig, out, "fig05_feature_blocks")


# ----------------------------------------------------------------- figure 4
def fig06_survival_deflation(main_dir: Path, out: Path) -> None:
    legacy = pd.read_csv(main_dir / "survival_vs_binary.csv")
    matched = pd.read_csv(main_dir / "dissertation" / "protocol_robustness" / "survival_protocol_comparison.csv")

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    horizons = sorted(matched["horizon"].unique())
    off = 0.16
    for h in horizons:
        l = legacy[legacy["horizon"].eq(h)]
        if len(l):
            ax.plot(l["survival_minus_binary_roc_auc"].iloc[0], h + off, "s", ms=8, color=AMBER, zorder=3)
        m = matched[matched["horizon"].eq(h)].iloc[0]
        lo, hi = m["paired_roc_delta_ci_low"], m["paired_roc_delta_ci_high"]
        ax.plot([lo, hi], [h - off, h - off], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(m["paired_roc_delta_mean"], h - off, "o", ms=8, color=BLUE, zorder=3)
    ax.axvline(0, color=INK, lw=1, ls=(0, (1, 3)))
    ax.set_yticks(horizons, [f"h = {h}" for h in horizons])
    ax.invert_yaxis()
    ax.set_xlabel("Survival minus binary, test ROC-AUC")
    ax.set_title("The survival 'crossover' deflates under a protocol-fair comparison")
    handles = [
        plt.Line2D([], [], marker="s", ls="", color=AMBER, label="Legacy period-split protocol"),
        plt.Line2D([], [], marker="o", ls="", color=BLUE, label="Matched-origin protocol (95% CI)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=9)
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", alpha=0)
    _save(fig, out, "fig06_survival_deflation")


# ----------------------------------------------------------------- figure 5
PRETTY_FEATURE = {
    "aaa_yield": "AAA corporate yield",
    "baa_yield": "BAA corporate yield",
    "X8": "Market value (X8)",
    "quick_ratio": "Quick ratio",
    "MktCap_TL": "Market cap / liabilities",
    "roa_industry_ratio": "ROA vs industry median",
    "roa_x_unemployment": "ROA x unemployment",
    "roa_volatility_3y": "ROA volatility (3y)",
    "assets_yoy": "Asset growth (YoY)",
    "X6": "Net income (X6)",
    "credit_spread": "BAA-AAA credit spread",
    "X1": "Current assets (X1)",
    "fed_funds_rate": "Federal funds rate",
    "equity_ratio": "Equity ratio",
    "current_ratio": "Current ratio",
    "net_margin": "Net margin",
    "debt_ratio": "Debt ratio",
    "WC_TA": "Working capital / assets",
    "roa": "Return on assets",
    "altman_z": "Altman Z-score",
    "unemployment_rate": "Unemployment rate",
    "term_spread": "Term spread (10y-2y)",
    "debt_ratio_trend_3y": "Debt-ratio trend (3y)",
    "roa_trend_3y": "ROA trend (3y)",
    "gross_margin": "Gross margin",
    "liabilities_yoy": "Liability growth (YoY)",
}
PRETTY_MODEL = {"catboost": "CatBoost", "random_forest": "random-forest", "gradient_boosting": "gradient-boosting",
                "hist_gradient_boosting": "Hist-GBM", "lightgbm": "LightGBM", "xgboost": "XGBoost"}


# ---------------------------------------------------------------- figure 07
def fig07_shap(main_dir: Path, out: Path, top_n: int = 12) -> None:
    shp = pd.read_csv(main_dir / "shap_global_importance.csv")
    if shp.empty:
        print("  skipped fig07_shap (no SHAP output)")
        return
    model = shp["model"].iloc[0]
    horizon = int(shp["horizon"].iloc[0])
    shp = shp.sort_values("mean_abs_shap", ascending=True).tail(top_n)
    labels = [PRETTY_FEATURE.get(f, f) for f in shp["feature"]]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    y = np.arange(len(shp))
    ax.barh(y, shp["mean_abs_shap"], color=BLUE, height=0.62)
    for yi, v in zip(y, shp["mean_abs_shap"]):
        ax.annotate(f"{v:.3f}", xy=(v, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, shp["mean_abs_shap"].max() * 1.14)
    ax.set_xlabel("Mean |SHAP| contribution to the calibrated risk score")
    ax.set_title(f"What the {horizon}-year {PRETTY_MODEL.get(model, model)} model looks at (global attributions)")
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", alpha=0)
    _save(fig, out, "fig07_shap")


# ---------------------------------------------------------------- figure 08
def fig08_cost(main_dir: Path, out: Path, horizons=(1, 3, 5), c_fn: float = 10.0) -> None:
    cc = pd.read_csv(main_dir / "dissertation" / "cost_analysis" / "cost_curves.csv")
    cost_col = f"cost{c_fn:g}_per_1000_mean"
    fig, axes = plt.subplots(1, len(horizons), figsize=(3.6 * len(horizons) + 0.6, 3.5))
    for ax, h in zip(np.atleast_1d(axes), horizons):
        sub = cc[cc["horizon"].eq(h)]
        m = sub[sub["strategy"].eq("model")]
        a = sub[sub["strategy"].eq("altman_z")]
        r = sub[sub["strategy"].eq("random")]
        none_cost = c_fn * m["test_positive"].iloc[0] / m["test_n"].iloc[0] * 1000.0
        ax.plot(m["k_pct"], m[cost_col], color=BLUE, lw=2, label="ML model")
        ax.plot(a["k_pct"], a[cost_col], color=AMBER, lw=2, ls="--", label="Altman Z policy")
        ax.plot(r["k_pct"], r[cost_col], color=GRAY, lw=1.4, ls=":", label="Random review")
        ax.axhline(none_cost, color=INK, lw=1, ls=(0, (1, 3)), label="Review nobody")
        best = m.loc[m[cost_col].idxmin()]
        ax.plot(best["k_pct"], best[cost_col], "o", ms=7, color=BLUE, mfc="white", mew=2, zorder=4)
        ax.annotate(f"K* = {best['k_pct']:g}%", xy=(best["k_pct"], best[cost_col]),
                    xytext=(12, 16), textcoords="offset points", fontsize=8.5, color=BLUE,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_title(f"h = {h}", fontsize=10.5)
        ax.set_xlabel("Review capacity K (% of firms)")
    np.atleast_1d(axes)[0].set_ylabel(f"Expected cost per 1,000 firms\n(missed failure = {c_fn:g}x review)")
    np.atleast_1d(axes)[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Expected cost against analyst review capacity (held-out test 2015-2018)", y=1.03, fontsize=11.5)
    _save(fig, out, "fig08_cost_capacity")


# ----------------------------------------------------------------- figure 6
def fig09_conformal(main_dir: Path, out: Path) -> None:
    cf = pd.read_csv(main_dir / "dissertation" / "conformal" / "conformal_fnr.csv")
    horizons = sorted(cf["horizon"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    ax = axes[0]
    lim = 100 * cf["alpha_target_fnr"].max() * 1.18
    top = max(lim, 100 * cf["realized_fnr_ci_high"].max() * 1.05)
    ax.fill_between([0, lim], [0, lim], top, color=AMBER, alpha=0.06, lw=0)
    ax.annotate("guarantee violated", xy=(0.05 * lim, 0.93 * top), fontsize=8.5, color=AMBER)
    ax.plot([0, lim], [0, lim], color=INK, lw=1, ls=(0, (1, 3)))
    for i, h in enumerate(horizons):
        sub = cf[cf["horizon"].eq(h)].sort_values("alpha_target_fnr")
        shade = 0.35 + 0.65 * (i + 1) / len(horizons)
        ax.errorbar(
            100 * sub["alpha_target_fnr"], 100 * sub["realized_fnr_mean"],
            yerr=[100 * (sub["realized_fnr_mean"] - sub["realized_fnr_ci_low"]),
                  100 * (sub["realized_fnr_ci_high"] - sub["realized_fnr_mean"])],
            marker="o", ms=4, lw=1.6, color=BLUE, alpha=shade, capsize=2, label=f"h = {h}",
        )
    ax.set_xlim(0, lim); ax.set_ylim(0, top)
    ax.set_xlabel("Target miss rate α (%)")
    ax.set_ylabel("Realised test miss rate (%)")
    ax.set_title("(a) The distribution-free guarantee transports")
    ax.legend(fontsize=8, ncols=2, loc="lower right")

    ax = axes[1]
    for i, h in enumerate(horizons):
        sub = cf[cf["horizon"].eq(h)].sort_values("alpha_target_fnr")
        shade = 0.35 + 0.65 * (i + 1) / len(horizons)
        ax.plot(100 * sub["alpha_target_fnr"], 100 * sub["flagged_share_mean"],
                marker="o", ms=4, lw=1.6, color=AMBER, alpha=shade, label=f"h = {h}")
    ax.set_xlabel("Target miss rate α (%)")
    ax.set_ylabel("Firms flagged for review (%)")
    ax.set_title("(b) What the guarantee costs in review burden")
    ax.legend(fontsize=8, ncols=2)
    _save(fig, out, "fig09_conformal")


# ----------------------------------------------------------------- figure 7
def fig10_walk_forward(main_dir: Path, out: Path, horizons=(1, 3, 5)) -> None:
    wf = pd.read_csv(main_dir / "dissertation" / "walk_forward" / "walk_forward_summary.csv")
    fig, axes = plt.subplots(1, len(horizons), figsize=(3.6 * len(horizons) + 0.6, 3.4), sharex=True)
    for ax, h in zip(np.atleast_1d(axes), horizons):
        sub = wf[(wf["horizon"].eq(h)) & (wf["test_basis_year"] > 0)].sort_values("test_basis_year")
        ax.plot(sub["test_basis_year"], sub["frozen_roc_auc_mean"], color=BLUE, lw=2, ls="--",
                marker="o", ms=5, label="Frozen (trained to 2009)")
        ax.plot(sub["test_basis_year"], sub["refreshed_roc_auc_mean"], color=GREEN, lw=2,
                marker="o", ms=5, label="Walk-forward re-trained")
        pooled = wf[(wf["horizon"].eq(h)) & (wf["test_basis_year"].eq(0))]
        if len(pooled):
            d = pooled.iloc[0]["delta_roc_mean"]
            ax.annotate(f"pooled Δ = {d:+.3f}", xy=(0.03, 0.05), xycoords="axes fraction",
                        fontsize=8.5, color=INK,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_title(f"h = {h}", fontsize=10.5)
        ax.set_xticks(sub["test_basis_year"])
        ax.set_xlabel("Test basis year")
    np.atleast_1d(axes)[0].set_ylabel("Test ROC-AUC")
    np.atleast_1d(axes)[0].legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Model staleness is a long-horizon problem: frozen vs annually re-trained", y=1.04, fontsize=11.5)
    _save(fig, out, "fig10_walk_forward")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    p.add_argument("--aware-dir", type=Path, default=Path("results/research_censoring_aware"))
    p.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Rendering figures from {args.results_dir} -> {args.out}")
    fig01_failures_by_year(args.results_dir, args.out)
    fig02_horizon_decay(args.results_dir, args.aware_dir, args.out)
    fig03_calibration(args.results_dir, args.out)
    fig04_model_families(args.results_dir, args.out)
    fig05_feature_blocks(args.results_dir, args.out)
    fig06_survival_deflation(args.results_dir, args.out)
    fig07_shap(args.results_dir, args.out)
    fig08_cost(args.results_dir, args.out)
    fig09_conformal(args.results_dir, args.out)
    fig10_walk_forward(args.results_dir, args.out)
    print("Done.")


if __name__ == "__main__":
    main()
