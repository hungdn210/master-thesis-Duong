"""Command line interface for the research pipeline.

The CLI keeps the experiment configuration explicit.  This is intentional for a
dissertation/paper project: every run directory records the exact model list,
feature blocks, label strategies, horizons, seeds, and estimator counts in
``run_metadata.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import ResearchMetadata
from .constants import DEFAULT_DATA_PATH, FEATURE_BLOCKS, MACRO_FEATURES, MODEL_ALIASES
from .data import load_dataset, write_data_audit
from .experiment import run_one_research_run
from .explain import run_explain
from .features import build_feature_frame
from .labels import build_samples
from .macro import build_macro_features
from .reporting import summarize_outputs, write_label_event_rates
from .utils import append_csv, completed_run_keys, resolve_list


def cmd_macro(args: argparse.Namespace) -> None:
    """Build and save annual FRED macro features without running ML models."""

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    macro, dictionary = build_macro_features(args.cache_dir, args.refresh)
    macro.to_csv(out_dir / "fred_macro_annual.csv", index=False)
    dictionary.to_csv(out_dir / "macro_data_dictionary.csv", index=False)
    print(f"Saved {out_dir / 'fred_macro_annual.csv'}")
    print(f"Saved {out_dir / 'macro_data_dictionary.csv'}")


def cmd_run(args: argparse.Namespace) -> None:
    """Run the full benchmark loop and write checkpointed outputs."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or Path(f"results/research_horizon_ensemble_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve named aliases such as ``research20`` and ``main`` into explicit
    # lists.  The resolved lists are written to run_metadata.json for audit.
    models = resolve_list(args.models, MODEL_ALIASES, set(MODEL_ALIASES["research20"]))
    feature_blocks = resolve_list(args.feature_blocks, {}, set(FEATURE_BLOCKS))
    label_strategies = resolve_list(
        args.label_strategies,
        {"main": ["within_horizon"], "all": ["static_status", "event_1y", "within_horizon", "exact_horizon"]},
        {"static_status", "event_1y", "within_horizon", "exact_horizon"},
    )
    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]

    # Metadata is written before training starts so interrupted runs still leave
    # behind enough information to diagnose what was attempted.
    metadata = ResearchMetadata(
        data=str(args.data),
        output_dir=str(out_dir),
        models=models,
        feature_blocks=feature_blocks,
        label_strategies=label_strategies,
        horizons=horizons,
        runs=args.runs,
        estimators=args.estimators,
        seed=args.seed,
        max_ensemble_models=args.max_ensemble_models,
        diversity_corr_threshold=args.diversity_corr_threshold,
        false_negative_cost=args.false_negative_cost,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        censoring=args.censoring,
        event_blocking=args.event_blocking,
    )
    (out_dir / "run_metadata.json").write_text(json.dumps(asdict(metadata), indent=2) + "\n")

    # Dataset and macro artifacts are written once per run directory.  They make
    # each result directory self-contained enough for later review.
    df = load_dataset(args.data)
    write_data_audit(df, out_dir)
    macro, dictionary = build_macro_features(args.cache_dir, args.refresh_macro)

    # The main paper window is 1999-2018.  We check these annual macro rows
    # before model fitting so missing external data fails fast.
    macro_1999_2018 = macro[(macro["year"] >= 1999) & (macro["year"] <= 2018)]
    macro_cols = ["year", *[c for c in MACRO_FEATURES if c in macro_1999_2018.columns]]
    if macro_1999_2018[macro_cols].isna().sum().sum() > 0:
        raise ValueError("FRED macro features contain missing values for 1999-2018.")
    macro.to_csv(out_dir / "fred_macro_annual.csv", index=False)
    dictionary.to_csv(out_dir / "macro_data_dictionary.csv", index=False)

    # Build all features once, then select feature blocks inside the loop.  This
    # prevents repeated expensive feature engineering across horizons/runs.
    features_df, feature_summary = build_feature_frame(df, macro)
    feature_summary.to_csv(out_dir / "feature_block_summary.csv", index=False)
    write_label_event_rates(features_df, out_dir, censoring=args.censoring)

    model_path = out_dir / "all_model_runs.csv"
    ensemble_path = out_dir / "ensemble_results.csv"
    calibration_curve_path = out_dir / "calibration_curve_points.csv"

    # Non-resume runs start fresh by deleting checkpointed metric files in the
    # requested output directory.  Other metadata/audit files are overwritten
    # above and are cheap to regenerate.
    if not args.resume:
        for path in [model_path, ensemble_path, calibration_curve_path]:
            if path.exists():
                path.unlink()

    # Resume mode skips run keys that already appear in all_model_runs.csv.
    completed = completed_run_keys(model_path) if args.resume else set()

    # Outer loops define the experiment grid.  The static/event labels are only
    # meaningful at one-year horizon, so horizons beyond 1 are skipped for them.
    for label_strategy in label_strategies:
        for horizon in horizons:
            if label_strategy in {"static_status", "event_1y"} and horizon != 1:
                continue
            samples, y = build_samples(
                features_df, horizon, label_strategy,
                censoring=args.censoring, event_blocking=args.event_blocking,
            )
            for block in feature_blocks:
                # Feature blocks are lists of column names.  The ``if in columns``
                # guard keeps smoke tests robust if a block is intentionally
                # disabled by not joining macro data.
                features = [f for f in FEATURE_BLOCKS[block] if f in samples.columns]
                if not features:
                    raise ValueError(f"Feature block {block} has no available features.")
                for run in range(args.runs):
                    key = (label_strategy, horizon, block, run)
                    if key in completed:
                        continue
                    print(f"[{label_strategy} h={horizon} block={block}] run {run + 1}/{args.runs}", flush=True)
                    model_rows, ensemble_rows, calibration_rows = run_one_research_run(
                        samples=samples,
                        y=y,
                        features=features,
                        models=models,
                        label_strategy=label_strategy,
                        horizon=horizon,
                        feature_block=block,
                        run=run,
                        seed=args.seed,
                        estimators=args.estimators,
                        n_jobs=args.n_jobs,
                        max_ensemble_models=args.max_ensemble_models,
                        diversity_corr_threshold=args.diversity_corr_threshold,
                        false_negative_cost=args.false_negative_cost,
                    )
                    append_csv(model_path, model_rows)
                    append_csv(ensemble_path, ensemble_rows)
                    append_csv(calibration_curve_path, calibration_rows)
                    completed.add(key)

                # Summaries are refreshed after every feature-block run group so
                # interrupted long jobs still leave useful leaderboards.
                summarize_outputs(out_dir)
    summarize_outputs(out_dir)
    if args.with_shap:
        run_explain(out_dir, args)
    print(f"Saved research outputs to {out_dir}")


def cmd_explain(args: argparse.Namespace) -> None:
    """Run the SHAP workflow for an existing benchmark output directory."""

    run_explain(args.output_dir, args)
    print(f"Saved SHAP outputs to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser with macro/run/explain subcommands."""

    parser = argparse.ArgumentParser(description="Research-grade bankruptcy early-warning pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    macro = sub.add_parser("macro", help="Download/build annual FRED macro features.")
    macro.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    macro.add_argument("--output-dir", type=Path, default=Path("data/external/fred"))
    macro.add_argument("--refresh", action="store_true")
    macro.set_defaults(func=cmd_macro)

    run = sub.add_parser("run", help="Run research benchmark and ensembles.")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    run.add_argument("--refresh-macro", action="store_true")
    run.add_argument("--models", default="research20")
    run.add_argument("--feature-blocks", default="raw,raw_ratios,raw_ratios_temporal,raw_ratios_temporal_industry,full_macro")
    run.add_argument("--label-strategies", default="main")
    run.add_argument("--horizons", default="1,2,3,4,5")
    run.add_argument("--runs", type=int, default=10)
    run.add_argument("--estimators", type=int, default=100)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    run.add_argument("--max-ensemble-models", type=int, default=7)
    run.add_argument("--diversity-corr-threshold", type=float, default=0.98)
    run.add_argument("--false-negative-cost", type=float, default=10.0)
    run.add_argument(
        "--censoring",
        choices=["naive", "aware"],
        default="naive",
        help=(
            "naive: legacy labels that treat firms leaving the panel as survivors; "
            "aware: drop rows whose outcome window ends after the firm's last observed year."
        ),
    )
    run.add_argument(
        "--event-blocking",
        choices=["none", "blocked"],
        default="none",
        help=(
            "none: legacy split assignment (an event can contribute positives to two adjacent splits at h>=2); "
            "blocked: keep each event's positive rows only in the split containing the event year."
        ),
    )
    run.add_argument("--resume", action="store_true")
    run.add_argument("--with-shap", action="store_true")
    run.add_argument("--explain-feature-block", default="full_macro")
    run.add_argument("--explain-horizon", type=int, default=1)
    run.add_argument("--shap-sample", type=int, default=100)
    run.set_defaults(func=cmd_run)

    explain = sub.add_parser("explain", help="Fit best tree model and produce SHAP outputs.")
    explain.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    explain.add_argument("--output-dir", type=Path, required=True)
    explain.add_argument("--cache-dir", type=Path, default=Path("data/fred_cache"))
    explain.add_argument("--refresh-macro", action="store_true")
    explain.add_argument("--estimators", type=int, default=100)
    explain.add_argument("--seed", type=int, default=42)
    explain.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    explain.add_argument("--explain-feature-block", default="full_macro")
    explain.add_argument("--explain-horizon", type=int, default=1)
    explain.add_argument("--shap-sample", type=int, default=100)
    explain.set_defaults(func=cmd_explain)
    return parser


def main() -> None:
    """CLI entrypoint used by both the wrapper script and console script."""

    args = build_parser().parse_args()
    args.func(args)
