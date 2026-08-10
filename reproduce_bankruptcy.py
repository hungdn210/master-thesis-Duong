#!/usr/bin/env python3
"""Reproduce the bankruptcy-prediction experiments from Lombardo et al. (2022).

Paper:
    "Machine Learning for Bankruptcy Prediction in the American Stock Market:
    Dataset and Benchmarks", Future Internet 2022, 14, 244.

The paper specifies the dataset, temporal split, balancing procedure, models,
window lengths, and metrics, but it does not publish the exact random seeds,
preprocessing choices, ANN implementation, or the rule used to select one run
from the 100 balanced-training repetitions. This script therefore keeps those
choices explicit and reproducible through CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
import warnings


PAPER_FEATURES = [f"X{i}" for i in range(1, 19)]
DEFAULT_DATA_PATH = Path("american_bankruptcy_clean.csv")

PAPER_MODELS = [
    "svm",
    "ann",
    "logistic_regression",
    "adaboost",
    "random_forest",
    "gradient_boosting",
    "xgboost",
]

EXTENDED_MODELS = [
    *PAPER_MODELS,
    "decision_tree",
    "extra_tree",
    "extra_trees",
    "bagging_tree",
    "hist_gradient_boosting",
    "knn_5",
    "gaussian_nb",
    "lda",
    "qda",
    "ridge_classifier",
    "sgd_log_loss",
    "sgd_hinge",
    "linear_svm",
]

SPLITS = {
    "train": (1999, 2011),
    "validation": (2012, 2014),
    "test": (2015, 2018),
}

PAPER_TABLE1_BANKRUPT = {
    2000: 3,
    2001: 7,
    2002: 10,
    2003: 17,
    2004: 29,
    2005: 46,
    2006: 40,
    2007: 51,
    2008: 59,
    2009: 58,
    2010: 23,
    2011: 35,
    2012: 25,
    2013: 26,
    2014: 28,
    2015: 33,
    2016: 33,
    2017: 29,
    2018: 21,
    2019: 36,
}


@dataclass(frozen=True)
class DatasetProfile:
    rows: int
    columns: int
    companies: int
    feature_year_min: int
    feature_year_max: int
    missing_values: int
    failed_companies: int
    failed_rows: int
    table1_matches_paper: bool


def load_dataset(path: Path) -> pd.DataFrame:
    """Load and normalize the public bankruptcy CSV.

    The GitHub release uses ``fyear`` while the local cleaned CSV uses ``year``.
    The paper's bankruptcy counts are recovered by treating a failed company's
    final observed fiscal year as the pre-bankruptcy fiscal year.
    """

    df = pd.read_csv(path)
    if "fyear" in df.columns and "year" not in df.columns:
        df = df.rename(columns={"fyear": "year"})

    required = {"company_name", "status_label", "year", *PAPER_FEATURES}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    df["year"] = df["year"].astype(int)
    df["status_label"] = df["status_label"].astype(str).str.lower()
    df = df.sort_values(["company_name", "year"]).reset_index(drop=True)

    max_year = df.groupby("company_name")["year"].transform("max")
    is_failed_company = df["status_label"].eq("failed")
    df["event_year"] = np.where(is_failed_company, max_year + 1, np.nan)
    df["is_prebankruptcy_year"] = is_failed_company & df["year"].eq(max_year)
    df["prediction_year"] = df["year"] + 1
    return df


def profile_dataset(df: pd.DataFrame) -> tuple[DatasetProfile, pd.DataFrame]:
    table1 = (
        df.assign(bankrupt=df["is_prebankruptcy_year"].astype(int))
        .groupby("prediction_year")
        .agg(total_firms=("company_name", "size"), bankrupt_firms=("bankrupt", "sum"))
        .reset_index()
    )
    observed = dict(zip(table1["prediction_year"], table1["bankrupt_firms"]))
    matches = all(observed.get(year) == count for year, count in PAPER_TABLE1_BANKRUPT.items())

    profile = DatasetProfile(
        rows=len(df),
        columns=len(df.columns) - 3,  # exclude derived columns added by load_dataset
        companies=df["company_name"].nunique(),
        feature_year_min=int(df["year"].min()),
        feature_year_max=int(df["year"].max()),
        missing_values=int(df[PAPER_FEATURES].isna().sum().sum()),
        failed_companies=int(df.loc[df["status_label"].eq("failed"), "company_name"].nunique()),
        failed_rows=int(df["status_label"].eq("failed").sum()),
        table1_matches_paper=matches,
    )
    return profile, table1


def split_mask(years: pd.Series, split: str, split_basis: str, horizon: int) -> pd.Series:
    start, end = SPLITS[split]
    if split_basis == "feature_year":
        basis = years
    elif split_basis == "prediction_year":
        basis = years + horizon
    else:
        raise ValueError(f"Unknown split basis: {split_basis}")
    return basis.between(start, end)


def consecutive_windows(group: pd.DataFrame, window: int) -> Iterable[pd.DataFrame]:
    years_to_pos = {int(year): pos for pos, year in enumerate(group["year"].tolist())}
    for end_year in group["year"].astype(int):
        wanted = list(range(end_year - window + 1, end_year + 1))
        if all(year in years_to_pos for year in wanted):
            yield group.iloc[[years_to_pos[year] for year in wanted]]


def build_t1_samples(
    df: pd.DataFrame,
    window_length: int,
    label_strategy: str,
    split_basis: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build T1 samples: historical time series -> next-year default.

    ``label_strategy=event`` follows the paper text and Table 1: only the final
    fiscal year before a failed company's event is positive.

    ``label_strategy=status`` is included for auditing because the raw CSV's
    ``status_label`` is repeated across all rows of failed companies. It should
    not be used as the main paper reproduction target.
    """

    grouped = df.groupby("company_name", sort=False)
    X_meta = df[["company_name", "year"]].rename(columns={"year": "end_year"}).copy()
    valid = pd.Series(True, index=df.index)

    # Prefixes count backwards: WL=3 creates 3_* for the oldest year,
    # 2_* for the middle year, and 1_* for the most recent year.
    for offset in range(window_length - 1, -1, -1):
        prefix = offset + 1
        shifted_year = grouped["year"].shift(offset)
        valid &= shifted_year.eq(df["year"] - offset)
        shifted_features = grouped[PAPER_FEATURES].shift(offset)
        shifted_features = shifted_features.rename(
            columns={feature: f"{prefix}_{feature}" for feature in PAPER_FEATURES}
        )
        X_meta = pd.concat([X_meta, shifted_features], axis=1)

    if label_strategy == "event":
        labels = df["event_year"].eq(df["year"] + 1)
    elif label_strategy == "status":
        labels = df["status_label"].eq("failed")
    else:
        raise ValueError(f"Unknown label strategy: {label_strategy}")

    X_meta = X_meta.loc[valid].reset_index(drop=True)
    y = labels.loc[valid].astype(int).reset_index(drop=True).rename("target")
    years = X_meta["end_year"].astype(int).reset_index(drop=True)

    masks = []
    for split in ["train", "validation", "test"]:
        masks.append(split_mask(years, split, split_basis, horizon=1).rename(split))
    X_meta = pd.concat([X_meta, *masks], axis=1)
    return X_meta, y, years


def build_t2_samples(
    df: pd.DataFrame,
    look_ahead_window: int,
    target_type: str,
    split_basis: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build T2 samples: one fiscal year -> future default at/within LAW years."""

    X_meta = df[["company_name", "year", *PAPER_FEATURES]].copy()
    X_meta = X_meta.rename(columns={"year": "end_year"})
    years = X_meta["end_year"].astype(int).reset_index(drop=True)

    if target_type == "exact":
        labels = df["event_year"].eq(df["year"] + look_ahead_window)
    elif target_type == "within":
        labels = df["event_year"].gt(df["year"]) & df["event_year"].le(
            df["year"] + look_ahead_window
        )
    else:
        raise ValueError(f"Unknown T2 target type: {target_type}")
    y = labels.astype(int).reset_index(drop=True).rename("target")

    masks = []
    for split in ["train", "validation", "test"]:
        masks.append(split_mask(years, split, split_basis, horizon=look_ahead_window).rename(split))
    X_meta = pd.concat([X_meta, *masks], axis=1)
    return X_meta, y, years


def feature_columns(samples: pd.DataFrame) -> list[str]:
    excluded = {"company_name", "end_year", "train", "validation", "test"}
    return [col for col in samples.columns if col not in excluded]


def make_model(name: str, n_features: int, seed: int, estimators: int, n_jobs: int):
    name = name.lower()
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    if name == "linear_svm":
        return make_pipeline(
            StandardScaler(),
            LinearSVC(random_state=seed, max_iter=10000, dual="auto"),
        )
    if name == "ann":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(n_features, max(1, n_features // 2)),
                activation="relu",
                solver="adam",
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=seed,
            ),
        )
    if name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed),
        )
    if name == "ridge_classifier":
        return make_pipeline(StandardScaler(), RidgeClassifier(random_state=seed))
    if name == "sgd_log_loss":
        return make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="log_loss",
                penalty="l2",
                max_iter=2000,
                tol=1e-3,
                random_state=seed,
            ),
        )
    if name == "sgd_hinge":
        return make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="hinge",
                penalty="l2",
                max_iter=2000,
                tol=1e-3,
                random_state=seed,
            ),
        )
    if name == "knn_5":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=n_jobs))
    if name == "gaussian_nb":
        return GaussianNB()
    if name == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    if name == "qda":
        return make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.01))
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "extra_tree":
        return ExtraTreeClassifier(random_state=seed)
    if name == "adaboost":
        return AdaBoostClassifier(n_estimators=estimators, random_state=seed)
    if name == "bagging_tree":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=estimators,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=estimators,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=estimators,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=estimators, random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=estimators,
            random_state=seed,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=estimators,
            random_state=seed,
            n_jobs=n_jobs,
            eval_metric="logloss",
            verbosity=0,
        )
    raise ValueError(f"Unknown model: {name}")


def balanced_indices(y: pd.Series, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y.to_numpy() == 1)
    neg = np.flatnonzero(y.to_numpy() == 0)
    if len(pos) == 0:
        raise ValueError("Training split has no positive samples.")
    if len(neg) < len(pos):
        raise ValueError("Training split has fewer negative than positive samples.")
    chosen_neg = rng.choice(neg, size=len(pos), replace=False)
    idx = np.concatenate([pos, chosen_neg])
    rng.shuffle(idx)
    return idx


def prediction_scores(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return np.asarray(scores, dtype=float)
    return model.predict(X)


def evaluate(y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float | int]:
    y_true_arr = y_true.to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    if len(np.unique(y_true_arr)) == 2:
        auc = float(roc_auc_score(y_true_arr, y_score))
    else:
        auc = math.nan

    return {
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "auc": auc,
        "micro_f1": float(f1_score(y_true_arr, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "type_i_error_pct": float(100 * fp / (tn + fp)) if (tn + fp) else math.nan,
        "type_ii_error_pct": float(100 * fn / (tp + fn)) if (tp + fn) else math.nan,
        "recall_bankruptcy": float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "precision_bankruptcy": float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "recall_healthy": float(recall_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
        "precision_healthy": float(precision_score(y_true_arr, y_pred, pos_label=0, zero_division=0)),
    }


def sample_split(
    samples: pd.DataFrame,
    y: pd.Series,
    split: str,
) -> tuple[pd.DataFrame, pd.Series]:
    mask = samples[split].to_numpy(dtype=bool)
    cols = feature_columns(samples)
    return samples.loc[mask, cols], y.loc[mask].reset_index(drop=True)


def describe_split(samples: pd.DataFrame, y: pd.Series) -> dict[str, int]:
    out = {}
    for split in ["train", "validation", "test"]:
        mask = samples[split].to_numpy(dtype=bool)
        out[f"{split}_n"] = int(mask.sum())
        out[f"{split}_positive"] = int(y.loc[mask].sum())
    return out


def run_one_design(
    task: str,
    window: int,
    samples: pd.DataFrame,
    y: pd.Series,
    models: list[str],
    runs: int,
    estimators: int,
    seed: int,
    n_jobs: int,
    completed: set[tuple[str, int, str, int]] | None = None,
    progress_every: int = 10,
) -> list[dict[str, float | int | str]]:
    X_train, y_train = sample_split(samples, y, "train")
    X_val, y_val = sample_split(samples, y, "validation")
    X_test, y_test = sample_split(samples, y, "test")

    split_stats = describe_split(samples, y)
    results: list[dict[str, float | int | str]] = []
    n_features = X_train.shape[1]
    completed = completed or set()

    for model_name in models:
        print(f"[{task} window={window}] model={model_name}", flush=True)
        for run in range(runs):
            key = (task, window, model_name, run)
            if key in completed:
                continue
            if progress_every > 0 and (run == 0 or (run + 1) % progress_every == 0):
                print(f"[{task} window={window}] {model_name} run {run + 1}/{runs}", flush=True)
            run_seed = seed + run
            start = time.perf_counter()
            model = make_model(model_name, n_features, run_seed, estimators, n_jobs)
            train_idx = balanced_indices(y_train, run_seed)
            X_balanced = X_train.iloc[train_idx]
            y_balanced = y_train.iloc[train_idx]

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                model.fit(X_balanced, y_balanced)

            val_pred = model.predict(X_val)
            val_score = prediction_scores(model, X_val)
            test_pred = model.predict(X_test)
            test_score = prediction_scores(model, X_test)

            val_metrics = evaluate(y_val, val_pred, val_score)
            test_metrics = evaluate(y_test, test_pred, test_score)

            row: dict[str, float | int | str] = {
                "task": task,
                "window": window,
                "model": model_name,
                "run": run,
                "seed": run_seed,
                "fit_seconds": round(time.perf_counter() - start, 4),
                "balanced_train_n": int(len(train_idx)),
                **split_stats,
            }
            row.update({f"validation_{key}": value for key, value in val_metrics.items()})
            row.update({f"test_{key}": value for key, value in test_metrics.items()})
            results.append(row)

    return results


def summarize_runs(runs_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = ["task", "window", "model"]
    summary = (
        runs_df.groupby(grouped)
        .agg(
            validation_auc_mean=("validation_auc", "mean"),
            validation_auc_std=("validation_auc", "std"),
            validation_auc_min=("validation_auc", "min"),
            validation_auc_max=("validation_auc", "max"),
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            runs=("run", "count"),
        )
        .reset_index()
    )

    idx = runs_df.groupby(grouped)["validation_auc"].idxmax()
    selected = runs_df.loc[idx].sort_values(grouped).reset_index(drop=True)
    return summary, selected


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_rows(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def load_completed_runs(path: Path) -> set[tuple[str, int, str, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, usecols=["task", "window", "model", "run"])
    return {
        (str(row.task), int(row.window), str(row.model), int(row.run))
        for row in frame.itertuples(index=False)
    }


def checkpoint_summary(all_runs_path: Path, summary_path: Path, selected_path: Path) -> None:
    if not all_runs_path.exists():
        return
    runs_df = pd.read_csv(all_runs_path)
    summary, selected = summarize_runs(runs_df)
    summary.to_csv(summary_path, index=False)
    selected.to_csv(selected_path, index=False)


def resolve_models(value: str) -> list[str]:
    aliases = {
        "paper": PAPER_MODELS,
        "extended": EXTENDED_MODELS,
        "all": EXTENDED_MODELS,
    }
    normalized = value.strip().lower()
    if normalized in aliases:
        return list(aliases[normalized])

    models = [model.strip().lower() for model in value.split(",") if model.strip()]
    known = set(EXTENDED_MODELS)
    unknown = sorted(set(models) - known)
    if unknown:
        valid = ", ".join(EXTENDED_MODELS)
        raise ValueError(f"Unknown model(s): {unknown}. Valid models: {valid}")
    return models


def cmd_profile(args: argparse.Namespace) -> None:
    df = load_dataset(args.data)
    profile, table1 = profile_dataset(df)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table1.to_csv(args.output_dir / "table1_reconstructed.csv", index=False)
    write_json(args.output_dir / "dataset_profile.json", asdict(profile))

    print(json.dumps(asdict(profile), indent=2, sort_keys=True))
    print("\nReconstructed Table 1 saved to", args.output_dir / "table1_reconstructed.csv")
    if profile.table1_matches_paper:
        print("Table 1 bankruptcy counts match the paper exactly.")
    else:
        print("WARNING: Table 1 bankruptcy counts do not match the paper.")


def cmd_run(args: argparse.Namespace) -> None:
    df = load_dataset(args.data)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = resolve_models(args.models)
    print(f"Running {len(models)} model(s): {', '.join(models)}", flush=True)

    all_runs_path = args.output_dir / "all_runs.csv"
    summary_path = args.output_dir / "validation_summary.csv"
    selected_path = args.output_dir / "selected_test_metrics.csv"
    if not args.resume:
        for path in [all_runs_path, summary_path, selected_path]:
            if path.exists():
                path.unlink()

    completed = load_completed_runs(all_runs_path) if args.resume else set()
    if completed:
        print(f"Resuming with {len(completed)} completed model/run rows.", flush=True)

    metadata = {
        "data": str(args.data),
        "runs": args.runs,
        "estimators": args.estimators,
        "seed": args.seed,
        "models": models,
        "label_strategy": args.label_strategy,
        "split_basis": args.split_basis,
        "t2_target": args.t2_target,
        "t1_windows": args.t1_windows,
        "t2_windows": args.t2_windows,
        "resume": args.resume,
        "progress_every": args.progress_every,
    }
    write_json(args.output_dir / "run_metadata.json", metadata)

    for wl in args.t1_windows:
        print(f"[T1] building WL={wl} samples", flush=True)
        samples, y, _ = build_t1_samples(
            df,
            window_length=wl,
            label_strategy=args.label_strategy,
            split_basis=args.split_basis,
        )
        print("[T1] split stats", describe_split(samples, y), flush=True)
        rows = run_one_design(
            task="T1",
            window=wl,
            samples=samples,
            y=y,
            models=models,
            runs=args.runs,
            estimators=args.estimators,
            seed=args.seed,
            n_jobs=args.n_jobs,
            completed=completed,
            progress_every=args.progress_every,
        )
        append_rows(all_runs_path, rows)
        completed.update((str(row["task"]), int(row["window"]), str(row["model"]), int(row["run"])) for row in rows)
        checkpoint_summary(all_runs_path, summary_path, selected_path)

    for law in args.t2_windows:
        print(f"[T2] building LAW={law} samples", flush=True)
        samples, y, _ = build_t2_samples(
            df,
            look_ahead_window=law,
            target_type=args.t2_target,
            split_basis=args.split_basis,
        )
        print("[T2] split stats", describe_split(samples, y), flush=True)
        rows = run_one_design(
            task="T2",
            window=law,
            samples=samples,
            y=y,
            models=models,
            runs=args.runs,
            estimators=args.estimators,
            seed=args.seed,
            n_jobs=args.n_jobs,
            completed=completed,
            progress_every=args.progress_every,
        )
        append_rows(all_runs_path, rows)
        completed.update((str(row["task"]), int(row["window"]), str(row["model"]), int(row["run"])) for row in rows)
        checkpoint_summary(all_runs_path, summary_path, selected_path)

    write_json(args.output_dir / "run_metadata.json", metadata)
    checkpoint_summary(all_runs_path, summary_path, selected_path)

    print("\nSaved:")
    print(" -", all_runs_path)
    print(" -", summary_path)
    print(" -", selected_path)


def parse_int_list(value: str) -> list[int]:
    if not value:
        return []
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    profile = sub.add_parser("profile", help="Reconstruct Table 1 and audit the CSV.")
    profile.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    profile.add_argument("--output-dir", type=Path, default=Path("results/profile"))
    profile.set_defaults(func=cmd_profile)

    run = sub.add_parser("run", help="Run T1/T2 model experiments.")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    run.add_argument("--output-dir", type=Path, default=Path("results/reproduce"))
    run.add_argument("--runs", type=int, default=100)
    run.add_argument("--estimators", type=int, default=500)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    run.add_argument("--resume", action="store_true", help="Append missing runs to an existing output dir.")
    run.add_argument("--progress-every", type=int, default=10, help="Print progress every N runs per model.")
    run.add_argument(
        "--models",
        default="paper",
        help="Model alias paper/extended/all, or a comma-separated model list.",
    )
    run.add_argument("--t1-windows", type=parse_int_list, default=[1, 2, 3, 4, 5])
    run.add_argument("--t2-windows", type=parse_int_list, default=[2, 3, 4, 5])
    run.add_argument(
        "--label-strategy",
        choices=["event", "status"],
        default="event",
        help="event follows paper/Table 1; status audits the raw repeated status_label.",
    )
    run.add_argument(
        "--split-basis",
        choices=["feature_year", "prediction_year"],
        default="feature_year",
        help="Paper text says feature years 1999-2011/2012-2014/2015-2018.",
    )
    run.add_argument(
        "--t2-target",
        choices=["exact", "within"],
        default="exact",
        help="exact means event at t+LAW; within means event in (t, t+LAW].",
    )
    run.set_defaults(func=cmd_run)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
