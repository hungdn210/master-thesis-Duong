#!/usr/bin/env python3
"""Deep sequence-model benchmark (LSTM / GRU) for bankruptcy early warning.

This script adds recurrent sequence models on top of the existing research
pipeline.  Every classical model in ``bankruptcy_research`` flattens a firm's
accounting history into static features; an LSTM/GRU instead consumes the raw
multi-year time series directly and learns the temporal structure itself.

It is intentionally a *separate* script run with a separate Python environment
(PyTorch has no wheels for this machine's Python), but it reuses the exact same
leakage-safe split, undersampling, calibration, thresholding, and metric code as
the classical benchmark so results sit on a common footing:

- preprocessing (per-feature standardisation) is fitted on train-core only;
- calibration is fitted on the calibration split only;
- the operating threshold is chosen on validation only;
- the test split is evaluated once, at the end.

Outputs (written next to the classical results so they can be compared):

- ``sequence_model_runs.csv``      one row per architecture/horizon/run
- ``sequence_leaderboard.csv``     mean/CI summary per architecture/horizon
- ``sequence_vs_classical.csv``    best sequence vs best classical per horizon
- ``figures/sequence_vs_classical_roc.png``
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse the shared, framework-agnostic pieces of the research package.  These
# modules only need pandas/numpy/scikit-learn, all present in the sequence env.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from bankruptcy_research.constants import RAW_FEATURES, SPLITS  # noqa: E402
from bankruptcy_research.data import load_dataset  # noqa: E402
from bankruptcy_research.labels import build_samples, phase_mask  # noqa: E402
from bankruptcy_research.metrics import (  # noqa: E402
    apply_calibrator,
    calibration_curve_rows,
    evaluate_scores,
    fit_calibrator,
    metrics_row,
    select_threshold,
)
from bankruptcy_research.models import balanced_train_indices  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402


# --------------------------------------------------------------------------- #
# Sequence construction
# --------------------------------------------------------------------------- #
def build_sequences(df: pd.DataFrame, look_back: int) -> tuple[np.ndarray, np.ndarray]:
    """Build right-aligned, consecutive-year raw feature sequences.

    For each panel row (company, year=T) the sequence holds the raw features of
    the consecutive fiscal years ``T-look_back+1 .. T``.  The current year is
    always placed at the last timestep (index ``look_back-1``); missing older
    years are zero-padded at the front and flagged in the mask.  Requiring
    consecutive years mirrors the historical-window definition used by the
    paper's Task T1.

    Returns
    -------
    seq : float32 array of shape (n_rows, look_back, n_raw_features)
    mask : bool array of shape (n_rows, look_back), True where a real year sits
    """

    grouped = df.groupby("company_name", sort=False)
    raw = df[RAW_FEATURES].to_numpy(dtype="float32")
    years = df["year"].to_numpy()
    n, f = raw.shape
    seq = np.zeros((n, look_back, f), dtype="float32")
    mask = np.zeros((n, look_back), dtype=bool)

    for offset in range(look_back):
        pos = look_back - 1 - offset  # offset 0 -> last timestep (current year)
        shifted = grouped[RAW_FEATURES].shift(offset).to_numpy(dtype="float32")
        shifted_year = grouped["year"].shift(offset).to_numpy()
        # A timestep is valid only if it is the same company (shift stays within
        # the group) and is exactly ``offset`` consecutive years before T.
        valid = ~np.isnan(shifted_year) & (shifted_year == years - offset)
        seq[valid, pos, :] = shifted[valid]
        mask[valid, pos] = True
    return seq, mask


class SequenceScaler:
    """Per-feature standardisation fitted only on valid train-core timesteps."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, seq: np.ndarray, mask: np.ndarray) -> "SequenceScaler":
        valid = seq[mask]  # (n_valid_steps, n_features)
        self.mean_ = valid.mean(axis=0)
        self.std_ = valid.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, seq: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = (seq - self.mean_) / self.std_
        # Padded timesteps must stay exactly zero so the recurrent net treats
        # them as a neutral warm-up rather than an extreme outlier.
        out[~mask] = 0.0
        return out.astype("float32")


# --------------------------------------------------------------------------- #
# Recurrent model
# --------------------------------------------------------------------------- #
class RecurrentClassifier(nn.Module):
    """A small LSTM/GRU encoder with a linear bankruptcy-risk head."""

    def __init__(self, n_features: int, hidden: int, kind: str, dropout: float = 0.2) -> None:
        super().__init__()
        rnn_cls = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn_cls(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        # The current fiscal year is always the last timestep, so its hidden
        # state summarises the whole observed history up to T.
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


class ITransformerClassifier(nn.Module):
    """An inverted-attention (iTransformer) encoder for risk classification.

    iTransformer (Liu et al., ICLR 2024) inverts the usual time-series
    transformer: instead of treating each timestep as a token, it embeds the
    whole time series of each *variate* (here each accounting feature) into one
    token and applies self-attention *across variates*.  This lets the model
    learn cross-feature dependencies directly.  With only a short look-back the
    temporal embedding is small, but the inverted attention over the 18
    accounting variates is still meaningful, and it gives the benchmark a modern
    attention-based family alongside the recurrent models.
    """

    def __init__(self, n_features: int, seq_len: int, d_model: int, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        # Embed each variate's length-``seq_len`` history into a token vector.
        self.embed = nn.Linear(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, seq_len, n_features)
        # Invert so each accounting variate becomes a token: (batch, n_features, seq_len).
        x = x.transpose(1, 2)
        tokens = self.embed(x)            # (batch, n_features, d_model)
        encoded = self.encoder(tokens)    # attention across the variate tokens
        pooled = encoded.mean(dim=1)      # aggregate the variate representations
        return self.head(pooled).squeeze(-1)


def build_seq_model(kind: str, seq_len: int, n_features: int, hidden: int) -> nn.Module:
    """Construct one sequence model by name."""

    if kind in {"lstm", "gru"}:
        return RecurrentClassifier(n_features, hidden, kind)
    if kind == "itransformer":
        # d_model must be divisible by the number of attention heads.
        return ITransformerClassifier(n_features, seq_len, d_model=hidden, n_heads=4)
    raise ValueError(f"Unknown sequence model: {kind}")


def train_one(
    kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    hidden: int,
    max_epochs: int,
    patience: int,
    device: str,
) -> nn.Module:
    """Train one sequence model with early stopping on validation loss."""

    torch.manual_seed(seed)
    model = build_seq_model(kind, X_tr.shape[1], X_tr.shape[2], hidden).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()

    Xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(y_tr.astype("float32")).to(device)
    Xv = torch.from_numpy(X_val).to(device)
    yv = torch.from_numpy(y_val.astype("float32")).to(device)

    n = len(Xt)
    batch = min(256, n)
    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bad = 0
    for _epoch in range(max_epochs):
        model.train()
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            optimiser.zero_grad()
            logits = model(Xt[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            optimiser.step()

        # Validation split here is the chronological selection split; using it
        # for early stopping is consistent with the rest of the pipeline, which
        # also selects models/thresholds on validation (never on test).
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), yv).item()
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_scores(model: nn.Module, X: np.ndarray, device: str) -> np.ndarray:
    """Return calibrated-input risk scores (sigmoid of logits)."""

    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(device))
        return torch.sigmoid(logits).cpu().numpy().astype(float)


# --------------------------------------------------------------------------- #
# Benchmark loop
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> None:
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    torch.set_num_threads(max(1, args.n_jobs))

    df = load_dataset(args.data)
    rows: list[dict] = []
    calibration_rows: list[dict] = []

    for horizon in args.horizons:
        samples, y = build_samples(df, horizon, "within_horizon")
        seq, mask = build_sequences(df, args.look_back)
        masks = {phase: phase_mask(samples, phase) for phase in SPLITS}

        scaler = SequenceScaler().fit(seq[masks["train_core"]], mask[masks["train_core"]])
        seq_scaled = scaler.transform(seq, mask)

        y_arr = y.to_numpy()
        splits = {phase: (seq_scaled[masks[phase]], y_arr[masks[phase]]) for phase in SPLITS}
        (X_train, y_train) = splits["train_core"]
        (X_cal, y_cal) = splits["calibration"]
        (X_val, y_val) = splits["validation"]
        (X_test, y_test) = splits["test"]

        for kind in args.models:
            for r in range(args.runs):
                seed = args.seed + r
                start = time.perf_counter()
                # Same class-balanced undersampling rule as the classical models.
                idx = balanced_train_indices(pd.Series(y_train), seed)
                model = train_one(
                    kind,
                    X_train[idx],
                    y_train[idx],
                    X_val,
                    y_val,
                    seed=seed,
                    hidden=args.hidden,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    device=device,
                )

                raw_cal = predict_scores(model, X_cal, device)
                calibrator, kind_cal = fit_calibrator(raw_cal, pd.Series(y_cal))
                probs = {
                    "validation": apply_calibrator(calibrator, kind_cal, predict_scores(model, X_val, device)),
                    "test": apply_calibrator(calibrator, kind_cal, predict_scores(model, X_test, device)),
                }
                threshold = select_threshold(pd.Series(y_val), probs["validation"])
                val_metrics = evaluate_scores(pd.Series(y_val), probs["validation"], threshold, args.false_negative_cost)
                test_metrics = evaluate_scores(pd.Series(y_test), probs["test"], threshold, args.false_negative_cost)

                id_fields = {
                    "label_strategy": "within_horizon",
                    "horizon": horizon,
                    "feature_block": "sequence_raw",
                    "run": r,
                    "seed": seed,
                }
                row = {
                    **id_fields,
                    "model": kind,
                    "calibrator": kind_cal,
                    "look_back": args.look_back,
                    "fit_seconds": round(time.perf_counter() - start, 2),
                    "train_core_n": int(len(y_train)),
                    "train_core_positive": int(y_train.sum()),
                    "validation_n": int(len(y_val)),
                    "validation_positive": int(y_val.sum()),
                    "test_n": int(len(y_test)),
                    "test_positive": int(y_test.sum()),
                }
                row.update(metrics_row("validation", val_metrics))
                row.update(metrics_row("test", test_metrics))
                rows.append(row)
                calibration_rows.extend(
                    calibration_curve_rows(pd.Series(y_test), probs["test"], id_fields, "sequence", kind, "test")
                )
                print(
                    f"[h={horizon} {kind} run {r + 1}/{args.runs}] "
                    f"test ROC-AUC={test_metrics['roc_auc']:.3f} "
                    f"PR-AUC={test_metrics['pr_auc']:.3f} ({row['fit_seconds']}s)",
                    flush=True,
                )

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(out_dir / "sequence_model_runs.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(out_dir / "sequence_calibration_curve_points.csv", index=False)
    _summarise(runs_df, out_dir)
    print(f"\nSaved sequence benchmark to {out_dir}")


def _ci(mean: float, std: float, n: int) -> tuple[float, float]:
    half = 1.96 * std / np.sqrt(n) if n > 1 and np.isfinite(std) else 0.0
    return mean - half, mean + half


def _summarise(runs_df: pd.DataFrame, out_dir: Path) -> None:
    """Write a sequence leaderboard and a best-vs-classical comparison table."""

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
        # Validation metrics are needed for honest architecture selection in
        # the dissertation tables.  Keep them optional so older run CSVs can
        # still be summarized without refitting the sequence models.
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

    lb = (
        runs_df.groupby(grouped)
        .agg(**agg_spec)
        .reset_index()
    )
    prevalence = lb["test_positive_mean"] / lb["test_n_mean"]
    lb["test_prevalence"] = prevalence
    lb["test_pr_auc_ap_lift_mean"] = lb["test_pr_auc_mean"] / prevalence
    if {"validation_positive_mean", "validation_n_mean"}.issubset(lb.columns):
        validation_prevalence = lb["validation_positive_mean"] / lb["validation_n_mean"]
        lb["validation_prevalence"] = validation_prevalence
        lb["validation_pr_auc_ap_lift_mean"] = lb["validation_pr_auc_mean"] / validation_prevalence
    ci = lb.apply(lambda r: _ci(r["test_roc_auc_mean"], r["test_roc_auc_std"], r["runs"]), axis=1)
    lb["test_roc_auc_ci95_low"] = [c[0] for c in ci]
    lb["test_roc_auc_ci95_high"] = [c[1] for c in ci]
    if {"validation_roc_auc_mean", "validation_roc_auc_std"}.issubset(lb.columns):
        val_ci = lb.apply(lambda r: _ci(r["validation_roc_auc_mean"], r["validation_roc_auc_std"], r["runs"]), axis=1)
        lb["validation_roc_auc_ci95_low"] = [c[0] for c in val_ci]
        lb["validation_roc_auc_ci95_high"] = [c[1] for c in val_ci]
    lb.to_csv(out_dir / "sequence_leaderboard.csv", index=False)

    # Compare the best sequence model per horizon against the best classical
    # single model per horizon (validation-selected), if the classical
    # leaderboard is available in the same directory.
    classical_path = out_dir / "model_leaderboard.csv"
    if classical_path.exists():
        classical = pd.read_csv(classical_path)
        best_classical = (
            classical.sort_values("validation_pr_auc_mean", ascending=False)
            .groupby("horizon", as_index=False)
            .head(1)
        )
        sequence_selection_metric = "validation_pr_auc_mean" if "validation_pr_auc_mean" in lb.columns else "test_roc_auc_mean"
        best_seq = (
            lb.sort_values(sequence_selection_metric, ascending=False)
            .groupby("horizon", as_index=False)
            .head(1)
        )
        comp = best_seq.merge(
            best_classical,
            on="horizon",
            suffixes=("_sequence", "_classical"),
            how="left",
        )
        keep = [
            "horizon",
            "model_sequence",
            "validation_pr_auc_mean_sequence",
            "validation_roc_auc_mean_sequence",
            "test_roc_auc_mean_sequence",
            "test_roc_auc_ci95_low_sequence",
            "test_roc_auc_ci95_high_sequence",
            "model_classical",
            "feature_block",
            "test_roc_auc_mean_classical",
            "test_roc_auc_ci95_low_classical",
            "test_roc_auc_ci95_high_classical",
        ]
        keep = [c for c in keep if c in comp.columns]
        comp[keep].to_csv(out_dir / "sequence_vs_classical.csv", index=False)
        _figure(best_seq, best_classical, out_dir)


def _figure(best_seq: pd.DataFrame, best_classical: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    bs = best_seq.sort_values("horizon")
    bc = best_classical.sort_values("horizon")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(bs["horizon"], bs["test_roc_auc_mean"], marker="o", label="Best sequence (LSTM/GRU)")
    ax.plot(bc["horizon"], bc["test_roc_auc_mean"], marker="s", label="Best classical single")
    ax.set_xlabel("Prediction horizon (years)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Sequence models vs classical single models by horizon")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "sequence_vs_classical_roc.png", dpi=220)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LSTM/GRU sequence benchmark for bankruptcy early warning.")
    p.add_argument("--data", type=Path, default=Path("american_bankruptcy_clean.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("results/research_horizon_ensemble_main"))
    p.add_argument("--models", default="lstm,gru,itransformer", type=lambda s: [x.strip() for x in s.split(",") if x.strip()])
    p.add_argument("--horizons", default="1,2,3,4,5", type=lambda s: [int(x) for x in s.split(",") if x.strip()])
    p.add_argument("--look-back", type=int, default=5)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--false-negative-cost", type=float, default=10.0)
    p.add_argument("--n-jobs", type=int, default=4)
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
