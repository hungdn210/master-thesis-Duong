"""SHAP explainability workflow.

The benchmark stores metrics and predictions summaries, not fitted estimators.
For explanation, this module refits the best tree-compatible model selected
from the leaderboard using the same split/feature/preprocessing rules, then
computes SHAP values on held-out test examples.

Important: SHAP is a post-hoc analysis step.  It does not feed back into model
selection, ensemble selection, calibration, or test metrics.
"""

from __future__ import annotations

import warnings
from argparse import Namespace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from .constants import FEATURE_BLOCKS, SPLITS, TREE_MODELS
from .data import load_dataset
from .experiment import BINARY_LIKE_FEATURES
from .features import build_feature_frame
from .labels import build_samples, phase_mask
from .macro import build_macro_features
from .models import balanced_train_indices, make_model, model_score
from .preprocessing import LeakageSafePreprocessor
from .reporting import summarize_outputs, write_readme


def run_explain(out_dir: Path, args: Namespace) -> None:
    """Generate global SHAP importance and high-risk local case examples."""

    leaderboard_path = out_dir / "model_leaderboard.csv"
    if not leaderboard_path.exists():
        # Some users may call explain immediately after a partial/resumed run.
        # Summaries are rebuilt from checkpoint CSVs if the leaderboard is absent.
        summarize_outputs(out_dir)

    lb = pd.read_csv(leaderboard_path)

    # SHAP explanations are restricted to tree-compatible model families here.
    # The model is chosen by validation PR-AUC, matching the rest of the pipeline.
    candidates = lb[lb["model"].isin(TREE_MODELS)].copy()
    if args.explain_feature_block:
        candidates = candidates[candidates["feature_block"].eq(args.explain_feature_block)]
    if args.explain_horizon:
        candidates = candidates[candidates["horizon"].eq(args.explain_horizon)]
    if candidates.empty:
        raise ValueError("No tree-compatible model available for SHAP explanation.")

    best = candidates.sort_values("validation_pr_auc_mean", ascending=False).iloc[0]

    # Rebuild the exact feature matrix and labels for the selected horizon/block.
    # This mirrors benchmark training rather than explaining an inconsistent
    # feature representation.
    df = load_dataset(args.data)
    macro, _ = build_macro_features(args.cache_dir, args.refresh_macro)
    features_df, _ = build_feature_frame(df, macro)
    samples, y = build_samples(features_df, int(best["horizon"]), str(best["label_strategy"]))
    block = str(best["feature_block"])
    features = [f for f in FEATURE_BLOCKS[block] if f in samples.columns]
    masks = {phase: phase_mask(samples, phase) for phase in SPLITS}

    # Fit preprocessing on train-core only, then transform test rows.  This keeps
    # explainability aligned with the leakage-safe benchmark.
    pre = LeakageSafePreprocessor(binary_like={c for c in features if c in BINARY_LIKE_FEATURES})
    X_train = samples.loc[masks["train_core"], features]
    y_train = y.loc[masks["train_core"]].reset_index(drop=True)
    X_test = samples.loc[masks["test"], features]
    y_test = y.loc[masks["test"]].reset_index(drop=True)
    pre.fit(X_train)
    Xt_train = pre.transform(X_train).reset_index(drop=True)
    Xt_test = pre.transform(X_test).reset_index(drop=True)

    # Refit the selected model on the same balanced-sampling principle used in
    # benchmark runs.  The objective is interpretability, not changing metrics.
    idx = balanced_train_indices(y_train, args.seed)
    model = make_model(str(best["model"]), args.seed, args.estimators, args.n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=FutureWarning)
        model.fit(Xt_train.iloc[idx], y_train.iloc[idx])

    import shap

    # Limit the explanation sample so SHAP remains practical on local machines.
    # The background sample represents the transformed train distribution.
    sample_n = min(args.shap_sample, len(Xt_test))
    sample = Xt_test.sample(sample_n, random_state=args.seed)
    background = Xt_train.sample(min(200, len(Xt_train)), random_state=args.seed)

    def predict_fn(arr: np.ndarray) -> np.ndarray:
        """SHAP-compatible prediction function returning bankruptcy risk."""

        frame = pd.DataFrame(arr, columns=features)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(frame)[:, 1]
        return model_score(model, frame)

    # The generic SHAP explainer handles tree boosters and sklearn estimators
    # consistently from the prediction function.
    explainer = shap.Explainer(predict_fn, background)
    values = explainer(sample)
    shap_values = np.asarray(values.values)
    if shap_values.ndim == 3:
        # Some explainers return class-specific SHAP values.  The final class is
        # the positive/bankruptcy class for binary classification.
        shap_values = shap_values[:, :, -1]

    # SHAP base value (a.k.a. expected value): the model output that the additive
    # explanation starts from before any feature contribution is added.  Persisting
    # it lets local explanations be stated on an absolute risk scale, e.g. "these
    # features move predicted risk from the base value b to b + sum(phi_j)".
    base_values = np.asarray(values.base_values)
    if base_values.ndim == 2:
        # Class-specific base values mirror the class-specific SHAP values above.
        base_values = base_values[:, -1]
    base_value = float(np.mean(base_values))

    # Global importance is the average absolute SHAP magnitude per feature.
    importance = (
        pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["model"] = str(best["model"])
    importance["horizon"] = int(best["horizon"])
    importance["feature_block"] = block
    importance.to_csv(out_dir / "shap_global_importance.csv", index=False)

    # Local cases are useful for dissertation case studies: true positives,
    # false negatives, and high-risk false positives can be filtered from here.
    local = sample.copy()
    local["y_true"] = y_test.loc[sample.index].to_numpy()
    local["predicted_risk"] = predict_fn(sample.to_numpy())

    # Persist the base value alongside the mean explained risk so local
    # explanations can be reported on an absolute risk scale.
    pd.DataFrame(
        [
            {
                "model": str(best["model"]),
                "horizon": int(best["horizon"]),
                "feature_block": block,
                "base_value": base_value,
                "mean_predicted_risk_sample": float(local["predicted_risk"].mean()),
            }
        ]
    ).to_csv(out_dir / "shap_base_value.csv", index=False)
    local.sort_values("predicted_risk", ascending=False).head(25).to_csv(
        out_dir / "shap_local_high_risk_cases.csv", index=False
    )

    # Save a dissertation-ready top-feature figure.
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    top = importance.head(20).iloc[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"], color="#3366aa")
    ax.set_title("SHAP global importance")
    ax.set_xlabel("Mean absolute SHAP")
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_global_importance.png", dpi=220)
    plt.close(fig)
    write_readme(out_dir)
