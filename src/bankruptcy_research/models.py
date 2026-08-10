"""Model zoo and raw score extraction.

This module centralizes model construction so every experiment uses the same
hyperparameter conventions and random seeds.  The goal is a broad benchmark of
model families, not exhaustive per-model tuning.  Tree/boosting estimator counts
are controlled by the CLI so smoke tests and heavy runs share one code path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


def balanced_train_indices(y: pd.Series, seed: int) -> np.ndarray:
    """Return a reproducible class-balanced training sample.

    All positive training rows are kept.  The same number of negative rows is
    sampled without replacement.  This mirrors the repeated undersampling idea
    used in the source paper while allowing many random repetitions.
    """

    values = y.to_numpy()
    pos = np.flatnonzero(values == 1)
    neg = np.flatnonzero(values == 0)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Training data needs both classes.")

    rng = np.random.default_rng(seed)
    neg_sample = rng.choice(neg, size=len(pos), replace=False)
    idx = np.concatenate([pos, neg_sample])
    rng.shuffle(idx)
    return idx


def make_model(name: str, seed: int, estimators: int, n_jobs: int) -> Any:
    """Instantiate one model from the benchmark zoo.

    The returned estimator is unfitted.  Calibration is deliberately not handled
    here; the experiment runner calibrates all model outputs consistently after
    fitting.
    """

    # Linear/probabilistic baselines.  These are fast, interpretable, and useful
    # sanity checks against more complex tree ensembles.
    if name == "logistic_regression":
        return LogisticRegression(max_iter=3000, random_state=seed)
    if name == "elastic_net_logistic":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            max_iter=3000,
            random_state=seed,
        )
    if name == "ridge_classifier":
        return RidgeClassifier(random_state=seed)
    if name == "sgd_log_loss":
        return SGDClassifier(loss="log_loss", penalty="l2", max_iter=3000, tol=1e-3, random_state=seed)
    if name == "linear_svm":
        return LinearSVC(random_state=seed, max_iter=10000, dual="auto")
    if name == "rbf_svm":
        return SVC(kernel="rbf", random_state=seed)
    if name == "knn_5":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=n_jobs)
    if name == "gaussian_nb":
        return GaussianNB()
    if name == "lda":
        return LinearDiscriminantAnalysis()

    # Tree and bagging/boosting families.  These usually handle nonlinear
    # financial distress interactions better than pure linear models.
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=estimators, random_state=seed, n_jobs=n_jobs)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=estimators, random_state=seed, n_jobs=n_jobs)
    if name == "bagging_tree":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=estimators,
            random_state=seed,
            n_jobs=n_jobs,
        )
    if name == "adaboost":
        return AdaBoostClassifier(n_estimators=estimators, random_state=seed)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=estimators, random_state=seed)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=estimators, random_state=seed)

    # Optional third-party boosters are imported lazily.  This keeps simple
    # commands importable even if a user is only checking non-boosting models.
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=estimators, random_state=seed, n_jobs=n_jobs, eval_metric="logloss", verbosity=0)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=estimators, random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(iterations=estimators, random_seed=seed, verbose=False, allow_writing_files=False)

    # Neural baseline.  Early stopping uses an internal validation split inside
    # the balanced training sample; final model selection still relies on the
    # chronological validation split outside this estimator.
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=1000,
            early_stopping=True,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def model_score(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Extract a continuous risk score from any supported estimator.

    Preference order:

    1. class probability for estimators with ``predict_proba``;
    2. margin/decision score for SVM-style estimators;
    3. predicted class as a last-resort score.
    """

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        return np.asarray(proba[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict(X), dtype=float)
