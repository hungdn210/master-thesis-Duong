"""Leakage-safe preprocessing fitted only on training rows.

All learned preprocessing statistics live here: imputation medians,
winsorisation bounds, signed-log transforms, and scaling parameters.  The class
is deliberately stateful so the experiment runner can fit it on train-core rows
only and then apply the exact same transformations to calibration, validation,
and test rows without refitting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class LeakageSafePreprocessor:
    """Median impute, signed-log transform, train-only winsorise, then scale.

    Parameters
    ----------
    binary_like:
        Feature names that should not receive the signed-log transform.  This is
        used for indicator variables such as ``negative_equity`` and
        ``recession_flag``.
    winsor_low, winsor_high:
        Quantiles used to clip extreme values.  These quantiles are estimated
        on the training split only to avoid test-set leakage.
    """

    def __init__(self, binary_like: set[str] | None = None, winsor_low: float = 0.01, winsor_high: float = 0.99):
        self.binary_like = binary_like or set()
        self.winsor_low = winsor_low
        self.winsor_high = winsor_high
        self.features: list[str] = []
        self.log_features: list[str] = []
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.lower_: pd.Series | None = None
        self.upper_: pd.Series | None = None

    def fit(self, X: pd.DataFrame) -> "LeakageSafePreprocessor":
        """Estimate preprocessing statistics from the training feature matrix."""

        self.features = list(X.columns)
        self.log_features = [c for c in self.features if c not in self.binary_like]

        # Replace infinities before imputation because engineered ratios can
        # divide by near-zero denominators and create non-finite values.
        clean = X.replace([np.inf, -np.inf], np.nan)
        arr = self.imputer.fit_transform(clean)
        frame = pd.DataFrame(arr, columns=self.features, index=X.index)

        # Signed log compresses heavy-tailed accounting ratios while preserving
        # sign information, which is important for losses, negative equity, etc.
        frame = self._signed_log(frame)

        # Winsorisation bounds are learned here and reused in transform().
        # This is the leakage-safe part: validation/test values never affect the
        # clipping thresholds.
        self.lower_ = frame.quantile(self.winsor_low)
        self.upper_ = frame.quantile(self.winsor_high)
        frame = frame.clip(self.lower_, self.upper_, axis=1)

        # Scaling is also train-only.  Tree models do not require scaling, but a
        # shared preprocessed matrix keeps all model families comparable.
        self.scaler.fit(frame)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing statistics to a new feature matrix."""

        # The explicit column selection enforces the training feature order and
        # fails fast if a downstream caller passes an incompatible frame.
        clean = X[self.features].replace([np.inf, -np.inf], np.nan)
        arr = self.imputer.transform(clean)
        frame = pd.DataFrame(arr, columns=self.features, index=X.index)
        frame = self._signed_log(frame)
        frame = frame.clip(self.lower_, self.upper_, axis=1)
        scaled = self.scaler.transform(frame)
        return pd.DataFrame(scaled, columns=self.features, index=X.index)

    def _signed_log(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply sign(x) * log(1 + abs(x)) to continuous numeric features."""

        out = frame.copy()
        if self.log_features:
            values = out[self.log_features]
            out[self.log_features] = np.sign(values) * np.log1p(np.abs(values))
        return out
