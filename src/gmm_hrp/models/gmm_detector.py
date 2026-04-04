"""Gaussian Mixture Model based regime detector."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sklearn.mixture import GaussianMixture

from .regime_features import ew_price_vs_long_ma, rolling_portfolio_drawdown


@dataclass
class GMMRegimeDetector:
    """Detect market regimes using rolling features and GMM."""

    window: int = 21
    trend_ma_window: int = 200
    n_components: int = 2
    n_init: int = 20
    max_iter: int = 1000
    reg_covar: float = 1e-4
    random_state: int = 42
    model: GaussianMixture = field(init=False)
    crisis_component_: int = field(init=False, default=0)
    feature_columns_: list[str] = field(
        init=False,
        default_factory=lambda: [
            "vol",
            "mean_ret",
            "mean_corr",
            "roll_dd",
            "px_vs_ma",
        ],
    )

    def __post_init__(self) -> None:
        """Initialize GMM model."""
        self.model = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            n_init=self.n_init,
            max_iter=self.max_iter,
            reg_covar=self.reg_covar,
            random_state=self.random_state,
        )

    def _build_features(self, returns: pd.DataFrame) -> pd.DataFrame:
        """Build rolling feature dataframe for regime classification."""
        rolling_vol = returns.std(axis=1).rolling(self.window).mean()
        rolling_mean_ret = returns.mean(axis=1).rolling(self.window).mean()
        rolling_mean_corr = (
            returns.rolling(self.window)
            .corr()
            .groupby(level=0)
            .mean()
            .mean(axis=1)
        )
        roll_dd = rolling_portfolio_drawdown(returns, self.window)
        px_vs_ma = ew_price_vs_long_ma(returns, self.trend_ma_window)
        features = pd.DataFrame(
            {
                "vol": rolling_vol,
                "mean_ret": rolling_mean_ret,
                "mean_corr": rolling_mean_corr,
                "roll_dd": roll_dd,
                "px_vs_ma": px_vs_ma,
            },
            index=returns.index,
        ).dropna()
        return features

    def fit(
        self,
        returns: pd.DataFrame,
        max_train_rows: int | None = None,
    ) -> None:
        """Fit the GMM and infer crisis component.

        Args:
            returns: Asset return matrix (full path for causal rolling features).
            max_train_rows: If set, train only on the last N feature rows.
        """
        features = self._build_features(returns)
        if max_train_rows is not None and len(features) > int(max_train_rows):
            features = features.iloc[-int(max_train_rows) :]
        self.model.fit(features.values)
        means = self.model.means_
        vol_idx = self.feature_columns_.index("vol")
        self.crisis_component_ = int(means[:, vol_idx].argmax())

    def crisis_probability(self, returns: pd.DataFrame) -> pd.Series:
        """Estimate crisis probability time series.

        Args:
            returns: Asset return matrix.

        Returns:
            Crisis probability indexed by date.
        """
        features = self._build_features(returns)
        probs = self.model.predict_proba(features.values)
        p_crisis = probs[:, self.crisis_component_]
        return pd.Series(p_crisis, index=features.index, name="p_crisis")

    def predict_crisis_prob_last_row(self, returns: pd.DataFrame) -> float:
        """Crisis probability for the last row using the current fitted model.

        Args:
            returns: Asset returns up to and including the target day.

        Returns:
            P(crisis) for the last available feature row, or NaN if missing.
        """
        features = self._build_features(returns)
        if features.empty:
            return float("nan")
        last = features.iloc[[-1]]
        probs = self.model.predict_proba(last.values)
        return float(probs[0, self.crisis_component_])
