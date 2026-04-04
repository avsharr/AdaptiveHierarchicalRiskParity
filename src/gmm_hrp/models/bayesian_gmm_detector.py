"""Variational Bayesian Gaussian mixture for regime detection (ELBO-based model fit)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture

from .regime_features import ew_price_vs_long_ma, rolling_portfolio_drawdown


@dataclass
class BayesianGMMRegimeDetector:
    """Rolling-feature regime detector with Dirichlet-process mixture (automatic sparsity on components).

    Uses variational inference (maximizes ELBO). Crisis posterior mass aggregates components
    whose mean rolling-volatility exceeds the median across *active* mixture components.
    """

    window: int = 21
    trend_ma_window: int = 200
    max_components: int = 6
    weight_concentration_prior: float = 10.0
    max_iter: int = 1000
    tol: float = 1e-4
    reg_covar: float = 1e-4
    n_init: int = 10
    random_state: int = 42
    min_weight: float = 1e-3
    model: BayesianGaussianMixture = field(init=False)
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
    elbo_: float = field(init=False, default=0.0)
    crisis_mask_: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.model = self._new_model(seed=self.random_state)
        self.crisis_mask_ = np.ones(self.max_components, dtype=bool)

    def _new_model(self, seed: int) -> BayesianGaussianMixture:
        return BayesianGaussianMixture(
            n_components=self.max_components,
            covariance_type="full",
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=self.weight_concentration_prior,
            random_state=seed,
            max_iter=self.max_iter,
            tol=self.tol,
            reg_covar=self.reg_covar,
        )

    def _build_features(self, returns: pd.DataFrame) -> pd.DataFrame:
        rolling_vol = returns.std(axis=1).rolling(self.window).mean()
        rolling_mean_ret = returns.mean(axis=1).rolling(self.window).mean()
        rolling_mean_corr = (
            returns.rolling(self.window).corr().groupby(level=0).mean().mean(axis=1)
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
        """Fit variational posterior; refresh crisis mask from component means and stick-breaking weights.

        Args:
            returns: Full return history used to build rolling features (causal).
            max_train_rows: If set, train only on the last N feature rows (forget distant past).
        """
        features = self._build_features(returns)
        if max_train_rows is not None and len(features) > int(max_train_rows):
            features = features.iloc[-int(max_train_rows) :]
        x = features.values
        base_seed = int(self.random_state) if isinstance(self.random_state, int) else 42
        n_try = max(1, int(self.n_init))
        best_lb = -np.inf
        best_model: BayesianGaussianMixture | None = None
        for k in range(n_try):
            m = self._new_model(seed=base_seed + 10_007 * k)
            m.fit(x)
            lb = float(m.lower_bound_)
            if lb > best_lb:
                best_lb = lb
                best_model = m
        if best_model is None:
            raise RuntimeError("Bayesian GMM fit failed")
        self.model = best_model
        self.elbo_ = best_lb

        w = self.model.weights_
        active = w >= self.min_weight
        if not np.any(active):
            active = np.ones_like(w, dtype=bool)

        vol_idx = self.feature_columns_.index("vol")
        vol_means = self.model.means_[:, vol_idx]
        thr = float(np.median(vol_means[active]))
        self.crisis_mask_ = active & (vol_means >= thr)
        if not np.any(self.crisis_mask_):
            k = int(np.argmax(vol_means * active.astype(float)))
            self.crisis_mask_ = np.zeros_like(active, dtype=bool)
            self.crisis_mask_[k] = True

    def crisis_probability(self, returns: pd.DataFrame) -> pd.Series:
        """Posterior mass on crisis-tagged components at each date."""
        features = self._build_features(returns)
        probs = self.model.predict_proba(features.values)
        p = probs[:, self.crisis_mask_].sum(axis=1)
        return pd.Series(p, index=features.index, name="p_crisis")

    def predict_crisis_prob_last_row(self, returns: pd.DataFrame) -> float:
        """Crisis probability for the last feature row under the fitted variational posterior."""
        features = self._build_features(returns)
        if features.empty:
            return float("nan")
        last = features.iloc[[-1]].values
        probs = self.model.predict_proba(last)[0]
        return float(probs[self.crisis_mask_].sum())
