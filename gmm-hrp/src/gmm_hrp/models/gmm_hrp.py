"""Adaptive GMM-HRP strategy."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .gmm_detector import GMMRegimeDetector
from .hrp import HRP


@dataclass
class GMMHRP:
    """Adaptive HRP with GMM-based crisis detection."""

    window: int = 126
    gmm_lookback: int = 40
    crisis_thr: float = 0.55
    shrink_alpha: float = 0.30
    risk_scale: float = 0.55
    rebal_freq: int = 21
    random_state: int = 42

    def _shrink_covariance(self, cov: pd.DataFrame) -> pd.DataFrame:
        """Apply diagonal shrinkage in crisis regime."""
        diag = pd.DataFrame(0.0, index=cov.index, columns=cov.columns)
        for col in cov.columns:
            diag.loc[col, col] = cov.loc[col, col]
        return (1.0 - self.shrink_alpha) * cov + self.shrink_alpha * diag

    def backtest(self, returns: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Run HRP vs GMM-HRP backtest.

        Args:
            returns: Daily asset returns.

        Returns:
            Tuple: (hrp_returns, gmm_hrp_returns, crisis_probability_series).
        """
        detector = GMMRegimeDetector(window=self.gmm_lookback, random_state=self.random_state)
        detector.fit(returns)
        p_crisis = detector.crisis_probability(returns)

        hrp_model = HRP()
        hrp_port_ret = pd.Series(index=returns.index, dtype=float, name="hrp")
        gmm_port_ret = pd.Series(index=returns.index, dtype=float, name="gmm_hrp")

        w_hrp = None
        w_gmm = None
        for i, dt in enumerate(returns.index):
            if i < self.window:
                continue
            if i % self.rebal_freq == 0:
                hist = returns.iloc[i - self.window : i]
                cov = hist.cov()
                w_hrp = hrp_model.fit(hist)
                if dt in p_crisis.index and p_crisis.loc[dt] > self.crisis_thr:
                    cov_gmm = self._shrink_covariance(cov)
                    w_gmm = hrp_model.fit(hist, cov_override=cov_gmm) * self.risk_scale
                else:
                    w_gmm = hrp_model.fit(hist)
            if w_hrp is not None:
                hrp_port_ret.loc[dt] = float((returns.loc[dt] * w_hrp).sum())
            if w_gmm is not None:
                gmm_port_ret.loc[dt] = float((returns.loc[dt] * w_gmm).sum())

        hrp_port_ret = hrp_port_ret.dropna()
        gmm_port_ret = gmm_port_ret.dropna()
        common_idx = hrp_port_ret.index.intersection(gmm_port_ret.index)
        return hrp_port_ret.loc[common_idx], gmm_port_ret.loc[common_idx], p_crisis
