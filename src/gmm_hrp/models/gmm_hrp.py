"""Adaptive GMM-HRP: variational regime inference, dynamic covariance, tail-aware HRP."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .bayesian_gmm_detector import BayesianGMMRegimeDetector
from .covariance_dynamic import dynamic_shrunk_covariance
from .gmm_detector import GMMRegimeDetector
from .hrp import HRP
from .hrp_institutional import InstitutionalHRP
from .regime_kalman import ScalarKalmanLogitSmoother


@dataclass
class GMMHRP:
    """Adaptive HRP with Bayesian GMM regime layer and institutional risk controls.

    When ``adaptive_layers`` is True (default):

    - Variational Bayesian GMM (ELBO) with Dirichlet-process prior on component weights.
    - Posterior crisis probability smoothed by a causal 1-D Kalman filter on logit probability.
    - Schmitt-trigger hysteresis on crisis state to curb weight whipsaw.
    - Ledoit–Wolf / OAS shrinkage intensity increases with smoothed crisis intensity.
    - Hierarchical clustering uses lower-tail dependence distance; recursive bisection uses
      empirical cluster CVaR (tail-risk parity proxy vs variance-only HRP).
    - Optional turnover guard: ignore marginal weight updates below ``turnover_epsilon``.

    Vanilla HRP remains the benchmark estimator (unchanged López de Prado specification).
    """

    window: int = 126
    gmm_lookback: int = 40
    crisis_thr: float = 0.55
    shrink_alpha: float = 0.30
    risk_scale: float = 0.55
    rebal_freq: int = 21
    random_state: int = 42
    gmm_refit_freq_bdays: int = 63
    gmm_min_train_rows: int = 50
    adaptive_layers: bool = True
    max_regimes: int = 6
    kalman_process_var: float = 0.015
    kalman_obs_var: float = 0.12
    crisis_enter_thr: float = 0.58
    crisis_exit_thr: float = 0.46
    shrink_method: str = "ledoit_wolf"
    crisis_shrink_boost: float = 0.9
    turnover_epsilon: float = 0.015
    cvar_alpha: float = 0.05

    _hrp_bench: HRP = field(init=False, repr=False)
    _hrp_adaptive: InstitutionalHRP = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._hrp_bench = HRP(method="single")
        self._hrp_adaptive = InstitutionalHRP(
            linkage_method="single",
            distance_metric="tail_dependence",
            bisection_risk="cvar",
            cvar_alpha=self.cvar_alpha,
        )

    def _shrink_covariance_legacy(self, cov: pd.DataFrame) -> pd.DataFrame:
        """Diagonal blend used only in non-adaptive crisis branch."""
        diag = pd.DataFrame(0.0, index=cov.index, columns=cov.columns)
        for col in cov.columns:
            diag.loc[col, col] = cov.loc[col, col]
        return (1.0 - self.shrink_alpha) * cov + self.shrink_alpha * diag

    def _first_gmm_fit_index(self, returns: pd.DataFrame) -> int:
        probe = (
            BayesianGMMRegimeDetector(
                window=self.gmm_lookback,
                max_components=self.max_regimes,
                random_state=self.random_state,
            )
            if self.adaptive_layers
            else GMMRegimeDetector(window=self.gmm_lookback, random_state=self.random_state)
        )
        min_rows = max(self.gmm_min_train_rows, 30)
        for i in range(self.gmm_lookback + 5, len(returns)):
            feat = probe._build_features(returns.iloc[:i])
            if len(feat) >= min_rows:
                return i
        return len(returns)

    def _walk_forward_p_crisis(
        self, returns: pd.DataFrame
    ) -> tuple[pd.Series, pd.Series | None]:
        """Raw and optionally Kalman-smoothed crisis probabilities (walk-forward, causal)."""
        n = len(returns)
        min_i = self._first_gmm_fit_index(returns)
        idx_out: list[pd.Timestamp] = []
        raw_vals: list[float] = []
        smooth_vals: list[float] = []

        if self.adaptive_layers:
            detector = BayesianGMMRegimeDetector(
                window=self.gmm_lookback,
                max_components=self.max_regimes,
                random_state=self.random_state,
            )
        else:
            detector = GMMRegimeDetector(window=self.gmm_lookback, random_state=self.random_state)

        kf: ScalarKalmanLogitSmoother | None = None
        if self.adaptive_layers:
            kf = ScalarKalmanLogitSmoother(
                process_var=self.kalman_process_var,
                obs_var=self.kalman_obs_var,
            )

        last_refit_i = -1
        for i in range(min_i, n):
            if last_refit_i < 0 or (i - last_refit_i) >= self.gmm_refit_freq_bdays:
                detector.fit(returns.iloc[:i])
                last_refit_i = i
                if kf is not None:
                    kf.reset()
            p_raw = detector.predict_crisis_prob_last_row(returns.iloc[: i + 1])
            idx_out.append(returns.index[i])
            raw_vals.append(p_raw)
            if kf is not None:
                smooth_vals.append(kf.update(p_raw))
            else:
                smooth_vals.append(p_raw)

        raw_s = pd.Series(raw_vals, index=idx_out, name="p_crisis_raw")
        smooth_s = (
            pd.Series(smooth_vals, index=idx_out, name="p_crisis")
            if self.adaptive_layers
            else None
        )
        out = smooth_s if smooth_s is not None else raw_s
        return out, raw_s if self.adaptive_layers else None

    def backtest(
        self, returns: pd.DataFrame
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """Benchmark HRP vs adaptive GMM-HRP vs 1/N; fourth series is smoothed P(crisis)."""
        p_crisis, _p_raw = self._walk_forward_p_crisis(returns)

        hrp_port_ret = pd.Series(index=returns.index, dtype=float, name="hrp")
        gmm_port_ret = pd.Series(index=returns.index, dtype=float, name="gmm_hrp")

        w_hrp: pd.Series | None = None
        w_gmm: pd.Series | None = None
        crisis_active = False

        for i, dt in enumerate(returns.index):
            if i < self.window:
                continue

            p_t = float(p_crisis.loc[dt]) if dt in p_crisis.index else 0.0

            if self.adaptive_layers:
                if not crisis_active and p_t >= self.crisis_enter_thr:
                    crisis_active = True
                elif crisis_active and p_t <= self.crisis_exit_thr:
                    crisis_active = False
            else:
                crisis_active = dt in p_crisis.index and p_t > self.crisis_thr

            if i % self.rebal_freq == 0:
                hist = returns.iloc[i - self.window : i]
                w_hrp = self._hrp_bench.fit(hist)

                if self.adaptive_layers:
                    cov_gmm = dynamic_shrunk_covariance(
                        hist,
                        crisis_intensity=p_t,
                        method=self.shrink_method,
                        crisis_shrink_boost=self.crisis_shrink_boost,
                    )
                    w_new = self._hrp_adaptive.fit(hist, cov_override=cov_gmm)
                    if crisis_active:
                        w_new = w_new * self.risk_scale
                    if w_gmm is not None and self.turnover_epsilon > 0:
                        delta = float((w_new - w_gmm).abs().max())
                        if delta < self.turnover_epsilon:
                            w_new = w_gmm
                    w_gmm = w_new
                else:
                    cov = hist.cov()
                    if crisis_active:
                        cov_gmm = self._shrink_covariance_legacy(cov)
                        w_gmm = self._hrp_bench.fit(hist, cov_override=cov_gmm) * self.risk_scale
                    else:
                        w_gmm = self._hrp_bench.fit(hist)

            if w_hrp is not None:
                hrp_port_ret.loc[dt] = float((returns.loc[dt] * w_hrp).sum())
            if w_gmm is not None:
                gmm_port_ret.loc[dt] = float((returns.loc[dt] * w_gmm).sum())

        hrp_port_ret = hrp_port_ret.dropna()
        gmm_port_ret = gmm_port_ret.dropna()
        common_idx = hrp_port_ret.index.intersection(gmm_port_ret.index)
        ew_port_ret = returns.mean(axis=1).loc[common_idx]
        ew_port_ret.name = "equal_weight"
        return (
            hrp_port_ret.loc[common_idx],
            gmm_port_ret.loc[common_idx],
            ew_port_ret,
            p_crisis,
        )
