"""Adaptive GMM-HRP: variational regime inference, dynamic covariance, tail-aware HRP."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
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
    - Schmitt-trigger hysteresis on crisis state to curb weight whipsaw; optional
      ``min_crisis_duration`` requires ``p_smooth`` to stay at/above ``crisis_enter_thr``
      for that many consecutive days before entering crisis (filters 1-day spikes).
      ``min_calm_reentry_days`` adds a cooldown in calm state before re-entry is allowed.
    - **Calm (hysteresis off):** same construction as benchmark HRP (sample covariance,
      correlation distance, single linkage, variance bisection).
    - **Crisis (hysteresis on):** dynamic shrunk covariance; by default tail-dependence +
      CVaR bisection (``institutional_crisis=True``). If ``institutional_crisis=False``
      (ablation), classic HRP on the shrunk matrix only. Graduated exposure scaling
      applies **only while hysteresis crisis is active** (calm periods use full weight).
    - Kalman filter resets only on hysteresis transitions (not on periodic GMM refit).
    - Optional turnover guard: ignore marginal weight updates below ``turnover_epsilon``.
    - In hysteresis **crisis**, covariance shrink uses at least ``crisis_cov_intensity_floor``
      so defence does not collapse when smoothed p is already mid-range (tail-risk).
    - **Lag control:** higher ``crisis_exit_thr`` leaves crisis state sooner as smoothed p falls;
      lower ``crisis_enter_thr`` enters slightly earlier; larger ``kalman_obs_var`` smooths p vs. raw GMM noise.
    - **Vol calm gate:** while in crisis, if short-horizon cross-sectional vol falls below
      ``vol_calm_max_ratio`` times the typical level in the prior year, hysteresis exits
      immediately (reduces ``p``/Kalman stickiness after stress).
    - **Blend:** in crisis, final weights are ``(1-gmm_weight_blend)*w_classic + gmm_weight_blend*w_defensive``.
    - **GMM memory:** rolling feature window ``gmm_lookback`` is short; optional ``gmm_fit_history_bdays``
      trains the mixture only on the last N feature rows so distant crises do not dominate.
    - **Trend feature:** EW synthetic price vs ``gmm_trend_ma_window``-day MA (``px_vs_ma``) separates
      volatile bull from volatile bear.

    Vanilla HRP remains the benchmark estimator (unchanged López de Prado specification).
    """

    window: int = 126
    gmm_lookback: int = 21
    gmm_fit_history_bdays: int | None = 378
    gmm_trend_ma_window: int = 200
    crisis_thr: float = 0.55
    shrink_alpha: float = 0.30
    risk_scale: float = 0.72
    rebal_freq: int = 21
    random_state: int = 42
    gmm_refit_freq_bdays: int = 63
    gmm_min_train_rows: int = 50
    adaptive_layers: bool = True
    max_regimes: int = 6
    gmm_max_iter: int = 1000
    gmm_reg_covar: float = 1e-4
    gmm_n_init: int = 10
    kalman_process_var: float = 0.032
    kalman_obs_var: float = 0.24
    crisis_enter_thr: float = 0.82
    crisis_exit_thr: float = 0.52
    min_crisis_duration: int = 10
    min_calm_reentry_days: int = 20
    min_crisis_segment_days: int = 4
    shrink_method: str = "ledoit_wolf"
    crisis_shrink_boost: float = 1.05
    turnover_epsilon: float = 0.015
    cvar_alpha: float = 0.05
    risk_scale_floor: float = 0.52
    crisis_cov_intensity_floor: float = 0.92
    institutional_crisis: bool = True
    gmm_weight_blend: float = 0.2
    vol_calm_gate: bool = True
    vol_gate_short: int = 21
    vol_gate_long: int = 252
    vol_calm_max_ratio: float = 0.82

    _hrp_bench: HRP = field(init=False, repr=False)
    _hrp_adaptive: InstitutionalHRP = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if int(self.min_crisis_duration) < 1:
            raise ValueError("min_crisis_duration must be >= 1")
        if int(self.min_calm_reentry_days) < 0:
            raise ValueError("min_calm_reentry_days must be >= 0")
        if int(self.min_crisis_segment_days) < 1:
            raise ValueError("min_crisis_segment_days must be >= 1")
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

    def _make_regime_detector(
        self,
    ) -> BayesianGMMRegimeDetector | GMMRegimeDetector:
        if self.adaptive_layers:
            return BayesianGMMRegimeDetector(
                window=self.gmm_lookback,
                trend_ma_window=self.gmm_trend_ma_window,
                max_components=self.max_regimes,
                random_state=self.random_state,
                max_iter=self.gmm_max_iter,
                reg_covar=self.gmm_reg_covar,
                n_init=self.gmm_n_init,
            )
        return GMMRegimeDetector(
            window=self.gmm_lookback,
            trend_ma_window=self.gmm_trend_ma_window,
            random_state=self.random_state,
            max_iter=self.gmm_max_iter,
            reg_covar=self.gmm_reg_covar,
            n_init=self.gmm_n_init,
        )

    def _first_gmm_fit_index(self, returns: pd.DataFrame) -> int:
        probe = self._make_regime_detector()
        min_rows = max(self.gmm_min_train_rows, 30)
        warmup = max(self.gmm_lookback, self.gmm_trend_ma_window) + 15
        for i in range(warmup, len(returns)):
            feat = probe._build_features(returns.iloc[:i])
            if len(feat) >= min_rows:
                return i
        return len(returns)

    def _effective_risk_scale(self, p_smoothed: float) -> float:
        """Graduated exposure in crisis: 1 at p=0, ``risk_scale_floor`` at p=1 (steeper DD cut)."""
        p = float(np.clip(p_smoothed, 0.0, 1.0))
        return 1.0 - (1.0 - self.risk_scale_floor) * p

    def _crisis_cov_intensity(self, p_smoothed: float) -> float:
        """Blend Ledoit–Wolf/OAS toward diagonal at least ``crisis_cov_intensity_floor`` in crisis."""
        p = float(np.clip(p_smoothed, 0.0, 1.0))
        return float(min(1.0, max(p, self.crisis_cov_intensity_floor)))

    def _enforce_min_crisis_segment_days(self, flags: list[bool]) -> list[bool]:
        """Drop crisis runs shorter than ``min_crisis_segment_days`` as noise."""
        min_len = max(1, int(self.min_crisis_segment_days))
        if min_len <= 1 or not flags:
            return flags
        out = flags.copy()
        i = 0
        n = len(out)
        while i < n:
            if not out[i]:
                i += 1
                continue
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_len:
                for k in range(i, j):
                    out[k] = False
            i = j
        return out

    def _vol_calm_gate_trigger(self, returns: pd.DataFrame, end_ix: int) -> bool:
        """True if recent cross-sectional vol is low vs trailing-year typical (exit crisis fast)."""
        if end_ix < self.vol_gate_short or not self.vol_calm_gate:
            return False
        short = returns.iloc[end_ix - self.vol_gate_short : end_ix]
        if len(short) < self.vol_gate_short:
            return False
        v_short = float(short.std(axis=1).mean())
        long_start = max(0, end_ix - self.vol_gate_long)
        long_slice = returns.iloc[long_start:end_ix]
        if len(long_slice) < self.gmm_lookback + self.vol_gate_short:
            return False
        roll = long_slice.std(axis=1).rolling(
            self.vol_gate_short, min_periods=self.vol_gate_short
        ).mean()
        ref = float(roll.median())
        if not np.isfinite(ref) or ref <= 0.0:
            return False
        return v_short < ref * float(self.vol_calm_max_ratio)

    def _walk_forward_p_crisis(
        self, returns: pd.DataFrame
    ) -> tuple[pd.Series, pd.Series | None, pd.Series]:
        """Walk-forward crisis prob, raw series, and hysteresis mask (Kalman reset on regime flip only)."""
        n = len(returns)
        min_i = self._first_gmm_fit_index(returns)
        idx_out: list[pd.Timestamp] = []
        raw_vals: list[float] = []
        smooth_vals: list[float] = []
        crisis_flags: list[bool] = []

        detector = self._make_regime_detector()

        kf: ScalarKalmanLogitSmoother | None = None
        if self.adaptive_layers:
            kf = ScalarKalmanLogitSmoother(
                process_var=self.kalman_process_var,
                obs_var=self.kalman_obs_var,
            )

        last_refit_i = -1
        crisis_active = False
        enter_streak = 0
        need_enter = max(1, int(self.min_crisis_duration))
        reentry_cooldown = max(0, int(self.min_calm_reentry_days))
        calm_days_since_exit = reentry_cooldown

        for i in range(min_i, n):
            if last_refit_i < 0 or (i - last_refit_i) >= self.gmm_refit_freq_bdays:
                if self.gmm_fit_history_bdays is not None:
                    detector.fit(
                        returns.iloc[:i],
                        max_train_rows=self.gmm_fit_history_bdays,
                    )
                else:
                    detector.fit(returns.iloc[:i])
                last_refit_i = i

            # Signal for day i must use information only up to day i-1 (no look-ahead).
            p_raw = detector.predict_crisis_prob_last_row(returns.iloc[:i])
            idx_out.append(returns.index[i])
            raw_vals.append(p_raw)

            if kf is None:
                smooth_vals.append(p_raw)
                crisis_active = p_raw > self.crisis_thr
                crisis_flags.append(crisis_active)
                continue

            p_smooth = kf.update(p_raw)
            new_active = crisis_active
            if crisis_active:
                vol_exit = self._vol_calm_gate_trigger(returns, i)
                if p_smooth <= self.crisis_exit_thr or vol_exit:
                    new_active = False
            else:
                calm_days_since_exit += 1
                if calm_days_since_exit >= reentry_cooldown and p_smooth >= self.crisis_enter_thr:
                    enter_streak += 1
                    if enter_streak >= need_enter:
                        new_active = True
                else:
                    enter_streak = 0

            if new_active != crisis_active:
                kf.reset()
                p_smooth = kf.update(p_raw)
                crisis_active = new_active
                if crisis_active:
                    calm_days_since_exit = 0
                else:
                    calm_days_since_exit = 0
                    enter_streak = 0
            else:
                crisis_active = new_active

            smooth_vals.append(p_smooth)
            crisis_flags.append(crisis_active)

        raw_s = pd.Series(raw_vals, index=idx_out, name="p_crisis_raw")
        smooth_s = (
            pd.Series(smooth_vals, index=idx_out, name="p_crisis")
            if self.adaptive_layers
            else None
        )
        crisis_flags = self._enforce_min_crisis_segment_days(crisis_flags)
        crisis_mask_partial = pd.Series(crisis_flags, index=idx_out, dtype=bool, name="crisis_active")
        out = smooth_s if smooth_s is not None else raw_s
        return out, raw_s if self.adaptive_layers else None, crisis_mask_partial

    def backtest(
        self, returns: pd.DataFrame
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
        """Benchmark HRP vs adaptive GMM-HRP vs 1/N; p_crisis and hysteresis crisis mask."""
        p_crisis, _p_raw, crisis_mask_partial = self._walk_forward_p_crisis(returns)
        crisis_active_s = pd.Series(False, index=returns.index, dtype=bool)
        crisis_active_s.loc[crisis_mask_partial.index] = crisis_mask_partial

        hrp_port_ret = pd.Series(index=returns.index, dtype=float, name="hrp")
        gmm_port_ret = pd.Series(index=returns.index, dtype=float, name="gmm_hrp")

        w_hrp: pd.Series | None = None
        w_gmm: pd.Series | None = None
        prev_w_gmm: pd.Series | None = None
        turnover_half_l1: list[float] = []

        for i, dt in enumerate(returns.index):
            if i < self.window:
                continue

            p_t = float(p_crisis.loc[dt]) if dt in p_crisis.index else 0.0
            crisis_active_bt = bool(crisis_active_s.loc[dt])

            if i % self.rebal_freq == 0:
                hist = returns.iloc[i - self.window : i]
                w_hrp = self._hrp_bench.fit(hist)

                if self.adaptive_layers:
                    w_classic = self._hrp_bench.fit(hist)
                    if crisis_active_bt:
                        cov_gmm = dynamic_shrunk_covariance(
                            hist,
                            crisis_intensity=self._crisis_cov_intensity(p_t),
                            method=self.shrink_method,
                            crisis_shrink_boost=self.crisis_shrink_boost,
                        )
                        if self.institutional_crisis:
                            w_new = self._hrp_adaptive.fit(hist, cov_override=cov_gmm)
                        else:
                            w_new = self._hrp_bench.fit(hist, cov_override=cov_gmm)
                    else:
                        w_new = w_classic
                    eff = (
                        self._effective_risk_scale(p_t) if crisis_active_bt else 1.0
                    )
                    w_new = w_new * eff
                    if crisis_active_bt and self.gmm_weight_blend > 0.0:
                        b = float(np.clip(self.gmm_weight_blend, 0.0, 1.0))
                        w_new = (1.0 - b) * w_classic + b * w_new
                    if w_gmm is not None and self.turnover_epsilon > 0:
                        delta = float((w_new - w_gmm).abs().max())
                        if delta < self.turnover_epsilon:
                            w_new = w_gmm
                    if prev_w_gmm is not None:
                        turnover_half_l1.append(
                            0.5 * float((w_new - prev_w_gmm).abs().sum())
                        )
                    prev_w_gmm = w_new.copy()
                    w_gmm = w_new
                else:
                    cov = hist.cov()
                    if crisis_active_bt:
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
        p_aligned = p_crisis.reindex(common_idx).fillna(0.0)
        crisis_mask = crisis_active_s.reindex(common_idx).fillna(False)
        if self.adaptive_layers:
            mean_tov = (
                float(np.mean(turnover_half_l1))
                if turnover_half_l1
                else float("nan")
            )
            self._last_backtest_diagnostics = {
                "gmm_mean_half_l1_turnover": mean_tov,
                "gmm_n_rebalance_turnovers": int(len(turnover_half_l1)),
            }
        else:
            self._last_backtest_diagnostics = {}
        return (
            hrp_port_ret.loc[common_idx],
            gmm_port_ret.loc[common_idx],
            ew_port_ret,
            p_aligned,
            crisis_mask,
        )
