"""Causal smoothing of regime probabilities (mitigate turnover from noisy labels)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class ScalarKalmanLogitSmoother:
    """1-D random-walk Kalman filter on logit(crisis probability).

    Observation model: z_t = x_t + v_t. State: x_t = x_{t-1} + w_t.
    Produces a causal posterior mean x_{t|t} mapped back to [0,1] via sigmoid.
    """

    def __init__(
        self,
        process_var: float = 0.02,
        obs_var: float = 0.15,
        init_var: float | None = None,
    ) -> None:
        self.q = float(process_var)
        self.r = float(obs_var)
        self.p0 = float(init_var) if init_var is not None else obs_var
        self._x: float | None = None
        self._p: float | None = None

    def reset(self) -> None:
        """Drop filter state (e.g. after walk-forward refit boundary)."""
        self._x = None
        self._p = None

    def update(self, p_obs: float) -> float:
        """Ingest one raw crisis probability; return smoothed probability."""
        if not np.isfinite(p_obs):
            return float("nan")
        z = float(_logit(np.array([p_obs]))[0])
        if self._x is None:
            self._x = z
            self._p = self.p0
        else:
            x_pred = self._x
            p_pred = self._p + self.q
            k_gain = p_pred / (p_pred + self.r)
            self._x = x_pred + k_gain * (z - x_pred)
            self._p = (1.0 - k_gain) * p_pred
        return float(_sigmoid(np.array([self._x]))[0])


def smooth_probability_series(
    raw: pd.Series,
    process_var: float = 0.02,
    obs_var: float = 0.15,
) -> pd.Series:
    """Offline causal Kalman smooth over an entire series (same as sequential update)."""
    kf = ScalarKalmanLogitSmoother(process_var=process_var, obs_var=obs_var)
    out = []
    for v in raw.values:
        out.append(kf.update(float(v)))
    return pd.Series(out, index=raw.index, name=raw.name)
