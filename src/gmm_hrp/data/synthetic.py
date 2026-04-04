"""Synthetic data generator for crisis-regime experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _block_corr_matrix(
    n_assets: int,
    within_corr: float,
    between_corr: float,
) -> np.ndarray:
    """Create two-block correlation matrix."""
    split = n_assets // 2
    corr = np.full((n_assets, n_assets), between_corr, dtype=float)
    corr[:split, :split] = within_corr
    corr[split:, split:] = within_corr
    np.fill_diagonal(corr, 1.0)
    return corr


def synthetic_shock_window(
    seed: int,
    n_days: int = 1200,
    min_start: int = 450,
    min_tail_after_shock: int = 50,
    shock_len_min: int = 70,
    shock_len_max: int = 150,
) -> tuple[int, int]:
    """Pseudo-random shock interval [start, end] inclusive, reproducible per ``seed``.

    Ensures varied Monte Carlo paths across seeds (FIX 7).
    """
    rng = np.random.default_rng(seed)
    length = int(rng.integers(shock_len_min, shock_len_max + 1))
    hi = n_days - length - min_tail_after_shock
    if hi <= min_start:
        start = min_start
        end = min(start + length - 1, n_days - 1)
        return start, end
    start = int(rng.integers(min_start, hi + 1))
    end = start + length - 1
    return start, end


def generate_synthetic_returns(
    n_assets: int = 8,
    n_days: int = 1200,
    shock_start: int = 750,
    shock_end: int = 850,
    seed: int = 42,
    normal_sigma: float = 0.006,
    crisis_sigma: float = 0.014,
    normal_drift: float = 0.0004,
    crisis_drift: float = -0.0008,
) -> pd.DataFrame:
    """Generate synthetic returns with correlation shock.

    Args:
        n_assets: Number of assets.
        n_days: Number of daily observations.
        shock_start: Shock interval start index.
        shock_end: Shock interval end index.
        seed: Random seed.
        normal_sigma: Daily volatility scaling for normal regime.
        crisis_sigma: Daily volatility scaling for crisis regime.
        normal_drift: Drift in normal period.
        crisis_drift: Drift in crisis period.

    Returns:
        Dataframe of synthetic daily returns.
    """
    rng = np.random.default_rng(seed)
    normal_corr = _block_corr_matrix(n_assets, within_corr=0.40, between_corr=0.05)
    crisis_corr = _block_corr_matrix(n_assets, within_corr=0.90, between_corr=0.65)
    normal_cov = (normal_sigma**2) * normal_corr
    crisis_cov = (crisis_sigma**2) * crisis_corr

    all_returns: list[np.ndarray] = []
    for day in range(n_days):
        in_crisis = shock_start <= day <= shock_end
        mean = np.full(n_assets, crisis_drift if in_crisis else normal_drift, dtype=float)
        cov = crisis_cov if in_crisis else normal_cov
        all_returns.append(rng.multivariate_normal(mean, cov))

    dates = pd.bdate_range("2018-01-01", periods=n_days)
    columns = [f"Asset_{i+1}" for i in range(n_assets)]
    return pd.DataFrame(np.array(all_returns), index=dates, columns=columns)
