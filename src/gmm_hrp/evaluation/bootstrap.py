"""Bootstrap inference for strategy comparison."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .metrics import sharpe_ratio


def _circular_block_bootstrap_indices(
    n_obs: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample row indices via circular block bootstrap.

    Args:
        n_obs: Number of observations.
        block_size: Block length; if 1, equivalent to i.i.d. resampling.
        rng: NumPy random generator.

    Returns:
        Array of length ``n_obs`` of indices in ``[0, n_obs)``.
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    if block_size == 1:
        return rng.integers(0, n_obs, size=n_obs)

    idx: list[int] = []
    while len(idx) < n_obs:
        start = int(rng.integers(0, n_obs))
        for k in range(block_size):
            idx.append((start + k) % n_obs)
    return np.array(idx[:n_obs], dtype=int)


def bootstrap_metric_distribution(
    returns: pd.Series,
    metric_fn: Callable[[pd.Series], float],
    n_bootstrap: int,
    random_state: int,
    block_size: int = 1,
) -> tuple[float, np.ndarray]:
    """Bootstrap distribution of a scalar metric for one return series.

    Args:
        returns: Aligned daily returns (no NaNs recommended).
        metric_fn: Maps return series to a float (e.g. Sharpe).
        n_bootstrap: Number of bootstrap draws.
        random_state: RNG seed.
        block_size: Block length for circular block bootstrap; 1 = i.i.d. rows.

    Returns:
        Tuple of (point estimate, array of bootstrap metric values).
    """
    clean = returns.dropna()
    n = len(clean)
    if n < 2:
        raise ValueError("Need at least 2 observations for bootstrap")
    rng = np.random.default_rng(random_state)
    point = float(metric_fn(clean))
    values = np.empty(n_bootstrap, dtype=float)
    arr = clean.values.astype(float)
    for b in range(n_bootstrap):
        ix = _circular_block_bootstrap_indices(n, block_size, rng)
        sample = pd.Series(arr[ix], index=clean.index[ix])
        values[b] = float(metric_fn(sample))
    return point, values


def bootstrap_paired_sharpe_difference(
    series_a: pd.Series,
    series_b: pd.Series,
    n_bootstrap: int,
    random_state: int,
    confidence_level: float = 0.95,
    block_size: int = 1,
) -> dict[str, float]:
    """Bootstrap confidence interval for Sharpe(B) - Sharpe(A) on paired days.

    Args:
        series_a: First strategy daily returns.
        series_b: Second strategy daily returns (same index as A).
        n_bootstrap: Number of bootstrap replications.
        random_state: RNG seed.
        confidence_level: Two-sided interval probability mass.
        block_size: Block length for circular block bootstrap.

    Returns:
        Dict with point estimates, mean bootstrap diff, and CI bounds.
    """
    df = pd.concat([series_a, series_b], axis=1).dropna()
    if df.shape[1] != 2:
        raise ValueError("series_a and series_b must align to two columns")
    df.columns = ["a", "b"]
    n = len(df)
    if n < 2:
        raise ValueError("Need at least 2 paired observations")
    rng = np.random.default_rng(random_state)
    sharpe_a = float(sharpe_ratio(df["a"]))
    sharpe_b = float(sharpe_ratio(df["b"]))
    diff_point = sharpe_b - sharpe_a
    diffs = np.empty(n_bootstrap, dtype=float)
    a_arr = df["a"].values.astype(float)
    b_arr = df["b"].values.astype(float)
    for b in range(n_bootstrap):
        ix = _circular_block_bootstrap_indices(n, block_size, rng)
        sa = sharpe_ratio(pd.Series(a_arr[ix]))
        sb = sharpe_ratio(pd.Series(b_arr[ix]))
        diffs[b] = float(sb - sa)
    alpha = (1.0 - confidence_level) / 2.0
    ci_low = float(np.quantile(diffs, alpha))
    ci_high = float(np.quantile(diffs, 1.0 - alpha))
    prop_positive = float(np.mean(diffs > 0.0))
    return {
        "sharpe_a": sharpe_a,
        "sharpe_b": sharpe_b,
        "sharpe_diff_point": diff_point,
        "sharpe_diff_ci_low": ci_low,
        "sharpe_diff_ci_high": ci_high,
        "p_b_sharpe_gt_a": prop_positive,
        "n_obs": float(n),
    }


def bootstrap_sharpe_comparison_multi(
    aligned: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
    confidence_level: float = 0.95,
    block_size: int = 21,
) -> pd.DataFrame:
    """Block-bootstrap Sharpe for each strategy pair; includes P(HRP Sharpe ≥ GMM Sharpe).

    Args:
        aligned: Columns include at least ``HRP`` and ``GMM-HRP`` (and optionally ``1/N``).
        n_bootstrap: Number of replications.
        random_state: RNG seed.
        confidence_level: Two-sided CI for Sharpe(GMM) − Sharpe(ref).
        block_size: Circular block length (use >1 for serial dependence).

    Returns:
        One row per comparison with point Sharpe diff, CI, and one-sided competition p-values.
    """
    df = aligned.dropna()
    if len(df) < 5:
        raise ValueError("Need enough overlapping observations for bootstrap")
    n = len(df)
    rng = np.random.default_rng(random_state)
    pairs: list[tuple[str, str, str]] = [
        ("HRP", "GMM-HRP", "GMM-HRP vs HRP"),
    ]
    if "1/N" in df.columns:
        pairs.append(("1/N", "GMM-HRP", "GMM-HRP vs 1/N"))

    rows: list[dict[str, float | str]] = []
    for ref, adv, label in pairs:
        a_arr = df[ref].values.astype(float)
        b_arr = df[adv].values.astype(float)
        sa_pt = sharpe_ratio(pd.Series(a_arr))
        sb_pt = sharpe_ratio(pd.Series(b_arr))
        diff_point = float(sb_pt - sa_pt)
        diffs = np.empty(n_bootstrap, dtype=float)
        hrp_beats = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            ix = _circular_block_bootstrap_indices(n, block_size, rng)
            sa = sharpe_ratio(pd.Series(a_arr[ix]))
            sb = sharpe_ratio(pd.Series(b_arr[ix]))
            diffs[b] = float(sb - sa)
            hrp_beats[b] = 1.0 if sa >= sb else 0.0
        alpha = (1.0 - confidence_level) / 2.0
        rows.append(
            {
                "comparison": label,
                "sharpe_ref_point": float(sa_pt),
                "sharpe_adv_point": float(sb_pt),
                "sharpe_diff_point": diff_point,
                "sharpe_diff_ci_low": float(np.quantile(diffs, alpha)),
                "sharpe_diff_ci_high": float(np.quantile(diffs, 1.0 - alpha)),
                "mean_bootstrap_diff": float(np.mean(diffs)),
                "p_ref_sharpe_ge_adv": float(np.mean(hrp_beats)),
                "n_obs": float(n),
                "block_size": float(block_size),
            }
        )
    return pd.DataFrame(rows)
