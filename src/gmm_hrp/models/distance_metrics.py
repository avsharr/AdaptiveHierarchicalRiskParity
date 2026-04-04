"""Asset dissimilarity metrics for hierarchical clustering (systemic tail linkage)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def lower_tail_dependence_matrix(
    returns: pd.DataFrame,
    quantile: float = 0.1,
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Empirical lower-tail co-exceedance matrix.

    For each pair (i, j), λ̂_ij ≈ P(R_i ≤ q_i, R_j ≤ q_j) / P(R_j ≤ q_j),
    with marginal lower quantiles q. Symmetrize via (λ_ij + λ_ji) / 2.

    Args:
        returns: Asset returns, rows = time.
        quantile: Lower tail probability mass.
        eps: Numerical floor for denominators.

    Returns:
        Symmetric matrix in [0, 1] with ones on the diagonal.
    """
    z = returns.values.astype(float)
    n_obs, n_assets = z.shape
    if n_obs < 10:
        corr = returns.corr().values
        return pd.DataFrame(np.sqrt((1.0 - corr) / 2.0), index=returns.columns, columns=returns.columns)

    q = np.quantile(z, quantile, axis=0)
    below = z <= q[np.newaxis, :]
    lam = np.eye(n_assets, dtype=float)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            den_j = below[:, j].sum()
            den_i = below[:, i].sum()
            num = (below[:, i] & below[:, j]).sum()
            l_ij = num / max(den_j, eps)
            l_ji = num / max(den_i, eps)
            lam[i, j] = lam[j, i] = 0.5 * (l_ij + l_ji)
    return pd.DataFrame(lam, index=returns.columns, columns=returns.columns)


def tail_dependence_to_distance(tail_dep: pd.DataFrame) -> pd.DataFrame:
    """Map tail dependence [0,1] to a metric distance (higher = farther)."""
    m = tail_dep.values.astype(float)
    d = np.sqrt(np.clip(2.0 * (1.0 - m), 0.0, 2.0))
    return pd.DataFrame(d, index=tail_dep.index, columns=tail_dep.columns)


def correlation_distance(corr: pd.DataFrame) -> pd.DataFrame:
    """López de Prado correlation distance sqrt((1 - ρ)/2)."""
    c = corr.clip(-1.0, 1.0).values.astype(float)
    d = np.sqrt((1.0 - c) / 2.0)
    return pd.DataFrame(d, index=corr.index, columns=corr.columns)
