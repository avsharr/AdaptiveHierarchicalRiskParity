"""Adaptive shrinkage of sample covariance toward structured targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, OAS


def _diag_target(cov: np.ndarray) -> np.ndarray:
    d = np.diag(np.diag(cov))
    return d


def dynamic_shrunk_covariance(
    returns: pd.DataFrame,
    crisis_intensity: float,
    *,
    method: str = "ledoit_wolf",
    crisis_shrink_boost: float = 0.85,
    min_intensity: float = 0.0,
    max_intensity: float = 1.0,
) -> pd.DataFrame:
    """Blend Ledoit–Wolf (or OAS) covariance with diagonal target; intensity rises with crisis.

    Let ρ₀ be the analytical shrinkage from Ledoit–Wolf or OAS. Effective intensity:
    ρ = clip(ρ₀ + crisis_intensity * crisis_shrink_boost * (1 - ρ₀), 0, 1).

    Σ = (1 - ρ) Σ_shrunk + ρ D, where D is diag(Σ_shrunk).

    Args:
        returns: In-sample returns (rows = time).
        crisis_intensity: Scalar in [0,1] (e.g. smoothed crisis probability).
        method: ``ledoit_wolf`` or ``oas``.
        crisis_shrink_boost: How aggressively crisis probability pushes toward diagonal structure.
        min_intensity / max_intensity: Clamp on ρ.

    Returns:
        Covariance as DataFrame aligned to ``returns.columns``.
    """
    cols = returns.columns
    x = returns.values.astype(float)
    n = x.shape[0]
    if n < 3:
        cov = np.cov(x, rowvar=False)
        return pd.DataFrame(cov, index=cols, columns=cols)

    ci = float(np.clip(crisis_intensity, 0.0, 1.0))
    if method == "oas":
        est = OAS().fit(x)
        cov_s = est.covariance_
        rho0 = float(est.shrinkage_)
    else:
        est = LedoitWolf().fit(x)
        cov_s = est.covariance_
        rho0 = float(est.shrinkage_)

    rho = rho0 + ci * crisis_shrink_boost * (1.0 - rho0)
    rho = float(np.clip(rho, min_intensity, max_intensity))
    d = _diag_target(cov_s)
    cov = (1.0 - rho) * cov_s + rho * d
    return pd.DataFrame(cov, index=cols, columns=cols)
