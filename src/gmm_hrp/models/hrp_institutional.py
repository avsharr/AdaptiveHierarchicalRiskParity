"""HRP extensions: tail-dependence clustering and CVaR-based recursive bisection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .distance_metrics import correlation_distance, lower_tail_dependence_matrix, tail_dependence_to_distance
from .hrp import HRP


def _empirical_cvar(returns_1d: np.ndarray, alpha: float) -> float:
    """Left-tail CVaR magnitude (expected shortfall below VaR); higher = riskier tail."""
    x = np.sort(returns_1d.astype(float))
    n = len(x)
    if n < 5:
        return float(np.std(x) + 1e-12)
    k = max(1, int(np.floor(alpha * n)))
    tail = x[:k]
    return float(max(-np.mean(tail), 1e-12))


@dataclass
class InstitutionalHRP:
    """Hierarchical clustering + recursive bisection with tail-aware design choices.

    Attributes:
        linkage_method: ``single``, ``complete``, etc.
        distance_metric: ``correlation`` (López de Prado) or ``tail_dependence``.
        bisection_risk: ``variance`` (classical HRP) or ``cvar`` (tail risk parity proxy).
        cvar_alpha: Tail level for empirical CVaR on cluster return proxies.
    """

    linkage_method: str = "single"
    distance_metric: str = "tail_dependence"
    bisection_risk: str = "cvar"
    cvar_alpha: float = 0.05

    @staticmethod
    def quasi_diagonalize(link: np.ndarray) -> list[int]:
        """Quasi-diagonal order from linkage (same recursion as baseline HRP)."""
        return HRP.quasi_diagonalize(link)

    def _distance_frame(self, returns: pd.DataFrame) -> pd.DataFrame:
        if self.distance_metric == "correlation":
            return correlation_distance(returns.corr())
        lam = lower_tail_dependence_matrix(returns, quantile=0.1)
        return tail_dependence_to_distance(lam)

    def _cluster_risk_scalar(
        self,
        hist: pd.DataFrame,
        cov: pd.DataFrame,
        cluster_items: list[str],
    ) -> float:
        if self.bisection_risk == "variance":
            return HRP._cluster_variance(cov, cluster_items)
        sub = hist[list(cluster_items)]
        w = np.ones(sub.shape[1]) / sub.shape[1]
        port = sub.values @ w
        return _empirical_cvar(port, self.cvar_alpha)

    def recursive_bisect(
        self,
        hist: pd.DataFrame,
        cov: pd.DataFrame,
        sort_ix: list[str],
    ) -> pd.Series:
        """Allocate weights; split factors use inverse tail risk / variance across child clusters."""
        weights = pd.Series(1.0, index=sort_ix, dtype=float)
        clusters: list[list[str]] = [sort_ix]
        while clusters:
            clusters = [
                cluster[i:j]
                for cluster in clusters
                for i, j in ((0, len(cluster) // 2), (len(cluster) // 2, len(cluster)))
                if len(cluster) > 1
            ]
            for i in range(0, len(clusters), 2):
                if i + 1 >= len(clusters):
                    continue
                c1 = clusters[i]
                c2 = clusters[i + 1]
                r1 = self._cluster_risk_scalar(hist, cov, c1)
                r2 = self._cluster_risk_scalar(hist, cov, c2)
                denom = r1 + r2
                if denom <= 1e-18:
                    alpha = 0.5
                else:
                    alpha = r2 / denom
                weights[c1] *= alpha
                weights[c2] *= 1.0 - alpha
        return weights / weights.sum()

    def fit(
        self,
        returns: pd.DataFrame,
        cov_override: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Estimate long-only HRP-style weights."""
        cov = returns.cov() if cov_override is None else cov_override
        dist = self._distance_frame(returns)
        condensed = squareform(dist.values, checks=False)
        link = linkage(condensed, method=self.linkage_method)
        sort_ix_idx = self.quasi_diagonalize(link)
        ordered_names = returns.columns[sort_ix_idx].tolist()
        return self.recursive_bisect(returns, cov, ordered_names)
