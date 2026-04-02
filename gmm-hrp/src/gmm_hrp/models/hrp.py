"""Hierarchical Risk Parity implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


@dataclass
class HRP:
    """Hierarchical Risk Parity optimizer.

    Attributes:
        method: Linkage method used by hierarchical clustering.
    """

    method: str = "single"

    @staticmethod
    def corr_to_dist(corr: pd.DataFrame) -> pd.DataFrame:
        """Convert correlation matrix into distance matrix.

        Args:
            corr: Correlation matrix.

        Returns:
            Distance matrix.
        """
        dist = np.sqrt((1.0 - corr.clip(-1.0, 1.0)) / 2.0)
        return pd.DataFrame(dist, index=corr.index, columns=corr.columns)

    @staticmethod
    def quasi_diagonalize(link: np.ndarray) -> list[int]:
        """Get quasi-diagonal ordering from linkage matrix.

        Args:
            link: Output of scipy.cluster.hierarchy.linkage.

        Returns:
            Ordered indices.
        """
        link = link.astype(int)
        n_items = link[-1, 3]
        sort_ix = [int(link[-1, 0]), int(link[-1, 1])]
        while any(i >= n_items for i in sort_ix):
            new_sort_ix: list[int] = []
            for i in sort_ix:
                if i < n_items:
                    new_sort_ix.append(i)
                else:
                    row = i - int(n_items)
                    new_sort_ix.extend([int(link[row, 0]), int(link[row, 1])])
            sort_ix = new_sort_ix
        return sort_ix

    @staticmethod
    def _cluster_variance(cov: pd.DataFrame, cluster_items: list[str]) -> float:
        """Compute inverse-variance portfolio variance for a cluster."""
        cov_slice = cov.loc[cluster_items, cluster_items]
        inv_diag = 1.0 / np.diag(cov_slice.values)
        ivp = inv_diag / inv_diag.sum()
        variance = float(ivp @ cov_slice.values @ ivp)
        return variance

    @classmethod
    def recursive_bisect(cls, cov: pd.DataFrame, sort_ix: list[str]) -> pd.Series:
        """Allocate weights with recursive bisection.

        Args:
            cov: Covariance matrix.
            sort_ix: Asset names in quasi-diagonal order.

        Returns:
            Portfolio weights.
        """
        weights = pd.Series(1.0, index=sort_ix, dtype=float)
        clusters = [sort_ix]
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
                var1 = cls._cluster_variance(cov, c1)
                var2 = cls._cluster_variance(cov, c2)
                alpha = 1.0 - (var1 / (var1 + var2))
                weights[c1] *= alpha
                weights[c2] *= 1.0 - alpha
        return weights / weights.sum()

    def fit(self, returns: pd.DataFrame, cov_override: pd.DataFrame | None = None) -> pd.Series:
        """Fit HRP and return portfolio weights.

        Args:
            returns: Asset return matrix.
            cov_override: Optional covariance matrix override.

        Returns:
            Asset weights.
        """
        cov = returns.cov() if cov_override is None else cov_override
        corr = returns.corr()
        dist = self.corr_to_dist(corr)
        condensed = squareform(dist.values, checks=False)
        link = linkage(condensed, method=self.method)
        sort_ix_idx = self.quasi_diagonalize(link)
        ordered_names = returns.columns[sort_ix_idx].tolist()
        return self.recursive_bisect(cov, ordered_names)
