"""Plotting helpers for experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from gmm_hrp.models.bayesian_gmm_detector import BayesianGMMRegimeDetector
from gmm_hrp.models.gmm_detector import GMMRegimeDetector


def _save_or_show(fig: plt.Figure, output_path: Path | None) -> None:
    """Save figure to disk or display interactively."""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def _rolling_vol(series: pd.Series, window: int = 21) -> pd.Series:
    """Compute rolling annualized volatility."""
    return series.rolling(window).std() * np.sqrt(252)


def _drawdown(series: pd.Series) -> pd.Series:
    """Compute drawdown curve."""
    wealth = (1.0 + series).cumprod()
    peak = wealth.cummax()
    return wealth / peak - 1.0


def plot_synthetic_experiment(
    hrp_ret: pd.Series,
    gmm_ret: pd.Series,
    p_crisis: pd.Series,
    shock_start: pd.Timestamp,
    shock_end: pd.Timestamp,
    ew_ret: pd.Series | None = None,
    crisis_thr: float = 0.55,
    save_path: str | None = "figures/synthetic_experiment.png",
) -> None:
    """Plot cumulative returns, volatility, and regime probability."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    common_idx = hrp_ret.index.intersection(gmm_ret.index)
    if ew_ret is not None:
        common_idx = common_idx.intersection(ew_ret.index)
    h = hrp_ret.loc[common_idx]
    g = gmm_ret.loc[common_idx]

    axes[0].plot((1.0 + h).cumprod(), label="HRP")
    axes[0].plot((1.0 + g).cumprod(), label="GMM-HRP")
    if ew_ret is not None:
        axes[0].plot((1.0 + ew_ret.loc[common_idx]).cumprod(), label="1/N", linestyle="--", alpha=0.85)
    axes[0].axvspan(shock_start, shock_end, color="red", alpha=0.15, label="Shock Window")
    axes[0].set_title("Synthetic: Cumulative Returns")
    axes[0].legend()

    axes[1].plot(_rolling_vol(h), label="HRP vol")
    axes[1].plot(_rolling_vol(g), label="GMM-HRP vol")
    if ew_ret is not None:
        axes[1].plot(_rolling_vol(ew_ret.loc[common_idx]), label="1/N vol", linestyle="--", alpha=0.85)
    axes[1].axvspan(shock_start, shock_end, color="red", alpha=0.15)
    axes[1].set_title("Rolling Volatility (21d, annualized)")
    axes[1].legend()

    axes[2].plot(p_crisis, color="purple", label="P(Crisis)")
    axes[2].axhline(crisis_thr, color="black", linestyle="--", linewidth=1.0, label="Crisis Threshold")
    axes[2].axvspan(shock_start, shock_end, color="red", alpha=0.15)
    axes[2].set_title("Regime Probability")
    axes[2].legend()

    fig.tight_layout()
    _save_or_show(fig, Path(save_path) if save_path else None)


def plot_market_experiment(
    hrp_ret: pd.Series,
    gmm_ret: pd.Series,
    p_crisis: pd.Series,
    crisis_periods: list[tuple[pd.Timestamp, pd.Timestamp]],
    ew_ret: pd.Series | None = None,
    crisis_thr: float = 0.55,
    crisis_exit_thr: float | None = None,
    save_path: str | None = "figures/market_experiment.png",
) -> None:
    """Plot cumulative returns, drawdown, and regime probability for market data."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    common_idx = hrp_ret.index.intersection(gmm_ret.index)
    if ew_ret is not None:
        common_idx = common_idx.intersection(ew_ret.index)
    h = hrp_ret.loc[common_idx]
    g = gmm_ret.loc[common_idx]

    axes[0].plot((1.0 + h).cumprod(), label="HRP")
    axes[0].plot((1.0 + g).cumprod(), label="GMM-HRP")
    if ew_ret is not None:
        axes[0].plot((1.0 + ew_ret.loc[common_idx]).cumprod(), label="1/N", linestyle="--", alpha=0.85)
    for start, end in crisis_periods:
        axes[0].axvspan(start, end, color="red", alpha=0.12)
    axes[0].set_title("Market: Cumulative Returns")
    axes[0].legend()

    axes[1].plot(_drawdown(h), label="HRP DD")
    axes[1].plot(_drawdown(g), label="GMM-HRP DD")
    if ew_ret is not None:
        axes[1].plot(_drawdown(ew_ret.loc[common_idx]), label="1/N DD", linestyle="--", alpha=0.85)
    for start, end in crisis_periods:
        axes[1].axvspan(start, end, color="red", alpha=0.12)
    axes[1].set_title("Drawdown Curve")
    axes[1].legend()

    axes[2].plot(p_crisis, color="purple", label="P(Crisis) smoothed")
    axes[2].axhline(
        crisis_thr, color="darkred", linestyle="--", linewidth=1.2, label="Enter (hysteresis)"
    )
    if crisis_exit_thr is not None:
        axes[2].axhline(
            crisis_exit_thr,
            color="steelblue",
            linestyle=":",
            linewidth=1.2,
            label="Exit (hysteresis)",
        )
    for start, end in crisis_periods:
        axes[2].axvspan(start, end, color="red", alpha=0.12)
    axes[2].set_ylim(0.0, 1.02)
    axes[2].set_title("Regime Probability")
    axes[2].legend()

    fig.tight_layout()
    _save_or_show(fig, Path(save_path) if save_path else None)


def _plot_gmm_ellipses(ax: plt.Axes, means: np.ndarray, covariances: np.ndarray) -> None:
    """Draw covariance ellipses for each GMM component."""
    for mean, cov in zip(means, covariances):
        vals, vecs = np.linalg.eigh(cov[:2, :2])
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2.0 * np.sqrt(np.maximum(vals, 1e-12))
        ell = Ellipse(xy=mean[:2], width=width, height=height, angle=angle, fill=False, linewidth=2.0)
        ax.add_patch(ell)


def plot_gmm_clusters(
    returns: pd.DataFrame,
    gmm_detector: GMMRegimeDetector | BayesianGMMRegimeDetector,
    save_path: str | None = "figures/gmm_clusters.png",
) -> None:
    """Plot 2D GMM clustering in (rolling vol, rolling return) space."""
    features = gmm_detector._build_features(returns)
    labels = gmm_detector.model.predict(features.values)

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(
        features["vol"],
        features["mean_ret"],
        c=labels,
        cmap="viridis",
        s=20,
        alpha=0.7,
    )
    _plot_gmm_ellipses(ax, gmm_detector.model.means_, gmm_detector.model.covariances_)
    ax.set_xlabel("Rolling Volatility")
    ax.set_ylabel("Rolling Mean Return")
    ax.set_title("GMM Regime Clusters")
    fig.colorbar(sc, ax=ax, label="Regime")
    fig.tight_layout()
    _save_or_show(fig, Path(save_path) if save_path else None)
