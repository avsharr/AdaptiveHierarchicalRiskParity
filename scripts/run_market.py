"""Run market-data experiment."""

from __future__ import annotations

import pandas as pd
import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from gmm_hrp.data.market import load_market_data
from gmm_hrp.evaluation.metrics import performance_table
from gmm_hrp.models.bayesian_gmm_detector import BayesianGMMRegimeDetector
from gmm_hrp.models.gmm_detector import GMMRegimeDetector
from gmm_hrp.models.gmm_hrp import GMMHRP
from gmm_hrp.visualization.plots import plot_gmm_clusters, plot_market_experiment


def run_market_backtest_table(
    returns: pd.DataFrame,
    seed: int = 42,
    adaptive_layers: bool = True,
) -> pd.DataFrame:
    """Run HRP / GMM-HRP / 1/N on pre-loaded returns and return the metrics table.

    Args:
        returns: Daily asset returns (e.g. from ``load_market_data``).
        seed: Random state for GMM.

    Returns:
        Performance table (same rows as ``run_market_experiment``).
    """
    model = GMMHRP(random_state=seed, adaptive_layers=adaptive_layers)
    hrp_ret, gmm_ret, ew_ret, _p_crisis = model.backtest(returns)
    return performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret, "1/N": ew_ret})


def run_market_experiment(
    save_figures: bool = True,
    seed: int = 42,
    adaptive_layers: bool = True,
) -> pd.DataFrame:
    """Run and evaluate market experiment."""
    returns = load_market_data()
    model = GMMHRP(random_state=seed, adaptive_layers=adaptive_layers)
    hrp_ret, gmm_ret, ew_ret, p_crisis = model.backtest(returns)
    table = performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret, "1/N": ew_ret})

    if save_figures:
        crisis_periods = [
            (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-15")),
            (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-10-31")),
        ]
        plot_market_experiment(
            hrp_ret,
            gmm_ret,
            p_crisis,
            crisis_periods,
            ew_ret=ew_ret,
            crisis_thr=model.crisis_enter_thr if adaptive_layers else model.crisis_thr,
        )
        if adaptive_layers:
            det_plot = BayesianGMMRegimeDetector(
                window=model.gmm_lookback,
                max_components=model.max_regimes,
                random_state=seed,
            )
        else:
            det_plot = GMMRegimeDetector(window=model.gmm_lookback, random_state=seed)
        det_plot.fit(returns)
        plot_gmm_clusters(returns, det_plot, save_path="figures/gmm_clusters_market.png")
    return table
