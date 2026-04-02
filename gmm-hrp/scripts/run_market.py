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
from gmm_hrp.models.gmm_detector import GMMRegimeDetector
from gmm_hrp.models.gmm_hrp import GMMHRP
from gmm_hrp.visualization.plots import plot_gmm_clusters, plot_market_experiment


def run_market_experiment(save_figures: bool = True, seed: int = 42) -> pd.DataFrame:
    """Run and evaluate market experiment."""
    returns = load_market_data()
    model = GMMHRP(random_state=seed)
    hrp_ret, gmm_ret, p_crisis = model.backtest(returns)
    table = performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret})

    if save_figures:
        crisis_periods = [
            (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-15")),
            (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-10-31")),
        ]
        plot_market_experiment(hrp_ret, gmm_ret, p_crisis, crisis_periods)
        detector = GMMRegimeDetector(window=model.gmm_lookback, random_state=seed)
        detector.fit(returns)
        plot_gmm_clusters(returns, detector, save_path="figures/gmm_clusters_market.png")
    return table
