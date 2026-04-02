"""Run synthetic experiment."""

from __future__ import annotations

import pandas as pd
import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from gmm_hrp.data.synthetic import generate_synthetic_returns
from gmm_hrp.evaluation.metrics import performance_table
from gmm_hrp.models.gmm_detector import GMMRegimeDetector
from gmm_hrp.models.gmm_hrp import GMMHRP
from gmm_hrp.visualization.plots import plot_gmm_clusters, plot_synthetic_experiment


def run_synthetic_experiment(save_figures: bool = True, seed: int = 42) -> pd.DataFrame:
    """Run and evaluate synthetic experiment."""
    shock_start_idx = 750
    shock_end_idx = 850
    returns = generate_synthetic_returns(
        seed=seed,
        shock_start=shock_start_idx,
        shock_end=shock_end_idx,
    )
    model = GMMHRP(random_state=seed)
    hrp_ret, gmm_ret, p_crisis = model.backtest(returns)
    table = performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret})

    if save_figures:
        shock_start = returns.index[shock_start_idx]
        shock_end = returns.index[shock_end_idx]
        plot_synthetic_experiment(hrp_ret, gmm_ret, p_crisis, shock_start, shock_end)
        detector = GMMRegimeDetector(window=model.gmm_lookback, random_state=seed)
        detector.fit(returns)
        plot_gmm_clusters(returns, detector)
    return table
