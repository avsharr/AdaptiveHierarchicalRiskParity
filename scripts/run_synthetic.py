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
from gmm_hrp.models.bayesian_gmm_detector import BayesianGMMRegimeDetector
from gmm_hrp.models.gmm_detector import GMMRegimeDetector
from gmm_hrp.models.gmm_hrp import GMMHRP
from gmm_hrp.visualization.plots import plot_gmm_clusters, plot_synthetic_experiment


def run_synthetic_experiment(
    save_figures: bool = True,
    seed: int = 42,
    adaptive_layers: bool = True,
) -> pd.DataFrame:
    """Run and evaluate synthetic experiment."""
    shock_start_idx = 750
    shock_end_idx = 850
    returns = generate_synthetic_returns(
        seed=seed,
        shock_start=shock_start_idx,
        shock_end=shock_end_idx,
    )
    model = GMMHRP(random_state=seed, adaptive_layers=adaptive_layers)
    hrp_ret, gmm_ret, ew_ret, p_crisis = model.backtest(returns)
    table = performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret, "1/N": ew_ret})

    if save_figures:
        shock_start = returns.index[shock_start_idx]
        shock_end = returns.index[shock_end_idx]
        plot_synthetic_experiment(
            hrp_ret,
            gmm_ret,
            p_crisis,
            shock_start,
            shock_end,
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
        plot_gmm_clusters(returns, det_plot)
    return table
