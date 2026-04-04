"""Run synthetic experiment."""

from __future__ import annotations

import pandas as pd
import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from gmm_hrp.data.synthetic import generate_synthetic_returns, synthetic_shock_window
from gmm_hrp.evaluation.metrics import conditional_sharpe_table, performance_table
from gmm_hrp.models.gmm_hrp import GMMHRP
from gmm_hrp.visualization.plots import plot_gmm_clusters, plot_synthetic_experiment


def run_synthetic_experiment(
    save_figures: bool = True,
    seed: int = 42,
    adaptive_layers: bool = True,
    institutional_crisis: bool = True,
    shock_start: int | None = None,
    shock_end: int | None = None,
) -> pd.DataFrame:
    """Run and evaluate synthetic experiment."""
    if shock_start is None or shock_end is None:
        shock_start_idx, shock_end_idx = synthetic_shock_window(seed)
    else:
        shock_start_idx, shock_end_idx = shock_start, shock_end
    returns = generate_synthetic_returns(
        seed=seed,
        shock_start=shock_start_idx,
        shock_end=shock_end_idx,
    )
    model = GMMHRP(
        random_state=seed,
        adaptive_layers=adaptive_layers,
        institutional_crisis=institutional_crisis,
    )
    hrp_ret, gmm_ret, ew_ret, p_crisis, crisis_mask = model.backtest(returns)
    table = performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret, "1/N": ew_ret})

    if adaptive_layers:
        diag = getattr(model, "_last_backtest_diagnostics", {})
        if diag:
            print(
                "\nGMM-HRP diagnostics: mean half-L1 turnover per rebalance = %.4f "
                "(%d rebalances)\n"
                % (
                    diag.get("gmm_mean_half_l1_turnover", float("nan")),
                    diag.get("gmm_n_rebalance_turnovers", 0),
                )
            )
        cond = conditional_sharpe_table(hrp_ret, gmm_ret, ew_ret, crisis_mask)
        print("\nConditional Sharpe (by hysteresis regime)\n")
        print(cond.round(4).to_string())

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
        det_plot = model._make_regime_detector()
        if model.gmm_fit_history_bdays is not None:
            det_plot.fit(returns, max_train_rows=model.gmm_fit_history_bdays)
        else:
            det_plot.fit(returns)
        plot_gmm_clusters(returns, det_plot)
    return table
