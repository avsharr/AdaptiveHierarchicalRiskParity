"""Run market-data experiment."""

from __future__ import annotations

import pandas as pd
import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from gmm_hrp.data.market import load_market_data
from gmm_hrp.evaluation.attribution import regime_attribution_table, summarize_crisis_periods
from gmm_hrp.evaluation.bootstrap import bootstrap_sharpe_comparison_multi
from gmm_hrp.evaluation.metrics import conditional_sharpe_table, performance_table
from gmm_hrp.models.gmm_hrp import GMMHRP
from gmm_hrp.visualization.plots import plot_gmm_clusters, plot_market_experiment


def run_market_backtest_table(
    returns: pd.DataFrame,
    seed: int = 42,
    adaptive_layers: bool = True,
    institutional_crisis: bool = True,
) -> pd.DataFrame:
    """Run HRP / GMM-HRP / 1/N on pre-loaded returns and return the metrics table.

    Args:
        returns: Daily asset returns (e.g. from ``load_market_data``).
        seed: Random state for GMM.

    Returns:
        Performance table (same rows as ``run_market_experiment``).
    """
    model = GMMHRP(
        random_state=seed,
        adaptive_layers=adaptive_layers,
        institutional_crisis=institutional_crisis,
    )
    hrp_ret, gmm_ret, ew_ret, _p_crisis, _crisis_mask = model.backtest(returns)
    return performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret, "1/N": ew_ret})


def run_market_experiment(
    save_figures: bool = True,
    seed: int = 42,
    adaptive_layers: bool = True,
    institutional_crisis: bool = True,
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
    bootstrap_block_size: int = 21,
    bootstrap_confidence: float = 0.95,
) -> pd.DataFrame:
    """Run and evaluate market experiment."""
    returns = load_market_data()
    model = GMMHRP(
        random_state=seed,
        adaptive_layers=adaptive_layers,
        institutional_crisis=institutional_crisis,
    )
    hrp_ret, gmm_ret, ew_ret, p_crisis, crisis_mask = model.backtest(returns)
    table = performance_table({"HRP": hrp_ret, "GMM-HRP": gmm_ret, "1/N": ew_ret})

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
    cond_sharpe = conditional_sharpe_table(hrp_ret, gmm_ret, ew_ret, crisis_mask)
    print("\nConditional Sharpe (by hysteresis regime)\n")
    print(cond_sharpe.round(4).to_string())

    aligned = pd.concat(
        [
            hrp_ret.rename("HRP"),
            gmm_ret.rename("GMM-HRP"),
            ew_ret.rename("1/N"),
        ],
        axis=1,
    ).dropna()
    _min_bootstrap_rows = 5
    if len(aligned) < _min_bootstrap_rows:
        print(
            "\nWarning: only %d overlapping strategy return days; skipping block bootstrap "
            "(need >= %d). Usually caused by failed Yahoo downloads — check messages above.\n"
            % (len(aligned), _min_bootstrap_rows)
        )
    else:
        boot_table = bootstrap_sharpe_comparison_multi(
            aligned,
            n_bootstrap=n_bootstrap,
            random_state=bootstrap_seed,
            confidence_level=bootstrap_confidence,
            block_size=bootstrap_block_size,
        )
        print(
            "\nBlock bootstrap Sharpe (circular, block_size=%d, n=%d)\n"
            % (bootstrap_block_size, n_bootstrap)
        )
        print(boot_table.round(4).to_string(index=False))

    attr_table = regime_attribution_table(
        hrp_ret,
        gmm_ret,
        ew_ret,
        crisis_mask,
    )
    crisis_segments = summarize_crisis_periods(crisis_mask)

    print("\nRegime attribution (compounded returns)\n")
    print(attr_table.round(4).to_string())
    print("\nCrisis intervals (hysteresis): %s\n" % attr_table.attrs.get("crisis_intervals", ""))
    if not crisis_segments.empty:
        print("Crisis segments:\n")
        print(crisis_segments.to_string(index=False))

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
            crisis_exit_thr=model.crisis_exit_thr if adaptive_layers else None,
        )
        det_plot = model._make_regime_detector()
        if model.gmm_fit_history_bdays is not None:
            det_plot.fit(returns, max_train_rows=model.gmm_fit_history_bdays)
        else:
            det_plot.fit(returns)
        plot_gmm_clusters(returns, det_plot, save_path="figures/gmm_clusters_market.png")
    return table
