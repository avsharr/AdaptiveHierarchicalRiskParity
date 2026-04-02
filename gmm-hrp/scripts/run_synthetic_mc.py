"""Run Monte Carlo synthetic experiment across multiple seeds."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from run_synthetic import run_synthetic_experiment


def run_synthetic_monte_carlo(
    start_seed: int = 1,
    end_seed: int = 50,
    save_csv: bool = True,
    output_path: str = "data/synthetic_mc_summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run synthetic experiment across a seed range and summarize results.

    Args:
        start_seed: First seed in inclusive range.
        end_seed: Last seed in inclusive range.
        save_csv: Whether to save summary table to CSV.
        output_path: Output CSV path for aggregate table.

    Returns:
        Tuple of (per_seed_results, aggregate_summary).
    """
    if end_seed < start_seed:
        raise ValueError("end_seed must be >= start_seed")

    rows: list[dict[str, float]] = []
    for seed in range(start_seed, end_seed + 1):
        table = run_synthetic_experiment(save_figures=False, seed=seed)
        rows.append(
            {
                "seed": float(seed),
                "hrp_ann_return": float(table.loc["HRP", "Ann. Return"]),
                "gmm_ann_return": float(table.loc["GMM-HRP", "Ann. Return"]),
                "hrp_sharpe": float(table.loc["HRP", "Sharpe Ratio"]),
                "gmm_sharpe": float(table.loc["GMM-HRP", "Sharpe Ratio"]),
                "hrp_max_dd": float(table.loc["HRP", "Max Drawdown"]),
                "gmm_max_dd": float(table.loc["GMM-HRP", "Max Drawdown"]),
                "hrp_calmar": float(table.loc["HRP", "Calmar Ratio"]),
                "gmm_calmar": float(table.loc["GMM-HRP", "Calmar Ratio"]),
            }
        )

    per_seed = pd.DataFrame(rows)
    summary = pd.DataFrame(
        {
            "metric": [
                "Ann. Return",
                "Sharpe Ratio",
                "Max Drawdown",
                "Calmar Ratio",
                "Sharpe Win Rate (GMM > HRP)",
            ],
            "HRP Mean": [
                per_seed["hrp_ann_return"].mean(),
                per_seed["hrp_sharpe"].mean(),
                per_seed["hrp_max_dd"].mean(),
                per_seed["hrp_calmar"].mean(),
                float("nan"),
            ],
            "HRP Std": [
                per_seed["hrp_ann_return"].std(),
                per_seed["hrp_sharpe"].std(),
                per_seed["hrp_max_dd"].std(),
                per_seed["hrp_calmar"].std(),
                float("nan"),
            ],
            "GMM-HRP Mean": [
                per_seed["gmm_ann_return"].mean(),
                per_seed["gmm_sharpe"].mean(),
                per_seed["gmm_max_dd"].mean(),
                per_seed["gmm_calmar"].mean(),
                (per_seed["gmm_sharpe"] > per_seed["hrp_sharpe"]).mean(),
            ],
            "GMM-HRP Std": [
                per_seed["gmm_ann_return"].std(),
                per_seed["gmm_sharpe"].std(),
                per_seed["gmm_max_dd"].std(),
                per_seed["gmm_calmar"].std(),
                float("nan"),
            ],
        }
    )

    if save_csv:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out, index=False)

    return per_seed, summary


if __name__ == "__main__":
    seeds_table, summary_table = run_synthetic_monte_carlo()
    print("\nPer-seed results (head):\n")
    print(seeds_table.head().round(4).to_string(index=False))
    print("\nAggregate summary:\n")
    print(summary_table.round(4).to_string(index=False))
