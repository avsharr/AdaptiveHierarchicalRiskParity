"""Monte Carlo over random seeds on fixed market returns (GMM stochasticity)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
for p in (str(SRC_PATH), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from gmm_hrp.data.market import load_market_data

from scripts.run_market import run_market_backtest_table


def _row_from_table(table: pd.DataFrame, prefix: str, label: str) -> dict[str, float]:
    """Extract metric columns for one strategy row."""
    return {
        f"{prefix}_ann_return": float(table.loc[label, "Ann. Return"]),
        f"{prefix}_sharpe": float(table.loc[label, "Sharpe Ratio"]),
        f"{prefix}_max_dd": float(table.loc[label, "Max Drawdown"]),
        f"{prefix}_calmar": float(table.loc[label, "Calmar Ratio"]),
    }


def run_market_monte_carlo(
    start_seed: int = 1,
    end_seed: int = 50,
    save_csv: bool = True,
    output_path: str = "data/market_mc_summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat market backtest with different ``random_state`` (same price history).

    Historical returns are identical across seeds; variation comes from GMM
    initialization / ``n_init`` sampling inside ``GaussianMixture``.

    Args:
        start_seed: First seed (inclusive).
        end_seed: Last seed (inclusive).
        save_csv: Write summary and per-seed CSV under ``data/``.
        output_path: Base path for summary CSV.

    Returns:
        ``(per_seed_metrics, aggregate_summary)``.
    """
    if end_seed < start_seed:
        raise ValueError("end_seed must be >= start_seed")

    print(
        "Loading market data once (yfinance) — this is the slow network step…",
        flush=True,
    )
    returns = load_market_data()
    print(
        f"Loaded {len(returns)} days × {returns.shape[1]} assets. "
        f"Running backtests for seeds {start_seed}…{end_seed} (no more downloads).",
        flush=True,
    )

    rows: list[dict[str, float]] = []
    n_seeds = end_seed - start_seed + 1
    for k, seed in enumerate(range(start_seed, end_seed + 1)):
        table = run_market_backtest_table(returns, seed=seed)
        if (k + 1) % 5 == 0 or k == 0:
            print(f"  seed {seed} ({k + 1}/{n_seeds}) …", flush=True)
        row: dict[str, float] = {"seed": float(seed)}
        row.update(_row_from_table(table, "hrp", "HRP"))
        row.update(_row_from_table(table, "gmm", "GMM-HRP"))
        row.update(_row_from_table(table, "en", "1/N"))
        rows.append(row)

    per_seed = pd.DataFrame(rows)
    if per_seed["gmm_sharpe"].std() < 1e-9 and n_seeds > 1:
        print(
            "\nWarning: GMM-HRP Sharpe is identical across seeds on this fixed path; "
            "use scripts/run_market.py (block bootstrap) for inference, not seed MC.\n",
            flush=True,
        )
    summary_rows: list[dict[str, float | str]] = []

    def add_metric_block(col_hrp: str, col_gmm: str, col_en: str, label: str) -> None:
        summary_rows.append(
            {
                "metric": label,
                "HRP Mean": float(per_seed[col_hrp].mean()),
                "HRP Std": float(per_seed[col_hrp].std()),
                "GMM-HRP Mean": float(per_seed[col_gmm].mean()),
                "GMM-HRP Std": float(per_seed[col_gmm].std()),
                "1/N Mean": float(per_seed[col_en].mean()),
                "1/N Std": float(per_seed[col_en].std()),
                "WinRate": float("nan"),
            }
        )

    add_metric_block("hrp_ann_return", "gmm_ann_return", "en_ann_return", "Ann. Return")
    add_metric_block("hrp_sharpe", "gmm_sharpe", "en_sharpe", "Sharpe Ratio")
    add_metric_block("hrp_max_dd", "gmm_max_dd", "en_max_dd", "Max Drawdown")
    add_metric_block("hrp_calmar", "gmm_calmar", "en_calmar", "Calmar Ratio")

    summary_rows.append(
        {
            "metric": "Sharpe Win Rate (GMM > HRP)",
            "HRP Mean": float("nan"),
            "HRP Std": float("nan"),
            "GMM-HRP Mean": float("nan"),
            "GMM-HRP Std": float("nan"),
            "1/N Mean": float("nan"),
            "1/N Std": float("nan"),
            "WinRate": float((per_seed["gmm_sharpe"] > per_seed["hrp_sharpe"]).mean()),
        }
    )
    summary_rows.append(
        {
            "metric": "Sharpe Win Rate (GMM > 1/N)",
            "HRP Mean": float("nan"),
            "HRP Std": float("nan"),
            "GMM-HRP Mean": float("nan"),
            "GMM-HRP Std": float("nan"),
            "1/N Mean": float("nan"),
            "1/N Std": float("nan"),
            "WinRate": float((per_seed["gmm_sharpe"] > per_seed["en_sharpe"]).mean()),
        }
    )
    summary_rows.append(
        {
            "metric": "Sharpe Win Rate (1/N > HRP)",
            "HRP Mean": float("nan"),
            "HRP Std": float("nan"),
            "GMM-HRP Mean": float("nan"),
            "GMM-HRP Std": float("nan"),
            "1/N Mean": float("nan"),
            "1/N Std": float("nan"),
            "WinRate": float((per_seed["en_sharpe"] > per_seed["hrp_sharpe"]).mean()),
        }
    )

    summary = pd.DataFrame(summary_rows)

    if save_csv:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out, index=False)
        per_seed_path = out.with_name(out.stem + "_per_seed" + out.suffix)
        per_seed.to_csv(per_seed_path, index=False)

    return per_seed, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Many seeds on the same market history (GMM randomness only)."
    )
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--end-seed", type=int, default=50)
    parser.add_argument(
        "--output",
        type=str,
        default="data/market_mc_summary.csv",
        help="CSV path for aggregate summary (per-seed saved alongside).",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write CSV files.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    seeds_table, summary_table = run_market_monte_carlo(
        start_seed=args.start_seed,
        end_seed=args.end_seed,
        save_csv=not args.no_save,
        output_path=args.output,
    )
    print("\nPer-seed results (head):\n")
    print(seeds_table.head().round(4).to_string(index=False))
    print("\nAggregate summary:\n")
    print(summary_table.round(4).to_string(index=False))
