"""Run Monte Carlo synthetic experiment across multiple seeds."""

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

from gmm_hrp.data.synthetic import synthetic_shock_window

from scripts.run_synthetic import run_synthetic_experiment


def _row_from_table(table: pd.DataFrame, prefix: str, label: str) -> dict[str, float]:
    """Extract metric columns for one strategy row."""
    return {
        f"{prefix}_ann_return": float(table.loc[label, "Ann. Return"]),
        f"{prefix}_sharpe": float(table.loc[label, "Sharpe Ratio"]),
        f"{prefix}_max_dd": float(table.loc[label, "Max Drawdown"]),
        f"{prefix}_calmar": float(table.loc[label, "Calmar Ratio"]),
    }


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
        ss, se = synthetic_shock_window(seed)
        table = run_synthetic_experiment(
            save_figures=False,
            seed=seed,
            shock_start=ss,
            shock_end=se,
        )
        row: dict[str, float] = {
            "seed": float(seed),
            "shock_start": float(ss),
            "shock_end": float(se),
            "shock_length": float(se - ss + 1),
        }
        row.update(_row_from_table(table, "hrp", "HRP"))
        row.update(_row_from_table(table, "gmm", "GMM-HRP"))
        row.update(_row_from_table(table, "en", "1/N"))
        rows.append(row)

    per_seed = pd.DataFrame(rows)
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

    n_expected = end_seed - start_seed + 1
    if len(per_seed) != n_expected:
        raise RuntimeError(
            "per_seed row count %d != expected %d seeds" % (len(per_seed), n_expected)
        )
    if per_seed["shock_start"].nunique() <= 1 and n_expected > 1:
        raise RuntimeError("shock_start must vary across seeds for MC (got constant)")
    if per_seed["shock_length"].nunique() <= 1 and n_expected > 1:
        raise RuntimeError("shock_length must vary across seeds for MC (got constant)")
    for col in ("gmm_sharpe", "hrp_sharpe"):
        if col in per_seed.columns and per_seed[col].nunique() <= 1 and n_expected > 1:
            raise RuntimeError("per_seed column %r has no variation across seeds" % col)

    if save_csv:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out, index=False)
        per_seed_path = out.with_name(out.stem + "_per_seed" + out.suffix)
        per_seed.to_csv(per_seed_path, index=False)

    return per_seed, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monte Carlo over synthetic seeds.")
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--end-seed", type=int, default=50)
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic_mc_summary.csv",
        help="CSV path for aggregate summary (per-seed saved alongside).",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write CSV files.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    seeds_table, summary_table = run_synthetic_monte_carlo(
        start_seed=args.start_seed,
        end_seed=args.end_seed,
        save_csv=not args.no_save,
        output_path=args.output,
    )
    print(
        "\nShock window by seed: start in [%d, %d], length in [%d, %d] (min/max over seeds)\n"
        % (
            int(seeds_table["shock_start"].min()),
            int(seeds_table["shock_start"].max()),
            int(seeds_table["shock_length"].min()),
            int(seeds_table["shock_length"].max()),
        )
    )
    print("Per-seed rows: %d (expect %d)\n" % (len(seeds_table), args.end_seed - args.start_seed + 1))
    print("\nPer-seed results (head):\n")
    print(seeds_table.head().round(4).to_string(index=False))
    print("\nAggregate summary:\n")
    print(summary_table.round(4).to_string(index=False))
