"""CLI entrypoint for GMM-HRP experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scripts.run_all import run_all_experiments
from scripts.run_market import run_market_experiment
from scripts.run_synthetic import run_synthetic_experiment


def _str_to_bool(value: str) -> bool:
    """Parse boolean-like CLI values."""
    value_l = value.lower().strip()
    if value_l in {"1", "true", "yes", "y"}:
        return True
    if value_l in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run GMM-HRP portfolio experiments.")
    parser.add_argument(
        "--experiment",
        choices=["synthetic", "market", "all"],
        required=True,
        help="Which experiment to run.",
    )
    parser.add_argument(
        "--save-figures",
        type=_str_to_bool,
        default=True,
        help="Whether to save figures into figures/ directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used in synthetic generation and GMM initialization.",
    )
    parser.add_argument(
        "--legacy-hrp",
        action="store_true",
        help="Disable institutional adaptive layers (EM-GMM + diagonal shrink + vanilla HRP).",
    )
    parser.add_argument(
        "--minimal-crisis-hrp",
        action="store_true",
        help=(
            "Adaptive mode only: in hysteresis crisis use classic HRP on shrunk covariance "
            "(ablation — no tail-dependence / CVaR bisection)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Execute selected experiment from CLI."""
    args = parse_args()
    inst_crisis = not args.minimal_crisis_hrp
    if args.experiment == "synthetic":
        table = run_synthetic_experiment(
            save_figures=args.save_figures,
            seed=args.seed,
            adaptive_layers=not args.legacy_hrp,
            institutional_crisis=inst_crisis,
        )
        print("\nSynthetic Experiment\n")
        print(table.round(4).to_string())
    elif args.experiment == "market":
        table = run_market_experiment(
            save_figures=args.save_figures,
            seed=args.seed,
            adaptive_layers=not args.legacy_hrp,
            institutional_crisis=inst_crisis,
        )
        print("\nMarket Experiment\n")
        print(table.round(4).to_string())
    else:
        results = run_all_experiments(
            save_figures=args.save_figures,
            seed=args.seed,
            adaptive_layers=not args.legacy_hrp,
            institutional_crisis=inst_crisis,
        )
        for name, table in results.items():
            print(f"\n{name.title()} Experiment\n")
            print(table.round(4).to_string())


if __name__ == "__main__":
    main()
