"""Run all experiments."""

from __future__ import annotations

import pandas as pd
import sys
from pathlib import Path

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scripts.run_market import run_market_experiment
from scripts.run_synthetic import run_synthetic_experiment


def run_all_experiments(
    save_figures: bool = True,
    seed: int = 42,
    adaptive_layers: bool = True,
    institutional_crisis: bool = True,
) -> dict[str, pd.DataFrame]:
    """Run all configured experiments."""
    synthetic_table = run_synthetic_experiment(
        save_figures=save_figures,
        seed=seed,
        adaptive_layers=adaptive_layers,
        institutional_crisis=institutional_crisis,
    )
    market_table = run_market_experiment(
        save_figures=save_figures,
        seed=seed,
        adaptive_layers=adaptive_layers,
        institutional_crisis=institutional_crisis,
    )
    return {"synthetic": synthetic_table, "market": market_table}
