"""Bootstrap Sharpe comparison on one synthetic path (paired daily returns)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from gmm_hrp.data.synthetic import generate_synthetic_returns
from gmm_hrp.evaluation.bootstrap import bootstrap_paired_sharpe_difference
from gmm_hrp.evaluation.metrics import performance_table
from gmm_hrp.models.gmm_hrp import GMMHRP


def run_single_path_backtest(
    seed: int,
    shock_start_idx: int = 750,
    shock_end_idx: int = 850,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic returns, run backtest, return aligned returns and point table."""
    returns = generate_synthetic_returns(
        seed=seed,
        shock_start=shock_start_idx,
        shock_end=shock_end_idx,
    )
    model = GMMHRP(random_state=seed)
    hrp_ret, gmm_ret, ew_ret, _p_crisis, _crisis_mask = model.backtest(returns)
    aligned = pd.concat(
        [
            hrp_ret.rename("HRP"),
            gmm_ret.rename("GMM-HRP"),
            ew_ret.rename("1/N"),
        ],
        axis=1,
    ).dropna()
    table = performance_table(
        {"HRP": aligned["HRP"], "GMM-HRP": aligned["GMM-HRP"], "1/N": aligned["1/N"]}
    )
    return aligned, table


def bootstrap_comparison_table(
    aligned: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
    confidence_level: float,
    block_size: int,
) -> pd.DataFrame:
    """Pairwise bootstrap for Sharpe(B)-Sharpe(A) on aligned daily returns."""
    pairs = [
        ("HRP", "GMM-HRP", "Sharpe diff (GMM − HRP)"),
        ("1/N", "GMM-HRP", "Sharpe diff (GMM − 1/N)"),
        ("HRP", "1/N", "Sharpe diff (1/N − HRP)"),
    ]
    rows: list[dict[str, float | str]] = []
    for a, b, label in pairs:
        stats = bootstrap_paired_sharpe_difference(
            aligned[a],
            aligned[b],
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            confidence_level=confidence_level,
            block_size=block_size,
        )
        rows.append(
            {
                "comparison": label,
                "sharpe_a": stats["sharpe_a"],
                "sharpe_b": stats["sharpe_b"],
                "diff_point": stats["sharpe_diff_point"],
                "ci_low": stats["sharpe_diff_ci_low"],
                "ci_high": stats["sharpe_diff_ci_high"],
                "p_b_gt_a": stats["p_b_sharpe_gt_a"],
                "n_obs": stats["n_obs"],
            }
        )
    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bootstrap Sharpe on one synthetic backtest path.")
    p.add_argument("--seed", type=int, default=42, help="Synthetic RNG + GMM random_state.")
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--bootstrap-seed", type=int, default=42, help="RNG seed for resampling.")
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument(
        "--block-size",
        type=int,
        default=1,
        help="Circular block length; 1 = i.i.d. day resampling.",
    )
    p.add_argument(
        "--output",
        type=str,
        default="data/synthetic_bootstrap_sharpe.csv",
        help="Where to save bootstrap summary CSV.",
    )
    p.add_argument("--no-save", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    aligned, point_table = run_single_path_backtest(seed=args.seed)
    boot = bootstrap_comparison_table(
        aligned,
        n_bootstrap=args.n_bootstrap,
        random_state=args.bootstrap_seed,
        confidence_level=args.confidence,
        block_size=args.block_size,
    )
    print("\nPoint estimates (full sample)\n")
    print(point_table.round(4).to_string())
    print(f"\nBootstrap Sharpe differences (n={args.n_bootstrap}, block_size={args.block_size})\n")
    print(boot.round(4).to_string(index=False))
    if not args.no_save:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        boot.to_csv(out, index=False)
