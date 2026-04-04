# GMM-HRP

Adaptive Hierarchical Risk Parity with Gaussian Mixture Model regime detection.

## Background: HRP vs GMM-HRP

Hierarchical Risk Parity (HRP) builds diversified portfolios by clustering assets and allocating risk recursively, avoiding direct inversion of noisy covariance matrices.

GMM-HRP extends HRP with an unsupervised regime detector (Gaussian Mixture Model). The detector estimates crisis probability from rolling market features. When crisis probability is high, the strategy shifts to a defensive covariance estimate and lowers portfolio exposure.

The default **institutional adaptive stack** (see `src/gmm_hrp/models/`) adds: variational Bayesian GMM (Dirichlet-process prior, ELBO), causal Kalman smoothing on crisis probability, Schmitt-trigger hysteresis, Ledoit–Wolf/OAS covariance shrinkage scaled by crisis intensity, lower-tail-dependence clustering, and CVaR-based recursive bisection (tail-risk parity proxy). Benchmark HRP remains vanilla López de Prado. Disable with `python main.py ... --legacy-hrp`.

**Risk scaling** from smoothed crisis probability is applied **only while hysteresis marks an active crisis**; in calm periods GMM-HRP weights match the benchmark construction at full scale. In crisis, covariance shrink intensity is floored (`crisis_cov_intensity_floor`) so defensive blending stays strong even when smoothed \(p\) has already declined—aiming for a clearer Max DD gap vs plain HRP. Hysteresis and Kalman defaults favour **earlier crisis entry** and **faster exit** to reduce lag. For an ablation without tail-dependence / CVaR in crisis (classic HRP on the shrunk covariance only), use `python main.py ... --minimal-crisis-hrp`.

Synthetic and market runs print **mean half-L1 turnover** per rebalance for GMM-HRP and a **conditional Sharpe** table (crisis vs calm days). On a single historical path, prefer **block bootstrap** (see `scripts/run_market.py`) over many random seeds for Sharpe inference.

**GMM inputs** include rolling cross-sectional volatility, mean return, mean correlation, **rolling EW drawdown** (`roll_dd`), and **EW synthetic price vs a long MA** (`px_vs_ma`, default 200-day) to separate volatile bull from volatile bear. The rolling feature window `gmm_lookback` defaults to 21 sessions; **`gmm_fit_history_bdays`** (default 378) limits training to the last N feature rows so old crises do not dominate the mixture. Bayesian GMM uses `max_iter`≈1000, `reg_covar`≈1e-4, and **multiple random restarts** (`n_init`). Optional **VIX** can be merged later by extending the loader and `_build_features`.

**`GMMHRP`** exposes `gmm_weight_blend`, `vol_calm_gate`, `gmm_max_iter` / `gmm_reg_covar` / `gmm_n_init`, and `gmm_trend_ma_window`.

The backtest refits the regime model on a **walk-forward** schedule (past data only, every `gmm_refit_freq_bdays` trading days by default ≈ three months). Results are reported alongside an **equal-weight (1/N)** benchmark.

## Project Structure

```text
AdaptiveHierarchicalRiskParity/   (repository root)
├── pyproject.toml
├── README.md
├── .gitignore
├── main.py
├── data/
├── figures/
├── notebooks/
│   └── exploration.ipynb
├── src/
│   └── gmm_hrp/
│       ├── __init__.py
│       ├── models/
│       ├── data/
│       ├── evaluation/
│       └── visualization/
└── scripts/
    ├── run_synthetic.py
    ├── run_market.py
    ├── run_all.py
    ├── run_synthetic_mc.py
    ├── run_synthetic_bootstrap.py
    ├── run_market_mc.py
    └── run_market_bootstrap.py
```

## Installation

```bash
cd /path/to/AdaptiveHierarchicalRiskParity
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

After moving the project on disk, run `pip install -e .` again from the repository root so the editable install points to the correct path.

## Usage

```bash
python main.py --experiment synthetic
python main.py --experiment market
python main.py --experiment all

# Monte Carlo summary over multiple seeds
python scripts/run_synthetic_mc.py --start-seed 1 --end-seed 50

# Bootstrap (e.g. 10_000 reps) for Sharpe differences on one synthetic path
python scripts/run_synthetic_bootstrap.py --n-bootstrap 10000 --confidence 0.95

# Same market history, many GMM seeds (variation from sklearn init only).
# Market data is downloaded once per invocation, not once per seed.
python scripts/run_market_mc.py --start-seed 1 --end-seed 50

# Bootstrap Sharpe differences on the real-data path (resample days / blocks)
python scripts/run_market_bootstrap.py --n-bootstrap 10000 --confidence 0.95 --block-size 5
```

You can disable saving figures with:

```bash
python main.py --experiment all --save-figures false

# Pre-institutional baseline (EM-GMM + diagonal shrink only)
python main.py --experiment market --legacy-hrp
```

## Results (Placeholder)

| Strategy | Sharpe Ratio | Max Drawdown | Calmar Ratio |
|---|---:|---:|---:|
| HRP | TBD | TBD | TBD |
| GMM-HRP | TBD | TBD | TBD |
| 1/N | TBD | TBD | TBD |

## References

1. López de Prado, M. (2016). Building Diversified Portfolios that Outperform Out of Sample.
2. Raffinot, T. (2017). Hierarchical Clustering Based Asset Allocation.
3. Jain, V., & Jain, P. (2019). Regime Detection and Dynamic Portfolio Allocation.
