# GMM-HRP

Adaptive Hierarchical Risk Parity with Gaussian Mixture Model regime detection.

## Background: HRP vs GMM-HRP

Hierarchical Risk Parity (HRP) builds diversified portfolios by clustering assets and allocating risk recursively, avoiding direct inversion of noisy covariance matrices.

GMM-HRP extends HRP with an unsupervised regime detector (Gaussian Mixture Model). The detector estimates crisis probability from rolling market features. When crisis probability is high, the strategy shifts to a defensive covariance estimate and lowers portfolio exposure.

## Project Structure

```text
gmm-hrp/
├── pyproject.toml
├── README.md
├── .gitignore
├── data/
│   └── .gitkeep
├── figures/
│   └── .gitkeep
├── notebooks/
│   └── exploration.ipynb
├── src/
│   └── gmm_hrp/
│       ├── __init__.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── hrp.py
│       │   ├── gmm_detector.py
│       │   └── gmm_hrp.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── synthetic.py
│       │   └── market.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── metrics.py
│       └── visualization/
│           ├── __init__.py
│           └── plots.py
├── scripts/
│   ├── run_synthetic.py
│   ├── run_market.py
│   └── run_all.py
└── main.py
```

## Installation

```bash
pip install -e .
```

## Usage

```bash
python main.py --experiment synthetic
python main.py --experiment market
python main.py --experiment all

# Monte Carlo summary over multiple seeds
python scripts/run_synthetic_mc.py
```

You can disable saving figures with:

```bash
python main.py --experiment all --save-figures false
```

## Results (Placeholder)

| Strategy | Sharpe Ratio | Max Drawdown | Calmar Ratio |
|---|---:|---:|---:|
| HRP | TBD | TBD | TBD |
| GMM-HRP | TBD | TBD | TBD |

## References

1. López de Prado, M. (2016). Building Diversified Portfolios that Outperform Out of Sample.
2. Raffinot, T. (2017). Hierarchical Clustering Based Asset Allocation.
3. Jain, V., & Jain, P. (2019). Regime Detection and Dynamic Portfolio Allocation.
