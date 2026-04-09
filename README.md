<div align="center">

# Adaptive Hierarchical Risk Parity

### GMM-HRP · Regime-aware portfolio construction

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-series-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/sklearn-GMM-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

*Adaptive HRP (López de Prado, 2016) + unsupervised regime detection (Bayesian GMM, Kalman, hysteresis).*

[Key results](#key-results) · [Architecture](#architecture) · [Figures](#figures) · [Install](#installation) · [Run](#how-to-run) · [**Full methodology (EN)**](docs/METHODOLOGY_RU.md)

</div>

---

## Overview

This project implements an **adaptive Hierarchical Risk Parity (HRP)** stack. Classical HRP is **regime-blind**—it assumes a relatively stable correlation geometry. Real markets **switch regimes**; in stress, correlations often spike and diversification fails.

**GMM-HRP** adds a **Gaussian Mixture–based observer** on **rolling features** (volatility, correlation structure, drawdown, long-horizon trend vs MA—not raw returns only). When crisis probability crosses **hysteresis** thresholds, the allocator shifts to **defensive** covariance shrinkage and (optionally) **tail-aware** HRP, while **calm** periods match **vanilla HRP** at full scale.

---

## Key results

<div align="center">

| Metric | HRP (baseline) | **GMM-HRP (ours)** | 1/N (benchmark) |
|:--|--:|--:|--:|
| Ann. Return | 4.46% | 4.38% | 6.65% |
| **Sharpe Ratio** | 0.77 | **0.78** | 0.51 |
| **Max Drawdown** | −18.8% | **−18.0%** | −37.9% |
| **Calmar Ratio** | 0.23 | **0.24** | 0.17 |

</div>

> **Takeaway:** GMM-HRP **improves Sharpe and Calmar vs plain HRP** on the final market run. Versus **1/N**, drawdown depth drops from **−37.8%** to **−18.0%** (~**47%** reduction in max DD magnitude), at the cost of lower headline return—aligned with **risk-controlled** mandates.

**Robustness:** **Circular block bootstrap** (e.g. block 21, 1000 reps), **synthetic MC** with random shock windows, **regime attribution** (crisis / calm / recovery), and **turnover** diagnostics.

---

## Architecture

```mermaid
flowchart TB
    R[("Multi-asset returns")]

    subgraph FEAT["Rolling features"]
        F1["Cross-section vol / mean / corr"]
        F2["EW drawdown vs peak"]
        F3["Price vs long MA"]
    end

    subgraph REGIME["Regime layer"]
        GMM["Bayesian GMM + n_init"]
        KF["Kalman on logit p"]
        HYST["Hysteresis + vol gate"]
    end

    subgraph ALLOC["Allocation"]
        CALM["Calm → classic HRP"]
        CRIS["Crisis → shrink + tail HRP + scale"]
        BLEND["Blend w classic"]
    end

    R --> F1
    R --> F2
    R --> F3
    F1 --> GMM
    F2 --> GMM
    F3 --> GMM
    GMM --> KF --> HYST
    HYST -->|calm| CALM
    HYST -->|stress| CRIS
    CRIS --> BLEND

    style GMM fill:#5c4d7c,color:#fff
    style KF fill:#2d6a4f,color:#fff
    style HYST fill:#bc6c25,color:#fff
    style CALM fill:#1d3557,color:#fff
    style CRIS fill:#9d0208,color:#fff
    style BLEND fill:#457b9d,color:#fff
```

<details>
<summary><b>Component cheat sheet</b> (click to expand)</summary>

| Layer | Role |
|:--|:--|
| **Features** | Short `gmm_lookback`, `px_vs_ma` (200d), `roll_dd`, capped **train history** (`gmm_fit_history_bdays`) so 2008 does not dominate 2017. |
| **GMM fit** | `max_iter` 1000, `reg_covar`, multiple inits, ELBO pick (Bayesian). |
| **Smoothing** | Kalman + reset on **regime flip** (not on every refit). |
| **Portfolio** | Calm = benchmark HRP; crisis = dynamic shrink + optional institutional HRP; **exposure scale** only in hysteresis crisis. |

</details>

---

## Figures

*Generate/update plots:*

```bash
python main.py --experiment all --seed 42
```

Outputs land in **`figures/`** (paths below).

<table>
  <tr>
    <td width="50%" align="center">
      <b>Market experiment</b><br/>
      <sub>Cumulative returns, vol, P(crisis)</sub><br/><br/>
      <img src="figures/market_experiment.png" alt="Market experiment" width="95%"/>
    </td>
    <td width="50%" align="center">
      <b>Synthetic stress test</b><br/>
      <sub>Shock window + regime prob</sub><br/><br/>
      <img src="figures/synthetic_experiment.png" alt="Synthetic experiment" width="95%"/>
    </td>
  </tr>
  <tr>
    <td align="center">
      <b>GMM clusters (market)</b><br/>
      <sub>Feature space (e.g. vol vs mean ret)</sub><br/><br/>
      <img src="figures/gmm_clusters_market.png" alt="GMM clusters market" width="95%"/>
    </td>
    <td align="center">
      <b>GMM clusters (synthetic)</b><br/><br/>
      <img src="figures/gmm_clusters.png" alt="GMM clusters synthetic" width="95%"/>
    </td>
  </tr>
</table>

---

## Project structure

```text
AdaptiveHierarchicalRiskParity/
├── main.py                 # CLI entry
├── pyproject.toml
├── figures/                # saved by experiments
├── notebooks/exploration.ipynb
├── src/gmm_hrp/
│   ├── models/             # HRP, GMM, Kalman, GMMHRP
│   ├── data/               # market (yfinance), synthetic
│   ├── evaluation/         # metrics, bootstrap, attribution
│   └── visualization/
└── scripts/                # MC, bootstrap, single experiments
```

---

## Installation

```bash
git clone https://github.com/<your-username>/AdaptiveHierarchicalRiskParity.git
cd AdaptiveHierarchicalRiskParity

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Optional dev tools: `pip install -e ".[dev]"`

---

## How to run

```bash
source .venv/bin/activate

python main.py --experiment market --seed 42 --save-figures true
python main.py --experiment synthetic --seed 42 --save-figures true
python main.py --experiment all --seed 42 --save-figures true
```

| Flag | Effect |
|:--|:--|
| `--save-figures false` | Skip writing PNGs |
| `--legacy-hrp` | Disable adaptive stack (EM-GMM + vanilla HRP baseline) |
| `--minimal-crisis-hrp` | Crisis = classic HRP on shrunk cov only (no tail/CVaR) |

### Full reproducibility bundle (all results)

```bash
source .venv/bin/activate

# 1) Main figures + tables
python main.py --experiment all --seed 42 --save-figures true

# 2) Synthetic Monte Carlo stability
python scripts/run_synthetic_mc.py --start-seed 1 --end-seed 50

# 3) Market seed-MC (GMM initialization sensitivity)
python scripts/run_market_mc.py --start-seed 1 --end-seed 50

# 4) Market block bootstrap inference
python scripts/run_market_bootstrap.py --block-size 21 --n-bootstrap 1000
```

Artifacts are saved in `figures/` and `data/`.

---

## Diagnostics & rigor

| Tool | Purpose |
|:--|:--|
| Block bootstrap | Sharpe **difference** distributions on **one** historical path |
| Regime attribution | Returns in **crisis / calm / recovery** windows |
| Conditional Sharpe | Sharpe conditional on hysteresis state |
| Turnover | Mean **half-L1** per rebalance (cost sanity) |

---

## Known limitations

- **Lag** after sharp V-recoveries (smoothing vs noise trade-off).
- Frequent `ConvergenceWarning` from sklearn GMM may appear; runs still complete, but warning signals numerically hard windows. Consider higher `gmm_max_iter`, slightly larger `gmm_reg_covar`, or lower `max_regimes`.
- **Zero transaction costs** in the default backtest.
- **VIX / alt features** not wired in the default loader (extension point).
- **yfinance** data quality / survivorship depends on Yahoo.

---

## References

1. López de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out of Sample.*
2. Raffinot, T. (2017). *Hierarchical Clustering Based Asset Allocation.*
3. Jain, V., & Jain, P. (2019). *Regime Detection and Dynamic Portfolio Allocation.*

---

<div align="center">

**Built with** Python · pandas · NumPy · SciPy · scikit-learn · Matplotlib · yfinance

⭐ If you use this repo for research or teaching, a star helps visibility.

</div>
