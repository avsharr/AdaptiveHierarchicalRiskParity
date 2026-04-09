# GMM-HRP Methodology: End-to-End Specification

This document specifies the full modeling, data, hyperparameter, and backtest logic exactly as implemented in `src/gmm_hrp/`.

---

## 1. Objective

We compare three strategies on the same date grid and asset universe:

1. **HRP (benchmark)** — classical Hierarchical Risk Parity (Lopez de Prado): sample covariance, correlation distance, single linkage, recursive bisection by cluster variance.
2. **GMM-HRP (adaptive)** — same benchmark in calm regime; crisis regime uses stronger covariance shrinkage, optional institutional HRP (tail dependence + CVaR), exposure scaling, and blending with classical weights.
3. **1/N** — equal-weight portfolio.

Evaluation: annual return, annual volatility, Sharpe (252 days, rf=0), max drawdown, Calmar, plus bootstrap Sharpe difference, regime attribution, and turnover diagnostics.

---

## 2. Data

### 2.1 Market data (`load_market_data`)

- **Source:** Yahoo Finance via `yfinance`, one `Ticker.history` call per symbol.
- **Retries:** up to 3 attempts per ticker with 2-second sleep between attempts.
- **Core tickers:** if requested and missing after retries (`SPY`, `AGG`, `TLT`, `GLD`) => `RuntimeError`.
- **Default universe:** `SPY`, `EFA`, `EEM`, `AGG`, `GLD`, `TLT`, `DBC`, `VNQ`.
- **Default start:** `2007-01-01`.
- **Returns:** daily close-to-close returns from `auto_adjust=True` close prices.
- **Alignment:** keep only rows where all retained symbols are present.
- **Minimum sample:** at least 50 aligned return days.

### 2.2 Synthetic data (`generate_synthetic_returns`)

- Default: 8 assets, 1200 business days.
- Two correlation/volatility regimes (normal vs crisis).
- Shock window (`shock_start`, `shock_end`) can vary by seed (`synthetic_shock_window`).

---

## 3. GMM Features (rolling, causal)

Features are built from `returns`:

- `vol`: rolling mean of cross-sectional std.
- `mean_ret`: rolling mean of cross-sectional return.
- `mean_corr`: rolling mean of pairwise correlations.
- `roll_dd`: equal-weight portfolio drawdown vs rolling peak.
- `px_vs_ma`: equal-weight synthetic price vs long moving average.

After feature construction: `dropna()`.

---

## 4. Regime Model: Bayesian Gaussian Mixture

Class: `BayesianGMMRegimeDetector` (`sklearn.BayesianGaussianMixture`).

### 4.1 Core hyperparameters

- `max_regimes=6`, `covariance_type='full'`
- DP prior (`weight_concentration_prior_type='dirichlet_process'`)
- `gmm_max_iter=1000`, `tol=1e-4`, `gmm_reg_covar=1e-4`
- `gmm_n_init=10` restarts, best ELBO selected.

### 4.2 Training memory cap

`fit(..., max_train_rows=gmm_fit_history_bdays)` optionally limits training to last N feature rows (default 378), while features are still built causally from the full history.

### 4.3 Crisis-component mapping (current implementation)

After fit:

1. Features are standardized (`StandardScaler`) for mixture fitting.
2. Posterior responsibilities are computed for training rows.
3. A component is scored from **raw (unscaled) feature profiles**:
   - higher `vol`
   - higher `mean_corr`
   - deeper drawdown magnitude (`-roll_dd`)
4. Active components (`weight >= min_weight`) above median score are tagged crisis.
5. Fallback: highest-scoring active component if mask is empty.

Crisis probability at each timestamp is posterior mass on crisis-tagged components.

---

## 5. Legacy mode (`--legacy-hrp`)

Uses `GMMRegimeDetector` (`GaussianMixture`, 2 components) with a simpler threshold logic (`p_raw > crisis_thr`) and without adaptive hysteresis stack.

---

## 6. Walk-forward regime inference

### 6.1 Start index

Warm-up uses feature availability and `gmm_min_train_rows`.

### 6.2 Periodic refit

Refit every `gmm_refit_freq_bdays=63` business days.

### 6.3 Causal probability (no look-ahead)

For day `i`, raw crisis probability is computed from `returns.iloc[:i]` (information available up to `i-1`).

### 6.4 Kalman smoother on logit probability

`ScalarKalmanLogitSmoother`:

- State: random walk
- Process variance: `kalman_process_var=0.032`
- Observation variance: `kalman_obs_var=0.24`
- Output: `p_smooth = sigmoid(x_{t|t})`

Kalman state resets on hysteresis state transitions.

### 6.5 Hysteresis logic

Defaults:

- `crisis_enter_thr=0.82`
- `crisis_exit_thr=0.52`
- `min_crisis_duration=10` (consecutive days above enter threshold required)
- `min_calm_reentry_days=20` (cooldown after exit before re-entry can start)
- `min_crisis_segment_days=4` (post-filter removes shorter crisis runs)

### 6.6 Vol calm gate

When crisis is active, exit can be forced if short-horizon cross-sectional vol falls below
`vol_calm_max_ratio=0.82` of trailing-year typical vol (`vol_gate_short=21`, `vol_gate_long=252`).

---

## 7. Portfolio backtest

- Portfolio window: `window=126` (`returns.iloc[i-window:i]` only).
- Rebalance: every `rebal_freq=21` days.

### 7.1 HRP benchmark

Classical HRP with single linkage and recursive bisection by cluster variance.

### 7.2 GMM-HRP in calm

Weights equal classical HRP (`w_classic`), exposure scale = 1.

### 7.3 GMM-HRP in crisis

1. Crisis covariance intensity floor: `crisis_cov_intensity_floor=0.92`
2. Dynamic shrunk covariance (`ledoit_wolf` by default)
3. Crisis allocator:
   - default: `InstitutionalHRP` (`tail_dependence`, `cvar_alpha=0.05`)
   - fallback/ablation: classical HRP on shrunk covariance
4. Exposure scaling: `risk_scale_floor=0.52`
5. Blend with classical HRP: `gmm_weight_blend=0.2`
6. Turnover guard: `turnover_epsilon=0.015`

### 7.4 Daily return

Dot product of latest weights and daily returns.

---

## 8. Metrics (`evaluation/metrics.py`)

- Annual return, annual vol, Sharpe, max drawdown, Calmar
- Conditional Sharpe by hysteresis regime
- Regime attribution: crisis / calm / recovery
- Turnover: mean half-L1 at rebalances

---

## 9. Bootstrap (`evaluation/bootstrap.py`)

Circular block bootstrap (market default: block size 21) for Sharpe difference uncertainty.

---

## 10. Key default hyperparameters (`GMMHRP`)

- `window=126`, `gmm_lookback=21`, `gmm_fit_history_bdays=378`
- `gmm_trend_ma_window=200`, `gmm_refit_freq_bdays=63`, `gmm_min_train_rows=50`
- `max_regimes=6`, `gmm_max_iter=1000`, `gmm_reg_covar=1e-4`, `gmm_n_init=10`
- `kalman_process_var=0.032`, `kalman_obs_var=0.24`
- `crisis_enter_thr=0.82`, `crisis_exit_thr=0.52`
- `min_crisis_duration=10`, `min_calm_reentry_days=20`, `min_crisis_segment_days=4`
- `shrink_method='ledoit_wolf'`, `crisis_shrink_boost=1.05`
- `risk_scale_floor=0.52`, `crisis_cov_intensity_floor=0.92`
- `institutional_crisis=True`, `gmm_weight_blend=0.2`
- `vol_calm_gate=True`, `vol_gate_short=21`, `vol_gate_long=252`, `vol_calm_max_ratio=0.82`

---

## 11. Reproducibility commands

```bash
source .venv/bin/activate

python main.py --experiment all --seed 42 --save-figures true
python scripts/run_synthetic_mc.py --start-seed 1 --end-seed 50
python scripts/run_market_mc.py --start-seed 1 --end-seed 50
python scripts/run_market_bootstrap.py --block-size 21 --n-bootstrap 1000
```

Outputs: `figures/` and `data/`.

---

This file is intended to stay synchronized with implementation in `src/gmm_hrp/`.
