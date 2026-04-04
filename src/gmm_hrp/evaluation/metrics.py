"""Performance metrics for backtests."""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS: int = 252


def annualized_return(returns: pd.Series) -> float:
    """Compute annualized return."""
    if returns.empty:
        return float("nan")
    total = float((1.0 + returns).prod())
    years = len(returns) / TRADING_DAYS
    if years <= 0.0:
        return float("nan")
    return total ** (1.0 / years) - 1.0


def annualized_volatility(returns: pd.Series) -> float:
    """Compute annualized volatility."""
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Compute annualized Sharpe ratio."""
    vol = annualized_volatility(returns)
    if vol == 0.0 or np.isnan(vol):
        return float("nan")
    return (annualized_return(returns) - risk_free) / vol


def max_drawdown(returns: pd.Series) -> float:
    """Compute maximum drawdown."""
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def calmar_ratio(returns: pd.Series) -> float:
    """Compute Calmar ratio."""
    mdd = abs(max_drawdown(returns))
    if mdd == 0.0 or np.isnan(mdd):
        return float("nan")
    return annualized_return(returns) / mdd


def conditional_sharpe_table(
    hrp_ret: pd.Series,
    gmm_ret: pd.Series,
    ew_ret: pd.Series,
    crisis_mask: pd.Series,
) -> pd.DataFrame:
    """Annualized Sharpe on crisis vs calm days (``crisis_mask`` = hysteresis active)."""
    df = pd.concat([hrp_ret, gmm_ret, ew_ret], axis=1).dropna()
    df.columns = ["HRP", "GMM-HRP", "1/N"]
    m = crisis_mask.reindex(df.index).fillna(False).astype(bool)
    rows: dict[str, dict[str, float]] = {}
    for label, mask in (("crisis (hysteresis)", m), ("calm", ~m)):
        sub = df.loc[mask]
        rows[label] = {
            "HRP": sharpe_ratio(sub["HRP"]),
            "GMM-HRP": sharpe_ratio(sub["GMM-HRP"]),
            "1/N": sharpe_ratio(sub["1/N"]),
            "n_days": float(len(sub)),
        }
    return pd.DataFrame(rows).T


def performance_table(series_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """Create comparative performance table.

    Args:
        series_dict: Mapping of strategy name to return series.

    Returns:
        Dataframe with common risk and return metrics.
    """
    rows: dict[str, dict[str, float]] = {}
    for name, series in series_dict.items():
        clean = series.dropna()
        rows[name] = {
            "Ann. Return": annualized_return(clean),
            "Ann. Volatility": annualized_volatility(clean),
            "Sharpe Ratio": sharpe_ratio(clean),
            "Max Drawdown": max_drawdown(clean),
            "Calmar Ratio": calmar_ratio(clean),
        }
    return pd.DataFrame(rows).T
