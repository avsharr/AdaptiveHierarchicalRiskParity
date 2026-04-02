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
