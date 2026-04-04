"""Shared rolling features for regime detectors (GMM inputs)."""

from __future__ import annotations

import pandas as pd


def rolling_portfolio_drawdown(returns: pd.DataFrame, window: int) -> pd.Series:
    """Equal-weight portfolio wealth relative to trailing ``window`` peak; values <= 0."""
    ew = returns.mean(axis=1)
    wealth = (1.0 + ew).cumprod()
    roll_peak = wealth.rolling(window, min_periods=window).max()
    return wealth / roll_peak - 1.0


def ew_price_vs_long_ma(returns: pd.DataFrame, ma_window: int = 200) -> pd.Series:
    """Synthetic EW price vs trailing MA: (price/MA - 1). Positive ≈ bull trend above MA."""
    ew = returns.mean(axis=1)
    px = (1.0 + ew).cumprod()
    min_p = max(20, ma_window // 10)
    ma = px.rolling(ma_window, min_periods=min_p).mean()
    return px / ma - 1.0
