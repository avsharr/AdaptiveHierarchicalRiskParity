"""Market data loader using yfinance."""

from __future__ import annotations

import pandas as pd
import yfinance as yf


DEFAULT_TICKERS: list[str] = ["XLK", "XLV", "XLF", "XLE", "XLI", "GLD", "TLT", "VNQ"]


def load_market_data(
    start: str = "2018-01-01",
    end: str = "2025-12-31",
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Load market data and convert to daily returns.

    Args:
        start: Start date in YYYY-MM-DD format.
        end: End date in YYYY-MM-DD format.
        tickers: Optional custom ticker list.

    Returns:
        Daily close-to-close returns.
    """
    symbols = tickers if tickers is not None else DEFAULT_TICKERS
    data = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False)
    closes = data["Close"] if "Close" in data else data
    returns = closes.pct_change().dropna(how="any")
    returns = returns.loc[:, symbols]
    return returns
