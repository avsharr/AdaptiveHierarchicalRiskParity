"""Market data loader using yfinance."""

from __future__ import annotations

import warnings

import pandas as pd
import yfinance as yf


DEFAULT_TICKERS: list[str] = ["SPY", "EFA", "EEM", "AGG", "GLD", "TLT", "DBC", "VNQ"]


def load_market_data(
    start: str = "2007-01-01",
    end: str | None = None,
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Load market data and convert to daily returns.

    Uses one ``Ticker.history`` call per symbol. Batch ``yf.download`` is brittle with
    recent yfinance (empty / MultiIndex / failed-ticker bugs).

    Args:
        start: Start date in YYYY-MM-DD format.
        end: End date (exclusive for yfinance). If None, uses today's calendar date.
        tickers: Optional custom ticker list.

    Returns:
        Daily close-to-close returns (rows where all symbols have a valid close).
    """
    symbols = list(tickers if tickers is not None else DEFAULT_TICKERS)
    if end is None:
        end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    series_list: list[pd.Series] = []
    failed: list[str] = []

    for sym in symbols:
        try:
            hist = yf.Ticker(sym).history(start=start, end=end, auto_adjust=True)
        except Exception:
            failed.append(sym)
            continue
        if hist is None or hist.empty:
            failed.append(sym)
            continue
        close_col = "Close" if "Close" in hist.columns else hist.columns[0]
        s = hist[close_col].astype(float)
        s = s[~s.index.duplicated(keep="last")]
        s.name = sym
        series_list.append(s)

    if failed:
        warnings.warn(
            "yfinance: skipped %d ticker(s) with no data: %s. Using %d/%d symbols."
            % (len(failed), failed, len(series_list), len(symbols)),
            UserWarning,
            stacklevel=2,
        )

    if not series_list:
        raise ValueError(
            "No market data loaded. Check network, ticker symbols, and yfinance; retry later."
        )

    closes = pd.concat(series_list, axis=1).sort_index()
    closes = closes.dropna(how="any")
    returns = closes.pct_change().dropna(how="any")

    if len(returns) < 50:
        raise ValueError(
            "Only %d aligned return days after download (need at least 50). "
            "Partial failures or date range may be too short. Columns: %s"
            % (len(returns), list(returns.columns))
        )

    return returns
