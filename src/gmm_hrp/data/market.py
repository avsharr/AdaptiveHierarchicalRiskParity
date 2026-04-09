"""Market data loader using yfinance."""

from __future__ import annotations

import time
import warnings

import pandas as pd
import yfinance as yf

# If any of these appear in the requested ``tickers`` list, they must load successfully.
CORE_TICKERS: frozenset[str] = frozenset({"SPY", "AGG", "TLT", "GLD"})

_DEFAULT_DOWNLOAD_ATTEMPTS: int = 3
_RETRY_SLEEP_SEC: float = 2.0


DEFAULT_TICKERS: list[str] = [
    "SPY",
    "EFA",
    "EEM",
    "AGG",
    "GLD",
    "TLT",
    "DBC",
    "VNQ",
]


def load_market_data(
    start: str = "2007-01-01",
    end: str | None = None,
    tickers: list[str] | None = None,
    *,
    drop_symbols_missing_at_start: bool = False,
) -> pd.DataFrame:
    """Load market data and convert to daily returns.

    Uses one ``Ticker.history`` call per symbol. Batch ``yf.download`` is brittle with
    recent yfinance (empty / MultiIndex / failed-ticker bugs).

    Args:
        start: Start date in YYYY-MM-DD format (default ``2007-01-01``).
        end: End date (exclusive for yfinance). If None, uses today's calendar date.
        tickers: Ticker list; default is ``DEFAULT_TICKERS`` (eight liquid ETFs).
        drop_symbols_missing_at_start: If True, remove any symbol whose first price date is
            **strictly after** ``start`` before aligning. This preserves a long history from
            ``start`` for the remaining names (drops late-listed tickers). If False,
            all downloaded series are kept and ``dropna(how="any")`` defines the common grid
            (often dominated by the latest-listed ETF).

    Returns:
        Daily close-to-close returns (rows where all retained symbols have a valid close).

    Raises:
        RuntimeError: If any requested symbol in ``CORE_TICKERS`` fails to load after retries.
    """
    symbols = list(tickers if tickers is not None else DEFAULT_TICKERS)
    if end is None:
        end = pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    start_ts = pd.Timestamp(start)

    series_list: list[pd.Series] = []
    failed: list[str] = []

    for sym in symbols:
        hist: pd.DataFrame | None = None
        for attempt in range(_DEFAULT_DOWNLOAD_ATTEMPTS):
            try:
                hist = yf.Ticker(sym).history(
                    start=start, end=end, auto_adjust=True
                )
            except Exception:
                hist = None
            if hist is not None and not hist.empty:
                break
            if attempt < _DEFAULT_DOWNLOAD_ATTEMPTS - 1:
                time.sleep(_RETRY_SLEEP_SEC)

        if hist is None or hist.empty:
            failed.append(sym)
            continue
        close_col = "Close" if "Close" in hist.columns else hist.columns[0]
        s = hist[close_col].astype(float)
        s = s[~s.index.duplicated(keep="last")]
        s.name = sym
        series_list.append(s)

    successful = {str(s.name) for s in series_list}
    core_requested = [c for c in symbols if c in CORE_TICKERS]
    missing_core = [c for c in core_requested if c not in successful]
    if missing_core:
        raise RuntimeError(
            "Market data load failed: required core ticker(s) missing after %d attempts "
            "each (%ds pause between retries): %s. Check network and Yahoo Finance."
            % (
                _DEFAULT_DOWNLOAD_ATTEMPTS,
                int(_RETRY_SLEEP_SEC),
                missing_core,
            )
        )

    failed_non_core = [f for f in failed if f not in CORE_TICKERS]
    if failed_non_core:
        warnings.warn(
            "yfinance: skipped %d non-core ticker(s) with no data: %s. Using %d/%d symbols."
            % (len(failed_non_core), failed_non_core, len(series_list), len(symbols)),
            UserWarning,
            stacklevel=2,
        )

    if not series_list:
        raise ValueError(
            "No market data loaded. Check network, ticker symbols, and yfinance; retry later."
        )

    if drop_symbols_missing_at_start:
        late: list[str] = []
        kept: list[pd.Series] = []
        for s in series_list:
            valid = s.dropna()
            if valid.empty:
                late.append(str(s.name))
                continue
            first = valid.index.min()
            if first > start_ts:
                late.append(str(s.name))
                continue
            kept.append(s)
        if late:
            warnings.warn(
                "Dropped %d symbol(s) with first data after start=%s: %s"
                % (len(late), start, late),
                UserWarning,
                stacklevel=2,
            )
        series_list = kept
        if not series_list:
            raise ValueError(
                "No symbols left after drop_symbols_missing_at_start; relax start or tickers."
            )

    closes = pd.concat(series_list, axis=1).sort_index()
    closes = closes.dropna(how="any")
    returns = closes.pct_change().dropna(how="any")

    if len(returns) < 50:
        raise ValueError(
            "Only %d aligned return days after download (need at least 50). "
            "Partial failures, short listings, or date range too short. Columns: %s. "
            "Try a later start date, fewer tickers, or drop_symbols_missing_at_start=True."
            % (len(returns), list(returns.columns))
        )

    return returns
