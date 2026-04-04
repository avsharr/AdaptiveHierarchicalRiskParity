"""Regime-based performance attribution (crisis / calm / recovery)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _compound_return(r: pd.Series) -> float:
    s = r.dropna()
    if s.empty:
        return float("nan")
    return float((1.0 + s).prod() - 1.0)


def _recovery_day_mask(
    crisis_active: pd.Series,
    recovery_days: int,
) -> pd.Series:
    """First ``recovery_days`` trading days after each crisis→calm transition."""
    ca = crisis_active.reindex(crisis_active.index).fillna(False).astype(bool)
    idx = ca.index
    recovery = pd.Series(False, index=idx)
    prev = ca.shift(1, fill_value=False)
    exit_first_calm = (~ca) & prev
    for t in range(len(ca)):
        if bool(exit_first_calm.iloc[t]):
            for k in range(recovery_days):
                j = t + k
                if j < len(ca):
                    recovery.iloc[j] = True
    return recovery.astype(bool)


def regime_attribution_table(
    hrp_ret: pd.Series,
    gmm_ret: pd.Series,
    ew_ret: pd.Series,
    crisis_active: pd.Series,
    recovery_days: int = 30,
) -> pd.DataFrame:
    """Tabulate compounded returns in crisis, calm, and post-crisis recovery windows.

    Args:
        hrp_ret: Benchmark daily returns.
        gmm_ret: Adaptive strategy daily returns.
        ew_ret: Equal-weight daily returns.
        crisis_active: Boolean series aligned to return index (True = hysteresis crisis).
        recovery_days: Trading days after crisis exit to label as recovery.

    Returns:
        DataFrame rows = regimes, columns = strategies.
    """
    df = pd.concat([hrp_ret, gmm_ret, ew_ret], axis=1).dropna()
    df.columns = ["HRP", "GMM-HRP", "1/N"]
    ca = crisis_active.reindex(df.index).fillna(False).astype(bool)
    rec = _recovery_day_mask(ca, recovery_days).reindex(df.index).fillna(False)

    calm = ~ca & ~rec

    rows: dict[str, dict[str, float | str]] = {}

    def add_row(label: str, mask: pd.Series) -> None:
        m = mask.reindex(df.index).fillna(False)
        rows[label] = {
            "HRP": _compound_return(df.loc[m, "HRP"]),
            "GMM-HRP": _compound_return(df.loc[m, "GMM-HRP"]),
            "1/N": _compound_return(df.loc[m, "1/N"]),
            "n_days": int(m.sum()),
        }

    add_row("crisis (hysteresis active)", ca)
    add_row("calm (excl. recovery)", calm)
    add_row(f"recovery ({recovery_days}d after exit)", rec)

    out = pd.DataFrame(rows).T
    out.attrs["crisis_intervals"] = _crisis_intervals_str(ca)
    return out


def _crisis_intervals_str(ca: pd.Series) -> str:
    """Human-readable list of crisis [start, end] periods."""
    if ca.empty or not ca.any():
        return "(none)"
    s = ca.astype(bool)
    edges = s.ne(s.shift(fill_value=False))
    grp = edges.cumsum()
    parts: list[str] = []
    for _, block in s.groupby(grp):
        if not block.iloc[0]:
            continue
        if not block.any():
            continue
        parts.append(f"[{block.index[0].date()} .. {block.index[-1].date()}]")
    return "; ".join(parts) if parts else "(none)"


def summarize_crisis_periods(ca: pd.Series) -> pd.DataFrame:
    """One row per contiguous crisis segment with start/end dates."""
    if ca.empty or not ca.any():
        return pd.DataFrame(columns=["start", "end", "n_days"])
    s = ca.astype(bool)
    edges = s.ne(s.shift(fill_value=False))
    grp = edges.cumsum()
    records: list[dict[str, object]] = []
    for _, block in s.groupby(grp):
        if not block.any():
            continue
        records.append(
            {
                "start": block.index[0],
                "end": block.index[-1],
                "n_days": int(block.sum()),
            }
        )
    return pd.DataFrame(records)
