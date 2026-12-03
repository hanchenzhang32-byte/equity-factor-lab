"""Monthly panels and price-based factors.

Everything is indexed by month-end trading dates. A value at month end ``t``
uses only prices on or before ``t``; ``tests/test_lookahead.py`` checks this by
changing future prices and confirming nothing at ``t`` moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = ("mom_12_1", "str_1m", "lowvol", "ltr_36_13")
ACTIVE_WINDOW = 5  # trading days


class Panel:
    """Month-end views of a daily price table.

    ``price``  last price on or before each month end (carried forward, so a
               delisted stock keeps its last price and earns 0 afterwards)
    ``active`` traded in the last ``ACTIVE_WINDOW`` trading days
    ``fwd``    return from this month end to the next one
    """

    def __init__(self, daily: pd.DataFrame, month_ends: pd.DatetimeIndex):
        daily = daily.sort_index()
        self.daily = daily
        self.dates = month_ends
        self.price = daily.ffill().reindex(month_ends)
        traded = daily.notna().astype(float).rolling(ACTIVE_WINDOW, min_periods=1).max()
        self.active = traded.reindex(month_ends).fillna(0).astype(bool)
        self.fwd = self.price.shift(-1) / self.price - 1
        self._vol = None

    def ret(self, end_lag: int, start_lag: int) -> pd.DataFrame:
        """Return from month t-start_lag to t-end_lag (lags in months)."""
        return self.price.shift(end_lag) / self.price.shift(start_lag) - 1

    @property
    def vol252(self) -> pd.DataFrame:
        if self._vol is None:
            r = self.daily.pct_change(fill_method=None)
            self._vol = r.rolling(252, min_periods=200).std().reindex(self.dates)
        return self._vol


def raw_factors(panel: Panel) -> dict[str, pd.DataFrame]:
    return {
        "mom_12_1": panel.ret(1, 12),
        "str_1m": -panel.ret(0, 1),
        "lowvol": -panel.vol252,
        "ltr_36_13": -panel.ret(13, 36),
    }


def winsorize_zscore(row: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    x = row.dropna()
    if len(x) < 10:
        return pd.Series(np.nan, index=row.index)
    lo, hi = x.quantile(lower), x.quantile(upper)
    x = x.clip(lo, hi)
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.nan, index=row.index)
    return ((x - x.mean()) / sd).reindex(row.index)


def eligibility(panel: Panel, membership_fn, factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """True where a stock is an index member, recently traded, and every
    factor is defined. ``membership_fn(date) -> set of tickers``."""
    cols = panel.price.columns
    member = pd.DataFrame(
        [[c in membership_fn(d) for c in cols] for d in panel.dates], index=panel.dates, columns=cols
    )
    ok = member & panel.active & panel.price.notna()
    for f in factors.values():
        ok &= f.notna()
    return ok


def scores(factors: dict[str, pd.DataFrame], eligible: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Cross-sectional z-scores per factor, computed among eligible stocks."""
    out = {}
    for name, f in factors.items():
        masked = f.where(eligible)
        out[name] = masked.apply(winsorize_zscore, axis=1)
    return out


def composite(zs: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    if not names:
        raise ValueError("composite needs at least one factor")
    stacked = sum(zs[n] for n in names) / len(names)
    return stacked
