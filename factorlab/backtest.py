"""Monthly rebalancing backtest.

At each month end ``t`` the portfolio is set from scores known at ``t`` and
held until ``t+1``, earning ``fwd`` (the return from t to t+1). Weights drift
with returns during the month; turnover at the next rebalance is measured
against the drifted weights, and costs are charged on that turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.DataFrame  # columns: gross, cost, net, turnover, holdings
    weights: pd.DataFrame  # target weights at each formation date

    @property
    def net(self) -> pd.Series:
        return self.returns["net"]


def quantile_buckets(score_row: pd.Series, q: int) -> pd.Series:
    """1 (lowest score) .. q (highest), by rank; ties broken by position."""
    s = score_row.dropna()
    if len(s) < q:
        return pd.Series(dtype=float)
    ranks = s.rank(method="first")
    return pd.Series(np.ceil(ranks * q / len(s)).astype(int), index=s.index)


def top_quantile_weights(scores: pd.DataFrame, q: int = 5, bucket: int | None = None) -> pd.DataFrame:
    """Equal weights on one quantile bucket (default: the top one) each month."""
    bucket = q if bucket is None else bucket
    rows = []
    for d, row in scores.iterrows():
        b = quantile_buckets(row, q)
        names = b.index[b == bucket]
        w = pd.Series(1.0 / len(names), index=names) if len(names) else pd.Series(dtype=float)
        rows.append(w.rename(d))
    return pd.DataFrame(rows).reindex(columns=scores.columns).fillna(0.0)


def equal_weight(eligible: pd.DataFrame) -> pd.DataFrame:
    n = eligible.sum(axis=1).replace(0, np.nan)
    return eligible.astype(float).div(n, axis=0).fillna(0.0)


def run(weights: pd.DataFrame, fwd: pd.DataFrame, cost_bps: float = 10.0) -> BacktestResult:
    """Simulate holding ``weights[t]`` from t to t+1 earning ``fwd[t]``.

    The last formation date has no forward return and is dropped. A held stock
    whose forward return is missing is treated as returning 0 (cash).
    """
    fwd = fwd.reindex(index=weights.index, columns=weights.columns)
    rows = []
    prev_drift = pd.Series(0.0, index=weights.columns)
    for d in weights.index:
        r = fwd.loc[d]
        if r.isna().all():
            break
        w = weights.loc[d]
        turnover = float((w - prev_drift).abs().sum())
        cost = turnover * cost_bps / 1e4
        r = r.fillna(0.0)
        gross = float((w * r).sum())
        grown = w * (1 + r)
        total = grown.sum()
        prev_drift = grown / total if total > 0 else grown * 0
        rows.append({"date": d, "gross": gross, "cost": cost, "net": gross - cost,
                     "turnover": turnover, "holdings": int((w > 0).sum())})
    out = pd.DataFrame(rows).set_index("date")
    return BacktestResult(out, weights.loc[out.index])


def quantile_returns(scores: pd.DataFrame, fwd: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Gross equal-weight return of each quantile bucket, per month."""
    rows = {}
    for d, row in scores.iterrows():
        r = fwd.loc[d]
        if r.isna().all():
            continue
        b = quantile_buckets(row, q)
        if b.empty:
            continue
        rr = r.reindex(b.index).fillna(0.0)
        rows[d] = rr.groupby(b).mean()
    return pd.DataFrame(rows).T.reindex(columns=range(1, q + 1))
