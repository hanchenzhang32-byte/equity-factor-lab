"""Performance and signal statistics for monthly return series."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PERIODS = 12


def ann_return(r: pd.Series) -> float:
    r = r.dropna()
    if r.empty:
        return float("nan")
    return float((1 + r).prod() ** (PERIODS / len(r)) - 1)


def ann_vol(r: pd.Series) -> float:
    return float(r.dropna().std(ddof=1) * np.sqrt(PERIODS))


def sharpe(r: pd.Series, rf: pd.Series | None = None) -> float:
    x = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    x = x.dropna()
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(PERIODS)) if sd > 0 else float("nan")


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r.fillna(0)).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def newey_west_ols(y: pd.Series, x: pd.Series, lags: int = 3) -> dict:
    """y = a + b x + e with Newey-West (Bartlett) standard errors."""
    df = pd.concat([y, x], axis=1).dropna()
    yv = df.iloc[:, 0].to_numpy()
    X = np.column_stack([np.ones(len(df)), df.iloc[:, 1].to_numpy()])
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ yv
    e = yv - X @ beta
    S = (X * e[:, None]).T @ (X * e[:, None])
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = (X[lag:] * e[lag:, None]).T @ (X[:-lag] * e[:-lag, None])
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(cov))
    return {"alpha": beta[0], "beta": beta[1], "t_alpha": beta[0] / se[0], "t_beta": beta[1] / se[1], "n": n}


def alpha_beta(r: pd.Series, bench: pd.Series, rf: pd.Series | None = None) -> dict:
    rf_ = rf.reindex(r.index).fillna(0) if rf is not None else 0
    res = newey_west_ols(r - rf_, bench.reindex(r.index) - rf_)
    res["alpha_ann"] = (1 + res["alpha"]) ** PERIODS - 1
    return res


def summary(r: pd.Series, rf: pd.Series | None = None, turnover: pd.Series | None = None) -> dict:
    out = {
        "months": int(r.dropna().size),
        "ann_return": ann_return(r),
        "ann_vol": ann_vol(r),
        "sharpe": sharpe(r, rf),
        "max_drawdown": max_drawdown(r),
        "hit_rate": float((r.dropna() > 0).mean()),
    }
    if turnover is not None:
        out["avg_monthly_turnover"] = float(turnover.mean())
    return out


def rank_ic(scores: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Spearman correlation between scores at t and returns t->t+1, per month."""
    out = {}
    for d, s in scores.iterrows():
        r = fwd.loc[d]
        both = pd.concat([s, r], axis=1).dropna()
        if len(both) >= 20:
            out[d] = stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1]).statistic
    return pd.Series(out, dtype=float)


def ic_summary(ic: pd.Series) -> dict:
    ic = ic.dropna()
    n = len(ic)
    mean, sd = ic.mean(), ic.std(ddof=1)
    return {
        "months": n,
        "mean_ic": float(mean),
        "ic_std": float(sd),
        "t_stat": float(mean / (sd / np.sqrt(n))) if sd > 0 else float("nan"),
        "ic_ir_ann": float(mean / sd * np.sqrt(PERIODS)) if sd > 0 else float("nan"),
        "share_positive": float((ic > 0).mean()),
    }
