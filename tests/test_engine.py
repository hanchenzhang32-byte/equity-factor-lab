import numpy as np
import pandas as pd
import pytest

from factorlab import backtest as bt
from factorlab import data, factors, metrics


def synthetic_prices(n_stocks=40, start="2001-01-01", end="2008-12-31", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    rets = rng.normal(0.0003, 0.02, size=(len(idx), n_stocks))
    px = 100 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(px, index=idx, columns=[f"S{i:02d}" for i in range(n_stocks)])


def everyone(cols):
    return lambda d: set(cols)


# ---------------------------------------------------------------------------
# Look-ahead
# ---------------------------------------------------------------------------


def test_nothing_at_t_depends_on_prices_after_t():
    px = synthetic_prices()
    dates = data.month_ends(px)
    cut = dates[60]
    future = px.copy()
    rng = np.random.default_rng(1)
    after = future.index > cut
    future.loc[after] = future.loc[after] * rng.uniform(0.2, 5.0, size=future.loc[after].shape)

    def pipeline(prices):
        panel = factors.Panel(prices, dates)
        raw = factors.raw_factors(panel)
        elig = factors.eligibility(panel, everyone(prices.columns), raw)
        z = factors.scores(raw, elig)
        comp = factors.composite(z, list(factors.FACTORS))
        w = bt.top_quantile_weights(comp.loc[:cut])
        return raw, elig, z, w

    a, b = pipeline(px), pipeline(future)
    for name in factors.FACTORS:
        pd.testing.assert_frame_equal(a[0][name].loc[:cut], b[0][name].loc[:cut])
        pd.testing.assert_frame_equal(a[2][name].loc[:cut], b[2][name].loc[:cut])
    pd.testing.assert_frame_equal(a[1].loc[:cut], b[1].loc[:cut])
    pd.testing.assert_frame_equal(a[3], b[3])


def test_forward_return_is_next_month_only():
    px = synthetic_prices(5)
    dates = data.month_ends(px)
    panel = factors.Panel(px, dates)
    t, t1 = dates[10], dates[11]
    expected = px.loc[t1] / px.loc[t] - 1
    pd.testing.assert_series_equal(panel.fwd.loc[t], expected, check_names=False)


# ---------------------------------------------------------------------------
# Factor definitions, checked by hand
# ---------------------------------------------------------------------------


def test_factor_values_by_hand():
    px = synthetic_prices(3)
    dates = data.month_ends(px)
    panel = factors.Panel(px, dates)
    raw = factors.raw_factors(panel)
    i = 40
    t = dates[i]
    p = lambda k: px.loc[dates[i - k]]
    assert np.allclose(raw["mom_12_1"].loc[t], p(1) / p(12) - 1)
    assert np.allclose(raw["str_1m"].loc[t], -(p(0) / p(1) - 1))
    assert np.allclose(raw["ltr_36_13"].loc[t], -(p(13) / p(36) - 1))
    daily = px.pct_change().loc[:t].iloc[-252:]
    assert np.allclose(raw["lowvol"].loc[t], -daily.std())


def test_ltr_needs_36_months_of_history():
    px = synthetic_prices(3)
    dates = data.month_ends(px)
    raw = factors.raw_factors(factors.Panel(px, dates))
    assert raw["ltr_36_13"].iloc[:36].isna().all().all()
    assert raw["ltr_36_13"].iloc[36].notna().all()


def test_zscore_winsorizes_and_standardizes():
    row = pd.Series(list(range(99)) + [10_000.0], index=[f"s{i}" for i in range(100)])
    z = factors.winsorize_zscore(row)
    assert abs(z.mean()) < 1e-12 and abs(z.std(ddof=0) - 1) < 1e-12
    # the outlier is clipped to the 99th percentile (~197), not left at 10,000
    unclipped = (row - row.mean()) / row.std(ddof=0)
    assert unclipped["s99"] > 9.9 and z["s99"] < 5
    cap = row.quantile(0.99)
    clipped = row.clip(lower=row.quantile(0.01), upper=cap)
    assert z["s99"] == pytest.approx((cap - clipped.mean()) / clipped.std(ddof=0))


def test_zscore_keeps_nan_positions():
    row = pd.Series([1.0, np.nan] + list(range(20)))
    z = factors.winsorize_zscore(row)
    assert np.isnan(z.iloc[1]) and z.notna().sum() == 21


# ---------------------------------------------------------------------------
# Eligibility and membership
# ---------------------------------------------------------------------------


def test_eligibility_requires_membership_activity_and_factors():
    px = synthetic_prices(4)
    px.loc["2007-06-01":, "S03"] = np.nan  # stops trading
    dates = data.month_ends(px)
    panel = factors.Panel(px, dates)
    raw = factors.raw_factors(panel)
    member = lambda d: {"S00", "S01", "S03"} if d < pd.Timestamp("2007-01-01") else {"S00", "S03"}
    elig = factors.eligibility(panel, member, raw)
    t_early, t_mid, t_late = dates[48], dates[73], dates[80]
    assert elig.loc[t_early, ["S00", "S01", "S03"]].all() and not elig.loc[t_early, "S02"]
    assert not elig.loc[t_mid, "S01"]
    assert not elig.loc[t_late, "S03"]  # member, but no longer trading
    assert not elig.loc[dates[10]].any()  # factors not defined yet


def test_members_on_uses_latest_change_on_or_before_date():
    m = pd.DataFrame({"tickers": [frozenset({"A", "B"}), frozenset({"A", "C"})]},
                     index=pd.to_datetime(["2010-01-01", "2010-06-15"]))
    assert data.members_on(m, "2009-12-31") == frozenset()
    assert data.members_on(m, "2010-06-14") == {"A", "B"}
    assert data.members_on(m, "2010-06-15") == {"A", "C"}


def test_ticker_mapping():
    assert data.to_yahoo("BRK.B") == "BRK-B"
    assert data.to_yahoo(" bf.b ") == "BF-B"


def test_parse_chart_drops_nulls_and_duplicates():
    ts = [1104710400, 1104796800, 1104796800, 1104883200]
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {"adjclose": [{"adjclose": [1.0, None, 2.0, 3.0]}]}}]}}
    s = data.parse_chart(payload)
    assert list(s.values) == [1.0, 2.0, 3.0]
    assert data.parse_chart({"chart": {"result": None}}).empty


# ---------------------------------------------------------------------------
# Backtest arithmetic
# ---------------------------------------------------------------------------


def toy(weights, fwd):
    idx = pd.to_datetime(["2020-01-31", "2020-02-28", "2020-03-31"])
    return pd.DataFrame(weights, index=idx, columns=list("AB")), pd.DataFrame(fwd, index=idx, columns=list("AB"))


def test_returns_costs_and_drifted_turnover():
    w, fwd = toy([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], [[0.10, -0.10], [0.0, 0.0], [np.nan, np.nan]])
    res = bt.run(w, fwd, cost_bps=10)
    r = res.returns
    assert len(r) == 2  # last date has no forward return
    assert r["gross"].iloc[0] == pytest.approx(0.0)
    assert r["turnover"].iloc[0] == pytest.approx(1.0)  # initial buy
    # after drift weights are 0.55/0.45 -> rebalancing back to 0.5/0.5 trades 0.10
    assert r["turnover"].iloc[1] == pytest.approx(0.10)
    assert r["cost"].iloc[1] == pytest.approx(0.10 * 10 / 1e4)
    assert r["net"].iloc[0] == pytest.approx(-0.001)


def test_missing_forward_return_counts_as_cash():
    w, fwd = toy([[0.5, 0.5]] * 3, [[0.10, np.nan], [0.0, 0.0], [np.nan, np.nan]])
    assert bt.run(w, fwd, 0).returns["gross"].iloc[0] == pytest.approx(0.05)


def test_delisted_stock_keeps_last_price():
    px = synthetic_prices(2, end="2003-12-31")
    last = px.index[px.index <= "2003-05-14"][-1]
    px.loc[px.index > last, "S01"] = np.nan
    dates = data.month_ends(px)
    panel = factors.Panel(px, dates)
    may, apr = pd.Timestamp(dates[dates.month == 5][-1]), pd.Timestamp(dates[dates.month == 4][-1])
    assert panel.fwd.loc[apr, "S01"] == pytest.approx(px.loc[last, "S01"] / px.loc[apr, "S01"] - 1)
    assert panel.fwd.loc[may, "S01"] == pytest.approx(0.0)
    assert not panel.active.loc[may, "S01"]


def test_quantile_buckets():
    s = pd.Series([5, 1, 3, 2, 4, np.nan, 6, 7, 8, 9], index=list("abcdefghij"), dtype=float)
    b = bt.quantile_buckets(s, 3)
    assert b.isna().sum() == 0 and "f" not in b.index
    assert b["b"] == 1 and b["j"] == 3
    assert b.value_counts().sort_index().tolist() == [3, 3, 3]


def test_top_quintile_weights_sum_to_one():
    scores = pd.DataFrame(np.arange(20.0).reshape(1, 20), index=[pd.Timestamp("2020-01-31")],
                          columns=[f"s{i}" for i in range(20)])
    w = bt.top_quantile_weights(scores, 5)
    assert w.sum(axis=1).iloc[0] == pytest.approx(1.0)
    assert set(w.columns[w.iloc[0] > 0]) == {"s16", "s17", "s18", "s19"}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_metrics_on_known_series():
    r = pd.Series([0.01] * 12)
    assert metrics.ann_return(r) == pytest.approx(1.01**12 - 1)
    assert metrics.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert metrics.max_drawdown(pd.Series([0.1, 0.1])) == 0
    x = pd.Series([0.02, -0.01, 0.03, 0.0])
    assert metrics.sharpe(x) == pytest.approx(x.mean() / x.std() * np.sqrt(12))


def test_alpha_beta_recovers_known_line():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(0.01, 0.04, 240))
    y = 0.002 + 1.3 * x + pd.Series(rng.normal(0, 0.001, 240))
    res = metrics.newey_west_ols(y, x)
    assert res["beta"] == pytest.approx(1.3, abs=0.01)
    assert res["alpha"] == pytest.approx(0.002, abs=0.0005)
    assert res["t_alpha"] > 10


def test_rank_ic_perfect_and_inverse():
    idx = [pd.Timestamp("2020-01-31")]
    cols = [f"s{i}" for i in range(30)]
    s = pd.DataFrame([np.arange(30.0)], index=idx, columns=cols)
    assert metrics.rank_ic(s, s * 2).iloc[0] == pytest.approx(1.0)
    assert metrics.rank_ic(s, -s).iloc[0] == pytest.approx(-1.0)
