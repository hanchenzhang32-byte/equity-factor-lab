"""Research -> freeze -> test, plus the survivorship-bias checks.

``research`` only sees formation dates in the research window and writes
``results/frozen_config.json``. ``test`` refuses to run without that file and
uses nothing but what it says.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import data, factors, metrics

RESULTS = data.ROOT / "results"
FROZEN = RESULTS / "frozen_config.json"
DATA_END = "2026-11-30"
RESEARCH = ("2005-01-01", "2018-12-31")
TEST = ("2019-01-01", "2026-10-31")
IC_T_MIN = 2.0
ALPHA_T_MIN = 2.0  # iteration 2 rule, see DECISIONS.md


@dataclass
class Context:
    panel: factors.Panel
    raw: dict
    eligible: pd.DataFrame
    z: dict
    rf: pd.Series
    membership: pd.DataFrame


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for p in sorted((data.ROOT / "factorlab").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def build(membership_fn=None) -> Context:
    membership = data.load_membership()
    prices = data.load_prices().loc[:DATA_END]
    dates = data.month_ends(prices, "2001-01-01", DATA_END)
    panel = factors.Panel(prices, dates)
    raw = factors.raw_factors(panel)
    cache: dict = {}

    def pit(d):
        if d not in cache:
            cache[d] = data.members_on(membership, d)
        return cache[d]

    eligible = factors.eligibility(panel, membership_fn or pit, raw)
    z = factors.scores(raw, eligible)
    irx = pd.read_parquet(data.DATA / "irx.parquet")["IRX"].loc[:DATA_END]
    rf = ((1 + irx.ffill().reindex(dates, method="ffill") / 100) ** (1 / 12) - 1).rename("rf")
    return Context(panel, raw, eligible, z, rf, membership)


def window(df, w):
    return df.loc[w[0]:w[1]]


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def save(name: str, obj) -> Path:
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / name
    p.write_text(json.dumps(_jsonable(obj), indent=2))
    return p


def factor_study(ctx: Context, w) -> dict:
    out = {}
    fwd = window(ctx.panel.fwd, w)
    for f in factors.FACTORS:
        z = window(ctx.z[f], w)
        ic = metrics.rank_ic(z, fwd)
        q = bt.quantile_returns(z, fwd)
        spread = q[5] - q[1]
        out[f] = {
            **metrics.ic_summary(ic),
            "quintile_ann_return": {int(k): metrics.ann_return(q[k]) for k in q.columns},
            "q5_minus_q1": metrics.summary(spread),
        }
        ic.rename(f).to_csv(RESULTS / f"ic_{f}.csv")
    return out


def strategy(ctx: Context, names: list[str], w, cost_bps: float = 10.0, q: int = 5):
    comp = factors.composite(ctx.z, names)
    weights = bt.top_quantile_weights(window(comp, w), q=q)
    return bt.run(weights, ctx.panel.fwd, cost_bps)


def evaluate(ctx: Context, res: bt.BacktestResult, w) -> dict:
    r = res.net
    ew = bt.run(bt.equal_weight(window(ctx.eligible, w)), ctx.panel.fwd, 10.0).net
    spy = ctx.panel.fwd["SPY"].reindex(r.index)
    rsp = ctx.panel.fwd["RSP"].reindex(r.index)
    rf = ctx.rf
    return {
        "window": [str(r.index.min().date()), str(r.index.max().date())],
        "strategy": metrics.summary(r, rf, res.returns["turnover"]),
        "strategy_gross": metrics.summary(res.returns["gross"], rf),
        "ew_universe": metrics.summary(ew, rf),
        "spy": metrics.summary(spy, rf),
        "rsp": metrics.summary(rsp, rf),
        "alpha_vs_ew_universe": metrics.alpha_beta(r, ew, rf),
        "alpha_vs_spy": metrics.alpha_beta(r, spy, rf),
        "excess_vs_ew_ann": metrics.ann_return(r) - metrics.ann_return(ew),
        "avg_holdings": float(res.returns["holdings"].mean()),
    }


def series_frame(ctx: Context, res: bt.BacktestResult, w) -> pd.DataFrame:
    ew = bt.run(bt.equal_weight(window(ctx.eligible, w)), ctx.panel.fwd, 10.0).net
    return pd.DataFrame({
        "strategy": res.net, "strategy_gross": res.returns["gross"], "ew_universe": ew,
        "spy": ctx.panel.fwd["SPY"], "rsp": ctx.panel.fwd["RSP"], "rf": ctx.rf,
    }).reindex(res.net.index)


def run_research(log=print) -> dict:
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN.name} already exists; research is over. Delete it only to start a new study.")
    ctx = build()
    study = factor_study(ctx, RESEARCH)
    ew = bt.run(bt.equal_weight(window(ctx.eligible, RESEARCH)), ctx.panel.fwd, 10.0).net
    for f in study:
        top = strategy(ctx, [f], RESEARCH).net
        study[f]["top_quintile"] = metrics.summary(top, ctx.rf)
        study[f]["top_quintile_alpha_vs_ew"] = metrics.alpha_beta(top, ew, ctx.rf)
    ic_pass = [f for f, s in study.items() if s["mean_ic"] > 0 and s["t_stat"] >= IC_T_MIN]
    selected = [f for f, s in study.items()
                if s["top_quintile_alpha_vs_ew"]["alpha"] > 0 and s["top_quintile_alpha_vs_ew"]["t_alpha"] >= ALPHA_T_MIN]
    out = {"window": list(RESEARCH), "factors": study, "selected": selected,
           "rule": f"top-quintile CAPM alpha vs EW universe > 0 with NW t >= {ALPHA_T_MIN} (iteration 2)",
           "iteration_1_rule": f"mean IC > 0 and t >= {IC_T_MIN}", "iteration_1_selected": ic_pass}
    for f, s in study.items():
        a = s["top_quintile_alpha_vs_ew"]
        log(f"  {f:10s} IC {s['mean_ic']:+.4f} (t {s['t_stat']:+.2f})  top-quintile alpha {a['alpha_ann']:+.2%}/yr"
            f" (t {a['t_alpha']:+.2f}, beta {a['beta']:.2f})  {'selected' if f in selected else ''}")
    if not selected:
        log("  no factor passed the rule; no strategy is built")
        save("research.json", out)
        return out
    res = strategy(ctx, selected, RESEARCH)
    out["strategy"] = evaluate(ctx, res, RESEARCH)
    series_frame(ctx, res, RESEARCH).to_csv(RESULTS / "research_returns.csv")
    save("research.json", out)
    frozen = {
        "factors": selected, "weights": "equal", "quantiles": 5, "hold": "top quintile, equal weight",
        "rebalance": "monthly", "cost_bps_per_side": 10.0, "research_window": list(RESEARCH),
        "test_window": list(TEST), "selection_rule": out["rule"],
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_fingerprint": code_fingerprint(),
    }
    save("frozen_config.json", frozen)
    log(f"  frozen: {selected}")
    return out


def run_test(log=print) -> dict:
    if not FROZEN.exists():
        raise SystemExit("no frozen_config.json: run research first")
    cfg = json.loads(FROZEN.read_text())
    if (RESULTS / "test.json").exists():
        raise SystemExit("test.json exists: the test period has already been run once")
    ctx = build()
    w = tuple(cfg["test_window"])
    res = strategy(ctx, cfg["factors"], w, cfg["cost_bps_per_side"], cfg["quantiles"])
    out = {
        "config": cfg,
        "code_fingerprint_now": code_fingerprint(),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "factors_out_of_sample": factor_study(ctx, w),
        "strategy": evaluate(ctx, res, w),
    }
    series_frame(ctx, res, w).to_csv(RESULTS / "test_returns.csv")
    save("test.json", out)
    s = out["strategy"]
    log(f"  test {s['window']}: strategy {s['strategy']['ann_return']:+.2%}/yr Sharpe {s['strategy']['sharpe']:.2f}"
        f" | EW universe {s['ew_universe']['ann_return']:+.2%} | SPY {s['spy']['ann_return']:+.2%}")
    return out


def run_robustness(log=print) -> dict:
    """After the test: how sensitive is the frozen strategy to costs and
    portfolio width? Reported, never used to choose anything."""
    cfg = json.loads(FROZEN.read_text())
    ctx = build()
    out = {"cost_bps": {}, "quantiles": {}}
    for w_name, w in (("research", RESEARCH), ("test", tuple(cfg["test_window"]))):
        out["cost_bps"][w_name] = {
            c: metrics.summary(strategy(ctx, cfg["factors"], w, c).net, ctx.rf) for c in (0, 5, 10, 25, 50)
        }
        out["quantiles"][w_name] = {
            q: metrics.summary(strategy(ctx, cfg["factors"], w, 10.0, q).net, ctx.rf) for q in (3, 5, 10)
        }
    save("robustness.json", out)
    return out


def run_survivorship(log=print) -> dict:
    """Two estimates of how much missing delisted stocks flatter results."""
    cfg = json.loads(FROZEN.read_text())
    ctx = build()
    out = {}
    for w_name, w in (("research", RESEARCH), ("test", tuple(cfg["test_window"]))):
        ew = bt.run(bt.equal_weight(window(ctx.eligible, w)), ctx.panel.fwd, 0.0).net
        rsp = ctx.panel.fwd["RSP"].reindex(ew.index)
        out[w_name] = {
            "ew_universe_gross": metrics.ann_return(ew),
            "rsp": metrics.ann_return(rsp),
            "bias_ann": metrics.ann_return(ew) - metrics.ann_return(rsp),
        }
    # naive universe: today's members, for every date
    current = data.members_on(ctx.membership, ctx.membership.index.max())
    naive = build(lambda d: current)
    for w_name, w in (("research", RESEARCH), ("test", tuple(cfg["test_window"]))):
        pit_s = strategy(ctx, cfg["factors"], w).net
        nav_s = strategy(naive, cfg["factors"], w).net
        out[w_name]["strategy_pit"] = metrics.ann_return(pit_s)
        out[w_name]["strategy_today_members"] = metrics.ann_return(nav_s)
        out[w_name]["naive_inflation_ann"] = metrics.ann_return(nav_s) - metrics.ann_return(pit_s)
    save("survivorship.json", out)
    for k, v in out.items():
        log(f"  {k}: EW universe {v['ew_universe_gross']:+.2%} vs RSP {v['rsp']:+.2%} (bias {v['bias_ann']:+.2%}/yr);"
            f" strategy PIT {v['strategy_pit']:+.2%} vs today's members {v['strategy_today_members']:+.2%}")
    return out
