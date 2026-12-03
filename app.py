"""Streamlit explorer.  streamlit run app.py

Two tabs. "Frozen result" shows the numbers from the one-time test run, read
from results/. "Explore" recomputes any factor mix on any window; nothing in it
feeds back into the study, and it is labelled as in-sample exploration.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from factorlab import backtest as bt
from factorlab import factors, metrics, pipeline

st.set_page_config(page_title="Equity factor lab", layout="wide")
RES = pipeline.RESULTS


@st.cache_resource(show_spinner="Building the monthly panel (about a minute)…")
def context():
    return pipeline.build()


def pct(x):
    return f"{x:+.2%}" if pd.notna(x) else "–"


def table(rows: dict) -> pd.DataFrame:
    out = []
    for name, s in rows.items():
        out.append({"": name, "Return / yr": pct(s["ann_return"]), "Volatility": f"{s['ann_vol']:.2%}",
                    "Sharpe": f"{s['sharpe']:.2f}", "Max drawdown": f"{s['max_drawdown']:.1%}"})
    return pd.DataFrame(out).set_index("")


st.title("Equity factor lab")
st.caption("Point-in-time S&P 500, monthly rebalance, 2005–2026. Prices from Yahoo Finance.")

frozen_tab, explore_tab = st.tabs(["Frozen result (test 2019–2026, run once)", "Explore (in-sample, not evidence)"])

with frozen_tab:
    if not (RES / "test.json").exists():
        st.info("No test run yet: run `python -m factorlab research` then `python -m factorlab test`.")
    else:
        t = json.loads((RES / "test.json").read_text())
        cfg, s = t["config"], t["strategy"]
        st.markdown(f"Frozen {cfg['frozen_at']} → factors **{', '.join(cfg['factors'])}**, top quintile, "
                    f"equal weight, {cfg['cost_bps_per_side']:.0f} bps per side. Test run {t['run_at']}.")
        a = s["alpha_vs_ew_universe"]
        c = st.columns(4)
        c[0].metric("Volatility vs EW universe", f"{s['strategy']['ann_vol']:.1%}",
                    f"{s['strategy']['ann_vol'] - s['ew_universe']['ann_vol']:+.1%}", delta_color="inverse")
        c[1].metric("Beta vs EW universe", f"{a['beta']:.2f}")
        c[2].metric("Alpha vs EW universe", pct(a["alpha_ann"]), f"t = {a['t_alpha']:.2f}", delta_color="off")
        c[3].metric("Max drawdown", f"{s['strategy']['max_drawdown']:.1%}",
                    f"EW {s['ew_universe']['max_drawdown']:.1%}", delta_color="off")
        st.dataframe(table({"Low-vol top quintile (net)": s["strategy"], "Equal-weight universe": s["ew_universe"],
                            "SPY": s["spy"], "RSP": s["rsp"]}), width="stretch")
        fig = RES / "figures"
        if fig.exists():
            st.image(str(fig / "equity.png"))
            st.image(str(fig / "lowvol_quintiles.png"))

with explore_tab:
    st.warning("Anything chosen here is chosen after seeing the data. Use it to understand the factors, "
               "not to claim performance.")
    ctx = context()
    left, right = st.columns([1, 3])
    with left:
        picked = st.multiselect("Factors (equal-weight composite)", list(factors.FACTORS), default=["lowvol"])
        q = st.select_slider("Hold the top 1/q of stocks", [3, 5, 10], value=5)
        cost = st.slider("Cost, bps per side", 0, 50, 10, 5)
        years = st.slider("Formation years", 2005, 2026, (2005, 2026))
    w = (f"{years[0]}-01-01", f"{years[1]}-12-31")
    if not picked:
        st.stop()
    res = pipeline.strategy(ctx, picked, w, cost, q)
    ew = bt.run(bt.equal_weight(pipeline.window(ctx.eligible, w)), ctx.panel.fwd, cost).net
    r = pd.DataFrame({"Strategy": res.net, "Equal-weight universe": ew,
                      "SPY": ctx.panel.fwd["SPY"].reindex(res.net.index)})
    with right:
        st.line_chart((1 + r.fillna(0)).cumprod(), y_label="Growth of $1")
        st.dataframe(table({k: metrics.summary(r[k], ctx.rf) for k in r}), width="stretch")
        ab = metrics.alpha_beta(r["Strategy"], r["Equal-weight universe"], ctx.rf)
        st.caption(f"Alpha vs EW universe {pct(ab['alpha_ann'])}/yr (Newey–West t {ab['t_alpha']:.2f}), "
                   f"beta {ab['beta']:.2f}. Average turnover {res.returns['turnover'].mean():.1%} per month, "
                   f"{res.returns['holdings'].mean():.0f} holdings.")
        ic = metrics.rank_ic(pipeline.window(factors.composite(ctx.z, picked), w), pipeline.window(ctx.panel.fwd, w))
        st.bar_chart(ic.groupby(ic.index.year).mean().rename("Mean monthly rank IC"), y_label="Rank IC")
