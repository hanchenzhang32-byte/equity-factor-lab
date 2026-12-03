"""Figures for the README, from the saved results (no new decisions here)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import backtest as bt
from . import metrics, pipeline

FIG = pipeline.RESULTS / "figures"
# fixed slot per entity, same in every chart
COLORS = {"strategy": "#257de0", "ew_universe": "#f47230", "spy": "#00b894"}
LABELS = {"strategy": "Low-vol top quintile (net)", "ew_universe": "Equal-weight universe", "spy": "SPY"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _shade_test(ax, start, end, first, last=None):
    """Shade the test window [start, end]; x-axis runs from first to last."""
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#efefef", zorder=0, linewidth=0)
    ax.text(pd.Timestamp(start), 0.02, "  test period (run once) →", transform=ax.get_xaxis_transform(),
            va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xlim(pd.Timestamp(first), pd.Timestamp(last if last is not None else end))


def returns_all() -> pd.DataFrame:
    a = pd.read_csv(pipeline.RESULTS / "research_returns.csv", index_col=0, parse_dates=True)
    b = pd.read_csv(pipeline.RESULTS / "test_returns.csv", index_col=0, parse_dates=True)
    return pd.concat([a, b])


def equity(r: pd.DataFrame, test_start):
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    # a return earned from month t to t+1 is plotted at t+1
    shifted = r.copy()
    shifted.index = list(r.index[1:]) + [r.index[-1] + pd.offsets.MonthEnd(1)]
    for k in COLORS:
        wealth = (1 + shifted[k]).cumprod()
        wealth = pd.concat([pd.Series([1.0], index=[r.index[0]]), wealth])
        ax.plot(wealth.index, wealth.values, color=COLORS[k], linewidth=2, label=LABELS[k])
        ax.annotate(f"{LABELS[k].split(' (')[0]}  ×{wealth.iloc[-1]:.1f}", (wealth.index[-1], wealth.iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8])
    ax.set_yticklabels(["$1", "$2", "$4", "$8"])
    _style(ax, "Growth of $1, monthly rebalance, 10 bps per side (log scale)")
    end = r.index[-1] + pd.offsets.MonthEnd(1)
    _shade_test(ax, test_start, end, r.index[0], end + pd.DateOffset(years=4))
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "equity.png", facecolor="white")
    plt.close(fig)


def drawdowns(r: pd.DataFrame, test_start):
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=150)
    for k in ("strategy", "ew_universe"):
        dd = metrics.drawdown(r[k])
        ax.plot(dd.index, dd.values * 100, color=COLORS[k], linewidth=2, label=LABELS[k])
    _style(ax, "Drawdown from previous peak (%)")
    _shade_test(ax, test_start, r.index[-1], r.index[0])
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "drawdown.png", facecolor="white")
    plt.close(fig)


def quintiles(ctx, test_window):
    """Low-vol quintiles: volatility and Sharpe, research vs test."""
    rows = {}
    for name, w in (("Research 2005–2018", pipeline.RESEARCH), ("Test 2019–2026", test_window)):
        q = bt.quantile_returns(pipeline.window(ctx.z["lowvol"], w), pipeline.window(ctx.panel.fwd, w))
        rows[name] = {
            "vol": [metrics.ann_vol(q[k]) * 100 for k in q],
            "sharpe": [metrics.sharpe(q[k], ctx.rf) for k in q],
            "ret": [metrics.ann_return(q[k]) * 100 for k in q],
        }
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), dpi=150, sharey="row")
    labels = ["Q1\nhighest vol", "Q2", "Q3", "Q4", "Q5\nlowest vol"]
    for j, (name, v) in enumerate(rows.items()):
        for i, (key, title) in enumerate((("vol", "Annualized volatility (%)"), ("sharpe", "Sharpe ratio"))):
            ax = axes[i, j]
            bars = ax.bar(range(5), v[key], color=COLORS["strategy"], width=0.62, edgecolor="white", linewidth=2)
            for b, val in zip(bars, v[key]):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{val:.1f}" if key == "vol" else f"{val:.2f}",
                        ha="center", va="bottom", fontsize=8, color=TEXT)
            _style(ax, f"{name}: {title}")
            ax.set_xticks(range(5))
            ax.set_xticklabels(labels if i == 1 else [""] * 5, fontsize=8)
            ax.title.set_fontsize(10)
    fig.tight_layout()
    fig.savefig(FIG / "lowvol_quintiles.png", facecolor="white")
    plt.close(fig)
    return rows


def coverage():
    cov = pd.read_csv(pipeline.RESULTS / "coverage.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=150)
    ax.plot(cov.index, cov["share"] * 100, color=COLORS["strategy"], linewidth=2)
    ax.set_ylim(0, 100)
    _style(ax, "Share of that day's S&P 500 members with Yahoo price data (%)")
    _shade_test(ax, pipeline.TEST[0], cov.index[-1], cov.index[0])
    fig.tight_layout()
    fig.savefig(FIG / "coverage.png", facecolor="white")
    plt.close(fig)


def build_all():
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(pipeline.FROZEN.read_text())
    r = returns_all()
    equity(r, cfg["test_window"][0])
    drawdowns(r, cfg["test_window"][0])
    coverage()
    ctx = pipeline.build()
    rows = quintiles(ctx, tuple(cfg["test_window"]))
    pipeline.save("lowvol_quintiles.json", rows)
    print("figures written to", FIG)
