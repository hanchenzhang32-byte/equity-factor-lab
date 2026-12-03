"""Data: point-in-time S&P 500 membership and daily adjusted prices.

Membership comes from the MIT-licensed fja05680/sp500 dataset, pinned to one
commit so every run sees the same history. Prices come from Yahoo Finance's
public chart endpoint. Both are cached under ``data/``.

Known limitation, measured rather than hidden: Yahoo has no history for most
delisted or renamed tickers, so some past index members are missing. See
``coverage()``.
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

MEMBERSHIP_COMMIT = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"  # 2026-09-07
MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/"
    f"{MEMBERSHIP_COMMIT}/" + urllib.parse.quote("S&P 500 Historical Components & Changes (Updated).csv")
)
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
PRICE_START = "2001-01-01"
BENCHMARK = "SPY"
USER_AGENT = "Mozilla/5.0 (equity-factor-lab research script)"

_SSL = ssl.create_default_context(cafile=certifi.where())


class FetchError(RuntimeError):
    pass


def fetch(url: str, retries: int = 4, timeout: float = 30) -> bytes:
    """GET with retries and exponential backoff. 404 is not retried."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_SSL) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FetchError(f"404 {url}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        time.sleep(1.5 * 2**attempt)
    raise FetchError(f"giving up on {url}: {last}")


# ---------------------------------------------------------------------------
# Membership
# ---------------------------------------------------------------------------


def to_yahoo(ticker: str) -> str:
    """Index tickers use dots for share classes (BRK.B); Yahoo uses dashes."""
    return ticker.strip().upper().replace(".", "-")


def load_membership(refresh: bool = False) -> pd.DataFrame:
    """Rows: dates when membership changed. Column ``tickers``: a frozenset of
    Yahoo-style symbols in the index from that date until the next row."""
    path = DATA / "membership.csv"
    if refresh or not path.exists():
        DATA.mkdir(exist_ok=True)
        path.write_bytes(fetch(MEMBERSHIP_URL))
    raw = pd.read_csv(path)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date").drop_duplicates("date", keep="last")
    members = raw.set_index("date")["tickers"].map(
        lambda s: frozenset(to_yahoo(t) for t in str(s).split(",") if t.strip())
    )
    return members.to_frame("tickers")


def members_on(membership: pd.DataFrame, date) -> frozenset:
    """Index members on ``date``: the latest change on or before it."""
    date = pd.Timestamp(date)
    idx = membership.index.searchsorted(date, side="right") - 1
    if idx < 0:
        return frozenset()
    return membership["tickers"].iloc[idx]


def all_tickers_since(membership: pd.DataFrame, start) -> list[str]:
    start = pd.Timestamp(start)
    first = members_on(membership, start)
    later = membership.loc[membership.index > start, "tickers"]
    out = set(first)
    for s in later:
        out |= s
    return sorted(out)


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------


def parse_chart(payload: dict) -> pd.Series:
    """Adjusted close from a Yahoo chart response (splits and dividends)."""
    result = (payload.get("chart") or {}).get("result")
    if not result:
        return pd.Series(dtype=float)
    r = result[0]
    ts = r.get("timestamp") or []
    adj = ((r.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose") or []
    if not ts or len(adj) != len(ts):
        return pd.Series(dtype=float)
    idx = pd.to_datetime(ts, unit="s").normalize()
    s = pd.Series(adj, index=idx, dtype=float)
    s = s[~s.index.duplicated(keep="last")].dropna()
    return s[s > 0]


def fetch_prices(symbol: str, start: str = PRICE_START) -> pd.Series:
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(time.time())
    url = CHART_URL.format(symbol=urllib.parse.quote(symbol)) + (
        f"?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit&includeAdjustedClose=true"
    )
    try:
        return parse_chart(json.loads(fetch(url)))
    except FetchError as exc:
        if str(exc).startswith("404"):
            return pd.Series(dtype=float)
        raise


def download_prices(symbols: list[str], pause: float = 0.25, log=print) -> pd.DataFrame:
    """Fetch every symbol (politely, one at a time) into data/prices.parquet.
    Symbols already cached are skipped; missing ones are recorded too."""
    DATA.mkdir(exist_ok=True)
    path, missing_path = DATA / "prices.parquet", DATA / "missing.json"
    prices = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    missing = set(json.loads(missing_path.read_text())) if missing_path.exists() else set()
    todo = [s for s in symbols if s not in prices.columns and s not in missing]
    got: dict[str, pd.Series] = {}
    for i, sym in enumerate(todo, 1):
        s = fetch_prices(sym)
        if len(s) < 21:
            missing.add(sym)
        else:
            got[sym] = s
        if i % 50 == 0 or i == len(todo):
            log(f"  {i}/{len(todo)} fetched, {len(got)} with data, {len(missing)} missing so far")
            if got:
                prices = pd.concat([prices, pd.DataFrame(got)], axis=1).sort_index()
                got = {}
            prices.to_parquet(path)
            missing_path.write_text(json.dumps(sorted(missing)))
        time.sleep(pause)
    return prices


def load_prices() -> pd.DataFrame:
    return pd.read_parquet(DATA / "prices.parquet")


def load_missing() -> set[str]:
    p = DATA / "missing.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


# ---------------------------------------------------------------------------
# Coverage (survivorship bias, measured)
# ---------------------------------------------------------------------------


def coverage(membership: pd.DataFrame, prices: pd.DataFrame, dates) -> pd.DataFrame:
    """For each date: index members, how many have a price that day, share."""
    rows = []
    for d in dates:
        m = members_on(membership, d)
        have = [t for t in m if t in prices.columns]
        priced = int(prices.loc[:d].iloc[-1:][have].notna().sum(axis=1).iloc[0]) if have else 0
        rows.append({"date": d, "members": len(m), "priced": priced})
    out = pd.DataFrame(rows).set_index("date")
    out["share"] = out["priced"] / out["members"]
    return out


def month_ends(prices: pd.DataFrame, start=None, end=None) -> pd.DatetimeIndex:
    """Last trading day of each month present in the price index."""
    idx = prices.index
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    s = pd.Series(idx, index=idx)
    last = s.groupby([idx.year, idx.month]).max()
    return pd.DatetimeIndex(last.values)
