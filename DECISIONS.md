# Decisions

Every choice that could change a result, with the reason, in the order it was made. Rules for picking factors and the strategy were written **before** any factor result was computed.

## Before looking at any result (2026-12-03)

**Universe: point-in-time S&P 500.** On each rebalance date a stock is eligible only if it was in the index that day (fja05680/sp500, pinned to commit `a2430f2`). Using today's members over the whole history is a look-ahead: it picks the companies that went on to succeed.

**Prices: Yahoo Finance adjusted close, daily, from 2001.** It's free and adjusts for splits and dividends, so returns are total returns. 2001 gives three years of history before the research period, which the long-term reversal factor needs.

**Known gap: delisted and renamed tickers.** Yahoo has no history for most companies that left the index through bankruptcy or acquisition, or that later changed ticker. Those members are absent. This biases results upward. It is measured (coverage per month) and its size is estimated by comparing with a universe of only today's members.

**Delisting inside a holding month.** A stock's last price is carried forward, so its return for the month is the move up to its last trade, then zero. No future information is used to drop it.

**Eligibility on a rebalance date:** in the index, traded in the last 5 trading days, and every factor defined.

**Factors, all built from prices only.** Free point-in-time fundamentals don't exist for this period, and using today's restated fundamentals for past dates would be a look-ahead. All signs are set so that a higher score means expected outperformance, following the literature:

| Factor | Definition at month end *t* | Literature |
|---|---|---|
| `mom_12_1` | return from *t*−12 to *t*−1 months (skips the last month) | Jegadeesh & Titman 1993 |
| `str_1m` | minus the return over the last month | Jegadeesh 1990 |
| `lowvol` | minus the stdev of daily returns over the last 252 days (≥200 observations) | Ang et al. 2006; Baker et al. 2011 |
| `ltr_36_13` | minus the return from *t*−36 to *t*−13 months (price-based value proxy) | De Bondt & Thaler 1985 |

**Cross-section:** winsorize each factor at the 1st and 99th percentiles, then z-score.

**Research period:** formations 2005-01 to 2018-12. **Test period:** formations 2019-01 onward. The test period is run once, after the configuration is frozen.

**Factor selection rule.** A factor enters the composite if its research-period mean monthly rank IC is positive with t ≥ 2. Selected factors are equally weighted (mean of z-scores). Equal weights avoid fitting weights to the research sample. If no factor passes, this is reported and no strategy is built.

**Strategy.** Monthly rebalance at month end, long the top quintile of the composite score, equal weight. Costs are 10 bps per side, charged on turnover (the sum of absolute weight changes after drift).

**Benchmarks.** SPY (cap weight), RSP (equal-weight S&P 500 ETF), and an equal-weight portfolio of every eligible member, built with the same engine and costs. The top quintile is equal-weight, so it carries a small-cap tilt relative to SPY. The equal-weight universe is the fair comparison.

**Statistics.** Sharpe uses the 3-month T-bill (^IRX) as the risk-free rate. Alpha and beta come from monthly OLS on excess returns with Newey–West (3 lags) standard errors.

## After downloading data, still before any factor result (2026-12-03)

**Coverage is measured.** 676 of the 977 tickers that were members since 2005 have Yahoo data. The share of each date's members with a price is 55% in 2005, 83% at the end of 2018, 86% in 2019 and 99% in 2026 (`results/coverage.csv`). Four current members (AES, KVUE, PSKY, WBD) return empty daily histories from Yahoo even on retry; this is a data error at the source. Consequence: **test-period (2019+) results are the reliable ones**, and research-period levels are biased.

**Bias is estimated, not assumed.** RSP (equal-weight S&P 500 ETF) held every member, including the failures. The gap between RSP and this project's equal-weight universe measures the survivorship bias in returns. Relative comparisons (strategy against the equal-weight universe built from the same stocks) are less affected than absolute returns, because both sides miss the same stocks.

**Data cutoff: 2026-11-30**, the last complete month. The last formation date is 2026-10-30, earning November's return.

**Other free sources were tried.** Stooq now shows scripts a browser-verification page; this project does not get around bot checks. Tiingo and Alpha Vantage need an account and key, and Alpha Vantage's free tier allows 25 requests a day.

## Research iteration 1: IC rule, nothing passed (2026-12-03)

Research period 2005–2018. Monthly rank IC (t-stat): `mom_12_1` +0.003 (0.18), `str_1m` +0.012 (0.96), `lowvol` +0.001 (0.03), `ltr_36_13` −0.011 (−0.94). **No factor passed.** The pipeline IC was checked against an independent calculation from raw prices on three dates and matched to four decimals, so this is not a bug. Saved as `results/research_rule1_ic.json`.

What the research data showed: momentum lost in 2009 (IC −0.16 that year). Low volatility had flat raw returns across quintiles (12.0% → 10.0% a year) while volatility fell from 25.6% to 10.1% and Sharpe rose monotonically from 0.52 to 0.87. **An IC on raw returns is the wrong yardstick for a defensive factor**, because its payoff is lower risk, not higher return.

## Research iteration 2: risk-adjusted rule (2026-12-03, test period still unseen)

New rule, applied to all four factors the same way: a factor is selected if its top-quintile portfolio (10 bps costs) has a positive CAPM alpha against the equal-weight universe with Newey–West t ≥ 2. Research period results: `lowvol` +3.60%/yr (t 2.15, beta 0.50); `mom_12_1` −0.83% (−0.44); `str_1m` −3.97% (−2.18); `ltr_36_13` −1.02% (−0.55). **Selected: `lowvol` only.**

**Multiple testing, stated plainly.** Two rules on four factors make eight looks at the research data. A Bonferroni correction for eight tests needs t ≈ 2.7, and 2.15 doesn't reach it. The research evidence for low volatility is therefore suggestive, not conclusive. The test period, run once with the frozen configuration, is the real check.

Hypotheses frozen for the test period: compared with the equal-weight universe, the low-volatility top quintile has (1) lower volatility, (2) lower beta, (3) a higher Sharpe ratio, and (4) a positive alpha.

## Test period, run once (2026-12-03)

Frozen at 20:10:56 UTC, tested at 20:11:06 UTC with the same code hash (`603f6675b0989ede`). Results, 2019-01 to 2026-10 formations:

- Volatility 13.8% vs 17.8% for the equal-weight universe.
- Beta 0.64; alpha +0.52% a year with t = 0.23.
- Sharpe 0.54 vs 0.61.

Hypotheses 1 and 2 held. Hypotheses 3 and 4 did not. Nothing was changed after seeing this.

## After the test (2026-12-03)

**Robustness and survivorship checks** were run on the frozen strategy and are reported only (`robustness.json`, `survivorship.json`).

**Code edits after the test.** These were figure layout in `report.py`, removal of an unused helper and imports in `data.py`, a docstring in `__main__.py`, and the new `app.py`. The code hash is now different. Rebuilding the test strategy with the edited code reproduces `results/test.json` exactly (checked by comparing every field).

**Correction.** Coverage at the start of 2005 is 53% (260 of 495 members), not 55% as written above.
