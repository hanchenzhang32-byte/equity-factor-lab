# equity-factor-lab

[![CI](https://github.com/hanchenzhang32-byte/equity-factor-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/hanchenzhang32-byte/equity-factor-lab/actions/workflows/ci.yml)

A price-based multi-factor stock selection study on the US large-cap market, built so that the result can be trusted. It uses a point-in-time S&P 500 universe, a research period and a test period separated by a frozen configuration, a test period run exactly once, and a measured survivorship bias.

**Result in one line.** The pre-registered rules selected low volatility. Out of sample (2019–2026) it did what a defensive factor should: volatility was 22% lower, beta 0.64, and the worst drawdown was −20% against −27%. **It earned no alpha** (+0.5% a year, t = 0.23) and lagged the market in a strong bull run. Two of the four frozen hypotheses held.

![Growth of $1](results/figures/equity.png)

## Out-of-sample results (formations 2019-01 to 2026-10, run once)

| | Return / yr | Volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|
| **Low-vol top quintile** (net of 10 bps) | 9.61% | 13.76% | 0.54 | −20.3% |
| Equal-weight universe (same stocks, same engine) | 12.67% | 17.75% | 0.61 | −26.9% |
| SPY | 15.26% | 16.21% | 0.80 | −23.9% |
| RSP (equal-weight S&P 500 ETF) | 12.30% | 17.63% | 0.59 | −26.7% |

Against the equal-weight universe: CAPM alpha **+0.52% / yr, Newey–West t = 0.23**, beta **0.64**. Against SPY: alpha −0.18%, beta 0.59. The strategy held about 92 stocks with 18.5% turnover a month.

| Hypothesis frozen before the test | Result |
|---|---|
| 1. Lower volatility than the EW universe | ✅ 13.8% vs 17.8% |
| 2. Lower beta | ✅ 0.64 (t of beta 13) |
| 3. Higher Sharpe ratio | ❌ 0.54 vs 0.61 |
| 4. Positive alpha | ❌ +0.5%, not distinguishable from zero |

The risk ordering held up out of sample and the return premium did not. Volatility still falls steadily from the highest-vol quintile to the lowest (27.8% → 13.8%). In research, Sharpe rose steadily from Q1 to Q5. In the test period Sharpe is flat across quintiles.

![Low-vol quintiles](results/figures/lowvol_quintiles.png)

## How the study was run

1. **Rules first** ([DECISIONS.md](DECISIONS.md)). The universe, factor definitions, selection rule, portfolio construction, costs and statistics were all written down before any factor result was computed.
2. **Research, 2005–2018.** Four price factors:
   - 12-1 momentum
   - 1-month reversal
   - low volatility
   - 36-13 long-term reversal

   Each is winsorized at 1/99% and z-scored within each month's universe.
3. **Iteration, logged.** The first rule (mean rank IC > 0 with t ≥ 2) selected nothing. Low volatility had flat raw returns but much lower risk. The rule was changed once, on research data only, to a top-quintile alpha against the equal-weight universe with t ≥ 2. That rule selected low volatility (alpha +3.6%, t = 2.15). With eight looks at the data a Bonferroni bar would be t ≈ 2.7, so the research evidence was suggestive, and the frozen test is the real check.
4. **Freeze.** `results/frozen_config.json` stores the factors, portfolio rules, test window and a hash of the code.
5. **Test, run once.** `python -m factorlab test` refuses to run without the frozen file and refuses to run a second time.

### Engine

- **Monthly panel.** Formation is at each month end and holds for the next month. A test shuffles all future prices and checks that no factor, eligibility flag or weight at date *t* changes.
- **Eligibility.** A stock must be an S&P 500 member on that date, must have traded in the last 5 days, and must have every factor defined.
- **Turnover** is measured against weights that have drifted with returns, not against last month's targets. Costs are 10 bps per side.
- **Delistings.** The last price is carried forward, so a stock that stops trading mid-month earns its move up to the last trade and then zero.
- **Statistics.**
  - Sharpe ratios are computed over the 3-month T-bill (^IRX).
  - Alpha and beta come from OLS on excess returns with Newey–West (3-lag) standard errors.
  - IC is the monthly Spearman rank correlation.

## Data and its limits

- **Universe.** Point-in-time S&P 500 membership from [fja05680/sp500](https://github.com/fja05680/sp500), pinned to commit `a2430f2`.
- **Prices.** Daily adjusted close from Yahoo Finance, which gives total return.
- **Survivorship bias, measured.** Yahoo lacks most delisted and renamed tickers. Coverage of each date's members rises from 53% in 2005 to 99% in 2026 (see `results/figures/coverage.png`).
  - The equal-weight universe beat RSP, which held every member, by **+1.9% a year in research** and **+0.5% in test**. That gap is the bias in absolute returns.
  - Relative results are less affected because both sides miss the same stocks.
  - Using today's members for every past date (the common shortcut) would have inflated the strategy's test-period return from 9.6% to 10.4%.
- **No fundamentals.** Free point-in-time fundamentals don't exist for this period, and restated fundamentals would leak future information. All factors are built from prices only.
- **Four current members** (AES, KVUE, PSKY, WBD) return empty histories from Yahoo. This is documented, not patched.

### Robustness (reported after the test, used for nothing)

| Sharpe of frozen strategy | 0 bps | 5 | 10 | 25 | 50 |
|---|---:|---:|---:|---:|---:|
| Research | 0.87 | 0.86 | 0.85 | 0.82 | 0.78 |
| Test | 0.56 | 0.55 | 0.54 | 0.52 | 0.48 |

Holding the top third, fifth or tenth gives test Sharpe ratios of 0.52, 0.54 and 0.50, so the result does not depend on the cut-off.

### Post-test code changes

After the test run, `report.py` (figure layout), `app.py` and two unused lines in `data.py` were changed, so the code hash no longer matches the frozen one. Rebuilding the test result with the current code reproduces every number in `results/test.json` exactly.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m factorlab download      # ~700 tickers from Yahoo, a few minutes
.venv/bin/python -m pytest                  # 18 tests
.venv/bin/python -m factorlab report        # figures from the saved results
.venv/bin/streamlit run app.py              # explorer
```

`research` and `test` refuse to run again while `results/frozen_config.json` and `results/test.json` exist. To start a new study, delete them.

In the Streamlit app, the **Frozen result** tab only reads `results/`. The **Explore** tab lets you try any factor mix, window, cost or quantile. It is labelled as in-sample exploration, because anything chosen there is chosen after seeing the data.

## Layout

```
factorlab/data.py       membership, Yahoo download, caching, coverage
factorlab/factors.py    monthly panel, factor definitions, winsorize/z-score, eligibility
factorlab/backtest.py   quantiles, weights, drift-aware turnover and costs
factorlab/metrics.py    returns, Sharpe, drawdown, Newey–West OLS, rank IC
factorlab/pipeline.py   research → freeze → test, robustness, survivorship
factorlab/report.py     figures
app.py                  Streamlit explorer
DECISIONS.md            every decision, in order, with dates
results/                every number quoted here
```
