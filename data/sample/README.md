# Sample data

A small, frozen price snapshot, committed so the notebooks run offline, in CI and in Binder
with no API key.

| File | What it holds |
| --- | --- |
| `universe.csv` | 33 US large caps, 3 per GICS sector (11 sectors): ticker, name, sector |
| `prices.parquet` | Daily adjusted close for those 33 names plus SPY, 2 Jan 2014 to 31 Dec 2024 (2,768 trading days) |

* **Source:** Yahoo Finance public daily chart data (adjusted close, which includes splits
  and dividends), downloaded on 27 Dec 2026 with `scripts/build_sample_data.py`. No API key.
* **Window:** 2014 to 2017 is warm-up history for the first three-year covariance estimate.
  The backtest runs 2018 to 2024.
* **Why these names:** familiar companies spread across every sector. They were picked for
  coverage, not performance, and they are not anyone's live holdings. Because they were
  picked in hindsight, results carry survivorship bias (see notebook 01).
* **Rebuilding:** `python scripts/build_sample_data.py` downloads the same series again.
  Yahoo can revise history, so a rebuild may differ slightly from the committed file.

Education only. Not investment advice.
