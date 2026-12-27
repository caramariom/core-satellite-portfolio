"""Rebuild the frozen price snapshot in data/sample/.

You do NOT need to run this: the snapshot is already committed, so the
notebooks work offline, in CI and in Binder. It is here so anyone can see
exactly where the numbers came from, and rebuild them if they want.

Source: Yahoo Finance's public daily chart data (adjusted close, which folds
in splits and dividends). No API key is used. Yahoo can revise history, so a
rebuild may differ from the committed file in the last decimal places.

    conda activate coresat-demo
    python scripts/build_sample_data.py

Writes data/sample/prices.parquet (one column per ticker plus SPY).
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"
BENCHMARK = "SPY"

# 2014 to 2017 is warm-up history for the first covariance estimate;
# the backtest itself runs 2018 to 2024.
START = datetime(2014, 1, 1, tzinfo=timezone.utc)
END = datetime(2025, 1, 1, tzinfo=timezone.utc)

URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplits"
)


def fetch_adjusted_close(ticker: str) -> pd.Series:
    url = URL.format(ticker=ticker, p1=int(START.timestamp()), p2=int(END.timestamp()))
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    result = payload["chart"]["result"][0]
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )
    values = result["indicators"]["adjclose"][0]["adjclose"]
    return pd.Series(values, index=dates, name=ticker, dtype="float64")


def main() -> None:
    universe = pd.read_csv(SAMPLE / "universe.csv")
    tickers = [*universe["ticker"], BENCHMARK]
    columns = []
    for ticker in tickers:
        print(f"fetching {ticker}")
        columns.append(fetch_adjusted_close(ticker))
        time.sleep(0.5)  # be polite to the free endpoint
    prices = pd.concat(columns, axis=1).sort_index()
    prices.index.name = "date"
    prices = prices.loc[: "2024-12-31"].dropna(how="all").round(4)
    out = SAMPLE / "prices.parquet"
    prices.to_parquet(out, compression="zstd")
    print(
        f"wrote {out.relative_to(ROOT)}: {prices.shape[0]} days x {prices.shape[1]} tickers, "
        f"{prices.index[0].date()} to {prices.index[-1].date()}, "
        f"{out.stat().st_size / 1024:.0f} KB"
    )


if __name__ == "__main__":
    main()
