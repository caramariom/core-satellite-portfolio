"""Load the frozen sample data and check its quality.

Everything reads from ``data/sample/``: ``universe.csv`` (ticker, name,
sector) and ``prices.parquet`` (daily adjusted close, one column per ticker
plus the SPY benchmark). Nothing here touches the network.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BENCHMARK = "SPY"
TRADING_DAYS = 252


def repo_root(start: Path | None = None) -> Path:
    """Find the repository root (the folder that holds ``data/sample``).

    Walks up from ``start`` (default: the current folder), so it works whether
    a notebook runs from ``notebooks/``, from the repo root, or under CI.
    Falls back to the package location for an editable install.
    """
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "data" / "sample" / "universe.csv").exists():
            return folder
    fallback = Path(__file__).resolve().parents[2]
    if (fallback / "data" / "sample" / "universe.csv").exists():
        return fallback
    raise FileNotFoundError("Could not find data/sample/universe.csv above the current folder.")


def sample_dir() -> Path:
    return repo_root() / "data" / "sample"


def load_universe(path: Path | None = None) -> pd.DataFrame:
    """Universe table indexed by ticker, with ``name`` and ``sector`` columns."""
    path = path or sample_dir() / "universe.csv"
    return pd.read_csv(path).set_index("ticker")


def load_prices(
    start: str | None = None,
    end: str | None = None,
    path: Path | None = None,
    include_benchmark: bool = False,
) -> pd.DataFrame:
    """Daily adjusted close prices for the universe (dates x tickers)."""
    path = path or sample_dir() / "prices.parquet"
    prices = pd.read_parquet(path).sort_index()
    prices.index = pd.DatetimeIndex(prices.index, name="date")
    tickers = list(load_universe().index)
    if include_benchmark:
        tickers.append(BENCHMARK)
    return prices.loc[start:end, tickers]


def load_benchmark(start: str | None = None, end: str | None = None) -> pd.Series:
    """Daily adjusted close of the SPY benchmark."""
    return load_prices(start, end, include_benchmark=True)[BENCHMARK]


def to_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Simple daily returns; the first row (no prior price) is dropped."""
    return prices.pct_change(fill_method=None).iloc[1:]


def quality_report(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: coverage, gaps, and suspicious moves.

    ``max_abs_return`` flags possible bad ticks (a split not adjusted would
    show up as a -50% day). ``stale_days`` counts days with an exactly
    unchanged price, a common sign of a frozen feed.
    """
    returns = to_returns(prices)
    report = pd.DataFrame(
        {
            "first_date": prices.apply(lambda s: s.first_valid_index()),
            "last_date": prices.apply(lambda s: s.last_valid_index()),
            "observations": prices.notna().sum(),
            "missing_pct": prices.isna().mean() * 100,
            "max_abs_return_pct": returns.abs().max() * 100,
            "stale_days": (returns == 0).sum(),
        }
    )
    return report.round({"missing_pct": 2, "max_abs_return_pct": 2})


def annualized_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualized mean return, volatility and return/vol ratio per column."""
    mean = returns.mean() * TRADING_DAYS
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    return pd.DataFrame({"ann_return": mean, "ann_vol": vol, "return_to_vol": mean / vol})
