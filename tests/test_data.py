"""The frozen sample is complete and covers the window the notebooks use."""

import pandas as pd

from coresat import data


def test_universe_has_three_names_in_each_of_eleven_sectors():
    universe = data.load_universe()
    assert len(universe) == 33
    assert universe["sector"].value_counts().eq(3).all()
    assert universe["sector"].nunique() == 11


def test_prices_cover_warmup_and_backtest_window():
    prices = data.load_prices(include_benchmark=True)
    assert prices.index.is_monotonic_increasing
    assert prices.index[0] <= pd.Timestamp("2014-01-03")
    assert prices.index[-1] == pd.Timestamp("2024-12-31")
    assert data.BENCHMARK in prices.columns
    assert prices.notna().all().all()


def test_quality_report_flags_nothing_alarming():
    report = data.quality_report(data.load_prices())
    assert (report["missing_pct"] == 0).all()
    assert (report["max_abs_return_pct"] < 40).all()  # no unadjusted splits


def test_to_returns_drops_first_row():
    prices = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=pd.date_range("2020-01-01", periods=3))
    returns = data.to_returns(prices)
    assert len(returns) == 2
    assert returns["A"].round(6).tolist() == [0.1, -0.1]
