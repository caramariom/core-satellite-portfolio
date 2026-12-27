"""The backtest does its bookkeeping right and never looks ahead."""

import numpy as np
import pandas as pd
import pytest

from coresat import backtest as bt
from coresat import data


def _toy_returns():
    dates = pd.bdate_range("2021-01-01", "2021-03-31")
    returns = pd.DataFrame({"A": 0.01, "B": -0.005}, index=dates)
    return returns


def test_constant_weights_without_costs_match_hand_calculation():
    returns = _toy_returns()
    schedule = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[returns.index[0]])
    result = bt.simulate(returns, schedule, end="2021-03-31", cost_bps=0.0)
    days = len(returns) - 1
    expected = 0.5 * 1.01**days + 0.5 * 0.995**days
    assert (1 + result.returns).prod() == pytest.approx(expected)


def test_costs_are_charged_on_turnover():
    returns = _toy_returns()
    schedule = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[returns.index[0]])
    free = bt.simulate(returns, schedule, end="2021-03-31", cost_bps=0.0)
    paid = bt.simulate(returns, schedule, end="2021-03-31", cost_bps=10.0)
    assert free.turnover.iloc[0] == pytest.approx(1.0)
    assert free.returns.iloc[0] - paid.returns.iloc[0] == pytest.approx(0.001)


def test_rebalance_dates_start_just_before_the_window():
    index = pd.bdate_range("2017-11-01", "2018-03-30")
    dates = bt.rebalance_dates(index, "2018-01-01", "2018-03-30")
    assert dates[0] == pd.Timestamp("2017-12-29")
    assert list(dates.month) == [12, 1, 2]


def test_no_look_ahead():
    """Scrambling prices after a decision date must not change that decision."""
    prices = data.load_prices("2014-01-01", "2018-06-29")
    sectors = data.load_universe()["sector"]
    decision = pd.Timestamp("2018-01-31")
    before = bt.target_weights(prices.loc[:decision], sectors)

    scrambled = prices.copy()
    after = scrambled.index > decision
    scrambled.loc[after] = scrambled.loc[after] * np.linspace(0.5, 2.0, after.sum())[:, None]
    result = bt.walk_forward(scrambled, sectors, "2018-01-01", "2018-06-29")
    pd.testing.assert_series_equal(result.weights.loc[decision], before, check_names=False)


def test_performance_summary_on_a_known_series():
    dates = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.Series(0.001, index=dates, name="steady")
    summary = bt.performance_summary(returns)
    assert summary.loc["steady", "CAGR"] == pytest.approx(1.001**252 - 1)
    assert summary.loc["steady", "max_drawdown"] == 0.0


def test_sector_shock():
    weights = pd.Series({"A": 0.6, "B": 0.4})
    sectors = pd.Series({"A": "Tech", "B": "Energy"})
    assert bt.sector_shock(weights, sectors, {"Tech": -0.30}) == pytest.approx(-0.18)
