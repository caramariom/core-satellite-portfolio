"""Black-Litterman behaves the way the textbook says it should."""

import numpy as np
import pandas as pd
import pytest

from coresat.views import black_litterman, implied_returns, momentum_scores, relative_view

ASSETS = pd.Index(["A", "B", "C"])
COV = pd.DataFrame(
    [[0.04, 0.01, 0.00], [0.01, 0.09, 0.02], [0.00, 0.02, 0.16]], index=ASSETS, columns=ASSETS
)
EQUAL = pd.Series(1 / 3, index=ASSETS)


def test_implied_returns_is_delta_sigma_w():
    pi = implied_returns(COV, EQUAL, risk_aversion=2.0)
    np.testing.assert_allclose(pi.values, 2.0 * COV.values @ EQUAL.values)


def test_no_views_returns_the_prior():
    pi = implied_returns(COV, EQUAL)
    mu, cov = black_litterman(COV, pi)
    pd.testing.assert_series_equal(mu, pi.rename("posterior"))
    pd.testing.assert_frame_equal(cov, COV)


def test_full_confidence_view_holds_exactly():
    pi = implied_returns(COV, EQUAL)
    P, Q = relative_view(ASSETS, ["A"], ["C"], spread=0.05)
    mu, _ = black_litterman(COV, pi, P, Q, confidence=1.0)
    assert (P.values @ mu.values)[0] == pytest.approx(0.05)


def test_partial_confidence_moves_part_of_the_way():
    pi = implied_returns(COV, EQUAL)
    P, Q = relative_view(ASSETS, ["A"], ["C"], spread=0.05)
    prior_spread = (P.values @ pi.values)[0]
    mu, _ = black_litterman(COV, pi, P, Q, confidence=0.5)
    posterior_spread = (P.values @ mu.values)[0]
    assert prior_spread < posterior_spread < 0.05


def test_bad_confidence_is_rejected():
    with pytest.raises(ValueError):
        black_litterman(COV, EQUAL, *relative_view(ASSETS, ["A"], ["B"], 0.01), confidence=0.0)


def test_momentum_skips_the_last_month():
    dates = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame({"UP": np.linspace(100, 200, 300), "FLAT": 100.0}, index=dates)
    prices.iloc[-21:, 0] = 50.0  # a crash in the skipped month is ignored
    scores = momentum_scores(prices, lookback=252, skip=21)
    assert scores["UP"] > 0.5
    assert scores["FLAT"] == 0.0
