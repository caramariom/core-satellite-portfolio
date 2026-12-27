"""The optimizer respects every constraint and recovers known answers."""

import numpy as np
import pandas as pd
import pytest

from coresat.optimize import estimate_covariance, mean_variance, sector_weights
from coresat.views import implied_returns

RNG = np.random.default_rng(0)
N = 12
ASSETS = pd.Index([f"S{i:02d}" for i in range(N)])
SECTORS = pd.Series(["Tech"] * 4 + ["Energy"] * 4 + ["Utilities"] * 4, index=ASSETS)
RETURNS = pd.DataFrame(RNG.normal(0.0004, 0.015, size=(750, N)), columns=ASSETS)
COV = estimate_covariance(RETURNS)
# Expected returns that strongly favour the first two Tech names.
MU = pd.Series(0.05, index=ASSETS)
MU.iloc[:2] = 0.40


def test_weights_respect_cap_floor_and_budget():
    w = mean_variance(MU, COV, SECTORS, max_weight=0.15, sector_floor=0.20)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0).all()
    assert w.max() <= 0.15 + 1e-9
    assert (sector_weights(w, SECTORS) >= 0.20 - 1e-6).all()


def test_cap_binds_on_the_favoured_names():
    w = mean_variance(MU, COV, SECTORS, max_weight=0.15, sector_floor=0.0)
    assert w.iloc[:2].round(6).tolist() == [0.15, 0.15]


def test_implied_prior_gives_back_the_reference_portfolio():
    """Reverse optimization round trip: optimizing on pi recovers the weights pi came from."""
    reference = pd.Series(1.0 / N, index=ASSETS)
    pi = implied_returns(COV, reference, risk_aversion=2.5)
    w = mean_variance(pi, COV, max_weight=1.0, sector_floor=0.0, risk_aversion=2.5)
    np.testing.assert_allclose(w.values, reference.values, atol=1e-4)


def test_infeasible_constraints_raise():
    with pytest.raises(ValueError, match="cannot add up"):
        mean_variance(MU, COV, SECTORS, max_weight=0.05)
    with pytest.raises(ValueError, match="floors"):
        mean_variance(MU, COV, SECTORS, max_weight=0.5, sector_floor=0.40)


def test_covariance_is_annualized_and_symmetric():
    assert np.allclose(COV.values, COV.values.T)
    daily_var = RETURNS.var().mean()
    assert COV.values.diagonal().mean() == pytest.approx(daily_var * 252, rel=0.1)
