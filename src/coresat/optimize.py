"""Covariance estimation and constrained mean-variance optimization.

The optimizer maximizes ``mu' w - (delta / 2) w' Sigma w`` subject to:

* fully invested: weights sum to 1
* long only: no weight below 0
* a per-name cap (10% by default), so no single stock dominates
* a floor on every sector (2% by default), so the core stays diversified

It uses SciPy's SLSQP solver with an analytic gradient, which is plenty for
a few dozen assets and keeps every step readable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from coresat.data import TRADING_DAYS


def estimate_covariance(returns: pd.DataFrame, shrink: bool = True) -> pd.DataFrame:
    """Annualized covariance of daily returns.

    With ``shrink=True`` (default) it uses Ledoit-Wolf shrinkage, which pulls
    the noisy sample matrix toward a structured target. That matters when
    the number of assets is not tiny compared with the number of days.
    """
    clean = returns.dropna()
    if shrink:
        matrix = LedoitWolf().fit(clean.values).covariance_
    else:
        matrix = np.cov(clean.values, rowvar=False)
    return pd.DataFrame(matrix * TRADING_DAYS, index=returns.columns, columns=returns.columns)


def check_feasible(
    sectors: pd.Series | None, n_assets: int, max_weight: float, sector_floor: float
) -> None:
    """Raise a clear error if the constraints cannot all hold at once."""
    if n_assets * max_weight < 1.0 - 1e-12:
        raise ValueError(
            f"{n_assets} assets x {max_weight:.0%} cap = {n_assets * max_weight:.0%}, "
            "which cannot add up to 100%"
        )
    if sectors is None or sector_floor <= 0:
        return
    counts = sectors.value_counts()
    if len(counts) * sector_floor > 1.0 + 1e-12:
        raise ValueError(f"{len(counts)} sector floors of {sector_floor:.0%} add up to more than 100%")
    too_small = counts[counts * max_weight < sector_floor - 1e-12]
    if len(too_small):
        raise ValueError(f"sectors {list(too_small.index)} cannot reach the floor under the cap")


def mean_variance(
    mu: pd.Series,
    cov: pd.DataFrame,
    sectors: pd.Series | None = None,
    max_weight: float = 0.10,
    sector_floor: float = 0.02,
    risk_aversion: float = 2.5,
) -> pd.Series:
    """Long-only mean-variance weights with a name cap and sector floors.

    ``max_weight=1.0`` and ``sector_floor=0`` give the plain long-only
    optimum, useful to show how concentrated an unconstrained answer is.
    """
    assets = cov.index
    mu_v = mu.reindex(assets).values
    sigma = cov.values
    n = len(assets)
    if sectors is not None:
        sectors = sectors.reindex(assets)
    check_feasible(sectors, n, max_weight, sector_floor)

    def objective(w: np.ndarray) -> float:
        return -(mu_v @ w - 0.5 * risk_aversion * w @ sigma @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return -(mu_v - risk_aversion * sigma @ w)

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}]
    if sectors is not None and sector_floor > 0:
        for sector in sectors.unique():
            mask = (sectors == sector).values.astype(float)
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, m=mask: m @ w - sector_floor,
                    "jac": lambda w, m=mask: m,
                }
            )

    result = minimize(
        objective,
        x0=np.full(n, 1.0 / n),
        jac=gradient,
        bounds=[(0.0, max_weight)] * n,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"optimizer did not converge: {result.message}")
    weights = np.clip(result.x, 0.0, max_weight)
    weights[weights < 1e-6] = 0.0
    weights /= weights.sum()
    return pd.Series(weights, index=assets, name="weight")


def portfolio_stats(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Expected return, volatility and their ratio for one set of weights."""
    w = weights.reindex(cov.index).fillna(0.0).values
    exp_ret = float(mu.reindex(cov.index).values @ w)
    vol = float(np.sqrt(w @ cov.values @ w))
    return pd.Series(
        {
            "expected_return": exp_ret,
            "volatility": vol,
            "return_to_vol": exp_ret / vol,
            "names_held": int((w > 1e-6).sum()),
            "largest_weight": float(w.max()),
        }
    )


def sector_weights(weights: pd.Series, sectors: pd.Series) -> pd.Series:
    """Sum of weights per sector, largest first."""
    return weights.groupby(sectors.reindex(weights.index)).sum().sort_values(ascending=False)
