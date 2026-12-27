"""Black-Litterman: blend a neutral prior with explicit views.

All returns and covariances here are annualized.

The recipe:

1. Start from a neutral *prior*: the returns that would make a reference
   portfolio optimal for an investor with risk aversion ``delta``
   (``pi = delta * Sigma @ w_ref``). This is "reverse optimization".
2. State *views* as ``P @ mu = Q``: each row of ``P`` is a portfolio, each
   entry of ``Q`` the return you expect from it.
3. Blend the two, weighting each view by how confident you are in it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def implied_returns(
    cov: pd.DataFrame, weights: pd.Series, risk_aversion: float = 2.5
) -> pd.Series:
    """Reverse-optimized equilibrium returns ``pi = delta * Sigma @ w``."""
    weights = weights.reindex(cov.index).fillna(0.0)
    return pd.Series(risk_aversion * cov.values @ weights.values, index=cov.index, name="prior")


def momentum_scores(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.Series:
    """12-1 momentum: return over the past ``lookback`` days, skipping the last ``skip``.

    Skipping the most recent month is the textbook way to avoid short-term
    reversal. Uses only prices up to the last row, so there is no look-ahead.
    """
    if len(prices) < lookback + 1:
        raise ValueError(f"need at least {lookback + 1} rows of prices, got {len(prices)}")
    end = prices.iloc[-1 - skip]
    start = prices.iloc[-1 - lookback]
    return (end / start - 1.0).rename("momentum")


def relative_view(
    assets: pd.Index, winners: list[str], losers: list[str], spread: float
) -> tuple[pd.DataFrame, pd.Series]:
    """One view: an equal-weight basket of ``winners`` beats ``losers`` by ``spread`` a year."""
    row = pd.Series(0.0, index=assets)
    row[winners] = 1.0 / len(winners)
    row[losers] = -1.0 / len(losers)
    label = f"{len(winners)} winners beat {len(losers)} losers"
    return row.to_frame(label).T, pd.Series([spread], index=[label], name="Q")


def momentum_view(
    prices: pd.DataFrame, n: int = 6, spread: float = 0.03, lookback: int = 252, skip: int = 21
) -> tuple[pd.DataFrame, pd.Series]:
    """The systematic view used in the backtest.

    "The ``n`` names with the strongest 12-1 momentum will beat the ``n``
    weakest by ``spread`` per year." Returns ``(P, Q)``.
    """
    scores = momentum_scores(prices, lookback, skip).sort_values(ascending=False)
    winners = list(scores.index[:n])
    losers = list(scores.index[-n:])
    return relative_view(prices.columns, winners, losers, spread)


def black_litterman(
    cov: pd.DataFrame,
    prior: pd.Series,
    P: pd.DataFrame | None = None,
    Q: pd.Series | None = None,
    tau: float = 0.05,
    confidence: float = 0.5,
) -> tuple[pd.Series, pd.DataFrame]:
    """Posterior expected returns and covariance.

    ``confidence`` (0 to 1) sets the view uncertainty ``Omega`` relative to
    the prior uncertainty of the view portfolio:
    ``Omega = diag(P tau Sigma P') * (1 / confidence - 1)``.
    At 0.5 a view counts as much as the prior; at 1.0 it holds exactly.

    The formula is written so that ``Omega`` is never inverted, which keeps
    ``confidence = 1`` well defined.
    """
    if not 0.0 < confidence <= 1.0:
        raise ValueError("confidence must be in (0, 1]")
    sigma = cov.values
    pi = prior.reindex(cov.index).values
    if P is None or len(P) == 0:
        return pd.Series(pi, index=cov.index, name="posterior"), cov.copy()

    p = P.reindex(columns=cov.index).fillna(0.0).values
    q = Q.values
    tau_sigma = tau * sigma
    view_var = p @ tau_sigma @ p.T
    omega = np.diag(np.diag(view_var)) * (1.0 / confidence - 1.0)
    gain = tau_sigma @ p.T @ np.linalg.inv(view_var + omega)

    mu = pi + gain @ (q - p @ pi)
    posterior_cov = sigma + tau_sigma - gain @ p @ tau_sigma
    return (
        pd.Series(mu, index=cov.index, name="posterior"),
        pd.DataFrame(posterior_cov, index=cov.index, columns=cov.index),
    )
