"""Walk-forward backtest, performance metrics and stress tests.

Walk-forward means: at each month end, use only the prices known at that
close to choose weights, hold them (letting them drift with prices) until the
next month end, then repeat. No future data ever reaches a decision, which is
the single most common bug in amateur backtests. ``tests/test_backtest.py``
checks this directly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from coresat.data import TRADING_DAYS, to_returns
from coresat.optimize import estimate_covariance, mean_variance
from coresat.views import black_litterman, implied_returns, momentum_view


@dataclass(frozen=True)
class StrategyConfig:
    """Every knob of the teaching strategy in one place."""

    lookback: int = 756  # days of history for the covariance (about 3 years)
    max_weight: float = 0.10  # cap per name
    sector_floor: float = 0.02  # minimum per sector
    risk_aversion: float = 2.5  # delta, used for the prior and the optimizer
    tau: float = 0.05  # uncertainty of the prior
    view_confidence: float = 0.5  # 0.5 = the view counts as much as the prior
    momentum_names: int = 6  # size of the winner and loser baskets
    momentum_spread: float = 0.03  # winners beat losers by 3% a year
    cost_bps: float = 10.0  # trading cost per unit of turnover, in basis points

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class BacktestResult:
    returns: pd.Series  # daily portfolio returns, after costs
    weights: pd.DataFrame  # target weights at each rebalance date
    turnover: pd.Series  # sum of |trade| at each rebalance date


def rebalance_dates(index: pd.DatetimeIndex, start: str, end: str) -> pd.DatetimeIndex:
    """Month-end trading days, starting with the last trading day before ``start``.

    Weights chosen at that first close earn returns from ``start`` onward.
    """
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    before = index[index < start_ts]
    if len(before) == 0:
        raise ValueError(f"no price history before {start}")
    month_ends = index.to_series().groupby(index.to_period("M")).last()
    month_ends = pd.DatetimeIndex(month_ends.values)
    dates = month_ends[(month_ends >= before[-1]) & (month_ends < end_ts)]
    return dates.union(pd.DatetimeIndex([before[-1]]))


def estimate_inputs(history: pd.DataFrame, config: StrategyConfig = StrategyConfig()) -> dict:
    """Covariance -> neutral equal-weight prior -> momentum view -> posterior.

    ``history`` must hold only prices known on the decision date. Returns a
    dict with ``cov``, ``prior``, ``P``, ``Q``, ``mu`` and ``cov_post``, so the
    notebooks can show every intermediate step.
    """
    returns = to_returns(history.iloc[-(config.lookback + 1) :])
    cov = estimate_covariance(returns)
    reference = pd.Series(1.0 / len(cov), index=cov.index)
    prior = implied_returns(cov, reference, config.risk_aversion)
    P, Q = momentum_view(history, n=config.momentum_names, spread=config.momentum_spread)
    mu, cov_post = black_litterman(
        cov, prior, P, Q, tau=config.tau, confidence=config.view_confidence
    )
    return {"cov": cov, "prior": prior, "P": P, "Q": Q, "mu": mu, "cov_post": cov_post}


def target_weights(
    history: pd.DataFrame, sectors: pd.Series, config: StrategyConfig = StrategyConfig()
) -> pd.Series:
    """One rebalance: estimate the inputs, then optimize with the cap and sector floors."""
    inputs = estimate_inputs(history, config)
    return mean_variance(
        inputs["mu"],
        inputs["cov_post"],
        sectors,
        max_weight=config.max_weight,
        sector_floor=config.sector_floor,
        risk_aversion=config.risk_aversion,
    )


def simulate(
    returns: pd.DataFrame, schedule: pd.DataFrame, end: str, cost_bps: float = 10.0
) -> BacktestResult:
    """Hold each row of ``schedule`` from its date until the next one.

    Weights drift with prices between rebalances. Trading cost is
    ``turnover x cost_bps`` and is charged on the first day of each period.
    """
    end_ts = pd.Timestamp(end)
    dates = list(schedule.index)
    daily, turnover = [], {}
    drifted = pd.Series(0.0, index=schedule.columns)
    for i, date in enumerate(dates):
        stop = dates[i + 1] if i + 1 < len(dates) else end_ts
        period = returns.loc[(returns.index > date) & (returns.index <= stop), schedule.columns]
        if period.empty:
            continue
        target = schedule.loc[date]
        turnover[date] = float((target - drifted).abs().sum())
        growth = (1.0 + period.fillna(0.0)).cumprod()
        value = growth.values @ target.values
        period_ret = pd.Series(value, index=period.index) / np.r_[1.0, value[:-1]] - 1.0
        period_ret.iloc[0] -= turnover[date] * cost_bps / 1e4
        daily.append(period_ret)
        drifted = target * growth.iloc[-1] / value[-1]
    return BacktestResult(
        returns=pd.concat(daily).rename("portfolio"),
        weights=schedule,
        turnover=pd.Series(turnover, name="turnover"),
    )


def walk_forward(
    prices: pd.DataFrame,
    sectors: pd.Series,
    start: str,
    end: str,
    config: StrategyConfig = StrategyConfig(),
) -> BacktestResult:
    """Run the strategy month by month over ``start`` to ``end``."""
    schedule = {}
    for date in rebalance_dates(prices.index, start, end):
        history = prices.loc[:date]
        if len(history) < config.lookback + 1:
            raise ValueError(f"{date.date()}: need {config.lookback + 1} days of history")
        schedule[date] = target_weights(history, sectors, config)
    schedule = pd.DataFrame(schedule).T
    return simulate(to_returns(prices), schedule, end, config.cost_bps)


def equal_weight(
    prices: pd.DataFrame, start: str, end: str, cost_bps: float = 10.0
) -> BacktestResult:
    """Benchmark: every name at 1/n, rebalanced on the same month-end dates."""
    dates = rebalance_dates(prices.index, start, end)
    n = prices.shape[1]
    schedule = pd.DataFrame(1.0 / n, index=dates, columns=prices.columns)
    return simulate(to_returns(prices), schedule, end, cost_bps)


def drawdown(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Fall from the running peak of the growth of $1 (0 = at a new high)."""
    wealth = (1.0 + returns).cumprod()
    return wealth / wealth.cummax() - 1.0


def performance_summary(returns: pd.DataFrame | pd.Series, risk_free: float = 0.0) -> pd.DataFrame:
    """Headline metrics per column. ``risk_free`` is an annual cash rate (default 0%)."""
    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    rows = {}
    for name, r in frame.items():
        r = r.dropna()
        excess = r - risk_free / TRADING_DAYS
        years = len(r) / TRADING_DAYS
        cagr = (1.0 + r).prod() ** (1.0 / years) - 1.0
        vol = r.std() * np.sqrt(TRADING_DAYS)
        downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
        max_dd = drawdown(r).min()
        monthly = (1.0 + r).groupby(r.index.to_period("M")).prod() - 1.0
        rows[name] = {
            "CAGR": cagr,
            "volatility": vol,
            "Sharpe": excess.mean() * TRADING_DAYS / vol,
            "Sortino": excess.mean() * TRADING_DAYS / downside if downside > 0 else np.nan,
            "max_drawdown": max_dd,
            "Calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
            "worst_month": monthly.min(),
            "years": years,
        }
    return pd.DataFrame(rows).T


# --- stress tests -----------------------------------------------------------

EPISODES = {
    "Q4 2018 sell-off": ("2018-09-21", "2018-12-24"),
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 rate shock": ("2022-01-03", "2022-10-12"),
    "2023 bank stress": ("2023-03-08", "2023-03-17"),
}


def episode_returns(
    returns: pd.DataFrame, episodes: dict[str, tuple[str, str]] = EPISODES
) -> pd.DataFrame:
    """Total return of each column over each historical episode (peak to trough of SPY)."""
    rows = {}
    for label, (start, end) in episodes.items():
        window = returns.loc[(returns.index > pd.Timestamp(start)) & (returns.index <= pd.Timestamp(end))]
        rows[label] = (1.0 + window).prod() - 1.0
    return pd.DataFrame(rows).T


def var_cvar(returns: pd.DataFrame, levels: tuple[float, ...] = (0.95, 0.99)) -> pd.DataFrame:
    """Historical one-day Value at Risk and Expected Shortfall (CVaR), as losses."""
    out = {}
    for level in levels:
        cutoff = returns.quantile(1.0 - level)
        tail = returns.where(returns.le(cutoff))
        out[f"VaR {level:.0%}"] = -cutoff
        out[f"CVaR {level:.0%}"] = -tail.mean()
    return pd.DataFrame(out)


def sector_shock(weights: pd.Series, sectors: pd.Series, shocks: dict[str, float]) -> float:
    """Portfolio return if each sector in ``shocks`` moves by that amount (others flat)."""
    move = sectors.reindex(weights.index).map(shocks).fillna(0.0)
    return float((weights * move).sum())
