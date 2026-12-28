"""Charts for the notebooks and the README (matplotlib only).

Every function returns the matplotlib Figure, so a notebook can show it and
``save_figure`` can write it to ``docs/img/`` for the README.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from coresat.backtest import drawdown
from coresat.data import repo_root

# One fixed colour per series, so the same line looks the same everywhere.
SERIES_COLORS = {
    "strategy": "#1f4e79",
    "equal_weight": "#7f7f7f",
    "SPY": "#c55a11",
}
SECTOR_COLORS = {
    "Information Technology": "#1f77b4",
    "Communication Services": "#aec7e8",
    "Consumer Discretionary": "#ff7f0e",
    "Consumer Staples": "#ffbb78",
    "Health Care": "#2ca02c",
    "Financials": "#98df8a",
    "Industrials": "#d62728",
    "Energy": "#8c564b",
    "Utilities": "#9467bd",
    "Real Estate": "#c5b0d5",
    "Materials": "#e377c2",
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.titleweight": "bold",
    }
)


def _color(name: str) -> str | None:
    return SERIES_COLORS.get(name)


def equity_curves(returns: pd.DataFrame, title: str = "Growth of $1") -> plt.Figure:
    """Growth of $1 for each column, on a log scale so equal % moves look equal."""
    wealth = (1.0 + returns).cumprod()
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, series in wealth.items():
        ax.plot(
            series.index, series.values, label=f"{name} (${series.iloc[-1]:.2f})", color=_color(name), lw=1.8
        )
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    ticks = [t for t in (0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if low <= t <= high]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"${y:.2f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("value of $1 (log scale)")
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    return fig


def drawdowns(returns: pd.DataFrame, title: str = "Drawdown from previous peak") -> plt.Figure:
    dd = drawdown(returns)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for name, series in dd.items():
        ax.plot(series.index, series.values * 100, label=name, color=_color(name), lw=1.2)
    ax.set_ylabel("%")
    ax.set_title(title)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    return fig


def sector_weights_over_time(
    weights: pd.DataFrame, sectors: pd.Series, title: str = "Target weights by sector"
) -> plt.Figure:
    """Stacked area of sector weights at each rebalance date."""
    by_sector = weights.T.groupby(sectors.reindex(weights.columns)).sum().T
    order = [s for s in SECTOR_COLORS if s in by_sector.columns]
    by_sector = by_sector[order] * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stackplot(
        by_sector.index,
        by_sector.T.values,
        labels=order,
        colors=[SECTOR_COLORS[s] for s in order],
        alpha=0.9,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of portfolio")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def weight_bars(weights: pd.DataFrame, sectors: pd.Series, title: str = "Weights") -> plt.Figure:
    """Side-by-side bars, one group per name, coloured legend per column."""
    order = weights.assign(_s=sectors.reindex(weights.index)).sort_values(["_s"]).index
    fig, ax = plt.subplots(figsize=(11, 4))
    (weights.loc[order] * 100).plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("% of portfolio")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def prior_vs_posterior(prior: pd.Series, posterior: pd.Series, title: str = "Expected returns") -> plt.Figure:
    frame = pd.DataFrame({"prior": prior, "posterior": posterior}).sort_values("posterior") * 100
    fig, ax = plt.subplots(figsize=(11, 4))
    frame.plot.bar(ax=ax, width=0.8, color=["#bfbfbf", "#1f4e79"])
    ax.set_ylabel("% per year")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, name: str, folder: Path | None = None) -> Path:
    """Write ``fig`` as ``docs/img/<name>.png`` (or into ``folder``)."""
    folder = folder or repo_root() / "docs" / "img"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    return path
