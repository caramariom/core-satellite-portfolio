"""coresat: teaching version of a core-satellite portfolio engine.

The notebooks in ``notebooks/`` tell the story; the logic lives here so it
can be tested:

* ``coresat.data``     load the frozen sample and check its quality
* ``coresat.views``    Black-Litterman prior, views and posterior
* ``coresat.optimize`` covariance and mean-variance with caps and sector floors
* ``coresat.backtest`` walk-forward backtest, metrics and stress tests
* ``coresat.plots``    charts for the notebooks and the README

Education only. Not investment advice.
"""

from __future__ import annotations

import platform
import random
from importlib.metadata import PackageNotFoundError, version

import numpy as np

__version__ = "0.1.0"

_REPORTED = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow"]


def show_environment(seed: int = 42) -> None:
    """Print the versions that matter for reproducing results, and set the seed.

    Nothing in the teaching strategy is random, but seeding is a habit worth
    keeping: anything added later (bootstraps, simulations) stays repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- seeds the legacy global generator many libraries still use
    print(f"python       {platform.python_version()}")
    for package in _REPORTED:
        try:
            print(f"{package:<12} {version(package)}")
        except PackageNotFoundError:
            print(f"{package:<12} not installed")
    print(f"coresat      {__version__}")
    print(f"random seed  {seed}")
