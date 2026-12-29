# core-satellite-portfolio

[![CI](https://github.com/caramariom/core-satellite-portfolio/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/caramariom/core-satellite-portfolio/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reproducible portfolio research in Python: a Black-Litterman core-satellite portfolio, optimized under
risk limits and tested walk-forward, packaged as five Jupyter notebooks that build from one conda
file and run end to end in CI on Linux and macOS.

> **Education only, not investment advice.** This is a teaching version on a frozen 2014-2024 price
> snapshot. Past results do not predict future ones.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [How it works](#how-it-works)
3. [Quick start with conda](#quick-start-with-conda)
4. [Alternative: venv and pip](#alternative-venv-and-pip)
5. [Working with Jupyter](#working-with-jupyter)
6. [Repository settings explained](#repository-settings-explained)
7. [Project layout](#project-layout)
8. [Reproducibility notes](#reproducibility-notes)
9. [Disclaimer and license](#disclaimer-and-license)

## Results at a glance

Walk-forward backtest, January 2018 to December 2024 (84 monthly rebalances, 1,761 trading days),
after 10 bps trading costs. Equal weight holds the same 33 names at 1/33 each, rebalanced on the same
dates. Sharpe and Sortino use a 0% cash rate.

| | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Worst month |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strategy** | 14.8% | 18.3% | 0.85 | 0.99 | -32.7% | -9.4% |
| Equal weight (same 33 names) | 14.8% | 18.3% | 0.85 | 1.01 | -33.5% | -10.7% |
| SPY | 13.7% | 19.5% | 0.76 | 0.92 | -33.7% | -12.5% |

![Growth of $1, strategy vs equal weight vs SPY, 2018 to 2024](docs/img/equity_curve.png)

![Sector weights at each monthly rebalance, 2018 to 2024](docs/img/weights.png)

**What the numbers say.**

* **Versus SPY:** +1.0 pt of CAGR a year with 1.2 pts less volatility, and a 7.3 pt smaller loss in
  the 2022 rate shock (-17.2% vs -24.5%). Most of that edge also shows up in equal weight, so it comes
  from the universe, not the method.
* **Versus equal weight, the honest benchmark:** return and Sharpe are a tie (14.75% vs 14.83%,
  0.845 vs 0.846). The optimizer's value is on the downside: the max drawdown is 0.8 pt shallower and
  the worst month 1.3 pts smaller. It earned that with 21.8% average monthly turnover, which cost
  1.9% of capital in trading over seven years.
* **Survivorship bias:** the 33 names were picked in hindsight, so the strategy and equal-weight
  results both look better than a real-time investor could have done. Notebook 01 explains why.

Every figure comes from notebook 04 (headline table, charts) and notebook 05 (drawdown episodes,
CVaR). Rerun them with `make run` and you get the same numbers.

## How it works

The notebooks tell the story in order. The math lives in a small tested package, `src/coresat/`, that
the notebooks import, so every result can be checked by `pytest` and not only by eye.

```mermaid
flowchart LR
    D[("data/sample prices<br/>frozen snapshot")] --> N1["01 Universe and data checks"]
    N1 --> N2["02 Black-Litterman views"]
    N2 --> N3["03 MVO with 10% cap<br/>and sector floors"]
    N3 --> N4["04 Walk-forward backtest"]
    N4 --> N5["05 Stress tests"]
    N4 --> R["Charts shown in README"]
    subgraph CI ["GitHub Actions on every push and pull request"]
        T["pytest on src/coresat"] --> X["nbmake runs all five notebooks"]
    end
    N5 -.-> CI
```

| Notebook | What it does | Key output |
| --- | --- | --- |
| [01 · Universe and data checks](notebooks/01_universe_and_data.ipynb) | Loads 33 US large caps (3 per GICS sector) plus SPY and stops the run if it finds gaps, unadjusted splits or stale prices. | Quality report; within-sector vs across-sector correlation |
| [02 · Black-Litterman views](notebooks/02_black_litterman_views.ipynb) | Ledoit-Wolf covariance, an equal-weight implied prior, and one systematic view: the 6 strongest 12-1 momentum names beat the 6 weakest by 3% a year. | Prior vs posterior expected returns |
| [03 · MVO with caps and sector floors](notebooks/03_mvo_caps_and_sector_floors.ipynb) | Mean-variance optimization four ways: historical means vs Black-Litterman, each with and without a 10% name cap and a 2% sector floor. | Shows why raw historical means pile into a few names |
| [04 · Walk-forward backtest](notebooks/04_walk_forward_backtest.ipynb) | Repeats 02 and 03 at every month end using only prices known at that close, holds the weights until the next month end and charges 10 bps per unit of turnover. | Headline table and both README charts |
| [05 · Stress tests](notebooks/05_stress_tests.ipynb) | Drawdown episodes, one-day VaR and CVaR, hypothetical sector shocks and a sensitivity table that changes one setting at a time. | Shows which settings actually move the result |

Stress results from notebook 05, measured from SPY's peak to its trough in each episode:

| Episode | Strategy | Equal weight | SPY |
| --- | ---: | ---: | ---: |
| Q4 2018 sell-off | -16.4% | -15.2% | -19.3% |
| COVID crash | -32.7% | -33.5% | -33.7% |
| 2022 rate shock | -17.2% | -18.5% | -24.5% |
| 2023 bank stress | -2.1% | -1.9% | -1.9% |

One-day CVaR 95% (the average loss on the worst 5% of days): strategy 2.73%, equal weight 2.74%,
SPY 2.99%.

All strategy settings live in one place, `StrategyConfig` in
[`src/coresat/backtest.py`](src/coresat/backtest.py). They were chosen before the first backtest ran
and were not tuned to it.

### How the full engine goes further

This repository is the teaching version of a larger private engine. The full engine is described here
in words only. No code, parameters or holdings from it are in this repository.

* **Nested Clusters Optimization (NCO):** groups assets by correlation, optimizes inside each cluster,
  then allocates across clusters, so one noisy estimate cannot steer the whole portfolio.
* **Covariance denoising:** separates signal from noise in the correlation matrix before it reaches the
  optimizer, so weights are steadier from month to month.
* **CVaR limits:** caps expected shortfall directly instead of volatility alone, aiming at the tail
  losses that notebook 05 measures here.
* **Compliance gate:** automated checks that every proposed portfolio must pass (data freshness,
  position and sector limits, quality checks on the backtest) before it can be used.
* **Automated nightly runs:** the notebooks run unattended every trading evening on a dedicated
  machine, priced on the previous close by design so no decision can see data from its own day. A
  second machine runs candidate changes in shadow mode before they are promoted.

## Quick start with conda

Conda is the recommended path: it installs compiled numeric libraries (numpy, scipy, scikit-learn)
already built for your machine.

```mermaid
flowchart TD
    A["git clone core-satellite-portfolio"] --> B{"Pick an environment"}
    B -->|"Recommended"| C["conda env create -f environment.yml"]
    B -->|"Lightweight"| D["python3.11 -m venv .venv<br/>pip install -r requirements.txt"]
    C --> E["conda activate coresat-demo"]
    D --> F["source .venv/bin/activate"]
    E --> G["python -m ipykernel install --user --name coresat-demo"]
    F --> G
    G --> H{"How to run"}
    H -->|"Interactive"| I["jupyter lab"]
    H -->|"Batch"| J["make run (papermill)"]
    I --> K["notebooks 01 to 05"]
    J --> K
    K --> L[("outputs/: executed notebooks")]
```

You need [Miniforge](https://github.com/conda-forge/miniforge) or Anaconda, Git, and `make` (built
into macOS and Linux).

```bash
git clone https://github.com/caramariom/core-satellite-portfolio.git
cd core-satellite-portfolio
conda env create -f environment.yml
conda activate coresat-demo
pip install --no-deps -e .
```

Or do all of that, plus the Jupyter kernel, with one command:

```bash
make env
```

Then check that everything works:

```bash
make test             # 28 unit tests in tests/
make test-notebooks   # runs all five notebooks top to bottom
```

Run `make help` to see every shortcut.

**Good habits this setup follows:**

* **One channel, strict priority.** `environment.yml` uses only conda-forge, with `nodefaults` so
  conda never mixes in packages from another channel. To get the same behavior everywhere, run once:
  `conda config --set channel_priority strict`.
* **A dedicated env name**, `coresat-demo`, so this project never changes any other environment on
  your machine. `make env-remove` deletes it and nothing else.
* **Update safely** after `environment.yml` changes: `conda env update -f environment.yml --prune`
  (or run `make env` again). `--prune` removes packages that are no longer listed.

## Alternative: venv and pip

Pick this if you already have Python 3.11 and want something small. `requirements.txt` holds the same
pins as `environment.yml`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --user --name coresat-demo --display-name "Python (coresat-demo)"
pytest
```

The `make` shortcuts assume the conda env, so in a venv call the tools directly: `pytest`,
`pytest --nbmake notebooks/`, `jupyter lab`.

| Choose | When |
| --- | --- |
| **conda** | You want compiled numeric libraries solved for you, or you are on a new machine |
| **venv** | You already have Python 3.11 and want a smaller, pip-only install |

## Working with Jupyter

* **Kernel.** `make env` (or `make kernel`) registers the env so JupyterLab lists it as
  **Python (coresat-demo)**. Pick that kernel when you open a notebook.
* **Interactive.** `make lab` opens JupyterLab inside the env. Start with notebook 01 and go in order.
* **Headless.** `make run` executes all five notebooks with
  [papermill](https://papermill.readthedocs.io/) and writes the executed copies to
  `outputs/notebooks/`. Every notebook has a parameter cell, so you can change the window:

  ```bash
  make run START_DATE=2019-01-01 END_DATE=2023-12-31
  ```

  The risk model needs about three years of earlier prices, and the snapshot starts in 2014, so keep
  `START_DATE` at 2018-01-01 or later.
* **Outputs are stripped before every commit.** The `nbstripout` hook removes cell outputs and
  execution counts, so a pull request shows code changes only. The charts in this README come from
  `docs/img/`, which notebook 04 regenerates on each run.
* **Same numbers every time.** The first cell of each notebook prints the package versions and fixes
  the random seed.

## Repository settings explained

| Setting | Where | What it does | Why it matters |
| --- | --- | --- | --- |
| Environment files | `environment.yml`, `requirements.txt` | Pin Python 3.11 and the main libraries for conda and for pip | Anyone can rebuild the same setup |
| Lock file (optional) | `make lock` → `conda-lock.yml` | Freezes the exact solved versions for macOS (Apple silicon) and Linux | A rebuild a year from now gets identical packages |
| pre-commit hooks | `.pre-commit-config.yaml` | Before each commit: file hygiene, `nbstripout`, `ruff` lint and format (notebooks included) | Problems are caught on your machine before they reach GitHub |
| CI workflow | `.github/workflows/ci.yml` | On every push to `main` and every pull request: builds the conda env on Ubuntu and macOS, runs the unit tests and executes every notebook, plus a separate pre-commit job | The green badge at the top proves the environment and notebooks work |
| Dependabot | `.github/dependabot.yml` | Opens a pull request once a month when a GitHub Action used in CI has a newer version | CI never runs on stale actions |
| Secrets | none | The demo reads only the committed sample data | No API key to leak |
| License | `LICENSE` | MIT | Anyone can read, run and reuse the code |

To turn the hooks on in your own clone, run `make hooks` once. To run them on every file by hand, run
`make lint`.

## Project layout

```text
core-satellite-portfolio/
├── README.md                     # this page
├── environment.yml               # conda env (top-level pins)
├── requirements.txt              # venv / pip alternative, same pins
├── pyproject.toml                # installs src/coresat; ruff and pytest settings
├── Makefile                      # make env | lab | run | test | test-notebooks | lint | hooks | lock
├── .pre-commit-config.yaml       # file hygiene, nbstripout, ruff
├── .github/
│   ├── workflows/ci.yml          # builds the env, runs tests and every notebook
│   └── dependabot.yml            # monthly updates for GitHub Actions
├── notebooks/
│   ├── 01_universe_and_data.ipynb
│   ├── 02_black_litterman_views.ipynb
│   ├── 03_mvo_caps_and_sector_floors.ipynb
│   ├── 04_walk_forward_backtest.ipynb
│   └── 05_stress_tests.ipynb
├── src/coresat/                  # data.py, views.py, optimize.py, backtest.py, plots.py
├── tests/                        # pytest for src/coresat (28 tests)
├── scripts/build_sample_data.py  # rebuilds the sample snapshot (optional)
├── data/sample/                  # frozen prices (parquet) and the 33-name universe
├── docs/img/                     # charts used in this README
├── LICENSE                       # MIT
└── .gitignore                    # outputs/, .venv/, .ipynb_checkpoints/, .env
```

## Reproducibility notes

* **Frozen data.** `data/sample/prices.parquet` holds daily adjusted closes for the 33 names plus SPY,
  2 Jan 2014 to 31 Dec 2024 (2,768 trading days), from Yahoo Finance's public data. It is committed,
  so the notebooks run offline, in CI and with no API key. See
  [`data/sample/README.md`](data/sample/README.md) for the source and the list of names.
  `make data` downloads it again, though Yahoo can revise history slightly.
* **Fixed window.** The backtest runs 2018 to 2024; 2014 to 2017 is warm-up history only.
* **No look-ahead.** Each monthly decision sees only prices up to that close, and
  `tests/test_backtest.py` checks this directly.
* **Pinned versions** in `environment.yml` and `requirements.txt`; `make lock` freezes the full solve.
* **Seeded.** The first cell of every notebook sets the random seed and prints the versions in use.

## Disclaimer and license

This project is for education only. It is not investment advice, and nothing in it is a
recommendation to buy or sell any security. The results are historical and carry survivorship bias.

Code released under the [MIT License](LICENSE).
