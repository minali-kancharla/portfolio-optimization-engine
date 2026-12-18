# Portfolio Optimization Engine

## What It Does and Doesn't Claim
This project implements a walk-forward portfolio optimization and backtesting engine across five tickers: AAPL, MSFT, NVDA, AMZN, and GOOGL. It evaluates four strategies side by side: `equal_weight` (`1/N`), `min_variance`, `max_sharpe_uncapped`, and `max_sharpe_cap_0.4`. This codebase makes no claim of out-of-sample alpha or superiority over `1/N`. This is an educational project, not investment advice.

## Setup
Clone the repository locally with `git clone https://github.com/minali-kancharla/portfolio-optimization-engine.git` and run `cd portfolio-optimization-engine`. Create and activate a Python 3.12 virtual environment using `python3.12 -m venv .venv`, then run `source .venv/bin/activate`. Install the package in editable mode with development and notebook extras via `pip install -e ".[dev,notebook]"` (or pin exact result versions with `requirements-lock.txt` if present). Finally, run `python -m pytest -q` to verify that setup succeeded.

## How to Reproduce
The download scripts require an internet connection. Because `data/` and `results/` are git-ignored, running these steps on a fresh clone creates them locally.

```bash
python scripts/download_data.py
python scripts/download_risk_free.py
python scripts/run_backtest.py
python scripts/make_backtest_plots.py
python scripts/make_frontier_plot.py
python scripts/build_results_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
```

A single run script (`scripts/run_all.py`) will replace this manual sequence next.

## Method
Daily simple returns and sample return moments are annualized using mean ×252 and covariance ×252 across lookback windows of `252`, `504` (primary), and `756` observations. Portfolios are solved with long-only weights via SLSQP under monthly rebalancing with intra-period drift and turnover tracking. When no portfolio has positive expected excess return (tangency undefined, matching the `NoTangencyPortfolioError` condition in `optimizer.py`), the optimizer falls back to minimum variance. Risk-free rate alignment uses each date's latest observation strictly before that date within a 7-day staleness limit, scaled to a daily rate, while cumulative wealth curves anchor at `1.0` on the calendar day (not a trading day) before the first return.

## Results
Cumulative wealth curves and efficient frontier figures are committed under `docs/figures/` so readers can inspect key visuals immediately on GitHub:

![Lookback 504 Wealth Curves (Log Scale)](docs/figures/lb504_wealth_log.png)

![Efficient Frontier](docs/figures/efficient_frontier.png)

*In-sample frontier (full period, constant risk-free rate), shown for illustration.*

Paired circular block bootstrap 90% confidence intervals (5th–95th percentiles) for Sharpe ratio differences relative to `equal_weight` (`1/N`) are included in the analysis; at the time of writing, all intervals include zero (see the notebook for the current verdicts). For full tables, diagnostics, and rendered outputs without running code locally, see [notebooks/results.ipynb](notebooks/results.ipynb).

## Limitations
Known limitations: the five tickers (`AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`) are hindsight-selected, and the out-of-sample evaluation window is short. Results depend on lookback window length and sample end date, and sample expected returns are noisy while asset correlations are high. The backtest models zero transaction costs, and Yahoo's adjusted prices can be revised, so a fresh download may not match the saved SHA-256 manifest and results can shift. The frontier script uses a constant risk-free rate while the backtest uses the historical series. Results reproduce to about 1e-8 across machines and library versions, not bit-for-bit. Finally, the two fallbacks at lookback `252` (rebalances at the end of Dec 2022 and Jan 2023) come from trailing windows dominated by the 2022 selloff.
