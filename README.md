# Portfolio Optimization & Risk Analysis Engine

A Python project that studies long-only mean-variance (Markowitz) portfolios of
five U.S. equities (AAPL, MSFT, NVDA, AMZN, GOOGL). It estimates returns and
covariances from daily data, builds an efficient frontier, finds the
maximum-Sharpe portfolio, and compares optimized portfolios with an
equal-weighted benchmark.

**Status:** under development. Environment and configuration are set up; the
data and returns code is next.

This is an educational project and **not investment advice.**

## Setup

Requires Python 3.10 or newer (developed on 3.12).

```bash
git clone git@github.com:minali-kancharla/portfolio-optimization-engine.git
cd portfolio-optimization-engine
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e ".[dev]"
```

## Run the tests

```bash
python -m pytest
```

## Method (summary)

- Daily simple returns from split- and dividend-adjusted prices
- Sample mean and covariance, annualized with 252 trading days
- Risk-free rate: 3-month Treasury yield (FRED series DGS3MO)
- Constraints: weights are non-negative and sum to 1
- Performance claims use held-out (walk-forward) returns only

## Limitations

- The five stocks were chosen with hindsight, so results describe this basket
  and not a strategy that could have been followed in advance.
- Estimated means are noisy, and optimized weights are sensitive to them.