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

## Key Findings & Limitations

- **Sensitivity to lookback and period:** Walk-forward results vary across lookbacks (`252`, `504`, `756`) and sample windows, with no consistent out-of-sample advantage over `equal_weight` (`1/N`).
- **Selection and survivorship bias:** The asset universe was chosen with hindsight, so all strategies benefit from selection and survivorship.
- **Short out-of-sample windows:** Out-of-sample windows span roughly 2 to 4 years, leaving wide sampling uncertainty.
- **Correlation limits diversification:** High correlations across assets limit the volatility reduction from minimum-variance optimization.
- **Constant risk-free rate look-ahead:** Optimization currently uses a constant `risk_free_rate` rather than the historical rate known at each decision date (addressed next via FRED `DGS3MO`).
- **Annualized yield approximation:** `DGS3MO` is quoted as an annualized bond-equivalent yield in percent; dividing by `trading_days` (e.g., 252) for a daily rate is a standard approximation rather than an exact day-count/compounding conversion.
