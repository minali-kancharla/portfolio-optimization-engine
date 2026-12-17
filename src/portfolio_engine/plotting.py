"""Visualization helpers for portfolio optimization results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from portfolio_engine.optimizer import maximum_sharpe_portfolio, minimum_variance_portfolio
from portfolio_engine.portfolio import (
    portfolio_return,
    portfolio_volatility,
    validate_weights,
)


def plot_efficient_frontier(
    frontier_df: pd.DataFrame,
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
    output_path: str | Path = "efficient_frontier.png",
) -> Path:
    """Plot the efficient frontier along with benchmark portfolios and save to disk."""
    tickers = list(mu.index)
    eq_weights = validate_weights(
        pd.Series(np.full(len(tickers), 1.0 / len(tickers)), index=tickers),
        tickers,
    )
    mv_weights = minimum_variance_portfolio(cov, allow_short=False)
    ms_weights = maximum_sharpe_portfolio(
        mu, cov, risk_free_rate=risk_free_rate, allow_short=False, max_weight=1.0
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(
        frontier_df["volatility"],
        frontier_df["return"],
        marker="o",
        markersize=3.5,
        linewidth=2,
        label="Efficient Frontier",
    )

    benchmarks = [
        ("Equal Weight", eq_weights, "s"),
        ("Min Variance", mv_weights, "^"),
        ("Max Sharpe", ms_weights, "*"),
    ]
    for label, weights, marker in benchmarks:
        ax.scatter(
            portfolio_volatility(weights, cov),
            portfolio_return(weights, mu),
            marker=marker,
            s=90,
            zorder=5,
            label=label,
        )

    ax.set_title("Mean-Variance Efficient Frontier")
    ax.set_xlabel("Annualized Volatility")
    ax.set_ylabel("Annualized Expected Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out