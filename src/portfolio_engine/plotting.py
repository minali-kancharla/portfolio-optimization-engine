"""Visualization helpers for portfolio optimization results."""

from pathlib import Path

import matplotlib.pyplot as plt
from portfolio_engine.metrics import compute_wealth_index
import numpy as np
import pandas as pd

from portfolio_engine.portfolio import portfolio_return, portfolio_volatility
from portfolio_engine.validation import (
    validate_covariance_dataframe,
    validate_mu_series,
)

_REQUIRED_FRONTIER_COLUMNS = ("volatility", "return")

_LINE_COLORS = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#8c564b",  # brown
    "#e377c2",  # pink
]

_PORTFOLIO_STYLES: list[tuple[str, str]] = [
    ("#2ca02c", "s"),  # green square
    ("#17becf", "^"),  # cyan triangle up
    ("#bcbd22", "v"),  # olive triangle down
    ("#d62728", "*"),  # red star
    ("#9467bd", "D"),  # purple diamond
]


def _validate_frontiers(frontiers: dict[str, pd.DataFrame]) -> None:
    if len(frontiers) > len(_LINE_COLORS):
        raise ValueError(
            f"Received {len(frontiers)} frontiers, but only "
            f"{len(_LINE_COLORS)} distinct line colors are configured."
        )
    for label, df in frontiers.items():
        if not isinstance(df, pd.DataFrame):
            raise ValueError(
                f"Frontier '{label}' must be a pandas DataFrame."
            )
        missing = [
            col for col in _REQUIRED_FRONTIER_COLUMNS if col not in df.columns
        ]
        if missing:
            missing_str = ", ".join(missing)
            raise ValueError(
                f"Frontier '{label}' is missing required columns: "
                f"{missing_str}."
            )


def _validate_portfolios(portfolios: dict[str, pd.Series]) -> None:
    if len(portfolios) > len(_PORTFOLIO_STYLES):
        raise ValueError(
            f"Received {len(portfolios)} portfolios, but only "
            f"{len(_PORTFOLIO_STYLES)} distinct marker styles are configured."
        )


def plot_efficient_frontier(
    frontiers: dict[str, pd.DataFrame],
    portfolios: dict[str, pd.Series],
    mu: pd.Series,
    cov: pd.DataFrame,
    output_path: Path,
    show_assets: bool = True,
) -> Path:
    """Draw frontier curves, portfolio markers, and optional asset dots to a file."""
    validate_covariance_dataframe(cov)
    validate_mu_series(mu, cov)
    _validate_frontiers(frontiers)
    _validate_portfolios(portfolios)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.0, 6.0))

    for idx, (label, df) in enumerate(frontiers.items()):
        color = _LINE_COLORS[idx]
        ax.plot(
            df["volatility"],
            df["return"],
            linewidth=2.2,
            color=color,
            label=f"Frontier: {label}",
        )

    for idx, (label, weights) in enumerate(portfolios.items()):
        color, marker = _PORTFOLIO_STYLES[idx]
        ret = portfolio_return(weights, mu)
        vol = portfolio_volatility(weights, cov)
        ax.scatter(
            vol,
            ret,
            color=color,
            marker=marker,
            s=95,
            zorder=6,
            label=label,
        )

    if show_assets:
        vols = np.sqrt(np.diag(cov.to_numpy(dtype=float)))
        for ticker, vol in zip(cov.columns, vols):
            asset_ret = float(mu.loc[ticker])
            ax.scatter(
                float(vol),
                asset_ret,
                color="#4a4a4a",
                marker="o",
                s=45,
                alpha=0.85,
                zorder=4,
            )
            ax.annotate(
                str(ticker),
                (float(vol), asset_ret),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=9,
            )

    ax.set_title("Mean-Variance Efficient Frontier")
    ax.set_xlabel("Annualized Volatility")
    ax.set_ylabel("Annualized Expected Return")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

def plot_wealth_curves(
    returns: pd.DataFrame,
    output_path: str | Path,
    *,
    log_scale: bool = False,
) -> Path:
    """Plot cumulative wealth curves for one or more return series and save to disk.

    Wealth is anchored at ``1.0`` on the day before the first return. Does not
    read files. Closes the figure after saving.

    Args:
        returns: DataFrame of daily simple returns indexed by a strictly
            increasing ``DatetimeIndex``, with one column per strategy.
        output_path: Destination file path for the saved figure.
        log_scale: If ``True``, set the y-axis scale to ``"log"``.

    Returns:
        ``Path`` to the saved figure.

    Raises:
        TypeError: If ``returns`` is not a ``pandas.DataFrame``.
        ValueError: If ``returns`` is empty, has a non-DatetimeIndex or
            non-strictly-increasing index, contains NaN or non-finite values,
            or contains any return less than or equal to ``-1.0``.
    """
    wealth = compute_wealth_index(returns)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(1.0, color="0.7", linestyle=":", linewidth=0.8, label="_nolegend_")

    for col in wealth.columns:
        if col == "equal_weight":
            ax.plot(
                wealth.index,
                wealth[col],
                label=str(col),
                linestyle="--",
                color="gray",
                linewidth=1.8,
            )
        else:
            ax.plot(wealth.index, wealth[col], label=str(col), linewidth=1.8)

    if log_scale:
        ax.set_yscale("log")

    ax.set_xlabel("Date")
    ax.set_ylabel("Wealth of $1 invested")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    try:
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path