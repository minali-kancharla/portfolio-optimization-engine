"""Visualization helpers for portfolio optimization results."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter, PercentFormatter

from portfolio_engine.metrics import compute_drawdown_series, compute_wealth_index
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


_BENCHMARK_COLUMN = "equal_weight"
_LOG_TICK_CANDIDATES = (0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 50, 100)


def _line_styles(columns: pd.Index) -> dict[str, dict[str, object]]:
    """Return line kwargs per column: dashed gray benchmark, cycle colors for the rest.

    Colors depend only on a column's position among the non-benchmark columns,
    so the same frame is colored identically in every figure.
    """
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    styles: dict[str, dict[str, object]] = {}
    position = 0
    for col in columns:
        if col == _BENCHMARK_COLUMN:
            styles[col] = {"color": "gray", "linestyle": "--", "linewidth": 1.8}
        else:
            styles[col] = {"color": cycle[position % len(cycle)], "linewidth": 1.8}
            position += 1
    return styles


def _save_and_close(fig: plt.Figure, out_path: Path) -> Path:
    fig.tight_layout()
    try:
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path


def plot_wealth_curves(
    returns: pd.DataFrame,
    output_path: str | Path,
    *,
    log_scale: bool = False,
    title: str | None = None,
) -> Path:
    """Plot cumulative wealth curves for one or more return series and save to disk.

    Wealth is anchored at ``1.0`` on the day before the first return. Does not
    read files. Closes the figure after saving.

    Args:
        returns: DataFrame of daily simple returns indexed by a strictly
            increasing ``DatetimeIndex``, with one column per strategy.
        output_path: Destination file path for the saved figure.
        log_scale: If ``True``, use a logarithmic y-axis with plain-number ticks.
        title: Optional figure title.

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

    styles = _line_styles(wealth.columns)
    for col in wealth.columns:
        ax.plot(wealth.index, wealth[col], label=str(col), **styles[col])

    ylabel = "Wealth of $1 invested"
    if log_scale:
        ax.set_yscale("log")
        lo, hi = float(wealth.min().min()), float(wealth.max().max())
        ticks = [t for t in _LOG_TICK_CANDIDATES if lo * 0.95 <= t <= hi * 1.05]
        if len(ticks) >= 2:
            ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ylabel += " (log scale)"

    if title:
        ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend()
    return _save_and_close(fig, out_path)


def plot_drawdowns(
    returns: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Plot drawdown-from-peak ("underwater") curves and save to disk.

    Drawdowns come from :func:`portfolio_engine.metrics.compute_drawdown_series`
    and are shown as percentages. Does not read files. Closes the figure after
    saving.

    Raises:
        Same errors as :func:`portfolio_engine.metrics.compute_wealth_index`.
    """
    drawdowns = compute_drawdown_series(returns)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    styles = _line_styles(drawdowns.columns)
    for col in drawdowns.columns:
        ax.plot(drawdowns.index, drawdowns[col], label=str(col), **styles[col])

    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    floor = float(drawdowns.min().min())
    ax.set_ylim(min(floor * 1.08, -0.01), 0.01)
    if title:
        ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown from running peak")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    return _save_and_close(fig, out_path)


def plot_weights_history(
    weights_history: pd.DataFrame,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Plot target weights over rebalance dates, one stacked-area panel per strategy.

    Args:
        weights_history: Long-format frame with a datetime ``rebalance_date``
            column, a ``strategy`` column and one ``weight_<ticker>`` column
            per asset (the ``weights_history`` result of the walk-forward
            backtest). Weights must be long-only and finite, with at most one
            row per (date, strategy).
        output_path: Destination file path for the saved figure.
        title: Optional figure title.

    Raises:
        TypeError: If ``weights_history`` is not a DataFrame.
        ValueError: If required columns are missing, the frame is empty,
            ``rebalance_date`` is not datetime, weights are non-finite or
            negative, or a (date, strategy) pair repeats.
    """
    if not isinstance(weights_history, pd.DataFrame):
        raise TypeError("'weights_history' must be a pandas DataFrame.")
    if weights_history.empty:
        raise ValueError("'weights_history' must be non-empty.")
    for required in ("rebalance_date", "strategy"):
        if required not in weights_history.columns:
            raise ValueError(f"'weights_history' is missing the {required!r} column.")
    weight_cols = [c for c in weights_history.columns if str(c).startswith("weight_")]
    if not weight_cols:
        raise ValueError("'weights_history' has no 'weight_<ticker>' columns.")
    if not pd.api.types.is_datetime64_any_dtype(weights_history["rebalance_date"]):
        raise ValueError("'rebalance_date' must be a datetime column.")
    if weights_history.duplicated(["rebalance_date", "strategy"]).any():
        raise ValueError("'weights_history' has repeated (rebalance_date, strategy) rows.")

    weights = weights_history[weight_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must be finite.")
    if np.any(weights < -1e-9):
        raise ValueError("plot_weights_history supports long-only (non-negative) weights.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tickers = [str(c).removeprefix("weight_") for c in weight_cols]
    strategies = list(dict.fromkeys(weights_history["strategy"]))
    ncols = 2 if len(strategies) > 1 else 1
    nrows = int(np.ceil(len(strategies) / ncols))
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [cycle[i % len(cycle)] for i in range(len(tickers))]

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.8 * ncols, 3.0 * nrows + 0.8),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat_axes = axes.ravel()
    for ax, strategy in zip(flat_axes, strategies):
        sub = weights_history[weights_history["strategy"] == strategy].sort_values(
            "rebalance_date"
        )
        ax.stackplot(
            sub["rebalance_date"],
            sub[weight_cols].to_numpy(dtype=float).T,
            labels=tickers,
            colors=colors,
            step="post",
        )
        ax.set_title(str(strategy), fontsize=10)
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.grid(True, alpha=0.3)
        locator = mdates.AutoDateLocator(minticks=3, maxticks=10)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for ax in flat_axes[len(strategies):]:
        ax.set_visible(False)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(tickers), frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97 if title else 1))
    try:
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path
