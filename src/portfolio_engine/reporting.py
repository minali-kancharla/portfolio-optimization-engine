"""Summary tables built from saved backtest results."""

from collections.abc import Mapping, Sequence

import pandas as pd

from portfolio_engine.bootstrap import paired_block_bootstrap_sharpe_diff
from portfolio_engine.metrics import summarize_period_returns
from portfolio_engine.risk_free import risk_free_for_dates


def common_window_summary(
    daily_returns_by_lookback: Mapping[int, pd.DataFrame],
    rf: pd.Series,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Summarize every lookback over the dates they all cover.

    Different lookbacks start trading on different dates, so their summary
    tables are not comparable. This restricts each backtest to the latest
    first date among them and recomputes the metrics there.

    Returns:
        DataFrame indexed by ``(lookback, strategy)`` with the columns of
        :func:`summarize_period_returns`.
    """
    if not daily_returns_by_lookback:
        raise ValueError("'daily_returns_by_lookback' must not be empty.")

    common_start = max(df.index.min() for df in daily_returns_by_lookback.values())

    rows: list[dict[str, object]] = []
    for lookback, daily in daily_returns_by_lookback.items():
        window = daily.loc[common_start:]
        if window.empty:
            raise ValueError(f"Lookback {lookback} has no data from {common_start}.")
        rf_window = risk_free_for_dates(rf, window.index)
        for strategy in window.columns:
            metrics = summarize_period_returns(
                window[strategy],
                risk_free_rate=rf_window,
                trading_days=trading_days,
            )
            rows.append({"lookback": lookback, "strategy": strategy, **metrics})

    return pd.DataFrame(rows).set_index(["lookback", "strategy"])


def bootstrap_sharpe_diff_table(
    daily_returns: pd.DataFrame,
    rf: pd.Series,
    *,
    benchmark: str = "equal_weight",
    trading_days: int = 252,
    block_size: int = 21,
    n_boot: int = 10_000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Paired block-bootstrap Sharpe differences of each column versus ``benchmark``.

    Returns:
        DataFrame indexed by strategy with ``sharpe_diff_obs``, ``ci_5th`` and
        ``ci_95th`` (a 90% interval). The benchmark's own row is all zeros.
    """
    if benchmark not in daily_returns.columns:
        raise ValueError(f"benchmark {benchmark!r} is not a column of 'daily_returns'.")

    rf_daily = risk_free_for_dates(rf, daily_returns.index) / trading_days

    rows = {}
    for strategy in daily_returns.columns:
        rows[strategy] = paired_block_bootstrap_sharpe_diff(
            daily_returns[strategy],
            daily_returns[benchmark],
            block_size=block_size,
            n_boot=n_boot,
            rf_daily=rf_daily,
            trading_days=trading_days,
            seed=seed,
        )
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "strategy"
    return table


def bootstrap_block_size_sensitivity(
    daily_returns: pd.DataFrame,
    rf: pd.Series,
    block_sizes: Sequence[int],
    *,
    benchmark: str = "equal_weight",
    trading_days: int = 252,
    n_boot: int = 10_000,
    seed: int | None = None,
) -> pd.DataFrame:
    """Repeat :func:`bootstrap_sharpe_diff_table` for several block sizes.

    Returns:
        DataFrame indexed by ``(block_size, strategy)``.
    """
    if len(block_sizes) == 0:
        raise ValueError("'block_sizes' must not be empty.")
    tables = {
        int(size): bootstrap_sharpe_diff_table(
            daily_returns,
            rf,
            benchmark=benchmark,
            trading_days=trading_days,
            block_size=int(size),
            n_boot=n_boot,
            seed=seed,
        )
        for size in block_sizes
    }
    result = pd.concat(tables, names=["block_size"])
    return result
