from __future__ import annotations

import numpy as np
import pandas as pd


def paired_block_bootstrap_sharpe_diff(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    block_size: int = 21,
    n_boot: int = 2000,
    rf_daily: pd.Series | float = 0.0,
    trading_days: int = 252,
    seed: int | None = None,
) -> dict[str, float]:
    """Compute a paired circular block bootstrap 90% CI (5th-95th percentile)
    for the annualized Sharpe ratio difference ``Sharpe(strategy) - Sharpe(benchmark)``.

    Uses circular resampling (wrap-around modulo ``n``) of contiguous date blocks
    applied jointly to ``strategy_returns``, ``benchmark_returns``, and
    ``rf_daily`` so cross-strategy return correlation and date alignment are
    preserved.

    Args:
        strategy_returns: Daily simple returns for the strategy.
        benchmark_returns: Daily simple returns for the benchmark.
        block_size: Circular block length in observations (positive integer).
        n_boot: Number of bootstrap replicates (positive integer).
        rf_daily: Daily risk-free rate (annual rate divided by ``trading_days``,
            e.g. ``annual_rf / 252``), either a scalar float or a ``pd.Series``
            aligned with ``strategy_returns.index`` with no NaN values. Passing
            an unscaled annual rate will distort Sharpe ratios.
        trading_days: Number of trading periods per year used for annualization.
        seed: Optional random seed for reproducible resampling.

    Returns:
        Dictionary containing ``sharpe_diff_obs``, ``ci_5th``, and ``ci_95th``.
    """
    if not isinstance(strategy_returns, pd.Series) or not isinstance(
        benchmark_returns, pd.Series
    ):
        raise TypeError("strategy_returns and benchmark_returns must be pandas Series.")
    if isinstance(block_size, bool) or not isinstance(block_size, (int, np.integer)) or block_size <= 0:
        raise ValueError("block_size must be a positive integer.")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer.")
    if isinstance(trading_days, bool) or not isinstance(trading_days, (int, np.integer)) or trading_days <= 0:
        raise ValueError("trading_days must be a positive integer.")
    if not isinstance(strategy_returns.index, pd.DatetimeIndex) or not isinstance(
        benchmark_returns.index, pd.DatetimeIndex
    ):
        raise ValueError("Series indices must be pandas DatetimeIndex.")
    if len(strategy_returns) < 2 or not strategy_returns.index.equals(
        benchmark_returns.index
    ):
        raise ValueError(
            "Series must have at least 2 observations and share the exact same index."
        )

    s_arr = strategy_returns.to_numpy(dtype=float)
    b_arr = benchmark_returns.to_numpy(dtype=float)
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Returns must contain only finite values.")

    if isinstance(rf_daily, pd.Series):
        if not rf_daily.index.equals(strategy_returns.index):
            raise ValueError("rf_daily Series must share the same index as returns.")
        rf_arr = rf_daily.to_numpy(dtype=float)
        if not np.all(np.isfinite(rf_arr)):
            raise ValueError("rf_daily Series must not contain NaN or non-finite values.")
    else:
        rf_val = float(rf_daily)
        if not np.isfinite(rf_val):
            raise ValueError("rf_daily must be finite.")
        rf_arr = np.full(len(s_arr), rf_val, dtype=float)

    n = len(s_arr)
    eff_block = min(int(block_size), n)

    def _sharpe(r: np.ndarray, rf_vec: np.ndarray) -> float:
        excess = r - rf_vec
        sd = float(np.std(excess, ddof=1))
        if sd == 0.0 or not np.isfinite(sd):
            return 0.0
        return float((np.mean(excess) / sd) * np.sqrt(trading_days))

    obs_diff = _sharpe(s_arr, rf_arr) - _sharpe(b_arr, rf_arr)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / eff_block))
    starts = rng.integers(0, n, size=(int(n_boot), n_blocks))
    offsets = np.arange(eff_block)[None, None, :]
    sample_idx = ((starts[:, :, None] + offsets) % n).reshape(
        int(n_boot), n_blocks * eff_block
    )[:, :n]

    ex_s = s_arr[sample_idx] - rf_arr[sample_idx]
    ex_b = b_arr[sample_idx] - rf_arr[sample_idx]

    mean_s = np.mean(ex_s, axis=1)
    std_s = np.std(ex_s, axis=1, ddof=1)
    sharpe_s = np.where(std_s > 0.0, (mean_s / std_s) * np.sqrt(trading_days), 0.0)

    mean_b = np.mean(ex_b, axis=1)
    std_b = np.std(ex_b, axis=1, ddof=1)
    sharpe_b = np.where(std_b > 0.0, (mean_b / std_b) * np.sqrt(trading_days), 0.0)

    diffs = sharpe_s - sharpe_b
    ci_5th, ci_95th = np.percentile(diffs, [5.0, 95.0])

    return {
        "sharpe_diff_obs": float(obs_diff),
        "ci_5th": float(ci_5th),
        "ci_95th": float(ci_95th),
    }
