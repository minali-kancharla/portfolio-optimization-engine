"""Realized out-of-sample portfolio performance metrics."""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def compute_max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """
    Compute maximum peak-to-trough drawdown starting from an initial wealth of
    ``1.0`` before applying any return rows.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError("'returns' must be a 1-D series or array.")
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("'returns' must contain only finite numeric values.")

    wealth = np.concatenate([[1.0], np.cumprod(1.0 + arr)])
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = (wealth - running_peak) / running_peak
    return float(np.min(drawdowns))


def summarize_period_returns(
    period_returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> dict[str, float]:
    """
    Compute realized performance metrics over a sequence of periodic returns,
    including arithmetic annualized return, CAGR, annualized volatility,
    Sharpe ratio, cumulative return, and max drawdown.
    """
    if not isinstance(period_returns, pd.Series):
        raise TypeError("'period_returns' must be a pandas Series.")
    if isinstance(risk_free_rate, bool) or not isinstance(risk_free_rate, Real):
        raise TypeError("'risk_free_rate' must be a number.")
    rf = float(risk_free_rate)
    if not np.isfinite(rf):
        raise ValueError("'risk_free_rate' must be finite.")

    if isinstance(trading_days, bool) or not isinstance(trading_days, Integral):
        raise TypeError("'trading_days' must be an integer.")
    td = int(trading_days)
    if td <= 0:
        raise ValueError("'trading_days' must be positive.")

    n_obs = len(period_returns)
    ret_arr = period_returns.to_numpy(dtype=float)
    if n_obs == 0 or not np.all(np.isfinite(ret_arr)):
        raise ValueError(
            "'period_returns' must be non-empty and contain only finite values."
        )

    ann_return = float(np.mean(ret_arr) * td)
    cumulative_return = float(np.prod(1.0 + ret_arr) - 1.0)
    cagr = float((1.0 + cumulative_return) ** (td / n_obs) - 1.0)
    ann_volatility = (
        float(np.std(ret_arr, ddof=1) * np.sqrt(td)) if n_obs > 1 else 0.0
    )
    sharpe = (
        float((ann_return - rf) / ann_volatility)
        if ann_volatility > 0.0
        else float("nan")
    )
    max_drawdown = compute_max_drawdown(ret_arr)

    return {
        "annualized_return": ann_return,
        "cagr": cagr,
        "annualized_volatility": ann_volatility,
        "sharpe_ratio": sharpe,
        "cumulative_return": cumulative_return,
        "max_drawdown": max_drawdown,
    }