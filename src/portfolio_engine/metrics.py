"""Portfolio return summary metrics and drawdown analytics."""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def compute_max_drawdown(returns: pd.Series | np.ndarray | list[float]) -> float:
    """Compute peak-to-trough maximum drawdown (<= 0.0) on wealth anchored at 1.0."""
    s = returns if isinstance(returns, pd.Series) else pd.Series(returns)
    numeric = pd.to_numeric(s, errors="raise")
    raw_arr = numeric.to_numpy(dtype=float)
    if raw_arr.size == 0 or not np.all(np.isfinite(raw_arr)):
        raise ValueError("'returns' must be non-empty and contain only finite values.")
    if np.any(raw_arr <= -1.0):
        raise ValueError("'returns' cannot be <= -1.0.")

    wealth = np.concatenate(([1.0], np.cumprod(1.0 + raw_arr)))
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = (wealth - running_peak) / running_peak
    return float(np.min(drawdowns))


max_drawdown = compute_max_drawdown


def summarize_period_returns(
    period_returns: pd.Series,
    risk_free_rate: float | pd.Series = 0.0,
    trading_days: int = 252,
) -> dict[str, float]:
    """
    Compute realized performance metrics over a sequence of periodic returns,
    including annualized return, CAGR, annualized volatility, Sharpe ratio,
    cumulative return, and max drawdown.
    """
    if not isinstance(period_returns, pd.Series):
        raise TypeError("'period_returns' must be a pandas Series.")
    if isinstance(trading_days, bool) or not isinstance(trading_days, Integral):
        raise TypeError("'trading_days' must be an integer.")
    tdays = int(trading_days)
    if tdays <= 0:
        raise ValueError("'trading_days' must be positive.")

    numeric = pd.to_numeric(period_returns, errors="raise")
    raw_arr = numeric.to_numpy(dtype=float)
    if raw_arr.size == 0:
        raise ValueError("'period_returns' must be non-empty.")
    if not np.all(np.isfinite(raw_arr)):
        raise ValueError("'period_returns' must contain only finite values.")
    if np.any(raw_arr <= -1.0):
        raise ValueError("'period_returns' cannot be <= -1.0.")

    n_days = len(raw_arr)
    wealth = np.cumprod(1.0 + raw_arr)
    total_return = float(wealth[-1] - 1.0)
    cagr = float(wealth[-1] ** (tdays / n_days) - 1.0)
    arithmetic_annual_return = float(np.mean(raw_arr) * tdays)
    annualized_volatility = (
        float(np.std(raw_arr, ddof=1) * np.sqrt(tdays)) if n_days > 1 else 0.0
    )
    mdd = compute_max_drawdown(numeric)

    if isinstance(risk_free_rate, pd.Series):
        aligned_rf = risk_free_rate.reindex(numeric.index)
        if aligned_rf.isna().any():
            raise ValueError(
                "'risk_free_rate' Series must cover all return dates without missing values."
            )
        rf_arr = aligned_rf.to_numpy(dtype=float)
        if not np.all(np.isfinite(rf_arr)):
            raise ValueError("'risk_free_rate' Series must contain only finite values.")
        if n_days < 2:
            sharpe = float("nan")
        else:
            excess_daily = raw_arr - (rf_arr / tdays)
            excess_std = float(np.std(excess_daily, ddof=1))
            sharpe = (
                float("nan")
                if excess_std == 0.0
                else float((np.mean(excess_daily) / excess_std) * np.sqrt(tdays))
            )
    else:
        if isinstance(risk_free_rate, bool) or not isinstance(risk_free_rate, Real):
            raise TypeError("'risk_free_rate' must be a finite number or pandas Series.")
        rf = float(risk_free_rate)
        if not np.isfinite(rf):
            raise ValueError("'risk_free_rate' must be a finite number.")
        sharpe = (
            float("nan")
            if n_days < 2 or annualized_volatility == 0.0
            else float((arithmetic_annual_return - rf) / annualized_volatility)
        )

    return {
        "annualized_return": arithmetic_annual_return,
        "arithmetic_annual_return": arithmetic_annual_return,
        "cagr": cagr,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe,
        "cumulative_return": total_return,
        "max_drawdown": mdd,
    }


def compute_wealth_index(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute cumulative wealth curves from daily simple returns.

    Wealth is anchored at ``1.0`` on the day before the first return, followed
    by compounding ``(1.0 + returns).cumprod()`` across each return date.

    Args:
        returns: DataFrame of daily simple returns indexed by a strictly
            increasing ``pd.DatetimeIndex``, with one column per strategy.

    Returns:
        DataFrame with the same columns as ``returns`` and a ``DatetimeIndex``
        starting with ``returns.index[0] - pd.Timedelta(days=1)`` set to
        ``1.0``, followed by ``returns.index`` values.

    Raises:
        TypeError: If ``returns`` is not a ``pandas.DataFrame``.
        ValueError: If ``returns`` is empty, its index is not a
            ``pd.DatetimeIndex`` or is not strictly increasing (including
            duplicate timestamps), any value is NaN or non-finite, or any
            return is less than or equal to ``-1.0``.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("'returns' must be a pandas DataFrame.")
    if returns.empty:
        raise ValueError("'returns' must be non-empty.")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("'returns.index' must be a pandas DatetimeIndex.")
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError("'returns.index' must be strictly increasing.")

    arr = returns.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("'returns' must contain only finite values.")
    if np.any(arr <= -1.0):
        raise ValueError("'returns' cannot contain values <= -1.0.")

    compounded = 1.0 + arr
    wealth_body = np.cumprod(compounded, axis=0)
    anchor_row = np.ones((1, arr.shape[1]), dtype=float)
    wealth_arr = np.vstack([anchor_row, wealth_body])

    anchor_date = returns.index[0] - pd.Timedelta(days=1)
    wealth_index = pd.DatetimeIndex([anchor_date]).append(returns.index)

    return pd.DataFrame(wealth_arr, index=wealth_index, columns=returns.columns)


def compute_drawdown_series(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute drawdown from the running peak for each column of daily returns.

    Drawdown is ``wealth / running_peak - 1`` (a fraction, ``<= 0``), where
    wealth comes from :func:`compute_wealth_index` and is anchored at ``1.0``.
    The result has the same index as :func:`compute_wealth_index` (including
    the anchor row, whose drawdown is ``0.0``). Its column-wise minimum equals
    :func:`compute_max_drawdown`.

    Raises:
        Same errors as :func:`compute_wealth_index`.
    """
    wealth = compute_wealth_index(returns)
    return wealth / wealth.cummax() - 1.0
