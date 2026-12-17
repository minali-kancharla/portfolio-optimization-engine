"""Return and covariance estimators for portfolio optimization."""

from numbers import Real

import numpy as np
import pandas as pd


def _validate_returns_and_horizon(
    returns: pd.DataFrame,
    trading_days: int | float,
) -> None:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("Input 'returns' must be a pandas DataFrame.")
    if isinstance(trading_days, bool) or not isinstance(trading_days, Real):
        raise TypeError("'trading_days' must be a positive number.")
    if not trading_days > 0:
        raise ValueError("'trading_days' must be positive.")

    values = returns.to_numpy(dtype=float, copy=False)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(
            "Input 'returns' must be non-empty and contain only finite values."
        )

    n_rows, n_cols = returns.shape
    if not n_rows > n_cols:
        raise ValueError(
            f"Number of observations ({n_rows}) must be greater than number of assets ({n_cols})."
        )


def annualized_mean_returns(
    returns: pd.DataFrame,
    trading_days: int | float = 252,
) -> pd.Series:
    """Compute annualized mean returns by scaling each column's mean by ``trading_days``."""
    _validate_returns_and_horizon(returns, trading_days)
    annualized = returns.mean(axis=0) * trading_days
    annualized.name = "annualized_mean_return"
    return annualized


def annualized_covariance(
    returns: pd.DataFrame,
    trading_days: int | float = 252,
) -> pd.DataFrame:
    """Compute the annualized sample covariance matrix (``ddof=1``) scaled by ``trading_days``."""
    _validate_returns_and_horizon(returns, trading_days)
    return returns.cov() * trading_days