"""Portfolio-level return, variance, volatility, Sharpe ratio, and weight validation."""

from collections.abc import Iterable, Sequence
import math

import numpy as np
import pandas as pd

ArrayLike1D = Sequence[float] | np.ndarray | pd.Series
ArrayLike2D = Sequence[Sequence[float]] | np.ndarray | pd.DataFrame


def _to_1d_float_array(values: ArrayLike1D, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"'{name}' must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' must contain only finite values.")
    return arr


def _to_2d_square_float_array(matrix: ArrayLike2D, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError(f"'{name}' must be a non-empty square 2D matrix.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' must contain only finite values.")
    return arr


def validate_weights(
    weights: pd.Series,
    expected_tickers: Iterable[str],
    allow_short: bool = False,
    tol: float = 1e-8,
) -> pd.Series:
    """Validate a Series of portfolio weights against expected tickers and constraints."""
    if not isinstance(weights, pd.Series):
        raise TypeError("'weights' must be a pandas Series.")

    tickers = list(expected_tickers)
    labels_match = (
        len(weights) == len(tickers)
        and len(weights.index) == len(set(weights.index))
        and set(weights.index) == set(tickers)
    )
    if not labels_match:
        raise ValueError(
            f"'weights' labels {list(weights.index)} do not match expected ticker labels {tickers}."
        )

    aligned = weights.loc[tickers].astype(float)
    values = aligned.to_numpy(dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("'weights' must contain only finite values.")

    if not allow_short and np.any(values < 0.0):
        raise ValueError("'weights' cannot contain negative values when allow_short is False.")

    if not math.isclose(float(np.sum(values)), 1.0, rel_tol=0.0, abs_tol=tol):
        raise ValueError(f"'weights' must sum to 1 within tolerance {tol}.")

    return aligned


def portfolio_return(
    weights: ArrayLike1D,
    expected_returns: ArrayLike1D,
) -> float:
    """Compute portfolio expected return ``w^T @ mu``.

    Does not check that weights sum to 1; use validate_weights first.
    """
    if isinstance(weights, pd.Series) and isinstance(expected_returns, pd.Series):
        if not weights.index.equals(expected_returns.index):
            raise ValueError(
                "Series labels in 'weights' and 'expected_returns' do not match."
            )

    w = _to_1d_float_array(weights, "weights")
    mu = _to_1d_float_array(expected_returns, "expected_returns")
    if w.shape != mu.shape:
        raise ValueError(
            f"Shape mismatch: 'weights' has shape {w.shape} but 'expected_returns' has shape {mu.shape}."
        )
    return float(np.dot(w, mu))


def portfolio_variance(
    weights: ArrayLike1D,
    covariance: ArrayLike2D,
) -> float:
    """Compute portfolio return variance ``w^T @ Sigma @ w``.

    Does not check that weights sum to 1; use validate_weights first.
    """
    if isinstance(weights, pd.Series) and isinstance(covariance, pd.DataFrame):
        if not weights.index.equals(covariance.index) or not weights.index.equals(covariance.columns):
            raise ValueError(
                "'weights' labels must match both 'covariance' index and columns labels."
            )

    w = _to_1d_float_array(weights, "weights")
    cov = _to_2d_square_float_array(covariance, "covariance")
    n_assets = w.shape[0]
    if cov.shape != (n_assets, n_assets):
        raise ValueError(
            f"Shape mismatch: 'covariance' has shape {cov.shape} for {n_assets} weights."
        )

    variance = float(w @ cov @ w)
    if variance < 0.0 and math.isclose(variance, 0.0, abs_tol=1e-12):
        return 0.0
    if variance < 0.0:
        raise ValueError(f"Computed portfolio variance is negative ({variance}).")
    return variance


def portfolio_volatility(
    weights: ArrayLike1D,
    covariance: ArrayLike2D,
) -> float:
    """Compute portfolio volatility (standard deviation) ``sqrt(w^T @ Sigma @ w)``."""
    variance = portfolio_variance(weights, covariance)
    return math.sqrt(variance)


def sharpe_ratio(
    weights: ArrayLike1D,
    mu: ArrayLike1D,
    cov: ArrayLike2D,
    risk_free_rate: float,
) -> float:
    """Compute annualized Sharpe ratio ``(r_p - r_f) / vol_p``.

    Does not check that weights sum to 1; use validate_weights first.
    """
    if not math.isfinite(risk_free_rate) or abs(risk_free_rate) >= 1.0:
        raise ValueError(
            "'risk_free_rate' must be finite and have absolute value less than 1."
        )

    ret = portfolio_return(weights, mu)
    vol = portfolio_volatility(weights, cov)
    if math.isclose(vol, 0.0, abs_tol=1e-12):
        raise ValueError("Portfolio volatility is zero; Sharpe ratio is undefined.")
    return (ret - risk_free_rate) / vol