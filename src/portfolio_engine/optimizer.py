"""Mean-variance portfolio optimization routines."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolio_engine.portfolio import validate_weights


def _validate_covariance_dataframe(cov: pd.DataFrame) -> np.ndarray:
    if not isinstance(cov, pd.DataFrame):
        raise TypeError("Input 'cov' must be a pandas DataFrame.")
    if cov.empty or cov.shape[0] != cov.shape[1]:
        raise ValueError("Input 'cov' must be a non-empty square DataFrame.")
    if not cov.index.equals(cov.columns):
        raise ValueError(
            "Input 'cov' must have matching index and column labels."
        )
    if not cov.index.is_unique:
        raise ValueError("Input 'cov' labels must be unique.")

    matrix = cov.to_numpy(dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Input 'cov' must contain only finite values.")
    return matrix


def minimum_variance_portfolio(
    cov: pd.DataFrame,
    allow_short: bool = False,
) -> pd.Series:
    """
    Find long-only (or short-allowed) portfolio weights minimizing ``w^T @ cov @ w``.

    Parameters
    ----------
    cov : pd.DataFrame
        Square, finite covariance DataFrame with matching row and column labels.
    allow_short : bool, default False
        If False, constrain weights to ``[0.0, 1.0]``. If True, allow unbounded
        weights subject only to ``sum(w) == 1``.

    Returns
    -------
    pd.Series
        Validated portfolio weights indexed by ``cov.columns``.
    """
    cov_matrix = _validate_covariance_dataframe(cov)
    tickers = list(cov.columns)
    n_assets = len(tickers)

    x0 = np.full(n_assets, 1.0 / n_assets, dtype=float)
    bounds = None if allow_short else [(0.0, 1.0)] * n_assets
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    result = minimize(
        fun=lambda w: float(w @ cov_matrix @ w),
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Minimum variance optimization failed: {result.message}")

    weights = np.asarray(result.x, dtype=float).copy()
    if not allow_short:
        weights[np.abs(weights) <= 1e-10] = 0.0
        total = float(np.sum(weights))
        if total <= 0.0 or not np.isfinite(total):
            raise RuntimeError("Cleaned long-only weights do not have a positive sum.")
        weights = weights / total

    weight_series = pd.Series(weights, index=tickers, name="weight")
    return validate_weights(weight_series, tickers, allow_short=allow_short)