"""Mean-variance portfolio optimization routines."""

from collections.abc import Sequence
from numbers import Real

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


def _validate_mu_series(mu: pd.Series, cov: pd.DataFrame) -> np.ndarray:
    if not isinstance(mu, pd.Series):
        raise TypeError("Input 'mu' must be a pandas Series.")
    if not mu.index.equals(cov.columns):
        raise ValueError(
            "'mu' labels must match 'cov' labels in exact order."
        )

    values = mu.to_numpy(dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(
            "Input 'mu' must be non-empty and contain only finite values."
        )
    return values


def _clean_and_validate_weights(
    raw_weights: np.ndarray,
    tickers: list[str],
    allow_short: bool,
) -> pd.Series:
    weights = np.asarray(raw_weights, dtype=float).copy()
    if not allow_short:
        weights[np.abs(weights) <= 1e-10] = 0.0
        total = float(np.sum(weights))
        if total <= 0.0 or not np.isfinite(total):
            raise RuntimeError(
                "Cleaned long-only weights do not have a positive sum."
            )
        weights = weights / total

    weight_series = pd.Series(weights, index=tickers, name="weight")
    return validate_weights(weight_series, tickers, allow_short=allow_short)


def minimum_variance_portfolio(
    cov: pd.DataFrame,
    allow_short: bool = False,
) -> pd.Series:
    """
    Find portfolio weights minimizing ``w^T @ cov @ w``.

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

    Raises
    ------
    TypeError
        If ``cov`` is not a pandas DataFrame.
    ValueError
        If ``cov`` is empty, non-square, non-finite, has duplicate labels, or
        has mismatched index and column labels.
    RuntimeError
        If SLSQP fails to converge or post-cleaning weights are invalid.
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
        raise RuntimeError(
            f"Minimum variance optimization failed: {result.message}"
        )

    return _clean_and_validate_weights(result.x, tickers, allow_short=allow_short)


def maximum_sharpe_portfolio(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
    allow_short: bool = False,
    max_weight: float = 1.0,
    x0: Sequence[float] | np.ndarray | None = None,
) -> pd.Series:
    """
    Find portfolio weights maximizing the Sharpe ratio over ``mu`` and ``cov``.

    Parameters
    ----------
    mu : pd.Series
        Expected return Series with labels matching ``cov.columns``.
    cov : pd.DataFrame
        Square, finite covariance DataFrame with matching row and column labels.
    risk_free_rate : float
        Risk-free return rate in decimal form.
    allow_short : bool, default False
        If False, constrain weights to ``[0.0, max_weight]``. If True, allow
        unbounded weights subject only to ``sum(w) == 1``; ``max_weight`` is
        ignored when ``allow_short=True``.
    max_weight : float, default 1.0
        Upper weight bound per asset when ``allow_short=False``; must lie in
        ``[1 / n_assets, 1.0]``. Ignored when ``allow_short=True``.
    x0 : Sequence[float] | np.ndarray | None, default None
        Optional starting weight vector of length ``n_assets``. Defaults to
        equal weights.

    Returns
    -------
    pd.Series
        Validated portfolio weights indexed by ``cov.columns``.

    Raises
    ------
    TypeError
        If ``mu`` is not a pandas Series, ``cov`` is not a pandas DataFrame,
        or ``max_weight`` is not numeric.
    ValueError
        If ``mu`` or ``cov`` is invalid or misaligned, ``max_weight`` is
        non-finite or outside ``[1 / n_assets, 1.0]`` when long-only, no
        long-only asset exceeds ``risk_free_rate``, or ``x0`` is invalid.
    RuntimeError
        If SLSQP fails to converge or post-cleaning weights are invalid.
    """
    cov_matrix = _validate_covariance_dataframe(cov)
    mu_values = _validate_mu_series(mu, cov)
    tickers = list(cov.columns)
    n_assets = len(tickers)

    if not allow_short:
        if isinstance(max_weight, bool) or not isinstance(max_weight, Real):
            raise TypeError("'max_weight' must be a number.")
        if not np.isfinite(max_weight):
            raise ValueError("'max_weight' must be finite.")
        min_feasible = 1.0 / n_assets
        if max_weight < min_feasible - 1e-12 or max_weight > 1.0 + 1e-12:
            raise ValueError(
                f"'max_weight' ({max_weight}) must be within "
                f"[{min_feasible:.6g}, 1.0]."
            )
        effective_cap = min(float(max_weight), 1.0)
        bounds = [(0.0, effective_cap)] * n_assets
    else:
        bounds = None

    if not allow_short and np.all(mu_values <= risk_free_rate):
        raise ValueError(
            "No asset has expected return above 'risk_free_rate' "
            "for a long-only portfolio."
        )

    if x0 is None:
        start = np.full(n_assets, 1.0 / n_assets, dtype=float)
    else:
        start = np.asarray(x0, dtype=float)
        if start.shape != (n_assets,) or not np.all(np.isfinite(start)):
            raise ValueError(
                f"'x0' must be a 1D finite array of length {n_assets}."
            )

    def objective(w: np.ndarray) -> float:
        var = float(w @ cov_matrix @ w)
        if var <= 0.0:
            return 1e12
        excess_ret = float(w @ mu_values) - risk_free_rate
        return float(-excess_ret / np.sqrt(var))

    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    result = minimize(
        fun=objective,
        x0=start,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(
            f"Maximum Sharpe optimization failed: {result.message}"
        )

    return _clean_and_validate_weights(result.x, tickers, allow_short=allow_short)