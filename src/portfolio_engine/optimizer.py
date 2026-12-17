"""Mean-variance portfolio optimization routines."""

from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from portfolio_engine.portfolio import portfolio_return, validate_weights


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


def _validate_max_weight(max_weight: float, n_assets: int) -> float:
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
    return min(float(max_weight), 1.0)


def _greedy_return_bound(
    mu_values: np.ndarray,
    max_weight: float,
    descending: bool,
) -> float:
    order = np.argsort(mu_values)
    if descending:
        order = order[::-1]
    remaining = 1.0
    total_return = 0.0
    for idx in order:
        if remaining <= 0.0:
            break
        alloc = min(max_weight, remaining)
        total_return += alloc * float(mu_values[idx])
        remaining -= alloc
    return float(total_return)


def _max_feasible_return(mu_values: np.ndarray, max_weight: float) -> float:
    """Compute maximum achievable long-only return for ``max_weight``."""
    return _greedy_return_bound(mu_values, max_weight=max_weight, descending=True)


def _min_feasible_return(mu_values: np.ndarray, max_weight: float) -> float:
    """Compute minimum achievable long-only return for ``max_weight``."""
    return _greedy_return_bound(mu_values, max_weight=max_weight, descending=False)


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
    max_weight: float = 1.0,
) -> pd.Series:
    """
    Find portfolio weights minimizing ``w^T @ cov @ w``.

    Parameters
    ----------
    cov : pd.DataFrame
        Square, finite covariance DataFrame with matching row and column labels.
    allow_short : bool, default False
        If False, constrain weights to ``[0.0, max_weight]``. If True, allow
        unbounded weights subject only to ``sum(w) == 1``; ``max_weight`` must
        remain at its default ``1.0`` when ``allow_short=True``.
    max_weight : float, default 1.0
        Upper weight bound per asset when ``allow_short=False``; must lie in
        ``[1 / n_assets, 1.0]``.

    Returns
    -------
    pd.Series
        Validated portfolio weights indexed by ``cov.columns``.

    Raises
    ------
    TypeError
        If ``cov`` is not a pandas DataFrame or ``max_weight`` is not numeric.
    ValueError
        If ``cov`` is invalid or misaligned, ``max_weight`` is out of bounds or
        non-finite, or ``allow_short=True`` is combined with ``max_weight != 1.0``.
    RuntimeError
        If SLSQP fails to converge or post-cleaning weights are invalid.
    """
    cov_matrix = _validate_covariance_dataframe(cov)
    tickers = list(cov.columns)
    n_assets = len(tickers)

    if isinstance(max_weight, bool) or not isinstance(max_weight, Real):
        raise TypeError("'max_weight' must be a number.")
    if not np.isfinite(max_weight):
        raise ValueError("'max_weight' must be finite.")

    if allow_short:
        if not np.isclose(float(max_weight), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError(
                "'max_weight' cannot be set other than 1.0 when allow_short=True."
            )
        bounds = None
    else:
        cap = _validate_max_weight(max_weight, n_assets)
        bounds = [(0.0, cap)] * n_assets

    x0 = np.full(n_assets, 1.0 / n_assets, dtype=float)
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

def minimum_variance_for_target_return(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_return: float,
    max_weight: float = 1.0,
) -> pd.Series:
    """
    Find long-only portfolio weights minimizing ``w^T @ cov @ w`` subject to
    ``w^T @ mu == target_return`` and ``0 <= w_i <= max_weight``.
    """
    cov_matrix = _validate_covariance_dataframe(cov)
    mu_values = _validate_mu_series(mu, cov)
    tickers = list(cov.columns)
    n_assets = len(tickers)

    cap = _validate_max_weight(max_weight, n_assets)

    if isinstance(target_return, bool) or not isinstance(target_return, Real):
        raise TypeError("'target_return' must be a number.")
    target = float(target_return)
    if not np.isfinite(target):
        raise ValueError("'target_return' must be finite.")

    min_ret = _min_feasible_return(mu_values, cap)
    max_ret = _max_feasible_return(mu_values, cap)
    if target < min_ret - 1e-9 or target > max_ret + 1e-9:
        raise ValueError(
            f"'target_return' ({target}) is outside feasible range "
            f"[{min_ret:.6g}, {max_ret:.6g}]."
        )

    x0 = np.full(n_assets, 1.0 / n_assets, dtype=float)
    bounds = [(0.0, cap)] * n_assets
    constraints = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        {"type": "eq", "fun": lambda w: float(w @ mu_values - target)},
    ]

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
            f"Target-return minimum variance optimization failed: {result.message}"
        )

    cleaned = _clean_and_validate_weights(result.x, tickers, allow_short=False)
    achieved = portfolio_return(cleaned, mu)
    if abs(achieved - target) > 1e-8:
        raise RuntimeError(
            f"Achieved return ({achieved:.10g}) differs from target_return "
            f"({target:.10g}) by more than 1e-8."
        )
    return cleaned


def maximum_sharpe_portfolio(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
    allow_short: bool = False,
    max_weight: float = 1.0,
    x0: Sequence[float] | np.ndarray | None = None,
) -> pd.Series:
    """Find portfolio weights maximizing the Sharpe ratio over ``mu`` and ``cov``."""
    cov_matrix = _validate_covariance_dataframe(cov)
    mu_values = _validate_mu_series(mu, cov)
    tickers = list(cov.columns)
    n_assets = len(tickers)

    if not allow_short:
        effective_cap = _validate_max_weight(max_weight, n_assets)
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