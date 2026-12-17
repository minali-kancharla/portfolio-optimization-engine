"""Feasible return bound helpers under long-only weight caps."""

import numpy as np

from portfolio_engine.validation import validate_max_weight


def _validate_mu_array(mu_values: np.ndarray) -> np.ndarray:
    arr = np.asarray(mu_values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("'mu_values' must be a non-empty 1-D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("'mu_values' must contain only finite values.")
    return arr


def _greedy_return_bound(
    mu_values: np.ndarray,
    max_weight: float,
    descending: bool,
) -> float:
    arr = _validate_mu_array(mu_values)
    cap = validate_max_weight(max_weight, arr.size)

    order = np.argsort(arr)
    if descending:
        order = order[::-1]

    remaining = 1.0
    total_return = 0.0
    for idx in order:
        if remaining <= 0.0:
            break
        alloc = min(cap, remaining)
        total_return += alloc * float(arr[idx])
        remaining -= alloc
    return float(total_return)


def max_feasible_return(mu_values: np.ndarray, max_weight: float) -> float:
    """Compute maximum achievable long-only return for ``max_weight``."""
    return _greedy_return_bound(
        mu_values, max_weight=max_weight, descending=True
    )


def min_feasible_return(mu_values: np.ndarray, max_weight: float) -> float:
    """Compute minimum achievable long-only return for ``max_weight``."""
    return _greedy_return_bound(
        mu_values, max_weight=max_weight, descending=False
    )
