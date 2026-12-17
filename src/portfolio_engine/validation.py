"""Validation helpers for portfolio optimization inputs."""

from numbers import Real

import numpy as np
import pandas as pd


def validate_covariance_dataframe(cov: pd.DataFrame) -> np.ndarray:
    """Validate a square, finite covariance DataFrame and return a NumPy array."""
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


def validate_mu_series(mu: pd.Series, cov: pd.DataFrame) -> np.ndarray:
    """Validate expected return Series alignment with covariance DataFrame."""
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


def validate_max_weight(max_weight: float, n_assets: int) -> float:
    """Validate a long-only per-asset weight cap in ``[1 / n_assets, 1.0]``."""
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
