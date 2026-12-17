import numpy as np
import pandas as pd


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily simple returns from historical prices using the formula:
        r_t = (P_t - P_{t-1}) / P_{t-1}

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame of historical prices indexed by date (rows must be in
        chronological order with unique dates) with asset names as columns.

    Returns
    -------
    pd.DataFrame
        DataFrame of daily simple returns with the first row dropped (no prior
        price), preserving the remaining date index and original column names.

    Raises
    ------
    TypeError
        If `prices` is not a pandas DataFrame or contains non-numeric columns.
    ValueError
        If `prices` has fewer than two rows, contains missing values, contains
        any price less than or equal to zero, contains infinite values, is
        not sorted in chronological order, or contains duplicate dates.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("Input 'prices' must be a pandas DataFrame.")

    non_numeric = [
        col for col, dtype in prices.dtypes.items() if not pd.api.types.is_numeric_dtype(dtype)
    ]
    if non_numeric:
        raise TypeError(f"Input 'prices' contains non-numeric columns: {non_numeric}")

    if len(prices) < 2:
        raise ValueError("Input 'prices' must contain at least two rows to compute returns.")

    if prices.isna().any().any():
        raise ValueError("Input 'prices' contains missing (NaN/NA) values.")

    if (prices <= 0).any().any():
        raise ValueError("Input 'prices' contains non-positive prices (<= 0).")

    if np.isinf(prices).any().any():
        raise ValueError("Input 'prices' contains infinite values.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Input 'prices' must be sorted in chronological order.")

    if not prices.index.is_unique:
        raise ValueError("Input 'prices' contains duplicate dates.")

    returns = prices.pct_change().iloc[1:]
    return returns