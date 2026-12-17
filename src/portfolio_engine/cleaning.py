"""Data-cleaning and anomaly-flagging helpers for price series."""

import pandas as pd

from portfolio_engine.returns import simple_returns


def drop_incomplete_rows(prices: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Drop any row containing at least one ``NaN`` value without imputing data.

    Returns
    -------
    tuple[pd.DataFrame, int]
        Cleaned DataFrame and the number of rows dropped.

    Raises
    ------
    TypeError
        If ``prices`` is not a ``pd.DataFrame``.
    ValueError
        If no rows remain after dropping incomplete rows.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("Input 'prices' must be a pandas DataFrame.")

    original_rows = len(prices)
    cleaned = prices.dropna(how="any").copy()
    dropped_count = original_rows - len(cleaned)

    if cleaned.empty:
        raise ValueError("No rows remain after dropping incomplete rows.")

    return cleaned, dropped_count


def find_extreme_moves(prices: pd.DataFrame, threshold: float = 0.25) -> pd.Series:
    """
    Flag daily returns whose absolute magnitude strictly exceeds ``threshold``.

    Returns a ``pd.Series`` named ``"return"`` indexed by ``(date, ticker)``.
    Does not modify or remove observations from ``prices``.

    Raises
    ------
    ValueError
        If ``threshold`` is not positive or is ``NaN``.
    """
    if not threshold > 0:
        raise ValueError("'threshold' must be positive.")

    returns_df = simple_returns(prices)
    stacked = returns_df.stack()
    stacked.index = stacked.index.set_names(["date", "ticker"])

    flagged = stacked[stacked.abs() > threshold].copy()
    flagged.name = "return"
    return flagged


def inspect_move_windows(
    prices: pd.DataFrame,
    flagged: pd.Series,
    window: int = 3,
) -> dict[tuple[pd.Timestamp, str], pd.DataFrame]:
    """
    Build surrounding price and return windows for each flagged ``(date, ticker)`` move.

    Computes ``prices.pct_change()`` once over the full price history before slicing
    each window so leading window rows retain accurate prior-day returns.

    Raises
    ------
    TypeError
        If ``prices`` is not a ``pd.DataFrame`` or ``flagged`` is not a ``pd.Series``.
    ValueError
        If ``window`` is negative, ``prices.index`` is not unique, or a flagged date
        or ticker is missing from ``prices``.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("Input 'prices' must be a pandas DataFrame.")
    if not isinstance(flagged, pd.Series):
        raise TypeError("Input 'flagged' must be a pandas Series.")
    if window < 0:
        raise ValueError("'window' must be non-negative.")
    if not prices.index.is_unique:
        raise ValueError("Input 'prices' index must be unique.")

    returns_df = prices.pct_change()
    windows: dict[tuple[pd.Timestamp, str], pd.DataFrame] = {}

    for idx_key in flagged.index:
        if not isinstance(idx_key, tuple) or len(idx_key) != 2:
            raise ValueError(
                f"Flagged index key {idx_key!r} must be a (date, ticker) pair."
            )

        raw_dt, ticker = idx_key
        if ticker not in prices.columns:
            raise ValueError(f"Ticker {ticker!r} not found in prices columns.")

        dt = pd.Timestamp(raw_dt)
        if dt not in prices.index:
            raise ValueError(f"Date {dt.strftime('%Y-%m-%d')} not found in prices index.")

        pos = int(prices.index.get_loc(dt))
        start_pos = max(0, pos - window)
        end_pos = min(len(prices), pos + window + 1)

        price_slice = prices.iloc[start_pos:end_pos][ticker]
        ret_slice = returns_df.iloc[start_pos:end_pos][ticker]
        slice_df = pd.DataFrame(
            {
                "price": price_slice,
                "daily_ret": ret_slice,
                "flagged": price_slice.index == dt,
            },
            index=price_slice.index,
        )
        windows[(dt, ticker)] = slice_df

    return windows