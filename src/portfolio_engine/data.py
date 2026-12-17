from datetime import date, timedelta
import hashlib
from pathlib import Path

import pandas as pd


def exclusive_end(end_date: str) -> str:
    """
    Convert an inclusive ``"YYYY-MM-DD"`` end date into an exclusive end date
    for APIs (such as ``yfinance``) that treat ``end`` as non-inclusive.

    Raises
    ------
    ValueError
        If ``end_date`` is not a valid ``YYYY-MM-DD`` date string.
    """
    parsed = date.fromisoformat(end_date)
    return (parsed + timedelta(days=1)).isoformat()


def file_sha256(path: Path | str) -> str:
    """
    Compute the hex-encoded SHA-256 digest of a file by reading in 64 KiB chunks.
    """
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_close(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """
    Extract the ``Close`` price columns from a multi-ticker download DataFrame
    in the exact order specified by ``tickers``.

    Parameters
    ----------
    raw : pd.DataFrame
        DataFrame with two-level ``MultiIndex`` columns where level 0 is the
        field name (e.g., ``"Close"``, ``"Volume"``) and level 1 is the
        ticker symbol.
    tickers : tuple[str, ...]
        Non-empty tuple of unique ticker symbols in desired output column order.

    Returns
    -------
    pd.DataFrame
        DataFrame containing only the ``Close`` series for each requested ticker,
        in the order given by ``tickers``.

    Raises
    ------
    TypeError
        If ``tickers`` is a ``str`` or ``raw`` is not a ``pd.DataFrame``.
    ValueError
        If ``tickers`` is empty or contains duplicates, ``raw`` is empty, its
        columns are not a two-level ``MultiIndex``, level 0 lacks a ``"Close"``
        field, any requested ticker is missing, or any requested ticker's
        ``Close`` column is all ``NaN``.
    """
    if isinstance(tickers, str):
        raise TypeError("'tickers' must be a tuple of symbols, not a single string.")

    if not tickers:
        raise ValueError("Requested 'tickers' must not be empty.")

    if len(set(tickers)) != len(tickers):
        raise ValueError("Requested 'tickers' must not contain duplicates.")

    if not isinstance(raw, pd.DataFrame):
        raise TypeError("Input 'raw' must be a pandas DataFrame.")

    if raw.empty:
        raise ValueError("Input 'raw' DataFrame must not be empty.")

    if not isinstance(raw.columns, pd.MultiIndex) or raw.columns.nlevels != 2:
        raise ValueError("Input 'raw' must have two-level MultiIndex columns.")

    if "Close" not in raw.columns.get_level_values(0):
        raise ValueError("Input 'raw' columns must include a 'Close' field.")

    close_df = raw["Close"]

    available_tickers = set(close_df.columns)
    missing_tickers = [ticker for ticker in tickers if ticker not in available_tickers]
    if missing_tickers:
        raise ValueError(
            f"Requested tickers missing from 'Close' data: {', '.join(missing_tickers)}"
        )

    all_nan_mask = close_df[list(tickers)].isna().all()
    all_nan_tickers = [ticker for ticker, is_all_nan in all_nan_mask.items() if is_all_nan]
    if all_nan_tickers:
        raise ValueError(
            f"Requested tickers have all-NaN 'Close' data: {', '.join(all_nan_tickers)}"
        )

    return close_df.loc[:, list(tickers)].copy()