import pandas as pd


def extract_close(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """
    Extract the ``Close`` price columns from a multi-ticker download DataFrame
    in the exact order specified by ``tickers``.

    Parameters
    ----------
    raw : pd.DataFrame
        DataFrame with a two-level column ``MultiIndex`` (e.g., field on level 0
        such as ``"Close"`` / ``"Volume"``, and ticker on level 1).
    tickers : tuple[str, ...]
        Requested ticker symbols in desired output column order.

    Returns
    -------
    pd.DataFrame
        DataFrame containing only the ``Close`` series for each requested ticker,
        with column names matching ``tickers`` in order.

    Raises
    ------
    TypeError
        If ``raw`` is not a ``pd.DataFrame``.
    ValueError
        If ``raw`` is empty, its columns are not a two-level ``MultiIndex``,
        it lacks a ``"Close"`` field, or any requested ticker is missing.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("Input 'raw' must be a pandas DataFrame.")

    if raw.empty:
        raise ValueError("Input 'raw' DataFrame must not be empty.")

    if not isinstance(raw.columns, pd.MultiIndex) or raw.columns.nlevels != 2:
        raise ValueError("Input 'raw' must have two-level MultiIndex columns.")

    close_level = None
    for level in range(raw.columns.nlevels):
        if "Close" in raw.columns.get_level_values(level):
            close_level = level
            break

    if close_level is None:
        raise ValueError("Input 'raw' columns must include a 'Close' field.")

    ticker_level = 1 - close_level
    close_df = raw.xs("Close", axis=1, level=close_level)
    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame(name=raw.columns.get_level_values(ticker_level)[0])

    available_tickers = set(close_df.columns)
    missing_tickers = [ticker for ticker in tickers if ticker not in available_tickers]
    if missing_tickers:
        raise ValueError(
            f"Requested tickers missing from 'Close' data: {', '.join(missing_tickers)}"
        )

    result = close_df.loc[:, list(tickers)].copy()
    result.columns = list(tickers)
    return result