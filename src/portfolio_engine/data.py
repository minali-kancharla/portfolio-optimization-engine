from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
import yfinance as yf
from portfolio_engine.config import Config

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

def save_prices(prices: pd.DataFrame, path: Path | str) -> str:
    """
    Save a price DataFrame to CSV with a ``Date`` index column and return its
    SHA-256 digest.

    Raises
    ------
    TypeError
        If ``prices`` is not a ``pd.DataFrame``.
    ValueError
        If ``prices`` is empty.
    FileExistsError
        If ``path`` already exists.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("Input 'prices' must be a pandas DataFrame.")

    if prices.empty:
        raise ValueError("Input 'prices' DataFrame must not be empty.")

    file_path = Path(path)
    if file_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {file_path}")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(file_path, index_label="Date")
    return file_sha256(file_path)

def load_prices(path: Path | str) -> pd.DataFrame:
    """
    Load a saved price CSV with ``Date`` parsed as the DataFrame index.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the loaded DataFrame contains no rows or cannot be parsed cleanly.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Price file not found: {file_path}")

    df = pd.read_csv(file_path, index_col="Date", parse_dates=["Date"])
    if df.empty:
        raise ValueError(f"Loaded price file contains no rows: {file_path}")

    return df

def build_manifest(
    prices: pd.DataFrame,
    sha256: str,
    config: Config,
    library_versions: dict[str, str],
    downloaded_at: datetime,
) -> dict[str, object]:
    """
    Build a reproducibility manifest dictionary for a saved price dataset.

    Raises
    ------
    TypeError
        If ``prices`` is not a ``pd.DataFrame``.
    ValueError
        If ``prices`` is empty, ``prices.columns`` does not match
        ``config.tickers``, or ``downloaded_at`` is timezone-naive.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("Input 'prices' must be a pandas DataFrame.")

    if prices.empty:
        raise ValueError("Input 'prices' DataFrame must not be empty.")

    actual_tickers = list(prices.columns)
    expected_tickers = list(config.tickers)
    if actual_tickers != expected_tickers:
        raise ValueError(
            f"Price columns {actual_tickers} do not match config tickers {expected_tickers}."
        )

    if downloaded_at.tzinfo is None or downloaded_at.tzinfo.utcoffset(downloaded_at) is None:
        raise ValueError("Input 'downloaded_at' must be timezone-aware.")

    first_ts = pd.Timestamp(prices.index[0])
    last_ts = pd.Timestamp(prices.index[-1])
    utc_timestamp = downloaded_at.astimezone(timezone.utc).isoformat()

    return {
        "tickers": expected_tickers,
        "requested_start": config.start_date,
        "requested_end": config.end_date,
        "first_date": first_ts.strftime("%Y-%m-%d"),
        "last_date": last_ts.strftime("%Y-%m-%d"),
        "n_rows": int(len(prices)),
        "auto_adjust": True,
        "sha256": sha256,
        "library_versions": dict(library_versions),
        "downloaded_at_utc": utc_timestamp,
    }

def write_manifest(manifest: dict[str, object], path: Path | str) -> None:
    """
    Write a manifest dictionary as indented JSON without overwriting existing files.

    Raises
    ------
    FileExistsError
        If ``path`` already exists.
    """
    file_path = Path(path)
    if file_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {file_path}")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

def download_prices(config: Config) -> pd.DataFrame:
    """
    Download historical price data via ``yfinance``, extract adjusted ``Close``
    columns in ``config.tickers`` order, and verify freshness against
    ``config.end_date``.

    Raises
    ------
    ValueError
        If the downloaded data's last date is more than 5 calendar days before
        ``config.end_date``, or if validation in ``extract_close`` fails.
    """
    raw = yf.download(
        tickers=list(config.tickers),
        start=config.start_date,
        end=exclusive_end(config.end_date),
        auto_adjust=True,
        progress=False,
    )
    prices = extract_close(raw, config.tickers)

    last_date = pd.Timestamp(prices.index[-1])
    expected_end = pd.Timestamp(config.end_date)
    staleness_days = (expected_end - last_date).days
    if staleness_days > 5:
        raise ValueError(
            f"Downloaded data ends on {last_date.strftime('%Y-%m-%d')}, which is "
            f"{staleness_days} days before requested end_date {expected_end.strftime('%Y-%m-%d')}."
        )

    return prices