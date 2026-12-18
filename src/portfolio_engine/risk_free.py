"""Risk-free rate loading and strictly prior as-of lookup."""

from collections.abc import Iterable
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd


def load_risk_free_series(
    path: str | Path,
    expected_column: str | None = None,
) -> pd.Series:
    """
    Load a FRED-style percentage yield CSV, convert percent to decimal (``/ 100``),
    drop missing values (blanks and ``"."``), and validate that the index is
    sorted, unique, timezone-naive, and values lie in ``[0.0, 1.0)``.

    If ``expected_column`` is provided, raise ``ValueError`` if that column is
    not present in the CSV header. Returns a ``pd.Series`` named ``"rf"``.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Risk-free CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path, na_values=["", "."])
    if df.shape[1] < 2:
        raise ValueError("Risk-free CSV must contain date and rate columns.")

    date_col = df.columns[0]
    if expected_column is not None:
        if expected_column not in df.columns:
            raise ValueError(
                f"Expected column {expected_column!r} not found in CSV columns "
                f"{list(df.columns)}."
            )
        rate_col = expected_column
    else:
        rate_col = df.columns[1]

    parsed_dates = pd.to_datetime(df[date_col], errors="raise")
    dt_index = pd.DatetimeIndex(parsed_dates)
    if dt_index.tz is not None:
        raise ValueError("Risk-free index must be timezone-naive.")

    raw_rates = pd.to_numeric(df[rate_col], errors="raise")
    s = pd.Series(
        raw_rates.to_numpy(dtype=float), index=dt_index, name="rf"
    ).dropna()

    if s.empty:
        raise ValueError("Risk-free series has no non-missing observations.")
    if not s.index.is_unique:
        raise ValueError("Risk-free series dates must be unique.")
    if not s.index.is_monotonic_increasing:
        raise ValueError("Risk-free series dates must be sorted ascending.")

    dec_rates = s.to_numpy(dtype=float) / 100.0
    if not np.all(np.isfinite(dec_rates)):
        raise ValueError("Risk-free rates must be finite.")
    if np.any(dec_rates < 0.0) or np.any(dec_rates >= 1.0):
        raise ValueError("Risk-free rates in decimal form must lie in [0.0, 1.0).")

    return pd.Series(dec_rates, index=s.index, name="rf")


def _validate_rf_inputs(
    rf: pd.Series,
    max_staleness_days: int,
) -> int:
    if not isinstance(rf, pd.Series):
        raise TypeError("'rf' must be a pandas Series.")
    if not isinstance(rf.index, pd.DatetimeIndex):
        raise TypeError("'rf.index' must be a pandas DatetimeIndex.")
    if rf.index.tz is not None:
        raise ValueError("'rf.index' must be timezone-naive.")
    if not rf.index.is_unique:
        raise ValueError("'rf.index' must contain unique timestamps.")
    if not rf.index.is_monotonic_increasing:
        raise ValueError("'rf.index' must be sorted in ascending order.")
    if isinstance(max_staleness_days, bool) or not isinstance(
        max_staleness_days, Integral
    ):
        raise TypeError("'max_staleness_days' must be an integer.")
    staleness_limit = int(max_staleness_days)
    if staleness_limit < 0:
        raise ValueError("'max_staleness_days' must be non-negative.")
    return staleness_limit


def risk_free_as_of(
    rf: pd.Series,
    date: pd.Timestamp,
    max_staleness_days: int = 7,
) -> float:
    """
    Return the most recent risk-free observation strictly before ``date``
    (``obs_date < date``), using ``searchsorted``.
    """
    staleness_limit = _validate_rf_inputs(rf, max_staleness_days)

    target = pd.Timestamp(date)
    if pd.isna(target):
        raise ValueError("'date' must be a valid timestamp.")
    if target.tzinfo is not None:
        raise ValueError("'date' must be timezone-naive.")

    pos = int(rf.index.searchsorted(target, side="left")) - 1
    if pos < 0:
        raise ValueError(
            f"No risk-free observation available strictly before {target}."
        )

    latest_ts = rf.index[pos]
    age_days = (target - latest_ts).days
    if age_days > staleness_limit:
        raise ValueError(
            f"Latest risk-free observation ({latest_ts.date()}) is {age_days} "
            f"days old as of {target.date()}, exceeding max_staleness_days="
            f"{staleness_limit}."
        )

    return float(rf.iloc[pos])


def risk_free_for_dates(
    rf: pd.Series,
    dates: Iterable[pd.Timestamp] | pd.DatetimeIndex,
    max_staleness_days: int = 7,
) -> pd.Series:
    """
    For each timestamp in ``dates``, return the most recent observation strictly
    before that date (``obs_date < d``) using ``searchsorted``.

    Raises ``ValueError`` if any date lacks a strictly prior observation or
    exceeds ``max_staleness_days``. Returns a ``pd.Series`` named ``"rf"``
    indexed by a ``DatetimeIndex`` matching ``dates``.
    """
    staleness_limit = _validate_rf_inputs(rf, max_staleness_days)

    if isinstance(dates, (str, bytes)) or not isinstance(dates, Iterable):
        raise TypeError("'dates' must be an iterable of timestamps.")

    dt_index = pd.DatetimeIndex(pd.to_datetime(list(dates), errors="raise"))
    if dt_index.isna().any():
        raise ValueError("'dates' must not contain NaT values.")
    if dt_index.tz is not None:
        raise ValueError("'dates' must be timezone-naive.")

    if len(dt_index) == 0:
        return pd.Series(dtype=float, index=dt_index, name="rf")

    positions = rf.index.searchsorted(dt_index, side="left") - 1
    if np.any(positions < 0):
        bad_idx = int(np.flatnonzero(positions < 0)[0])
        raise ValueError(
            f"No risk-free observation available strictly before {dt_index[bad_idx]}."
        )

    obs_dates = rf.index[positions]
    age_days = (dt_index - obs_dates).days
    stale_mask = np.asarray(age_days) > staleness_limit
    if np.any(stale_mask):
        bad_idx = int(np.flatnonzero(stale_mask)[0])
        raise ValueError(
            f"Latest risk-free observation ({obs_dates[bad_idx].date()}) is "
            f"{int(age_days[bad_idx])} days old as of {dt_index[bad_idx].date()}, "
            f"exceeding max_staleness_days={staleness_limit}."
        )

    values = rf.to_numpy(dtype=float)[positions]
    return pd.Series(values, index=dt_index, name="rf")
