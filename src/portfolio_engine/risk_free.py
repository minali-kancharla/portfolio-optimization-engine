"""Risk-free rate loading and strictly prior as-of lookup."""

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


def risk_free_as_of(
    rf: pd.Series,
    date: pd.Timestamp,
    max_staleness_days: int = 7,
) -> float:
    """
    Return the most recent risk-free observation strictly before ``date``
    (``obs_date < date``), using ``searchsorted``.

    ``rf`` must have a sorted, ascending, unique, timezone-naive
    ``DatetimeIndex``. Raises ``ValueError`` if ``date`` is timezone-aware,
    no observation exists strictly before ``date``, or the latest prior
    observation is older than ``max_staleness_days``.
    """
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
