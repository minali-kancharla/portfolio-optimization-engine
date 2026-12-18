"""Canonical file names and loaders for backtest result artifacts.

Every script that writes or reads results goes through this module, so a file
name is defined in exactly one place.
"""

from numbers import Integral
from pathlib import Path

import pandas as pd

CSV_KINDS = frozenset(
    {
        "daily_returns",
        "summary",
        "weights_history",
        "bootstrap",
        "bootstrap_sensitivity",
    }
)
FIGURE_KINDS = frozenset({"wealth_linear", "wealth_log", "drawdowns", "weights"})
COMMON_WINDOW_FILENAME = "common_window_summary.csv"

_RUN_HINT = "Run scripts/run_backtest.py first."


def _validate_lookback(lookback: int) -> int:
    if isinstance(lookback, bool) or not isinstance(lookback, Integral):
        raise ValueError("lookback must be a positive integer.")
    if int(lookback) <= 0:
        raise ValueError("lookback must be a positive integer.")
    return int(lookback)


def result_csv_path(results_dir: Path, kind: str, lookback: int) -> Path:
    """Return the canonical CSV path ``lb<lookback>_<kind>.csv`` in ``results_dir``."""
    if kind not in CSV_KINDS:
        raise ValueError(
            f"Unsupported result kind {kind!r}; expected one of {sorted(CSV_KINDS)}."
        )
    return Path(results_dir) / f"lb{_validate_lookback(lookback)}_{kind}.csv"


def result_figure_path(results_dir: Path, kind: str, lookback: int) -> Path:
    """Return the canonical figure path ``lb<lookback>_<kind>.png`` in ``results_dir``."""
    if kind not in FIGURE_KINDS:
        raise ValueError(
            f"Unsupported figure kind {kind!r}; expected one of {sorted(FIGURE_KINDS)}."
        )
    return Path(results_dir) / f"lb{_validate_lookback(lookback)}_{kind}.png"


def common_window_csv_path(results_dir: Path) -> Path:
    """Return the path of the common-window comparison table."""
    return Path(results_dir) / COMMON_WINDOW_FILENAME


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}. {_RUN_HINT}")
    return path


def load_daily_returns(results_dir: Path, lookback: int) -> pd.DataFrame:
    """Load daily strategy returns (DatetimeIndex, one column per strategy)."""
    path = _require_file(result_csv_path(results_dir, "daily_returns", lookback))
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_weights_history(results_dir: Path, lookback: int) -> pd.DataFrame:
    """Load per-rebalance target weights with ``rebalance_date`` parsed as dates."""
    path = _require_file(result_csv_path(results_dir, "weights_history", lookback))
    return pd.read_csv(path, parse_dates=["rebalance_date"])


def load_summary(results_dir: Path, lookback: int) -> pd.DataFrame:
    """Load the per-strategy summary table indexed by strategy name."""
    path = _require_file(result_csv_path(results_dir, "summary", lookback))
    return pd.read_csv(path, index_col=0)
