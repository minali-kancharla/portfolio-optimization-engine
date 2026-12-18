"""Project-wide settings. Change values here, never inside analysis code."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

# config.py -> portfolio_engine -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    """Frozen study settings, validated when created."""

    tickers: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL")
    start_date: str = "2021-12-16"  # first price used
    end_date: str = "2026-12-16"  # last session, inclusive
    trading_days: int = 252  # annualization convention
    risk_free_rate: float = 0.0439  # annual, decimal; DGS3MO on 2026-12-15
    data_dir: Path = PROJECT_ROOT / "data"
    results_dir: Path = PROJECT_ROOT / "results"

    def __post_init__(self) -> None:
        if not self.tickers:
            raise ValueError("tickers must not be empty")
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("tickers must not contain duplicates")
        if date.fromisoformat(self.start_date) >= date.fromisoformat(self.end_date):
            raise ValueError("start_date must be earlier than end_date")
        if self.trading_days <= 0:
            raise ValueError("trading_days must be positive")
        if not 0 <= self.risk_free_rate < 1:
            raise ValueError(
                "risk_free_rate must be a decimal such as 0.0439, not 4.39"
            )

LB504_DAILY_RETURNS_FILENAME = "lb504_daily_returns.csv"
LB504_SUMMARY_FILENAME = "lb504_summary.csv"
LB504_WEIGHTS_HISTORY_FILENAME = "lb504_weights_history.csv"


def get_results_dir() -> Path:
    cfg = Config()
    res_dir = getattr(cfg, "results_dir", None)
    if res_dir is not None:
        return Path(res_dir)
    return Path(__file__).resolve().parents[2] / "results"


_RESULT_KINDS = frozenset({"daily_returns", "summary", "weights_history"})


def result_csv_path(results_dir: Path, kind: str, lookback: int) -> Path:
    """Return the canonical CSV path for a backtest result artifact."""
    if kind not in _RESULT_KINDS:
        raise ValueError(
            f"Unsupported result kind {kind!r}; expected one of {sorted(_RESULT_KINDS)}."
        )
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback <= 0:
        raise ValueError("lookback must be a positive integer.")
    return Path(results_dir) / f"lb{lookback}_{kind}.csv"
