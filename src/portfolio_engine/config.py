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