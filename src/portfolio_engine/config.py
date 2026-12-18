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
    lookbacks: tuple[int, ...] = (252, 504, 756)  # trailing window lengths, trading days
    primary_lookback: int = 504  # lookback used for bootstrap and headline figures
    bootstrap_block_size: int = 21  # trading days per resampled block
    bootstrap_block_sizes: tuple[int, ...] = (10, 21, 42)  # sensitivity check
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 2026  # fixed so reported intervals are reproducible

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
        if not self.lookbacks or any(
            isinstance(lb, bool) or not isinstance(lb, int) or lb <= 0
            for lb in self.lookbacks
        ):
            raise ValueError("lookbacks must be a non-empty tuple of positive integers")
        if self.primary_lookback not in self.lookbacks:
            raise ValueError("primary_lookback must be one of lookbacks")
        if self.bootstrap_block_size <= 0 or any(
            b <= 0 for b in self.bootstrap_block_sizes
        ):
            raise ValueError("bootstrap block sizes must be positive")
        if self.bootstrap_block_size not in self.bootstrap_block_sizes:
            raise ValueError("bootstrap_block_size must be one of bootstrap_block_sizes")
        if self.bootstrap_replicates <= 0:
            raise ValueError("bootstrap_replicates must be positive")
