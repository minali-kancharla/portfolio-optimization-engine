import pytest

from portfolio_engine import Config


def test_default_config_is_valid():
    cfg = Config()
    assert cfg.trading_days == 252
    assert len(cfg.tickers) == 5