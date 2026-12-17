import pytest

from portfolio_engine import Config


def test_default_config_is_valid():
    cfg = Config()
    assert cfg.trading_days == 252
    assert len(cfg.tickers) == 5

def test_rejects_percent_style_risk_free_rate():
    with pytest.raises(ValueError):
        Config(risk_free_rate=4.39)

def test_rejects_start_date_after_end_date():
    with pytest.raises(ValueError):
        Config(start_date="2026-12-16", end_date="2021-12-16")