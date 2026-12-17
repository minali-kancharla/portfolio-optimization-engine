from datetime import date
import pytest

from portfolio_engine.config import Config


def test_default_config_is_valid():
    cfg = Config()

    assert 0.0 <= cfg.risk_free_rate < 1.0
    assert date.fromisoformat(cfg.start_date) < date.fromisoformat(cfg.end_date)


def test_rejects_percent_style_risk_free_rate():
    with pytest.raises(ValueError, match="decimal"):
        Config(risk_free_rate=5.0)


def test_rejects_start_date_after_end_date():
    with pytest.raises(ValueError, match="start_date must be earlier than end_date"):
        Config(
            start_date="2026-12-31",
            end_date="2026-01-01",
        )