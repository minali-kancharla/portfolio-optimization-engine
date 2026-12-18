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

@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"lookbacks": ()}, "lookbacks"),
        ({"lookbacks": (252, 0), "primary_lookback": 252}, "lookbacks"),
        ({"lookbacks": (252, True), "primary_lookback": 252}, "lookbacks"),
        ({"primary_lookback": 100}, "primary_lookback"),
        ({"bootstrap_block_size": 7}, "bootstrap_block_size"),
        ({"bootstrap_block_sizes": (10, -21, 42)}, "block sizes"),
        ({"bootstrap_replicates": 0}, "bootstrap_replicates"),
    ],
    ids=[
        "empty_lookbacks",
        "zero_lookback",
        "bool_lookback",
        "primary_not_listed",
        "block_size_not_listed",
        "negative_block_size",
        "zero_replicates",
    ],
)
def test_rejects_invalid_study_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Config(**kwargs)


def test_default_study_settings_are_consistent():
    cfg = Config()

    assert cfg.primary_lookback in cfg.lookbacks
    assert cfg.bootstrap_block_size in cfg.bootstrap_block_sizes
