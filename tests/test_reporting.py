import numpy as np
import pandas as pd
import pytest

from portfolio_engine.metrics import summarize_period_returns
from portfolio_engine.reporting import (
    bootstrap_block_size_sensitivity,
    bootstrap_sharpe_diff_table,
    common_window_summary,
)
from portfolio_engine.risk_free import risk_free_for_dates


def _rf(start: str = "2023-06-01", periods: int = 600, rate: float = 0.04) -> pd.Series:
    return pd.Series(rate, index=pd.bdate_range(start, periods=periods), name="rf")


def _daily(start: str, periods: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=periods)
    bench = rng.normal(0.0005, 0.01, periods)
    return pd.DataFrame(
        {
            "equal_weight": bench,
            "other": bench + rng.normal(0.0002, 0.004, periods),
        },
        index=idx,
    )


# --- common_window_summary -------------------------------------------------------


def test_common_window_uses_latest_start_and_matches_direct_metrics():
    long_run = _daily("2024-01-02", 300, seed=1)
    short_run = long_run.iloc[100:].copy()  # same returns, later start
    rf = _rf()

    table = common_window_summary({252: long_run, 504: short_run}, rf, trading_days=252)

    common_start = short_run.index[0]
    window = long_run.loc[common_start:, "other"]
    expected = summarize_period_returns(
        window, risk_free_rate=risk_free_for_dates(rf, window.index), trading_days=252
    )
    for metric, value in expected.items():
        assert table.loc[(252, "other"), metric] == pytest.approx(value)
        assert table.loc[(504, "other"), metric] == pytest.approx(value)


def test_common_window_index_and_columns():
    rf = _rf()
    table = common_window_summary(
        {252: _daily("2024-01-02", 200, 1), 504: _daily("2024-03-01", 150, 2)}, rf
    )

    assert table.index.names == ["lookback", "strategy"]
    assert set(table.index.get_level_values("lookback")) == {252, 504}
    assert {"cagr", "sharpe_ratio", "max_drawdown"} <= set(table.columns)


def test_common_window_rejects_empty_mapping():
    with pytest.raises(ValueError, match="must not be empty"):
        common_window_summary({}, _rf())


def test_common_window_rejects_non_overlapping_runs():
    first = _daily("2024-01-02", 20, 1)
    second = _daily("2025-01-02", 20, 2)

    with pytest.raises(ValueError, match="no data"):
        common_window_summary({252: first, 504: second}, _rf(periods=800))


# --- bootstrap_sharpe_diff_table -------------------------------------------------


def test_bootstrap_table_benchmark_row_is_zero():
    table = bootstrap_sharpe_diff_table(
        _daily("2024-01-02", 200, 5), _rf(), n_boot=200, seed=1
    )

    assert table.index.name == "strategy"
    assert list(table.columns) == ["sharpe_diff_obs", "ci_5th", "ci_95th"]
    assert table.loc["equal_weight"].to_numpy() == pytest.approx([0.0, 0.0, 0.0])


def test_bootstrap_table_is_reproducible_for_a_fixed_seed():
    daily = _daily("2024-01-02", 200, 5)
    rf = _rf()

    a = bootstrap_sharpe_diff_table(daily, rf, n_boot=300, seed=7)
    b = bootstrap_sharpe_diff_table(daily, rf, n_boot=300, seed=7)

    pd.testing.assert_frame_equal(a, b)


def test_bootstrap_table_detects_a_clearly_better_strategy():
    daily = _daily("2024-01-02", 252, 9)
    daily["other"] = daily["equal_weight"] + 0.004

    table = bootstrap_sharpe_diff_table(daily, _rf(), n_boot=500, seed=3)

    assert table.loc["other", "sharpe_diff_obs"] > 0
    assert table.loc["other", "ci_5th"] > 0


def test_bootstrap_table_observed_diff_matches_sharpe_difference():
    daily = _daily("2024-01-02", 250, 4)
    rf = _rf()
    rf_dates = risk_free_for_dates(rf, daily.index)

    table = bootstrap_sharpe_diff_table(daily, rf, n_boot=100, seed=1)

    sharpe = {
        col: summarize_period_returns(daily[col], risk_free_rate=rf_dates)["sharpe_ratio"]
        for col in daily.columns
    }
    assert table.loc["other", "sharpe_diff_obs"] == pytest.approx(
        sharpe["other"] - sharpe["equal_weight"]
    )


def test_bootstrap_table_requires_benchmark_column():
    with pytest.raises(ValueError, match="benchmark"):
        bootstrap_sharpe_diff_table(
            _daily("2024-01-02", 100, 1).drop(columns="equal_weight"), _rf(), n_boot=50
        )


# --- bootstrap_block_size_sensitivity --------------------------------------------


def test_block_size_sensitivity_shape_and_constant_point_estimate():
    daily = _daily("2024-01-02", 200, 5)

    table = bootstrap_block_size_sensitivity(
        daily, _rf(), (5, 21), n_boot=200, seed=2
    )

    assert table.index.names == ["block_size", "strategy"]
    assert set(table.index.get_level_values("block_size")) == {5, 21}
    obs = table["sharpe_diff_obs"].unstack("block_size")
    assert obs[5].to_numpy() == pytest.approx(obs[21].to_numpy())


def test_block_size_sensitivity_rejects_empty_block_sizes():
    with pytest.raises(ValueError, match="must not be empty"):
        bootstrap_block_size_sensitivity(_daily("2024-01-02", 100, 1), _rf(), ())
