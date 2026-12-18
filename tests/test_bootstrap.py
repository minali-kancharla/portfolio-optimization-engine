import numpy as np
import pandas as pd
import pytest

from portfolio_engine.bootstrap import paired_block_bootstrap_sharpe_diff


def test_paired_bootstrap_scaled_series_has_zero_ci():
    idx = pd.bdate_range("2025-01-02", periods=150)
    rng = np.random.default_rng(10)
    bench = pd.Series(rng.normal(0.0005, 0.01, size=len(idx)), index=idx)
    strat = 2.0 * bench

    res = paired_block_bootstrap_sharpe_diff(
        strat, bench, block_size=21, n_boot=1000, rf_daily=0.0, seed=42
    )

    assert res["sharpe_diff_obs"] == pytest.approx(0.0, abs=1e-12)
    assert res["ci_5th"] == pytest.approx(0.0, abs=1e-12)
    assert res["ci_95th"] == pytest.approx(0.0, abs=1e-12)


def test_paired_bootstrap_constant_rf_series_matches_scalar():
    idx = pd.bdate_range("2025-01-02", periods=120)
    rng = np.random.default_rng(21)
    bench = pd.Series(rng.normal(0.0004, 0.011, size=len(idx)), index=idx)
    strat = pd.Series(rng.normal(0.0009, 0.012, size=len(idx)), index=idx)
    rf_val = 0.04 / 252.0
    rf_series = pd.Series(rf_val, index=idx)

    scalar_res = paired_block_bootstrap_sharpe_diff(
        strat, bench, block_size=21, n_boot=500, rf_daily=rf_val, seed=77
    )
    series_res = paired_block_bootstrap_sharpe_diff(
        strat, bench, block_size=21, n_boot=500, rf_daily=rf_series, seed=77
    )

    assert series_res == scalar_res


def test_paired_bootstrap_mismatched_index_raises():
    idx1 = pd.bdate_range("2025-01-02", periods=50)
    idx2 = pd.bdate_range("2025-01-03", periods=50)
    s1 = pd.Series(np.full(50, 0.001), index=idx1)
    s2 = pd.Series(np.full(50, 0.001), index=idx2)

    with pytest.raises(ValueError, match="exact same index"):
        paired_block_bootstrap_sharpe_diff(s1, s2)


def test_paired_bootstrap_non_series_raises_type_error():
    idx = pd.bdate_range("2025-01-02", periods=20)
    s = pd.Series(np.full(20, 0.001), index=idx)

    with pytest.raises(TypeError, match="pandas Series"):
        paired_block_bootstrap_sharpe_diff([0.001] * 20, s)  # type: ignore[arg-type]


def test_paired_bootstrap_block_size_greater_than_n_runs():
    idx = pd.bdate_range("2025-01-02", periods=15)
    rng = np.random.default_rng(33)
    bench = pd.Series(rng.normal(0.0003, 0.01, size=len(idx)), index=idx)
    strat = pd.Series(rng.normal(0.0007, 0.01, size=len(idx)), index=idx)

    res = paired_block_bootstrap_sharpe_diff(
        strat, bench, block_size=100, n_boot=200, seed=11
    )

    assert set(res.keys()) == {"sharpe_diff_obs", "ci_5th", "ci_95th"}
    assert np.isfinite(res["sharpe_diff_obs"])
    assert res["ci_5th"] <= res["ci_95th"]


def test_paired_bootstrap_rejects_short_series_non_int_params_and_nan_rf():
    idx = pd.bdate_range("2025-01-02", periods=10)
    s = pd.Series(np.full(10, 0.001), index=idx)

    with pytest.raises(ValueError, match="at least 2"):
        paired_block_bootstrap_sharpe_diff(s.iloc[:1], s.iloc[:1])

    with pytest.raises(ValueError, match="block_size"):
        paired_block_bootstrap_sharpe_diff(s, s, block_size=2.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="n_boot"):
        paired_block_bootstrap_sharpe_diff(s, s, n_boot=10.0)  # type: ignore[arg-type]

    bad_rf = pd.Series(0.0001, index=idx)
    bad_rf.iloc[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        paired_block_bootstrap_sharpe_diff(s, s, rf_daily=bad_rf)
