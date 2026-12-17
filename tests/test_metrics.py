import numpy as np
import pandas as pd
import pytest

from portfolio_engine.metrics import compute_max_drawdown, summarize_period_returns


def test_max_drawdown_captures_day_one_loss_and_peak_to_trough():
    assert compute_max_drawdown(np.array([-0.10, 0.0])) == pytest.approx(-0.10)
    assert compute_max_drawdown(
        np.array([0.10, -0.10, 0.05])
    ) == pytest.approx(-0.10)


def test_summarize_period_returns_hand_computed_values():
    s = pd.Series([0.10, 0.10])
    td = 252
    rf = 0.02
    out = summarize_period_returns(s, risk_free_rate=rf, trading_days=td)

    expected_ann_ret = 0.10 * td
    expected_cum_ret = 1.10 * 1.10 - 1.0
    expected_cagr = (1.0 + expected_cum_ret) ** (td / 2.0) - 1.0

    assert out["cumulative_return"] == pytest.approx(expected_cum_ret)
    assert out["annualized_return"] == pytest.approx(expected_ann_ret)
    assert out["cagr"] == pytest.approx(expected_cagr)
    assert out["annualized_volatility"] == pytest.approx(0.0)
    assert np.isnan(out["sharpe_ratio"])
    assert out["max_drawdown"] == pytest.approx(0.0)

    s2 = pd.Series([0.0, 0.02])
    out2 = summarize_period_returns(s2, risk_free_rate=0.0, trading_days=252)
    expected_ann_r2 = 0.01 * 252
    expected_vol2 = 0.01 * np.sqrt(2.0) * np.sqrt(252.0)
    assert out2["annualized_volatility"] == pytest.approx(expected_vol2)
    assert out2["sharpe_ratio"] == pytest.approx(
        expected_ann_r2 / expected_vol2
    )


def test_summarize_period_returns_guards():
    with pytest.raises(TypeError, match="Series"):
        summarize_period_returns([0.01, 0.02])  # type: ignore[arg-type]

    valid = pd.Series([0.01, -0.005, 0.015])
    with pytest.raises(TypeError, match="risk_free_rate"):
        summarize_period_returns(valid, risk_free_rate=True)  # type: ignore[arg-type]

    for bad_td in (True, False, 0, -252):
        with pytest.raises((TypeError, ValueError)):
            summarize_period_returns(valid, trading_days=bad_td)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty"):
        summarize_period_returns(pd.Series([], dtype=float))

    with pytest.raises(ValueError, match="finite"):
        summarize_period_returns(pd.Series([0.01, np.nan]))