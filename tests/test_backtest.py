import numpy as np
import pandas as pd
import pytest

from portfolio_engine.backtest import (
    CAPPED_MAX_WEIGHT,
    MAX_SHARPE_CAPPED_STRATEGY,
    STRATEGY_NAMES,
    compute_one_way_turnover,
    month_end_dates,
    run_train_test_backtest,
    run_walk_forward_backtest,
    simulate_holding_period,
    trailing_window,
)
from portfolio_engine.optimizer import minimum_variance_portfolio


def _synthetic_trading_index() -> pd.DatetimeIndex:
    jan = pd.bdate_range("2024-01-25", "2024-01-31")
    feb = pd.bdate_range("2024-02-26", "2024-02-29")
    mar = pd.bdate_range("2024-03-25", "2024-03-31")
    apr = pd.bdate_range("2024-04-22", "2024-04-26")
    return jan.append([feb, mar, apr])


def _sample_returns(n_rows: int = 40) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n_rows)
    rng = np.random.default_rng(42)
    data = rng.normal(0.0005, 0.01, size=(n_rows, 3))
    return pd.DataFrame(data, index=idx, columns=["AAPL", "MSFT", "GOOGL"])


def _multi_month_returns(n_days: int = 160) -> pd.DataFrame:
    idx = pd.bdate_range("2023-01-02", periods=n_days)
    rng = np.random.default_rng(123)
    base = rng.normal(0.0006, 0.012, size=(n_days, 4))
    base[:, 0] += 0.0002
    base[:, 1] -= 0.0001
    base[:, 2] += 0.0008
    base[:, 3] += 0.0003
    return pd.DataFrame(
        base, index=idx, columns=["AAPL", "MSFT", "NVDA", "GOOGL"]
    )


def test_month_end_dates_picks_last_trading_day_across_weekends_and_gaps():
    idx = _synthetic_trading_index()
    ends = month_end_dates(idx)
    assert ends == [
        pd.Timestamp("2024-01-31"),
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-29"),
        pd.Timestamp("2024-04-26"),
    ]


def test_trailing_window_length_no_lookahead_and_type_errors():
    rets = _sample_returns(30)
    as_of = rets.index[19]
    win = trailing_window(rets, as_of=as_of, lookback=10)
    assert len(win) == 10
    assert win.index[-1] == as_of

    mutated = rets.copy()
    mutated.iloc[20:, :] = 999.0
    assert trailing_window(mutated, as_of=as_of, lookback=10).equals(win)

    for bad_lb in (True, False, 10.0, 10.5):
        with pytest.raises(TypeError, match="integer"):
            trailing_window(rets, as_of=as_of, lookback=bad_lb)  # type: ignore[arg-type]


def test_simulate_holding_period_hand_checked_and_rejects_bad_returns():
    idx1 = pd.DatetimeIndex([pd.Timestamp("2024-01-02")])
    df1 = pd.DataFrame({"A": [0.10], "B": [0.00]}, index=idx1)
    w = pd.Series([0.5, 0.5], index=["A", "B"])

    d_ret, end_w = simulate_holding_period(w, df1)
    assert float(d_ret.iloc[0]) == pytest.approx(0.05)
    assert end_w.to_numpy() == pytest.approx(
        np.array([0.55 / 1.05, 0.50 / 1.05])
    )
    assert float(end_w.sum()) == pytest.approx(1.0)

    idx2 = pd.bdate_range("2024-01-02", periods=3)
    zero_df = pd.DataFrame(np.zeros((3, 2)), index=idx2, columns=["A", "B"])
    _, zero_end_w = simulate_holding_period(w, zero_df)
    assert zero_end_w.to_numpy() == pytest.approx(w.to_numpy())

    crash_df = pd.DataFrame({"A": [-1.0], "B": [0.0]}, index=idx1)
    with pytest.raises(ValueError, match="<= -1.0"):
        simulate_holding_period(w, crash_df)


def test_compute_one_way_turnover_direct_cases():
    w_a = pd.Series([0.5, 0.5], index=["A", "B"])
    assert np.isnan(compute_one_way_turnover(w_a, None))
    assert compute_one_way_turnover(w_a, w_a) == pytest.approx(0.0)

    w_switch = pd.Series([0.0, 1.0], index=["A", "B"])
    assert compute_one_way_turnover(w_switch, w_a) == pytest.approx(0.5)

    w_drifted = pd.Series([0.55 / 1.05, 0.50 / 1.05], index=["A", "B"])
    assert compute_one_way_turnover(w_a, w_drifted) == pytest.approx(1.0 / 42.0)

    mismatched = pd.Series([0.5, 0.5], index=["A", "C"])
    with pytest.raises(ValueError, match="labels"):
        compute_one_way_turnover(w_a, mismatched)


def test_walk_forward_hand_computed_drift_and_turnover_two_assets():
    # 3 assets so max_weight=0.4 is feasible (1/3 <= 0.4); lookback=4 > 3 assets.
    idx = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-26"),
            pd.Timestamp("2024-01-29"),
            pd.Timestamp("2024-01-30"),
            pd.Timestamp("2024-01-31"),
            pd.Timestamp("2024-02-01"),
            pd.Timestamp("2024-02-29"),
            pd.Timestamp("2024-03-01"),
        ]
    )
    rets = pd.DataFrame(
        {
            "A": [0.002, 0.005, -0.004, 0.003, 0.10, 0.00, 0.01],
            "B": [0.001, 0.004, 0.002, -0.001, 0.00, 0.00, 0.01],
            "C": [0.002, 0.003, -0.002, 0.001, 0.05, 0.00, 0.01],
        },
        index=idx,
    )
    wf = run_walk_forward_backtest(
        rets, lookback=4, risk_free_rate=0.0, trading_days=252
    )
    feb_days = pd.DatetimeIndex(
        [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-29")]
    )
    eq_feb_rets = wf["daily_returns"].loc[feb_days, "equal_weight"].to_numpy()
    assert eq_feb_rets == pytest.approx(np.array([0.05, 0.00]))

    eq_hist = wf["weights_history"][
        wf["weights_history"]["strategy"] == "equal_weight"
    ].reset_index(drop=True)
    assert len(eq_hist) == 2
    assert np.isnan(float(eq_hist.loc[0, "turnover"]))
    assert float(eq_hist.loc[1, "turnover"]) == pytest.approx(1.0 / 63.0)


def test_walk_forward_falls_back_on_noisy_negative_drift_window():
    idx = pd.bdate_range("2023-01-02", periods=60)
    rng = np.random.default_rng(7)
    neg_rets = pd.DataFrame(
        rng.normal(-0.015, 0.01, size=(60, 3)),
        index=idx,
        columns=["A", "B", "C"],
    )
    neg_res = run_walk_forward_backtest(
        neg_rets, lookback=20, risk_free_rate=0.0439, trading_days=252
    )
    neg_hist = neg_res["weights_history"]
    first_reb = neg_hist["rebalance_date"].iloc[0]
    win = trailing_window(neg_rets, as_of=first_reb, lookback=20)
    from portfolio_engine.estimators import annualized_covariance

    cov_win = annualized_covariance(win, trading_days=252)
    expected_capped_mv = minimum_variance_portfolio(
        cov_win, allow_short=False, max_weight=CAPPED_MAX_WEIGHT
    )

    capped_row = neg_hist[
        (neg_hist["strategy"] == MAX_SHARPE_CAPPED_STRATEGY)
        & (neg_hist["rebalance_date"] == first_reb)
    ].iloc[0]
    assert bool(capped_row["fallback_used"])
    actual_w = np.array(
        [
            capped_row["weight_A"],
            capped_row["weight_B"],
            capped_row["weight_C"],
        ]
    )
    assert actual_w == pytest.approx(expected_capped_mv.to_numpy(), abs=1e-6)


def test_walk_forward_strong_no_lookahead_on_weights_and_returns():
    rets = _multi_month_returns(160)
    res_before = run_walk_forward_backtest(
        rets, lookback=30, risk_free_rate=0.02, trading_days=252
    )

    mutated = rets.copy()
    mutated.iloc[-12:, :] = 0.08
    res_after = run_walk_forward_backtest(
        mutated, lookback=30, risk_free_rate=0.02, trading_days=252
    )

    cutoff = rets.index[-20]
    before_early_hist = res_before["weights_history"][
        res_before["weights_history"]["rebalance_date"] < cutoff
    ].reset_index(drop=True)
    after_early_hist = res_after["weights_history"][
        res_after["weights_history"]["rebalance_date"] < cutoff
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(before_early_hist, after_early_hist)

    early_days = res_before["daily_returns"].index[:-20]
    pd.testing.assert_frame_equal(
        res_before["daily_returns"].loc[early_days],
        res_after["daily_returns"].loc[early_days],
    )


def test_train_test_backtest_runs_with_drift_and_matches_direct_sim():
    rets = _multi_month_returns(120)
    split_idx = 79
    train_end = rets.index[split_idx]
    out = run_train_test_backtest(
        rets, train_end=train_end, risk_free_rate=0.02
    )
    assert list(out["summary"].index) == list(STRATEGY_NAMES)
    assert "cagr" in out["summary"].columns

    end_w = out["end_weights"]
    assert end_w.sum(axis=0).to_numpy() == pytest.approx(np.ones(4), abs=1e-7)

    eq_start = out["weights"]["equal_weight"]
    direct_ret, _ = simulate_holding_period(eq_start, rets.iloc[split_idx + 1 :])
    pd.testing.assert_series_equal(
        out["daily_returns"]["equal_weight"],
        direct_ret.rename("equal_weight"),
    )