from pathlib import Path

import pandas as pd
import pytest

from portfolio_engine.risk_free import load_risk_free_series, risk_free_as_of


def test_load_risk_free_percent_to_decimal_and_missing_marker(tmp_path: Path):
    p = tmp_path / "rf.csv"
    p.write_text(
        "observation_date,DGS3MO\n"
        "2024-01-02,5.35\n"
        "2024-01-03,.\n"
        "2024-01-04,\n"
        "2024-01-05,5.38\n"
    )
    s = load_risk_free_series(p, expected_column="DGS3MO")
    assert s.name == "rf"
    assert len(s) == 2
    assert float(s.loc[pd.Timestamp("2024-01-02")]) == pytest.approx(0.0535)
    assert float(s.loc[pd.Timestamp("2024-01-05")]) == pytest.approx(0.0538)

    with pytest.raises(ValueError, match="Expected column"):
        load_risk_free_series(p, expected_column="WRONG_COL")


def test_risk_free_as_of_prior_day_weekend_and_no_same_day(tmp_path: Path):
    p = tmp_path / "rf.csv"
    p.write_text(
        "observation_date,DGS3MO\n"
        "2024-01-04,5.00\n"
        "2024-01-05,5.25\n"
    )
    s = load_risk_free_series(p)

    assert risk_free_as_of(s, pd.Timestamp("2024-01-05")) == pytest.approx(0.0500)
    assert risk_free_as_of(s, pd.Timestamp("2024-01-07")) == pytest.approx(0.0525)


def test_risk_free_as_of_rejects_before_first_stale_and_tz_aware(tmp_path: Path):
    p = tmp_path / "rf.csv"
    p.write_text("observation_date,DGS3MO\n2024-01-02,4.50\n")
    s = load_risk_free_series(p)

    with pytest.raises(ValueError, match="strictly before"):
        risk_free_as_of(s, pd.Timestamp("2024-01-02"))

    with pytest.raises(ValueError, match="exceeding max_staleness_days"):
        risk_free_as_of(s, pd.Timestamp("2024-01-15"), max_staleness_days=7)

    with pytest.raises(ValueError, match="timezone-naive"):
        risk_free_as_of(s, pd.Timestamp("2024-01-05", tz="UTC"))


def test_load_risk_free_rejects_unsorted_duplicate_and_out_of_range(tmp_path: Path):
    unsorted = tmp_path / "unsorted.csv"
    unsorted.write_text("observation_date,DGS3MO\n2024-01-05,4.0\n2024-01-03,4.1\n")
    with pytest.raises(ValueError, match="sorted"):
        load_risk_free_series(unsorted)

    dup = tmp_path / "dup.csv"
    dup.write_text("observation_date,DGS3MO\n2024-01-03,4.0\n2024-01-03,4.1\n")
    with pytest.raises(ValueError, match="unique"):
        load_risk_free_series(dup)

    out_of_range = tmp_path / "oor.csv"
    out_of_range.write_text("observation_date,DGS3MO\n2024-01-03,125.0\n")
    with pytest.raises(ValueError, match="0.0, 1.0"):
        load_risk_free_series(out_of_range)


def test_constant_series_matches_scalar_sharpe_and_backtest():
    import numpy as np
    from portfolio_engine.backtest import run_walk_forward_backtest
    from portfolio_engine.metrics import summarize_period_returns
    from portfolio_engine.risk_free import risk_free_for_dates

    idx = pd.bdate_range("2024-01-02", periods=60)
    rets = pd.Series(np.full(len(idx), 0.001), index=idx)
    rets.iloc[::2] += 0.0005
    rets.iloc[1::2] -= 0.0003

    scalar_rf = 0.04
    rf_prior_idx = pd.bdate_range("2024-01-01", periods=61)
    const_rf = pd.Series(np.full(len(rf_prior_idx), scalar_rf), index=rf_prior_idx, name="rf")

    s_scalar = summarize_period_returns(rets, risk_free_rate=scalar_rf, trading_days=252)
    s_series = summarize_period_returns(
        rets, risk_free_rate=risk_free_for_dates(const_rf, rets.index), trading_days=252
    )
    assert s_series["sharpe_ratio"] == pytest.approx(s_scalar["sharpe_ratio"])

    df_rets = pd.DataFrame({"A": rets * 1.1, "B": rets * 0.9, "C": rets})
    wf_scalar = run_walk_forward_backtest(df_rets, lookback=10, risk_free_rate=scalar_rf, trading_days=252)
    wf_series = run_walk_forward_backtest(df_rets, lookback=10, risk_free_rate=const_rf, trading_days=252)
    pd.testing.assert_frame_equal(wf_scalar["summary"], wf_series["summary"])


def test_hand_computed_excess_return_sharpe():
    import numpy as np
    from portfolio_engine.metrics import summarize_period_returns

    idx = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")]
    )
    rets = pd.Series([0.01, 0.02, 0.00], index=idx)
    rf_series = pd.Series([0.252, 0.252, 0.252], index=idx)

    excess = rets.to_numpy() - 0.001
    expected_sharpe = (np.mean(excess) / np.std(excess, ddof=1)) * np.sqrt(252)

    out = summarize_period_returns(rets, risk_free_rate=rf_series, trading_days=252)
    assert out["sharpe_ratio"] == pytest.approx(expected_sharpe)


def test_changing_later_rf_observation_does_not_change_earlier_weights():
    import numpy as np
    from portfolio_engine.backtest import run_walk_forward_backtest

    idx = pd.bdate_range("2024-01-02", periods=65)
    rng = np.random.default_rng(7)
    df_rets = pd.DataFrame(
        rng.normal(0.001, 0.01, size=(len(idx), 3)),
        index=idx,
        columns=["A", "B", "C"],
    )
    rf_idx = pd.bdate_range("2024-01-01", periods=66)
    rf1 = pd.Series(np.full(len(rf_idx), 0.03), index=rf_idx, name="rf")
    rf2 = rf1.copy()
    rf2.iloc[-5:] = 0.09

    wf1 = run_walk_forward_backtest(df_rets, lookback=10, risk_free_rate=rf1, trading_days=252)
    wf2 = run_walk_forward_backtest(df_rets, lookback=10, risk_free_rate=rf2, trading_days=252)

    first_reb = wf1["weights_history"]["rebalance_date"].min()
    w1_early = wf1["weights_history"][wf1["weights_history"]["rebalance_date"] == first_reb]
    w2_early = wf2["weights_history"][wf2["weights_history"]["rebalance_date"] == first_reb]
    pd.testing.assert_frame_equal(w1_early, w2_early)


def test_stale_rf_series_raises():
    from portfolio_engine.backtest import run_walk_forward_backtest
    from portfolio_engine.risk_free import risk_free_for_dates

    idx = pd.bdate_range("2024-01-02", periods=35)
    df_rets = pd.DataFrame({"A": 0.001, "B": 0.001, "C": 0.001}, index=idx)
    stale_rf = pd.Series([0.04], index=pd.DatetimeIndex([pd.Timestamp("2024-01-01")]), name="rf")

    with pytest.raises(ValueError, match="exceeding max_staleness_days"):
        risk_free_for_dates(stale_rf, idx, max_staleness_days=7)

    with pytest.raises(ValueError, match="exceeding max_staleness_days"):
        run_walk_forward_backtest(df_rets, lookback=10, risk_free_rate=stale_rf, trading_days=252)


def test_step_c_gap_in_middle_walk_forward():
    import numpy as np
    from portfolio_engine.backtest import run_walk_forward_backtest

    idx = pd.bdate_range("2024-01-02", periods=45)
    rng = np.random.default_rng(11)
    rets = pd.DataFrame(
        rng.normal(0.001, 0.008, size=(len(idx), 3)),
        index=idx,
        columns=["A", "B", "C"],
    )
    rf_idx = pd.bdate_range("2024-01-01", periods=46)
    rf = pd.Series(np.full(len(rf_idx), 0.04), index=rf_idx, name="rf")
    mid_drop = idx[25]
    rf_gapped = rf.drop(mid_drop)

    res = run_walk_forward_backtest(rets, lookback=10, risk_free_rate=rf_gapped, trading_days=252)
    assert mid_drop in res["daily_returns"].index
    assert np.isfinite(res["summary"]["sharpe_ratio"]).all()


def test_step_c_gap_at_end_carries_last_rate():
    import numpy as np
    from portfolio_engine.backtest import run_walk_forward_backtest

    idx = pd.bdate_range("2024-01-02", periods=40)
    rng = np.random.default_rng(12)
    rets = pd.DataFrame(
        rng.normal(0.001, 0.008, size=(len(idx), 3)),
        index=idx,
        columns=["A", "B", "C"],
    )
    rf_idx = pd.bdate_range("2024-01-01", periods=39)
    rf = pd.Series(np.full(len(rf_idx), 0.045), index=rf_idx, name="rf")

    res = run_walk_forward_backtest(rets, lookback=10, risk_free_rate=rf, trading_days=252)
    assert res["daily_returns"].index[-1] > rf.index[-1]
    assert np.isfinite(res["summary"]["sharpe_ratio"]).all()


def test_step_c_lag_is_real_on_rate_jump():
    import numpy as np
    from portfolio_engine.metrics import summarize_period_returns
    from portfolio_engine.risk_free import risk_free_for_dates

    d_prev = pd.Timestamp("2024-01-03")
    d_jump = pd.Timestamp("2024-01-04")
    d_next = pd.Timestamp("2024-01-05")
    ret_idx = pd.DatetimeIndex([d_prev, d_jump, d_next])
    rets = pd.Series([0.01, -0.005, 0.015], index=ret_idx)

    # Rate jumps from 2% to 6% on d_jump; strictly prior lookup keeps d_jump at 2%
    rf_raw = pd.Series(
        [0.02, 0.02, 0.06],
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-02"), d_prev, d_jump]),
        name="rf",
    )
    rf_aligned = risk_free_for_dates(rf_raw, ret_idx)
    assert float(rf_aligned.loc[d_jump]) == pytest.approx(0.02)

    out_lagged = summarize_period_returns(rets, risk_free_rate=rf_aligned, trading_days=252)
    expected_excess = rets.to_numpy() - (np.array([0.02, 0.02, 0.06]) / 252.0)
    expected_sharpe = (np.mean(expected_excess) / np.std(expected_excess, ddof=1)) * np.sqrt(252)
    assert out_lagged["sharpe_ratio"] == pytest.approx(expected_sharpe)

    # Same-day 6% on d_jump would lower Sharpe relative to using the lagged 2% rate
    rf_same_day = pd.Series([0.02, 0.06, 0.06], index=ret_idx, name="rf")
    out_same_day = summarize_period_returns(rets, risk_free_rate=rf_same_day, trading_days=252)
    assert out_lagged["sharpe_ratio"] > out_same_day["sharpe_ratio"]


def test_step_c_too_stale_gap_raises():
    import numpy as np
    from portfolio_engine.backtest import run_walk_forward_backtest

    idx = pd.bdate_range("2024-01-02", periods=35)
    df_rets = pd.DataFrame(
        np.full((len(idx), 3), 0.001),
        index=idx,
        columns=["A", "B", "C"],
    )
    stale_rf = pd.Series(
        [0.04],
        index=pd.DatetimeIndex([pd.Timestamp("2024-01-01")]),
        name="rf",
    )

    with pytest.raises(ValueError, match="exceeding max_staleness_days"):
        run_walk_forward_backtest(df_rets, lookback=10, risk_free_rate=stale_rf, trading_days=252)
