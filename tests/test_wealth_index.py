from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.metrics import compute_wealth_index, summarize_period_returns
from portfolio_engine.plotting import plot_wealth_curves


def test_compute_wealth_index_analytic_two_step():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    df = pd.DataFrame({"strat": [0.10, -0.10]}, index=idx)

    wealth = compute_wealth_index(df)

    assert wealth["strat"].to_numpy() == pytest.approx([1.0, 1.10, 0.99])


def test_compute_wealth_index_single_row():
    idx = pd.DatetimeIndex(["2024-01-02"])
    df = pd.DataFrame({"strat": [0.05]}, index=idx)

    wealth = compute_wealth_index(df)

    assert len(wealth) == 2
    assert wealth.index[0] == pd.Timestamp("2024-01-01")
    assert wealth.index[1] == pd.Timestamp("2024-01-02")
    assert wealth["strat"].to_numpy() == pytest.approx([1.0, 1.05])


def test_compute_wealth_index_anchor_row_and_index():
    idx = pd.DatetimeIndex(["2024-01-08", "2024-01-09", "2024-01-10"])
    df = pd.DataFrame(
        {"alpha": [0.01, -0.02, 0.03], "beta": [0.0, 0.01, -0.01]},
        index=idx,
    )

    wealth = compute_wealth_index(df)

    assert len(wealth) == len(df) + 1
    assert list(wealth.columns) == ["alpha", "beta"]
    assert wealth.index[0] == idx[0] - pd.Timedelta(days=1)
    pd.testing.assert_index_equal(wealth.index[1:], idx)
    assert wealth.iloc[0].to_numpy() == pytest.approx([1.0, 1.0])


def test_compute_wealth_index_multi_column_independence():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    df = pd.DataFrame(
        {
            "fast": [0.05, 0.02, -0.01],
            "slow": [-0.03, 0.01, 0.04],
        },
        index=idx,
    )

    wealth = compute_wealth_index(df)

    expected_fast = np.array([1.0, 1.05, 1.05 * 1.02, 1.05 * 1.02 * 0.99])
    expected_slow = np.array([1.0, 0.97, 0.97 * 1.01, 0.97 * 1.01 * 1.04])
    assert wealth["fast"].to_numpy() == pytest.approx(expected_fast)
    assert wealth["slow"].to_numpy() == pytest.approx(expected_slow)


def test_compute_wealth_index_matches_summarize_period_returns():
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2024-01-02", periods=60)
    s = pd.Series(rng.normal(0.0008, 0.012, size=len(idx)), index=idx, name="strat")
    df = pd.DataFrame({"strat": s})

    wealth = compute_wealth_index(df)
    cum_return_from_wealth = float(wealth["strat"].iloc[-1] - 1.0)
    summary = summarize_period_returns(s, risk_free_rate=0.0, trading_days=252)

    assert cum_return_from_wealth == pytest.approx(summary["cumulative_return"])


def test_compute_wealth_index_boundary_just_above_minus_one_accepted():
    idx = pd.DatetimeIndex(["2024-01-02"])
    df = pd.DataFrame({"strat": [-0.999999]}, index=idx)

    wealth = compute_wealth_index(df)

    assert wealth["strat"].to_numpy() == pytest.approx([1.0, 0.000001])


def test_compute_wealth_index_does_not_mutate_input():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    original = pd.DataFrame(
        {"A": [0.01, -0.02, 0.03], "B": [0.02, 0.01, -0.01]},
        index=idx,
    )
    snapshot = original.copy(deep=True)

    _ = compute_wealth_index(original)

    pd.testing.assert_frame_equal(original, snapshot)


@pytest.mark.parametrize(
    ("bad_input", "exc_type", "match"),
    [
        ([0.01, 0.02], TypeError, r"pandas DataFrame"),
        (
            pd.DataFrame({"A": pd.Series([], dtype=float)}, index=pd.DatetimeIndex([])),
            ValueError,
            r"non-empty",
        ),
        (
            pd.DataFrame({"A": [0.01, 0.02]}, index=[0, 1]),
            ValueError,
            r"DatetimeIndex",
        ),
        (
            pd.DataFrame({"A": [0.01, 0.02]}, index=pd.DatetimeIndex(["2024-01-03", "2024-01-02"])),
            ValueError,
            r"strictly increasing",
        ),
        (
            pd.DataFrame({"A": [0.01, 0.02]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-02"])),
            ValueError,
            r"strictly increasing",
        ),
        (
            pd.DataFrame({"A": [0.01, np.nan]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])),
            ValueError,
            r"finite",
        ),
        (
            pd.DataFrame({"A": [0.01, np.inf]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])),
            ValueError,
            r"finite",
        ),
        (
            pd.DataFrame({"A": [-1.0, 0.05]}, index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"])),
            ValueError,
            r"<= -1\.0",
        ),
    ],
    ids=[
        "not_dataframe",
        "empty",
        "int_index",
        "unsorted",
        "duplicate_dates",
        "nan",
        "inf",
        "minus_one",
    ],
)
def test_compute_wealth_index_invalid_inputs(bad_input, exc_type, match):
    with pytest.raises(exc_type, match=match):
        compute_wealth_index(bad_input)


def test_plot_wealth_curves_creates_file_and_returns_path(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=10)
    df = pd.DataFrame(
        {
            "equal_weight": [0.005] * len(idx),
            "strat_a": [0.01, -0.004] * (len(idx) // 2),
        },
        index=idx,
    )
    out = plot_wealth_curves(df, tmp_path / "wealth.png")

    assert isinstance(out, Path)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_wealth_curves_creates_missing_parent_dirs(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=5)
    df = pd.DataFrame({"strat": [0.01, 0.02, -0.01, 0.005, 0.01]}, index=idx)
    nested_target = tmp_path / "nested" / "dir" / "wealth.png"

    out = plot_wealth_curves(df, nested_target)

    assert out == nested_target
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_wealth_curves_log_scale_runs(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=6)
    df = pd.DataFrame(
        {
            "equal_weight": [0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
            "aggressive": [0.04, -0.01, 0.05, 0.02, -0.01, 0.03],
        },
        index=idx,
    )
    out = plot_wealth_curves(df, tmp_path / "wealth_log.png", log_scale=True)

    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_wealth_curves_bad_input_raises(tmp_path):
    bad_df = pd.DataFrame(
        {"A": [0.01, np.nan]},
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]),
    )
    with pytest.raises(ValueError, match="finite"):
        plot_wealth_curves(bad_df, tmp_path / "bad.png")


def test_plot_wealth_curves_closes_figures_on_success_and_failure(tmp_path):
    plt.close("all")
    idx = pd.bdate_range("2024-01-02", periods=5)
    df = pd.DataFrame({"strat": [0.01, -0.005, 0.02, 0.01, -0.01]}, index=idx)

    out = plot_wealth_curves(df, tmp_path / "ok.png")
    assert out.exists()
    assert plt.get_fignums() == []

    with pytest.raises(ValueError, match="not supported"):
        plot_wealth_curves(df, tmp_path / "x.notanextension")
    assert plt.get_fignums() == []


def test_plot_wealth_curves_without_equal_weight_column(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=6)
    df = pd.DataFrame(
        {
            "alpha": [0.01, 0.015, -0.005, 0.02, 0.005, 0.01],
            "beta": [0.005, -0.002, 0.008, 0.004, 0.003, -0.001],
        },
        index=idx,
    )

    out = plot_wealth_curves(df, tmp_path / "no_ew.png")
    assert out.exists()
    assert out.stat().st_size > 0
    assert plt.get_fignums() == []
