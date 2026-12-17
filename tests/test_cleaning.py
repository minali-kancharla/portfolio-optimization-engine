import math

import pandas as pd
import pytest

from portfolio_engine.cleaning import (
    drop_incomplete_rows,
    find_extreme_moves,
    inspect_move_windows,
)


def test_drop_incomplete_rows_drops_nan_row_and_returns_count():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, float("nan"), 110.0],
            "MSFT": [200.0, 205.0, 210.0],
        },
        index=dates,
    )

    cleaned, dropped = drop_incomplete_rows(prices)

    assert dropped == 1
    assert list(cleaned.index) == [dates[0], dates[2]]
    assert cleaned["AAPL"].tolist() == pytest.approx([100.0, 110.0])


def test_drop_incomplete_rows_clean_frame_unchanged_with_zero_count():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 102.0, 105.0],
            "MSFT": [200.0, 204.0, 208.0],
        },
        index=dates,
    )

    cleaned, dropped = drop_incomplete_rows(prices)

    assert dropped == 0
    pd.testing.assert_frame_equal(cleaned, prices, check_names=False, check_freq=False)


def test_drop_incomplete_rows_rejects_all_nan_input():
    dates = pd.date_range("2026-01-01", periods=2, freq="D")
    all_nan = pd.DataFrame(
        {
            "AAPL": [float("nan"), float("nan")],
            "MSFT": [float("nan"), 200.0],
        },
        index=dates,
    )

    with pytest.raises(ValueError, match="No rows remain"):
        drop_incomplete_rows(all_nan)


def test_drop_incomplete_rows_rejects_non_dataframe():
    with pytest.raises(TypeError, match="DataFrame"):
        drop_incomplete_rows({"AAPL": [100.0, 105.0]})  # type: ignore[arg-type]


def test_find_extreme_moves_flags_jump_with_date_and_ticker():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 140.0, 142.0],
            "MSFT": [200.0, 202.0, 204.0],
        },
        index=dates,
    )

    flagged = find_extreme_moves(prices, threshold=0.25)

    assert flagged.name == "return"
    assert len(flagged) == 1
    assert flagged.index.tolist() == [(dates[1], "AAPL")]
    assert flagged.iloc[0] == pytest.approx(0.40)


def test_find_extreme_moves_calm_series_returns_empty_series():
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 101.0, 102.0, 103.0],
            "MSFT": [200.0, 201.5, 202.0, 203.0],
        },
        index=dates,
    )

    flagged = find_extreme_moves(prices, threshold=0.25)

    assert isinstance(flagged, pd.Series)
    assert flagged.name == "return"
    assert flagged.empty


def test_find_extreme_moves_rejects_non_positive_or_nan_threshold():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 105.0, 110.0]}, index=dates)

    for bad_threshold in (0.0, -0.10, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            find_extreme_moves(prices, threshold=bad_threshold)


def test_inspect_move_windows_slices_window_and_preserves_leading_return():
    dates = pd.date_range("2026-01-01", periods=7, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0, 112.2, 157.08, 158.0, 159.0, 160.0],
            "MSFT": [200.0, 201.0, 202.0, 203.0, 204.0, 205.0, 206.0],
        },
        index=dates,
    )
    flagged = find_extreme_moves(prices, threshold=0.25)

    windows = inspect_move_windows(prices, flagged, window=2)

    key = (dates[3], "AAPL")
    assert list(windows.keys()) == [key]

    win_df = windows[key]
    assert list(win_df.columns) == ["price", "daily_ret", "flagged"]
    assert list(win_df.index) == list(dates[1:6])
    assert win_df["price"].tolist() == pytest.approx([110.0, 112.2, 157.08, 158.0, 159.0])
    assert win_df["daily_ret"].iloc[0] == pytest.approx(0.10)
    assert win_df["daily_ret"].iloc[2] == pytest.approx(0.40)
    assert win_df["flagged"].tolist() == [False, False, True, False, False]


def test_inspect_move_windows_clamps_at_start_and_end_boundaries():
    dates = pd.date_range("2026-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 130.0, 131.0, 183.4],
            "MSFT": [200.0, 201.0, 202.0, 203.0],
        },
        index=dates,
    )
    flagged = find_extreme_moves(prices, threshold=0.25)

    windows = inspect_move_windows(prices, flagged, window=3)

    early_win = windows[(dates[1], "AAPL")]
    assert list(early_win.index) == list(dates[0:4])
    assert math.isnan(early_win["daily_ret"].iloc[0])
    assert early_win["flagged"].tolist() == [False, True, False, False]

    late_win = windows[(dates[3], "AAPL")]
    assert list(late_win.index) == list(dates[0:4])
    assert late_win["flagged"].tolist() == [False, False, False, True]


def test_inspect_move_windows_empty_flagged_returns_empty_dict():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0]}, index=dates)
    empty_flagged = pd.Series(
        dtype="float64",
        name="return",
        index=pd.MultiIndex.from_tuples([], names=["date", "ticker"]),
    )

    assert inspect_move_windows(prices, empty_flagged, window=2) == {}


def test_inspect_move_windows_rejects_invalid_inputs():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 140.0, 142.0]}, index=dates)
    flagged = find_extreme_moves(prices, threshold=0.25)

    with pytest.raises(TypeError, match="DataFrame"):
        inspect_move_windows({"AAPL": [100.0, 140.0]}, flagged)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Series"):
        inspect_move_windows(prices, {"flagged": 0.4})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-negative"):
        inspect_move_windows(prices, flagged, window=-1)

    dup_prices = pd.DataFrame(
        {"AAPL": [100.0, 140.0, 142.0]},
        index=[dates[0], dates[1], dates[1]],
    )
    with pytest.raises(ValueError, match="unique"):
        inspect_move_windows(dup_prices, flagged)

    bad_ticker = pd.Series(
        [0.4],
        name="return",
        index=pd.MultiIndex.from_tuples([(dates[1], "NOPE")], names=["date", "ticker"]),
    )
    with pytest.raises(ValueError, match="Ticker"):
        inspect_move_windows(prices, bad_ticker)

    bad_date = pd.Series(
        [0.4],
        name="return",
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp("2020-01-01"), "AAPL")], names=["date", "ticker"]
        ),
    )
    with pytest.raises(ValueError, match="Date"):
        inspect_move_windows(prices, bad_date)