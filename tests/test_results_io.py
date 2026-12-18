from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.results_io import (
    CSV_KINDS,
    FIGURE_KINDS,
    common_window_csv_path,
    load_daily_returns,
    load_summary,
    load_weights_history,
    result_csv_path,
    result_figure_path,
)


@pytest.mark.parametrize("kind", sorted(CSV_KINDS))
def test_result_csv_path_scheme(tmp_path: Path, kind: str) -> None:
    assert result_csv_path(tmp_path, kind, 504) == tmp_path / f"lb504_{kind}.csv"


@pytest.mark.parametrize("kind", sorted(FIGURE_KINDS))
def test_result_figure_path_scheme(tmp_path: Path, kind: str) -> None:
    assert result_figure_path(tmp_path, kind, 252) == tmp_path / f"lb252_{kind}.png"


def test_common_window_path(tmp_path: Path) -> None:
    assert common_window_csv_path(tmp_path) == tmp_path / "common_window_summary.csv"


def test_unknown_kinds_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported result kind"):
        result_csv_path(tmp_path, "unknown_kind", 504)
    with pytest.raises(ValueError, match="Unsupported figure kind"):
        result_figure_path(tmp_path, "unknown_kind", 504)


@pytest.mark.parametrize("bad", [0, -1, True, 504.0, "504", None])
def test_invalid_lookback_raises(tmp_path: Path, bad: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        result_csv_path(tmp_path, "summary", bad)  # type: ignore[arg-type]


def test_numpy_integer_lookback_is_accepted(tmp_path: Path) -> None:
    assert result_csv_path(tmp_path, "summary", np.int64(504)).name == "lb504_summary.csv"


def test_daily_returns_round_trip(tmp_path: Path) -> None:
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05"])
    original = pd.DataFrame({"a": [0.01, -0.02, 0.03], "b": [0.0, 0.01, -0.01]}, index=idx)
    original.to_csv(result_csv_path(tmp_path, "daily_returns", 504))

    loaded = load_daily_returns(tmp_path, 504)

    pd.testing.assert_frame_equal(loaded, original, check_freq=False)
    assert isinstance(loaded.index, pd.DatetimeIndex)


def test_weights_history_round_trip_parses_dates_and_bools(tmp_path: Path) -> None:
    original = pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "strategy": ["min_variance", "min_variance"],
            "turnover": [np.nan, 0.05],
            "fallback_used": [False, True],
            "weight_AAPL": [0.6, 0.5],
            "weight_MSFT": [0.4, 0.5],
        }
    )
    original.to_csv(result_csv_path(tmp_path, "weights_history", 504), index=False)

    loaded = load_weights_history(tmp_path, 504)

    pd.testing.assert_frame_equal(loaded, original, check_dtype=False)
    assert pd.api.types.is_datetime64_any_dtype(loaded["rebalance_date"])
    assert loaded["fallback_used"].tolist() == [False, True]


def test_summary_round_trip_indexed_by_strategy(tmp_path: Path) -> None:
    original = pd.DataFrame(
        {"cagr": [0.1, 0.2], "sharpe_ratio": [0.5, 0.9]},
        index=pd.Index(["equal_weight", "min_variance"], name="strategy"),
    )
    original.to_csv(result_csv_path(tmp_path, "summary", 504))

    pd.testing.assert_frame_equal(load_summary(tmp_path, 504), original)


@pytest.mark.parametrize(
    "loader", [load_daily_returns, load_weights_history, load_summary]
)
def test_loaders_explain_missing_file(tmp_path: Path, loader) -> None:
    with pytest.raises(FileNotFoundError, match="run_backtest"):
        loader(tmp_path, 504)
