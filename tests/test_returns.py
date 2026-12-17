import numpy as np
import pandas as pd
import pytest

from portfolio_engine.returns import simple_returns


def test_rejects_wrong_type():
    with pytest.raises(TypeError, match="DataFrame"):
        simple_returns([100.0, 110.0, 99.0])  # type: ignore[arg-type]


def test_rejects_non_numeric_columns():
    dates = pd.date_range("2026-01-01", periods=2, freq="D")
    prices = pd.DataFrame(
        {"AAPL": [100.0, 110.0], "NOTE": ["a", "b"]},
        index=dates,
    )
    with pytest.raises(TypeError, match="non-numeric"):
        simple_returns(prices)


def test_rejects_numeric_strings():
    prices = pd.DataFrame(
        {"AAPL": ["100.0", "110.0", "99.0"]},
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )
    with pytest.raises(TypeError, match="non-numeric"):
        simple_returns(prices)


def test_rejects_too_few_rows():
    dates = pd.date_range("2026-01-01", periods=1, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0]}, index=dates)
    with pytest.raises(ValueError, match="at least two rows"):
        simple_returns(prices)


def test_rejects_missing_prices():
    prices = pd.DataFrame(
        {"AAPL": [100.0, None, 105.0]},
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )
    with pytest.raises(ValueError, match="missing"):
        simple_returns(prices)


def test_rejects_non_positive_prices():
    prices = pd.DataFrame(
        {"AAPL": [100.0, 0.0, 105.0]},
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )
    with pytest.raises(ValueError, match="non-positive"):
        simple_returns(prices)


def test_rejects_negative_prices():
    prices = pd.DataFrame(
        {"AAPL": [100.0, -5.0, 105.0]},
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )
    with pytest.raises(ValueError, match="non-positive"):
        simple_returns(prices)


def test_rejects_infinite_prices():
    prices = pd.DataFrame(
        {"AAPL": [100.0, np.inf, 105.0]},
        index=pd.date_range("2026-01-01", periods=3, freq="D"),
    )
    with pytest.raises(ValueError, match="infinite"):
        simple_returns(prices)


def test_rejects_unsorted_dates():
    dates = pd.DatetimeIndex(["2026-01-02", "2026-01-01", "2026-01-03"])
    prices = pd.DataFrame({"AAPL": [110.0, 100.0, 105.0]}, index=dates)
    with pytest.raises(ValueError, match="chronological order"):
        simple_returns(prices)


def test_rejects_duplicate_dates():
    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-01", "2026-01-02"])
    prices = pd.DataFrame({"AAPL": [100.0, 110.0, 105.0]}, index=dates)
    with pytest.raises(ValueError, match="duplicate"):
        simple_returns(prices)


def test_known_simple_returns():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 110.0, 99.0]}, index=dates)

    result = simple_returns(prices)

    assert list(result.index) == list(dates[1:])
    assert list(result.columns) == ["AAPL"]
    assert result["AAPL"].tolist() == pytest.approx([0.10, -0.10])


def test_two_columns_independent_returns():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame(
        {
            "AAPL": [100.0, 110.0, 99.0],
            "MSFT": [200.0, 190.0, 209.0],
        },
        index=dates,
    )

    result = simple_returns(prices)

    assert list(result.index) == list(dates[1:])
    assert list(result.columns) == ["AAPL", "MSFT"]
    assert result["AAPL"].tolist() == pytest.approx([0.10, -0.10])
    assert result["MSFT"].tolist() == pytest.approx([-0.05, 0.10])


def test_compounded_returns_match_total_return():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"AAPL": [100.0, 110.0, 99.0]}, index=dates)

    result = simple_returns(prices)

    total = (1 + result["AAPL"]).prod() - 1
    assert total == pytest.approx(99.0 / 100.0 - 1)