import pandas as pd
import pytest

from portfolio_engine.data import extract_close


def _fake_download() -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL", "MSFT"]])
    data = [
        [100.0, 200.0, 1_000_000, 800_000],
        [105.0, 195.0, 1_200_000, 750_000],
        [110.0, 210.0, 950_000, 900_000],
    ]
    return pd.DataFrame(data, index=dates, columns=columns)


def test_extract_close_orders_requested_tickers():
    raw = _fake_download()

    result = extract_close(raw, ("MSFT", "AAPL"))

    assert list(result.columns) == ["MSFT", "AAPL"]
    assert list(result.index) == list(raw.index)
    assert result["MSFT"].tolist() == pytest.approx([200.0, 195.0, 210.0])
    assert result["AAPL"].tolist() == pytest.approx([100.0, 105.0, 110.0])


def test_extract_close_rejects_non_dataframe():
    with pytest.raises(TypeError, match="DataFrame"):
        extract_close({"Close": {"AAPL": [100.0]}}, ("AAPL",))  # type: ignore[arg-type]


def test_extract_close_rejects_empty_dataframe():
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL", "MSFT"]])
    empty_raw = pd.DataFrame(columns=columns)

    with pytest.raises(ValueError, match="empty"):
        extract_close(empty_raw, ("AAPL",))


def test_extract_close_rejects_single_level_columns():
    dates = pd.date_range("2026-01-01", periods=2, freq="D")
    single_idx_df = pd.DataFrame({"AAPL": [100.0, 105.0]}, index=dates)

    with pytest.raises(ValueError, match="two-level MultiIndex"):
        extract_close(single_idx_df, ("AAPL",))


def test_extract_close_rejects_missing_close_field():
    dates = pd.date_range("2026-01-01", periods=2, freq="D")
    columns = pd.MultiIndex.from_product([["Open", "Volume"], ["AAPL", "MSFT"]])
    raw = pd.DataFrame([[100.0, 200.0, 1_000, 2_000], [101.0, 201.0, 1_100, 2_100]], index=dates, columns=columns)

    with pytest.raises(ValueError, match="Close"):
        extract_close(raw, ("AAPL",))


def test_extract_close_rejects_missing_ticker_by_name():
    raw = _fake_download()

    with pytest.raises(ValueError, match="NVDA"):
        extract_close(raw, ("AAPL", "NVDA"))