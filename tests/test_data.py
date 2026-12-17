import pandas as pd
import pytest

from portfolio_engine.data import exclusive_end, extract_close, file_sha256


def _fake_download(msft_close: list[float] | None = None) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    columns = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL", "MSFT"]])
    msft_values = msft_close if msft_close is not None else [200.0, 195.0, 210.0]
    data = [
        [100.0, msft_values[0], 1_000_000, 800_000],
        [105.0, msft_values[1], 1_200_000, 750_000],
        [110.0, msft_values[2], 950_000, 900_000],
    ]
    return pd.DataFrame(data, index=dates, columns=columns)


def test_exclusive_end_standard_date():
    assert exclusive_end("2026-12-16") == "2026-12-17"


def test_exclusive_end_year_rollover():
    assert exclusive_end("2026-12-31") == "2027-01-01"


def test_exclusive_end_leap_day_from_feb_28():
    assert exclusive_end("2028-02-28") == "2028-02-29"


def test_exclusive_end_after_leap_day():
    assert exclusive_end("2028-02-29") == "2028-03-01"


def test_exclusive_end_rejects_invalid_date():
    with pytest.raises(ValueError):
        exclusive_end("not-a-date")


def test_file_sha256_known_value(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_bytes(b"abc")
    assert file_sha256(f) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_file_sha256_accepts_string_path(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_bytes(b"abc")

    assert file_sha256(str(f)) == file_sha256(f)


def test_file_sha256_missing_file_raises(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        file_sha256(missing)


def test_file_sha256_changes_when_byte_changes(tmp_path):
    f = tmp_path / "data.csv"
    f.write_bytes(b"AAPL,100.0\n")
    original_hash = file_sha256(f)

    f.write_bytes(b"AAPL,100.1\n")
    updated_hash = file_sha256(f)

    assert updated_hash != original_hash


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
    rows = [
        [100.0, 200.0, 1_000, 2_000],
        [101.0, 201.0, 1_100, 2_100],
    ]
    raw = pd.DataFrame(
        rows,
        index=dates,
        columns=columns,
    )

    with pytest.raises(ValueError, match="Close"):
        extract_close(raw, ("AAPL",))


def test_extract_close_rejects_missing_ticker_by_name():
    raw = _fake_download()

    with pytest.raises(ValueError, match="NVDA"):
        extract_close(raw, ("AAPL", "NVDA"))


def test_extract_close_rejects_all_nan_ticker_by_name():
    raw = _fake_download(msft_close=[float("nan"), float("nan"), float("nan")])

    with pytest.raises(ValueError, match="MSFT"):
        extract_close(raw, ("AAPL", "MSFT"))


def test_extract_close_rejects_duplicate_tickers():
    raw = _fake_download()

    with pytest.raises(ValueError, match="duplicate"):
        extract_close(raw, ("AAPL", "AAPL"))


def test_extract_close_rejects_empty_tickers():
    raw = _fake_download()

    with pytest.raises(ValueError, match="empty"):
        extract_close(raw, ())


def test_extract_close_rejects_string_tickers():
    raw = _fake_download()

    with pytest.raises(TypeError, match="tuple"):
        extract_close(raw, "AAPL")  # type: ignore[arg-type]


def test_extract_close_filters_subset_without_volume():
    raw = _fake_download()

    result = extract_close(raw, ("AAPL",))

    assert len(result.columns) == 1
    assert list(result.columns) == ["AAPL"]
    assert "Volume" not in result.columns
    assert not isinstance(result.columns, pd.MultiIndex)
    assert result["AAPL"].tolist() == pytest.approx([100.0, 105.0, 110.0])