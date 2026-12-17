from datetime import datetime, timezone, timedelta
import json

import pandas as pd
import pytest

from portfolio_engine.config import Config
from portfolio_engine.data import (
    build_manifest,
    download_prices,
    exclusive_end,
    extract_close,
    file_sha256,
    load_prices,
    save_prices,
    write_manifest,
)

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


def test_save_and_load_prices_round_trip(tmp_path):
    target = tmp_path / "prices.csv"
    original = extract_close(_fake_download(), ("AAPL", "MSFT"))

    save_prices(original, target)
    loaded = load_prices(target)

    pd.testing.assert_frame_equal(loaded, original, check_freq=False, check_names=False)
    assert loaded.index.name == "Date"
    assert target.read_text(encoding="utf-8").splitlines()[0].startswith("Date,")


def test_save_and_load_prices_preserves_round_trip_float_precision(tmp_path):
    target = tmp_path / "precise_prices.csv"
    dates = pd.date_range("2026-01-01", periods=2, freq="D")
    original = pd.DataFrame({"AAPL": [123.45678901234567, 124.98765432109876]}, index=dates)

    save_prices(original, target)
    loaded = load_prices(target)

    pd.testing.assert_frame_equal(
        loaded,
        original,
        check_exact=True,
        check_names=False,
        check_freq=False,
    )


def test_save_prices_returns_matching_sha256(tmp_path):
    target = tmp_path / "prices.csv"
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))

    returned_hash = save_prices(prices, target)

    assert returned_hash == file_sha256(target)


def test_save_prices_refuses_overwrite(tmp_path):
    target = tmp_path / "prices.csv"
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    save_prices(prices, target)

    with pytest.raises(FileExistsError):
        save_prices(prices, target)


def test_save_prices_creates_missing_parent_dirs(tmp_path):
    nested = tmp_path / "nested" / "dir" / "prices.csv"
    prices = extract_close(_fake_download(), ("AAPL",))

    digest = save_prices(prices, nested)

    assert nested.is_file()
    assert digest == file_sha256(nested)


def test_save_prices_rejects_non_dataframe_and_empty_dataframe(tmp_path):
    with pytest.raises(TypeError, match="DataFrame"):
        save_prices({"AAPL": [100.0]}, tmp_path / "bad_type.csv")  # type: ignore[arg-type]

    empty_df = pd.DataFrame({"AAPL": pd.Series(dtype="float64")})
    with pytest.raises(ValueError, match="empty"):
        save_prices(empty_df, tmp_path / "empty.csv")


def test_load_prices_missing_file_raises(tmp_path):
    missing = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_prices(missing)


def test_load_prices_header_only_raises_no_rows(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("Date,AAPL\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no rows"):
        load_prices(empty_csv)


def test_load_prices_missing_date_column_raises(tmp_path):
    bad_csv = tmp_path / "wrong_index.csv"
    bad_csv.write_text("Day,AAPL\n2026-01-02,100\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_prices(bad_csv)


def test_build_manifest_expected_keys_and_values():
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    cfg = Config(
        tickers=("AAPL", "MSFT"),
        start_date="2026-01-01",
        end_date="2026-01-03",
    )
    versions = {"pandas": "2.2.0", "yfinance": "0.2.50"}
    downloaded_at = datetime(2026, 1, 4, 15, 30, 0, tzinfo=timezone.utc)

    manifest = build_manifest(
        prices=prices,
        sha256="abc123",
        config=cfg,
        library_versions=versions,
        downloaded_at=downloaded_at,
    )

    assert set(manifest.keys()) == {
        "tickers",
        "requested_start",
        "requested_end",
        "first_date",
        "last_date",
        "n_rows",
        "auto_adjust",
        "sha256",
        "library_versions",
        "downloaded_at_utc",
    }
    assert manifest["tickers"] == ["AAPL", "MSFT"]
    assert manifest["requested_start"] == "2026-01-01"
    assert manifest["requested_end"] == "2026-01-03"
    assert manifest["first_date"] == "2026-01-01"
    assert manifest["last_date"] == "2026-01-03"
    assert manifest["n_rows"] == 3
    assert manifest["auto_adjust"] is True
    assert manifest["sha256"] == "abc123"
    assert manifest["library_versions"] == versions
    assert manifest["downloaded_at_utc"] == "2026-01-04T15:30:00+00:00"


def test_build_manifest_is_json_serializable():
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-01-03")
    downloaded_at = datetime(2026, 1, 4, 10, 0, 0, tzinfo=timezone.utc)

    manifest = build_manifest(
        prices=prices,
        sha256="hashval",
        config=cfg,
        library_versions={"numpy": "1.26.4"},
        downloaded_at=downloaded_at,
    )

    serialized = json.dumps(manifest)
    assert isinstance(serialized, str)


def test_build_manifest_converts_non_utc_timezone_to_utc():
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-01-03")
    pst = timezone(timedelta(hours=-8))
    downloaded_at = datetime(2026, 1, 4, 7, 30, 0, tzinfo=pst)

    manifest = build_manifest(
        prices=prices,
        sha256="hashval",
        config=cfg,
        library_versions={},
        downloaded_at=downloaded_at,
    )

    assert manifest["downloaded_at_utc"] == "2026-01-04T15:30:00+00:00"


def test_build_manifest_rejects_naive_datetime_and_invalid_prices():
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-01-03")
    naive_dt = datetime(2026, 1, 4, 12, 0, 0)

    with pytest.raises(ValueError, match="timezone"):
        build_manifest(prices, "hashval", cfg, {}, naive_dt)

    empty_df = pd.DataFrame({"AAPL": pd.Series(dtype="float64")})
    aware_dt = datetime(2026, 1, 4, 12, 0, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="empty"):
        build_manifest(empty_df, "hashval", cfg, {}, aware_dt)

    with pytest.raises(TypeError, match="DataFrame"):
        build_manifest({"AAPL": [100.0]}, "hashval", cfg, {}, aware_dt)  # type: ignore[arg-type]


def test_write_manifest_round_trip_and_refuses_overwrite(tmp_path):
    target = tmp_path / "sub" / "manifest.json"
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-01-03")
    manifest = build_manifest(
        prices=prices,
        sha256="deadbeef",
        config=cfg,
        library_versions={"pandas": "2.2.0"},
        downloaded_at=datetime(2026, 1, 4, 12, 0, 0, tzinfo=timezone.utc),
    )

    write_manifest(manifest, target)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded == manifest

    with pytest.raises(FileExistsError):
        write_manifest(manifest, target)

def test_build_manifest_rejects_mismatched_columns_and_config_tickers():
    prices = extract_close(_fake_download(), ("AAPL", "MSFT"))
    cfg = Config(
        tickers=("AAPL", "MSFT", "NVDA"),
        start_date="2026-01-01",
        end_date="2026-01-03",
    )
    downloaded_at = datetime(2026, 1, 4, 12, 0, 0, tzinfo=timezone.utc)

    with pytest.raises(ValueError, match=r"\['AAPL', 'MSFT'\].*\['AAPL', 'MSFT', 'NVDA'\]"):
        build_manifest(
            prices=prices,
            sha256="hashval",
            config=cfg,
            library_versions={},
            downloaded_at=downloaded_at,
        )

def test_download_prices_passes_expected_arguments(monkeypatch):
    calls = {}

    def fake_download(*args, **kwargs):
        calls.update(kwargs)
        return _fake_download()

    monkeypatch.setattr("portfolio_engine.data.yf.download", fake_download)
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-01-03")

    result = download_prices(cfg)

    assert calls["end"] == "2026-01-04"
    assert calls["auto_adjust"] is True
    assert list(result.columns) == ["AAPL", "MSFT"]


def test_download_prices_passes_ticker_list_and_start_date(monkeypatch):
    calls = {}

    def fake_download(*args, **kwargs):
        calls.update(kwargs)
        return _fake_download()

    monkeypatch.setattr("portfolio_engine.data.yf.download", fake_download)
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-01-03")

    download_prices(cfg)

    assert calls["tickers"] == ["AAPL", "MSFT"]
    assert isinstance(calls["tickers"], list)
    assert calls["start"] == "2026-01-01"


def test_download_prices_rejects_stale_last_date(monkeypatch):
    def fake_download(*args, **kwargs):
        return _fake_download()

    monkeypatch.setattr("portfolio_engine.data.yf.download", fake_download)
    cfg = Config(tickers=("AAPL", "MSFT"), start_date="2026-01-01", end_date="2026-03-01")

    with pytest.raises(ValueError, match="2026-01-03"):
        download_prices(cfg)