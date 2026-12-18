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

    # Same-day query on Friday must NOT use 2024-01-05 (5.25%); picks 2024-01-04 (5.00%)
    assert risk_free_as_of(s, pd.Timestamp("2024-01-05")) == pytest.approx(0.0500)
    # Weekend query on Sunday picks Friday's 2024-01-05 (5.25%)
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
