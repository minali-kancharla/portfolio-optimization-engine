import numpy as np
import pandas as pd
import pytest

from portfolio_engine.metrics import compute_drawdown_series, compute_max_drawdown


def _frame(values: dict[str, list[float]]) -> pd.DataFrame:
    n = len(next(iter(values.values())))
    return pd.DataFrame(values, index=pd.bdate_range("2024-01-02", periods=n))


def test_drawdown_series_analytic_case():
    # wealth: 1.0, 1.10, 0.88, 0.968 -> peak 1.10 -> drawdowns 0, 0, -0.20, -0.12
    df = _frame({"s": [0.10, -0.20, 0.10]})

    dd = compute_drawdown_series(df)

    assert dd["s"].to_numpy() == pytest.approx([0.0, 0.0, -0.20, -0.12])


def test_drawdown_series_anchor_row_and_index():
    df = _frame({"a": [0.01, -0.02, 0.03], "b": [0.0, 0.01, -0.01]})

    dd = compute_drawdown_series(df)

    assert len(dd) == len(df) + 1
    assert dd.index[0] == df.index[0] - pd.Timedelta(days=1)
    assert dd.iloc[0].to_numpy() == pytest.approx([0.0, 0.0])
    assert list(dd.columns) == ["a", "b"]


def test_drawdown_series_is_never_positive_and_zero_at_new_highs():
    rng = np.random.default_rng(7)
    df = _frame({"a": list(rng.normal(0.0005, 0.01, 200))})

    dd = compute_drawdown_series(df)

    assert (dd["a"] <= 1e-15).all()
    wealth_is_peak = (1.0 + df["a"]).cumprod().cummax() == (1.0 + df["a"]).cumprod()
    assert dd["a"].iloc[1:][wealth_is_peak.to_numpy()].abs().max() < 1e-12


def test_drawdown_series_minimum_matches_max_drawdown_per_column():
    rng = np.random.default_rng(11)
    df = _frame(
        {
            "a": list(rng.normal(0.0004, 0.012, 150)),
            "b": list(rng.normal(0.0008, 0.020, 150)),
        }
    )

    dd = compute_drawdown_series(df)

    for col in df.columns:
        assert dd[col].min() == pytest.approx(compute_max_drawdown(df[col]))


def test_drawdown_series_monotonic_gains_have_no_drawdown():
    df = _frame({"up": [0.01, 0.02, 0.005, 0.03]})

    assert (compute_drawdown_series(df)["up"] == 0.0).all()


def test_drawdown_series_does_not_mutate_input():
    df = _frame({"a": [0.01, -0.02, 0.03]})
    snapshot = df.copy(deep=True)

    compute_drawdown_series(df)

    pd.testing.assert_frame_equal(df, snapshot)


def test_drawdown_series_propagates_validation_errors():
    with pytest.raises(TypeError, match="DataFrame"):
        compute_drawdown_series([0.01, 0.02])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"<= -1\.0"):
        compute_drawdown_series(_frame({"a": [-1.0, 0.05]}))
