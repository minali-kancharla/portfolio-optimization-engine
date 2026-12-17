import numpy as np
import pandas as pd
import pytest

from portfolio_engine.estimators import annualized_covariance, annualized_mean_returns


def test_hand_calculated_annualized_means_and_covariance():
    dates = pd.date_range("2026-01-02", periods=3, freq="B")
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, 0.03],
            "B": [0.02, 0.01, 0.00],
        },
        index=dates,
    )

    means = annualized_mean_returns(returns, trading_days=252)
    cov = annualized_covariance(returns, trading_days=252)

    assert means["A"] == pytest.approx(5.04)
    assert means["B"] == pytest.approx(2.52)

    expected_cov = np.array(
        [
            [0.0252, -0.0252],
            [-0.0252, 0.0252],
        ]
    )
    assert cov.to_numpy() == pytest.approx(expected_cov)
    assert list(cov.index) == ["A", "B"]
    assert list(cov.columns) == ["A", "B"]


def test_covariance_matrix_is_symmetric_and_positive_semidefinite():
    dates = pd.date_range("2026-01-02", periods=6, freq="B")
    returns = pd.DataFrame(
        {
            "AAPL": [0.01, -0.02, 0.03, 0.005, -0.01, 0.02],
            "MSFT": [0.005, -0.01, 0.015, 0.002, -0.008, 0.012],
            "GOOGL": [-0.01, 0.02, 0.01, -0.005, 0.015, -0.004],
        },
        index=dates,
    )

    cov = annualized_covariance(returns)
    pd.testing.assert_frame_equal(cov, cov.T)

    eigenvalues = np.linalg.eigvalsh(cov.to_numpy())
    assert eigenvalues.min() >= -1e-12


def test_diagonal_matches_annualized_variance_of_each_column():
    dates = pd.date_range("2026-01-02", periods=5, freq="B")
    returns = pd.DataFrame(
        {
            "A": [0.01, -0.01, 0.02, 0.00, -0.02],
            "B": [0.03, 0.01, -0.01, 0.02, 0.00],
        },
        index=dates,
    )
    trading_days = 252
    cov = annualized_covariance(returns, trading_days=trading_days)

    for col in returns.columns:
        expected_var = returns[col].var(ddof=1) * trading_days
        assert cov.loc[col, col] == pytest.approx(expected_var)


def test_doubling_trading_days_doubles_covariance_and_accepts_numpy_int():
    dates = pd.date_range("2026-01-02", periods=5, freq="B")
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, -0.01, 0.015, 0.005],
            "B": [-0.005, 0.01, 0.02, -0.01, 0.008],
        },
        index=dates,
    )

    cov_base = annualized_covariance(returns, trading_days=np.int64(252))
    cov_doubled = annualized_covariance(returns, trading_days=np.int64(504))

    assert cov_doubled.to_numpy() == pytest.approx(2.0 * cov_base.to_numpy())


def test_rejects_non_dataframe_returns():
    data = [[0.01, 0.02], [0.02, 0.01], [0.03, 0.00]]
    with pytest.raises(TypeError, match="DataFrame"):
        annualized_mean_returns(data)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="DataFrame"):
        annualized_covariance(data)  # type: ignore[arg-type]


def test_rejects_non_numeric_or_boolean_trading_days():
    dates = pd.date_range("2026-01-02", periods=4, freq="B")
    returns = pd.DataFrame(
        {"A": [0.01, 0.02, 0.01, 0.03], "B": [0.02, 0.01, 0.02, 0.01]},
        index=dates,
    )

    for bad_days in ("252", True):
        with pytest.raises(TypeError, match="number"):
            annualized_mean_returns(returns, trading_days=bad_days)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="number"):
            annualized_covariance(returns, trading_days=bad_days)  # type: ignore[arg-type]


def test_rejects_non_positive_trading_days():
    dates = pd.date_range("2026-01-02", periods=4, freq="B")
    returns = pd.DataFrame(
        {"A": [0.01, 0.02, 0.01, 0.03], "B": [0.02, 0.01, 0.02, 0.01]},
        index=dates,
    )

    for bad_days in (0, -252, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            annualized_mean_returns(returns, trading_days=bad_days)
        with pytest.raises(ValueError, match="positive"):
            annualized_covariance(returns, trading_days=bad_days)


def test_rejects_empty_dataframe():
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="finite"):
        annualized_mean_returns(empty_df)
    with pytest.raises(ValueError, match="finite"):
        annualized_covariance(empty_df)


def test_rejects_nan_or_infinite_values():
    dates = pd.date_range("2026-01-02", periods=4, freq="B")
    base = pd.DataFrame(
        {"A": [0.01, 0.02, 0.01, 0.03], "B": [0.02, 0.01, 0.02, 0.01]},
        index=dates,
    )

    nan_df = base.copy()
    nan_df.iloc[1, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        annualized_mean_returns(nan_df)
    with pytest.raises(ValueError, match="finite"):
        annualized_covariance(nan_df)

    inf_df = base.copy()
    inf_df.iloc[2, 1] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        annualized_mean_returns(inf_df)
    with pytest.raises(ValueError, match="finite"):
        annualized_covariance(inf_df)


def test_rejects_when_rows_not_greater_than_columns():
    dates = pd.date_range("2026-01-02", periods=2, freq="B")
    equal_shape = pd.DataFrame(
        {"A": [0.01, 0.02], "B": [0.02, 0.01]},
        index=dates,
    )

    with pytest.raises(ValueError, match="greater than"):
        annualized_mean_returns(equal_shape)
    with pytest.raises(ValueError, match="greater than"):
        annualized_covariance(equal_shape)