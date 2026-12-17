import math

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.portfolio import (
    portfolio_return,
    portfolio_variance,
    portfolio_volatility,
    sharpe_ratio,
    validate_weights,
)


def test_two_asset_uncorrelated_equal_weights_hand_calculation():
    weights = np.array([0.5, 0.5])
    cov = np.array(
        [
            [0.20**2, 0.0],
            [0.0, 0.30**2],
        ]
    )

    var = portfolio_variance(weights, cov)
    vol = portfolio_volatility(weights, cov)

    assert var == pytest.approx(0.0325)
    assert vol == pytest.approx(math.sqrt(0.0325), rel=1e-12)
    assert vol == pytest.approx(0.18027756377319948)


def test_portfolio_return_matches_dot_product_with_pandas_inputs():
    weights = pd.Series([0.6, 0.4], index=["AAPL", "MSFT"])
    expected_returns = pd.Series([0.12, 0.07], index=["AAPL", "MSFT"])

    ret = portfolio_return(weights, expected_returns)

    assert ret == pytest.approx(0.6 * 0.12 + 0.4 * 0.07)


def test_portfolio_return_rejects_mismatched_series_labels():
    weights = pd.Series({"MSFT": 0.9, "AAPL": 0.1})
    mu = pd.Series({"AAPL": 0.12, "MSFT": 0.08})

    with pytest.raises(ValueError, match="labels"):
        portfolio_return(weights, mu)


def test_portfolio_variance_rejects_mismatched_series_and_dataframe_labels():
    weights = pd.Series({"MSFT": 0.6, "AAPL": 0.4})
    cov = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["AAPL", "MSFT"],
        columns=["AAPL", "MSFT"],
    )

    with pytest.raises(ValueError, match="labels"):
        portfolio_variance(weights, cov)


def test_correlated_two_asset_portfolio_variance_and_volatility():
    weights = [0.6, 0.4]
    sigma_1, sigma_2, rho = 0.20, 0.30, 0.5
    cov = np.array(
        [
            [sigma_1**2, rho * sigma_1 * sigma_2],
            [rho * sigma_1 * sigma_2, sigma_2**2],
        ]
    )

    expected_var = (
        (0.6**2) * (0.20**2)
        + (0.4**2) * (0.30**2)
        + 2.0 * 0.6 * 0.4 * 0.5 * 0.20 * 0.30
    )

    assert portfolio_variance(weights, cov) == pytest.approx(expected_var)
    assert portfolio_volatility(weights, cov) == pytest.approx(math.sqrt(expected_var))


def test_rejects_mismatched_dimensions():
    weights = np.array([0.5, 0.5])
    bad_returns = np.array([0.1, 0.2, 0.3])
    bad_cov = np.eye(3)

    with pytest.raises(ValueError, match="Shape mismatch"):
        portfolio_return(weights, bad_returns)

    with pytest.raises(ValueError, match="Shape mismatch"):
        portfolio_variance(weights, bad_cov)

    with pytest.raises(ValueError, match="Shape mismatch"):
        portfolio_volatility(weights, bad_cov)


def test_rejects_non_square_covariance_and_non_finite_values():
    weights = np.array([0.5, 0.5])
    non_square_cov = np.ones((2, 3))

    with pytest.raises(ValueError, match="square"):
        portfolio_variance(weights, non_square_cov)

    nan_weights = np.array([0.5, float("nan")])
    valid_returns = np.array([0.1, 0.2])
    valid_cov = np.eye(2)

    with pytest.raises(ValueError, match="finite"):
        portfolio_return(nan_weights, valid_returns)

    with pytest.raises(ValueError, match="finite"):
        portfolio_variance(nan_weights, valid_cov)

    inf_cov = np.array([[0.04, float("inf")], [float("inf"), 0.09]])
    with pytest.raises(ValueError, match="finite"):
        portfolio_variance(weights, inf_cov)


def test_portfolio_variance_clamps_tiny_negative_rounding_to_zero():
    weights = [1.0, -1.0]
    cov = [[1.0, 1.0 + 1e-13], [1.0 + 1e-13, 1.0]]

    assert portfolio_variance(weights, cov) == 0.0


def test_portfolio_variance_rejects_genuinely_negative_variance():
    weights = [1.0, -1.0]
    cov = [[1.0, 2.0], [2.0, 1.0]]

    with pytest.raises(ValueError, match="negative"):
        portfolio_variance(weights, cov)


def test_validate_weights_reorders_matching_labels():
    weights = pd.Series({"MSFT": 0.4, "AAPL": 0.6})
    reordered = validate_weights(weights, ["AAPL", "MSFT"])

    assert list(reordered.index) == ["AAPL", "MSFT"]
    assert reordered.to_numpy() == pytest.approx([0.6, 0.4])


def test_validate_weights_allows_short_when_enabled():
    short_weights = validate_weights(
        pd.Series({"AAPL": 1.2, "MSFT": -0.2}),
        ["AAPL", "MSFT"],
        allow_short=True,
    )
    assert short_weights.to_numpy() == pytest.approx([1.2, -0.2])


def test_validate_weights_rejects_non_series():
    with pytest.raises(TypeError, match="Series"):
        validate_weights([0.6, 0.4], ["AAPL", "MSFT"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("weights", "expected_tickers", "allow_short", "match"),
    [
        (
            pd.Series({"AAPL": 0.6, "GOOGL": 0.4}),
            ["AAPL", "MSFT"],
            False,
            "labels",
        ),
        (
            pd.Series({"AAPL": 0.6, "MSFT": float("nan")}),
            ["AAPL", "MSFT"],
            False,
            "finite",
        ),
        (
            pd.Series({"AAPL": 0.5, "MSFT": 0.4}),
            ["AAPL", "MSFT"],
            False,
            "sum to 1",
        ),
        (
            pd.Series({"AAPL": 1.2, "MSFT": -0.2}),
            ["AAPL", "MSFT"],
            False,
            "negative",
        ),
    ],
)
def test_validate_weights_rejects_invalid_series(
    weights: pd.Series,
    expected_tickers: list[str],
    allow_short: bool,
    match: str,
):
    with pytest.raises(ValueError, match=match):
        validate_weights(weights, expected_tickers, allow_short=allow_short)


def test_sharpe_ratio_hand_calculation():
    weights = [0.5, 0.5]
    mu = [0.10, 0.14]
    cov = [[0.04, 0.0], [0.0, 0.09]]
    rf = 0.02

    sr = sharpe_ratio(weights, mu, cov, rf)
    expected_sr = (0.12 - 0.02) / math.sqrt(0.0325)

    assert sr == pytest.approx(expected_sr)
    assert sr == pytest.approx(0.10 / 0.18027756377319948)


@pytest.mark.parametrize("bad_rf", [4.39, 1.0, -1.0, float("nan"), float("inf")])
def test_sharpe_ratio_rejects_non_finite_or_unit_magnitude_risk_free_rate(bad_rf: float):
    weights = [0.5, 0.5]
    mu = [0.10, 0.14]
    cov = [[0.04, 0.0], [0.0, 0.09]]

    with pytest.raises(ValueError, match="risk_free_rate"):
        sharpe_ratio(weights, mu, cov, risk_free_rate=bad_rf)


def test_sharpe_ratio_rejects_zero_volatility_from_negative_correlation():
    weights = [0.5, 0.5]
    mu = [0.10, 0.14]
    neg_corr_cov = [[0.04, -0.04], [-0.04, 0.04]]

    with pytest.raises(ValueError, match="zero"):
        sharpe_ratio(weights, mu, neg_corr_cov, risk_free_rate=0.02)