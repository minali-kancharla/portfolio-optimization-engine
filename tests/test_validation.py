import numpy as np
import pandas as pd
import pytest

from portfolio_engine.validation import (
    validate_covariance_dataframe,
    validate_max_weight,
    validate_mu_series,
)


def test_validate_covariance_dataframe_accept_and_reject():
    cov = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    arr = validate_covariance_dataframe(cov)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (2, 2)

    with pytest.raises(TypeError, match="DataFrame"):
        validate_covariance_dataframe([[0.04, 0.0], [0.0, 0.09]])  # type: ignore[arg-type]

    non_square = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.09, 0.0]],
        index=["A", "B"],
        columns=["A", "B", "C"],
    )
    with pytest.raises(ValueError, match="square"):
        validate_covariance_dataframe(non_square)

    mismatched = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "X"],
    )
    with pytest.raises(ValueError, match="matching"):
        validate_covariance_dataframe(mismatched)


def test_validate_mu_series_accept_and_reject():
    cov = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    mu = pd.Series([0.10, 0.14], index=["A", "B"])
    arr = validate_mu_series(mu, cov)
    assert arr == pytest.approx([0.10, 0.14])

    with pytest.raises(TypeError, match="Series"):
        validate_mu_series([0.10, 0.14], cov)  # type: ignore[arg-type]

    wrong_order = pd.Series([0.10, 0.14], index=["B", "A"])
    with pytest.raises(ValueError, match="labels"):
        validate_mu_series(wrong_order, cov)

    nan_mu = pd.Series([0.10, np.nan], index=["A", "B"])
    with pytest.raises(ValueError, match="finite"):
        validate_mu_series(nan_mu, cov)


def test_validate_max_weight_accept_and_reject():
    assert validate_max_weight(0.5, n_assets=4) == pytest.approx(0.5)
    assert validate_max_weight(0.25, n_assets=4) == pytest.approx(0.25)

    with pytest.raises(TypeError, match="number"):
        validate_max_weight(True, n_assets=4)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_weight"):
        validate_max_weight(0.2, n_assets=4)

    with pytest.raises(ValueError, match="finite"):
        validate_max_weight(np.nan, n_assets=4)