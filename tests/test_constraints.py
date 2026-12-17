import numpy as np
import pytest

from portfolio_engine.constraints import max_feasible_return, min_feasible_return


def test_feasible_returns_hand_calculated_capped_case():
    mu = np.array([0.1, 0.2, 0.3])
    assert max_feasible_return(mu, max_weight=0.5) == pytest.approx(0.25)
    assert min_feasible_return(mu, max_weight=0.5) == pytest.approx(0.15)


def test_feasible_returns_uncapped_equals_extrema_and_handles_unsorted_mu():
    mu_unsorted = np.array([0.22, 0.07, 0.15, 0.31])
    assert max_feasible_return(mu_unsorted, max_weight=1.0) == pytest.approx(
        0.31
    )
    assert min_feasible_return(mu_unsorted, max_weight=1.0) == pytest.approx(
        0.07
    )


def test_feasible_returns_reject_invalid_inputs():
    mu = np.array([0.05, 0.10, 0.15, 0.20, 0.25])

    # Below 1/n (0.2) would silently under-allocate weights if allowed
    with pytest.raises(ValueError, match="max_weight"):
        max_feasible_return(mu, max_weight=0.1)

    with pytest.raises(ValueError, match="max_weight"):
        min_feasible_return(mu, max_weight=0.1)

    with pytest.raises(ValueError, match="finite"):
        max_feasible_return(np.array([0.1, np.nan, 0.2]), max_weight=0.5)

    with pytest.raises(ValueError, match="1-D"):
        max_feasible_return(np.ones((2, 2)), max_weight=0.6)