import numpy as np
import pandas as pd
import pytest

from portfolio_engine.optimizer import minimum_variance_portfolio
from portfolio_engine.portfolio import portfolio_variance


def test_minimum_variance_two_asset_uncorrelated_analytic():
    cov = pd.DataFrame(
        [[0.20**2, 0.0], [0.0, 0.30**2]],
        index=["A", "B"],
        columns=["A", "B"],
    )

    w = minimum_variance_portfolio(cov, allow_short=False)
    expected_w_a = (0.30**2) / (0.20**2 + 0.30**2)

    assert list(w.index) == ["A", "B"]
    assert w["A"] == pytest.approx(expected_w_a, abs=1e-6)
    assert w["B"] == pytest.approx(1.0 - expected_w_a, abs=1e-6)


def test_minimum_variance_binding_constraint_and_short_allowed():
    rho = 0.9
    cov = pd.DataFrame(
        [
            [0.20**2, rho * 0.20 * 0.30],
            [rho * 0.20 * 0.30, 0.30**2],
        ],
        index=["A", "B"],
        columns=["A", "B"],
    )

    long_only = minimum_variance_portfolio(cov, allow_short=False)
    assert long_only.to_numpy() == pytest.approx([1.0, 0.0], abs=1e-6)

    short_ok = minimum_variance_portfolio(cov, allow_short=True)
    assert short_ok["A"] == pytest.approx(18.0 / 11.0, abs=1e-6)
    assert short_ok["B"] == pytest.approx(-7.0 / 11.0, abs=1e-6)


def test_minimum_variance_invariants():
    cov = pd.DataFrame(
        [
            [0.05, 0.015, 0.01],
            [0.015, 0.04, 0.005],
            [0.01, 0.005, 0.06],
        ],
        index=["AAPL", "MSFT", "GOOGL"],
        columns=["AAPL", "MSFT", "GOOGL"],
    )

    w = minimum_variance_portfolio(cov, allow_short=False)
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert (w >= 0.0).all()


def test_minimum_variance_matches_closed_form_three_asset():
    cov = pd.DataFrame(
        [
            [0.05, 0.015, 0.01],
            [0.015, 0.04, 0.005],
            [0.01, 0.005, 0.06],
        ],
        index=["AAPL", "MSFT", "GOOGL"],
        columns=["AAPL", "MSFT", "GOOGL"],
    )
    matrix = cov.to_numpy()
    ones = np.ones(len(cov.columns))
    raw_solved = np.linalg.solve(matrix, ones)
    closed_form = raw_solved / np.sum(raw_solved)

    assert np.all(closed_form > 0.0)

    long_only = minimum_variance_portfolio(cov, allow_short=False)
    short_ok = minimum_variance_portfolio(cov, allow_short=True)

    assert long_only.to_numpy() == pytest.approx(closed_form, abs=1e-6)
    assert short_ok.to_numpy() == pytest.approx(closed_form, abs=1e-6)


def test_minimum_variance_single_asset_and_non_alphabetical_label_order():
    single_cov = pd.DataFrame([[0.04]], index=["SPY"], columns=["SPY"])
    single_w = minimum_variance_portfolio(single_cov, allow_short=False)
    assert list(single_w.index) == ["SPY"]
    assert single_w.to_numpy() == pytest.approx([1.0], abs=1e-12)

    ordered_tickers = ["TSLA", "AAPL", "MSFT"]
    cov = pd.DataFrame(
        [
            [0.12, 0.02, 0.01],
            [0.02, 0.05, 0.015],
            [0.01, 0.015, 0.04],
        ],
        index=ordered_tickers,
        columns=ordered_tickers,
    )
    w = minimum_variance_portfolio(cov, allow_short=False)
    assert list(w.index) == ordered_tickers


def test_minimum_variance_beats_equal_weights_and_1000_dirichlet_portfolios():
    cov = pd.DataFrame(
        [
            [0.06, 0.02, 0.01, 0.005],
            [0.02, 0.09, 0.02, 0.01],
            [0.01, 0.02, 0.04, 0.015],
            [0.005, 0.01, 0.015, 0.07],
        ],
        index=["A", "B", "C", "D"],
        columns=["A", "B", "C", "D"],
    )
    n = len(cov.columns)
    opt_w = minimum_variance_portfolio(cov, allow_short=False)
    opt_var = portfolio_variance(opt_w, cov)

    equal_w = np.full(n, 1.0 / n)
    assert opt_var <= portfolio_variance(equal_w, cov) + 1e-12

    rng = np.random.default_rng(0)
    random_weights = rng.dirichlet(np.ones(n), size=1000)
    for rand_w in random_weights:
        assert opt_var <= portfolio_variance(rand_w, cov) + 1e-12


def test_minimum_variance_rejects_invalid_covariance_and_solver_failure(monkeypatch):
    with pytest.raises(TypeError, match="DataFrame"):
        minimum_variance_portfolio([[0.04, 0.0], [0.0, 0.09]])  # type: ignore[arg-type]

    non_square = pd.DataFrame(
        [[0.04, 0.01, 0.0], [0.01, 0.09, 0.0]],
        index=["A", "B"],
        columns=["A", "B", "C"],
    )
    with pytest.raises(ValueError, match="square"):
        minimum_variance_portfolio(non_square)

    mislabeled = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "X"],
    )
    with pytest.raises(ValueError, match="matching"):
        minimum_variance_portfolio(mislabeled)

    non_finite = pd.DataFrame(
        [[0.04, float("nan")], [float("nan"), 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )
    with pytest.raises(ValueError, match="finite"):
        minimum_variance_portfolio(non_finite)

    valid_cov = pd.DataFrame(
        [[0.04, 0.0], [0.0, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )

    class DummyResult:
        success = False
        message = "forced failure"
        x = np.array([0.5, 0.5])

    monkeypatch.setattr(
        "portfolio_engine.optimizer.minimize",
        lambda *args, **kwargs: DummyResult(),
    )
    with pytest.raises(RuntimeError, match="forced failure"):
        minimum_variance_portfolio(valid_cov)