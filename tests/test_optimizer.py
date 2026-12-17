import numpy as np
import pandas as pd
import pytest

from portfolio_engine.constraints import max_feasible_return, min_feasible_return
from portfolio_engine.optimizer import (
    maximum_sharpe_portfolio,
    minimum_variance_for_target_return,
    minimum_variance_portfolio,
)
from portfolio_engine.portfolio import (
    portfolio_return,
    portfolio_variance,
    portfolio_volatility,
    sharpe_ratio,
)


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


def test_minimum_variance_rejects_invalid_covariance_and_solver_failure(
    monkeypatch,
):
    with pytest.raises(TypeError, match="DataFrame"):
        minimum_variance_portfolio(
            [[0.04, 0.0], [0.0, 0.09]]  # type: ignore[arg-type]
        )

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


def test_maximum_sharpe_two_asset_uncorrelated_analytic():
    tickers = ["A", "B"]
    mu = pd.Series([0.10, 0.14], index=tickers)
    cov = pd.DataFrame(
        [[0.20**2, 0.0], [0.0, 0.30**2]],
        index=tickers,
        columns=tickers,
    )
    rf = 0.02

    w = maximum_sharpe_portfolio(mu, cov, risk_free_rate=rf, allow_short=False)
    assert w.to_numpy() == pytest.approx([0.6, 0.4], abs=1e-6)


def test_maximum_sharpe_matches_closed_form_three_asset():
    tickers = ["AAPL", "MSFT", "GOOGL"]
    mu = pd.Series([0.15, 0.11, 0.13], index=tickers)
    cov = pd.DataFrame(
        [
            [0.05, 0.012, 0.008],
            [0.012, 0.04, 0.006],
            [0.008, 0.006, 0.06],
        ],
        index=tickers,
        columns=tickers,
    )
    rf = 0.03

    excess = (mu - rf).to_numpy()
    raw = np.linalg.solve(cov.to_numpy(), excess)
    closed_form = raw / np.sum(raw)
    assert np.all(closed_form > 0.0)

    w_long = maximum_sharpe_portfolio(
        mu, cov, risk_free_rate=rf, allow_short=False
    )
    w_short = maximum_sharpe_portfolio(
        mu, cov, risk_free_rate=rf, allow_short=True
    )

    assert w_long.to_numpy() == pytest.approx(closed_form, abs=1e-6)
    assert w_short.to_numpy() == pytest.approx(closed_form, abs=1e-6)


def test_maximum_sharpe_beats_equal_weights_and_1000_dirichlet_portfolios():
    tickers = ["A", "B", "C", "D"]
    mu = pd.Series([0.09, 0.14, 0.11, 0.16], index=tickers)
    cov = pd.DataFrame(
        [
            [0.05, 0.01, 0.015, 0.005],
            [0.01, 0.08, 0.02, 0.01],
            [0.015, 0.02, 0.04, 0.01],
            [0.005, 0.01, 0.01, 0.09],
        ],
        index=tickers,
        columns=tickers,
    )
    rf = 0.02
    n = len(tickers)

    opt_w = maximum_sharpe_portfolio(
        mu, cov, risk_free_rate=rf, allow_short=False
    )
    opt_sr = sharpe_ratio(opt_w, mu, cov, rf)

    equal_w = np.full(n, 1.0 / n)
    assert opt_sr >= sharpe_ratio(equal_w, mu, cov, rf) - 1e-9

    rng = np.random.default_rng(0)
    for rand_w in rng.dirichlet(np.ones(n), size=1000):
        assert opt_sr >= sharpe_ratio(rand_w, mu, cov, rf) - 1e-9


def test_maximum_sharpe_respects_max_weight_cap_across_five_assets():
    tickers = ["A", "B", "C", "D", "E"]
    mu = pd.Series([0.07, 0.10, 0.36, 0.09, 0.12], index=tickers)
    cov = pd.DataFrame(
        [
            [0.05, 0.01, 0.004, 0.008, 0.005],
            [0.01, 0.06, 0.005, 0.007, 0.008],
            [0.004, 0.005, 0.04, 0.004, 0.005],
            [0.008, 0.007, 0.004, 0.05, 0.006],
            [0.005, 0.008, 0.005, 0.006, 0.06],
        ],
        index=tickers,
        columns=tickers,
    )
    rf = 0.02
    cap = 0.30

    uncapped = maximum_sharpe_portfolio(
        mu, cov, risk_free_rate=rf, max_weight=1.0
    )
    assert uncapped.max() > cap

    capped = maximum_sharpe_portfolio(
        mu, cov, risk_free_rate=rf, max_weight=cap
    )
    assert capped.sum() == pytest.approx(1.0, abs=1e-9)
    assert (capped >= -1e-12).all()
    assert (capped <= cap + 1e-6).all()
    assert sharpe_ratio(capped, mu, cov, rf) <= (
        sharpe_ratio(uncapped, mu, cov, rf) + 1e-9
    )

def test_maximum_sharpe_exact_one_over_n_cap_yields_equal_weights():
    tickers = ["A", "B", "C", "D", "E"]
    mu = pd.Series([0.08, 0.12, 0.18, 0.10, 0.15], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.005, 0.008, 0.004],
            [0.01, 0.06, 0.012, 0.007, 0.009],
            [0.005, 0.012, 0.09, 0.01, 0.015],
            [0.008, 0.007, 0.01, 0.05, 0.006],
            [0.004, 0.009, 0.015, 0.006, 0.07],
        ],
        index=tickers,
        columns=tickers,
    )

    w = maximum_sharpe_portfolio(mu, cov, risk_free_rate=0.02, max_weight=0.2)
    assert w.to_numpy() == pytest.approx(np.full(5, 0.2), abs=1e-9)


def test_maximum_sharpe_rejects_when_all_mu_at_or_below_rf():
    tickers = ["A", "B"]
    mu = pd.Series([0.02, 0.015], index=tickers)
    cov = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=tickers,
        columns=tickers,
    )

    with pytest.raises(ValueError, match="risk_free_rate"):
        maximum_sharpe_portfolio(mu, cov, risk_free_rate=0.02)


def test_maximum_sharpe_rejects_low_cap_and_mismatched_labels():
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.10, 0.12, 0.14], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.0],
            [0.01, 0.06, 0.01],
            [0.0, 0.01, 0.09],
        ],
        index=tickers,
        columns=tickers,
    )

    with pytest.raises(ValueError, match="max_weight"):
        maximum_sharpe_portfolio(mu, cov, risk_free_rate=0.02, max_weight=0.25)

    mismatched_mu = pd.Series([0.10, 0.12, 0.14], index=["A", "C", "B"])
    with pytest.raises(ValueError, match="labels"):
        maximum_sharpe_portfolio(mismatched_mu, cov, risk_free_rate=0.02)


def test_maximum_sharpe_input_guards_and_solver_failure(monkeypatch):
    tickers = ["A", "B"]
    mu = pd.Series([0.10, 0.14], index=tickers)
    cov = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=tickers,
        columns=tickers,
    )

    with pytest.raises(TypeError, match="Series"):
        maximum_sharpe_portfolio(
            [0.10, 0.14],  # type: ignore[arg-type]
            cov,
            risk_free_rate=0.02,
        )

    for bad_cap in (True, "0.5"):
        with pytest.raises(TypeError, match="max_weight"):
            maximum_sharpe_portfolio(
                mu,
                cov,
                risk_free_rate=0.02,
                max_weight=bad_cap,  # type: ignore[arg-type]
            )

    for bad_val in (float("nan"), 1.2):
        with pytest.raises(ValueError, match="max_weight"):
            maximum_sharpe_portfolio(
                mu, cov, risk_free_rate=0.02, max_weight=bad_val
            )

    with pytest.raises(ValueError, match="x0"):
        maximum_sharpe_portfolio(
            mu, cov, risk_free_rate=0.02, x0=[0.5, 0.3, 0.2]
        )

    class DummyResult:
        success = False
        message = "forced max-sharpe failure"
        x = np.array([0.5, 0.5])

    monkeypatch.setattr(
        "portfolio_engine.optimizer.minimize",
        lambda *args, **kwargs: DummyResult(),
    )
    with pytest.raises(RuntimeError, match="forced max-sharpe failure"):
        maximum_sharpe_portfolio(mu, cov, risk_free_rate=0.02)


def test_maximum_sharpe_robust_across_random_and_corner_starting_points():
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.08, 0.13, 0.16], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.005],
            [0.01, 0.07, 0.012],
            [0.005, 0.012, 0.10],
        ],
        index=tickers,
        columns=tickers,
    )
    rf = 0.02
    base_w = maximum_sharpe_portfolio(mu, cov, risk_free_rate=rf)
    base_sr = sharpe_ratio(base_w, mu, cov, rf)

    starts = [[1.0, 0.0, 0.0]]
    rng = np.random.default_rng(42)
    starts.extend(rng.dirichlet(np.ones(len(tickers)), size=5))

    for start in starts:
        alt_w = maximum_sharpe_portfolio(mu, cov, risk_free_rate=rf, x0=start)
        assert sharpe_ratio(alt_w, mu, cov, rf) == pytest.approx(
            base_sr, abs=1e-5
        )
        assert alt_w.to_numpy() == pytest.approx(base_w.to_numpy(), abs=1e-4)


def test_target_return_two_asset_analytic():
    tickers = ["A", "B"]
    mu = pd.Series([0.16, 0.06], index=tickers)
    cov = pd.DataFrame(
        [[0.09, 0.01], [0.01, 0.04]],
        index=tickers,
        columns=tickers,
    )
    target = 0.11

    w = minimum_variance_for_target_return(mu, cov, target_return=target)
    expected_w_a = (target - 0.06) / (0.16 - 0.06)
    expected_w = np.array([expected_w_a, 1.0 - expected_w_a])
    expected_vol = portfolio_volatility(expected_w, cov)

    assert w.to_numpy() == pytest.approx(expected_w, abs=1e-6)
    assert portfolio_volatility(w, cov) == pytest.approx(expected_vol, abs=1e-6)


def test_target_return_achieves_target_and_cross_checks_optimizers():
    tickers = ["AAPL", "MSFT", "GOOGL"]
    mu = pd.Series([0.15, 0.09, 0.13], index=tickers)
    cov = pd.DataFrame(
        [
            [0.05, 0.012, 0.008],
            [0.012, 0.04, 0.006],
            [0.008, 0.006, 0.06],
        ],
        index=tickers,
        columns=tickers,
    )
    target = 0.12

    w_target = minimum_variance_for_target_return(mu, cov, target_return=target)
    assert portfolio_return(w_target, mu) == pytest.approx(target, abs=1e-8)

    mv_w = minimum_variance_portfolio(cov, allow_short=False)
    mv_ret = portfolio_return(mv_w, mu)
    w_at_mv = minimum_variance_for_target_return(mu, cov, target_return=mv_ret)
    assert w_at_mv.to_numpy() == pytest.approx(mv_w.to_numpy(), abs=1e-5)

    rf = 0.02
    ms_w = maximum_sharpe_portfolio(mu, cov, risk_free_rate=rf)
    ms_ret = portfolio_return(ms_w, mu)
    ms_vol = portfolio_volatility(ms_w, cov)
    w_at_ms = minimum_variance_for_target_return(mu, cov, target_return=ms_ret)
    assert portfolio_volatility(w_at_ms, cov) == pytest.approx(ms_vol, abs=1e-5)


def test_target_return_monotonic_volatility_along_frontier():
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.08, 0.14, 0.22], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.005],
            [0.01, 0.07, 0.012],
            [0.005, 0.012, 0.11],
        ],
        index=tickers,
        columns=tickers,
    )
    mv_w = minimum_variance_portfolio(cov, allow_short=False)
    low_target = portfolio_return(mv_w, mu)
    high_target = max_feasible_return(mu.to_numpy(), max_weight=1.0) - 1e-4

    targets = np.linspace(low_target, high_target, 8)
    vols = [
        portfolio_volatility(
            minimum_variance_for_target_return(mu, cov, target_return=float(t)),
            cov,
        )
        for t in targets
    ]

    for prev_vol, curr_vol in zip(vols, vols[1:]):
        assert curr_vol >= prev_vol - 1e-7


def test_target_return_guards_and_cap_behavior():
    mu_small = np.array([0.1, 0.2, 0.3])
    assert max_feasible_return(mu_small, max_weight=0.5) == pytest.approx(
        0.25
    )
    assert min_feasible_return(mu_small, max_weight=0.5) == pytest.approx(
        0.15
    )

    tickers = ["A", "B", "C"]
    mu = pd.Series([0.08, 0.14, 0.22], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.005],
            [0.01, 0.07, 0.012],
            [0.005, 0.012, 0.11],
        ],
        index=tickers,
        columns=tickers,
    )

    capped_w = minimum_variance_for_target_return(
        mu, cov, target_return=0.14, max_weight=0.4
    )
    assert (capped_w <= 0.4 + 1e-7).all()

    for bad_type in (True, False, "0.14"):
        with pytest.raises(TypeError, match="target_return"):
            minimum_variance_for_target_return(
                mu,
                cov,
                target_return=bad_type,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="finite"):
        minimum_variance_for_target_return(
            mu, cov, target_return=float("nan")
        )

    with pytest.raises(ValueError, match="outside feasible range"):
        minimum_variance_for_target_return(mu, cov, target_return=0.30)

    with pytest.raises(ValueError, match="outside feasible range"):
        minimum_variance_for_target_return(mu, cov, target_return=0.01)

    with pytest.raises(ValueError, match="max_weight"):
        minimum_variance_for_target_return(
            mu, cov, target_return=0.14, max_weight=0.2
        )

    bad_mu = pd.Series([0.08, 0.14, 0.22], index=["A", "C", "B"])
    with pytest.raises(ValueError, match="labels"):
        minimum_variance_for_target_return(bad_mu, cov, target_return=0.14)


def test_target_return_endpoints_and_missed_target_raises_runtime_error(
    monkeypatch,
):
    tickers = ["A", "B", "C"]
    mu = pd.Series([0.10, 0.15, 0.25], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.005],
            [0.01, 0.06, 0.012],
            [0.005, 0.012, 0.10],
        ],
        index=tickers,
        columns=tickers,
    )

    min_t = min_feasible_return(mu.to_numpy(), max_weight=1.0)
    max_t = max_feasible_return(mu.to_numpy(), max_weight=1.0)

    w_min = minimum_variance_for_target_return(mu, cov, target_return=min_t)
    w_max = minimum_variance_for_target_return(mu, cov, target_return=max_t)

    assert portfolio_return(w_min, mu) == pytest.approx(min_t, abs=1e-8)
    assert portfolio_return(w_max, mu) == pytest.approx(max_t, abs=1e-8)

    class OffTargetResult:
        success = True
        message = "converged"
        x = np.array([1.0, 0.0, 0.0])  # return 0.10 != 0.18

    monkeypatch.setattr(
        "portfolio_engine.optimizer.minimize",
        lambda *args, **kwargs: OffTargetResult(),
    )
    with pytest.raises(RuntimeError, match="target_return"):
        minimum_variance_for_target_return(mu, cov, target_return=0.18)

def test_minimum_variance_respects_max_weight_cap():
    tickers = ["A", "B", "C", "D"]
    cov = pd.DataFrame(
        [
            [0.03, 0.008, 0.005, 0.004],
            [0.008, 0.07, 0.012, 0.009],
            [0.005, 0.012, 0.09, 0.010],
            [0.004, 0.009, 0.010, 0.08],
        ],
        index=tickers,
        columns=tickers,
    )
    cap = 0.4

    uncapped = minimum_variance_portfolio(cov, allow_short=False, max_weight=1.0)
    assert uncapped.max() > cap

    capped = minimum_variance_portfolio(cov, allow_short=False, max_weight=cap)
    assert capped.sum() == pytest.approx(1.0, abs=1e-9)
    assert (capped >= -1e-12).all()
    assert (capped <= cap + 1e-6).all()
    assert portfolio_variance(capped, cov) >= (
        portfolio_variance(uncapped, cov) - 1e-12
    )


def test_minimum_variance_exact_one_over_n_cap_yields_equal_weights():
    tickers = ["A", "B", "C", "D", "E"]
    cov = pd.DataFrame(
        [
            [0.04, 0.01, 0.005, 0.008, 0.004],
            [0.01, 0.06, 0.012, 0.007, 0.009],
            [0.005, 0.012, 0.09, 0.01, 0.015],
            [0.008, 0.007, 0.01, 0.05, 0.006],
            [0.004, 0.009, 0.015, 0.006, 0.07],
        ],
        index=tickers,
        columns=tickers,
    )

    w = minimum_variance_portfolio(cov, allow_short=False, max_weight=0.2)
    assert w.to_numpy() == pytest.approx(np.full(5, 0.2), abs=1e-9)


def test_minimum_variance_rejects_allow_short_with_non_default_max_weight():
    cov = pd.DataFrame(
        [[0.04, 0.01], [0.01, 0.09]],
        index=["A", "B"],
        columns=["A", "B"],
    )

    with pytest.raises(ValueError, match="max_weight"):
        minimum_variance_portfolio(cov, allow_short=True, max_weight=0.6)