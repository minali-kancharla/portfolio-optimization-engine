from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.constraints import max_feasible_return
from portfolio_engine.frontier import build_efficient_frontier
from portfolio_engine.optimizer import (
    maximum_sharpe_portfolio,
    minimum_variance_for_target_return,
    minimum_variance_portfolio,
)
from portfolio_engine.plotting import plot_efficient_frontier
from portfolio_engine.portfolio import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)


def _sample_inputs() -> tuple[pd.Series, pd.DataFrame]:
    tickers = ["AAPL", "MSFT", "NVDA"]
    mu = pd.Series([0.14, 0.11, 0.22], index=tickers)
    cov = pd.DataFrame(
        [
            [0.05, 0.012, 0.015],
            [0.012, 0.04, 0.010],
            [0.015, 0.010, 0.12],
        ],
        index=tickers,
        columns=tickers,
    )
    return mu, cov


def test_frontier_row_count_and_exact_columns():
    mu, cov = _sample_inputs()
    n_points = 10
    df = build_efficient_frontier(
        mu, cov, risk_free_rate=0.02, n_points=n_points
    )

    assert len(df) == n_points
    expected_cols = [
        "target_return",
        "return",
        "volatility",
        "sharpe_ratio",
        "weight_AAPL",
        "weight_MSFT",
        "weight_NVDA",
    ]
    assert list(df.columns) == expected_cols


def test_frontier_weights_sum_to_one_and_return_matches_target():
    mu, cov = _sample_inputs()
    df = build_efficient_frontier(mu, cov, risk_free_rate=0.02, n_points=12)

    weight_cols = [c for c in df.columns if c.startswith("weight_")]
    row_sums = df[weight_cols].sum(axis=1).to_numpy()
    assert row_sums == pytest.approx(np.ones(len(df)), abs=1e-8)

    returns_arr = df["return"].to_numpy()
    targets_arr = df["target_return"].to_numpy()
    assert returns_arr == pytest.approx(targets_arr, abs=1e-8)


def test_frontier_first_row_matches_min_variance_and_last_matches_max():
    mu, cov = _sample_inputs()
    df = build_efficient_frontier(mu, cov, risk_free_rate=0.02, n_points=15)

    mv_w = minimum_variance_portfolio(cov, allow_short=False, max_weight=1.0)
    mv_vol = portfolio_volatility(mv_w, cov)

    assert df["volatility"].iloc[0] == pytest.approx(mv_vol, abs=1e-7)
    first_weights = (
        df[["weight_AAPL", "weight_MSFT", "weight_NVDA"]].iloc[0].to_numpy()
    )
    assert first_weights == pytest.approx(mv_w.to_numpy(), abs=1e-6)

    expected_max = max_feasible_return(mu.to_numpy(), max_weight=1.0)
    assert df["return"].iloc[-1] == pytest.approx(expected_max, abs=1e-7)


def test_frontier_strictly_increasing_returns_and_non_decreasing_vol():
    mu, cov = _sample_inputs()
    df = build_efficient_frontier(mu, cov, risk_free_rate=0.02, n_points=15)

    returns_arr = df["return"].to_numpy()
    for prev_r, curr_r in zip(returns_arr, returns_arr[1:]):
        assert curr_r > prev_r + 1e-9

    vols = df["volatility"].to_numpy()
    for prev_v, curr_v in zip(vols, vols[1:]):
        assert curr_v >= prev_v - 1e-7


def test_frontier_no_dominated_rows_above_min_variance_return():
    mu, cov = _sample_inputs()
    mv_w = minimum_variance_portfolio(cov, allow_short=False, max_weight=1.0)
    mv_ret = portfolio_return(mv_w, mu)

    df = build_efficient_frontier(mu, cov, risk_free_rate=0.02, n_points=12)
    assert (df["return"].to_numpy() >= mv_ret - 1e-8).all()


def test_frontier_capped_respects_bound_and_matches_exact_uncapped_vol():
    mu, cov = _sample_inputs()
    cap = 0.4
    uncapped_df = build_efficient_frontier(
        mu, cov, risk_free_rate=0.02, max_weight=1.0, n_points=20
    )
    capped_df = build_efficient_frontier(
        mu, cov, risk_free_rate=0.02, max_weight=cap, n_points=20
    )

    weight_cols = [c for c in capped_df.columns if c.startswith("weight_")]
    assert uncapped_df[weight_cols].to_numpy().max() > cap
    assert (capped_df[weight_cols].to_numpy() <= cap + 1e-6).all()

    capped_mv = minimum_variance_portfolio(cov, max_weight=cap)
    assert capped_df["volatility"].iloc[0] == pytest.approx(
        portfolio_volatility(capped_mv, cov), abs=1e-7
    )

    for _, row in capped_df.iterrows():
        best_uncapped = minimum_variance_for_target_return(
            mu, cov, target_return=float(row["return"]), max_weight=1.0
        )
        uncapped_vol = portfolio_volatility(best_uncapped, cov)
        assert float(row["volatility"]) >= uncapped_vol - 1e-7


def test_frontier_best_sharpe_close_to_max_sharpe_on_fine_grid():
    mu, cov = _sample_inputs()
    rf = 0.02
    df = build_efficient_frontier(mu, cov, risk_free_rate=rf, n_points=200)

    ms_w = maximum_sharpe_portfolio(mu, cov, risk_free_rate=rf)
    ms_sr = sharpe_ratio(ms_w, mu, cov, rf)
    best_sr = float(df["sharpe_ratio"].max())

    assert best_sr <= ms_sr + 1e-9
    assert best_sr == pytest.approx(ms_sr, abs=1e-3)


def test_frontier_guards_and_degenerate_case():
    mu, cov = _sample_inputs()

    for bad_n in (1, 0, -3):
        with pytest.raises(ValueError, match="n_points"):
            build_efficient_frontier(mu, cov, n_points=bad_n)

    for bad_type in (True, 2.5, "10"):
        with pytest.raises(TypeError, match="n_points"):
            build_efficient_frontier(
                mu,
                cov,
                n_points=bad_type,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="max_weight"):
        build_efficient_frontier(mu, cov, max_weight=0.2)

    bad_labels_mu = pd.Series(
        [0.14, 0.11, 0.22], index=["MSFT", "AAPL", "NVDA"]
    )
    with pytest.raises(ValueError, match="labels"):
        build_efficient_frontier(bad_labels_mu, cov)

    with pytest.raises(TypeError, match="Series"):
        build_efficient_frontier(
            [0.14, 0.11, 0.22], cov  # type: ignore[arg-type]
        )

    equal_mu = pd.Series([0.12, 0.12, 0.12], index=mu.index)
    with pytest.raises(ValueError, match="degenerate"):
        build_efficient_frontier(equal_mu, cov, n_points=5)


def test_capped_max_sharpe_lies_on_capped_frontier():
    tickers = ["A", "B", "C", "D"]
    mu = pd.Series([0.07, 0.11, 0.28, 0.14], index=tickers)
    cov = pd.DataFrame(
        [
            [0.04, 0.010, 0.006, 0.008],
            [0.010, 0.06, 0.010, 0.009],
            [0.006, 0.010, 0.05, 0.007],
            [0.008, 0.009, 0.007, 0.07],
        ],
        index=tickers,
        columns=tickers,
    )
    rf = 0.02
    cap = 0.4

    ms = maximum_sharpe_portfolio(mu, cov, risk_free_rate=rf, max_weight=cap)
    on_frontier = minimum_variance_for_target_return(
        mu,
        cov,
        target_return=portfolio_return(ms, mu),
        max_weight=cap,
    )
    assert portfolio_volatility(on_frontier, cov) == pytest.approx(
        portfolio_volatility(ms, cov), abs=1e-6
    )


def test_plot_efficient_frontier_smoke(tmp_path: Path):
    mu, cov = _sample_inputs()
    uncapped_df = build_efficient_frontier(
        mu, cov, risk_free_rate=0.02, max_weight=1.0, n_points=8
    )
    capped_df = build_efficient_frontier(
        mu, cov, risk_free_rate=0.02, max_weight=0.5, n_points=8
    )
    tickers = list(cov.columns)
    portfolios = {
        "Equal Weight": pd.Series(
            np.full(len(tickers), 1.0 / len(tickers)), index=tickers
        ),
        "Min Variance": minimum_variance_portfolio(cov, max_weight=1.0),
        "Max Sharpe": maximum_sharpe_portfolio(
            mu, cov, risk_free_rate=0.02, max_weight=1.0
        ),
    }
    out_file = tmp_path / "frontier.png"

    saved = plot_efficient_frontier(
        frontiers={"Uncapped": uncapped_df, "Capped (0.5)": capped_df},
        portfolios=portfolios,
        mu=mu,
        cov=cov,
        output_path=out_file,
        show_assets=True,
    )

    assert saved.exists()
    assert saved.stat().st_size > 0


def test_plot_efficient_frontier_rejects_missing_columns_and_excess_items(
    tmp_path: Path,
):
    mu, cov = _sample_inputs()
    valid_df = build_efficient_frontier(
        mu, cov, risk_free_rate=0.02, max_weight=1.0, n_points=4
    )
    tickers = list(cov.columns)
    sample_w = pd.Series(
        np.full(len(tickers), 1.0 / len(tickers)), index=tickers
    )

    bad_df = valid_df.drop(columns=["volatility"])
    with pytest.raises(ValueError, match="volatility"):
        plot_efficient_frontier(
            frontiers={"Bad": bad_df},
            portfolios={"Eq": sample_w},
            mu=mu,
            cov=cov,
            output_path=tmp_path / "bad.png",
        )

    many_frontiers = {f"F{i}": valid_df for i in range(5)}
    with pytest.raises(ValueError, match="frontiers"):
        plot_efficient_frontier(
            frontiers=many_frontiers,
            portfolios={"Eq": sample_w},
            mu=mu,
            cov=cov,
            output_path=tmp_path / "many_f.png",
        )

    many_portfolios = {f"P{i}": sample_w for i in range(6)}
    with pytest.raises(ValueError, match="portfolios"):
        plot_efficient_frontier(
            frontiers={"Uncapped": valid_df},
            portfolios=many_portfolios,
            mu=mu,
            cov=cov,
            output_path=tmp_path / "many_p.png",
        )