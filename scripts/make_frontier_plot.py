"""Generate efficient frontier DataFrames and plot from Config."""

import numpy as np
import pandas as pd

from portfolio_engine.config import Config
from portfolio_engine.data import load_prices
from portfolio_engine.estimators import (
    annualized_covariance,
    annualized_mean_returns,
)
from portfolio_engine.frontier import build_efficient_frontier
from portfolio_engine.optimizer import (
    maximum_sharpe_portfolio,
    minimum_variance_portfolio,
)
from portfolio_engine.plotting import plot_efficient_frontier
from portfolio_engine.portfolio import sharpe_ratio, validate_weights
from portfolio_engine.returns import simple_returns

CAP = 0.4
N_FRONTIER_POINTS = 60


def main() -> None:
    cfg = Config()
    prices = load_prices(cfg.data_dir / "prices.csv")
    returns = simple_returns(prices)
    mu = annualized_mean_returns(returns, trading_days=cfg.trading_days)
    cov = annualized_covariance(returns, trading_days=cfg.trading_days)
    risk_free_rate = cfg.risk_free_rate
    results_dir = cfg.results_dir

    capped_label = f"Capped ({CAP})"

    uncapped_df = build_efficient_frontier(
        mu=mu,
        cov=cov,
        risk_free_rate=risk_free_rate,
        max_weight=1.0,
        n_points=N_FRONTIER_POINTS,
    )
    capped_df = build_efficient_frontier(
        mu=mu,
        cov=cov,
        risk_free_rate=risk_free_rate,
        max_weight=CAP,
        n_points=N_FRONTIER_POINTS,
    )

    tickers = list(cov.columns)
    eq_w = validate_weights(
        pd.Series(np.full(len(tickers), 1.0 / len(tickers)), index=tickers),
        tickers,
    )
    mv_uncap_w = minimum_variance_portfolio(
        cov, allow_short=False, max_weight=1.0
    )
    mv_cap_w = minimum_variance_portfolio(
        cov, allow_short=False, max_weight=CAP
    )
    ms_uncap_w = maximum_sharpe_portfolio(
        mu,
        cov,
        risk_free_rate=risk_free_rate,
        allow_short=False,
        max_weight=1.0,
    )
    ms_cap_w = maximum_sharpe_portfolio(
        mu,
        cov,
        risk_free_rate=risk_free_rate,
        allow_short=False,
        max_weight=CAP,
    )

    ms_uncap_sr = sharpe_ratio(ms_uncap_w, mu, cov, risk_free_rate)
    ms_cap_sr = sharpe_ratio(ms_cap_w, mu, cov, risk_free_rate)

    print("=== Uncapped Frontier (max_weight=1.0) - First Row ===")
    print(uncapped_df.iloc[0].to_string())
    print(f"\n=== {capped_label} Frontier - First Row ===")
    print(capped_df.iloc[0].to_string())
    print(f"\n=== {capped_label} Frontier - Last Row ===")
    print(capped_df.iloc[-1].to_string())
    print("\n=== Best Grid Sharpe vs. Max-Sharpe Optimizer ===")
    print(
        f"Uncapped: best_grid={uncapped_df['sharpe_ratio'].max():.6f} "
        f"vs opt={ms_uncap_sr:.6f}"
    )
    print(
        f"{capped_label}: best_grid={capped_df['sharpe_ratio'].max():.6f} "
        f"vs opt={ms_cap_sr:.6f}"
    )

    frontiers = {
        "Uncapped": uncapped_df,
        capped_label: capped_df,
    }
    portfolios = {
        "Equal Weight": eq_w,
        "Min Variance (Uncapped)": mv_uncap_w,
        f"Min Variance ({capped_label})": mv_cap_w,
        "Max Sharpe (Uncapped)": ms_uncap_w,
        f"Max Sharpe ({capped_label})": ms_cap_w,
    }

    output_path = results_dir / "efficient_frontier.png"
    plot_efficient_frontier(
        frontiers=frontiers,
        portfolios=portfolios,
        mu=mu,
        cov=cov,
        output_path=output_path,
        show_assets=True,
    )
    print(f"\nSaved plot to {output_path.resolve()}")


if __name__ == "__main__":
    main()