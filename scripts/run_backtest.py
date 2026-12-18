"""Run the walk-forward backtest for every configured lookback and save the results.

Writes, for each lookback N in Config.lookbacks:
    results/lbN_daily_returns.csv, lbN_summary.csv, lbN_weights_history.csv
and, for the primary lookback only:
    results/lbN_bootstrap.csv, lbN_bootstrap_sensitivity.csv
plus results/common_window_summary.csv comparing all lookbacks on shared dates.
"""

import pandas as pd

from portfolio_engine.backtest import STRATEGY_NAMES, run_walk_forward_backtest
from portfolio_engine.config import Config
from portfolio_engine.data import load_prices
from portfolio_engine.reporting import (
    bootstrap_block_size_sensitivity,
    bootstrap_sharpe_diff_table,
    common_window_summary,
)
from portfolio_engine.results_io import common_window_csv_path, result_csv_path
from portfolio_engine.returns import simple_returns
from portfolio_engine.risk_free import load_risk_free_series

SUMMARY_COLUMNS = [
    "cagr",
    "annualized_volatility",
    "sharpe_ratio",
    "max_drawdown",
    "avg_turnover",
    "fallback_count",
]


def _print_lookback_report(lookback: int, wf: dict[str, object]) -> None:
    hist = wf["weights_history"]
    reb_dates = sorted(hist["rebalance_date"].unique())
    weight_cols = [c for c in hist.columns if c.startswith("weight_")]
    avg_weights = hist.groupby("strategy")[weight_cols].mean().reindex(STRATEGY_NAMES)

    print(f"\n==================== LOOKBACK = {lookback} ====================")
    print(
        f"Rebalances: {len(reb_dates)} | First: {pd.Timestamp(reb_dates[0]).date()} "
        f"| Last: {pd.Timestamp(reb_dates[-1]).date()}"
    )
    print("\n--- Summary Table ---")
    print(wf["summary"][SUMMARY_COLUMNS].to_string())
    print("\n--- Average Weights per Strategy ---")
    print(avg_weights.to_string())


def main() -> None:
    cfg = Config()
    prices = load_prices(cfg.data_dir / "prices.csv")
    returns = simple_returns(prices)
    rf_series = load_risk_free_series(
        cfg.data_dir / "rf_dgs3mo.csv",
        expected_column="DGS3MO",
    )

    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    daily_by_lookback: dict[int, pd.DataFrame] = {}
    for lookback in cfg.lookbacks:
        wf = run_walk_forward_backtest(
            returns=returns,
            lookback=lookback,
            risk_free_rate=rf_series,
            trading_days=cfg.trading_days,
        )
        daily_by_lookback[lookback] = wf["daily_returns"]
        _print_lookback_report(lookback, wf)

        wf["daily_returns"].to_csv(result_csv_path(cfg.results_dir, "daily_returns", lookback))
        wf["summary"].to_csv(result_csv_path(cfg.results_dir, "summary", lookback))
        wf["weights_history"].to_csv(
            result_csv_path(cfg.results_dir, "weights_history", lookback), index=False
        )

    common = common_window_summary(daily_by_lookback, rf_series, cfg.trading_days)
    common_start = max(df.index.min() for df in daily_by_lookback.values())
    print(f"\n==================== COMMON WINDOW (from {common_start.date()}) ====================")
    print(
        common[["cagr", "annualized_volatility", "sharpe_ratio", "max_drawdown"]].to_string()
    )
    common.to_csv(common_window_csv_path(cfg.results_dir))

    primary = cfg.primary_lookback
    primary_daily = daily_by_lookback[primary]
    boot_kwargs = dict(
        trading_days=cfg.trading_days,
        n_boot=cfg.bootstrap_replicates,
        seed=cfg.bootstrap_seed,
    )

    boot = bootstrap_sharpe_diff_table(
        primary_daily, rf_series, block_size=cfg.bootstrap_block_size, **boot_kwargs
    )
    print(
        f"\n--- Paired block bootstrap, Sharpe minus equal_weight "
        f"(lookback={primary}, block={cfg.bootstrap_block_size}d, "
        f"n_boot={cfg.bootstrap_replicates}, seed={cfg.bootstrap_seed}; 90% interval) ---"
    )
    print(boot.to_string())
    boot.to_csv(result_csv_path(cfg.results_dir, "bootstrap", primary))

    sensitivity = bootstrap_block_size_sensitivity(
        primary_daily, rf_series, cfg.bootstrap_block_sizes, **boot_kwargs
    )
    print(f"\n--- Block-size sensitivity (lookback={primary}) ---")
    print(sensitivity.to_string())
    sensitivity.to_csv(result_csv_path(cfg.results_dir, "bootstrap_sensitivity", primary))

    print(f"\nSaved results to {cfg.results_dir.resolve()}")


if __name__ == "__main__":
    main()
