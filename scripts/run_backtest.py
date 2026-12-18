from pathlib import Path
"""Run walk-forward backtests across lookbacks, common window, bootstrap, and export."""

import numpy as np
import pandas as pd

from portfolio_engine.backtest import STRATEGY_NAMES, run_walk_forward_backtest
from portfolio_engine.config import Config, result_csv_path
from portfolio_engine.data import load_prices
from portfolio_engine.metrics import summarize_period_returns
from portfolio_engine.returns import simple_returns
from portfolio_engine.risk_free import load_risk_free_series, risk_free_for_dates

LOOKBACKS = (252, 504, 756)
PRIMARY_LOOKBACK = 504
BLOCK_SIZE = 21
N_BOOTSTRAP = 2000


def _annualized_sharpe(
    daily_ret: np.ndarray,
    rf_daily: np.ndarray,
    trading_days: int,
) -> float:
    if daily_ret.size < 2:
        return float("nan")
    excess = daily_ret - rf_daily
    sd = float(np.std(excess, ddof=1))
    if sd <= 0.0:
        return float("nan")
    return float((np.mean(excess) / sd) * np.sqrt(trading_days))


def block_bootstrap_sharpe_diff_vs_equal_weight(
    daily_returns: pd.DataFrame,
    rf_series: pd.Series,
    trading_days: int,
    block_size: int = BLOCK_SIZE,
    n_boot: int = N_BOOTSTRAP,
    seed: int = 42,
) -> pd.DataFrame:
    """Block-bootstrap 5th-95th percentile CI of Sharpe(strategy) - Sharpe(equal_weight)."""
    rng = np.random.default_rng(seed)
    n = len(daily_returns)
    n_blocks = max(1, int(np.ceil(n / block_size)))
    starts = np.arange(max(1, n - block_size + 1))

    rf_daily = (
        risk_free_for_dates(rf_series, daily_returns.index).to_numpy(dtype=float)
        / trading_days
    )
    eq_arr = daily_returns["equal_weight"].to_numpy(dtype=float)
    rows: list[dict[str, float | str]] = []

    for strat in STRATEGY_NAMES:
        s_arr = daily_returns[strat].to_numpy(dtype=float)
        obs_diff = _annualized_sharpe(s_arr, rf_daily, trading_days) - (
            _annualized_sharpe(eq_arr, rf_daily, trading_days)
        )
        diffs = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx_list = []
            for _ in range(n_blocks):
                st = int(rng.choice(starts))
                idx_list.extend(range(st, min(st + block_size, n)))
            sel = np.asarray(idx_list[:n], dtype=int)
            diffs[b] = _annualized_sharpe(
                s_arr[sel], rf_daily[sel], trading_days
            ) - _annualized_sharpe(eq_arr[sel], rf_daily[sel], trading_days)

        rows.append(
            {
                "strategy": strat,
                "sharpe_diff_obs": obs_diff,
                "ci_5th": float(np.nanpercentile(diffs, 5)),
                "ci_95th": float(np.nanpercentile(diffs, 95)),
            }
        )

    return pd.DataFrame(rows).set_index("strategy")


def main() -> None:
    cfg = Config()
    prices = load_prices(cfg.data_dir / "prices.csv")
    returns = simple_returns(prices)
    rf_series = load_risk_free_series(
        cfg.data_dir / "rf_dgs3mo.csv",
        expected_column="DGS3MO",
    )

    results_dir = cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_cols = [
        "cagr",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "avg_turnover",
        "fallback_count",
    ]

    wf_by_lookback: dict[int, dict[str, object]] = {}

    for lb in LOOKBACKS:
        wf = run_walk_forward_backtest(
            returns=returns,
            lookback=lb,
            risk_free_rate=rf_series,
            trading_days=cfg.trading_days,
        )
        wf_by_lookback[lb] = wf

        hist = wf["weights_history"]
        reb_dates = sorted(hist["rebalance_date"].unique())
        w_cols = [c for c in hist.columns if c.startswith("weight_")]
        avg_w = hist.groupby("strategy")[w_cols].mean().reindex(STRATEGY_NAMES)
        fb_by_strat = (
            hist.groupby("strategy")["fallback_used"]
            .sum()
            .reindex(STRATEGY_NAMES)
        )

        print(f"\n==================== LOOKBACK = {lb} ====================")
        print(
            f"Rebalances: {len(reb_dates)} | First: {reb_dates[0]} | Last: {reb_dates[-1]}"
        )
        print("\n--- Summary Table ---")
        print(wf["summary"][summary_cols].to_string())
        print("\n--- Fallback Count per Strategy ---")
        print(fb_by_strat.to_string())
        print("\n--- Average Weights per Strategy ---")
        print(avg_w.to_string())

        if lb == PRIMARY_LOOKBACK:
            wf["summary"].to_csv(results_dir / "summary.csv")
            hist.to_csv(results_dir / "weights_history.csv", index=False)
            wf["daily_returns"].to_csv(results_dir / "daily_returns.csv")

    common_start = wf_by_lookback[max(LOOKBACKS)]["daily_returns"].index.min()
    print(f"\n==================== COMMON WINDOW (from {common_start.date()}) ====================")
    common_rows: list[dict[str, object]] = []
    for lb in LOOKBACKS:
        daily_df = wf_by_lookback[lb]["daily_returns"]
        sub_idx = daily_df.loc[common_start:].index
        rf_sub = risk_free_for_dates(rf_series, sub_idx)
        for strat in STRATEGY_NAMES:
            sub = daily_df.loc[common_start:, strat]
            m = summarize_period_returns(
                sub,
                risk_free_rate=rf_sub,
                trading_days=cfg.trading_days,
            )
            common_rows.append({"lookback": lb, "strategy": strat, **m})

    common_df = pd.DataFrame(common_rows).set_index(["lookback", "strategy"])
    print(
        common_df[
            ["cagr", "annualized_volatility", "sharpe_ratio", "max_drawdown"]
        ].to_string()
    )

    ci_504 = block_bootstrap_sharpe_diff_vs_equal_weight(
        daily_returns=wf_by_lookback[PRIMARY_LOOKBACK]["daily_returns"],
        rf_series=rf_series,
        trading_days=cfg.trading_days,
    )
    print(
        f"\n--- Block Bootstrap Sharpe Diff vs equal_weight (lookback={PRIMARY_LOOKBACK}, block={BLOCK_SIZE}d) ---"
    )
    print(ci_504.to_string())
    print(f"\nSaved lookback={PRIMARY_LOOKBACK} CSVs to {results_dir.resolve()}")


if __name__ == "__main__":
    main()


# Save lookback=504 CSV artifacts via shared helper
from portfolio_engine.config import Config as _Config
from portfolio_engine.data import load_prices as _load_prices
from portfolio_engine.returns import simple_returns as _simple_returns
from portfolio_engine.risk_free import load_risk_free_series as _load_rf
from portfolio_engine.backtest import run_walk_forward_backtest as _run_wf

_cfg = _Config()
_prices = _load_prices(_cfg.data_dir / "prices.csv")
_returns = _simple_returns(_prices)
_rf = _load_rf(_cfg.data_dir / "rf_dgs3mo.csv", expected_column="DGS3MO")
_wf504 = _run_wf(_returns, lookback=504, risk_free_rate=_rf, trading_days=_cfg.trading_days)
_res_dir = Path(getattr(_cfg, "results_dir", Path(__file__).resolve().parents[1] / "results"))
_res_dir.mkdir(parents=True, exist_ok=True)
_wf504["daily_returns"].to_csv(result_csv_path(_res_dir, "daily_returns", 504))
_wf504["summary"].to_csv(result_csv_path(_res_dir, "summary", 504))
if "weights" in _wf504 and _wf504["weights"] is not None:
    _wf504["weights"].to_csv(result_csv_path(_res_dir, "weights_history", 504))
