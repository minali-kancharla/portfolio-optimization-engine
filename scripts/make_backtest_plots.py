"""Draw wealth, drawdown and weight figures from saved backtest results.

Reads results/lbN_*.csv (written by scripts/run_backtest.py) and writes, for each
lookback N in Config.lookbacks:
    results/lbN_wealth_linear.png, lbN_wealth_log.png,
    results/lbN_drawdowns.png, lbN_weights.png
"""

from pathlib import Path

from portfolio_engine.config import Config
from portfolio_engine.plotting import (
    plot_drawdowns,
    plot_wealth_curves,
    plot_weights_history,
)
from portfolio_engine.results_io import (
    load_daily_returns,
    load_weights_history,
    result_figure_path,
)


def main() -> list[Path]:
    cfg = Config()
    written: list[Path] = []

    for lookback in cfg.lookbacks:
        daily = load_daily_returns(cfg.results_dir, lookback)
        weights = load_weights_history(cfg.results_dir, lookback)
        label = f"{lookback}-day lookback"

        def path(kind: str) -> Path:
            return result_figure_path(cfg.results_dir, kind, lookback)

        written += [
            plot_wealth_curves(
                daily,
                path("wealth_linear"),
                title=f"Walk-forward wealth, {label}",
            ),
            plot_wealth_curves(
                daily,
                path("wealth_log"),
                log_scale=True,
                title=f"Walk-forward wealth (log), {label}",
            ),
            plot_drawdowns(
                daily,
                path("drawdowns"),
                title=f"Drawdown from peak, {label}",
            ),
            plot_weights_history(
                weights,
                path("weights"),
                title=f"Target weights at each rebalance, {label}",
            ),
        ]

    for p in written:
        print(f"Saved {p}")
    return written


if __name__ == "__main__":
    main()
