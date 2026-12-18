from pathlib import Path

import pandas as pd

from portfolio_engine.config import Config, result_csv_path
from portfolio_engine.plotting import plot_wealth_curves


def main() -> Path:
    cfg = Config()
    results_dir = Path(
        getattr(cfg, "results_dir", Path(__file__).resolve().parents[1] / "results")
    )
    daily_returns_path = result_csv_path(results_dir, "daily_returns", 504)
    daily_returns = pd.read_csv(daily_returns_path, index_col=0, parse_dates=True)

    plot_wealth_curves(
        daily_returns,
        results_dir / "wealth_curves_lb504_linear.png",
        log_scale=False,
    )
    return plot_wealth_curves(
        daily_returns,
        results_dir / "wealth_curves_lb504_log.png",
        log_scale=True,
    )


if __name__ == "__main__":
    main()
