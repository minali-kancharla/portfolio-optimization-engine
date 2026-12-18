"""Build notebooks/results.ipynb (unexecuted). Execute it afterwards with:

    jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb

The notebook only reads files written by scripts/run_backtest.py and
scripts/make_backtest_plots.py. It contains no strategy logic and no typed-in
results: every number it shows is read from results/ when it runs.
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "results.ipynb"

INTRO = """\
# Portfolio optimization: walk-forward results

This notebook displays the saved output of the walk-forward backtest. It does not
recompute anything. To regenerate the inputs, run from the project root:

```bash
python scripts/download_data.py
python scripts/download_risk_free.py
python scripts/run_backtest.py
python scripts/make_backtest_plots.py
```

**Setup.** Five large-cap US stocks (AAPL, MSFT, NVDA, AMZN, GOOGL), monthly
rebalancing, weights estimated from a trailing window and held from the next
trading day, buy-and-hold drift inside each month. The risk-free rate is the
latest FRED DGS3MO observation strictly before each date. Returns are before
transaction costs; the turnover column shows how much trading each strategy needs.
"""

SETUP = """\
import pandas as pd
from IPython.display import Image, display

from portfolio_engine.config import Config
from portfolio_engine.results_io import (
    common_window_csv_path,
    load_summary,
    result_csv_path,
    result_figure_path,
)

cfg = Config()
RESULTS = cfg.results_dir
primary = cfg.primary_lookback
pd.set_option("display.float_format", lambda x: f"{x:.3f}")
pd.set_option("display.width", 160)
print("Lookbacks:", cfg.lookbacks, "| primary:", cfg.primary_lookback)
"""

SUMMARY_MD = """\
## 1. Out-of-sample performance by lookback

Each lookback produces a different out-of-sample window (a longer lookback needs
more history before the first trade), so rows from different lookbacks are
**not** directly comparable. Section 2 puts them on shared dates.
"""

SUMMARY_CODE = """\
summary = pd.concat(
    {lb: load_summary(RESULTS, lb) for lb in cfg.lookbacks}, names=["lookback"]
)
summary[
    ["cagr", "annualized_volatility", "sharpe_ratio", "max_drawdown", "avg_turnover", "fallback_count"]
]
"""

COMMON_MD = """\
## 2. All lookbacks on the same dates

Same strategies, restricted to the dates every lookback covers. Equal weight is
identical in every block, which is a useful consistency check.
"""

COMMON_CODE = """\
common = pd.read_csv(common_window_csv_path(RESULTS), index_col=[0, 1])
display(common[["cagr", "annualized_volatility", "sharpe_ratio", "max_drawdown"]])

sharpe = common["sharpe_ratio"].unstack("strategy")
print("Sharpe ratio by lookback (rows) and strategy (columns):")
display(sharpe)
print("Rank within each lookback (1 = highest Sharpe):")
display(sharpe.rank(axis=1, ascending=False).astype(int))
"""

FIGURES_MD = """\
## 3. Wealth, drawdowns and weights

Growth of $1 (linear and log axes), drawdown from the running peak, and the target
weights chosen at each rebalance, for the primary lookback. Figures for the other
lookbacks are written to `results/` by `scripts/make_backtest_plots.py`.
"""

FIGURES_CODE = """\
for kind in ("wealth_linear", "wealth_log", "drawdowns", "weights"):
    display(Image(filename=str(result_figure_path(RESULTS, kind, primary))))
"""

BOOT_MD = """\
## 4. Is any difference from equal weight distinguishable from noise?

Paired block bootstrap (dates resampled in blocks, identical dates for the strategy
and equal weight) of the Sharpe ratio difference, strategy minus equal weight,
for the primary lookback. Intervals are 5th to 95th percentile (a 90% interval).
"""

BOOT_CODE = """\
boot = pd.read_csv(result_csv_path(RESULTS, "bootstrap", primary), index_col=0)
display(boot)

for strategy, row in boot.drop(index="equal_weight", errors="ignore").iterrows():
    excludes_zero = row["ci_5th"] > 0 or row["ci_95th"] < 0
    verdict = "interval EXCLUDES zero" if excludes_zero else "interval contains zero"
    print(f"{strategy:22s} diff {row['sharpe_diff_obs']:+.2f}, "
          f"90% interval [{row['ci_5th']:+.2f}, {row['ci_95th']:+.2f}] -> {verdict}")
"""

SENS_MD = """\
### Sensitivity to the block length

If the conclusions changed with the block length, the bootstrap would not be trustworthy.
"""

SENS_CODE = """\
sens = pd.read_csv(
    result_csv_path(RESULTS, "bootstrap_sensitivity", primary), index_col=[0, 1]
)
sens
"""

LIMITS_MD = """\
## 5. What these results do and do not show

* **Hindsight-selected universe.** The five stocks were chosen knowing they did well,
  so every strategy benefits from survivorship; absolute returns overstate what a
  forward-looking investor could expect.
* **Short out-of-sample window.** Two to four years of data give a Sharpe ratio a
  standard error of roughly 0.7, larger than most differences between strategies.
* **Results depend on the lookback and the end date.** The strategy ranking changes
  across lookbacks (section 2), and the sample ends during a drawdown for every
  strategy (section 3).
* **Estimation error.** Sample means are noisy; the maximum-Sharpe optimizer
  concentrates in whatever recently did best (see the weights figure), which is why a
  weight cap is included as a comparison.
* **Highly correlated assets.** All five are large US technology-related stocks, so the
  minimum-variance portfolio can reduce volatility only modestly.
* **No transaction costs in the reported returns.** The turnover column gives the scale.
"""


def build_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(INTRO),
        new_code_cell(SETUP),
        new_markdown_cell(SUMMARY_MD),
        new_code_cell(SUMMARY_CODE),
        new_markdown_cell(COMMON_MD),
        new_code_cell(COMMON_CODE),
        new_markdown_cell(FIGURES_MD),
        new_code_cell(FIGURES_CODE),
        new_markdown_cell(BOOT_MD),
        new_code_cell(BOOT_CODE),
        new_markdown_cell(SENS_MD),
        new_code_cell(SENS_CODE),
        new_markdown_cell(LIMITS_MD),
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def main() -> Path:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(build_notebook(), NOTEBOOK_PATH)
    nbformat.validate(nbformat.read(NOTEBOOK_PATH, as_version=4))
    print(f"Wrote {NOTEBOOK_PATH}")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    main()
