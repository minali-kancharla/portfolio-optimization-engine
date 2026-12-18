from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.plotting import (
    _line_styles,
    plot_drawdowns,
    plot_wealth_curves,
    plot_weights_history,
)


def _returns(columns: list[str] = ("equal_weight", "alpha", "beta")) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2024-01-02", periods=80)
    return pd.DataFrame(
        {c: rng.normal(0.0005, 0.01, len(idx)) for c in columns}, index=idx
    )


def _weights_history(strategies: list[str]) -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-28"])
    rows = []
    for strategy in strategies:
        for i, d in enumerate(dates):
            w_aapl = 0.2 + 0.1 * i
            rows.append(
                {
                    "rebalance_date": d,
                    "strategy": strategy,
                    "turnover": 0.0,
                    "fallback_used": False,
                    "weight_AAPL": w_aapl,
                    "weight_MSFT": 1.0 - w_aapl,
                }
            )
    return pd.DataFrame(rows)


# --- line styles ---------------------------------------------------------------


def test_line_styles_benchmark_is_dashed_gray():
    styles = _line_styles(pd.Index(["equal_weight", "a"]))

    assert styles["equal_weight"]["linestyle"] == "--"
    assert styles["equal_weight"]["color"] == "gray"
    assert "linestyle" not in styles["a"]


def test_line_styles_colors_ignore_benchmark_presence():
    with_bench = _line_styles(pd.Index(["equal_weight", "a", "b"]))
    without = _line_styles(pd.Index(["a", "b"]))

    assert with_bench["a"]["color"] == without["a"]["color"]
    assert with_bench["b"]["color"] == without["b"]["color"]
    assert with_bench["a"]["color"] != with_bench["b"]["color"]


# --- wealth curves: new options ------------------------------------------------


def test_wealth_curves_accept_title_and_log_scale(tmp_path: Path):
    out = plot_wealth_curves(
        _returns(), tmp_path / "w.png", log_scale=True, title="A title"
    )

    assert out.exists() and out.stat().st_size > 0
    assert plt.get_fignums() == []


def test_wealth_curves_log_scale_with_single_tick_range(tmp_path: Path):
    # wealth stays inside one tick interval, so no explicit ticks should be forced
    idx = pd.bdate_range("2024-01-02", periods=5)
    df = pd.DataFrame({"flat": [0.001, -0.001, 0.0005, 0.0, 0.001]}, index=idx)

    out = plot_wealth_curves(df, tmp_path / "flat.png", log_scale=True)

    assert out.exists()


# --- drawdowns -----------------------------------------------------------------


def test_plot_drawdowns_creates_file_and_returns_path(tmp_path: Path):
    out = plot_drawdowns(_returns(), tmp_path / "dd.png", title="Drawdowns")

    assert isinstance(out, Path)
    assert out.exists() and out.stat().st_size > 0
    assert plt.get_fignums() == []


def test_plot_drawdowns_creates_missing_parent_dirs(tmp_path: Path):
    target = tmp_path / "a" / "b" / "dd.png"

    assert plot_drawdowns(_returns(), target).exists()


def test_plot_drawdowns_all_gains_still_plots(tmp_path: Path):
    idx = pd.bdate_range("2024-01-02", periods=5)
    df = pd.DataFrame({"up": [0.01, 0.02, 0.01, 0.03, 0.01]}, index=idx)

    assert plot_drawdowns(df, tmp_path / "up.png").exists()


def test_plot_drawdowns_bad_input_raises(tmp_path: Path):
    with pytest.raises(TypeError, match="DataFrame"):
        plot_drawdowns([0.1], tmp_path / "x.png")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"<= -1\.0"):
        bad = _returns()
        bad.iloc[3, 0] = -1.0
        plot_drawdowns(bad, tmp_path / "x.png")


def test_plot_drawdowns_closes_figure_when_save_fails(tmp_path: Path):
    plt.close("all")

    with pytest.raises(ValueError):
        plot_drawdowns(_returns(), tmp_path / "x.notanextension")

    assert plt.get_fignums() == []


# --- weights history -----------------------------------------------------------


@pytest.mark.parametrize(
    "strategies",
    [["only"], ["a", "b"], ["a", "b", "c"], ["a", "b", "c", "d"]],
    ids=["one_panel", "two_panels", "three_panels", "four_panels"],
)
def test_plot_weights_history_handles_any_strategy_count(tmp_path: Path, strategies):
    out = plot_weights_history(
        _weights_history(strategies), tmp_path / "w.png", title="Weights"
    )

    assert isinstance(out, Path)
    assert out.exists() and out.stat().st_size > 0
    assert plt.get_fignums() == []


def test_plot_weights_history_creates_missing_parent_dirs(tmp_path: Path):
    target = tmp_path / "x" / "y" / "w.png"

    assert plot_weights_history(_weights_history(["a"]), target).exists()


def test_plot_weights_history_validation_errors(tmp_path: Path):
    good = _weights_history(["a", "b"])
    out = tmp_path / "w.png"

    with pytest.raises(TypeError, match="DataFrame"):
        plot_weights_history([1, 2], out)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        plot_weights_history(good.iloc[0:0], out)
    with pytest.raises(ValueError, match="'strategy' column"):
        plot_weights_history(good.drop(columns="strategy"), out)
    with pytest.raises(ValueError, match="'rebalance_date' column"):
        plot_weights_history(good.drop(columns="rebalance_date"), out)
    with pytest.raises(ValueError, match="weight_<ticker>"):
        plot_weights_history(good.drop(columns=["weight_AAPL", "weight_MSFT"]), out)
    with pytest.raises(ValueError, match="datetime"):
        plot_weights_history(good.assign(rebalance_date=good["rebalance_date"].astype(str)), out)
    with pytest.raises(ValueError, match="repeated"):
        plot_weights_history(pd.concat([good, good.iloc[[0]]]), out)

    nan_frame = good.copy()
    nan_frame.loc[0, "weight_AAPL"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        plot_weights_history(nan_frame, out)

    short_frame = good.copy()
    short_frame.loc[0, "weight_AAPL"] = -0.1
    with pytest.raises(ValueError, match="long-only"):
        plot_weights_history(short_frame, out)


def test_plot_weights_history_closes_figure_when_save_fails(tmp_path: Path):
    plt.close("all")

    with pytest.raises(ValueError):
        plot_weights_history(_weights_history(["a"]), tmp_path / "x.notanextension")

    assert plt.get_fignums() == []
