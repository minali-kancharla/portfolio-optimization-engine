"""Calendar-date, holding-period drift, and out-of-sample backtest utilities."""

from numbers import Integral, Real

import numpy as np
import pandas as pd

from portfolio_engine.estimators import (
    annualized_covariance,
    annualized_mean_returns,
)
from portfolio_engine.metrics import summarize_period_returns
from portfolio_engine.risk_free import risk_free_as_of, risk_free_for_dates
from portfolio_engine.optimizer import (
    NoTangencyPortfolioError,
    maximum_sharpe_portfolio,
    minimum_variance_portfolio,
)
from portfolio_engine.portfolio import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
    validate_weights,
)
from portfolio_engine.validation import validate_max_weight

CAPPED_MAX_WEIGHT: float = 0.4
MAX_SHARPE_CAPPED_STRATEGY: str = f"max_sharpe_cap_{CAPPED_MAX_WEIGHT:g}"
STRATEGY_NAMES: tuple[str, ...] = (
    "equal_weight",
    "min_variance",
    "max_sharpe_uncapped",
    MAX_SHARPE_CAPPED_STRATEGY,
)


def _validate_returns_frame(returns: pd.DataFrame) -> None:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("'returns' must be a pandas DataFrame.")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("'returns.index' must be a pandas DatetimeIndex.")
    if returns.empty or returns.shape[1] == 0:
        raise ValueError("'returns' must be a non-empty DataFrame with columns.")
    if returns.index.tz is not None:
        raise ValueError("'returns.index' must be timezone-naive.")
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError(
            "'returns.index' must be unique and sorted in ascending order."
        )
    arr = returns.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("'returns' must contain only finite numeric values.")


def _validate_lookback(lookback: int, n_assets: int) -> int:
    if isinstance(lookback, bool) or not isinstance(lookback, Integral):
        raise TypeError("'lookback' must be an integer.")
    window_len = int(lookback)
    if window_len <= n_assets:
        raise ValueError(
            f"'lookback' ({window_len}) must be greater than the number of "
            f"columns ({n_assets})."
        )
    return window_len


def _validate_backtest_params(
    risk_free_rate: float | pd.Series,
    trading_days: int,
) -> tuple[float | pd.Series, int]:
    if isinstance(risk_free_rate, pd.Series):
        if not isinstance(risk_free_rate.index, pd.DatetimeIndex):
            raise TypeError("'risk_free_rate' Series must have a DatetimeIndex.")
        if risk_free_rate.index.tz is not None:
            raise ValueError("'risk_free_rate' Series index must be timezone-naive.")
        if not risk_free_rate.index.is_unique:
            raise ValueError("'risk_free_rate' Series index must be unique.")
        if not risk_free_rate.index.is_monotonic_increasing:
            raise ValueError("'risk_free_rate' Series index must be sorted ascending.")
        rf_out: float | pd.Series = risk_free_rate
    else:
        if isinstance(risk_free_rate, bool) or not isinstance(risk_free_rate, Real):
            raise TypeError("'risk_free_rate' must be a number or pandas Series.")
        rf_val = float(risk_free_rate)
        if not np.isfinite(rf_val):
            raise ValueError("'risk_free_rate' must be finite.")
        rf_out = rf_val

    if isinstance(trading_days, bool) or not isinstance(trading_days, Integral):
        raise TypeError("'trading_days' must be an integer.")
    td = int(trading_days)
    if td <= 0:
        raise ValueError("'trading_days' must be positive.")

    return rf_out, td


def month_end_dates(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Return the last trading timestamp in each calendar month in ``index``."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("'index' must be a pandas DatetimeIndex.")
    if index.empty:
        raise ValueError("'index' must not be empty.")
    if index.tz is not None:
        raise ValueError("'index' must be timezone-naive (tz must be None).")
    if not index.is_unique:
        raise ValueError("'index' must contain unique timestamps.")
    if not index.is_monotonic_increasing:
        raise ValueError("'index' must be sorted in ascending order.")

    month_ends: list[pd.Timestamp] = []
    current_ym = (index[0].year, index[0].month)
    current_last = index[0]

    for ts in index[1:]:
        ym = (ts.year, ts.month)
        if ym != current_ym:
            month_ends.append(current_last)
            current_ym = ym
        current_last = ts

    month_ends.append(current_last)
    return month_ends


def trailing_window(
    returns: pd.DataFrame,
    as_of: pd.Timestamp,
    lookback: int,
) -> pd.DataFrame:
    """Return the last ``lookback`` rows of ``returns`` up to ``as_of``."""
    _validate_returns_frame(returns)
    window_len = _validate_lookback(lookback, returns.shape[1])

    ts = pd.Timestamp(as_of)
    if pd.isna(ts):
        raise ValueError("'as_of' must be a valid timestamp.")

    matches = returns.index.get_indexer([ts])
    pos = int(matches[0])
    if pos == -1:
        raise ValueError(f"'as_of' ({ts}) is not in 'returns.index'.")

    start_pos = pos - window_len + 1
    if start_pos < 0:
        raise ValueError(
            f"Not enough history prior to {ts} for lookback={window_len} "
            f"(available rows through as_of: {pos + 1})."
        )

    return returns.iloc[start_pos : pos + 1].copy()


def simulate_holding_period(
    start_weights: pd.Series,
    period_returns: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Simulate un-rebalanced asset drift across ``period_returns`` from
    ``start_weights`` at the start of the holding period.

    Returns ``(daily_returns, end_weights)`` where:
    - ``growth[t, i] = prod_{s <= t} (1 + r[s, i])``
    - ``V[t] = sum_i w_i * growth[t, i]``, with ``V[-1] = 1.0``
    - ``daily_return[t] = V[t] / V[t - 1] - 1.0``
    - ``end_weights[i] = w_i * growth[T, i] / V[T]``
    """
    if not isinstance(period_returns, pd.DataFrame):
        raise TypeError("'period_returns' must be a pandas DataFrame.")
    if period_returns.empty or period_returns.shape[1] == 0:
        raise ValueError(
            "'period_returns' must be a non-empty DataFrame with columns."
        )
    ret_arr = period_returns.to_numpy(dtype=float)
    if not np.all(np.isfinite(ret_arr)):
        raise ValueError(
            "'period_returns' must contain only finite numeric values."
        )
    if np.any(ret_arr <= -1.0):
        raise ValueError(
            "'period_returns' must not contain returns <= -1.0."
        )

    tickers = list(period_returns.columns)
    w_series = validate_weights(start_weights, tickers, allow_short=False)
    w_arr = w_series.to_numpy(dtype=float)

    growth = np.cumprod(1.0 + ret_arr, axis=0)
    wealth = growth @ w_arr
    wealth_with_init = np.concatenate([[1.0], wealth])
    daily_arr = wealth_with_init[1:] / wealth_with_init[:-1] - 1.0

    final_unscaled = w_arr * growth[-1]
    final_total = float(np.sum(final_unscaled))
    if final_total <= 0.0 or not np.isfinite(final_total):
        raise RuntimeError(
            "Portfolio wealth collapsed to non-positive value during holding "
            "period."
        )
    drifted_arr = final_unscaled / final_total

    daily_series = pd.Series(
        daily_arr, index=period_returns.index, name="portfolio_return"
    )
    end_series = pd.Series(drifted_arr, index=tickers, name="weight")
    return daily_series, end_series


def compute_one_way_turnover(
    target_weights: pd.Series,
    prior_drifted_weights: pd.Series | None,
) -> float:
    """
    Compute one-way turnover ``0.5 * sum(|w_target - w_drifted|)``.

    Returns ``np.nan`` on the first rebalance (``prior_drifted_weights is None``),
    which buys from cash.
    """
    if prior_drifted_weights is None:
        return float("nan")
    tickers = list(target_weights.index)
    t_w = validate_weights(target_weights, tickers, allow_short=False)
    d_w = validate_weights(prior_drifted_weights, tickers, allow_short=False)
    diff = np.abs(t_w.to_numpy(dtype=float) - d_w.to_numpy(dtype=float))
    return float(0.5 * np.sum(diff))


def _solve_max_sharpe_with_fallback(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
    max_weight: float = 1.0,
) -> tuple[pd.Series, bool]:
    """
    Solve maximum Sharpe; fall back to minimum variance on
    ``NoTangencyPortfolioError`` or ``RuntimeError`` and flag
    ``fallback_used=True``.
    """
    try:
        weights = maximum_sharpe_portfolio(
            mu,
            cov,
            risk_free_rate=risk_free_rate,
            allow_short=False,
            max_weight=max_weight,
        )
        return weights, False
    except (NoTangencyPortfolioError, RuntimeError):
        fallback_w = minimum_variance_portfolio(
            cov,
            allow_short=False,
            max_weight=max_weight,
        )
        return fallback_w, True


def _compute_strategy_weights(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float,
) -> dict[str, tuple[pd.Series, bool]]:
    tickers = list(cov.columns)
    n_assets = len(tickers)
    cap = validate_max_weight(CAPPED_MAX_WEIGHT, n_assets)

    eq_weights = validate_weights(
        pd.Series(np.full(n_assets, 1.0 / n_assets), index=tickers),
        tickers,
    )
    mv_weights = minimum_variance_portfolio(cov, allow_short=False)
    ms_uncapped_w, ms_uncapped_fb = _solve_max_sharpe_with_fallback(
        mu, cov, risk_free_rate=risk_free_rate, max_weight=1.0
    )
    ms_capped_w, ms_capped_fb = _solve_max_sharpe_with_fallback(
        mu, cov, risk_free_rate=risk_free_rate, max_weight=cap
    )

    return {
        "equal_weight": (eq_weights, False),
        "min_variance": (mv_weights, False),
        "max_sharpe_uncapped": (ms_uncapped_w, ms_uncapped_fb),
        MAX_SHARPE_CAPPED_STRATEGY: (ms_capped_w, ms_capped_fb),
    }


def run_train_test_backtest(
    returns: pd.DataFrame,
    train_end: pd.Timestamp,
    risk_free_rate: float = 0.0,
    trading_days: int = 252,
) -> dict[str, object]:
    """
    Fit portfolio strategies strictly on returns ``<= train_end`` and simulate
    un-rebalanced holding performance on returns ``> train_end``.
    """
    _validate_returns_frame(returns)
    rf, td = _validate_backtest_params(risk_free_rate, trading_days)

    split_ts = pd.Timestamp(train_end)
    if pd.isna(split_ts):
        raise ValueError("'train_end' must be a valid timestamp.")

    train_df = returns.loc[returns.index <= split_ts]
    test_df = returns.loc[returns.index > split_ts]

    if train_df.shape[0] <= train_df.shape[1]:
        raise ValueError(
            "Insufficient training rows for covariance estimation "
            f"(got {train_df.shape[0]} rows for {train_df.shape[1]} assets)."
        )
    if test_df.empty:
        raise ValueError(
            f"No out-of-sample rows exist strictly after train_end={split_ts}."
        )

    mu_train = annualized_mean_returns(train_df, trading_days=td)
    cov_train = annualized_covariance(train_df, trading_days=td)
    weights_by_strategy = _compute_strategy_weights(mu_train, cov_train, rf)

    summary_rows: list[dict[str, object]] = []
    oos_daily_returns: dict[str, pd.Series] = {}
    end_weights_map: dict[str, pd.Series] = {}
    start_weights_map: dict[str, pd.Series] = {}

    for strategy_name in STRATEGY_NAMES:
        w, fallback_used = weights_by_strategy[strategy_name]
        start_weights_map[strategy_name] = w

        daily_port_ret, drifted_end_w = simulate_holding_period(w, test_df)
        daily_port_ret.name = strategy_name
        oos_daily_returns[strategy_name] = daily_port_ret
        end_weights_map[strategy_name] = drifted_end_w

        rf_for_metrics = (
            risk_free_for_dates(rf, daily_returns_df.index)
            if isinstance(rf, pd.Series) and len(daily_returns_df) > 0
            else (0.0 if isinstance(rf, pd.Series) else rf)
        )
        metrics = summarize_period_returns(
            daily_port_ret, risk_free_rate=rf_for_metrics, trading_days=td
        )
        summary_rows.append(
            {
                "strategy": strategy_name,
                "fallback_used": fallback_used,
                "in_sample_return": portfolio_return(w, mu_train),
                "in_sample_volatility": portfolio_volatility(w, cov_train),
                "in_sample_sharpe": sharpe_ratio(w, mu_train, cov_train, rf),
                **metrics,
            }
        )

    summary_df = pd.DataFrame(summary_rows).set_index("strategy")
    return {
        "weights": pd.DataFrame(start_weights_map),
        "end_weights": pd.DataFrame(end_weights_map),
        "daily_returns": pd.DataFrame(oos_daily_returns),
        "summary": summary_df,
    }


def run_walk_forward_backtest(
    returns: pd.DataFrame,
    lookback: int,
    risk_free_rate: float | pd.Series = 0.0,
    trading_days: int = 252,
) -> dict[str, object]:
    """
    Rebalance at each eligible month-end date using ``trailing_window`` of
    length ``lookback``, simulate drifted holding-period returns through the
    next rebalance date (or sample end), and record one-way turnover against
    prior drifted weights (``NaN`` on the initial rebalance from cash).
    """
    _validate_returns_frame(returns)
    rf, td = _validate_backtest_params(risk_free_rate, trading_days)
    window_len = _validate_lookback(lookback, returns.shape[1])

    rebalance_dates = month_end_dates(returns.index)
    eligible_rebalances: list[tuple[pd.Timestamp, pd.DatetimeIndex]] = []

    for idx, reb_date in enumerate(rebalance_dates):
        pos = int(returns.index.get_indexer([reb_date])[0])
        if pos - window_len + 1 < 0:
            continue
        next_start = pos + 1
        next_end = (
            int(returns.index.get_indexer([rebalance_dates[idx + 1]])[0]) + 1
            if idx + 1 < len(rebalance_dates)
            else len(returns)
        )
        hold_index = returns.index[next_start:next_end]
        if len(hold_index) > 0:
            eligible_rebalances.append((reb_date, hold_index))

    if not eligible_rebalances:
        raise ValueError(
            "No out-of-sample holding periods available after applying "
            f"lookback={window_len} to month-end dates."
        )

    weights_records: list[dict[str, object]] = []
    daily_series_by_strategy: dict[str, list[pd.Series]] = {
        name: [] for name in STRATEGY_NAMES
    }
    prior_drifted_by_strategy: dict[str, pd.Series | None] = {
        name: None for name in STRATEGY_NAMES
    }

    for reb_date, hold_index in eligible_rebalances:
        win = trailing_window(returns, as_of=reb_date, lookback=window_len)
        mu_win = annualized_mean_returns(win, trading_days=td)
        cov_win = annualized_covariance(win, trading_days=td)
        rf_at_rebalance = (
            risk_free_as_of(risk_free_rate, reb_date)
            if isinstance(risk_free_rate, pd.Series)
            else float(risk_free_rate)
        )
        strat_results = _compute_strategy_weights(mu_win, cov_win, rf_at_rebalance)

        hold_df = returns.loc[hold_index]

        for strategy_name in STRATEGY_NAMES:
            target_w, fallback_used = strat_results[strategy_name]
            turnover = compute_one_way_turnover(
                target_w, prior_drifted_by_strategy[strategy_name]
            )
            port_ret, drifted_end_w = simulate_holding_period(
                target_w, hold_df
            )
            port_ret.name = strategy_name
            daily_series_by_strategy[strategy_name].append(port_ret)
            prior_drifted_by_strategy[strategy_name] = drifted_end_w

            rec: dict[str, object] = {
                "rebalance_date": reb_date,
                "strategy": strategy_name,
                "turnover": turnover,
                "fallback_used": fallback_used,
            }
            for ticker, weight_val in target_w.items():
                rec[f"weight_{ticker}"] = float(weight_val)
            weights_records.append(rec)

    daily_returns_df = pd.DataFrame(
        {
            name: pd.concat(series_list)
            for name, series_list in daily_series_by_strategy.items()
        }
    )
    weights_history_df = pd.DataFrame(weights_records)

    summary_rows: list[dict[str, object]] = []
    for strategy_name in STRATEGY_NAMES:
        rf_for_metrics = (
            risk_free_for_dates(rf, daily_returns_df.index)
            if isinstance(rf, pd.Series) and len(daily_returns_df) > 0
            else (0.0 if isinstance(rf, pd.Series) else rf)
        )
        metrics = summarize_period_returns(
            daily_returns_df[strategy_name],
            risk_free_rate=rf_for_metrics,
            trading_days=td,
        )
        strat_hist = weights_history_df[
            weights_history_df["strategy"] == strategy_name
        ]
        avg_turnover = float(strat_hist["turnover"].dropna().mean())
        fallback_count = int(strat_hist["fallback_used"].sum())
        summary_rows.append(
            {
                "strategy": strategy_name,
                **metrics,
                "avg_turnover": avg_turnover,
                "fallback_count": fallback_count,
            }
        )

    summary_df = pd.DataFrame(summary_rows).set_index("strategy")
    return {
        "weights_history": weights_history_df,
        "daily_returns": daily_returns_df,
        "summary": summary_df,
    }