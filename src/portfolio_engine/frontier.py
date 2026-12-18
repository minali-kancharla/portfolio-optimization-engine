"""Efficient frontier construction across target returns."""

from numbers import Integral

import numpy as np
import pandas as pd

from portfolio_engine.constraints import max_feasible_return
from portfolio_engine.optimizer import (
    minimum_variance_for_target_return,
    minimum_variance_portfolio,
)
from portfolio_engine.portfolio import (
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
)
from portfolio_engine.validation import (
    validate_covariance_dataframe,
    validate_max_weight,
    validate_mu_series,
)

def build_efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
    n_points: int = 25,
) -> pd.DataFrame:
    """
    Build the efficient (upper) branch of the long-only frontier, from the
    minimum-variance return to the highest feasible return under ``max_weight``.

    Parameters
    ----------
    mu : pd.Series
        Expected return Series with labels matching ``cov.columns``.
    cov : pd.DataFrame
        Square, finite covariance DataFrame with matching row and column labels.
    risk_free_rate : float, default 0.0
        Risk-free return rate in decimal form used for ``sharpe_ratio``.
    max_weight : float, default 1.0
        Upper weight bound per asset in ``[1 / n_assets, 1.0]``.
    n_points : int, default 25
        Number of grid points along the frontier (must be an integer >= 2).

    Returns
    -------
    pd.DataFrame
        DataFrame with ``n_points`` rows and columns ``target_return``,
        ``return``, ``volatility``, ``sharpe_ratio``, and ``weight_<ticker>``
        for each asset in ``cov.columns``.

    Raises
    ------
    TypeError
        If ``mu``, ``cov``, ``max_weight``, or ``n_points`` has an invalid type.
    ValueError
        If ``mu`` or ``cov`` is invalid or misaligned, ``max_weight`` is out of
        bounds, ``n_points`` is less than 2, or the frontier return range is
        degenerate or infeasible.
    RuntimeError
        If the underlying optimizer fails to converge or achieve a target return.
    """
    validate_covariance_dataframe(cov)
    mu_values = validate_mu_series(mu, cov)
    tickers = list(cov.columns)
    n_assets = len(tickers)

    if isinstance(n_points, bool) or not isinstance(n_points, Integral):
        raise TypeError("'n_points' must be an integer.")
    if n_points < 2:
        raise ValueError("'n_points' must be at least 2.")

    cap = validate_max_weight(max_weight, n_assets)

    mv_weights = minimum_variance_portfolio(cov, max_weight=cap)
    min_target = portfolio_return(mv_weights, mu)
    max_target = max_feasible_return(mu_values, cap)

    if max_target <= min_target + 1e-12:
        raise ValueError(
            f"Frontier return range is degenerate or infeasible: "
            f"min_target={min_target:.6g}, max_target={max_target:.6g}."
        )

    targets = np.linspace(min_target, max_target, int(n_points))
    rows: list[dict[str, float]] = []

    for target in targets:
        t_val = float(target)
        weights = minimum_variance_for_target_return(
            mu, cov, target_return=t_val, max_weight=cap
        )
        ret = portfolio_return(weights, mu)
        vol = portfolio_volatility(weights, cov)
        sr = sharpe_ratio(weights, mu, cov, risk_free_rate=risk_free_rate)

        row: dict[str, float] = {
            "target_return": t_val,
            "return": ret,
            "volatility": vol,
            "sharpe_ratio": sr,
        }
        for ticker, weight in weights.items():
            row[f"weight_{ticker}"] = float(weight)
        rows.append(row)

    return pd.DataFrame(rows)