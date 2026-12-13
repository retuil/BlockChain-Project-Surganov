"""Calibrate HyperliquidBasis leverage thresholds from available hourly data."""

import math
from typing import TypedDict

import numpy as np
import pandas as pd
from fractal.strategies.hyperliquid_basis import HyperliquidBasis, HyperliquidBasisParams
from scipy.optimize import brentq
from scipy.special import erfcx, log_ndtr


DEFAULT_FIXED_WITHDRAWAL_COST = 50.0


class LeverageThresholds(TypedDict):
    MIN_LEVERAGE: float
    TARGET_LEVERAGE: float
    MAX_LEVERAGE: float


def _hourly_history(series: pd.Series, as_of: pd.Timestamp | None) -> pd.Series:
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Prices and funding must have a DatetimeIndex.")
    series = series.set_axis(pd.to_datetime(series.index, utc=True))
    if as_of is not None:
        series = series.loc[series.index <= as_of]
    series = series.sort_index()
    hours = pd.date_range(series.index[0], periods=len(series), freq="h") if len(series) else None
    if hours is None or not series.index.equals(hours) or not hours.equals(hours.floor("h")):
        raise ValueError("Each history must contain one observation per consecutive UTC hour.")
    return pd.to_numeric(series, errors="raise").astype(float)


def _log_hit_probability(barrier: float, mean: float, std: float) -> float:
    """Log probability that drifted Brownian log-price reaches the barrier."""
    a = barrier / std
    d = mean / std
    reflected = a + d
    if reflected > 0:
        # erfcx cancels the growing exponential against the shrinking tail.
        log_reflection = math.log(erfcx(reflected / math.sqrt(2)) / 2) - 0.5 * (a - d) ** 2
    else:
        log_reflection = 2 * a * d + log_ndtr(-reflected)
    return float(np.logaddexp(log_ndtr(d - a), log_reflection))


def _risk_leverage(
    drift: float, volatility: float, hours: int, risk: float, exchange_cap: float
) -> float:
    # Same single-tier maintenance margin as fractal's HyperliquidEntity.
    mmr = 0.5 / exchange_cap
    cap_barrier = math.log1p(1 / exchange_cap) - math.log1p(mmr)
    mean = drift * hours
    std = volatility * math.sqrt(hours)
    if std == 0.0:
        if mean < cap_barrier:
            return exchange_cap
        # A deterministic path that exactly touches the barrier liquidates.
        barrier = mean + 1e-12
    else:
        log_risk = math.log(risk)

        def excess(barrier: float) -> float:
            return _log_hit_probability(barrier, mean, std) - log_risk

        if excess(cap_barrier) <= 0:
            return exchange_cap
        upper = max(0.0, mean) + 8 * std
        barrier = brentq(excess, cap_barrier, upper) + 1e-12

    # P_liq / P = (1 + 1 / leverage) / (1 + mmr).
    discount = math.exp(-barrier)
    return discount / (-math.expm1(-barrier) + mmr)


def calibrate_hyperliquid_basis(
    prices: pd.Series,
    funding: pd.Series,
    *,
    as_of: pd.Timestamp | str | None = None,
    exchange_cap: float | None = None,
    execution_cost: float = HyperliquidBasisParams.EXECUTION_COST,
    fixed_withdrawal_cost: float = DEFAULT_FIXED_WITHDRAWAL_COST,
    equity: float | None = None,
) -> LeverageThresholds:
    """Return keyword arguments for the three HyperliquidBasisParams thresholds.

    Index both series by consecutive UTC hours. Naive timestamps are interpreted
    as UTC. Treat each value as available at its timestamp. Supply funding in
    fractions of notional per hour, with zeros in hours without a settlement.
    Positive funding pays the short. Both histories are cut at as_of, inclusive.

    Drift is the mean hourly log return. The sample standard deviation is
    multiplied by 1.5. Liquidation risk uses a continuous log-price model,
    a single hedged position, and a constant liquidation barrier. Set
    exchange_cap to the actual HyperliquidBasis instrument leverage cap.

    MIN projects the mean observed funding over the next 336 hours. It compares
    the funding earned on the added short with execution_cost times that added
    notional plus a fixed withdrawal cost. Set equity to the total basis equity
    in the same currency as that fixed cost when it is positive.
    """
    cutoff = pd.to_datetime(as_of, utc=True) if as_of is not None else None
    if cutoff is not None and pd.isna(cutoff):
        raise ValueError("as_of must be a valid timestamp.")
    prices = _hourly_history(prices, cutoff)
    funding = _hourly_history(funding, cutoff)
    if not prices.index.equals(funding.index):
        raise ValueError("Prices and funding must share the same hourly timestamps.")
    if len(prices) < 3 or not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("At least three finite positive hourly prices are required.")
    if not np.isfinite(funding).all():
        raise ValueError("Funding must contain finite hourly rates.")

    returns = np.diff(np.log(prices.to_numpy()))
    return leverage_thresholds_from_estimates(
        drift=float(returns.mean()),
        volatility=float(returns.std(ddof=1)),
        hourly_funding=float(funding.mean()),
        exchange_cap=exchange_cap,
        execution_cost=execution_cost,
        fixed_withdrawal_cost=fixed_withdrawal_cost,
        equity=equity,
    )


def leverage_thresholds_from_estimates(
    drift: float,
    volatility: float,
    hourly_funding: float,
    *,
    exchange_cap: float | None = None,
    execution_cost: float = HyperliquidBasisParams.EXECUTION_COST,
    fixed_withdrawal_cost: float = DEFAULT_FIXED_WITHDRAWAL_COST,
    equity: float | None = None,
) -> LeverageThresholds:
    """Apply the basis calibration rules to hourly estimates before stress scaling."""
    if not all(map(math.isfinite, (drift, volatility, hourly_funding))) or volatility < 0:
        raise ValueError("Expected finite hourly estimates and nonnegative volatility.")
    cap = HyperliquidBasis.MAX_LEVERAGE if exchange_cap is None else exchange_cap
    if not math.isfinite(cap) or cap < 1:
        raise ValueError("exchange_cap must be finite and at least 1.")
    if not all(math.isfinite(cost) and cost >= 0 for cost in (execution_cost, fixed_withdrawal_cost)):
        raise ValueError("Execution and fixed withdrawal costs must be finite and nonnegative.")
    if equity is not None and (not math.isfinite(equity) or equity <= 0):
        raise ValueError("equity must be finite and positive.")
    if fixed_withdrawal_cost > 0 and equity is None:
        raise ValueError("equity is required when fixed_withdrawal_cost is positive.")

    stressed_volatility = 1.5 * volatility
    maximum = _risk_leverage(drift, stressed_volatility, hours=3, risk=0.0001, exchange_cap=cap)
    target = min(
        _risk_leverage(drift, stressed_volatility, hours=24, risk=0.001, exchange_cap=cap), maximum
    )

    net_funding = hourly_funding * (14 * 24) - execution_cost
    minimum = 0.0
    if net_funding > 0 and target > 0:
        # With matched spot and short notionals, short notional / equity is
        # L / (1 + L). Its increase to TARGET equals the margin withdrawn.
        minimum = target
        if fixed_withdrawal_cost > 0:
            break_even_share = target / (1 + target) - fixed_withdrawal_cost / equity / net_funding
            if break_even_share > 0:
                minimum = break_even_share / (1 - break_even_share)
            else:
                minimum = 0.0

    return {"MIN_LEVERAGE": minimum, "TARGET_LEVERAGE": target, "MAX_LEVERAGE": maximum}
