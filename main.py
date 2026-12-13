"""Run independent LINK basis and Aave backtests on Train and Test."""

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from fractal.core.base import Action, ActionToTake, Observation
from fractal.core.entities.protocols.hyperliquid import HyperliquidGlobalState
from fractal.core.entities.protocols.uniswap_v3_spot import UniswapV3SpotGlobalState
from fractal.strategies.hyperliquid_basis import HyperliquidBasis, HyperliquidBasisParams

from calibrate_leverage import calibrate_hyperliquid_basis
from collect_link import AAVE, FUNDING, OUTPUT, PRICE


INITIAL_CAPITAL = 100_000.0
HOURS_PER_DAY = 24
DAYS_PER_YEAR = 365
HOURS_PER_YEAR = HOURS_PER_DAY * DAYS_PER_YEAR
RESULTS = Path(__file__).with_name("backtest_results")
CAPITAL = "capital_usd"
TURNOVER = "turnover_usd"
FEES = "execution_cost_usd"
REBALANCES = "rebalances"
LIQUIDATIONS = "liquidations"
LIQ_PRICE = "short_liquidation_price_usdt"


class BacktestBasis(HyperliquidBasis):
    """Observe each liquidation before the strategy can reopen its hedge."""

    PARAMS_CLS = HyperliquidBasisParams

    def __init__(self, params: HyperliquidBasisParams, *, rebalance: bool) -> None:
        super().__init__(params=params)
        self.rebalance = rebalance
        self._had_short = False
        self.liquidated_this_hour = False

    def step(self, observation: Observation) -> None:
        self._had_short = self.get_entity("HEDGE").size < 0
        super().step(observation)

    def predict(self) -> list[ActionToTake]:
        self.liquidated_this_hour = self._had_short and self.get_entity("HEDGE").size == 0
        if self.rebalance or not self._deposited:
            return super().predict()
        if self.liquidated_this_hour:
            spot_amount = self.get_entity("SPOT").internal_state.amount
            return [ActionToTake("SPOT", Action("sell", {"amount_in_product": spot_amount}))]
        return []


def load_market() -> pd.DataFrame:
    market = pd.read_csv(OUTPUT, index_col="time")
    market.index = pd.to_datetime(market.index, utc=True)
    expected = pd.date_range(market.index[0], periods=len(market), freq="h")
    if not market.index.equals(expected) or not expected.equals(expected.floor("h")):
        raise ValueError("Expected one market record per consecutive UTC hour.")
    if not np.isfinite(market[[PRICE, FUNDING]]).all().all() or (market[PRICE] <= 0).any():
        raise ValueError("Expected finite funding and finite positive prices.")

    # In the collected CSV, zero APY marks hours without an observation.
    # Carry rates across the split using only data available at each hour.
    market[AAVE] = market[AAVE].replace(0, np.nan).ffill()
    if not np.isfinite(market[AAVE]).all() or (market[AAVE] <= -1).any():
        raise ValueError("Expected a valid Aave APY from the first hour onwards.")
    return market


def run_basis(
    market: pd.DataFrame,
    params: HyperliquidBasisParams,
    *,
    rebalance: bool,
    parameter_updates: Mapping[pd.Timestamp, HyperliquidBasisParams] | None = None,
    record_liquidation_price: bool = False,
) -> pd.DataFrame:
    strategy = BacktestBasis(params, rebalance=rebalance)
    ledger = strategy.execution_ledger
    history = []
    barriers = []

    for timestamp, price, funding in market[[PRICE, FUNDING]].itertuples():
        if parameter_updates is not None and timestamp in parameter_updates:
            strategy.set_params(parameter_updates[timestamp])
        first_record = len(ledger.records)
        strategy.step(
            Observation(
                timestamp=timestamp,
                states={
                    # Both legs use the LINK/USDT price available in the CSV.
                    "HEDGE": HyperliquidGlobalState(mark_price=price, funding_rate=funding),
                    "SPOT": UniswapV3SpotGlobalState(price=price),
                },
            )
        )
        executions = ledger.records[first_record:]
        history.append(
            {
                CAPITAL: strategy.total_balance,
                TURNOVER: sum(execution.traded_notional for execution in executions),
                FEES: sum(execution.fee_paid for execution in executions),
                REBALANCES: int(rebalance and bool(history) and bool(executions)),
                LIQUIDATIONS: int(strategy.liquidated_this_hour),
            }
        )
        if record_liquidation_price:
            barriers.append(strategy.get_entity("HEDGE").liquidation_price)
    result = pd.DataFrame(history, index=market.index)
    if record_liquidation_price:
        result[LIQ_PRICE] = barriers
    return result


def run_aave(annual_yield: pd.Series) -> pd.DataFrame:
    # Use the APY known at the start of each elapsed hour. At the first
    # timestamp the deposit has earned no interest.
    hourly_log_growth = np.log1p(annual_yield.shift(fill_value=0)) / HOURS_PER_YEAR
    return pd.DataFrame(
        {
            CAPITAL: INITIAL_CAPITAL * np.exp(hourly_log_growth.cumsum()),
            TURNOVER: 0.0,
            FEES: 0.0,
            REBALANCES: 0,
            LIQUIDATIONS: 0,
        }
    )


def summarize(history: pd.DataFrame) -> dict:
    capital = history[CAPITAL]
    elapsed_hours = (capital.index[-1] - capital.index[0]) / pd.Timedelta(hours=1)
    final = float(capital.iloc[-1])
    growth = final / INITIAL_CAPITAL
    turnover = history[TURNOVER].sum()

    # Sample full 24-hour periods and include opening fees in the first day.
    daily = capital.iloc[::HOURS_PER_DAY].copy()
    daily.iloc[0] = INITIAL_CAPITAL
    daily_returns = daily.pct_change().dropna()
    volatility = daily_returns.std(ddof=1)
    sharpe = None
    if math.isfinite(volatility) and not math.isclose(volatility, 0, abs_tol=1e-14):
        sharpe = daily_returns.mean() / volatility * math.sqrt(DAYS_PER_YEAR)

    peak = capital.cummax().clip(lower=INITIAL_CAPITAL)
    return {
        "capital": final,
        "pnl": final - INITIAL_CAPITAL,
        "return": (growth - 1) * 100,
        "apy": (growth ** (HOURS_PER_YEAR / elapsed_hours) - 1) * 100,
        "sharpe": sharpe,
        "drawdown": (1 - capital / peak).max() * 100,
        "turnover": turnover,
        "turnover_pct": turnover / INITIAL_CAPITAL * 100,
        "fees": history[FEES].sum(),
        "rebalances": int(history[REBALANCES].sum()),
        "liquidations": int(history[LIQUIDATIONS].sum()),
    }


def print_summary(rows: list[tuple[str, str, dict]]) -> None:
    print("| Split | Strategy | Final USD | Net PnL USD | Return % | APY % | Sharpe | "
          "Max DD % | Turnover USD | Turnover % | Fees USD | Rebalances | Liquidations |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split, name, metrics in rows:
        sharpe = f"{metrics['sharpe']:.2f}" if metrics["sharpe"] is not None else "N/A"
        print(
            f"| {split} | {name} | {metrics['capital']:,.2f} | {metrics['pnl']:,.2f} | "
            f"{metrics['return']:.2f} | {metrics['apy']:.2f} | {sharpe} | "
            f"{metrics['drawdown']:.2f} | {metrics['turnover']:,.2f} | "
            f"{metrics['turnover_pct']:.2f} | {metrics['fees']:,.2f} | "
            f"{metrics['rebalances']} | {metrics['liquidations']} |"
        )


def main() -> None:
    market = load_market()
    split_at = market.index[0] + pd.DateOffset(months=6)
    train = market.loc[market.index < split_at]
    test = market.loc[market.index >= split_at]
    thresholds = calibrate_hyperliquid_basis(train[PRICE], train[FUNDING], equity=INITIAL_CAPITAL)
    params = HyperliquidBasisParams(INITIAL_BALANCE=INITIAL_CAPITAL, **thresholds)
    for name, value in thresholds.items():
        print(f"{name} = {value:.8f}")
    print(f"EXECUTION_COST = {params.EXECUTION_COST:.6f}")

    RESULTS.mkdir(exist_ok=True)
    rows = []
    for split, window in (("Train", train), ("Test", test)):
        print(f"{split}: {window.index[0]} to {window.index[-1]} ({len(window)} rows)")
        runs = (
            ("HyperliquidBasis", "hyperliquid_basis", run_basis(window, params, rebalance=True)),
            ("Static TARGET", "static_target", run_basis(window, params, rebalance=False)),
            ("Aave V3 USDC", "aave_v3_usdc", run_aave(window[AAVE])),
        )
        for name, filename, history in runs:
            history.to_csv(
                RESULTS / f"{split.lower()}_{filename}.csv",
                date_format="%Y-%m-%dT%H:%M:%SZ",
                lineterminator="\n",
            )
            rows.append((split, name, summarize(history)))
    print_summary(rows)
    print(f"Hourly results: {RESULTS}")


if __name__ == "__main__":
    main()
