"""Compare a daily volatility-based leverage corridor with the existing runs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from fractal.strategies.hyperliquid_basis import HyperliquidBasisParams

from calibrate_leverage import calibrate_hyperliquid_basis, leverage_thresholds_from_estimates
from collect_link import FUNDING, PRICE
from find_stress_window import HIGH, RESULTS as STRESS_RESULTS, SNAPSHOT, TOUCHED, save_csv
from main import (
    INITIAL_CAPITAL,
    LIQ_PRICE,
    RESULTS as LATEST_RESULTS,
    load_market,
    run_basis,
    summarize,
)
from plot_backtests import plot_backtests


RESULTS = Path(__file__).with_name("dynamic_basis_results")
RESULTS_90D = RESULTS.with_name("dynamic_basis_90d_results")
RESULTS_180D = RESULTS.with_name("dynamic_basis_180d_results")
DYNAMIC_30D = ("dynamic_basis", "HyperliquidBasis · 30 дней", "#802b87", ":")
DYNAMIC_90D = ("dynamic_basis", "HyperliquidBasis · 90 дней", "#896000", "--")
DYNAMIC_180D = ("dynamic_basis", "HyperliquidBasis · 180 дней", "#183747", "-")
DYNAMIC_RUNS = {
    30: (RESULTS, DYNAMIC_30D),
    90: (RESULTS_90D, DYNAMIC_90D),
    180: (RESULTS_180D, DYNAMIC_180D),
}
BUFFER = "liquidation_buffer_pct"


def read_hourly(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col="time")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame


def daily_parameters(
    train: pd.DataFrame, test: pd.DataFrame, *, lookback_days: int = 30
) -> tuple[dict[pd.Timestamp, HyperliquidBasisParams], pd.DataFrame]:
    """Estimate volatility from the lookback period strictly before each decision."""
    window = pd.Timedelta(days=lookback_days)
    expected_prices = int(window / pd.Timedelta(hours=1))
    prices = pd.concat([train[PRICE], test[PRICE]])
    expected = pd.date_range(prices.index[0], periods=len(prices), freq="h")
    if not prices.index.equals(expected) or not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("Train and Test must form one continuous hourly series with valid prices.")

    log_prices = np.log(prices)
    # Keep inputs unrelated to volatility fixed at their Train estimates.
    drift = float(log_prices.iloc[:len(train)].diff().mean())
    funding = float(train[FUNDING].mean())
    decisions = test.index[(test.index == test.index[0]) | (test.index == test.index.normalize())]
    updates = {}
    audit = []
    for timestamp in decisions:
        window_start = timestamp - window
        left, right = log_prices.index.searchsorted([window_start, timestamp])
        trailing = log_prices.iloc[left:right]
        if len(trailing) != expected_prices:
            raise ValueError(f"Need a full {lookback_days} days of history before {timestamp}.")
        returns = trailing.diff().dropna()
        volatility = float(returns.std(ddof=1))
        thresholds = leverage_thresholds_from_estimates(
            drift, volatility, funding, equity=INITIAL_CAPITAL
        )
        updates[timestamp] = HyperliquidBasisParams(INITIAL_BALANCE=INITIAL_CAPITAL, **thresholds)
        audit.append(
            {
                "window_start": trailing.index[0],
                "last_price_time": trailing.index[-1],
                "hourly_returns": len(returns),
                "hourly_volatility": volatility,
                "train_hourly_drift": drift,
                "train_hourly_funding": funding,
                **thresholds,
            }
        )
    return updates, pd.DataFrame(audit, index=decisions.rename("time"))


def attach_liquidation_checks(history: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    history[PRICE] = test[PRICE]
    history[HIGH] = test[HIGH]
    history[BUFFER] = (1 - history[HIGH] / history[LIQ_PRICE]) * 100
    history[TOUCHED] = history[HIGH].ge(history[LIQ_PRICE])
    return history


def run_comparison(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    reference_dir: Path,
    *,
    lookback_days: int,
    output: Path,
) -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    updates, schedule = daily_parameters(train, test, lookback_days=lookback_days)
    save_csv(schedule, output / "leverage_schedule.csv")

    dynamic = run_basis(
        test,
        updates[test.index[0]],
        rebalance=True,
        parameter_updates=updates,
        record_liquidation_price=True,
    )
    dynamic = attach_liquidation_checks(dynamic, test)
    save_csv(dynamic, output / "test_dynamic_basis.csv")

    base_params = HyperliquidBasisParams(
        INITIAL_BALANCE=INITIAL_CAPITAL,
        **calibrate_hyperliquid_basis(train[PRICE], train[FUNDING], equity=INITIAL_CAPITAL),
    )
    base = run_basis(test, base_params, rebalance=True, record_liquidation_price=True)
    saved_base = read_hourly(reference_dir / "test_hyperliquid_basis.csv")
    pd.testing.assert_frame_equal(base[saved_base.columns], saved_base, check_dtype=False)
    base = attach_liquidation_checks(base, test)

    histories = [("HyperliquidBasis", base)]
    reference_overlays = []
    reference_windows = []
    for days, (directory, style) in DYNAMIC_RUNS.items():
        if days >= lookback_days:
            break
        historical = read_hourly(directory / name / "test_dynamic_basis.csv")
        if not historical.index.equals(test.index):
            raise ValueError(f"The saved {days}-day run uses a different Test window for {name}.")
        histories.append((f"Dynamic {days}d", historical))
        reference_overlays.append((directory / name, style))
        reference_windows.append(f"{days}d")
    histories.append((f"Dynamic {lookback_days}d", dynamic))

    _, dynamic_style = DYNAMIC_RUNS[lookback_days]
    plot_backtests(
        reference_dir, splits=("test",), extra_strategies=(dynamic_style,),
        output_dir=output, chart_suffix="_vs_baselines" if reference_overlays else "",
    )
    if reference_overlays:
        plot_backtests(
            splits=("test",), reference_strategies=(),
            reference_overlays=tuple(reference_overlays), extra_strategies=(dynamic_style,),
            output_dir=output, chart_suffix=f"_{lookback_days}d_vs_{'_'.join(reference_windows)}",
        )

    summary = []
    for strategy, history in histories:
        buffer = history[BUFFER].dropna()
        summary.append(
            {
                "period": name,
                "strategy": strategy,
                **summarize(history),
                "minimum_liquidation_buffer_pct": buffer.min(),
                "minimum_buffer_time": buffer.idxmin() if not buffer.empty else pd.NaT,
                "hours_at_or_above_liquidation_barrier": int(history[TOUCHED].sum()),
            }
        )

    return summary


def main(lookback_days: int = 30) -> None:
    results_dir, _ = DYNAMIC_RUNS[lookback_days]
    market = load_market()
    split = market.index[0] + pd.DateOffset(months=6)
    latest_train = market.loc[market.index < split]
    latest_test = market.loc[market.index >= split].copy()
    candles = read_hourly(SNAPSHOT).reindex(latest_test.index)
    if not np.allclose(candles[PRICE], latest_test[PRICE], rtol=0, atol=1e-10):
        raise ValueError("Hourly candle opens disagree with link_hourly_2026-12-12.csv.")
    latest_test[HIGH] = candles[HIGH]

    stress_train = read_hourly(STRESS_RESULTS / "train_market.csv")
    stress_test = read_hourly(STRESS_RESULTS / "test_market.csv")
    rows = []
    for name, train, test, reference_dir in (
        ("latest", latest_train, latest_test, LATEST_RESULTS),
        ("stress", stress_train, stress_test, STRESS_RESULTS),
    ):
        if not (np.isfinite(test[HIGH]) & test[HIGH].ge(test[PRICE])).all():
            raise ValueError(f"Missing or invalid candle highs in {name} Test.")
        rows.extend(
            run_comparison(
                name, train, test, reference_dir,
                lookback_days=lookback_days, output=results_dir / name,
            )
        )
    metrics = pd.DataFrame(rows)
    save_csv(metrics, results_dir / "metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lookback-days", type=int, choices=DYNAMIC_RUNS, default=30)
    main(parser.parse_args().lookback_days)
