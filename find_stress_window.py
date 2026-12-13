"""Find and backtest the LINK window with the strongest relative hourly spike."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from fractal.core.base import Observation
from fractal.core.entities.protocols.hyperliquid import HyperliquidGlobalState
from fractal.core.entities.protocols.uniswap_v3_spot import UniswapV3SpotGlobalState
from fractal.loaders.binance import BinanceFundingLoader, BinanceSpotPriceLoader
from fractal.strategies.hyperliquid_basis import HyperliquidBasisParams
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from calibrate_leverage import calibrate_hyperliquid_basis
from collect_link import AAVE, FUNDING, HALF_HOUR, PRICE, SYMBOL, load_aave
from main import INITIAL_CAPITAL, LIQUIDATIONS, BacktestBasis, print_summary, run_aave, run_basis, summarize
from plot_backtests import plot_backtests


END = pd.Timestamp("2026-12-13T00:00:00Z")
START = END - pd.DateOffset(years=4)
RESULTS = Path(__file__).with_name("stress_window_results")
SNAPSHOT = RESULTS / "link_4_years.csv"
HIGH = "high_usdt"
BINANCE_SPOT_HALT = pd.Timestamp("2023-03-24T13:00:00Z")
LIQ_PRICE = "short_liquidation_price_usdt"
TOUCHED = "spot_high_touched_liquidation_price"


def save_csv(frame: pd.DataFrame, path: Path, *, index: bool = True) -> None:
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            frame.to_csv(temporary, index=index, date_format="%Y-%m-%dT%H:%M:%SZ", lineterminator="\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def hourly_rates(rows: list[dict], timestamp: str, value: str) -> pd.Series:
    rates = pd.DataFrame(rows, columns=[timestamp, value]).dropna()
    rates.index = pd.to_datetime(rates[timestamp], utc=True, format="mixed")
    rates = rates.sort_index(kind="stable")
    rates.index = (rates.index + HALF_HOUR).floor("h")
    return rates.loc[~rates.index.duplicated(keep="last"), value].astype(float)


def load_four_years() -> pd.DataFrame:
    hours = pd.date_range(START, END, freq="h", inclusive="left", name="time")
    if SNAPSHOT.exists():
        market = pd.read_csv(SNAPSHOT, index_col="time")
        market.index = pd.to_datetime(market.index, utc=True)
    else:
        start = START.to_pydatetime()
        last_ms = (END - pd.Timedelta(milliseconds=1)).to_pydatetime()
        candles = BinanceSpotPriceLoader(
            SYMBOL, interval="1h", start_time=start, end_time=last_ms
        ).get_klines()
        prices = (
            pd.DataFrame(candles)
            .set_index("openTime")[["open", "high"]]
            .rename(columns={"open": PRICE, "high": HIGH})
        )
        funding = BinanceFundingLoader(
            SYMBOL, start_time=start - HALF_HOUR, end_time=last_ms
        ).get_funding_rates()
        settlements = hourly_rates(funding, "fundingTime", "fundingRate")
        supply_apy = hourly_rates(load_aave(), "timestamp", "apyBase") / 100
        market = prices.reindex(hours)
        market[FUNDING] = settlements.reindex(hours, fill_value=0.0)
        market[AAVE] = supply_apy.reindex(hours, method="ffill")
        if market[FUNDING].eq(0).all() or supply_apy.empty:
            raise ValueError("Missing Binance funding or DeFiLlama yield history.")
        validate_market(market, hours)
        save_csv(market, SNAPSHOT)
    validate_market(market, hours)
    return market


def validate_market(market: pd.DataFrame, hours: pd.DatetimeIndex) -> None:
    # Binance spot was halted at this hour. Preserve the absent candle.
    trading = market.drop(index=BINANCE_SPOT_HALT)
    if not market.index.equals(hours) or not np.isfinite(trading[[PRICE, HIGH]]).all().all():
        raise ValueError("Expected a continuous UTC series with valid spot and funding data.")
    if not np.isfinite(market[FUNDING]).all():
        raise ValueError("Invalid funding history.")
    if (market[PRICE] <= 0).any() or (market[HIGH] < market[PRICE]).any():
        raise ValueError("Invalid spot candle prices.")
    observed_apy = market[AAVE].dropna()
    if observed_apy.empty or not np.isfinite(observed_apy).all() or (observed_apy <= -1).any():
        raise ValueError("Invalid Aave supply APY.")


def rank_windows(prices: pd.Series, end: pd.Timestamp) -> pd.DataFrame:
    """Score every feasible hourly start with adjacent calendar-month splits."""
    hours = prices.index
    train_ends = hours + pd.DateOffset(months=6)
    test_ends = train_ends + pd.DateOffset(months=12)
    changes = prices.pct_change().to_numpy()
    train_end_positions = hours.searchsorted(train_ends)
    test_end_positions = hours.searchsorted(test_ends)
    candidates = []
    for start in np.flatnonzero(test_ends <= end):
        middle = train_end_positions[start]
        stop = test_end_positions[start]
        # Both prices used for an hourly return must belong to its own split.
        train_peak = start + 1 + np.nanargmax(changes[start + 1:middle])
        test_peak = middle + 1 + np.nanargmax(changes[middle + 1:stop])
        train_growth, test_growth = changes[train_peak], changes[test_peak]
        if train_growth > 0:
            candidates.append(
                {
                    "train_start": hours[start],
                    "test_start": hours[middle],
                    "test_end_exclusive": test_ends[start],
                    "train_max_hourly_growth": train_growth,
                    "test_max_hourly_growth": test_growth,
                    "train_peak_time": hours[train_peak],
                    "test_peak_time": hours[test_peak],
                    "growth_ratio": test_growth / train_growth,
                }
            )
    if not candidates:
        raise ValueError("No complete train and test windows with positive Train peak growth.")
    return pd.DataFrame(candidates).sort_values("growth_ratio", ascending=False, kind="stable")


def audit_liquidation(
    market: pd.DataFrame, params: HyperliquidBasisParams, *, rebalance: bool
) -> pd.DataFrame:
    """Compare each spot high with the short barrier after that hour's actions."""
    strategy = BacktestBasis(params, rebalance=rebalance)
    hedge = strategy.get_entity("HEDGE")
    records = []
    for timestamp, price, high, funding in market[[PRICE, HIGH, FUNDING]].itertuples():
        strategy.step(
            Observation(
                timestamp=timestamp,
                states={
                    "HEDGE": HyperliquidGlobalState(mark_price=price, funding_rate=funding),
                    "SPOT": UniswapV3SpotGlobalState(price=price),
                },
            )
        )
        barrier = hedge.liquidation_price
        records.append((price, high, barrier, high >= barrier, strategy.liquidated_this_hour))
    columns = [PRICE, HIGH, LIQ_PRICE, TOUCHED, LIQUIDATIONS]
    return pd.DataFrame(records, index=market.index, columns=columns)


def plot_selected_market(train: pd.DataFrame, test: pd.DataFrame, selected: pd.Series) -> Path:
    figure = Figure(figsize=(11, 7), layout="constrained", facecolor="white")
    price_ax, change_ax = figure.subplots(2, sharex=True, height_ratios=[3, 2])
    returns = {}
    for label, data, color in (("Train", train, "#2859a3"), ("Test", test, "#a74c24")):
        growth = data[PRICE].pct_change()
        returns[label] = growth
        price_ax.plot(data.index, data[PRICE], color=color, linewidth=1.3, label=label)
        change_ax.plot(data.index, growth, color=color, linewidth=0.65, alpha=0.75)

    for label, color in (("Train", "#2859a3"), ("Test", "#a74c24")):
        peak = selected[f"{label.lower()}_peak_time"]
        rise = returns[label].loc[peak]
        change_ax.scatter(peak, rise, s=30, color=color, zorder=4)
        date = peak.strftime("%d.%m.%Y %H:%M")
        change_ax.annotate(
            f"{label}  +{rise:.2%}\n{date} UTC",
            xy=(peak, rise), xytext=(8, 0), textcoords="offset points",
            color=color, fontsize=9, va="center",
        )

    figure.suptitle(
        f"LINK/USDT · Рост на Test в {selected['growth_ratio']:.2f} раза выше максимума Train",
        fontsize=16, fontweight="bold",
    )
    price_ax.set_ylabel("Цена открытия, USDT")
    price_ax.legend(loc="upper left", ncols=2, frameon=False)
    change_ax.set_ylabel("Доходность за час")
    change_ax.set_xlabel("Время, UTC")
    change_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    locator = AutoDateLocator()
    change_ax.xaxis.set_major_locator(locator)
    change_ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    for axis in (price_ax, change_ax):
        axis.axvline(test.index[0], color="#627180", linestyle="--", linewidth=1)
        axis.grid(axis="y", color="#dce4e9", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    path = RESULTS / "selected_window.png"
    figure.savefig(path, dpi=170)
    return path


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    market = load_four_years()
    ranking = rank_windows(market[PRICE], END)
    selected = ranking.iloc[0]
    save_csv(ranking, RESULTS / "window_ranking.csv", index=False)
    print(f"Scanned {len(ranking):,} candidate starts on {len(market):,} hourly bars.")
    print(f"First Aave observation: {market[AAVE].first_valid_index()}")
    print(selected.to_string())

    # If the chosen period includes the halt, mark portfolios at the last
    # quote during that hour. Ranking and high checks still use observed prices.
    simulation_market = market.assign(**{PRICE: market[PRICE].ffill()})
    train = simulation_market.loc[
        (market.index >= selected.train_start) & (market.index < selected.test_start)
    ]
    test = simulation_market.loc[
        (market.index >= selected.test_start) & (market.index < selected.test_end_exclusive)
    ]
    thresholds = calibrate_hyperliquid_basis(train[PRICE], train[FUNDING], equity=INITIAL_CAPITAL)
    params = HyperliquidBasisParams(INITIAL_BALANCE=INITIAL_CAPITAL, **thresholds)
    save_csv(pd.DataFrame([params.__dict__]), RESULTS / "parameters.csv", index=False)
    print(params)

    metrics = []
    for split, window in (("Train", train), ("Test", test)):
        prefix = split.lower()
        save_csv(window, RESULTS / f"{prefix}_market.csv")
        for label, filename, rebalance in (
            ("HyperliquidBasis", "hyperliquid_basis", True),
            ("Static TARGET", "static_target", False),
        ):
            history = run_basis(window, params, rebalance=rebalance)
            save_csv(history, RESULTS / f"{prefix}_{filename}.csv")
            metrics.append((split, label, summarize(history)))
            audit = audit_liquidation(window, params, rebalance=rebalance)
            if not audit[LIQUIDATIONS].eq(history[LIQUIDATIONS].astype(bool)).all():
                raise RuntimeError("Liquidation diagnostics disagree with the original backtest.")
            save_csv(audit, RESULTS / f"{prefix}_{filename}_liquidation.csv")
            print(
                f"{split} {label}: {history[LIQUIDATIONS].sum()} simulated liquidations, "
                f"{audit[TOUCHED].sum()} hourly highs at or over the barrier."
            )
        # Before the first published rate, keep the benchmark capital in cash.
        missing_apy = window[AAVE].isna().sum()
        if missing_apy:
            print(f"{split} Aave: cash held for {missing_apy} hours before published APY.")
        aave = run_aave(window[AAVE].fillna(0.0))
        save_csv(aave, RESULTS / f"{prefix}_aave_v3_usdc.csv")
        metrics.append((split, "Aave V3 USDC", summarize(aave)))

    summary = pd.DataFrame([{"split": split, "strategy": name, **row} for split, name, row in metrics])
    save_csv(summary, RESULTS / "metrics.csv", index=False)
    for chart in [plot_selected_market(train, test, selected), *plot_backtests(RESULTS)]:
        print(chart)
    print_summary(metrics)


if __name__ == "__main__":
    main()
