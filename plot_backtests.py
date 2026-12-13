"""Render the hourly capital and drawdown series saved by main.py."""

from pathlib import Path

import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

from main import CAPITAL, INITIAL_CAPITAL, LIQUIDATIONS, RESULTS


STRATEGIES = (
    ("hyperliquid_basis", "HyperliquidBasis", "#14604e", "-"),
    ("static_target", "Статический TARGET", "#aa422d", "--"),
    ("aave_v3_usdc", "Aave V3 USDC", "#2859a3", "-."),
)


def plot_backtests(
    results_dir: Path = RESULTS,
    *,
    splits: tuple[str, ...] = ("train", "test"),
    reference_strategies: tuple[tuple[str, str, str, str], ...] = STRATEGIES,
    reference_overlays: tuple[tuple[Path, tuple[str, str, str, str]], ...] = (),
    extra_strategies: tuple[tuple[str, str, str, str], ...] = (),
    output_dir: Path | None = None,
    chart_suffix: str = "",
) -> list[Path]:
    """Save one PNG per split and return the paths to the generated plots."""
    output_dir = results_dir if output_dir is None else output_dir
    sources = [(results_dir, style) for style in reference_strategies]
    sources.extend(reference_overlays)
    sources.extend((output_dir, style) for style in extra_strategies)
    paths = []
    for split in splits:
        figure = Figure(figsize=(11, 7), layout="constrained", facecolor="white")
        capital_ax, drawdown_ax = figure.subplots(2, sharex=True, height_ratios=[2, 1])
        for history_dir, (filename, label, color, linestyle) in sources:
            history = pd.read_csv(history_dir / f"{split}_{filename}.csv", index_col="time")
            history.index = pd.to_datetime(history.index, utc=True)
            capital = history[CAPITAL]
            drawdown = capital / capital.cummax().clip(lower=INITIAL_CAPITAL) - 1
            style = {"color": color, "linestyle": linestyle, "linewidth": 1.6}
            capital_ax.plot(capital.index, capital, label=label, **style)
            drawdown_ax.plot(drawdown.index, drawdown, **style)

            for timestamp, value in capital[history[LIQUIDATIONS].gt(0)].items():
                capital_ax.scatter(timestamp, value, color=color, marker="X", s=65, zorder=4)
                capital_ax.annotate(
                    "Ликвидация шорта",
                    xy=(timestamp, value),
                    xytext=(12, 22),
                    textcoords="offset points",
                    color=color,
                    fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": color},
                )

        title = "LINK и Aave V3 USDC" if reference_strategies else "LINK · Динамические коридоры плеча"
        figure.suptitle(f"{title} · {split.title()}", fontsize=19, fontweight="bold")
        capital_ax.axhline(INITIAL_CAPITAL, color="#627180", linestyle=":", linewidth=1)
        capital_ax.set_ylabel("Капитал, USD")
        capital_ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "\u202f"))
        )
        capital_ax.legend(loc="upper left", ncols=3, frameon=False)
        drawdown_ax.set_ylabel("Просадка")
        drawdown_ax.set_xlabel("Время, UTC")
        drawdown_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

        date_locator = AutoDateLocator(minticks=5, maxticks=10)
        drawdown_ax.xaxis.set_major_locator(date_locator)
        drawdown_ax.xaxis.set_major_formatter(ConciseDateFormatter(date_locator))
        for axis in (capital_ax, drawdown_ax):
            axis.grid(axis="y", color="#dce4e9", linewidth=0.8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["bottom", "left"]].set_color("#a9b5be")
            axis.margins(x=0.02)

        path = output_dir / f"{split}_capital_drawdown{chart_suffix}.png"
        figure.savefig(path, dpi=170)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for chart in plot_backtests():
        print(chart)
