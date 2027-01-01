"""Draw the README charts.  Run:  python -m house_prices.charts"""

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from house_prices.clean import CLEAN_FILE, ROOT  # noqa: E402
from house_prices.train import CHOSEN, evaluate  # noqa: E402

INK, MUTED, GRID, BLUE, GRAY = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#b5b4ac"


def style(axis) -> None:
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.tick_params(length=0, colors=MUTED, labelsize=9)


def compare_models(comparison: dict) -> None:
    rows = sorted(comparison.items(), key=lambda item: -item[1]["median_error_pct"])
    figure, axis = plt.subplots(figsize=(7.5, 2.6), layout="constrained")
    values = [row["median_error_pct"] for _, row in rows]
    bars = axis.barh([name for name, _ in rows], values, height=0.55,
                     color=[BLUE if name == CHOSEN else GRAY for name, _ in rows])
    axis.bar_label(bars, [f"{value}%" for value in values], padding=5, color=INK, fontsize=10)
    style(axis)
    axis.tick_params(axis="y", labelsize=10, labelcolor=INK)
    axis.set_xticks([])
    axis.set_title("Typical error when comparing models (lower is better)", loc="left", fontsize=11, color=INK)
    figure.savefig(ROOT / "docs" / "models.png", dpi=160, facecolor="white")


def predicted_against_real(test: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharex=True, sharey=True, layout="constrained")
    for axis, (city, homes) in zip(axes, test.groupby("city")):
        axis.plot([0.1, 100], [0.1, 100], color=MUTED, linewidth=1, zorder=1)
        axis.scatter(homes["price"] / 1e7, homes["predicted"] / 1e7, s=16, color=BLUE, alpha=0.45, linewidths=0, zorder=2)
        axis.set(xscale="log", yscale="log", xlim=(0.15, 100), ylim=(0.15, 100), aspect="equal")
        axis.set_xticks([1, 10, 100], ["1", "10", "100"])
        axis.set_yticks([1, 10, 100], ["1", "10", "100"])
        axis.minorticks_off()
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.set_title(city, fontsize=11, color=INK)
        style(axis)
    axes[0].set_ylabel("Estimated price (crore)", color=MUTED, fontsize=9)
    figure.supxlabel("Real asking price (crore). Homes on the line were estimated exactly.", color=MUTED, fontsize=9)
    figure.savefig(ROOT / "docs" / "predictions.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    metrics, test_homes = evaluate(pd.read_csv(CLEAN_FILE))
    compare_models(metrics["comparison"])
    predicted_against_real(test_homes)
