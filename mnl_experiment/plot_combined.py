"""Draw the three MNL regret series from the saved checkpoint summary."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


STYLES = {
    2: ("#0072b2", "o", "-"),
    10: ("#d55e00", "s", "--"),
    50: ("#007f5f", "^", "-."),
}


def write_combined_plot(summary_path: Path, output_dir: Path) -> None:
    """Export PNG and vector EPS with a common square-root reference."""
    series = {dimension: {} for dimension in STYLES}
    with summary_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            dimension, horizon = int(row["d"]), int(row["T"])
            mean = float(row["mean_regret"])
            if (dimension not in series or horizon <= 0 or horizon in series[dimension]
                    or not np.isfinite(mean) or mean < 0):
                raise ValueError(f"Invalid summary record for d={dimension}, T={horizon}")
            series[dimension][horizon] = mean

    horizons = sorted(series[2])
    if len(horizons) < 2 or any(sorted(values) != horizons for values in series.values()):
        raise ValueError("The three dimensions must share at least two horizons")

    first, last = horizons[0], horizons[-1]
    reference_c = np.mean([values[first] for values in series.values()]) / np.sqrt(first)
    reference_horizons = np.geomspace(first, last, num=201)

    figure = Figure(figsize=(8.0, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set_xscale("log")
    axis.set_xlim(first / 1.08, last * 1.08)
    axis.set_xlabel("Horizon $T$")
    axis.set_ylabel(r"Mean cumulative regret $\mathrm{Reg}(T)$")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
    axis.set_axisbelow(True)

    for dimension, (color, marker, line_style) in STYLES.items():
        axis.plot(
            horizons, [series[dimension][horizon] for horizon in horizons],
            color=color, marker=marker, linestyle=line_style, linewidth=1.7,
            markersize=4.2, markerfacecolor="white", markeredgewidth=1.05,
            label=f"$d={dimension}$", zorder=3,
        )
    axis.plot(
        reference_horizons, reference_c * np.sqrt(reference_horizons),
        color="#4b4f55", linestyle=":", linewidth=1.8,
        label=rf"$C\sqrt{{T}}\;(C={reference_c:.2f})$", zorder=2,
    )
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left", frameon=False, handlelength=3.2)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "mnl_regret_combined.png", dpi=300)
    with rc_context({"ps.fonttype": 42}):
        figure.savefig(output_dir / "mnl_regret_combined.eps")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to regret_summary.csv")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the summary's directory")
    args = parser.parse_args()
    write_combined_plot(args.summary, args.output_dir or args.summary.parent)


if __name__ == "__main__":
    main()
