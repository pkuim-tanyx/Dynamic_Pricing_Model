"""Export linear- and log-regret panels from the saved MNL checkpoint summary."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, ScalarFormatter


STYLES = {
    2: ("#0072b2", "o", "-"),
    10: ("#d55e00", "s", "--"),
    50: ("#007f5f", "^", "-."),
}


def write_combined_plot(summary_path: Path, output_dir: Path) -> None:
    """Export the paired figure and both standalone panels in PNG and vector EPS."""
    series = {dimension: {} for dimension in STYLES}
    with summary_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            dimension, horizon = int(row["d"]), int(row["T"])
            mean = float(row["mean_regret"])
            if dimension not in series or horizon <= 0 or horizon in series[dimension]:
                raise ValueError(f"Invalid summary record for d={dimension}, T={horizon}")
            if not np.isfinite(mean) or mean <= 0:
                raise ValueError(f"Log regret requires a finite positive mean for d={dimension}, T={horizon}")
            series[dimension][horizon] = mean

    horizons = sorted(series[2])
    if len(horizons) < 2 or any(sorted(values) != horizons for values in series.values()):
        raise ValueError("The three dimensions must share at least two horizons")

    means = {dimension: [values[horizon] for horizon in horizons] for dimension, values in series.items()}
    reference_c = np.mean([values[0] for values in means.values()]) / np.sqrt(horizons[0])
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, panels in (
        ("mnl_regret_two_panel", (1, 2)),
        ("mnl_regret_panel1", (1,)),
        ("mnl_regret_panel2", (2,)),
    ):
        figure = Figure(figsize=(6.2 * len(panels), 4.4), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, len(panels), squeeze=False)[0]
        for axis, panel in zip(axes, panels, strict=True):
            _draw_panel(axis, horizons, means, panel, reference_c)
        figure.savefig(output_dir / f"{name}.png", dpi=300)
        with rc_context({"ps.fonttype": 42}):
            figure.savefig(output_dir / f"{name}.eps")


def _draw_panel(axis, horizons, means, panel, reference_c):
    first, last = horizons[0], horizons[-1]
    axis.set_xscale("log")
    axis.set_xlim(first / 1.08, last * 1.08)
    axis.set_xlabel("Horizon $T$")
    axis.set_ylabel(r"Mean cumulative regret $\mathrm{Reg}(T)$")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
    axis.set_axisbelow(True)

    for dimension, (color, marker, line_style) in STYLES.items():
        axis.plot(
            horizons, means[dimension],
            color=color, marker=marker, linestyle=line_style, linewidth=1.7,
            markersize=3.8, markerfacecolor="white", markeredgewidth=1.0,
            label=f"$d={dimension}$", zorder=3,
        )
    if panel == 1:
        axis.set_title("(a) Linear regret scale", loc="left")
        axis.set_ylim(bottom=0)
    else:
        axis.set_title("(b) Log regret scale", loc="left")
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.yaxis.set_major_formatter(ScalarFormatter())
        # Two endpoints suffice for a straight line of slope 1/2 on log-log axes.
        reference_horizons = np.array([first, last])
        axis.plot(
            reference_horizons, reference_c * np.sqrt(reference_horizons),
            color="#4b4f55", linestyle=":", linewidth=1.8,
            label=rf"$C\sqrt{{T}}\;(C={reference_c:.2f})$", zorder=2,
        )
    axis.legend(loc="upper left", frameon=False, handlelength=3.2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to regret_summary.csv")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the summary's directory")
    args = parser.parse_args()
    write_combined_plot(args.summary, args.output_dir or args.summary.parent)


if __name__ == "__main__":
    main()
