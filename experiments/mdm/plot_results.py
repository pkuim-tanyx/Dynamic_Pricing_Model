"""Export one MDM distribution's regret plot and its standalone panels."""

import argparse
import csv
import math
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, ScalarFormatter


DISTRIBUTION_TITLES = {"logistic": "Logistic", "gumbel": "Gumbel", "gaussian": "Gaussian"}
# Match the MNL and MMM experiments' styles for the three feature dimensions.
STYLES = {
    2: ("#0072b2", "o", "-"),
    10: ("#d55e00", "s", "--"),
    50: ("#007f5f", "^", "-."),
}
HORIZONS = tuple(range(10_000, 1_000_001, 49_500))
REPLICATES = 20
FIGURE_PANELS = {"two_panel": (1, 2), "panel1": (1,), "panel2": (2,)}


def read_means(summary_path: Path) -> dict[int, list[float]]:
    """Read one positive mean for every requested dimension and checkpoint."""
    series: dict[int, dict[int, float]] = {dimension: {} for dimension in STYLES}
    with summary_path.open(newline="", encoding="utf-8") as source:
        rows = csv.DictReader(source)
        required_columns = {"dimension", "horizon", "mean_regret", "replicates"}
        if not required_columns.issubset(rows.fieldnames or []):
            raise ValueError(f"Expected summary columns {sorted(required_columns)}")
        for row in rows:
            dimension = int(row["dimension"])
            horizon = int(row["horizon"])
            mean = float(row["mean_regret"])
            if dimension not in series or horizon not in HORIZONS:
                raise ValueError(f"Unexpected dimension or horizon for d={dimension}, T={horizon}")
            if horizon in series[dimension]:
                raise ValueError(f"Duplicate summary record for d={dimension}, T={horizon}")
            if int(row["replicates"]) != REPLICATES:
                raise ValueError(f"Expected {REPLICATES} replicates for d={dimension}, T={horizon}")
            if not math.isfinite(mean) or mean <= 0.0:
                raise ValueError(f"Log regret requires a finite positive mean for d={dimension}, T={horizon}")
            series[dimension][horizon] = mean

    for dimension, values in series.items():
        missing = sorted(set(HORIZONS) - values.keys())
        if missing:
            raise ValueError(f"Missing horizons for d={dimension}: {missing}")
    return {dimension: [values[horizon] for horizon in HORIZONS] for dimension, values in series.items()}


def draw_panel(axis, means: dict[int, list[float]], panel: int, reference_c: float) -> None:
    first, last = HORIZONS[0], HORIZONS[-1]
    axis.set_xscale("log")
    axis.set_xlim(first / 1.08, last * 1.08)
    axis.set_xlabel("Horizon $T$")
    axis.set_ylabel(r"Mean cumulative regret $\mathrm{Reg}(T)$")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
    axis.set_axisbelow(True)

    for dimension, (color, marker, line_style) in STYLES.items():
        axis.plot(
            HORIZONS, means[dimension],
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
        axis.plot(
            (first, last), (reference_c * math.sqrt(first), reference_c * math.sqrt(last)),
            color="#4b4f55", linestyle=":", linewidth=1.8,
            label=rf"$C\sqrt{{T}}\;(C={reference_c:.2f})$", zorder=2,
        )
    axis.legend(loc="upper left", frameon=False, handlelength=3.2)


def write_plots(distribution: str, summary_path: Path, output_dir: Path) -> float:
    """Export three figures in PNG and EPS and return the reference coefficient."""
    means = read_means(summary_path)
    # Use the MNL convention: match the mean across dimensions at T=10,000.
    reference_c = math.fsum(values[0] for values in means.values()) / (
        len(means) * math.sqrt(HORIZONS[0])
    )
    title = f"MDM with {DISTRIBUTION_TITLES[distribution]} marginals"
    base_paths = {name: output_dir / f"mdm_{distribution}_regret_{name}" for name in FIGURE_PANELS}
    for base_path in base_paths.values():
        for suffix in (".png", ".eps"):
            path = base_path.with_suffix(suffix)
            if path.exists():
                raise FileExistsError(f"Figure already exists: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, panels in FIGURE_PANELS.items():
        figure = Figure(figsize=(6.2 * len(panels), 4.6), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(title)
        axes = figure.subplots(1, len(panels), squeeze=False)[0]
        for axis, panel in zip(axes, panels, strict=True):
            draw_panel(axis, means, panel, reference_c)
        figure.savefig(base_paths[name].with_suffix(".png"), dpi=300)
        with rc_context({"ps.fonttype": 42}):
            figure.savefig(base_paths[name].with_suffix(".eps"))
    return reference_c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", choices=DISTRIBUTION_TITLES)
    parser.add_argument("summary", type=Path, help="Path to the aggregate regret CSV")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the summary's directory")
    args = parser.parse_args()
    reference_c = write_plots(args.distribution, args.summary, args.output_dir or args.summary.parent)
    print(f"Square-root reference coefficient C = {reference_c:.12g}")


if __name__ == "__main__":
    main()
