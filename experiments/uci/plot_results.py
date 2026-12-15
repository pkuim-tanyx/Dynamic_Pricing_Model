"""Export the UCI regret comparison and separate model figures in PNG and EPS."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from matplotlib import __version__ as matplotlib_version, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter, StrMethodFormatter


HORIZONS = tuple(range(10_000, 1_000_001, 49_500))
REPETITIONS = 20
STYLES = {
    "mnl": ("MNL", "#0072B2", "o", "-"),
    "logistic": ("MDM + Logistic", "#D55E00", "s", "--"),
    "gumbel": ("MDM + Gumbel", "#007F64", "^", "-."),
    "gaussian": ("MDM + Gaussian", "#803D93", "D", ":"),
    "mmm": ("MMM", "#A36300", "P", (0, (6, 2, 1, 2, 1, 2))),
}
PANELS = {"two_panel": (1, 2), "panel1": (1,), "panel2": (2,)}
PLOT_STYLE = {"ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10}


def read_means(summary_path):
    means = {model: {} for model in STYLES}
    with summary_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            model, horizon = row["model"], int(row["T"])
            mean = float(row["mean_regret"])
            if model not in means or horizon not in HORIZONS or horizon in means[model]:
                raise ValueError(f"Unexpected or duplicate record for {model} at T={horizon}")
            if int(row["replicates"]) != REPETITIONS or not math.isfinite(mean) or mean <= 0:
                raise ValueError(f"Expected {REPETITIONS} replicates and a positive mean for {model} at T={horizon}")
            means[model][horizon] = mean
    for model, values in means.items():
        if set(values) != set(HORIZONS):
            raise ValueError(f"Missing plot horizons for {model}: {sorted(set(HORIZONS) - values.keys())}")
    return {model: [grid[horizon] for horizon in HORIZONS] for model, grid in means.items()}


def style_axis(axis, first, last, xlabel, ylabel, x_ticks=4):
    axis.set_xscale("log")
    axis.set_xlim(first / 1.08, last * 1.08)
    axis.xaxis.set_major_locator(LogLocator(base=10, numticks=x_ticks))
    axis.xaxis.set_major_formatter(LogFormatterMathtext())
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#E3E6EB", linewidth=0.75)
    axis.set_axisbelow(True)


def plot_model(axis, model, periods, values, *, markevery=None):
    name, color, marker, linestyle = STYLES[model]
    axis.plot(periods, values, color=color, marker=marker, linestyle=linestyle,
              linewidth=1.65, markersize=4.0, markerfacecolor="white",
              markeredgewidth=1.05, markevery=markevery, label=name, zorder=3)


def draw_panel(axis, series, panel, reference_c):
    first, last = HORIZONS[0], HORIZONS[-1]
    style_axis(axis, first, last, "Horizon $T$", r"Mean cumulative regret $\mathrm{Reg}(T)$")
    for model, values in series.items():
        plot_model(axis, model, HORIZONS, values)
    if panel == 1:
        axis.set_title("(a) Linear regret scale", loc="left")
        axis.set_ylim(bottom=0)
    else:
        axis.set_title("(b) Log regret scale", loc="left")
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0), numticks=12))
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.plot((first, last), (reference_c * math.sqrt(first), reference_c * math.sqrt(last)),
                  color="#454A51", linestyle=(0, (2, 2)), linewidth=1.5,
                  label=rf"$C\sqrt{{T}}\; (C={reference_c:.2f})$", zorder=2)
    axis.legend(loc="best", frameon=False, handlelength=3.0, fontsize=9)


def save_figure(figure, output_dir, stem):
    for extension in ("png", "eps"):
        target = output_dir / f"{stem}.{extension}"
        temporary = target.with_suffix(".partial")
        figure.savefig(temporary, dpi=300, format=extension)
        temporary.replace(target)


def write_plot_set(output_dir, stem, title, series, *, panels_by_name=PANELS):
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_c = math.fsum(values[0] for values in series.values()) / (len(series) * math.sqrt(HORIZONS[0]))
    for name, panels in panels_by_name.items():
        figure = Figure(figsize=(6.1 * len(panels), 4.65), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(title, fontsize=14, fontweight="semibold")
        axes = figure.subplots(1, len(panels), squeeze=False)[0]
        for axis, panel in zip(axes, panels, strict=True):
            draw_panel(axis, series, panel, reference_c)
        save_figure(figure, output_dir, f"{stem}_{name}")
    return reference_c


def write_plots(summary_path, output_dir):
    means = read_means(summary_path)
    with rc_context(PLOT_STYLE):
        constants = {"comparison": write_plot_set(output_dir, "uci_regret", "UCI Car Evaluation", means)}
        for model, style in STYLES.items():
            constants[model] = write_plot_set(
                output_dir / "figures" / model, f"uci_{model}_regret",
                f"UCI Car Evaluation · {style[0]}", {model: means[model]},
            )
    plot_config = {
        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "reference_definition": "Mean across the plotted series at T=10000, divided by sqrt(10000)",
        "reference_coefficients": constants, "matplotlib": matplotlib_version,
    }
    (output_dir / "plot_config.json").write_text(json.dumps(plot_config, indent=2) + "\n", encoding="utf-8")
    return constants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="The complete regret_summary.csv")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the summary's directory")
    args = parser.parse_args()
    constants = write_plots(args.summary, args.output_dir or args.summary.parent)
    print("Square-root reference coefficients")
    for series, reference_c in constants.items():
        print(f"{series}: {reference_c:.12g}")


if __name__ == "__main__":
    main()
