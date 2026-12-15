"""Plot UCI regret and learning diagnostics for MNL, Gaussian MDM and MMM."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib import __version__ as matplotlib_version, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, StrMethodFormatter

from .plot_results import (
    HORIZONS, PLOT_STYLE, plot_model, read_means, save_figure, style_axis, write_plot_set,
)


MODELS = ("mnl", "gaussian", "mmm")
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"
REGRET_STEM = "uci_regret_mnl_gaussian_mmm"
TRACE_STEM = "uci_beta_price_mnl_gaussian_mmm_two_panel"
LOG_BINS = 1_800
TRACE_PANELS = (
    ("mean_beta", 1, r"(a) Price sensitivity $\beta_t$", r"Mean estimate $\beta_t$"),
    ("mean_price_rmse", HORIZONS[0], "(b) Price error", "Mean price RMSE"),
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_config(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_regret(results_dir, diagnostics_dir):
    summary = results_dir / "regret_summary.csv"
    means = read_means(summary)
    series = {model: means[model] for model in MODELS}
    with rc_context(PLOT_STYLE):
        coefficient = write_plot_set(
            results_dir, REGRET_STEM, "UCI Car Evaluation", series,
            panels_by_name={"two_panel": (1, 2)},
        )
    write_config(diagnostics_dir / "regret_plot_config.json", {
        "models": MODELS,
        "summary_sha256": sha256(summary),
        "reference_definition": "Mean across the three plotted models at T=10000 divided by sqrt(10000)",
        "reference_coefficient": coefficient,
        "matplotlib": matplotlib_version,
    })
    return coefficient


def read_traces(trace_path):
    with np.load(trace_path, allow_pickle=False) as archive:
        models = list(archive["models"])
        if len(models) != len(MODELS) or set(models) != set(MODELS):
            raise ValueError(f"Expected traces for {', '.join(MODELS)}")
        traces = {metric: archive[metric] for metric, *_ in TRACE_PANELS}
        beta_star = float(archive["beta_star"].item())
    if not np.isfinite(beta_star) or beta_star <= 0.0:
        raise ValueError("The reference price sensitivity must be finite and positive")
    model_order = [models.index(model) for model in MODELS]
    for metric, first, *_ in TRACE_PANELS:
        matrix = traces[metric]
        if matrix.shape != (len(MODELS), HORIZONS[-1]):
            raise ValueError(f"Expected {HORIZONS[-1]} periods per model for {metric}")
        shown = matrix[model_order, first - 1:]
        if not np.isfinite(shown).all() or np.any(shown <= 0):
            raise ValueError(f"The log scale requires finite positive values for {metric}")
        traces[metric] = shown
    return traces, beta_star


def display_points(values, first):
    """Keep the first, minimum, maximum and last periods in each log-time bin."""
    last = first + len(values) - 1
    if len(values) <= LOG_BINS:
        return np.arange(first, last + 1), values
    edges = np.geomspace(first, last, LOG_BINS + 1)
    starts = np.ceil(edges[:-1]).astype(np.int64) - first
    bounds = np.unique(np.concatenate(([0], starts, [len(values)])))
    indices = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
        window = values[start:stop]
        indices.extend(sorted({start, start + np.argmin(window), start + np.argmax(window), stop - 1}))
    indices = np.asarray(indices, dtype=np.int64)
    return indices + first, values[indices]


def draw_trace(axis, series, first, title, ylabel, *, beta_star=None):
    last = HORIZONS[-1]
    style_axis(axis, first, last, r"Time period $t$", ylabel, x_ticks=8)
    axis.set_yscale("log")
    axis.set_title(title, loc="left")
    if beta_star is not None:
        # Choose readable values even when the log-scaled view spans less than a decade.
        axis.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=(1, 2, 2.5, 5, 10)))
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
    for model, (periods, values) in series.items():
        marker_periods = np.geomspace(first, last, 11)
        markers = np.unique(np.searchsorted(periods, marker_periods).clip(max=len(periods) - 1)).tolist()
        plot_model(axis, model, periods, values, markevery=markers)
    if beta_star is not None:
        axis.axhline(beta_star, color="#454A51", linestyle="--", linewidth=1.5,
                     label=rf"$\beta^*={beta_star:g}$", zorder=2)
        ticks = axis.get_yticks()
        if not np.any(np.isclose(ticks, beta_star)):
            axis.yaxis.set_major_locator(FixedLocator(np.union1d(ticks, [beta_star])))
    axis.legend(loc="best", frameon=False, handlelength=3.0, fontsize=9)


def write_diagnostics(results_dir, diagnostics_dir, trace_path):
    traces, beta_star = read_traces(trace_path)
    points = {}
    for metric, first, *_ in TRACE_PANELS:
        points[metric] = {model: display_points(values, first)
                          for model, values in zip(MODELS, traces[metric], strict=True)}
    with rc_context({**PLOT_STYLE, "path.simplify": False}):
        figure = Figure(figsize=(12.2, 4.65), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle("UCI Car Evaluation", fontsize=14, fontweight="semibold")
        for axis, (metric, first, title, ylabel) in zip(figure.subplots(1, 2), TRACE_PANELS, strict=True):
            reference = beta_star if metric == "mean_beta" else None
            draw_trace(axis, points[metric], first, title, ylabel, beta_star=reference)
        save_figure(figure, results_dir, TRACE_STEM)

    points_path = diagnostics_dir / "plot_points.csv"
    temporary = points_path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["metric", "model", "t", "mean"])
        for metric, series in points.items():
            for model, (periods, values) in series.items():
                writer.writerows((metric, model, period, value)
                                 for period, value in zip(periods, values, strict=True))
    temporary.replace(points_path)
    write_config(diagnostics_dir / "plot_config.json", {
        "models": MODELS,
        "mean_trajectories_sha256": sha256(trace_path),
        "plotted_points_sha256": sha256(points_path),
        "beta_star": beta_star,
        "panels": {metric: {"first_t": first, "last_t": HORIZONS[-1]} for metric, first, *_ in TRACE_PANELS},
        "axis_scales": {"x": "log", "y": "log"},
        "log_bins": LOG_BINS,
        "point_selection": "Keep exact first, minimum, maximum and last period values per log-time bin in period order",
        "matplotlib": matplotlib_version,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("regret", "diagnostics"), help="Choose a two-panel figure")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS,
                        help="Figure output directory. Also supplies regret_summary.csv for regret.")
    parser.add_argument("--traces", type=Path, help="Use the selected mean trajectory NPZ for diagnostics")
    args = parser.parse_args()
    diagnostics_dir = args.results_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    if args.figure == "regret":
        coefficient = write_regret(args.results_dir, diagnostics_dir)
        print(f"Square-root reference coefficient C = {coefficient:.12g}")
    else:
        trace_path = args.traces or diagnostics_dir / ".runtime" / "mean_trajectories.npz"
        write_diagnostics(args.results_dir, diagnostics_dir, trace_path)
        print(f"Saved {TRACE_STEM} in {args.results_dir}")


if __name__ == "__main__":
    main()
