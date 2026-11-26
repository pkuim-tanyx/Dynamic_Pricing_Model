"""Export checkpoint regret and draw the three-panel MNL experiment figure."""

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray


def write_report(
    output_dir: Path,
    horizons: NDArray[np.integer],
    regrets_by_dimension: Mapping[int, NDArray[np.floating]],
) -> None:
    """Write each repetition, checkpoint summaries, and PNG and PDF figures.

    Each input array has one row per repetition and one column per horizon.
    The square-root reference in each panel passes through its first mean.
    """
    if (
        horizons.ndim != 1
        or not np.issubdtype(horizons.dtype, np.integer)
        or not horizons.size
        or np.any(horizons <= 0)
        or np.any(horizons[1:] <= horizons[:-1])
    ):
        raise ValueError("Horizons must be positive, strictly increasing integers")
    dimensions = (2, 10, 50)
    if regrets_by_dimension.keys() != set(dimensions):
        raise ValueError("Checkpoint data must contain d=2, d=10, and d=50")
    for dimension, regrets in regrets_by_dimension.items():
        if (
            regrets.ndim != 2
            or not regrets.shape[0]
            or regrets.shape[1] != horizons.size
            or not np.isfinite(regrets).all()
        ):
            raise ValueError(f"Invalid checkpoint regret array for d={dimension}")
        if np.any(regrets < -1e-10) or np.any(np.diff(regrets, axis=1) < -1e-10):
            raise ValueError(f"Cumulative regret must be nonnegative and increasing for d={dimension}")
    if len({regrets.shape[0] for regrets in regrets_by_dimension.values()}) != 1:
        raise ValueError("The number of repetitions must agree across dimensions")

    output_dir.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(12.0, 3.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(dimensions), squeeze=False)[0]
    reference_horizons = np.geomspace(horizons[0], horizons[-1], num=201)
    figure.supxlabel("Horizon $T$")

    with (
        (output_dir / "regret_runs.csv").open("w", newline="", encoding="utf-8") as raw_file,
        (output_dir / "regret_summary.csv").open("w", newline="", encoding="utf-8") as summary_file,
    ):
        raw = csv.writer(raw_file, lineterminator="\n")
        summary = csv.writer(summary_file, lineterminator="\n")
        raw.writerow(("d", "repeat", "T", "cumulative_regret"))
        summary.writerow(
            ("d", "T", "repeats", "mean_regret", "sample_sd", "standard_error",
             "reference_c", "reference_regret")
        )

        for axis, dimension in zip(axes, dimensions, strict=True):
            regrets = regrets_by_dimension[dimension]
            repeats = regrets.shape[0]
            means = regrets.mean(axis=0)
            reference_c = means[0] / np.sqrt(horizons[0])
            if repeats > 1:
                sample_sd = regrets.std(axis=0, ddof=1)
                standard_error = sample_sd / np.sqrt(repeats)
            else:
                sample_sd = standard_error = [None] * horizons.size

            for repeat, run in enumerate(regrets, start=1):
                raw.writerows(
                    (dimension, repeat, horizon, value)
                    for horizon, value in zip(horizons, run, strict=True)
                )
            summary.writerows(
                (dimension, horizon, repeats, mean, sd, se, reference_c, reference)
                for horizon, mean, sd, se, reference in zip(
                    horizons, means, sample_sd, standard_error,
                    reference_c * np.sqrt(horizons), strict=True
                )
            )

            axis.set_title(f"$d={dimension}$", pad=9)
            axis.set_xscale("log")
            if horizons[0] < horizons[-1]:
                axis.set_xlim(horizons[0] / 1.08, horizons[-1] * 1.08)
            axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#50565c")
            axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
            axis.set_axisbelow(True)
            axis.plot(
                reference_horizons,
                reference_c * np.sqrt(reference_horizons),
                color="#a54813",
                linestyle="--",
                linewidth=1.6,
                label=r"$C\sqrt{T}$",
            )
            axis.plot(
                horizons,
                means,
                color="#154e78",
                marker="o",
                markersize=3.3,
                linewidth=1.5,
                label="Mean cumulative regret",
            )
            axis.set_ylim(bottom=0)

    axes[0].set_ylabel(r"Cumulative regret $\mathrm{Reg}(T)$")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="outside upper center", ncols=2, frameon=False)
    figure.savefig(output_dir / "mnl_regret.png", dpi=300)
    figure.savefig(output_dir / "mnl_regret.pdf", metadata={"CreationDate": None})
