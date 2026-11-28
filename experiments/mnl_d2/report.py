"""Summarize the completed MNL d=2 runs and export the requested figures."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator, StrMethodFormatter

matplotlib.use("Agg")


HORIZONS = range(10_000, 1_000_001, 49_500)
REPLICATES = 20
FEATURE_STYLES = {
    "gaussian": ("Gaussian", "#0072B2", "-", "o"),
    "exponential": ("Exponential", "#D55E00", "--", "s"),
    "uniform": ("Uniform", "#009E73", "-.", "^"),
}


def summarize_runs(path):
    groups = {(feature, horizon): {} for feature in FEATURE_STYLES for horizon in HORIZONS}
    with path.open(newline="", encoding="utf-8") as source:
        runs = csv.DictReader(source)
        required_columns = {"feature", "horizon", "replicate", "seed", "regret"}
        if not required_columns.issubset(runs.fieldnames or []):
            raise ValueError(f"{path} must contain {', '.join(sorted(required_columns))}")
        for row in runs:
            key = row["feature"], int(row["horizon"])
            replicate = int(row["replicate"])
            regret = float(row["regret"])
            if key not in groups:
                raise ValueError(f"Unexpected feature/horizon in {path}: {key}")
            if replicate in groups[key]:
                raise ValueError(f"Duplicate replicate in {path}: {key}, {replicate}")
            if not math.isfinite(regret) or regret <= 0:
                raise ValueError(f"Invalid cumulative regret in {path}: {key}, {replicate}, {regret}")
            groups[key][replicate] = regret

    summary = []
    for (feature, horizon), values in groups.items():
        count = len(values)
        if count != REPLICATES:
            raise ValueError(f"Expected {REPLICATES} runs for {(feature, horizon)}, got {count}")
        sd = statistics.stdev(values.values())
        summary.append({
            "feature": feature,
            "horizon": horizon,
            "replicates": count,
            "mean_regret": statistics.mean(values.values()),
            "sd_regret": sd,
            "se_regret": sd / math.sqrt(count),
        })
    return summary


def draw_panel(ax, summary, reference_c, *, log_regret):
    ax.set_xscale("log")
    for feature, (label, color, linestyle, marker) in FEATURE_STYLES.items():
        series = [row for row in summary if row["feature"] == feature]
        ax.plot(
            [row["horizon"] for row in series],
            [row["mean_regret"] for row in series],
            label=label,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.5,
            linewidth=1.35,
            zorder=3,
        )
    if log_regret:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.plot(
            HORIZONS,
            [reference_c * math.sqrt(horizon) for horizon in HORIZONS],
            color="#555555",
            linestyle=":",
            label=rf"$C\sqrt{{T}}$ ($C={reference_c:.2f}$)",
            zorder=2,
        )

    ax.set_xlabel(r"Horizon $T$")
    ax.set_ylabel(r"Mean cumulative regret $\mathrm{Reg}(T)$")
    ax.set_xlim(HORIZONS[0] / 1.12, HORIZONS[-1] * 1.12)
    ax.xaxis.set_major_locator(FixedLocator([10_000, 30_000, 100_000, 300_000, 1_000_000]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#DADFE4", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", frameon=True, framealpha=1, edgecolor="#DADFE4")


def save_figure(figure, stem):
    figure.savefig(stem.with_suffix(".png"), dpi=220)
    figure.savefig(stem.with_suffix(".eps"))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory containing runs.csv")
    args = parser.parse_args()
    summary = summarize_runs(args.output_dir / "runs.csv")

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)

    gaussian_endpoint = next(
        row["mean_regret"] for row in summary
        if row["feature"] == "gaussian" and row["horizon"] == HORIZONS[-1]
    )
    reference_c = gaussian_endpoint / math.sqrt(HORIZONS[-1])
    reference = {
        "formula": "C * sqrt(horizon)",
        "scaling_rule": "Anchor the reference to the Gaussian mean cumulative regret at the final horizon.",
        "anchor_feature": "gaussian",
        "anchor_horizon": HORIZONS[-1],
        "anchor_mean_regret": gaussian_endpoint,
        "C": reference_c,
    }
    (args.output_dir / "reference.json").write_text(
        json.dumps(reference, indent=2) + "\n", encoding="utf-8",
    )

    plt.rcParams.update({"font.size": 10, "ps.fonttype": 42})
    figure, panels = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    figure.suptitle("MNL pricing with two-dimensional features", fontsize=13)
    draw_panel(panels[0], summary, reference_c, log_regret=False)
    draw_panel(panels[1], summary, reference_c, log_regret=True)
    panels[0].set_title("(a) Logarithmic horizon", loc="left", fontsize=11)
    panels[1].set_title("(b) Logarithmic horizon and regret", loc="left", fontsize=11)
    save_figure(figure, args.output_dir / "combined")

    for index, log_regret in enumerate((False, True), start=1):
        figure, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
        ax.set_title("MNL pricing with two-dimensional features", fontsize=12)
        draw_panel(ax, summary, reference_c, log_regret=log_regret)
        save_figure(figure, args.output_dir / f"panel{index}")


if __name__ == "__main__":
    main()
