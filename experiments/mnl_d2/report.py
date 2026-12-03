"""Summarize the completed MNL d=2 runs and export the requested figures."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, LogLocator, ScalarFormatter, StrMethodFormatter

matplotlib.use("Agg")


HORIZONS = range(10_000, 1_000_001, 49_500)
REPLICATES = 20
FEATURE_STYLES = {
    "gaussian": ("Gaussian", "#0072B2", "-", "o"),
    "exponential": ("Exponential", "#D55E00", "--", "s"),
    "uniform": ("Uniform", "#009E73", "-.", "^"),
}
# Match the line, marker and color assignments in c8bb30d:mnl_experiment/plot_combined.py.
COMPARISON_STYLES = {
    "gaussian": ("Gaussian", "#0072b2", "o", "-"),
    "exponential": ("Exponential", "#d55e00", "s", "--"),
    "exponential_signed": ("Signed exponential", "#0072b2", "o", "-"),
    "adversarial": ("Adversarial", "#007f5f", "^", "-."),
    "uniform": ("Uniform", "#007f5f", "^", "-."),
}


def summarize_runs(path):
    groups = {}
    with path.open(newline="", encoding="utf-8") as source:
        runs = csv.DictReader(source)
        required_columns = {"feature", "horizon", "replicate", "seed", "regret"}
        if not required_columns.issubset(runs.fieldnames or []):
            raise ValueError(f"{path} must contain {', '.join(sorted(required_columns))}")
        for row in runs:
            key = row["feature"], int(row["horizon"])
            replicate = int(row["replicate"])
            regret = float(row["regret"])
            if key[0] not in COMPARISON_STYLES or key[1] not in HORIZONS:
                raise ValueError(f"Unexpected feature/horizon in {path}: {key}")
            values = groups.setdefault(key, {})
            if replicate in values:
                raise ValueError(f"Duplicate replicate in {path}: {key}, {replicate}")
            if not math.isfinite(regret) or regret <= 0:
                raise ValueError(f"Invalid cumulative regret in {path}: {key}, {replicate}, {regret}")
            values[replicate] = regret

    observed_features = {feature for feature, _ in groups}
    if "exponential_signed" in observed_features:
        if observed_features & {"gaussian", "uniform"}:
            features = ("gaussian", "exponential_signed", "uniform")
        else:
            features = ("exponential", "exponential_signed")
    else:
        third_feature = "adversarial" if "adversarial" in observed_features else "uniform"
        features = ("gaussian", "exponential", third_feature)
    if observed_features != set(features):
        raise ValueError(f"Expected features {', '.join(features)}, got {', '.join(sorted(observed_features))}")

    summary = []
    for feature, horizon in ((feature, horizon) for feature in features for horizon in HORIZONS):
        values = groups.get((feature, horizon), {})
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


def write_original_figures(output_dir, summary, reference_c):
    plt.rcParams.update({"font.size": 10, "ps.fonttype": 42})
    figure, panels = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    figure.suptitle("MNL pricing with two-dimensional features", fontsize=13)
    draw_panel(panels[0], summary, reference_c, log_regret=False)
    draw_panel(panels[1], summary, reference_c, log_regret=True)
    panels[0].set_title("(a) Logarithmic horizon", loc="left", fontsize=11)
    panels[1].set_title("(b) Logarithmic horizon and regret", loc="left", fontsize=11)
    save_figure(figure, output_dir / "combined")

    for index, log_regret in enumerate((False, True), start=1):
        figure, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
        ax.set_title("MNL pricing with two-dimensional features", fontsize=12)
        draw_panel(ax, summary, reference_c, log_regret=log_regret)
        save_figure(figure, output_dir / f"panel{index}")


def draw_comparison_panel(axis, means, panel, reference_c):
    first, last = HORIZONS[0], HORIZONS[-1]
    axis.set_xscale("log")
    axis.set_xlim(first / 1.08, last * 1.08)
    axis.set_xlabel("Horizon $T$")
    axis.set_ylabel(r"Mean cumulative regret $\mathrm{Reg}(T)$")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
    axis.set_axisbelow(True)

    for feature, regrets in means.items():
        label, color, marker, line_style = COMPARISON_STYLES[feature]
        if feature == "exponential_signed" and "gaussian" in means:
            color, marker, line_style = COMPARISON_STYLES["exponential"][1:]
        axis.plot(
            HORIZONS, regrets,
            color=color, marker=marker, linestyle=line_style, linewidth=1.7,
            markersize=3.8, markerfacecolor="white", markeredgewidth=1.0,
            label=label, zorder=3,
        )
    if panel == 1:
        axis.set_title("(a) Linear regret scale", loc="left")
        axis.set_ylim(bottom=0)
    else:
        axis.set_title("(b) Log regret scale", loc="left")
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axis.yaxis.set_major_formatter(ScalarFormatter())
        reference_horizons = [first, last]
        axis.plot(
            reference_horizons, [reference_c * math.sqrt(horizon) for horizon in reference_horizons],
            color="#4b4f55", linestyle=":", linewidth=1.8,
            label=rf"$C\sqrt{{T}}\;(C={reference_c:.2f})$", zorder=2,
        )
    axis.legend(loc="upper left", frameon=False, handlelength=3.2)


def write_comparison_figures(output_dir, summary, reference_c):
    means = {}
    for row in summary:
        means.setdefault(row["feature"], []).append(row["mean_regret"])
    for name, panels in (("combined", (1, 2)), ("panel1", (1,)), ("panel2", (2,))):
        figure = Figure(figsize=(6.2 * len(panels), 4.4), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, len(panels), squeeze=False)[0]
        for axis, panel in zip(axes, panels, strict=True):
            draw_comparison_panel(axis, means, panel, reference_c)
        figure.savefig(output_dir / f"{name}.png", dpi=300)
        with matplotlib.rc_context({"ps.fonttype": 42}):
            figure.savefig(output_dir / f"{name}.eps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory containing runs.csv")
    parser.add_argument(
        "--style", choices=("auto", "historical"), default="auto",
        help="Use the historical figure style and first-horizon reference for any comparison.",
    )
    args = parser.parse_args()
    summary = summarize_runs(args.output_dir / "runs.csv")

    with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)

    reference = {"formula": "C * sqrt(horizon)"}
    use_historical_style = args.style == "historical" or any(
        row["feature"] in ("adversarial", "exponential_signed") for row in summary
    )
    if use_historical_style:
        anchor_horizon = HORIZONS[0]
        anchor_rows = [row for row in summary if row["horizon"] == anchor_horizon]
        anchor_mean = statistics.mean(row["mean_regret"] for row in anchor_rows)
        feature_count = "both" if len(anchor_rows) == 2 else "all three"
        reference.update({
            "scaling_rule": f"Anchor the reference to the mean of {feature_count} feature means at the first horizon.",
            "anchor_features": [row["feature"] for row in anchor_rows],
        })
        write_figures = write_comparison_figures
    else:
        anchor_horizon = HORIZONS[-1]
        anchor_mean = next(
            row["mean_regret"] for row in summary
            if row["feature"] == "gaussian" and row["horizon"] == anchor_horizon
        )
        reference.update({
            "scaling_rule": "Anchor the reference to the Gaussian mean cumulative regret at the final horizon.",
            "anchor_feature": "gaussian",
        })
        write_figures = write_original_figures

    reference_c = anchor_mean / math.sqrt(anchor_horizon)
    reference.update({
        "anchor_horizon": anchor_horizon,
        "anchor_mean_regret": anchor_mean,
        "C": reference_c,
    })
    (args.output_dir / "reference.json").write_text(
        json.dumps(reference, indent=2) + "\n", encoding="utf-8",
    )
    write_figures(args.output_dir, summary, reference_c)


if __name__ == "__main__":
    main()
