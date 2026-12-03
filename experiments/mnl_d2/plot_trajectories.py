"""Plot the mean price sensitivity and pooled posted-price RMSE from trajectory replays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, ScalarFormatter, StrMethodFormatter

from report import COMPARISON_STYLES


FEATURES = ("gaussian", "exponential", "uniform")
LAST_PERIOD = 1_000_000
FIRST_PRICE_PERIOD = 10_000
OUTPUT_STEM = "beta_price_trajectories"


def load_trajectories(run_dir, features=FEATURES):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    beta_star = float(config["beta_star"])
    if not np.isfinite(beta_star) or beta_star <= 0:
        raise ValueError("config.json must supply a finite positive beta_star")

    trajectories = {}
    for feature in features:
        path = run_dir / f"trajectory_{feature}.npz"
        with np.load(path) as arrays:
            beta_mean = np.asarray(arrays["beta_mean"], dtype=np.float64)
            price_mse = np.asarray(arrays["price_mse"], dtype=np.float64)
        for name, values in (("beta_mean", beta_mean), ("price_mse", price_mse)):
            if values.shape != (LAST_PERIOD,) or not np.isfinite(values).all():
                raise ValueError(f"{path}: {name} must have {LAST_PERIOD:,} finite values")
        if (beta_mean <= 0).any() or (price_mse < 0).any():
            raise ValueError(f"{path}: expected positive beta means and nonnegative price MSE")
        trajectories[feature] = (beta_mean, price_mse)
    return beta_star, trajectories


def write_points(path, beta_star, beta_periods, beta, price_periods, price_starts, price_ends, price):
    features = tuple(beta)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(["metric", "t", "t_start", "t_end", *features, "beta_star"])
        for index, period in enumerate(beta_periods):
            writer.writerow([
                "beta_mean", period, period, period,
                *(beta[feature][index] for feature in features), beta_star,
            ])
        for index, (period, start, end) in enumerate(
            zip(price_periods, price_starts, price_ends, strict=True)
        ):
            writer.writerow([
                "price_rmse", period, start, end,
                *(price[feature][index] for feature in features), "",
            ])


def draw_panel(axis, periods, values, marker_indices, *, title, ylabel, yscale):
    axis.set(xscale="log", yscale=yscale, xlabel="Period $t$", ylabel=ylabel)
    axis.set_xlim(periods[0] / 1.08, periods[-1] * 1.08)
    axis.set_title(title, loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e4e8", linewidth=0.7)
    axis.set_axisbelow(True)
    for feature, series in values.items():
        label, color, marker, line_style = COMPARISON_STYLES[feature]
        if feature == "exponential_signed":
            color, marker, line_style = COMPARISON_STYLES["exponential"][1:]
        axis.plot(
            periods, series,
            color=color, marker=marker, linestyle=line_style, linewidth=1.7,
            markersize=3.8, markerfacecolor="white", markeredgewidth=1.0,
            markevery=marker_indices, label=label, zorder=3,
        )


def write_figures(output_dir, beta_star, beta_periods, beta, beta_markers, price_periods, price):
    figure = Figure(figsize=(12.4, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    beta_axis, price_axis = figure.subplots(1, 2)
    draw_panel(
        beta_axis, beta_periods, beta, beta_markers,
        title="(a) Price sensitivity", ylabel=r"Mean estimate $\overline{\beta}_t$", yscale="log",
    )
    beta_axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    beta_axis.yaxis.set_major_formatter(ScalarFormatter())
    beta_axis.axhline(
        beta_star, color="#4b4f55", linestyle=":", linewidth=1.8,
        label=rf"$\beta^*={beta_star:.4f}$", zorder=2,
    )
    beta_axis.legend(loc="lower right", frameon=False, handlelength=3.2)

    price_markers = list(range(0, len(price_periods) - 1, 6)) + [len(price_periods) - 1]
    draw_panel(
        price_axis, price_periods, price, price_markers,
        title="(b) Pricing error", ylabel="Posted-price RMSE", yscale="linear",
    )
    price_axis.set_ylim(bottom=0)
    price_axis.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    price_axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    price_axis.legend(loc="upper right", frameon=False, handlelength=3.2)
    figure.savefig(output_dir / f"{OUTPUT_STEM}.png", dpi=300)
    with rc_context({"ps.fonttype": 42}):
        figure.savefig(output_dir / f"{OUTPUT_STEM}.eps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing config.json and trajectory files")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the run directory")
    parser.add_argument("--signed-exponential", action="store_true",
                        help="Plot signed exponential trajectories with Gaussian and uniform trajectories.")
    args = parser.parse_args()
    features = ("gaussian", "exponential_signed", "uniform") if args.signed_exponential else FEATURES
    beta_star, trajectories = load_trajectories(args.run_dir, features)

    beta_grid = np.rint(np.geomspace(1, LAST_PERIOD, 301)).astype(np.int64)
    beta_periods = np.unique(beta_grid)
    beta_markers = np.unique(np.searchsorted(beta_periods, beta_grid[::12])).tolist()
    beta = {feature: beta_mean[beta_periods - 1] for feature, (beta_mean, _) in trajectories.items()}

    # Preserve the two endpoints and pool every interior period in 120 logarithmic bins.
    interior_edges = np.rint(np.geomspace(FIRST_PRICE_PERIOD + 1, LAST_PERIOD, 121)).astype(np.int64)
    price_edges = np.r_[FIRST_PRICE_PERIOD, interior_edges, LAST_PERIOD + 1]
    price_starts, price_ends = price_edges[:-1], price_edges[1:] - 1
    price_periods = np.sqrt(price_starts * price_ends)
    price = {}
    for feature, (_, price_mse) in trajectories.items():
        # Each period's MSE averages the same number of product prices and replays.
        pooled_mse = np.add.reduceat(price_mse, price_starts - 1) / (price_ends - price_starts + 1)
        price[feature] = np.sqrt(pooled_mse)

    output_dir = args.output_dir or args.run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_points(
        output_dir / f"{OUTPUT_STEM}.csv",
        beta_star, beta_periods, beta, price_periods, price_starts, price_ends, price,
    )
    write_figures(output_dir, beta_star, beta_periods, beta, beta_markers, price_periods, price)


if __name__ == "__main__":
    main()
