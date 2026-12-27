"""Summarize the formal trajectories and draw the two regret diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .simulate import FORMAL_SEEDS, json_write


def slope(left, right, value_left, value_right):
    return float(np.log(value_right / value_left) / np.log(right / left))


def summarize(directory):
    runs = pd.read_csv(directory / "formal" / "runs.csv")
    config = json.loads((directory / "online_config.json").read_text(encoding="utf-8"))
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    check = pd.MultiIndex.from_product([FORMAL_SEEDS, config["checkpoints"]], names=["seed", "horizon"])
    if not runs.set_index(["seed", "horizon"]).index.equals(check):
        raise ValueError("Formal panel does not contain the requested seeds and checkpoints exactly once")
    if (runs.observations != runs.horizon).any() or not np.isfinite(runs.select_dtypes("number")).all().all():
        raise ValueError("Invalid values in formal trajectory records")
    if (runs.uncertified_oracle_periods > 0).any() or (runs.uncertified_center_periods > 0).any():
        raise ValueError("Formal panel contains a pricing optimum without the requested certificate")
    if (runs.groupby("seed").cumulative_regret.diff() < -2e-8).any():
        raise ValueError("Cumulative regret decreased beyond the pricing tolerance")

    summary = runs.groupby("horizon").cumulative_regret.agg(["mean", "std", "count"]).rename(
        columns={"mean": "mean_regret", "std": "sd_regret", "count": "trajectories"})
    summary["mc_se"] = summary.sd_regret / np.sqrt(summary.trajectories)
    margin = student_t.ppf(0.975, summary.trajectories - 1) * summary.mc_se
    summary["ci95_low"] = summary.mean_regret - margin
    summary["ci95_high"] = summary.mean_regret + margin
    usd = calibration["pmax"]
    summary["mean_regret_usd"] = usd * summary.mean_regret
    summary["mc_se_usd"] = usd * summary.mc_se
    summary["ci95_low_usd"] = usd * summary.ci95_low
    summary["ci95_high_usd"] = usd * summary.ci95_high
    horizons = summary.index.to_numpy()
    normalization = np.sqrt(horizons) * np.log1p(horizons)
    summary["mean_per_period"] = summary.mean_regret / horizons
    summary["mean_over_sqrt_t"] = summary.mean_regret / np.sqrt(horizons)
    summary["mean_over_sqrt_t_log1p_t"] = summary.mean_regret / normalization
    summary["scaled_ci95_low"] = summary.ci95_low / normalization
    summary["scaled_ci95_high"] = summary.ci95_high / normalization
    groups = runs.groupby("horizon")
    summary["mean_consumer_types_seen"] = groups.distinct_consumer_types.mean()
    summary["mean_repeat_type_fraction"] = groups.repeat_type_fraction.mean()
    with np.load(directory / "market.npz", allow_pickle=False) as market:
        probabilities = market["consumer_probabilities"]
    expected_unique = np.array([np.sum(-np.expm1(h * np.log1p(-probabilities))) for h in horizons])
    summary["expected_consumer_types_seen"] = expected_unique
    summary["expected_repeat_type_fraction"] = 1.0 - expected_unique / horizons
    k = config["K"]
    for stem in ("center", "oracle"):
        summary[f"{stem}_bound_period_fraction"] = groups[f"{stem}_bound_periods"].mean() / horizons
        summary[f"{stem}_bound_item_fraction"] = groups[f"{stem}_bound_items"].mean() / (k * horizons)
    summary["posted_bound_item_fraction"] = groups.posted_bound_items.mean() / (k * horizons)
    summary["projection_fraction"] = groups.projections.mean() / horizons
    summary.to_csv(directory / "regret_summary.csv", float_format="%.12g")

    segments = []
    for left, right in ((1_000, 10_000), (10_000, 100_000), (100_000, 1_000_000)):
        if right > horizons[-1] or min(summary.loc[[left, right], "mean_regret"]) <= 0.0:
            continue
        left_mean, right_mean = summary.loc[[left, right], "mean_regret"]
        left_scaled, right_scaled = summary.loc[[left, right], "mean_over_sqrt_t_log1p_t"]
        ref = np.sqrt([left, right]) * np.log1p([left, right])
        segment = {"from": left, "to": right, "regret_log_log_slope": slope(left, right, left_mean, right_mean),
                   "reference_log_log_slope": slope(left, right, *ref),
                   "normalized_from": left_scaled, "normalized_to": right_scaled,
                   "normalized_fraction_change": right_scaled / left_scaled - 1.0}
        segments.append(segment)
    json_write(directory / "growth_slopes.json", segments)
    last = runs.loc[runs.horizon == horizons[-1]]
    json_write(directory / "online_diagnostics.json", {
        "periods": int(last.observations.sum()), "trajectories": len(last),
        "max_probability_error": last.max_probability_error.max(),
        "max_pricing_residual": last.max_pricing_residual.max(),
        "max_projection_residual": last.max_projection_residual.max(),
        "min_period_regret": last.min_instant_regret.min(),
        "posted_price_range": [last.min_posted_price.min(), last.max_posted_price.max()],
        "oracle_price_range": [last.min_oracle_price.min(), last.max_oracle_price.max()],
        "least_cholesky_diagonal": last.least_cholesky_diagonal.min(),
        "min_checkpoint_hessian_eigenvalue": runs.min_checkpoint_hessian_eigenvalue.min(),
        "uncertified_center_periods": int(last.uncertified_center_periods.sum()),
        "uncertified_oracle_periods": int(last.uncertified_oracle_periods.sum()),
        "projection_fraction": float(last.projections.sum() / last.observations.sum()),
        "mean_final_beta": last.beta_estimate.mean(), "mean_simulated_booking_rate": 1 - last.outside_choices.sum() / last.observations.sum(),
    })
    return summary


def plot(summary, directory):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 15,
                         "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False})
    periods = summary.index.to_numpy()
    for filename, title, label, mean_column, low_column, high_column in (
        ("cumulative_regret", "Cumulative expected regret", "Regret in normalized price units",
         "mean_regret", "ci95_low", "ci95_high"),
        ("scaled_regret", "Regret on the theoretical growth scale", r"$\overline{G}(T) / (\sqrt{T}\,\log(1+T))$",
         "mean_over_sqrt_t_log1p_t", "scaled_ci95_low", "scaled_ci95_high"),
    ):
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        mean, low, high = (summary[col].to_numpy() for col in (mean_column, low_column, high_column))
        ax.grid(axis="y", color="#e2e7ec", linewidth=0.8)
        ax.fill_between(periods, low, high, color="#e0edf6", label="Pointwise 95% t interval", zorder=2)
        ax.plot(periods, mean, "o-", color="#145979", linewidth=2, markersize=4,
                label=f"Mean of {summary.trajectories.iloc[-1]} trajectories", zorder=3)
        ax.set(xscale="log", xlabel="Decision periods T", ylabel=label)
        ax.set_title(title, loc="left", pad=14, color="#173047", fontweight="medium")
        ax.legend(frameon=False, loc="best")
        for extension in ("png", "eps"):
            fig.savefig(directory / f"{filename}.{extension}", dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    plot(summarize(args.results_dir), args.results_dir)


if __name__ == "__main__":
    main()
