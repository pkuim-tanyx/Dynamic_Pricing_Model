"""Run Algorithm 1 for MMM on the project's pinned synthetic contexts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import version
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import shlex
import sys
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .kernel import (
    BETA_INITIAL, BETA_LOWER, BETA_UPPER, EPSILON_G, LAMBDA_0, MU, THETA_RADIUS, run_trajectory,
)


DIMENSIONS = (2, 10, 50)
CATALOG_SIZE = 10
ASSORTMENT_SIZE = 5
ASSORTMENTS = np.array(list(combinations(range(CATALOG_SIZE), ASSORTMENT_SIZE)), dtype=np.int8)
DATA_COMMIT = "6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa"
DATA_SEED = 20261126
EXPERIMENT_SEED = 20261127
HORIZONS = np.arange(10_000, 1_000_001, 49_500, dtype=np.int64)
REPEATS = 20
M2_G = 2.0
ALPHA_G = 2.0 * EPSILON_G * M2_G / BETA_UPPER
DATA_HASHES = {
    "metadata.json": "cc00c7c273cde15fce498f715fb549f60152f664a1a09646e6ed83962c6dc98f",
    "x_d2.npy": "13aedf02d218341000876fba66db1607b65c31505402127fad7041028e10d61d",
    "x_d10.npy": "99969a39fc990efc118f240133da01ec44e9e57552e5ad8f45526fba48796df6",
    "x_d50.npy": "171f01c6dc45a3c41f44bb381c4ed4dcced861370db9a04535980c345a424f15",
}
RUN_HEADER = ("dimension", "replicate", "horizon", "cumulative_regret")


@dataclass(frozen=True)
class Market:
    dimension: int
    features: NDArray[np.float32]
    theta_star: NDArray[np.float64]
    beta_star: float


def load_markets(data_dir: Path) -> list[Market]:
    for filename, expected in DATA_HASHES.items():
        path = data_dir / filename
        with path.open("rb") as handle:
            actual = file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")

    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    markets = []
    for dimension in DIMENSIONS:
        group = metadata["groups"][str(dimension)]
        features = np.load(data_dir / group["x_file"], mmap_mode="r", allow_pickle=False)
        theta_star = np.asarray(group["theta_star"], dtype=np.float64)
        beta_star = float(group["beta_star"])
        if (features.shape != (HORIZONS[-1], CATALOG_SIZE, dimension)
                or features.dtype != np.float32 or theta_star.shape != (dimension,)
                or not np.linalg.norm(theta_star) <= THETA_RADIUS
                or not BETA_LOWER <= beta_star <= BETA_UPPER):
            raise ValueError(f"Invalid feature array or ground-truth parameters for d={dimension}")
        markets.append(Market(dimension, features, theta_star, beta_star))
    return markets


def run_replicate(market, replicate, horizons):
    steps = int(horizons[-1])
    rng_assortment, rng_shock, rng_choice = (
        np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            EXPERIMENT_SEED, spawn_key=(market.dimension, replicate, component)
        )))
        for component in range(3)
    )
    assortment = ASSORTMENTS[rng_assortment.integers(len(ASSORTMENTS), size=steps)]
    signs = 2 * rng_shock.integers(2, size=(steps, ASSORTMENT_SIZE), dtype=np.int8) - 1
    uniforms = rng_choice.random(steps)
    regrets, estimates = run_trajectory(
        market.features[:steps], assortment, signs, uniforms, market.theta_star,
        market.beta_star, ALPHA_G, horizons,
    )
    tolerance = 1e-9
    if (regrets.shape != horizons.shape or not np.isfinite(regrets).all()
            or np.any(regrets < -tolerance) or np.any(np.diff(regrets) < -tolerance)):
        raise RuntimeError(f"Invalid cumulative regret for d={market.dimension}, replicate={replicate}")
    if (estimates.shape != (len(horizons), market.dimension + 1)
            or not np.isfinite(estimates).all()
            or np.any(np.linalg.norm(estimates[:, :-1], axis=1) > THETA_RADIUS + tolerance)
            or np.any(estimates[:, -1] < BETA_LOWER - tolerance)
            or np.any(estimates[:, -1] > BETA_UPPER + tolerance)):
        raise RuntimeError(f"Infeasible estimate for d={market.dimension}, replicate={replicate}")
    return regrets


def write_run(writer, dimension, replicate, horizons, values):
    writer.writerows(
        (dimension, replicate, horizon, regret)
        for horizon, regret in zip(horizons, values, strict=True)
    )


def write_results(output_dir, horizons, all_regrets):
    with (
        (output_dir / "regret_runs.csv").open("w", newline="", encoding="utf-8") as raw_file,
        (output_dir / "regret_summary.csv").open("w", newline="", encoding="utf-8") as summary_file,
    ):
        raw = csv.writer(raw_file, lineterminator="\n")
        summary = csv.writer(summary_file, lineterminator="\n")
        raw.writerow(RUN_HEADER)
        summary.writerow(("dimension", "horizon", "mean_regret", "std_regret", "se_regret", "replicates"))
        for dimension in DIMENSIONS:
            values = all_regrets[dimension]
            replicates = len(values)
            for replicate, row in enumerate(values, start=1):
                write_run(raw, dimension, replicate, horizons, row)
            means = values.mean(axis=0)
            sample_sd = values.std(axis=0, ddof=1)
            standard_errors = sample_sd / math.sqrt(replicates)
            summary.writerows(
                (dimension, horizon, mean, sd, se, replicates)
                for horizon, mean, sd, se in zip(horizons, means, sample_sd, standard_errors, strict=True)
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Run two 512-step replicates per dimension.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    horizons = np.array([32, 128, 512], dtype=np.int64) if args.smoke else HORIZONS
    replicates = 2 if args.smoke else REPEATS
    markets = load_markets(args.data_dir)
    args.output_dir.mkdir(parents=True)

    configuration = {
        "algorithm": "Algorithm 1 (MMM, zero unit costs)",
        "sigma_all_alternatives": 1.0,
        "data_commit": DATA_COMMIT,
        "data_seed": DATA_SEED,
        "data_sha256": DATA_HASHES,
        "experiment_seed": EXPERIMENT_SEED,
        "random_generator": "PCG64",
        "spawn_key": ["dimension", "one-based replicate", "stream"],
        "streams": {"0": "uniform five-product subsets", "1": "independent shock signs", "2": "customer choice"},
        "dimensions": DIMENSIONS,
        "catalog_size": CATALOG_SIZE,
        "assortment_size": ASSORTMENT_SIZE,
        "horizons": horizons.tolist(),
        "replicates": replicates,
        "checkpoints": "Common trajectory prefixes across horizons within each replicate",
        "unit_cost": 0.0,
        "theta_radius": THETA_RADIUS,
        "beta_bounds": [BETA_LOWER, BETA_UPPER],
        "theta_initial": "all zeros",
        "beta_initial": BETA_INITIAL,
        "lambda_0": LAMBDA_0,
        "mu": MU,
        "epsilon_g": EPSILON_G,
        "epsilon": EPSILON_G,
        "m2_g": M2_G,
        "alpha_g": ALPHA_G,
        "true_parameters": {
            market.dimension: {"theta": market.theta_star.tolist(), "beta": market.beta_star}
            for market in markets
        },
        "software": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "numba", "llvmlite", "matplotlib")},
        },
        "workers": args.workers,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "command": shlex.join([sys.executable, "-m", "experiments.mmm.run", *sys.argv[1:]]),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8",
    )

    started = perf_counter()
    all_regrets = {dimension: np.empty((replicates, len(horizons))) for dimension in DIMENSIONS}
    partial_path = args.output_dir / "regret_runs.partial.csv"
    with (
        (args.output_dir / "run.log").open("w", encoding="utf-8") as log,
        partial_path.open("w", newline="", encoding="utf-8") as partial_file,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        def record(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        record(f"MMM starts: {replicates} replicates per dimension, {horizons[-1]:,} periods each, "
               f"{args.workers} worker(s), epsilon_g={EPSILON_G}, alpha_g={ALPHA_G}")
        raw = csv.writer(partial_file, lineterminator="\n")
        raw.writerow(RUN_HEADER)
        partial_file.flush()
        jobs = {
            pool.submit(run_replicate, market, replicate, horizons): (market.dimension, replicate)
            for market in reversed(markets)
            for replicate in range(1, replicates + 1)
        }
        for job in as_completed(jobs):
            dimension, replicate = jobs[job]
            values = job.result()
            all_regrets[dimension][replicate - 1] = values
            write_run(raw, dimension, replicate, horizons, values)
            partial_file.flush()
            record(f"d={dimension:2d} replicate={replicate:02d} final_regret={values[-1]:.10f} "
                   f"elapsed_seconds={perf_counter() - started:.1f}")

        write_results(args.output_dir, horizons, all_regrets)
        record(f"MMM finished in {perf_counter() - started:.1f} seconds")
    partial_path.unlink()


if __name__ == "__main__":
    main()
