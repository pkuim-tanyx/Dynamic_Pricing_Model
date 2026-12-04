"""Run one MDM distribution of Algorithm 1 on the pinned synthetic markets."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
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

from .kernel import run_trajectory


DIMENSIONS = (2, 10, 50)
CATALOG_SIZE = 10
ASSORTMENT_SIZE = 5
ASSORTMENTS = np.array(list(combinations(range(CATALOG_SIZE), ASSORTMENT_SIZE)), dtype=np.int8)
DATA_COMMIT = "6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa"
DATA_SEED = 20261126
EXPERIMENT_SEED = 20261127
HORIZONS = np.arange(10_000, 1_000_001, 49_500, dtype=np.int64)
REPEATS = 20
THETA_RADIUS = 5.0
BETA_LOWER = 1.0
BETA_UPPER = 2.0
BETA_INITIAL = 1.0
LAMBDA_0 = 1.0
MU = 0.1
TOLERANCE = 1e-9
DATA_HASHES = {
    "metadata.json": "cc00c7c273cde15fce498f715fb549f60152f664a1a09646e6ed83962c6dc98f",
    "x_d2.npy": "13aedf02d218341000876fba66db1607b65c31505402127fad7041028e10d61d",
    "x_d10.npy": "99969a39fc990efc118f240133da01ec44e9e57552e5ad8f45526fba48796df6",
    "x_d50.npy": "171f01c6dc45a3c41f44bb381c4ed4dcced861370db9a04535980c345a424f15",
}
RUN_HEADER = ("dimension", "replicate", "horizon", "cumulative_regret")
SUMMARY_HEADER = ("dimension", "horizon", "mean_regret", "std_regret", "se_regret", "replicates")
PARTIAL_NAME = "regret_runs.partial.csv"


@dataclass(frozen=True)
class Marginal:
    index: int
    epsilon_g: float
    m2_g: float

    @property
    def alpha_g(self) -> float:
        return 2.0 * self.epsilon_g * self.m2_g / BETA_UPPER


MARGINALS = {
    "logistic": Marginal(0, 1e-5, 4.0),
    "gumbel": Marginal(1, 1e-5, math.e),
    "gaussian": Marginal(2, 1e-24, math.sqrt(2.0 * math.pi)),
}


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
            raise ValueError(f"Invalid feature array or true parameters for d={dimension}")
        markets.append(Market(dimension, features, theta_star, beta_star))
    return markets


def check_regrets(regrets, horizons, dimension, replicate):
    if (regrets.shape != horizons.shape or not np.isfinite(regrets).all()
            or np.any(regrets < -TOLERANCE) or np.any(np.diff(regrets) < -TOLERANCE)):
        raise ValueError(f"Invalid cumulative regret for d={dimension}, replicate={replicate}")


def run_replicate(market, replicate, horizons, marginal):
    steps = int(horizons[-1])
    rng_assortment, rng_shock, rng_choice = (
        np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            EXPERIMENT_SEED, spawn_key=(marginal.index, market.dimension, replicate, stream)
        )))
        for stream in range(3)
    )
    assortment = ASSORTMENTS[rng_assortment.integers(len(ASSORTMENTS), size=steps)]
    signs = 2 * rng_shock.integers(2, size=(steps, ASSORTMENT_SIZE), dtype=np.int8) - 1
    uniforms = rng_choice.random(steps)
    regrets, estimates = run_trajectory(
        market.features[:steps], assortment, signs, uniforms, market.theta_star,
        market.beta_star, marginal.alpha_g, horizons, marginal.index, marginal.epsilon_g,
    )
    check_regrets(regrets, horizons, market.dimension, replicate)
    if (estimates.shape != (len(horizons), market.dimension + 1)
            or not np.isfinite(estimates).all()
            or np.any(np.linalg.norm(estimates[:, :-1], axis=1) > THETA_RADIUS + TOLERANCE)
            or np.any(estimates[:, -1] < BETA_LOWER - TOLERANCE)
            or np.any(estimates[:, -1] > BETA_UPPER + TOLERANCE)):
        raise ValueError(f"Infeasible estimate for d={market.dimension}, replicate={replicate}")
    return regrets


def write_runs(path, horizons, all_regrets):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as raw_file:
        writer = csv.writer(raw_file, lineterminator="\n")
        writer.writerow(RUN_HEADER)
        for (dimension, replicate), values in sorted(all_regrets.items()):
            writer.writerows(
                (dimension, replicate, horizon, regret)
                for horizon, regret in zip(horizons, values, strict=True)
            )
    temporary.replace(path)


def read_checkpoint(path, horizons, replicates):
    checkpoint_rows = {}
    with path.open(newline="", encoding="utf-8") as raw_file:
        reader = csv.DictReader(raw_file)
        if reader.fieldnames != list(RUN_HEADER):
            raise ValueError(f"Invalid header in {path}")
        for row in reader:
            dimension, replicate, horizon, regret = (
                int(row["dimension"]), int(row["replicate"]), int(row["horizon"]),
                float(row["cumulative_regret"]),
            )
            if dimension not in DIMENSIONS or not 1 <= replicate <= replicates:
                raise ValueError(f"Invalid completed replicate in {path}")
            checkpoint_rows.setdefault((dimension, replicate), []).append((horizon, regret))

    all_regrets = {}
    for (dimension, replicate), rows in checkpoint_rows.items():
        saved_horizons, values = zip(*rows, strict=True)
        if saved_horizons != tuple(horizons):
            raise ValueError(f"Invalid horizons in {path} for d={dimension}, replicate={replicate}")
        regrets = np.array(values)
        check_regrets(regrets, horizons, dimension, replicate)
        all_regrets[dimension, replicate] = regrets
    return all_regrets


def write_summary(path, horizons, replicates, all_regrets):
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.writer(summary_file, lineterminator="\n")
        writer.writerow(SUMMARY_HEADER)
        for dimension in DIMENSIONS:
            values = np.stack([all_regrets[dimension, r] for r in range(1, replicates + 1)])
            means = values.mean(axis=0)
            sample_sd = values.std(axis=0, ddof=1)
            standard_errors = sample_sd / math.sqrt(replicates)
            writer.writerows(
                (dimension, horizon, mean, sd, se, replicates)
                for horizon, mean, sd, se in zip(horizons, means, sample_sd, standard_errors, strict=True)
            )
    temporary.replace(path)


def configuration(distribution, marginal, horizons, replicates, markets):
    return {
        "algorithm": "Algorithm 1 (MDM)",
        "distribution": distribution,
        "distribution_index": marginal.index,
        "marginals": "Same specified marginal for all products and the outside option",
        "data_commit": DATA_COMMIT,
        "data_seed": DATA_SEED,
        "data_sha256": DATA_HASHES,
        "experiment_seed": EXPERIMENT_SEED,
        "random_generator": "PCG64",
        "spawn_key": ["distribution index", "dimension", "one-based replicate", "stream"],
        "streams": {"0": "uniform five-product subsets", "1": "independent shock signs", "2": "customer choice"},
        "dimensions": list(DIMENSIONS),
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
        "epsilon_g": marginal.epsilon_g,
        "epsilon": marginal.epsilon_g,
        "m2_g": marginal.m2_g,
        "alpha_g": marginal.alpha_g,
        "true_parameters": {
            str(market.dimension): {"theta": market.theta_star.tolist(), "beta": market.beta_star}
            for market in markets
        },
        "software": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "numba", "llvmlite", "matplotlib")},
        },
    }


def run_experiment(args, markets, marginal, horizons, replicates):
    distribution = args.distribution
    output_dir = args.output_dir
    partial_path = output_dir / PARTIAL_NAME
    run_path = output_dir / "regret_runs.csv"
    summary_path = output_dir / "regret_summary.csv"
    parameters = configuration(distribution, marginal, horizons, replicates, markets)
    command = shlex.join([sys.executable, "-m", "experiments.mdm.run", *sys.argv[1:]])
    config_path = output_dir / "config.json"
    if not args.resume:
        output_dir.mkdir(parents=True)

    mode = "r" if args.resume else "x"
    with config_path.open(mode, encoding="utf-8") as config_file:
        fcntl.flock(config_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if not partial_path.exists() and (run_path.exists() or summary_path.exists()):
                raise ValueError(f"Experiment already finished in {output_dir}")
            previous = json.load(config_file)
            matched = {key: previous.get(key) for key in parameters}
            if matched != parameters:
                raise ValueError(f"Run configuration differs from {config_path}")
        else:
            original = {
                **parameters, "workers": args.workers,
                "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "command": command,
            }
            json.dump(original, config_file, indent=2)
            config_file.write("\n")
            config_file.flush()

        started = perf_counter()
        if partial_path.exists():
            all_regrets = read_checkpoint(partial_path, horizons, replicates)
        else:
            all_regrets = {}
            write_runs(partial_path, horizons, all_regrets)

        with (output_dir / "run.log").open("a", encoding="utf-8") as log:
            def record(message):
                print(message, flush=True)
                print(message, file=log, flush=True)

            record(f"Command: {command}")
            record(f"MDM {distribution}: {replicates} replicates per dimension, {horizons[-1]:,} "
                   f"periods each, {args.workers} worker(s), epsilon_g={marginal.epsilon_g}, "
                   f"alpha_g={marginal.alpha_g}, {len(all_regrets)} completed at start")
            executor = ThreadPoolExecutor(max_workers=args.workers)
            try:
                jobs = {
                    executor.submit(run_replicate, market, replicate, horizons, marginal): (market.dimension, replicate)
                    for market in reversed(markets)
                    for replicate in range(1, replicates + 1)
                    if (market.dimension, replicate) not in all_regrets
                }
                for job in as_completed(jobs):
                    dimension, replicate = jobs[job]
                    values = job.result()
                    all_regrets[dimension, replicate] = values
                    write_runs(partial_path, horizons, all_regrets)
                    record(f"d={dimension:2d} replicate={replicate:02d} final_regret={values[-1]:.10f} "
                           f"elapsed_seconds={perf_counter() - started:.1f}")
            finally:
                executor.shutdown(cancel_futures=True)

            write_runs(run_path, horizons, all_regrets)
            write_summary(summary_path, horizons, replicates, all_regrets)
            record(f"MDM {distribution} completed {len(all_regrets)} trajectories in "
                   f"{perf_counter() - started:.1f} seconds this invocation")
        partial_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", choices=MARGINALS)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--smoke", action="store_true", help="Run two 512-step replicates per dimension.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run with the same configuration.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.resume and not args.output_dir.is_dir():
        parser.error(f"output directory does not exist: {args.output_dir}")
    if not args.resume and args.output_dir.exists():
        parser.error(f"output path already exists: {args.output_dir}")
    horizons = np.array([32, 128, 512], dtype=np.int64) if args.smoke else HORIZONS
    replicates = 2 if args.smoke else REPEATS
    markets = load_markets(args.data_dir)
    run_experiment(args, markets, MARGINALS[args.distribution], horizons, replicates)


if __name__ == "__main__":
    main()
