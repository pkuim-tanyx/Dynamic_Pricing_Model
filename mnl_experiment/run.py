"""Run the MNL experiment on the project's fixed synthetic contexts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
import json
from pathlib import Path
import platform
import shlex
import sys
from time import perf_counter

import matplotlib
import numba
import numpy as np
import scipy

from .kernel import run_trajectory
from .model import mnl_constants
from .report import write_report


DIMENSIONS = (2, 10, 50)
CATALOG_SIZE = 10
ASSORTMENT_SIZE = 5
ASSORTMENTS = np.array(list(combinations(range(CATALOG_SIZE), ASSORTMENT_SIZE)), dtype=np.int8)
THETA_RADIUS = 5.0
BETA_BOUNDS = (1.0, 2.0)
DATA_COMMIT = "6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa"
DATA_SEED = 20261126
EXPERIMENT_SEED = 20261127
HORIZONS = np.arange(10_000, 1_000_001, 49_500, dtype=np.int64)
REPEATS = 20


def sampled_assortments(rng: np.random.Generator, steps: int) -> np.ndarray:
    """Draw uniformly from the distinct five-product subsets at each period."""
    return ASSORTMENTS[rng.integers(len(ASSORTMENTS), size=steps)]


def run_repeat(data_file, dimension, repeat, theta_star, beta_star, alpha_g, horizons):
    steps = int(horizons[-1])
    rng_assortment, rng_shock, rng_choice = (
        np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            EXPERIMENT_SEED, spawn_key=(dimension, repeat, component)
        )))
        for component in range(3)
    )
    features = np.load(data_file, mmap_mode="r", allow_pickle=False)
    assortment = sampled_assortments(rng_assortment, steps)
    signs = 2 * rng_shock.integers(2, size=(steps, ASSORTMENT_SIZE), dtype=np.int8) - 1
    uniforms = rng_choice.random(steps)
    regrets, _ = run_trajectory(features[:steps], assortment, signs, uniforms,
                                theta_star, beta_star, alpha_g, horizons)
    return regrets


def load_groups(data_dir):
    metadata = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    if (metadata["seed"] != DATA_SEED or metadata["N"] != CATALOG_SIZE
            or metadata["T"] != HORIZONS[-1] or metadata["theta_radius"] != THETA_RADIUS
            or tuple(metadata["beta_range"]) != BETA_BOUNDS):
        raise ValueError("The data directory does not describe the pinned synthesis run.")
    for dimension in DIMENSIONS:
        group = metadata["groups"][str(dimension)]
        path = data_dir / group["x_file"]
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        theta_star = np.asarray(group["theta_star"], dtype=np.float64)
        beta_star = float(group["beta_star"])
        if (features.shape != (HORIZONS[-1], CATALOG_SIZE, dimension)
                or features.dtype != np.float32 or theta_star.shape != (dimension,)
                or not np.linalg.norm(theta_star) <= THETA_RADIUS
                or not BETA_BOUNDS[0] <= beta_star <= BETA_BOUNDS[1]):
            raise ValueError(f"Invalid feature array or ground-truth parameters for d={dimension}.")
        yield dimension, path, theta_star, beta_star


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Run two 512-step repeats per dimension.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    horizons = np.array([32, 128, 512], dtype=np.int64) if args.smoke else HORIZONS
    repeats = 2 if args.smoke else REPEATS
    groups = list(load_groups(args.data_dir))
    epsilon_g, alpha_g = mnl_constants(ASSORTMENT_SIZE, THETA_RADIUS, BETA_BOUNDS[1])
    args.output_dir.mkdir(parents=True)

    configuration = {
        "algorithm": "Algorithm 1 (MNL, zero unit costs)",
        "data_commit": DATA_COMMIT,
        "data_seed": DATA_SEED,
        "experiment_seed": EXPERIMENT_SEED,
        "random_generator": "PCG64",
        "spawn_key": ["dimension", "one-based repeat", "stream"],
        "streams": {"0": "assortments", "1": "independent shock signs", "2": "customer choice"},
        "dimensions": DIMENSIONS,
        "catalog_size": CATALOG_SIZE,
        "assortment_size": ASSORTMENT_SIZE,
        "horizons": horizons.tolist(),
        "repeats": repeats,
        "theta_radius": THETA_RADIUS,
        "beta_bounds": BETA_BOUNDS,
        "theta_initial": "all zeros",
        "beta_initial": 1.0,
        "lambda_0": 1.0,
        "mu": 0.1,
        "epsilon_g": epsilon_g,
        "epsilon": epsilon_g,
        "alpha_g": alpha_g,
        "true_parameters": {
            dimension: {"theta": theta.tolist(), "beta": beta}
            for dimension, _, theta, beta in groups
        },
        "software": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "numba": numba.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "workers": args.workers,
        "command": shlex.join(["python", "-m", "mnl_experiment.run", *sys.argv[1:]]),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8"
    )
    print(f"MNL starts: {repeats} repeats per dimension, {horizons[-1]:,} periods each, "
          f"{args.workers} worker(s), epsilon_g={epsilon_g:.16g}, alpha_g={alpha_g:.16g}", flush=True)
    started = perf_counter()
    regrets = {dimension: np.empty((repeats, len(horizons))) for dimension in DIMENSIONS}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(run_repeat, path, dimension, repeat, theta, beta, alpha_g, horizons):
            (dimension, repeat)
            for dimension, path, theta, beta in reversed(groups)
            for repeat in range(1, repeats + 1)
        }
        for job in as_completed(jobs):
            dimension, repeat = jobs[job]
            values = job.result()
            regrets[dimension][repeat - 1] = values
            print(f"d={dimension:2d} repeat={repeat:02d} final_regret={values[-1]:.10f} "
                  f"elapsed_seconds={perf_counter() - started:.1f}", flush=True)
    write_report(args.output_dir, horizons, regrets)
    print(f"MNL finished in {perf_counter() - started:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
