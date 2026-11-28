"""Run the full d=2 MNL experiment on the three checked-in feature arrays."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data_synthesis"
FEATURES = {
    "gaussian": ("x_d2.npy", "13aedf02d218341000876fba66db1607b65c31505402127fad7041028e10d61d"),
    "exponential": ("non_gaussian_d2/x_exponential_d2.npy", "c4910c7e211d34574542ef1ee4cddb5b6ecbf2c1d1de89934664844a02f42667"),
    "uniform": ("non_gaussian_d2/x_uniform_d2.npy", "5cab78d3e41d33a578194235f929c7320b38daf182764ceb6933a14dd08ea8de"),
}
HORIZONS = range(10_000, 1_000_001, 49_500)
REPLICATES = 20
SEED = 20261128
THETA_RADIUS = 5.0
NORM_TOLERANCE = 1e-7
BUILD_FLAGS = ("-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC")


def read_features(path, expected_digest):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the LFS checkout or data reproduction.")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.shape != (HORIZONS[-1], 10, 2) or values.dtype != np.float32 or not values.flags.c_contiguous:
        raise ValueError(f"Unexpected NumPy layout in {path}")
    for offset in range(0, len(values), 10_000):
        norms = np.linalg.norm(values[offset:offset + 10_000].astype(np.float64), axis=-1)
        if not np.all(norms <= 1.0 + NORM_TOLERANCE):
            raise ValueError(f"Feature norms exceed the utility bound in {path}")
    return values


def load_simulator(directory, compiler):
    library = directory / "simulate.so"
    subprocess.run([compiler, *BUILD_FLAGS, str(HERE / "simulate.cpp"), "-o", str(library)], check=True)
    simulator = ctypes.CDLL(str(library))
    simulator.mnl_scaled_profit.argtypes = (ctypes.c_double,)
    simulator.mnl_scaled_profit.restype = ctypes.c_double
    simulator.mnl_run.argtypes = (
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    )
    simulator.mnl_run.restype = ctypes.c_int
    return simulator


def run_experiment(args, simulator):
    theta_beta = json.loads((DATA / "metadata.json").read_text())["groups"]["2"]
    theta_star = theta_beta["theta_star"]
    beta_star = theta_beta["beta_star"]
    utility_bound = THETA_RADIUS * (1.0 + NORM_TOLERANCE)
    w_max = simulator.mnl_scaled_profit(5.0 * math.exp(utility_bound))
    epsilon_g = math.exp(-utility_bound - 1.0 - w_max) / (1.0 + w_max)
    alpha_g = 2.0 * epsilon_g * (1.0 / (1.0 - epsilon_g)) / 2.0
    if not 0.0 < epsilon_g < 0.25:
        raise ValueError("Invalid uniform greedy share bound")
    times = np.arange(1, HORIZONS[-1] + 1, dtype=np.float64)
    shocks = alpha_g * np.minimum(1.0, (3.0 / times) ** 0.25)

    config = {
        "model": "MNL", "d": 2, "N": 10, "K": 5, "unit_cost": 0.0,
        "theta_initial": [0.0, 0.0], "beta_initial": 1.0,
        "theta_star": theta_star, "beta_star": beta_star,
        "theta_radius": THETA_RADIUS, "beta_bounds": [1.0, 2.0],
        "lambda_0": 1.0, "mu": 0.1, "norm_tolerance": NORM_TOLERANCE,
        "epsilon": epsilon_g, "epsilon_g": epsilon_g, "alpha_g": alpha_g,
        "horizons": list(HORIZONS), "replicates_per_horizon": REPLICATES,
        "seed": SEED, "seed_generator": "NumPy SeedSequence(SEED, spawn_key=(horizon_index, replicate_id))",
        "replicate_rng": "std::mt19937_64, seeds paired across feature distributions",
        "features": {name: {"path": path, "sha256": digest} for name, (path, digest) in FEATURES.items()},
        "numpy_version": np.__version__, "python_version": platform.python_version(),
        "compiler": subprocess.check_output([args.compiler, "--version"], text=True).splitlines()[0],
        "build_flags": BUILD_FLAGS, "workers": args.workers,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    jobs = [
        (horizon, replicate, int(np.random.SeedSequence(SEED, spawn_key=(index, replicate))
                                .generate_state(1, dtype=np.uint64)[0]))
        for index, horizon in enumerate(HORIZONS)
        for replicate in range(1, REPLICATES + 1)
    ]
    if len({seed for _, _, seed in jobs}) != len(jobs):
        raise ValueError("Repeated seeds between horizon-replicate pairs")

    started = time.perf_counter()
    with (args.output_dir / "runs.csv").open("w", newline="") as raw, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.writer(raw, lineterminator="\n")
        writer.writerow(["feature", "horizon", "replicate", "seed", "regret",
                         "theta_next_1", "theta_next_2", "beta_next", "minimum_period_gap"])
        for feature, (path, digest) in FEATURES.items():
            features = read_features(args.data_dir / path, digest)
            attractions = np.exp(features[:, :, 0].astype(np.float64) * theta_star[0]
                                 + features[:, :, 1].astype(np.float64) * theta_star[1])

            def simulate(job):
                horizon, replicate, seed = job
                output = np.empty(5, dtype=np.float64)
                status = simulator.mnl_run(features, attractions, shocks, horizon, seed, beta_star, output)
                if status or not np.isfinite(output).all():
                    raise RuntimeError(f"Simulation failed: {feature}, T={horizon}, repeat={replicate}, status={status}")
                return [feature, horizon, replicate, seed, *output.tolist()]

            for row in pool.map(simulate, jobs):
                writer.writerow(row)
                if row[2] == REPLICATES:
                    raw.flush()
                    print(f"{feature:11} T={row[1]:>7} completed {REPLICATES} replicates "
                          f"({time.perf_counter() - started:.1f} s elapsed)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--compiler", default="g++")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with tempfile.TemporaryDirectory(prefix="mnl-d2-build-") as temporary:
        simulator = load_simulator(Path(temporary), args.compiler)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        run_experiment(args, simulator)


if __name__ == "__main__":
    main()
