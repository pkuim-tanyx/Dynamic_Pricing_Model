"""Run the d=2 MNL experiment on the selected checked-in feature arrays."""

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
    "exponential_signed": ("non_gaussian_d2/x_exponential_d2_signed.npz", "4b6be30ac45604f3e451862622b4535e7e6cd63e654d220deb6aab173539086f"),
    "adversarial": ("non_gaussian_d2/x_adversarial_d2.npy", "ca2d4cee7723d3c3637044096d1153f3560b8f51e27027e70a3e81895f48ffb6"),
    "uniform": ("non_gaussian_d2/x_uniform_d2.npy", "5cab78d3e41d33a578194235f929c7320b38daf182764ceb6933a14dd08ea8de"),
}
DEFAULT_FEATURES = ("gaussian", "exponential", "adversarial")
HORIZONS = range(10_000, 1_000_001, 49_500)
REPLICATES = 20
SEED = 20261127
THETA_RADIUS = 5.0
NORM_TOLERANCE = 1e-7
BUILD_FLAGS = ("-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC")
DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)


def read_features(path, expected_digest):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the LFS checkout or data reproduction.")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            values = archive["x"]
    else:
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
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS"),
        ctypes.c_int, ctypes.c_double,
        np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        DOUBLE_POINTER,
    )
    simulator.mnl_run.restype = ctypes.c_int
    return simulator


def run_experiment(args, simulator):
    selected_features = {name: FEATURES[name] for name in args.features}
    theta_beta = json.loads((DATA / "metadata.json").read_text())["groups"]["2"]
    theta_star = theta_beta["theta_star"]
    beta_star = theta_beta["beta_star"]
    # Match the nominal MNL constants and exploration of the historical run.
    utility_bound = THETA_RADIUS
    w_max = simulator.mnl_scaled_profit(5.0 * math.exp(utility_bound))
    epsilon_g = math.exp(-utility_bound - 1.0 - w_max) / (1.0 + w_max)
    alpha_g = 2.0 * epsilon_g * (1.0 / (1.0 - epsilon_g)) / 2.0
    if not 0.0 < epsilon_g < 0.25:
        raise ValueError("Invalid uniform greedy share bound")
    horizons = np.array(HORIZONS, dtype=np.intc)
    steps = HORIZONS[-1]
    times = np.arange(1, steps + 1, dtype=np.float64)
    shocks = alpha_g * np.minimum(1.0, np.sqrt(np.sqrt(3.0 / times)))

    config = {
        "model": "MNL", "d": 2, "N": 10, "K": 5, "unit_cost": 0.0,
        "theta_initial": [0.0, 0.0], "beta_initial": 1.0,
        "theta_star": theta_star, "beta_star": beta_star,
        "theta_radius": THETA_RADIUS, "beta_bounds": [1.0, 2.0],
        "lambda_0": 1.0, "mu": 0.1, "norm_tolerance": NORM_TOLERANCE,
        "epsilon": epsilon_g, "epsilon_g": epsilon_g, "alpha_g": alpha_g,
        "horizons": list(HORIZONS), "replicates_per_horizon": REPLICATES,
        "seed": SEED, "random_generator": "NumPy PCG64",
        "spawn_key": ["dimension", "one-based replicate", "stream"],
        "streams": {0: "assortments", 1: "independent shock signs", 2: "customer choice"},
        "horizon_sampling": "checkpoints in each shared million-period trajectory",
        "feature_sampling": "same random draws across feature sets for each replicate",
        "historical_experiment_commit": "c8bb30d780dcb24af91fdd844b383c64eec55e3b",
        "features": {name: {"path": path, "sha256": digest} for name, (path, digest) in selected_features.items()},
        "numpy_version": np.__version__, "python_version": platform.python_version(),
        "compiler": subprocess.check_output([args.compiler, "--version"], text=True).splitlines()[0],
        "build_flags": BUILD_FLAGS, "workers": args.workers,
    }
    if args.record_trajectories:
        config["trajectory_fields"] = {
            "beta_mean": "Mean across replicates of beta_t before the period-t update",
            "price_mse": "Mean squared posted-minus-oracle price across replicates and offered products",
        }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.perf_counter()
    with (args.output_dir / "runs.csv").open("w", newline="") as raw, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.writer(raw, lineterminator="\n")
        writer.writerow(["feature", "horizon", "replicate", "seed", "regret",
                         "theta_next_1", "theta_next_2", "beta_next", "minimum_period_gap"])
        for feature, (path, digest) in selected_features.items():
            features = read_features(args.data_dir / path, digest)
            attractions = np.exp(features[:, :, 0].astype(np.float64) * theta_star[0]
                                 + features[:, :, 1].astype(np.float64) * theta_star[1])
            trajectory_sum = np.zeros((steps, 2)) if args.record_trajectories else None

            def simulate(replicate):
                assortment_rng, shock_rng, choice_rng = (
                    np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                        SEED, spawn_key=(2, replicate, stream),
                    )))
                    for stream in range(3)
                )
                assortment_ids = assortment_rng.integers(252, size=steps).astype(np.uint8)
                signs = 2 * shock_rng.integers(2, size=(steps, 5), dtype=np.int8) - 1
                choice_uniforms = choice_rng.random(steps)
                output = np.empty((len(horizons), 5), dtype=np.float64)
                trajectory = np.empty_like(trajectory_sum) if trajectory_sum is not None else None
                trajectory_pointer = trajectory.ctypes.data_as(DOUBLE_POINTER) if trajectory is not None else None
                status = simulator.mnl_run(features, attractions, shocks, assortment_ids, signs,
                                           choice_uniforms, horizons, len(horizons), beta_star, output,
                                           trajectory_pointer)
                if status or not np.isfinite(output).all():
                    raise RuntimeError(f"Simulation failed: {feature}, repeat={replicate}, status={status}")
                return output.tolist(), trajectory

            for replicate, (records, trajectory) in enumerate(pool.map(simulate, range(1, REPLICATES + 1)), start=1):
                if trajectory is not None:
                    trajectory_sum += trajectory
                for horizon, record in zip(HORIZONS, records, strict=True):
                    writer.writerow([feature, horizon, replicate, SEED, *record])
                raw.flush()
                print(f"{feature:11} replicate {replicate:2}/{REPLICATES} completed {steps} periods "
                      f"({time.perf_counter() - started:.1f} s elapsed)", flush=True)
            if trajectory_sum is not None:
                beta_mean, price_mse = trajectory_sum.T / REPLICATES
                np.savez(args.output_dir / f"trajectory_{feature}.npz", beta_mean=beta_mean, price_mse=price_mse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--features", nargs="+", choices=FEATURES, default=DEFAULT_FEATURES)
    parser.add_argument("--record-trajectories", action="store_true",
                        help="Save per-period mean beta and mean squared price error for each feature set.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len(set(args.features)) != len(args.features):
        parser.error("--features must not contain duplicates")
    with tempfile.TemporaryDirectory(prefix="mnl-d2-build-") as temporary:
        simulator = load_simulator(Path(temporary), args.compiler)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        run_experiment(args, simulator)


if __name__ == "__main__":
    main()
