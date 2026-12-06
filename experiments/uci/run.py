"""Run and resume the UCI Car Evaluation experiment, then aggregate regret."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import scipy

from .constants import model_constants


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATA = ROOT / "data_synthesis/uci_car_evaluation/x_d22.npz"
MODELS = ("mnl", "logistic", "gumbel", "gaussian", "mmm")
HORIZONS = tuple(range(10_000, 1_000_001, 49_500))
REPETITIONS = 20
PRODUCTS, FEATURES, ASSORTMENT = 1_728, 22, 100
REQUIREMENTS_COMMIT = "72a476ad8111d46157e82a60d9517bc61ddfca04"
THETA_RADIUS = 50.0
BETA_LOWER, BETA_UPPER = 1.0, 10.0
THETA_INITIAL = 1.0
BETA_INITIAL = 2.0
MU_FLOOR = 0.1
SEED = 20261206
NATIVE_COLUMNS = (
    "T", "regret", "pseudo_revenue", "oracle_revenue", "beta", "theta_norm",
    "shocks_changed", "shocks_total",
)
RUN_COLUMNS = ("model", "replicate", "seed", *NATIVE_COLUMNS)
SUMMARY_COLUMNS = (
    "model", "T", "replicates", "mean_regret", "sd_regret", "se_regret",
    "mean_pseudo_revenue", "mean_oracle_revenue", "mean_beta", "mean_theta_norm",
    "shocks_changed", "shocks_total",
)
DEFAULT_FLAGS = "-O3 -march=native -std=c++17 -fno-math-errno"


@dataclass(frozen=True)
class Trajectory:
    model: str
    replicate: int
    seed: int
    alpha: float
    epsilon_log: float


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def write_csv(path, columns, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def prepare_data(path, catalog_path):
    with np.load(path, allow_pickle=False) as bundle:
        x = bundle["x"]
        theta_star = bundle["theta_star"]
        beta_star = float(bundle["beta_star"].item())
        source_sha256 = hashlib.sha256(bundle["source_csv"].tobytes()).hexdigest()
        if x.shape != (PRODUCTS, FEATURES) or (int(bundle["K"]), int(bundle["T"])) != (100, HORIZONS[-1]):
            raise ValueError("The catalog has unexpected N, d, K or T")
    if not (np.all((x == 0) | (x == 1)) and np.all(x[:, 0] == 1) and np.all(x.sum(axis=1) == 7)):
        raise ValueError("Expected seven active binary features per product, including the intercept")
    scale = math.sqrt(7)
    theta = theta_star * scale
    if theta.shape != (FEATURES,) or not np.linalg.norm(theta) <= THETA_RADIUS:
        raise ValueError("The calibrated theta is outside the parameter ball")
    if not BETA_LOWER <= beta_star <= BETA_UPPER:
        raise ValueError("The simulated beta is outside the parameter interval")
    # Preserve x theta_star exactly up to floating-point evaluation while satisfying
    # the paper's unit-norm feature assumption for the optimizer and Hessian.
    indices = x.nonzero()[1].astype(np.uint8).reshape(PRODUCTS, 7)
    values = np.asarray(x @ theta_star, dtype="<f8")
    temporary = catalog_path.with_suffix(".partial")
    with temporary.open("wb") as target:
        target.write(indices.tobytes())
        target.write(values.tobytes())
        target.write(np.asarray(beta_star, dtype="<f8").tobytes())
    temporary.replace(catalog_path)
    return {
        "archive_sha256": sha256(path), "source_csv_sha256": source_sha256,
        "engine_catalog_sha256": sha256(catalog_path), "feature_scale_divisor": scale,
        "theta_scale_multiplier": scale, "theta_star_normalized": theta.tolist(),
        "beta_star": beta_star, "true_utility_range": [float(values.min()), float(values.max())],
    }


def seed_for(master_seed, replicate):
    sequence = np.random.SeedSequence([master_seed, replicate])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def build_engine(runtime, compiler, flags):
    executable = shutil.which(compiler)
    if executable is None:
        raise RuntimeError(f"C++ compiler is unavailable: {compiler}")
    version = subprocess.check_output([executable, "--version"], text=True).splitlines()[0]
    identity = {
        "compiler": version, "flags": flags, "machine": platform.machine(),
        "sources": {path.name: sha256(path) for path in sorted(HERE.glob("*.hpp")) + [HERE / "engine.cpp"]},
    }
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    binary = runtime / f"engine-{identity_hash}"
    if not binary.exists():
        temporary = binary.with_suffix(".partial")
        command = [executable, *flags, str(HERE / "engine.cpp"), "-o", str(temporary)]
        subprocess.run(command, check=True)
        temporary.replace(binary)
    identity["binary_sha256"] = sha256(binary)
    return binary, identity


def checkpoints(max_steps):
    return tuple(t for t in HORIZONS if t < max_steps) + (max_steps,)


def validated_rows(path, horizons):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != NATIVE_COLUMNS:
            raise ValueError(f"Unexpected trajectory header in {path}")
        rows = list(reader)
    if tuple(int(row["T"]) for row in rows) != horizons:
        raise ValueError(f"Missing or unexpected checkpoints in {path}")
    previous = 0.0
    previous_changed = 0
    for row in rows:
        horizon = int(row["T"])
        regret, posted, oracle, beta, theta_norm = (float(row[column]) for column in NATIVE_COLUMNS[1:6])
        changed, total = (int(row[column]) for column in NATIVE_COLUMNS[6:])
        if not all(math.isfinite(value) for value in (regret, posted, oracle, beta, theta_norm)):
            raise ValueError(f"Non-finite values in {path} at T={horizon}")
        if regret < previous - 1e-7 or min(posted, oracle) < 0:
            raise ValueError(f"Invalid cumulative regret or revenue in {path} at T={horizon}")
        if not math.isclose(regret, oracle - posted, rel_tol=2e-8, abs_tol=5e-6):
            raise ValueError(f"Regret disagrees with the revenue gap in {path} at T={horizon}")
        if not (BETA_LOWER - 1e-8 <= beta <= BETA_UPPER + 1e-8 and 0 <= theta_norm <= THETA_RADIUS + 1e-7):
            raise ValueError(f"Parameter estimate outside its feasible set in {path} at T={horizon}")
        if not (previous_changed <= changed <= total == horizon * ASSORTMENT):
            raise ValueError(f"Invalid cumulative shock count in {path} at T={horizon}")
        previous, previous_changed = regret, changed
    return rows


def execute(trajectory, binary, max_steps, catalog_path, native_dir, horizons):
    stem = native_dir / f"{trajectory.replicate:02d}"
    output = stem.with_suffix(".csv")
    if output.exists():
        validated_rows(output, horizons)
        return "reused", 0.0
    temporary = stem.with_suffix(".partial")
    start = time.monotonic()
    command = [
        str(binary), "trajectory", trajectory.model, str(trajectory.seed), repr(trajectory.alpha),
        repr(trajectory.epsilon_log), repr(THETA_RADIUS), repr(BETA_LOWER), repr(BETA_UPPER),
        str(max_steps), str(catalog_path),
    ]
    with temporary.open("w", encoding="utf-8") as stdout, stem.with_suffix(".stderr").open("w", encoding="utf-8") as stderr:
        process = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
    if process.returncode:
        error = stem.with_suffix(".stderr").read_text(encoding="utf-8").strip()
        raise RuntimeError(f"{trajectory.model} run {trajectory.replicate} exited {process.returncode}: {error}")
    validated_rows(temporary, horizons)
    temporary.replace(output)
    return "finished", time.monotonic() - start


def aggregate(output_dir, runtime, horizons, seeds):
    all_rows = []
    summaries = []
    for model in MODELS:
        native_dir = runtime / model
        paths = [native_dir / f"{replicate:02d}.csv" for replicate in seeds]
        if not all(path.exists() for path in paths):
            continue
        groups = {horizon: [] for horizon in horizons}
        for (replicate, seed), path in zip(seeds.items(), paths, strict=True):
            for row in validated_rows(path, horizons):
                all_rows.append({"model": model, "replicate": replicate, "seed": seed, **row})
                groups[int(row["T"])].append(row)
        for horizon, rows in groups.items():
            mean = {column: statistics.fmean(float(row[column]) for row in rows)
                    for column in NATIVE_COLUMNS[1:6]}
            count = len(rows)
            sd = statistics.stdev(float(row["regret"]) for row in rows) if count > 1 else 0.0
            summaries.append({
                "model": model, "T": horizon, "replicates": count, "mean_regret": mean["regret"],
                "sd_regret": sd, "se_regret": sd / math.sqrt(count),
                "mean_pseudo_revenue": mean["pseudo_revenue"], "mean_oracle_revenue": mean["oracle_revenue"],
                "mean_beta": mean["beta"], "mean_theta_norm": mean["theta_norm"],
                "shocks_changed": sum(int(row["shocks_changed"]) for row in rows),
                "shocks_total": sum(int(row["shocks_total"]) for row in rows),
            })
    if all_rows:
        write_csv(output_dir / "regret_runs.csv", RUN_COLUMNS, all_rows)
        write_csv(output_dir / "regret_summary.csv", SUMMARY_COLUMNS, summaries)
    return list(dict.fromkeys(row["model"] for row in summaries)), len(all_rows)


def run(args, output_dir, runtime):
    def log(message):
        print(message, flush=True)
        with (output_dir / "run.log").open("a", encoding="utf-8") as output:
            print(message, file=output)

    start = time.monotonic()
    horizons = checkpoints(args.max_steps)
    seeds = {replicate: seed_for(args.seed, replicate) for replicate in range(1, args.repetitions + 1)}
    catalog_path = runtime / "catalog.bin"
    catalog = prepare_data(args.data, catalog_path)
    max_feature_distance = math.sqrt(12 / 7)
    constants = {model: model_constants(model, ASSORTMENT, THETA_RADIUS, BETA_UPPER,
                                       max_feature_distance, beta_lower=BETA_LOWER) for model in MODELS}
    # From v_min <= v_max, equation (17) gives mu <= 1 / (2(K+1)).
    mu_eq17_upper_bound = 1.0 / (2.0 * (ASSORTMENT + 1))
    mu = max(value.mu for value in constants.values())
    if mu != MU_FLOOR:
        raise RuntimeError("The computed step constant differs from the one compiled into the engine")
    config = {
        "schema_version": 2, "requirements_commit": REQUIREMENTS_COMMIT,
        "N": PRODUCTS, "K": ASSORTMENT, "d": FEATURES,
        "m": FEATURES + 1, "cost": 0.0, "theta_radius": THETA_RADIUS,
        "beta_lower": BETA_LOWER, "beta_upper": BETA_UPPER, "theta_initial": [THETA_INITIAL] * FEATURES,
        "beta_initial": BETA_INITIAL, "lambda_0": 1.0, "mu": mu, "mu_floor": MU_FLOOR,
        "mu_eq17_upper_bound": mu_eq17_upper_bound, "horizons": list(horizons),
        "repetitions": args.repetitions, "sampling": "partial Fisher–Yates without replacement each period",
        "master_seed": args.seed, "seed_derivation": "NumPy SeedSequence([master_seed, replicate]) to uint64",
        "replicate_seeds": {str(key): value for key, value in seeds.items()},
        "random_streams": "paired streams across models, independent xoshiro256** streams for assortment, signs and choice",
        "data": catalog, "max_feature_distance": max_feature_distance,
        "constants": {model: value.as_config() for model, value in constants.items()},
    }
    config_path = output_dir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))["experiment"] != config:
        raise ValueError(f"Experiment settings differ from {config_path}; use a new --output-dir")
    binary, build = build_engine(runtime, args.cxx, shlex.split(args.cxxflags))
    builds = {}
    for model in MODELS:
        path = runtime / model / "build.json"
        if path.exists():
            builds[model] = json.loads(path.read_text(encoding="utf-8"))
    if not builds and (output_dir / "regret_runs.csv").exists():
        raise ValueError(f"Existing results in {output_dir} have no local trajectory cache; use a new --output-dir")
    for model in args.models:
        if model in builds and builds[model] != build:
            raise ValueError(f"Existing {model} runs were built with a different engine; use a new --output-dir")
    for model in args.models:
        directory = runtime / model
        directory.mkdir(exist_ok=True)
        write_json(directory / "build.json", build)
        builds[model] = build
    write_json(config_path, {
        "experiment": config, "model_builds": builds,
        "dependencies": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
    })
    log(f"Command: {shlex.join([sys.executable, '-m', 'experiments.uci.run', *sys.argv[1:]])}")
    log(f"Models: {', '.join(args.models)} | repeats: {args.repetitions} | T: {args.max_steps} | workers: {args.workers}")
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for replicate, seed in seeds.items():
            for model in args.models:
                model_config = constants[model]
                trajectory = Trajectory(model, replicate, seed, model_config.alpha_g, model_config.epsilon_log)
                future = pool.submit(execute, trajectory, binary, args.max_steps, catalog_path, runtime / model, horizons)
                jobs[future] = trajectory
        for future in as_completed(jobs):
            trajectory = jobs[future]
            label = f"{trajectory.model} repeat {trajectory.replicate:02d} seed {trajectory.seed}"
            try:
                status, seconds = future.result()
            except (OSError, RuntimeError, ValueError) as error:
                errors.append(f"{label}: {error}")
                log(f"{label} failed: {error}")
            else:
                log(f"{label} {status} in {seconds:.2f} s")
    complete_models, record_count = aggregate(output_dir, runtime, horizons, seeds)
    log(f"Aggregated {record_count} trajectory checkpoints for {', '.join(complete_models) or 'no completed models'}")
    log(f"Elapsed seconds: {time.monotonic() - start:.2f}")
    if errors:
        raise RuntimeError(f"{len(errors)} trajectories failed. See {output_dir / 'run.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 2))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-steps", type=int, default=HORIZONS[-1])
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--cxxflags", default=DEFAULT_FLAGS)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= HORIZONS[-1] or not 1 <= args.repetitions <= REPETITIONS or args.workers < 1 or args.seed < 0:
        parser.error("Require 1 ≤ max steps ≤ 1,000,000, 1 ≤ repetitions ≤ 20, workers ≥ 1 and seed ≥ 0")
    if len(args.models) != len(set(args.models)):
        parser.error("Models must be distinct")
    output_dir = args.output_dir.resolve()
    runtime = output_dir / ".runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another process is using {output_dir}")
        run(args, output_dir, runtime)


if __name__ == "__main__":
    main()
