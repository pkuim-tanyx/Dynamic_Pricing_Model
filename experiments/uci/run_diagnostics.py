"""Replay the published UCI experiments and collect period-level pricing diagnostics."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from .run import (
    DEFAULT_DATA,
    HERE,
    HORIZONS,
    NATIVE_COLUMNS,
    REPETITIONS,
    RUN_COLUMNS,
    build_engine,
    prepare_data,
    sha256,
    validated_rows,
    write_json,
)


MODELS = ("mnl", "gaussian", "mmm")
TRACE_COLUMNS = ("beta", "price_rmse")
TRACE_DTYPE = np.dtype("<f8")
FLOAT_COLUMNS = NATIVE_COLUMNS[1:6]
COUNT_COLUMNS = NATIVE_COLUMNS[6:]
REL_TOL, ABS_TOL = 1e-10, 2e-10


def read_baseline(path, seeds, horizons):
    rows_by_run = {(model, replicate): {} for model in MODELS for replicate in seeds}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != RUN_COLUMNS:
            raise ValueError(f"Unexpected baseline header in {path}")
        for row in reader:
            if row["model"] not in MODELS:
                continue
            replicate, horizon = int(row["replicate"]), int(row["T"])
            group = rows_by_run[row["model"], replicate]
            if int(row["seed"]) != seeds[replicate] or horizon in group:
                raise ValueError(f"Invalid baseline seed or duplicate checkpoint in {path}: {row}")
            group[horizon] = row
    for key, group in rows_by_run.items():
        if set(group) != set(horizons):
            raise ValueError(f"Missing or unexpected baseline checkpoints for {key} in {path}")
    return rows_by_run


def read_trace(path, rounds):
    shape = (rounds, len(TRACE_COLUMNS))
    if path.stat().st_size != math.prod(shape) * TRACE_DTYPE.itemsize:
        raise ValueError(f"Wrong trace length in {path}, expected {rounds} two-column records")
    return np.memmap(path, dtype=TRACE_DTYPE, mode="r", shape=shape)


def check_replay(csv_path, trace_path, baseline, horizons, experiment):
    rows = validated_rows(csv_path, horizons)
    trace = read_trace(trace_path, horizons[-1])
    trace_beta, rmse = trace.T
    if (not np.isfinite(trace).all() or (rmse < 0.0).any()
            or (trace_beta < experiment["beta_lower"] - 1e-8).any()
            or (trace_beta > experiment["beta_upper"] + 1e-8).any()):
        raise ValueError(f"Invalid diagnostic values in {trace_path}")
    if trace_beta[0] != experiment["beta_initial"]:
        raise ValueError(f"The first diagnostic beta in {trace_path} does not match the initialization")

    exact_rows = 0
    max_error = dict.fromkeys(FLOAT_COLUMNS, 0.0)
    for horizon, row in zip(horizons, rows, strict=True):
        original = baseline[horizon]
        for column in COUNT_COLUMNS:
            if int(row[column]) != int(original[column]):
                raise ValueError(f"{csv_path}, T={horizon}: {column} differs from the baseline")
        for column in FLOAT_COLUMNS:
            actual, expected = float(row[column]), float(original[column])
            if not math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                raise ValueError(f"{csv_path}, T={horizon}: {column} is {actual}, baseline was {expected}")
            max_error[column] = max(max_error[column], abs(actual - expected))
        exact_rows += all(row[column] == original[column] for column in NATIVE_COLUMNS)
        # The standard checkpoint is eta_{t+1}; the zero-based index t in
        # the trace records the first estimate used on the next round.
        if horizon < horizons[-1] and trace_beta[horizon] != float(row["beta"]):
            raise ValueError(f"{trace_path}, t={horizon + 1}: beta disagrees with the preceding update")
    return {"exact_checkpoints": exact_rows, "maximum_checkpoint_error": max_error}


def replay(binary, runtime, catalog, model, replicate, seed, baseline, horizons, experiment):
    started = time.monotonic()
    stem = runtime / model / f"{replicate:02d}"
    csv_path, trace_path = stem.with_suffix(".csv"), stem.with_suffix(".bin")
    state = "reused"
    if not csv_path.exists() or not trace_path.exists():
        csv_partial = stem.with_suffix(".csv.partial")
        trace_partial = stem.with_suffix(".bin.partial")
        constants = experiment["constants"][model]
        command = [str(binary), "trajectory", model, str(seed), repr(constants["alpha_g"]),
                   repr(constants["epsilon_log"]), repr(experiment["theta_radius"]),
                   repr(experiment["beta_lower"]), repr(experiment["beta_upper"]),
                   str(horizons[-1]), str(catalog), str(trace_partial)]
        with csv_partial.open("w", encoding="utf-8") as stdout:
            process = subprocess.run(command, stdout=stdout, stderr=subprocess.PIPE, text=True, check=False)
        if process.returncode:
            raise RuntimeError(f"Native replay exited {process.returncode}: {process.stderr.strip()}")
        checks = check_replay(csv_partial, trace_partial, baseline, horizons, experiment)
        trace_partial.replace(trace_path)
        csv_partial.replace(csv_path)
        state = "finished"
    else:
        checks = check_replay(csv_path, trace_path, baseline, horizons, experiment)
    return state, time.monotonic() - started, trace_path, checks


def aggregate(runtime, traces, seeds, rounds, beta_star):
    means = np.zeros((len(MODELS), rounds, len(TRACE_COLUMNS)), dtype=np.float64)
    for model_index, model in enumerate(MODELS):
        # Use the same replicate order regardless of worker completion order.
        # Only the running means and one memory-mapped input are needed.
        for replicate in seeds:
            trace = read_trace(traces[model, replicate], rounds)
            means[model_index] += trace
        means[model_index] /= len(seeds)
    target = runtime / "mean_trajectories.npz"
    temporary = target.with_suffix(".npz.partial")
    with temporary.open("wb") as output:
        np.savez(output, models=np.array(MODELS), mean_beta=means[:, :, 0],
                 mean_price_rmse=means[:, :, 1], beta_star=np.float64(beta_star))
    temporary.replace(target)
    return target


def run(args, output_dir, runtime):
    def log(message):
        print(message, flush=True)
        with (output_dir / "run.log").open("a", encoding="utf-8") as output:
            print(message, file=output)

    started = time.monotonic()
    config_path = args.results_dir / "config.json"
    baseline_path = args.results_dir / "regret_runs.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    horizons = tuple(experiment["horizons"])
    seeds = {int(replicate): seed for replicate, seed in experiment["replicate_seeds"].items()}
    if horizons != HORIZONS or tuple(seeds) != tuple(range(1, REPETITIONS + 1)):
        raise ValueError("Use the full original UCI experiment with all horizons and replicate seeds")
    baseline = read_baseline(baseline_path, seeds, horizons)
    catalog_path = runtime / "catalog.bin"
    catalog_info = prepare_data(args.data, catalog_path)
    if catalog_info != experiment["data"]:
        raise ValueError(f"The supplied archive does not reproduce the catalog in {config_path}")

    builds, binaries = {}, {}
    for model in MODELS:
        flags = config["model_builds"][model]["flags"]
        binaries[model], builds[model] = build_engine(runtime, args.cxx, flags)
        (runtime / model).mkdir(exist_ok=True)
    identity = {
        "baseline_config_sha256": sha256(config_path),
        "baseline_regret_runs_sha256": sha256(baseline_path),
        "archive_sha256": catalog_info["archive_sha256"],
        "replay_builds": builds,
        "trace_format": {"dtype": TRACE_DTYPE.str, "columns": list(TRACE_COLUMNS)},
    }
    identity_path = runtime / "replay_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError(f"Existing replay cache differs from the current inputs in {identity_path}; use a new --output-dir")
    write_json(identity_path, identity)

    log(f"Command: {shlex.join([sys.executable, '-m', 'experiments.uci.run_diagnostics', *sys.argv[1:]])}")
    log(f"Models: {', '.join(MODELS)} | repeats: {len(seeds)} | periods: {horizons[-1]} | workers: {args.workers}")
    traces, checks_by_run = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {
            executor.submit(replay, binaries[model], runtime, catalog_path, model, replicate, seed,
                            baseline[model, replicate], horizons, experiment): (model, replicate)
            for replicate, seed in seeds.items() for model in MODELS
        }
        try:
            for job in as_completed(jobs):
                model, replicate = jobs[job]
                state, elapsed, path, checks = job.result()
                traces[model, replicate] = path
                checks_by_run[model, replicate] = checks
                log(f"{model} repeat {replicate:02d} seed {seeds[replicate]} {state} in {elapsed:.2f} s "
                    f"({checks['exact_checkpoints']}/{len(horizons)} baseline checkpoints identical)")
        except (OSError, RuntimeError, ValueError) as error:
            for pending in jobs:
                pending.cancel()
            log(f"{model} repeat {replicate:02d} failed: {error}")
            raise

    beta_star = catalog_info["beta_star"]
    output = aggregate(runtime, traces, seeds, horizons[-1], beta_star)
    verification = {
        "checkpoint_rows": len(checks_by_run) * len(horizons),
        "identical_checkpoint_rows": sum(check["exact_checkpoints"] for check in checks_by_run.values()),
        "maximum_checkpoint_error": {
            column: max(check["maximum_checkpoint_error"][column] for check in checks_by_run.values())
            for column in FLOAT_COLUMNS
        },
        "relative_tolerance": REL_TOL,
        "absolute_tolerance": ABS_TOL,
        "initial_beta_checks": len(checks_by_run),
        "next_period_beta_checks": len(checks_by_run) * (len(horizons) - 1),
    }
    write_json(output_dir / "config.json", {
        **identity, "models": list(MODELS), "replicate_seeds": {str(key): value for key, value in seeds.items()},
        "periods": horizons[-1], "beta_star": beta_star,
        "beta": "The estimate applied to set prices in period t, before that period's update",
        "price_rmse": "Root mean square of posted minus oracle prices over the period's assortment",
        "aggregate": "Arithmetic mean across original replicates, separately for every model and period",
        "mean_trajectories_sha256": sha256(output), "verification": verification,
    })
    log(f"Verified {verification['checkpoint_rows']} baseline checkpoints "
        f"({verification['identical_checkpoint_rows']} identical) and "
        f"{verification['next_period_beta_checks']} post-update to next-period beta transitions.")
    log(f"Elapsed seconds: {time.monotonic() - started:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--output-dir", type=Path, help="Defaults to diagnostics inside the baseline results directory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    if sys.byteorder != "little":
        parser.error("The native experiment requires a little-endian system")
    output_dir = (args.output_dir or args.results_dir / "diagnostics").resolve()
    if output_dir == args.results_dir.resolve():
        parser.error("Diagnostic output must have its own directory")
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
