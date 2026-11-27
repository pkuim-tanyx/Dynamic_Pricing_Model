"""Generate reproducible product features and ground-truth parameters."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np


STEPS = 1_000_000
PRODUCTS = 10
DIMENSIONS = (2, 10, 50)
CHUNK_STEPS = 10_000
DEFAULT_SEED = 20261126
THETA_RADIUS = 5.0
BETA_RANGE = (1.0, 2.0)
FEATURE_DTYPE = np.dtype("<f4")


def make_rng(seed: int, spawn_key: tuple[int, int]) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=spawn_key)))


def generate(output: Path, seed: int) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "seed": seed,
        "bit_generator": "PCG64",
        "numpy_version": np.__version__,
        "T": STEPS,
        "N": PRODUCTS,
        "chunk_steps": CHUNK_STEPS,
        "feature_formula": "Z / ||Z||_2, Z ~ N(0, I_d)",
        "theta_distribution": "uniform by volume in a Euclidean ball",
        "theta_radius": THETA_RADIUS,
        "beta_distribution": "uniform",
        "beta_range": BETA_RANGE,
        "groups": {},
    }

    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        for d in DIMENSIONS:
            spawn_keys = {"x": (d, 0), "theta_star": (d, 1), "beta_star": (d, 2)}
            feature_rng = make_rng(seed, spawn_keys["x"])
            theta_rng = make_rng(seed, spawn_keys["theta_star"])
            beta_rng = make_rng(seed, spawn_keys["beta_star"])

            direction = theta_rng.standard_normal(d)
            radius = THETA_RADIUS * theta_rng.random() ** (1.0 / d)
            theta_star = radius * (direction / np.linalg.norm(direction))
            beta_star = float(beta_rng.uniform(*BETA_RANGE))

            filename = f"x_d{d}.npy"
            shape = (STEPS, PRODUCTS, d)
            x = np.lib.format.open_memmap(staging / filename, mode="w+", dtype=FEATURE_DTYPE, shape=shape)
            for start in range(0, STEPS, CHUNK_STEPS):
                stop = min(start + CHUNK_STEPS, STEPS)
                samples = feature_rng.standard_normal((stop - start, PRODUCTS, d))
                samples /= np.linalg.norm(samples, axis=-1, keepdims=True)
                x[start:stop] = samples
            x.flush()
            del x

            metadata["groups"][str(d)] = {
                "x_file": filename,
                "x_shape": shape,
                "x_dtype": FEATURE_DTYPE.name,
                "spawn_keys": spawn_keys,
                "theta_star": theta_star.tolist(),
                "theta_star_norm": float(np.linalg.norm(theta_star)),
                "beta_star": beta_star,
            }
            print(f"Generated {filename} with shape {shape}", flush=True)

        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    generate(args.output_dir, args.seed)


if __name__ == "__main__":
    main()
