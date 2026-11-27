"""Generate d=2 product features by normalizing independent U[-1, 1] draws."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from generate_data import CHUNK_STEPS, DEFAULT_SEED, FEATURE_DTYPE, PRODUCTS, STEPS, make_rng


DATA_DIR = Path(__file__).resolve().parent
DIMENSION = 2
SHAPE = (STEPS, PRODUCTS, DIMENSION)
UNIFORM_BOUNDS = (-1.0, 1.0)
UNIFORM_SPAWN_KEY = (DIMENSION, 4)
FEATURE_FILE = "x_uniform_d2.npy"


def generate(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    source = (DATA_DIR / "metadata.json").read_bytes()
    normal_d2 = json.loads(source)["groups"][str(DIMENSION)]
    metadata = {
        "T": STEPS,
        "N": PRODUCTS,
        "d": DIMENSION,
        "x_file": FEATURE_FILE,
        "x_shape": SHAPE,
        "x_dtype": FEATURE_DTYPE.name,
        "feature_formula": "U / ||U||_2 with independent U[-1, 1] coordinates",
        "uniform_bounds": UNIFORM_BOUNDS,
        "independent_across": ["time steps", "products", "coordinates before normalization"],
        "theta_star": normal_d2["theta_star"],
        "beta_star": normal_d2["beta_star"],
        "parameter_source": {
            "repo_path": "data_synthesis/metadata.json",
            "group": str(DIMENSION),
            "sha256": hashlib.sha256(source).hexdigest(),
        },
        "seed": DEFAULT_SEED,
        "bit_generator": "PCG64",
        "spawn_key": UNIFORM_SPAWN_KEY,
        "numpy_version": np.__version__,
        "chunk_steps": CHUNK_STEPS,
        "reproduction_command_from_repo_root": (
            "python -B data_synthesis/generate_uniform_data.py "
            "--output-dir /tmp/dynamic-pricing-uniform-d2"
        ),
    }

    rng = make_rng(DEFAULT_SEED, UNIFORM_SPAWN_KEY)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        features = np.lib.format.open_memmap(
            staging / FEATURE_FILE, mode="w+", dtype=FEATURE_DTYPE, shape=SHAPE
        )
        for start in range(0, STEPS, CHUNK_STEPS):
            stop = min(start + CHUNK_STEPS, STEPS)
            samples = rng.uniform(*UNIFORM_BOUNDS, size=(stop - start, PRODUCTS, DIMENSION))
            with np.errstate(divide="raise", invalid="raise"):
                samples /= np.linalg.norm(samples, axis=-1, keepdims=True)
            features[start:stop] = samples
        features.flush()
        del features
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Generated {FEATURE_FILE} with shape {SHAPE} in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "uniform_d2")
    args = parser.parse_args()
    try:
        generate(args.output_dir)
    except FileExistsError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
