"""Generate the d=2 exponential and adversarial features from Appendix D."""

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
EXPONENTIAL_SCALE = 1.0
EXPONENTIAL_SPAWN_KEY = (DIMENSION, 3)
EXPONENTIAL_FILE = "x_exponential_d2.npy"
ADVERSARIAL_FILE = "x_adversarial_d2.npy"


def write_exponential(path: Path) -> None:
    rng = make_rng(DEFAULT_SEED, EXPONENTIAL_SPAWN_KEY)
    features = np.lib.format.open_memmap(path, mode="w+", dtype=FEATURE_DTYPE, shape=SHAPE)
    for start in range(0, STEPS, CHUNK_STEPS):
        stop = min(start + CHUNK_STEPS, STEPS)
        samples = rng.exponential(EXPONENTIAL_SCALE, size=(stop - start, PRODUCTS, DIMENSION))
        with np.errstate(divide="raise", invalid="raise"):
            samples /= np.linalg.norm(samples, axis=-1, keepdims=True)
        features[start:stop] = samples
    features.flush()


def write_adversarial(path: Path) -> None:
    features = np.lib.format.open_memmap(path, mode="w+", dtype=FEATURE_DTYPE, shape=SHAPE)
    epoch = 1
    first_step = 1
    while first_step <= STEPS:
        last_step = min(2 * first_step - 1, STEPS)
        context = (1.0, 0.0) if epoch % 2 else (0.0, 1.0)
        features[first_step - 1:last_step] = context
        epoch += 1
        first_step *= 2
    features.flush()


def generate(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    source = (DATA_DIR / "metadata.json").read_bytes()
    normal_d2 = json.loads(source)["groups"][str(DIMENSION)]
    metadata = {
        "paper_appendix": "Appendix D, PDF page 38",
        "T": STEPS,
        "N": PRODUCTS,
        "d": DIMENSION,
        "x_shape": SHAPE,
        "x_dtype": FEATURE_DTYPE.name,
        "theta_star": normal_d2["theta_star"],
        "beta_star": normal_d2["beta_star"],
        "parameter_source": {
            "repo_path": "data_synthesis/metadata.json",
            "group": str(DIMENSION),
            "sha256": hashlib.sha256(source).hexdigest(),
        },
        "numpy_version": np.__version__,
        "chunk_steps": CHUNK_STEPS,
        "feature_sets": {
            "exponential": {
                "x_file": EXPONENTIAL_FILE,
                "feature_formula": "Z / ||Z||_2 with independent Exp(scale=1) coordinates",
                "independent_across": ["time steps", "products", "coordinates before normalization"],
                "scale": EXPONENTIAL_SCALE,
                "seed": DEFAULT_SEED,
                "bit_generator": "PCG64",
                "spawn_key": EXPONENTIAL_SPAWN_KEY,
            },
            "adversarial": {
                "x_file": ADVERSARIAL_FILE,
                "epoch_rule": "For 1-based t, epoch k spans 2^(k-1) to min(2^k-1, T)",
                "odd_epoch_feature": [1, 0],
                "even_epoch_feature": [0, 1],
                "same_context_for_all_products_per_step": True,
                "seed": None,
            },
        },
        "reproduction_command_from_repo_root": (
            "python -B data_synthesis/generate_appendix_d_data.py "
            "--output-dir /tmp/dynamic-pricing-appendix-d-d2"
        ),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        write_exponential(staging / EXPONENTIAL_FILE)
        write_adversarial(staging / ADVERSARIAL_FILE)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Generated both feature sets with shape {SHAPE} in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "appendix_d_d2")
    args = parser.parse_args()
    try:
        generate(args.output_dir)
    except FileExistsError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
