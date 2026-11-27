"""Reproduce all three non-Gaussian d=2 feature sets in one directory."""

import argparse
import json
import tempfile
from pathlib import Path

from generate_appendix_d_data import generate as generate_appendix_d
from generate_uniform_data import generate as generate_uniform


DATA_DIR = Path(__file__).resolve().parent
SHARED_FIELDS = (
    "T", "N", "d", "x_shape", "x_dtype", "theta_star", "beta_star",
    "parameter_source", "numpy_version", "chunk_steps",
)
REPRODUCTION_FIELD = "reproduction_command_from_repo_root"


def combine_metadata(appendix: dict, uniform: dict) -> dict:
    shared = {key: appendix[key] for key in SHARED_FIELDS}
    for key, value in shared.items():
        if uniform[key] != value:
            raise ValueError(f"Metadata differs on {key}")

    feature_sets = {
        name: {"paper_appendix": appendix["paper_appendix"], **settings}
        for name, settings in appendix["feature_sets"].items()
    }
    feature_sets["uniform"] = {
        key: value for key, value in uniform.items()
        if key not in shared and key != REPRODUCTION_FIELD
    }
    return {
        **shared,
        "feature_sets": feature_sets,
        REPRODUCTION_FIELD: (
            "python -B data_synthesis/generate_non_gaussian_d2_data.py "
            "--output-dir /tmp/dynamic-pricing-non-gaussian-d2"
        ),
    }


def generate(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        workspace = Path(temporary)
        appendix_dir = workspace / "appendix"
        uniform_dir = workspace / "uniform"
        generate_appendix_d(appendix_dir)
        generate_uniform(uniform_dir)

        appendix = json.loads((appendix_dir / "metadata.json").read_text(encoding="utf-8"))
        uniform = json.loads((uniform_dir / "metadata.json").read_text(encoding="utf-8"))
        merged = combine_metadata(appendix, uniform)
        staging = workspace / "dataset"
        staging.mkdir()
        for name, settings in merged["feature_sets"].items():
            source = uniform_dir if name == "uniform" else appendix_dir
            filename = settings["x_file"]
            (source / filename).rename(staging / filename)
        (staging / "metadata.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Generated all three feature sets in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "non_gaussian_d2")
    args = parser.parse_args()
    try:
        generate(args.output_dir)
    except FileExistsError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
