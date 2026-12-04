"""Generate the static UCI Car Evaluation catalog and its pricing parameters."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import shlex
import tempfile

import numpy as np
import scipy
from scipy.optimize import minimize, root
from scipy.special import expit


HORIZON = 1_000_000
MAX_ASSORTMENT_SIZE = 100
BETA_STAR = 5.0
SOURCE_URL = "https://archive.ics.uci.edu/static/public/19/data.csv"
SCHEMA = (
    ("buying", ("vhigh", "high", "med", "low")),
    ("maint", ("vhigh", "high", "med", "low")),
    ("doors", ("2", "3", "4", "5more")),
    ("persons", ("2", "4", "more")),
    ("lug_boot", ("small", "med", "big")),
    ("safety", ("low", "med", "high")),
)
LABEL_COUNTS = {"unacc": 1210, "acc": 384, "good": 69, "vgood": 65}
FEATURE_NAMES = ["intercept", *(f"{name}={level}" for name, levels in SCHEMA for level in levels)]


def encode_catalog(source):
    rows = list(csv.reader(io.StringIO(source.decode("utf-8-sig"))))
    if not rows or rows[0] != [*(name for name, _ in SCHEMA), "class"]:
        raise ValueError("Expected the official UCI CSV header")
    records = rows[1:]
    if any(len(record) != len(rows[0]) for record in records):
        raise ValueError("Expected seven fields per vehicle")

    ratings = [record[-1] for record in records]
    configurations = {tuple(record[:-1]) for record in records}
    if Counter(ratings) != LABEL_COUNTS or len(configurations) != len(records):
        raise ValueError("Expected 1,728 unique configurations with the official class counts")

    values = np.asarray(records)[:, :-1]
    raw = np.zeros((len(records), len(FEATURE_NAMES)), dtype=np.uint8)
    raw[:, 0] = 1
    start = 1
    for field, (_, levels) in enumerate(SCHEMA):
        stop = start + len(levels)
        raw[:, start:stop] = values[:, field, None] == levels
        start = stop
    if not np.all(raw.sum(axis=1) == len(SCHEMA) + 1):
        raise ValueError("Unexpected category in the UCI CSV")
    return raw, np.asarray(ratings) != "unacc"


def fit_rating_preferences(catalog, positive):
    raw = catalog.astype(np.float64)
    signed_labels = np.where(positive, 1.0, -1.0)

    def objective(theta):
        margins = signed_labels * (raw @ theta)
        value = np.logaddexp(0.0, -margins).sum()
        gradient = raw.T @ (-signed_labels * expit(-margins))
        norm = np.linalg.norm(theta)
        if norm:
            gradient += theta / norm
        return float(value + norm), gradient

    initial = np.zeros(raw.shape[1])
    initial[0] = np.log(positive.sum() / (~positive).sum())
    fit = minimize(
        objective, initial, jac=True, method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
    )
    if not fit.success:
        raise RuntimeError(f"Logistic fit failed: {fit.message}")

    # Refine the stationary point after the objective-reduction stopping criterion.
    refined = root(lambda theta: objective(theta)[1], fit.x, tol=1e-11)
    value, gradient = objective(refined.x)
    residual = float(np.linalg.norm(gradient, ord=np.inf))
    if not np.isfinite(value) or not np.isfinite(residual) or residual > 1e-8 or value > fit.fun + 1e-10:
        raise RuntimeError(f"Could not verify the logistic optimum: {refined.message}, residual {residual:g}")
    return refined.x, value, residual


def generate(input_path, output):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    source = input_path.read_bytes()
    catalog, positive = encode_catalog(source)
    theta_star, objective, gradient_residual = fit_rating_preferences(catalog, positive)

    filename = "x_d22.npz"
    metadata = {
        "T": HORIZON,
        "N": len(catalog),
        "K": MAX_ASSORTMENT_SIZE,
        "d": catalog.shape[1],
        "x_shape": list(catalog.shape),
        "x_dtype": catalog.dtype.name,
        "x_file": filename,
        "x_key": "x",
        "axes": ["product", "feature"],
        "storage": "One two-dimensional catalog shared by all periods in a compressed NumPy archive",
        "time_invariant": True,
        "product_order": "Original UCI CSV row order",
        "feature_names": FEATURE_NAMES,
        "feature_encoding": "Intercept and full one-hot encoding with unscaled 0 and 1 values",
        "source_doi": "10.24432/C5JP48",
        "source_credit": "Marko Bohanec, Car Evaluation, UCI Machine Learning Repository",
        "source_license": "CC BY 4.0",
        "source_url": SOURCE_URL,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_key": "source_csv",
        "article_doi": "10.1287/opre.2018.1832",
        "article_section": "7.3",
        "labels": {"negative": ["unacc"], "positive": ["acc", "good", "vgood"]},
        "label_counts": LABEL_COUNTS,
        "fit_objective": "Sum of Bernoulli negative log likelihood for both labels plus 1 * L2 norm",
        "fit_penalty": "Unsquared L2 norm, including the intercept",
        "fit_solver": "SciPy L-BFGS-B with analytic gradient, then root refinement and residual check",
        "fit_objective_value": objective,
        "fit_gradient_linf": gradient_residual,
        "theta_star": theta_star.tolist(),
        "theta_star_norm": float(np.linalg.norm(theta_star)),
        "beta_star": BETA_STAR,
        "random_seed": None,
        "dependencies": {"numpy": np.__version__, "scipy": scipy.__version__},
        "generation_command": shlex.join([
            "python", "-B", "data_synthesis/generate_uci_car_evaluation.py",
            "--input", str(input_path), "--output-dir", str(output),
        ]),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        np.savez_compressed(
            staging / filename,
            x=catalog,
            theta_star=theta_star,
            beta_star=np.float64(BETA_STAR),
            T=np.int64(HORIZON),
            K=np.int64(MAX_ASSORTMENT_SIZE),
            feature_names=np.array(FEATURE_NAMES),
            source_csv=np.frombuffer(source, dtype=np.uint8),
        )
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Generated {output / filename} with shape {catalog.shape}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Official UCI data.csv")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "uci_car_evaluation")
    args = parser.parse_args()
    generate(args.input, args.output_dir)


if __name__ == "__main__":
    main()
