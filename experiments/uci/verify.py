"""Independently verify UCI Algorithm 1 and recompute the reported statistics."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np
from scipy.optimize import brentq, minimize, root
from scipy.optimize.elementwise import find_root
from scipy.special import expit, log_ndtr, logsumexp, wrightomega

from .constants import model_constants


HERE = Path(__file__).resolve().parent
CATALOG = HERE.parents[1] / "data_synthesis/uci_car_evaluation/x_d22.npz"
REQUIREMENTS_COMMIT = "72a476ad8111d46157e82a60d9517bc61ddfca04"
MODELS = ("mnl", "logistic", "gumbel", "gaussian", "mmm")
K, D = 100, 22
M = D + 1
RADIUS, BETA_LOWER, BETA_UPPER = 50.0, 1.0, 10.0
THETA_INITIAL, BETA_INITIAL, LAMBDA_0 = 1.0, 2.0, 1.0
# Equation (17) simplifies to (v_min/v_max)^2 / (2(K+1)).
MU_17_UPPER = 1.0 / (2 * (K + 1))
MU = 0.1
LOWER_TRIANGLE = np.tril_indices(M)
LOG_NORMALIZER = 0.5 * np.log(2.0 * np.pi)


def load_catalog(source):
    with np.load(source, allow_pickle=False) as data:
        features = data["x"]
        theta = data["theta_star"]
        beta = float(data["beta_star"].item())
    active = features.nonzero()[1].astype(np.uint8).reshape(-1, 7)
    return active, features / np.sqrt(7.0), features @ theta, beta


def link_fields(link, model):
    """Evaluate q=(V')^-1(link), dq/dlink and log q."""
    if model == "logistic":
        share = expit(link)
        return share, share * expit(-link), -np.logaddexp(0.0, -link)
    if model == "gumbel":
        size = np.exp(link)
        share = -np.expm1(-size)
        return share, size * np.exp(-size), np.log(share)
    if model == "reflected_gumbel":
        size = np.exp(-link)
        share = np.exp(-size)
        return share, size * share, -size
    if model == "gaussian":
        log_share = log_ndtr(link)
        return np.exp(log_share), np.exp(-0.5 * link**2 - LOG_NORMALIZER), log_share
    hypotenuse = np.hypot(1.0, link)
    share = np.where(link >= 0.0, 0.5 * (1.0 + link / hypotenuse),
                     0.5 / (hypotenuse * (hypotenuse - link)))
    return share, 0.5 / hypotenuse**3, np.log(share)


def choice(utilities, model):
    if model == "mnl":
        q = np.exp(utilities - logsumexp(utilities))
        return q, q

    # Isolate the most likely alternative so the equation stays informative
    # even when that alternative's floating-point probability rounds to one.
    largest = np.argmax(utilities)
    others = np.delete(utilities, largest)
    reflected = "reflected_gumbel" if model == "gumbel" else model

    def residual(dual):
        return (link_fields(others - dual, model)[0].sum()
                - link_fields(dual - utilities[largest], reflected)[0])

    dual = brentq(residual, utilities.min() - 30.0, utilities.max() + 30.0, xtol=5e-14)
    return link_fields(utilities - dual, model)[:2]


def pricing_curve(link, model):
    """KKT left side V'(q)+q V''(q) evaluated in link coordinates."""
    if model in ("logistic", "reflected_gumbel"):
        return link + np.exp(link) + (1.0 if model == "logistic" else 0.0)
    if model == "gumbel":
        size = np.exp(link)
        return link + np.expm1(size) / size
    if model == "gaussian":
        log_ratio = log_ndtr(link) + 0.5 * link**2 + LOG_NORMALIZER
        return link + np.exp(log_ratio)
    share, weight, _ = link_fields(link, model)
    return link + share / weight


def inverse_pricing(argument, model):
    # Inverting in V'(q) coordinates preserves the Gaussian tails and
    # avoids subtracting a nearly-one CDF from one for tiny product shares.
    lower = -1_000.0 if model == "mmm" else -300.0
    upper = {"gaussian": 30.0, "gumbel": 6.0}.get(model, 300.0)
    fit = find_root(lambda link, target: pricing_curve(link, model) - target,
                    (lower, upper), args=(argument,),
                    tolerances={"xatol": 2e-14, "xrtol": 2e-15})
    if not np.all(fit.success):
        raise AssertionError(f"{model} KKT inversion failed: {fit.status}")
    return fit.x


def greedy(values, beta, model):
    """Independent nested bracketed solution of the profit simplex KKT equations."""
    if model == "mnl":
        total = logsumexp(values)
        margin = (1.0 + wrightomega(total - 1.0)) / beta
        utilities = np.r_[0.0, values - beta * margin]
        log_q = utilities - logsumexp(utilities)
        return np.full(values.size, margin), wrightomega(total - 1.0) / beta, log_q.min()

    reflected = "reflected_gumbel" if model == "gumbel" else model

    def residual(dual):
        link_products = inverse_pricing(values - dual, model)
        link_outside = inverse_pricing(dual, reflected)
        return link_fields(link_products, model)[0].sum() - link_fields(link_outside, reflected)[0]

    bound = np.max(np.abs(values)) + 100.0
    dual = brentq(residual, -bound, bound, xtol=1e-13)
    products_link = inverse_pricing(values - dual, model)
    outside_link = -inverse_pricing(dual, reflected)
    prices = (values - products_link + outside_link) / beta
    shares, _, log_shares = link_fields(products_link, model)
    log_outside = link_fields(outside_link, model)[2]
    return prices, prices @ shares, min(log_shares.min(), log_outside)


def dense_update(hessian, eta, design, q, v, chosen):
    jacobian = np.diag(v) - np.outer(v, v) / v.sum()
    hessian = hessian + design.T @ jacobian @ design
    gradient = design.T @ q - design[chosen]
    return hessian, eta - np.linalg.solve(hessian, gradient) / MU


def project(hessian, point, radius, lower, upper):
    """Solve the projection with a generic optimizer, then refine its KKT system."""
    theta_norm = np.linalg.norm(point[:-1])
    if theta_norm <= radius and lower <= point[-1] <= upper:
        return point

    metric = hessian / np.linalg.norm(hessian, ord=np.inf)

    def gradient(eta):
        return metric @ (eta - point)

    initial = np.r_[point[:-1] * radius / max(radius, theta_norm), np.clip(point[-1], lower, upper)]
    fit = minimize(
        lambda eta: 0.5 * (eta - point) @ gradient(eta),
        initial, jac=gradient, method="SLSQP",
        bounds=[(None, None)] * D + [(lower, upper)],
        constraints={"type": "ineq", "fun": lambda eta: radius**2 - eta[:-1] @ eta[:-1],
                     "jac": lambda eta: np.r_[-2.0 * eta[:-1], 0.0]},
        options={"ftol": 3e-14, "maxiter": 250},
    )
    beta_face = np.clip(point[-1], lower, upper)
    if abs(fit.x[-1] - lower) < 1e-7:
        beta_face = lower
    elif abs(fit.x[-1] - upper) < 1e-7:
        beta_face = upper
    beta_active = min(abs(fit.x[-1] - lower), abs(fit.x[-1] - upper)) < 1e-7
    ball_active = abs(np.linalg.norm(fit.x[:-1]) - radius) < 1e-7

    def stationarity(state):
        eta = state[:M]
        residual = gradient(eta)
        if beta_active:
            residual[-1] = eta[-1] - beta_face
        if ball_active:
            residual[:-1] += state[-1] * eta[:-1]
            return np.r_[residual, eta[:-1] @ eta[:-1] - radius**2]
        return residual

    guess = fit.x
    if ball_active:
        guess = np.r_[guess, -guess[:-1] @ gradient(guess)[:-1] / radius**2]
    refined = root(stationarity, guess, tol=2e-11).x
    np.testing.assert_allclose(stationarity(refined), 0.0, atol=3e-9, err_msg=fit.message)
    result = refined[:M]
    beta_gradient = gradient(result)[-1]
    assert np.linalg.norm(result[:-1]) <= radius + 1e-9
    assert lower - 1e-9 <= result[-1] <= upper + 1e-9
    if ball_active:
        assert refined[-1] >= -1e-9
    if beta_active:
        assert beta_gradient >= -1e-9 if beta_face == lower else beta_gradient <= 1e-9
    return result


def invoke(binary, args, values):
    fields = " ".join(str(value) for part in values for value in np.ravel(part))
    return subprocess.check_output([str(binary), *map(str, args)], input=fields, text=True)


def check_solvers(harness, truth, beta_star, rng):
    values_cases = (
        np.zeros(K),
        rng.choice(truth, K, replace=False),
        np.linspace(-32.0, 32.0, K),
        np.r_[-RADIUS, np.full(K - 1, RADIUS)],
    )
    utility_cases = (
        np.r_[0.0, rng.uniform(-8.0, 3.0, K)],
        np.r_[0.0, np.linspace(-45.0, 15.0, K)],
        np.r_[0.0, np.linspace(-180.0, -60.0, K)],
        np.r_[0.0, 60.0, np.linspace(-60.0, -30.0, K - 1)],
    )
    for index, model in enumerate(MODELS):
        errors = np.zeros(5)
        for values, utilities in zip(values_cases, utility_cases, strict=True):
            result = np.fromstring(invoke(harness, ("solver", index), (beta_star, values, utilities)), sep=" ")
            prices, probs, weights = np.split(result[2:], (K, 2 * K + 1))
            reference_prices, reference_revenue, reference_min_log = greedy(values, beta_star, model)
            ref_probs, ref_weights = choice(utilities, model)
            actual = (prices, result[0], result[1], probs, weights)
            expected = (reference_prices, reference_revenue, reference_min_log, ref_probs, ref_weights)
            for observed, target, tolerance in zip(actual, expected, (4e-10, 4e-10, 3e-7, 4e-11, 4e-11), strict=True):
                np.testing.assert_allclose(observed, target, atol=tolerance, rtol=3e-12, err_msg=model)
            errors = np.maximum(errors, [np.max(np.abs(x - y)) for x, y in zip(actual, expected, strict=True)])
            np.testing.assert_allclose(probs.sum(), 1.0, atol=4e-12, rtol=0)
            # Independently validate the demand Jacobian with a finite difference.
            direction = rng.normal(size=K + 1)
            epsilon = 2e-5
            finite_difference = (choice(utilities + epsilon * direction, model)[0]
                                 - choice(utilities - epsilon * direction, model)[0]) / (2.0 * epsilon)
            analytical = weights * (direction - weights @ direction / weights.sum())
            np.testing.assert_allclose(analytical, finite_difference, atol=4e-8, rtol=1e-6, err_msg=model)
        print(f"{model} max solver differences (price, revenue, log minimum share, q, v): "
              + ", ".join(f"{error:.3g}" for error in errors), flush=True)


def check_update(harness, active, features, rng):
    assortment = rng.choice(len(features), K, replace=False)
    prices = rng.uniform(0.3, 7.0, size=K)
    design = np.vstack((np.zeros(M), np.column_stack((features[assortment], -prices))))
    chosen = 7
    factor = rng.normal(size=(M, M))
    hessian = factor @ factor.T + np.eye(M)
    q = np.eye(K + 1)[chosen]
    v = rng.uniform(0.01, 0.04, K + 1)
    theta_direction = rng.normal(size=D)
    theta_direction /= np.linalg.norm(theta_direction)
    maximum = 0.0
    for theta_norm, beta in ((1.0, 3.0), (1.0, 0.4), (1.0, 10.8), (5.0, 3.0), (5.0, -1.0), (5.0, 13.0)):
        point = np.r_[theta_direction * theta_norm, beta]
        radius = 2.0
        reference_hessian, reference_point = dense_update(hessian, point, design, q, v, chosen)
        expected = project(reference_hessian, reference_point, radius, BETA_LOWER, BETA_UPPER)
        inputs = (radius, BETA_LOWER, BETA_UPPER, chosen, point, hessian[LOWER_TRIANGLE],
                  active[assortment], prices, q, v)
        result = np.fromstring(invoke(harness, ("update",), inputs), sep=" ")
        np.testing.assert_allclose(result[:M], expected, atol=3e-10, rtol=0.0)
        np.testing.assert_allclose(result[M:], reference_hessian[LOWER_TRIANGLE], atol=3e-13, rtol=0.0)
        maximum = max(maximum, np.max(np.abs(result[:M] - expected)))
    print(f"Dense Fenchel–Young Hessian and six projection cases agree (max eta error {maximum:.3g}).", flush=True)


def shocks_change_price(model, alpha, epsilon, horizon):
    if model == "gaussian":
        # Gaussian's alpha underflows to zero before prices are computed.
        assert alpha == 0.0
        return False
    if model != "mmm":
        # MNL, logistic and Gumbel have q V''(q) >= 1, hence p >= 1/beta_upper.
        assert alpha < 0.5 * math.ulp(1.0 / BETA_UPPER)
        return False
    # Bound the unshocked MMM price using the paper's price-recovery map.
    max_derivative = (1.0 - 2.0 * epsilon) / (2.0 * math.sqrt(epsilon * (1.0 - epsilon)))
    max_price = (RADIUS + 2.0 * max_derivative) / BETA_LOWER
    smallest_shock = alpha * min(1.0, (M / horizon)**0.25)
    assert smallest_shock > math.ulp(max_price)
    return True


def check_trajectories(binary, harness, catalog_path, features, truth, beta_star, steps):
    seed = 928745226
    draws = np.fromstring(invoke(harness, ("random",), (seed, steps)), sep=" ").reshape(steps, 2 * K + 1)
    assortments = draws[:, :K].astype(int)
    signs = draws[:, K:2 * K]
    uniforms = draws[:, -1]
    assert all(len(set(row)) == K and 0 <= row.min() <= row.max() < len(features) for row in assortments)
    assert set(signs.ravel()) == {-1.0, 1.0}
    assert np.all((0 <= uniforms) & (uniforms < 1))
    for model in MODELS:
        constants = model_constants(model, K, RADIUS, BETA_UPPER, math.sqrt(12 / 7))
        eta = np.r_[np.full(D, THETA_INITIAL), BETA_INITIAL]
        hessian = LAMBDA_0 * np.eye(M)
        regret = posted_sum = oracle_sum = 0.0
        reference_trace = np.empty((steps, 2))
        for t, (assortment, sign, uniform) in enumerate(zip(assortments, signs, uniforms, strict=True), 1):
            x = features[assortment]
            values = truth[assortment]
            prices, _, learner_log_share = greedy(x @ eta[:-1], eta[-1], model)
            oracle_prices, oracle, oracle_log_share = greedy(values, beta_star, model)
            assert min(learner_log_share, oracle_log_share) >= constants.epsilon_log
            posted = prices + constants.alpha_g * min(1.0, (M / t)**0.25) * sign
            reference_trace[t - 1] = eta[-1], np.linalg.norm(posted - oracle_prices) / math.sqrt(K)
            q_true, _ = choice(np.r_[0.0, values - beta_star * posted], model)
            revenue = posted @ q_true[1:]
            assert oracle - revenue >= -1e-10
            regret += oracle - revenue
            posted_sum += revenue
            oracle_sum += oracle
            chosen = min(K, np.searchsorted(np.cumsum(q_true), uniform, side="right"))
            design = np.vstack((np.zeros(M), np.column_stack((x, -posted))))
            q, v = choice(design @ eta, model)
            hessian, point = dense_update(hessian, eta, design, q, v, chosen)
            eta = project(hessian, point, RADIUS, BETA_LOWER, BETA_UPPER)
        command = [str(arg) for arg in (binary, "trajectory", model, seed, constants.alpha_g, constants.epsilon_log,
                   RADIUS, BETA_LOWER, BETA_UPPER, steps, catalog_path)]
        diagnostics = catalog_path.with_name(f"{model}-diagnostics.bin")
        native = subprocess.check_output([*command, str(diagnostics)], text=True)
        assert native == subprocess.check_output(command, text=True)
        trace = np.fromfile(diagnostics, dtype="<f8").reshape(steps, 2)
        np.testing.assert_allclose(trace, reference_trace, atol=8e-9, rtol=2e-10, err_msg=model)
        trace_error = np.max(np.abs(trace - reference_trace), axis=0)
        rows = list(csv.DictReader(native.splitlines()))
        assert len(rows) == 1 and int(rows[0]["T"]) == steps
        columns = ("regret", "pseudo_revenue", "oracle_revenue", "beta", "theta_norm")
        result = np.array([float(rows[0][key]) for key in columns])
        reference = (regret, posted_sum, oracle_sum, eta[-1], np.linalg.norm(eta[:-1]))
        np.testing.assert_allclose(result, reference, atol=8e-9, rtol=2e-10, err_msg=model)
        total = int(rows[0]["shocks_total"])
        changed = int(rows[0]["shocks_changed"])
        assert total == K * steps
        assert changed == (total if shocks_change_price(model, constants.alpha_g, constants.epsilon_g, steps) else 0)
        print(f"{model} production {steps}-period trajectory: regret error {abs(result[0] - regret):.3g}, "
              f"max checkpoint difference {np.max(np.abs(result - reference)):.3g}, "
              f"max beta and price RMSE differences {trace_error[0]:.3g}, {trace_error[1]:.3g}.", flush=True)


def check_results(directory):
    with (directory / "config.json").open(encoding="utf-8") as source:
        config = json.load(source)["experiment"]
    with (directory / "regret_runs.csv").open(newline="", encoding="utf-8") as source:
        runs = list(csv.DictReader(source))
    with (directory / "regret_summary.csv").open(newline="", encoding="utf-8") as source:
        summary = list(csv.DictReader(source))

    horizons = np.arange(10_000, 1_000_001, 49_500).tolist()
    repetitions = 20
    assert config["requirements_commit"] == REQUIREMENTS_COMMIT
    assert config["horizons"] == horizons and config["repetitions"] == repetitions
    assert (config["N"], config["K"], config["d"], config["m"]) == (1728, K, D, M)
    assert (config["theta_radius"], config["beta_lower"], config["beta_upper"]) == (RADIUS, BETA_LOWER, BETA_UPPER)
    assert config["theta_initial"] == [THETA_INITIAL] * D
    assert (config["beta_initial"], config["lambda_0"], config["mu"]) == (BETA_INITIAL, LAMBDA_0, MU)
    assert (config["mu_floor"], config["mu_eq17_upper_bound"]) == (MU, MU_17_UPPER)
    run_index = {(row["model"], int(row["replicate"]), int(row["T"])): row for row in runs}
    summary_index = {(row["model"], int(row["T"])): row for row in summary}
    expected = {(model, time) for model in MODELS for time in horizons}
    assert len(runs) == len(run_index) == len(expected) * repetitions
    assert len(summary) == len(summary_index) and set(summary_index) == expected
    expected_runs = {(model, replicate, time) for model, time in expected for replicate in range(1, repetitions + 1)}
    assert set(run_index) == expected_runs

    columns = ("regret", "pseudo_revenue", "oracle_revenue", "beta", "theta_norm")
    for model in MODELS:
        constants = config["constants"][model]
        min_curvatures = {
            "mnl": 1.0 / (1.0 - constants["epsilon_g"]),
            "logistic": 4.0, "gumbel": math.e, "gaussian": math.sqrt(2.0 * math.pi), "mmm": 2.0,
        }
        assert math.isclose(constants["m2_g"], min_curvatures[model], rel_tol=1e-15)
        log_alpha = constants["epsilon_log"] + math.log(2.0 * min_curvatures[model] / BETA_UPPER)
        assert math.isclose(constants["alpha_log"], log_alpha, rel_tol=1e-15)
        assert math.isclose(constants["alpha_g"], math.exp(log_alpha), rel_tol=1e-15)
        assert constants["v_min_log"] <= constants["v_max_log"]
        log_paper_mu = 2.0 * (constants["v_min_log"] - constants["v_max_log"]) + math.log(MU_17_UPPER)
        assert math.isclose(constants["mu_eq17_log"], log_paper_mu, rel_tol=1e-15)
        assert math.isclose(constants["mu_eq17"], math.exp(log_paper_mu), rel_tol=1e-15)
        assert constants["mu"] == max(math.exp(log_paper_mu), MU)
        all_shocks_change = shocks_change_price(model, constants["alpha_g"], constants["epsilon_g"], horizons[-1])
        for replicate in range(1, repetitions + 1):
            seed = np.random.SeedSequence([config["master_seed"], replicate]).generate_state(1, dtype=np.uint64)[0]
            assert int(config["replicate_seeds"][str(replicate)]) == int(seed)
            rows = [run_index[model, replicate, time] for time in horizons]
            assert all(int(row["seed"]) == int(seed) for row in rows)
            values = np.array([[float(row[column]) for column in columns] for row in rows]).T
            assert np.isfinite(values).all()
            regret, posted, oracle, beta, norm = values
            np.testing.assert_allclose(regret, oracle - posted, atol=5e-6, rtol=2e-8)
            assert np.all(np.diff(regret, prepend=0.0) >= -1e-7)
            assert np.all((BETA_LOWER - 1e-8 <= beta) & (beta <= BETA_UPPER + 1e-8))
            assert np.all((0 <= norm) & (norm <= RADIUS + 1e-7))
            changed = np.array([int(row["shocks_changed"]) for row in rows])
            totals = np.array([int(row["shocks_total"]) for row in rows])
            np.testing.assert_array_equal(totals, np.array(horizons) * K)
            np.testing.assert_array_equal(changed, totals if all_shocks_change else np.zeros_like(totals))
        for time in horizons:
            rows = [run_index[model, replicate, time] for replicate in range(1, repetitions + 1)]
            block = summary_index[model, time]
            assert int(block["replicates"]) == repetitions
            for column in columns:
                values = np.array([float(row[column]) for row in rows])
                np.testing.assert_allclose(float(block[f"mean_{column}"]), values.mean(), atol=1e-10, rtol=1e-13)
            regret = np.array([float(row["regret"]) for row in rows])
            deviation = np.std(regret, ddof=1)
            np.testing.assert_allclose(float(block["sd_regret"]), deviation, atol=1e-10, rtol=1e-13)
            np.testing.assert_allclose(float(block["se_regret"]), deviation / np.sqrt(repetitions),
                                       atol=1e-10, rtol=1e-13)
            for column in ("shocks_changed", "shocks_total"):
                assert int(block[column]) == sum(int(row[column]) for row in rows)
    print(f"Verified {len(runs)} trajectory checkpoints and independently recomputed all "
          f"{len(summary)} summary rows.", flush=True)
    if (directory / "plot_config.json").exists():
        check_plot_exports(directory, summary_index)


def check_plot_exports(directory, summary):
    with (directory / "plot_config.json").open(encoding="utf-8") as source:
        plot = json.load(source)
    actual_hash = hashlib.sha256((directory / "regret_summary.csv").read_bytes()).hexdigest()
    assert plot["summary_sha256"] == actual_hash
    references = {model: float(summary[model, 10_000]["mean_regret"]) / 100.0 for model in MODELS}
    references["comparison"] = sum(references.values()) / len(MODELS)
    paths = {model: directory / "figures" / model / f"uci_{model}_regret" for model in MODELS}
    paths["comparison"] = directory / "uci_regret"
    count = 0
    assert plot["reference_coefficients"].keys() == references.keys()
    for series, stem in paths.items():
        assert math.isclose(plot["reference_coefficients"][series], references[series], rel_tol=1e-15)
        for panel in ("two_panel", "panel1", "panel2"):
            for extension, magic in (("png", b"\x89PNG\r\n\x1a\n"), ("eps", b"%!PS-Adobe")):
                artifact = stem.parent / f"{stem.name}_{panel}.{extension}"
                with artifact.open("rb") as source:
                    assert source.read(len(magic)) == magic, artifact
                count += 1
    print(f"Verified {count} PNG/EPS exports and all {len(references)} square-root reference coefficients.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CATALOG)
    parser.add_argument("--cxx", default="g++")
    parser.add_argument("--cxxflags", default="-O3 -march=native -std=c++17 -fno-math-errno")
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--results-only", action="store_true")
    args = parser.parse_args()
    if args.results_only and args.results is None:
        parser.error("--results-only requires --results")
    if not 2 <= args.steps < 10_000:
        parser.error("--steps must be in [2, 10000)")
    assert MU_17_UPPER < MU
    print(f"Equation (17) gives mu <= {MU_17_UPPER:.8g}; the required max gives mu = {MU:g}.", flush=True)
    if not args.results_only:
        with tempfile.TemporaryDirectory(prefix="uci-verify-") as directory:
            directory = Path(directory)
            binary, harness, catalog_path = (directory / name for name in ("engine", "verify", "catalog.bin"))
            for source, output in (("engine.cpp", binary), ("verify_native.cpp", harness)):
                subprocess.run([args.cxx, *shlex.split(args.cxxflags), str(HERE / source), "-o", str(output)],
                               check=True)
            active, features, truth, beta = load_catalog(args.data)
            with catalog_path.open("wb") as output:
                output.write(active.tobytes())
                output.write(truth.astype("<f8").tobytes())
                output.write(np.asarray(beta, dtype="<f8").tobytes())
            rng = np.random.default_rng(513916)
            check_solvers(harness, truth, beta, rng)
            check_update(harness, active, features, rng)
            check_trajectories(binary, harness, catalog_path, features, truth, beta, args.steps)
    if args.results is not None:
        check_results(args.results)


if __name__ == "__main__":
    main()
