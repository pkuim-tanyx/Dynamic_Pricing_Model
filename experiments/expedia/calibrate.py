"""Search-level Fenchel--Young/Brier bilevel calibration for Expedia."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from .data import build_market, preprocess, read_data, save_market
from .demand import basis_prime, basis_verification, choice, generate_bases, make_model, v, vprime, vsecond


LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3)
FOLD_SEED = 20261228
START_SEEDS = (20261226, 20261227)
INNER_TOL = 1e-9
OUTER_TOL = 2e-8
OUTER_MAX_STEPS = 200
CHECKPOINT_VERSION = 1


@njit(cache=True)
def evaluate_choices(utility, offsets, chosen, model, need_objective):
    probabilities = np.empty(len(utility))
    inverse_curvature = np.empty(len(utility))
    objective = 0.0
    correction = 0.0
    for search in range(len(offsets) - 1):
        lo, hi = offsets[search], offsets[search + 1]
        q = choice(utility[lo:hi], model)
        probabilities[lo:hi] = q
        search_value = 0.0
        for local, probability in enumerate(q):
            row = lo + local
            inverse_curvature[row] = 1.0 / vsecond(probability, model)
            if need_objective:
                search_value += probability * utility[row] - v(probability, model)
        if need_objective:
            search_value -= utility[lo + chosen[search]]
            adjusted = search_value - correction
            total = objective + adjusted
            correction = (total - objective) - adjusted
            objective = total
    return probabilities, inverse_curvature, objective


@njit(cache=True)
def weighted_search_sums(design, offsets, weight):
    weighted_sums = np.zeros((len(offsets) - 1, design.shape[1]))
    for search in range(len(offsets) - 1):
        lo, hi = offsets[search], offsets[search + 1]
        weight_sum = 0.0
        for row in range(lo, hi):
            weight_sum += weight[row]
            for col in range(design.shape[1]):
                weighted_sums[search, col] += weight[row] * design[row, col]
        weighted_sums[search] /= np.sqrt(weight_sum)
    return weighted_sums


@njit(cache=True)
def brier_contractions(q, weights, offsets, chosen, bases):
    # Multiplying by J = diag(w) - w w^T / sum(w) means weighted centering.
    n_columns = len(bases)
    j_residual = np.empty(len(q))
    j_basis = np.empty((len(q), n_columns))
    direct_gradient = np.zeros(n_columns)
    scores = np.empty(len(chosen))
    for search in range(len(chosen)):
        lo, hi = offsets[search], offsets[search + 1]
        y = lo + chosen[search]
        weight_sum = 0.0
        wr_sum = 0.0
        scores[search] = 0.0
        wh_sum = np.zeros(n_columns)
        for row in range(lo, hi):
            w_row = weights[row]
            residual = q[row] - (row == y)
            scores[search] += residual * residual
            weight_sum += w_row
            wr_sum += w_row * residual
            for col in range(n_columns):
                prime = basis_prime(q[row], bases, col)
                j_basis[row, col] = prime
                wh_sum[col] += w_row * prime
        wr_mean = wr_sum / weight_sum
        for row in range(lo, hi):
            w_row = weights[row]
            residual = q[row] - (row == y)
            j_residual[row] = w_row * (residual - wr_mean)
            for col in range(n_columns):
                direct_gradient[col] -= 2 * j_basis[row, col] * j_residual[row]
                j_basis[row, col] = w_row * (j_basis[row, col] - wh_sum[col] / weight_sum)
    return scores, j_residual, j_basis, direct_gradient


@njit(cache=True)
def predict(utility, offsets, model):
    q = np.empty(len(utility))
    max_sum_residual = 0.0
    for search in range(len(offsets) - 1):
        lo, hi = offsets[search], offsets[search + 1]
        q[lo:hi] = choice(utility[lo:hi], model)
        max_sum_residual = max(max_sum_residual, abs(np.sum(q[lo:hi]) - 1.0))
    return q, max_sum_residual


@njit(cache=True)
def brier_scores(q, offsets, chosen):
    scores = np.empty(len(chosen))
    for search in range(len(chosen)):
        lo, hi = offsets[search], offsets[search + 1]
        residual_sq = 0.0
        for row in range(lo, hi):
            residual = q[row] - (row == lo + chosen[search])
            residual_sq += residual * residual
        scores[search] = residual_sq
    return scores


class BilevelProblem:
    def __init__(self, data, bases, regularizer):
        self.design = np.ascontiguousarray(data.design)
        self.offsets = np.ascontiguousarray(data.offsets)
        self.chosen = np.ascontiguousarray(data.chosen)
        self.n = len(self.chosen)
        self.bases = bases
        self.regularizer = regularizer
        self.eye = regularizer * np.eye(self.design.shape[1])
        self.observed_sum = self.design[self.offsets[:-1] + self.chosen].sum(axis=0)
        self.eta = np.zeros(self.design.shape[1])

    def value_and_gradient(self, eta, model):
        q, weight, value = evaluate_choices(
            self.design @ eta, self.offsets, self.chosen, model, True
        )
        value = value / self.n + 0.5 * self.regularizer * (eta @ eta)
        gradient = (self.design.T @ q - self.observed_sum) / self.n + self.regularizer * eta
        return value, gradient, q, weight

    def hessian(self, weight):
        group_sums = weighted_search_sums(self.design, self.offsets, weight)
        # Use BLAS for the two weighted Gram matrices.
        weighted = self.design * np.sqrt(weight[:, None])
        curvature = (weighted.T @ weighted - group_sums.T @ group_sums) / self.n
        return curvature + self.eye

    def solve_inner(self, model):
        eta = self.eta.copy()
        value, gradient, q, weight = self.value_and_gradient(eta, model)
        for iteration in range(101):
            gradient_norm = float(np.linalg.norm(gradient))
            if gradient_norm <= INNER_TOL:
                self.eta = eta
                return eta, q, weight, gradient_norm, iteration
            solver = cho_factor(self.hessian(weight), lower=True, check_finite=False)
            direction = -cho_solve(solver, gradient, check_finite=False)
            directional_derivative = gradient @ direction
            scale = 1.0
            for _ in range(30):
                trial_eta = eta + scale * direction
                try:
                    trial = self.value_and_gradient(trial_eta, model)
                except RuntimeError:
                    scale *= 0.5
                    continue
                trial_value, trial_gradient, _, _ = trial
                rounding = 32 * np.finfo(float).eps * max(1.0, abs(value))
                if trial_value <= value + 1e-4 * scale * directional_derivative + rounding:
                    if abs(scale * directional_derivative) > rounding or (
                        np.linalg.norm(trial_gradient) < gradient_norm
                    ):
                        break
                scale *= 0.5
            else:
                raise RuntimeError(f"Inner line search failed with gradient norm {gradient_norm:.3g}")
            eta = trial_eta
            value, gradient, q, weight = trial
        raise RuntimeError(f"Inner iteration limit with gradient norm {gradient_norm:.3g}")

    def outer_value_and_gradient(self, omega):
        model = make_model(self.bases, omega)
        eta, q, weight, inner_error, n_iterations = self.solve_inner(model)
        scores, j_residual, j_basis, direct = brier_contractions(
            q, weight, self.offsets, self.chosen, self.bases
        )
        solver = cho_factor(self.hessian(weight), lower=True, check_finite=False)
        # ∂q/∂ω|η = -J h'(q) and ∂η̂/∂ω = H⁻¹ Σ Xᵀ J h'(q)/n.
        brier_eta = (2.0 / self.n) * (self.design.T @ j_residual)
        implicit = cho_solve(solver, brier_eta, check_finite=False)
        gradient = (direct + (self.design @ implicit) @ j_basis) / self.n
        return float(scores.mean()), gradient, eta, inner_error, n_iterations


def project_simplex(vector):
    ordered = np.sort(vector)[::-1]
    thresholds = (np.cumsum(ordered) - 1.0) / np.arange(1, len(ordered) + 1)
    active = np.flatnonzero(ordered > thresholds)[-1]
    return np.maximum(vector - thresholds[active], 0.0)


def solve_outer(problem, initial):
    omega = initial.copy()
    value, gradient, eta, inner_error, inner_steps = problem.outer_value_and_gradient(omega)
    total_inner_steps = inner_steps
    evaluations = 1
    scale = 1.0
    status = "outer_iteration_limit"
    for step in range(OUTER_MAX_STEPS + 1):
        projected_gradient = float(np.linalg.norm(project_simplex(omega - gradient) - omega))
        if projected_gradient <= OUTER_TOL:
            status = "converged"
            break
        if step == OUTER_MAX_STEPS:
            break
        direction = project_simplex(omega - scale * gradient) - omega
        directional_derivative = gradient @ direction
        step_size = 1.0
        for _ in range(25):
            candidate = omega + step_size * direction
            trial = problem.outer_value_and_gradient(candidate)
            trial_value, trial_gradient, _, _, trial_steps = trial
            total_inner_steps += trial_steps
            evaluations += 1
            if trial_value <= value + 1e-4 * step_size * directional_derivative + 1e-15:
                break
            step_size *= 0.5
        else:
            status = "outer_line_search_failure"
            break
        dw = candidate - omega
        dg = trial_gradient - gradient
        curvature = dw @ dg
        if curvature > 0:
            scale = float(np.clip((dw @ dw) / curvature, 0.1, 1e6))
        else:
            scale = 1e3
        omega = candidate
        value, gradient, eta, inner_error, _ = trial
    return {
        "status": status,
        "brier": value,
        "beta": float(eta[-1]),
        "eta": eta.tolist(),
        "omega": omega.tolist(),
        "inner_gradient_norm": inner_error,
        "outer_projected_gradient_norm": projected_gradient,
        "outer_steps": step,
        "outer_evaluations": evaluations,
        "total_inner_newton_steps": total_inner_steps,
    }


def save_json(path, value):
    """Checkpoint via atomic replacement so a killed process leaves an intact previous file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def describe_preprocessor(preprocessor):
    return preprocessor.to_dict()


def data_fingerprint(data, bases, regularizer):
    digest = hashlib.sha256()
    for array in (data.design, data.offsets, data.chosen, bases):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    digest.update(repr((CHECKPOINT_VERSION, regularizer, START_SEEDS, INNER_TOL,
                        OUTER_TOL, OUTER_MAX_STEPS)).encode())
    return digest.hexdigest()


def fit_multistart(data, bases, regularizer, checkpoint):
    fingerprint = data_fingerprint(data, bases, regularizer)
    state = {"fingerprint": fingerprint, "regularizer": regularizer, "runs": []}
    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if previous["fingerprint"] != fingerprint:
            raise RuntimeError(f"Checkpoint data/configuration changed: {checkpoint}")
        state = previous
    problem = BilevelProblem(data, bases, regularizer)
    initials = [np.full(len(bases), 1.0 / len(bases))]
    initials += [np.random.default_rng(seed).dirichlet(np.ones(len(bases))) for seed in START_SEEDS]
    for i, (seed, initial) in enumerate(zip((None, *START_SEEDS), initials)):
        if i < len(state["runs"]) and state["runs"][i]["status"] != "error":
            continue
        problem.eta.fill(0.0)
        start_time = time.monotonic()
        try:
            run = solve_outer(problem, initial)
        except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as error:
            run = {"status": "error", "message": str(error)}
            problem.eta.fill(0.0)
        run.update(seed=seed, initial_omega=initial.tolist(), seconds=time.monotonic() - start_time)
        if i == len(state["runs"]):
            state["runs"].append(run)
        else:
            previous_errors = state["runs"][i].get("previous_errors", [])
            previous_error = {k: val for k, val in state["runs"][i].items() if k != "previous_errors"}
            run["previous_errors"] = [*previous_errors, previous_error]
            state["runs"][i] = run
        save_json(checkpoint, state)
        print(f"{checkpoint.parent.name}/{checkpoint.stem} start {i + 1}: {run['status']} "
              f"Brier={run.get('brier')} beta={run.get('beta')} "
              f"PG={run.get('outer_projected_gradient_norm')} time={run['seconds']:.1f}s "
              f"{run.get('message', '')}", flush=True)
    converged = [run for run in state["runs"] if run["status"] == "converged"]
    if not converged:
        raise RuntimeError(f"No converged start for {checkpoint}")
    best = min(converged, key=lambda run: run["brier"])
    state["selected_start"] = state["runs"].index(best) + 1
    save_json(checkpoint, state)
    return best


def score_predictions(data, bases, fit):
    model = make_model(bases, np.asarray(fit["omega"]))
    q, residual = predict(data.design @ np.asarray(fit["eta"]), data.offsets, model)
    if residual > 1e-10 or not np.isfinite(q).all() or np.any(q <= 0):
        raise RuntimeError(f"Invalid probabilities with max sum residual {residual}")
    q0 = q[data.offsets[:-1]]
    if data.chosen is None:
        return q, q0, None, residual
    return q, q0, brier_scores(q, data.offsets, data.chosen), residual


def verify_calibration_derivatives(bases):
    rng = np.random.default_rng(20261228)
    offsets = np.arange(0, 4 * 24 + 1, 4)
    design = rng.uniform(size=(offsets[-1], 4))
    design[offsets[:-1]] = 0.0
    design[:, -1] *= -1.0
    synthetic = SimpleNamespace(design=design, offsets=offsets, chosen=rng.integers(0, 4, 24))
    problem = BilevelProblem(synthetic, bases, 1e-3)
    eta = rng.standard_normal(design.shape[1])
    omega = np.full(len(bases), 1 / len(bases))
    model = make_model(bases, omega)
    _, inner_gradient, _, weight = problem.value_and_gradient(eta, model)
    inner_hessian = problem.hessian(weight)
    step = 1e-4
    estimate_gradient = np.empty_like(inner_gradient)
    estimate_hessian = np.empty_like(inner_hessian)
    for col, delta in enumerate(step * np.eye(design.shape[1])):
        up, up_gradient, _, _ = problem.value_and_gradient(eta + delta, model)
        down, down_gradient, _, _ = problem.value_and_gradient(eta - delta, model)
        estimate_gradient[col] = (up - down) / (2 * step)
        estimate_hessian[:, col] = (up_gradient - down_gradient) / (2 * step)
    _, outer_gradient, _, _, _ = problem.outer_value_and_gradient(omega)
    directions = np.eye(len(bases))[:-1] - np.eye(len(bases))[-1]
    estimate_outer = np.empty(len(directions))
    for col, direction in enumerate(directions):
        up, *_ = problem.outer_value_and_gradient(omega + step * direction)
        down, *_ = problem.outer_value_and_gradient(omega - step * direction)
        estimate_outer[col] = (up - down) / (2 * step)
    diagnostics = {
        "inner_gradient_max_error": float(np.max(np.abs(inner_gradient - estimate_gradient))),
        "inner_hessian_max_error": float(np.max(np.abs(inner_hessian - estimate_hessian))),
        "outer_simplex_direction_gradient_max_error": float(
            np.max(np.abs(directions @ outer_gradient - estimate_outer))
        ),
        "finite_difference_step": step,
        "max_allowed_error": 3e-6,
    }
    if any(value > 3e-6 for key, value in diagnostics.items() if key.endswith("_error")):
        raise RuntimeError(f"Calibration derivative verification failed: {diagnostics}")
    return diagnostics


def plot_perturbations(bases, omega, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.unique(np.r_[np.geomspace(1e-4, 0.04, 180), np.linspace(0.04, 0.9999, 720)])
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for index, weights in enumerate([*np.eye(len(bases)), omega]):
        model = make_model(bases, weights)
        fitted = index == len(bases)
        for axis, evaluate in zip(axes, (v, vprime, vsecond)):
            axis.plot(grid, [evaluate(q, model) for q in grid],
                      label=r"Fitted $V$" if fitted else rf"$h_{index}$",
                      color="black" if fitted else f"C{index}",
                      linestyle="--" if fitted else "-", linewidth=2.0 if fitted else 1.0)
    for axis, label in zip(axes, (r"$V(q)$", r"$V'(q)$", r"$V''(q)$")):
        axis.set(xlabel=r"Choice probability $q$", ylabel=label)
        axis.grid(linewidth=0.4)
    axes[-1].set_yscale("log")
    axes[0].legend(fontsize=8, ncol=2, framealpha=1.0)
    for extension in ("png", "eps"):
        figure.savefig(output / f"perturbations.{extension}", dpi=180)
    plt.close(figure)


_WORKER_DATA = None


def fit_fold(fold):
    train, folds, bases, output = _WORKER_DATA
    fold_dir = output / f"fold_{fold + 1}"
    fold_dir.mkdir(exist_ok=True)
    fit_indices = np.flatnonzero(folds != fold)
    valid_indices = np.flatnonzero(folds == fold)
    preprocessor = preprocess(train, fit_indices)
    fit_data = preprocessor.transform(train, fit_indices)
    valid_data = preprocessor.transform(train, valid_indices)
    save_json(fold_dir / "preprocessing.json", {
        "n_fit": len(fit_indices), "n_validation": len(valid_indices),
        "preprocessing": describe_preprocessor(preprocessor),
        "validation_transform": getattr(valid_data, "diagnostics", {}),
    })
    results = []
    for regularizer in LAMBDAS:
        stem = f"lambda_{regularizer:.0e}"
        fit = fit_multistart(fit_data, bases, regularizer, fold_dir / f"{stem}.json")
        q, q0, scores, residual = score_predictions(valid_data, bases, fit)
        scored = valid_data.keys.copy()
        scored["brier"] = scores
        scored["observed_alternative"] = valid_data.chosen
        scored["q_outside"] = q0
        scored["q_observed"] = q[valid_data.offsets[:-1] + valid_data.chosen]
        scored.to_csv(fold_dir / f"{stem}_validation.csv", index=False)
        np.savez_compressed(fold_dir / f"{stem}_probabilities.npz", q=q, offsets=valid_data.offsets)
        results.append({
            "fold": fold + 1,
            "lambda": regularizer,
            "n_train": len(fit_indices),
            "n_validation": len(valid_indices),
            "validation_brier": float(scores.mean()),
            "validation_brier_sum": float(scores.sum()),
            "train_brier": fit["brier"],
            "beta": fit["beta"],
            "max_probability_sum_error": residual,
            "beta_per_usd": fit["beta"] / preprocessor.price_max,
        })
        save_json(fold_dir / "validation_summary.json", results)
    return results


def calibrate(source_dir, output, jobs):
    global _WORKER_DATA
    output.mkdir(parents=True, exist_ok=True)
    train, test, audit = read_data(source_dir)
    save_json(output / "data_audit.json", audit)
    bases = generate_bases()
    np.save(output / "bases.npy", bases)
    save_json(output / "basis_verification.json", basis_verification(bases))
    save_json(output / "calibration_derivative_check.json", verify_calibration_derivatives(bases))
    folds = train.make_folds(seed=FOLD_SEED)
    assignments = train.keys.copy()
    assignments["fold"] = folds + 1
    assignments.to_csv(output / "fold_assignments.csv", index=False)
    if set(np.unique(folds)) != set(range(5)) or len(folds) != train.n_searches:
        raise ValueError("Five nonempty folds must cover all eligible training searches")
    if np.ptp(np.bincount(folds)) > 1:
        raise ValueError("Fold sizes differ by more than one eligible search")
    save_json(output / "calibration_config.json", {
        "fold_seed": FOLD_SEED, "lambdas": LAMBDAS, "start_seeds": START_SEEDS,
        "inner_gradient_tolerance": INNER_TOL, "outer_projected_gradient_tolerance": OUTER_TOL,
        "outer_max_steps": OUTER_MAX_STEPS, "n_train": train.n_searches,
        "n_test_unlabeled": test.n_searches, "parallel_fold_jobs": jobs,
    })
    _WORKER_DATA = train, folds, bases, output
    try:
        if jobs == 1:
            fold_results = [fit_fold(fold) for fold in range(5)]
        else:
            with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("fork")) as workers:
                fold_results = list(workers.map(fit_fold, range(5)))
    finally:
        _WORKER_DATA = None
    fold_results = [entry for fold in fold_results for entry in fold]
    cv = []
    for regularizer in LAMBDAS:
        entries = [entry for entry in fold_results if entry["lambda"] == regularizer]
        n = sum(entry["n_validation"] for entry in entries)
        if n != train.n_searches or len(entries) != 5:
            raise RuntimeError(f"Incomplete validation coverage for lambda {regularizer}")
        cv.append({"lambda": regularizer, "n_validation": n,
                   "brier": sum(entry["validation_brier_sum"] for entry in entries) / n})
    selected = min(cv, key=lambda entry: (entry["brier"], -entry["lambda"]))
    save_json(output / "cross_validation.json", {
        "per_fold": fold_results, "aggregate": cv, "selected": selected,
    })
    print(f"Selected lambda={selected['lambda']:.0e}; CV Brier={selected['brier']:.10f}", flush=True)

    preprocessor = preprocess(train)
    fit_data = preprocessor.transform(train)
    fit = fit_multistart(fit_data, bases, selected["lambda"], output / "full_fit_multistart.json")
    _, q0, scores, residual = score_predictions(fit_data, bases, fit)
    summary = {
        "selected_lambda": selected["lambda"], "n_training_searches": train.n_searches,
        "eta": fit["eta"], "theta": fit["eta"][:-1], "beta": fit["beta"], "omega": fit["omega"],
        "pmax": preprocessor.price_max,
        "beta_per_usd": fit["beta"] / preprocessor.price_max,
        "preprocessing": describe_preprocessor(preprocessor),
        "sample_brier": float(scores.mean()), "observed_booking_rate": float(np.mean(fit_data.chosen > 0)),
        "predicted_booking_rate": float(np.mean(1 - q0)), "max_probability_sum_error": residual,
        "online_eligible": fit["beta"] > 0,
    }
    if test.n_searches:
        test_data = preprocessor.transform(test)
        _, unlabeled_q0, _, test_residual = score_predictions(test_data, bases, fit)
        unlabeled = test_data.keys.copy()
        unlabeled["model_booking_probability"] = 1 - unlabeled_q0
        unlabeled.to_csv(output / "unlabeled_test_predictions.csv", index=False)
        summary["unlabeled_test"] = {
            "n_searches": test.n_searches,
            "mean_model_booking_probability": float(np.mean(1 - unlabeled_q0)),
            "max_probability_sum_error": test_residual,
            "transform": getattr(test_data, "diagnostics", {}),
        }
    if summary["online_eligible"]:
        market = build_market(train, preprocessor, np.asarray(summary["theta"]))
        save_market(market, output)
    plot_perturbations(bases, np.asarray(summary["omega"]), output)
    save_json(output / "calibration.json", summary)
    return train, preprocessor, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("expedia-personalized-sort/chronological"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3, 4, 5))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        _, _, summary = calibrate(args.source, args.output, args.jobs)
    print(f"All-sample Brier={summary['sample_brier']:.10f}, beta={summary['beta']:.10f}", flush=True)
    if not summary["online_eligible"]:
        raise SystemExit("The unconstrained estimate has nonpositive beta. See calibration.json.")


if __name__ == "__main__":
    main()
