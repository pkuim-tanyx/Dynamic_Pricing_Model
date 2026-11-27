"""Verify MDM prices, demand, and Algorithm 1 against independent SciPy solves."""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares, minimize, root
from scipy.stats import gumbel_r, logistic, norm


MARGINALS = (logistic, gumbel_r, norm)
THETA_RADIUS = 5.0
BETA_LOWER, BETA_UPPER = 1.0, 2.0
VALUATION_BOUND = THETA_RADIUS + 1e-6  # Allow rounding of normalized float32 features.


def _reference_choice(utilities, marginal):
    uniform_quantile = marginal.isf(1.0 / utilities.size)
    dual = brentq(
        lambda value: marginal.sf(value - utilities).sum() - 1.0,
        utilities.min() + uniform_quantile - 1.0,
        utilities.max() + uniform_quantile + 1.0,
        xtol=5e-15,
    )
    quantiles = dual - utilities
    return marginal.sf(quantiles), marginal.pdf(quantiles), quantiles


def _reference_greedy(values, beta, marginal):
    """Solve the full simplex KKT system in survival-quantile coordinates."""
    count = values.size + 1
    coefficients = np.r_[0.0, values]
    initial_shares = np.r_[0.5, np.full(values.size, 0.5 / values.size)]

    def kkt(state):
        quantiles = state[:-1]
        probabilities = marginal.sf(quantiles)
        log_density = marginal.logpdf(quantiles)
        slopes = -quantiles + np.exp(marginal.logsf(quantiles) - log_density)
        slopes[0] = -quantiles[0] - np.exp(marginal.logcdf(quantiles[0]) - log_density[0])
        return np.r_[slopes - coefficients + state[-1], probabilities.sum() - 1.0]

    # Quantiles preserve the small shares at the valuation corners, where
    # subtracting a CDF from one or solving directly in shares can lose them.
    bounds = {logistic: (-35.0, 35.0), gumbel_r: (-4.0, 35.0), norm: (-12.0, 12.0)}
    lower, upper = bounds[marginal]
    fit = least_squares(
        kkt, np.r_[marginal.isf(initial_shares), 0.0],
        bounds=(np.r_[np.full(count, lower), -np.inf], np.r_[np.full(count, upper), np.inf]),
        ftol=1e-13, xtol=1e-13, gtol=1e-13,
    )
    np.testing.assert_allclose(kkt(fit.x), 0.0, rtol=0.0, atol=2e-11, err_msg=fit.message)
    quantiles = fit.x[:-1]
    shares = marginal.sf(quantiles)
    prices = (values + quantiles[1:] - quantiles[0]) / beta
    return prices, prices @ shares[1:], shares


def _reference_projection(hessian, point):
    theta, beta = point[:-1], point[-1]
    norm_theta = np.linalg.norm(theta)
    if norm_theta <= THETA_RADIUS and BETA_LOWER <= beta <= BETA_UPPER:
        return point
    initial = np.r_[theta * THETA_RADIUS / max(norm_theta, THETA_RADIUS), np.clip(beta, BETA_LOWER, BETA_UPPER)]

    def gradient(eta):
        return hessian @ (eta - point)

    fit = minimize(
        lambda eta: 0.5 * (eta - point) @ gradient(eta), initial,
        jac=gradient, method="SLSQP",
        bounds=[(None, None)] * theta.size + [(BETA_LOWER, BETA_UPPER)],
        constraints={"type": "ineq", "fun": lambda eta: THETA_RADIUS**2 - eta[:-1] @ eta[:-1],
                     "jac": lambda eta: np.r_[-2.0 * eta[:-1], 0.0]},
        options={"ftol": 1e-12, "maxiter": 200},
    )

    # Refine the optimizer's active constraints so numerical error cannot
    # accumulate in a trajectory comparison.
    beta_boundary = BETA_LOWER if abs(fit.x[-1] - BETA_LOWER) < abs(fit.x[-1] - BETA_UPPER) else BETA_UPPER
    beta_active = abs(fit.x[-1] - beta_boundary) < 1e-7
    ball_active = abs(np.linalg.norm(fit.x[:-1]) - THETA_RADIUS) < 1e-7
    size = point.size

    def kkt(state):
        eta = state[:size]
        stationarity = gradient(eta)
        if beta_active:
            stationarity[-1] = eta[-1] - beta_boundary
        if ball_active:
            stationarity[:-1] += state[-1] * eta[:-1]
            return np.r_[stationarity, eta[:-1] @ eta[:-1] - THETA_RADIUS**2]
        return stationarity

    initial = fit.x
    if ball_active:
        multiplier = -(fit.x[:-1] @ gradient(fit.x)[:-1]) / THETA_RADIUS**2
        initial = np.r_[fit.x, multiplier]
    refined = root(kkt, initial, tol=1e-10)
    eta = refined.x[:size]
    np.testing.assert_allclose(kkt(refined.x), 0.0, rtol=0.0, atol=2e-8, err_msg=fit.message)
    assert np.linalg.norm(eta[:-1]) <= THETA_RADIUS + 1e-8
    assert BETA_LOWER - 1e-8 <= eta[-1] <= BETA_UPPER + 1e-8
    if beta_active:
        if beta_boundary == BETA_LOWER:
            assert gradient(eta)[-1] >= -1e-8
        else:
            assert gradient(eta)[-1] <= 1e-8
    if ball_active:
        assert refined.x[-1] >= -1e-8
    return eta


def _fy_derivatives(design, eta, choice, marginal):
    probabilities, weights, _ = _reference_choice(design @ eta, marginal)
    jacobian = np.diag(weights) - np.outer(weights, weights) / weights.sum()
    return design.T @ probabilities - design[choice], design.T @ jacobian @ design


def _dense_trajectory(features, assortment, signs, uniforms, theta_star, beta_star, alpha, horizons, marginal):
    dimension = theta_star.size
    eta = np.r_[np.zeros(dimension), 1.0]
    eta_star = np.r_[theta_star, beta_star]
    hessian = np.eye(dimension + 1)
    regret = 0.0
    regrets, estimates = [], []
    for step, indices in enumerate(assortment, start=1):
        x = np.asarray(features[step - 1, indices], dtype=np.float64)
        prices, _, _ = _reference_greedy(x @ eta[:-1], eta[-1], marginal)
        _, oracle_revenue, _ = _reference_greedy(x @ theta_star, beta_star, marginal)
        prices += alpha * min(1.0, ((dimension + 1) / step) ** 0.25) * signs[step - 1]
        design = np.vstack((np.zeros(dimension + 1), np.column_stack((x, -prices))))
        true_probabilities, _, _ = _reference_choice(design @ eta_star, marginal)
        step_regret = oracle_revenue - prices @ true_probabilities[1:]
        assert step_regret >= -1e-12 and np.all(prices >= 0.0)
        regret += step_regret
        choice = np.searchsorted(np.cumsum(true_probabilities), uniforms[step - 1], side="right")
        gradient, curvature = _fy_derivatives(design, eta, choice, marginal)
        hessian += curvature
        eta = _reference_projection(hessian, eta - np.linalg.solve(hessian, gradient) / 0.1)
        if step in horizons:
            regrets.append(regret)
            estimates.append(eta.copy())
    return np.asarray(regrets), np.asarray(estimates)


def _compiled_choice(utilities, distribution, kernel, dual=0.0):
    probabilities = np.empty_like(utilities)
    weights = np.empty_like(utilities)
    kernel._choice_probabilities(utilities, dual, probabilities, weights, distribution)
    return probabilities, weights


def _verify_choice_and_pricing(rng, distribution, epsilon, alpha, kernel):
    marginal = MARGINALS[distribution]
    smallest_share = 1.0
    for count in range(1, 6):
        high = np.full(count, VALUATION_BOUND)
        # The outside share decreases in each valuation. A product share
        # increases in its valuation and decreases in every other valuation.
        _, _, all_high = _reference_greedy(high, BETA_UPPER, marginal)
        _, _, one_low = _reference_greedy(np.r_[-VALUATION_BOUND, high[1:]], BETA_UPPER, marginal)
        smallest_share = min(smallest_share, all_high[0], one_low[1])
    assert 0.0 < epsilon < min(0.25, smallest_share)

    for values in (np.full(5, -VALUATION_BOUND), np.full(5, VALUATION_BOUND),
                   np.r_[-VALUATION_BOUND, np.full(4, VALUATION_BOUND)], np.zeros(5),
                   *rng.uniform(-VALUATION_BOUND, VALUATION_BOUND, size=(16, 5))):
        beta = rng.uniform(BETA_LOWER, BETA_UPPER)
        prices = np.empty_like(values)
        revenue, dual, minimum = kernel._greedy_prices(values, beta, prices, distribution)
        expected_prices, expected_revenue, shares = _reference_greedy(values, beta, marginal)
        np.testing.assert_allclose(prices, expected_prices, rtol=0.0, atol=2e-9)
        np.testing.assert_allclose(revenue, expected_revenue, rtol=0.0, atol=2e-10)
        np.testing.assert_allclose(minimum, shares.min(), rtol=2e-8, atol=0.0)
        probabilities, _ = _compiled_choice(np.r_[0.0, values - beta * prices], distribution, kernel, dual)
        np.testing.assert_allclose(prices @ probabilities[1:], revenue, rtol=0.0, atol=2e-10)
        np.testing.assert_allclose(probabilities, shares, rtol=2e-8, atol=0.0)
        assert np.all(probabilities >= epsilon) and np.all(prices >= alpha)

    for utilities in (np.zeros(6), np.array([0.0, -12.0, 8.0, 0.0, -5.0, 6.0]),
                      *np.column_stack((np.zeros(20), rng.uniform(-10.0, 10.0, size=(20, 5))))):
        actual_q, actual_weights = _compiled_choice(utilities, distribution, kernel)
        expected_q, expected_weights, _ = _reference_choice(utilities, marginal)
        np.testing.assert_allclose(actual_q, expected_q, rtol=0.0, atol=2e-12)
        np.testing.assert_allclose(actual_weights, expected_weights, rtol=0.0, atol=2e-12)
        assert np.all(actual_q > 0.0) and np.isclose(actual_q.sum(), 1.0, atol=2e-12, rtol=0.0)
    return smallest_share


def _verify_derivatives(rng, distribution, kernel):
    marginal = MARGINALS[distribution]
    design = np.vstack((np.zeros(4), rng.normal(size=(5, 4))))
    eta = rng.normal(size=4)
    choice = 3
    gradient, curvature = _fy_derivatives(design, eta, choice, marginal)

    def loss(point):
        utilities = design @ point
        probabilities, _, quantiles = _reference_choice(utilities, marginal)
        # -V(q) is the upper-tail first moment in the MDM.
        tail_moment = sum(quad(lambda value: value * marginal.pdf(value), quantile, np.inf,
                               epsabs=1e-12, epsrel=1e-12)[0] for quantile in quantiles)
        return utilities @ probabilities + tail_moment - utilities[choice]

    def compiled_choice_gradient(point):
        probabilities, _ = _compiled_choice(design @ point, distribution, kernel)
        return design.T @ probabilities - design[choice]

    step_size = 1e-5
    steps = step_size * np.eye(eta.size)
    fd_gradient = np.array([(loss(eta + step) - loss(eta - step)) / (2 * step_size) for step in steps])
    fd_curvature = np.column_stack([
        (compiled_choice_gradient(eta + step) - compiled_choice_gradient(eta - step)) / (2 * step_size)
        for step in steps
    ])
    np.testing.assert_allclose(gradient, fd_gradient, rtol=0.0, atol=2e-9)
    np.testing.assert_allclose(curvature, fd_curvature, rtol=0.0, atol=2e-9)
    assert np.linalg.eigvalsh(curvature).min() >= -1e-12


def _verify_projection(rng, kernel):
    matrix = rng.normal(size=(5, 5))
    hessian = matrix.T @ matrix + np.eye(5)
    for point in (np.array([1.0, 0.0, 0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0, 5.0]),
                  np.array([8.0, 3.0, 0.0, 0.0, 1.5]), np.array([8.0, -6.0, -3.0, 4.0, -3.0]),
                  np.array([8.0, -6.0, -3.0, 4.0, 7.0])):
        actual = kernel._project(np.tril(hessian), point, THETA_RADIUS, BETA_LOWER, BETA_UPPER)
        np.testing.assert_allclose(actual, _reference_projection(hessian, point), rtol=0.0, atol=5e-8)


def _verify_trajectories(rng, distribution, epsilon, alpha, kernel):
    for dimension in (2, 10, 50):
        horizons = np.array([1, 2, 8, 16, 32, 64])
        steps = horizons[-1]
        features = rng.normal(size=(steps, 10, dimension))
        features = (features / np.linalg.norm(features, axis=2, keepdims=True)).astype(np.float32)
        assortment = np.array([np.sort(rng.choice(10, 5, replace=False)) for _ in range(steps)])
        signs = 2 * rng.integers(0, 2, size=(steps, 5), dtype=np.int8) - 1
        uniforms = rng.random(steps)
        theta_star = rng.normal(size=dimension)
        theta_star *= 3.0 / np.linalg.norm(theta_star)
        beta_star = 1.5
        inputs = (features, assortment, signs, uniforms, theta_star, beta_star, alpha)

        actual_regret, actual_estimates = kernel.run_trajectory(*inputs, horizons, distribution, epsilon)
        expected_regret, expected_estimates = _dense_trajectory(*inputs, horizons, MARGINALS[distribution])
        np.testing.assert_allclose(actual_regret, expected_regret, rtol=0.0, atol=2e-8)
        np.testing.assert_allclose(actual_estimates, expected_estimates, rtol=0.0, atol=2e-7)
        np.testing.assert_array_less(np.linalg.norm(actual_estimates[:, :-1], axis=1), THETA_RADIUS + 1e-9)
        assert np.all((actual_estimates[:, -1] >= BETA_LOWER) & (actual_estimates[:, -1] <= BETA_UPPER))
        prefix_regret, prefix_estimate = kernel.run_trajectory(
            *inputs, horizons[3:4], distribution, epsilon,
        )
        np.testing.assert_array_equal(prefix_regret, actual_regret[3:4])
        np.testing.assert_array_equal(prefix_estimate, actual_estimates[3:4])
        print(f"d={dimension} max regret error {np.max(abs(actual_regret - expected_regret)):.2e}, "
              f"max estimate error {np.max(abs(actual_estimates - expected_estimates)):.2e}; "
              "prefix check passed.", flush=True)


def main():
    from . import kernel
    from .run import MARGINALS as experiment_marginals

    _verify_projection(np.random.default_rng(20261127), kernel)
    print("Hessian-metric projection passed.", flush=True)
    for name, config in experiment_marginals.items():
        distribution, epsilon = config.index, config.epsilon_g
        rng = np.random.default_rng(np.random.SeedSequence(20261127, spawn_key=(distribution,)))
        minimum_curvature = 1.0 / MARGINALS[distribution].pdf(0.0)
        alpha = 2.0 * epsilon * minimum_curvature / BETA_UPPER
        np.testing.assert_allclose((config.m2_g, config.alpha_g), (minimum_curvature, alpha), rtol=1e-15, atol=0.0)
        minimum_share = _verify_choice_and_pricing(rng, distribution, epsilon, alpha, kernel)
        _verify_derivatives(rng, distribution, kernel)
        print(f"{name} choice, greedy pricing and FY derivatives passed. "
              f"Minimum corner share {minimum_share:.12g} exceeds epsilon_g {epsilon:.12g}.",
              flush=True)
        _verify_trajectories(rng, distribution, epsilon, alpha, kernel)


if __name__ == "__main__":
    main()
