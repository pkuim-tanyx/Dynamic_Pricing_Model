"""Check the compiled MMM policy against independent dense SciPy solves."""

import numpy as np
from scipy.optimize import brentq, minimize, root

from .kernel import _project, choice_probabilities, greedy_prices, run_trajectory


THETA_RADIUS = 5.0
BETA_LOWER = 1.0
BETA_UPPER = 2.0
EPSILON = 0.0005
ALPHA = 2.0 * EPSILON * 2.0 / BETA_UPPER


def _first_derivative(q):
    return (2.0 * q - 1.0) / (2.0 * np.sqrt(q * (1.0 - q)))


def _second_derivative(q):
    return 0.25 / (q * (1.0 - q)) ** 1.5


def _third_derivative(q):
    return -0.375 * (1.0 - 2.0 * q) / (q * (1.0 - q)) ** 2.5


def _reference_choice(utilities):
    def inverse_first_derivative(value):
        # A trigonometric form of the inverse, independent of the kernel's
        # algebraic implementation.
        return np.sin(0.5 * np.arctan(value) + np.pi / 4.0) ** 2

    uniform_slope = _first_derivative(1.0 / utilities.size)
    lower = np.min(utilities) - uniform_slope - 1.0
    upper = np.max(utilities) - uniform_slope + 1.0
    multiplier = brentq(
        lambda value: np.sum(inverse_first_derivative(utilities - value)) - 1.0,
        lower, upper, xtol=5.0e-15,
    )
    return inverse_first_derivative(utilities - multiplier)


def _reference_greedy(values, beta):
    """Solve the paper's truncated simplex problem and refine its KKT root."""
    coefficients = np.r_[0.0, values]
    count = coefficients.size

    def objective(q):
        slopes = _first_derivative(q)
        return -coefficients @ q + q[1:] @ slopes[1:] - (1.0 - q[0]) * slopes[0]

    def gradient(q):
        curvature = _second_derivative(q)
        result = _first_derivative(q) + q * curvature - coefficients
        result[0] -= curvature[0]
        return result

    fit = minimize(
        objective, np.full(count, 1.0 / count), jac=gradient, method="SLSQP",
        bounds=[(EPSILON, 1.0 - (count - 1) * EPSILON)] * count,
        constraints={"type": "eq", "fun": lambda q: q.sum() - 1.0,
                     "jac": lambda q: np.ones_like(q)},
        options={"ftol": 1.0e-12, "maxiter": 150},
    )

    def kkt(z):
        q, multiplier = z[:-1], z[-1]
        return np.r_[gradient(q) - multiplier, q.sum() - 1.0]

    def kkt_jacobian(z):
        q = z[:-1]
        third = _third_derivative(q)
        diagonal = 2.0 * _second_derivative(q) + q * third
        diagonal[0] -= third[0]
        jacobian = np.ones((count + 1, count + 1))
        jacobian[:-1, :-1] = np.diag(diagonal)
        jacobian[:-1, -1] = -1.0
        jacobian[-1, -1] = 0.0
        return jacobian

    refined = root(kkt, np.r_[fit.x, np.mean(gradient(fit.x))], jac=kkt_jacobian)
    if not np.allclose(kkt(refined.x), 0.0, atol=2.0e-10) or not np.all(refined.x[:-1] > EPSILON):
        raise AssertionError(f"Greedy reference solve failed. {fit.message} {refined.message}")
    q = refined.x[:-1]
    slopes = _first_derivative(q)
    prices = (values - slopes[1:] + slopes[0]) / beta
    np.testing.assert_allclose(-objective(q) / beta, prices @ q[1:], rtol=0.0, atol=1.0e-12)
    return prices, prices @ q[1:]


def _reference_projection(hessian, point):
    theta, beta = point[:-1], point[-1]
    if theta @ theta <= THETA_RADIUS**2 and BETA_LOWER <= beta <= BETA_UPPER:
        return point
    initial = point.copy()
    if np.linalg.norm(theta) > THETA_RADIUS:
        initial[:-1] *= THETA_RADIUS / np.linalg.norm(theta)
    initial[-1] = np.clip(beta, BETA_LOWER, BETA_UPPER)

    def gradient(eta):
        return hessian @ (eta - point)

    fit = minimize(
        lambda eta: 0.5 * (eta - point) @ gradient(eta), initial,
        jac=gradient, method="SLSQP",
        bounds=[(None, None)] * theta.size + [(BETA_LOWER, BETA_UPPER)],
        constraints={"type": "ineq", "fun": lambda eta: THETA_RADIUS**2 - eta[:-1] @ eta[:-1],
                     "jac": lambda eta: np.r_[-2.0 * eta[:-1], 0.0]},
        options={"ftol": 1.0e-12, "maxiter": 200},
    )

    # Recover the active constraints from the generic optimizer, then refine
    # its KKT conditions to keep error from accumulating along the trajectory.
    beta_active = min(abs(fit.x[-1] - BETA_LOWER), abs(fit.x[-1] - BETA_UPPER)) < 1.0e-7
    ball_active = abs(np.linalg.norm(fit.x[:-1]) - THETA_RADIUS) < 1.0e-7
    beta_boundary = BETA_LOWER if fit.x[-1] < (BETA_LOWER + BETA_UPPER) / 2.0 else BETA_UPPER
    eta_size = point.size

    def kkt(z):
        eta = z[:eta_size]
        stationarity = gradient(eta)
        if beta_active:
            stationarity[-1] = eta[-1] - beta_boundary
        if ball_active:
            stationarity[:-1] += z[-1] * eta[:-1]
            return np.r_[stationarity, eta[:-1] @ eta[:-1] - THETA_RADIUS**2]
        return stationarity

    initial = fit.x
    if ball_active:
        multiplier = -(fit.x[:-1] @ gradient(fit.x)[:-1]) / THETA_RADIUS**2
        initial = np.r_[fit.x, multiplier]
    refined = root(kkt, initial, tol=1.0e-10)
    eta = refined.x[:eta_size]
    stationarity = gradient(eta)
    normal_ok = (
        (not ball_active or refined.x[-1] >= -1.0e-8)
        and (not beta_active or (stationarity[-1] >= -1.0e-8 if beta_boundary == BETA_LOWER
                                 else stationarity[-1] <= 1.0e-8))
    )
    if (not np.allclose(kkt(refined.x), 0.0, atol=2.0e-8) or not normal_ok
            or np.linalg.norm(eta[:-1]) > THETA_RADIUS + 1.0e-8
            or not BETA_LOWER - 1.0e-8 <= eta[-1] <= BETA_UPPER + 1.0e-8):
        raise AssertionError(f"Projection reference solve failed. {fit.message} {refined.message}")
    return eta


def _fy_derivatives(design, eta, choice):
    q = _reference_choice(design @ eta)
    inverse_curvature = 1.0 / _second_derivative(q)
    jacobian = np.diag(inverse_curvature) - np.outer(inverse_curvature, inverse_curvature) / inverse_curvature.sum()
    return design.T @ (q - np.eye(q.size)[choice]), design.T @ jacobian @ design


def _dense_trajectory(features, assortment, signs, uniforms, theta_star, beta_star, horizons):
    dimension = theta_star.size
    eta = np.r_[np.zeros(dimension), 1.0]
    eta_star = np.r_[theta_star, beta_star]
    hessian = np.eye(dimension + 1)
    regret = 0.0
    regrets, estimates = [], []
    for step, indices in enumerate(assortment, start=1):
        x = np.asarray(features[step - 1, indices], dtype=np.float64)
        prices, _ = _reference_greedy(x @ eta[:-1], eta[-1])
        _, oracle_revenue = _reference_greedy(x @ theta_star, beta_star)
        delta = ALPHA * min(1.0, ((dimension + 1) / step) ** 0.25)
        prices += delta * signs[step - 1]
        design = np.vstack((np.zeros(dimension + 1), np.column_stack((x, -prices))))
        true_q = _reference_choice(design @ eta_star)
        step_regret = oracle_revenue - prices @ true_q[1:]
        assert step_regret >= -1.0e-12 and np.all(prices >= 0.0)
        regret += step_regret
        choice = np.searchsorted(np.cumsum(true_q), uniforms[step - 1], side="right")
        gradient, curvature = _fy_derivatives(design, eta, choice)
        hessian += curvature
        eta = _reference_projection(hessian, eta - np.linalg.solve(hessian, gradient) / 0.1)
        if step in horizons:
            regrets.append(regret)
            estimates.append(eta.copy())
    return np.asarray(regrets), np.asarray(estimates)


def _verify_choice_and_pricing(rng):
    product_slope = lambda q: _first_derivative(q) + q * _second_derivative(q)
    outside_slope = lambda q: _first_derivative(q) - (1.0 - q) * _second_derivative(q)
    # The slack also covers rounding normalized features to float32.
    valuation_bound = THETA_RADIUS + 1.0e-6
    rho_floor = min(outside_slope(0.5), product_slope(0.1) - valuation_bound)
    assert outside_slope(EPSILON) < rho_floor
    assert product_slope(EPSILON) < rho_floor - valuation_bound

    for values in (np.full(5, -5.0), np.full(5, 5.0), np.array([-5.0, 5.0, 5.0, 5.0, 5.0]),
                   np.zeros(5), *rng.uniform(-5.0, 5.0, size=(16, 5))):
        beta = rng.uniform(BETA_LOWER, BETA_UPPER)
        prices, revenue = greedy_prices(values, beta)
        expected_prices, expected_revenue = _reference_greedy(values, beta)
        np.testing.assert_allclose(prices, expected_prices, rtol=0.0, atol=2.0e-9)
        np.testing.assert_allclose(revenue, expected_revenue, rtol=0.0, atol=2.0e-10)
        q = choice_probabilities(np.r_[0.0, values - beta * prices])
        np.testing.assert_allclose(prices @ q[1:], revenue, rtol=0.0, atol=2.0e-10)
        assert np.all(q >= EPSILON) and np.all(q <= 1.0 - EPSILON) and np.all(prices >= ALPHA)

    for utilities in (np.zeros(6), np.array([0.0, -100.0, 100.0, 0.0, -8.0, 8.0]),
                      *np.column_stack((np.zeros(20), rng.uniform(-15.0, 15.0, size=(20, 5))))):
        q = choice_probabilities(utilities)
        np.testing.assert_allclose(q, _reference_choice(utilities), rtol=0.0, atol=2.0e-12)
        assert np.all(q > 0.0) and np.isclose(q.sum(), 1.0, atol=2.0e-12, rtol=0.0)


def _verify_derivatives(rng):
    design = np.vstack((np.zeros(4), rng.normal(size=(5, 4))))
    eta = rng.normal(size=4)
    choice = 3
    gradient, curvature = _fy_derivatives(design, eta, choice)

    def loss(point):
        utility = design @ point
        q = choice_probabilities(utility)
        return utility @ q + np.sqrt(q * (1.0 - q)).sum() - utility[choice]

    def compiled_choice_gradient(point):
        return design.T @ choice_probabilities(design @ point) - design[choice]

    steps = 1.0e-5 * np.eye(eta.size)
    fd_gradient = np.array([(loss(eta + step) - loss(eta - step)) / 2.0e-5 for step in steps])
    fd_curvature = np.column_stack([
        (compiled_choice_gradient(eta + step) - compiled_choice_gradient(eta - step)) / 2.0e-5
        for step in steps
    ])
    np.testing.assert_allclose(gradient, fd_gradient, rtol=0.0, atol=2.0e-9)
    np.testing.assert_allclose(curvature, fd_curvature, rtol=0.0, atol=2.0e-9)
    assert np.linalg.eigvalsh(curvature).min() >= -1.0e-12


def _verify_projection(rng):
    matrix = rng.normal(size=(5, 5))
    hessian = matrix.T @ matrix + np.eye(5)
    for point in (np.array([1.0, 0.0, 0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0, 5.0]),
                  np.array([8.0, 3.0, 0.0, 0.0, 1.5]), np.array([8.0, -6.0, -3.0, 4.0, -3.0]),
                  np.array([8.0, -6.0, -3.0, 4.0, 7.0])):
        actual = _project(np.tril(hessian), point, THETA_RADIUS, BETA_LOWER, BETA_UPPER)
        np.testing.assert_allclose(actual, _reference_projection(hessian, point), rtol=0.0, atol=5.0e-8)


def main():
    rng = np.random.default_rng(20261127)
    _verify_choice_and_pricing(rng)
    _verify_derivatives(rng)
    _verify_projection(rng)
    print("MMM choice, greedy pricing, interior margin, derivatives and metric projection passed.")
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

        actual_regret, actual_estimates = run_trajectory(
            features, assortment, signs, uniforms, theta_star, beta_star, ALPHA, horizons,
        )
        expected_regret, expected_estimates = _dense_trajectory(
            features, assortment, signs, uniforms, theta_star, beta_star, horizons,
        )
        np.testing.assert_allclose(actual_regret, expected_regret, rtol=0.0, atol=2.0e-8)
        np.testing.assert_allclose(actual_estimates, expected_estimates, rtol=0.0, atol=2.0e-7)
        np.testing.assert_array_less(np.linalg.norm(actual_estimates[:, :-1], axis=1), THETA_RADIUS + 1.0e-9)
        assert np.all((actual_estimates[:, -1] >= BETA_LOWER) & (actual_estimates[:, -1] <= BETA_UPPER))
        print(f"d={dimension}: max checkpoint regret difference {np.max(abs(actual_regret - expected_regret)):.2e}, "
              f"max estimate difference {np.max(abs(actual_estimates - expected_estimates)):.2e}.")


if __name__ == "__main__":
    main()
