"""Compare the MNL simulation with an independent SciPy implementation."""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp, softmax

from .kernel import run_trajectory
from .model import mnl_constants, mnl_optimum


def solve_greedy_price(values, beta):
    """Solve the common-price first-order condition by bracketing."""
    upper = 1.0 + values.size + np.max(np.abs(values))
    price_index = brentq(
        lambda z: 1.0 + np.exp(values - z).sum() - z,
        1.0,
        upper,
        xtol=1e-14,
    )
    return price_index / beta


def verify_reduced_pricing(epsilon):
    values = np.array([-5.0, -1.0, 0.0, 2.0, 5.0])
    probabilities = softmax(np.r_[0.0, values - solve_greedy_price(values, 1.0)])
    valuations = np.vstack([values, np.full_like(values, -5.0), np.full_like(values, 5.0)])
    beta = 1.4
    prices, revenues = mnl_optimum(valuations, beta)
    reference_prices = np.array([solve_greedy_price(v, beta) for v in valuations])
    reference_probabilities = softmax(
        np.column_stack([np.zeros(len(valuations)), valuations - beta * reference_prices[:, None]]),
        axis=1,
    )
    np.testing.assert_allclose(prices, reference_prices, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        revenues, reference_prices * reference_probabilities[:, 1:].sum(axis=1), atol=1e-12, rtol=0
    )
    assert np.min(reference_probabilities) >= epsilon

    def negative_profit(shares):
        return shares[1:] @ (np.log(shares[1:]) - values - np.log(shares[0]))

    def negative_profit_gradient(shares):
        return np.r_[
            -shares[1:].sum() / shares[0],
            np.log(shares[1:]) + 1.0 - values - np.log(shares[0]),
        ]

    result = minimize(
        negative_profit,
        np.full(probabilities.size, 1.0 / probabilities.size),
        jac=negative_profit_gradient,
        bounds=[(epsilon, 1.0)] * probabilities.size,
        constraints={
            "type": "eq",
            "fun": lambda q: q.sum() - 1.0,
            "jac": lambda q: np.ones_like(q),
        },
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 500},
    )
    assert result.success, result.message
    assert np.min(probabilities) >= epsilon
    np.testing.assert_allclose(result.x, probabilities, atol=1e-7, rtol=0)
    print("Closed-form pricing and revenue match the scalar and truncated-simplex solvers.")


def metric_projection(center, metric, theta_radius):
    """Project with a generic constrained optimizer."""
    clipped = center.copy()
    clipped[-1] = np.clip(clipped[-1], 1.0, 2.0)
    norm = np.linalg.norm(clipped[:-1])
    if norm > theta_radius:
        clipped[:-1] *= theta_radius / norm
    if np.array_equal(clipped, center):
        return center

    scale = max(np.mean(np.diag(metric)), np.linalg.norm(metric @ (clipped - center)))
    metric = metric / scale

    def objective(eta):
        delta = eta - center
        return 0.5 * delta @ metric @ delta, metric @ delta

    result = minimize(
        objective,
        clipped,
        jac=True,
        bounds=[(None, None)] * (center.size - 1) + [(1.0, 2.0)],
        constraints={
            "type": "ineq",
            "fun": lambda eta: theta_radius**2 - eta[:-1] @ eta[:-1],
            "jac": lambda eta: np.r_[-2.0 * eta[:-1], 0.0],
        },
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    assert result.success, result.message
    return result.x


def reference_trajectory(features, assortment, signs, uniforms, theta, beta, alpha):
    dimension = theta.size
    eta = np.r_[np.zeros(dimension), 1.0]
    metric = np.eye(dimension + 1)
    estimates = np.empty((len(features), dimension + 1))
    cumulative_regret = np.empty(len(features))
    regret = 0.0

    for index, feature_rows in enumerate(features):
        period = index + 1
        x = feature_rows[assortment[index]].astype(np.float64)
        greedy_price = solve_greedy_price(x @ eta[:-1], eta[-1])
        magnitude = alpha * min(1.0, ((dimension + 1) / period) ** 0.25)
        prices = greedy_price + magnitude * signs[index]

        values = x @ theta
        oracle_price = solve_greedy_price(values, beta)
        oracle_probs = softmax(np.r_[0.0, values - beta * oracle_price])
        true_probs = softmax(np.r_[0.0, values - beta * prices])
        choice = np.searchsorted(np.cumsum(true_probs), uniforms[index], side="right")
        regret += oracle_price * oracle_probs[1:].sum() - prices @ true_probs[1:]

        design = np.vstack([np.zeros(dimension + 1), np.column_stack([x, -prices])])
        predicted = softmax(design @ eta)
        gradient = design.T @ predicted - design[choice]
        jacobian = np.diag(predicted) - np.outer(predicted, predicted)
        metric += design.T @ jacobian @ design
        center = eta - 10.0 * np.linalg.solve(metric, gradient)
        eta = metric_projection(center, metric, theta_radius=5.0)
        estimates[index] = eta
        cumulative_regret[index] = regret
    return cumulative_regret, estimates


def verify_derivatives():
    rng = np.random.default_rng(1347)
    design = np.vstack([np.zeros(5), rng.normal(size=(5, 5))])
    eta = rng.normal(size=5)
    choice = 2

    def loss(params):
        utility = design @ params
        return logsumexp(utility) - utility[choice]

    def gradient(params):
        return design.T @ softmax(design @ params) - design[choice]

    probability = softmax(design @ eta)
    hessian = design.T @ (np.diag(probability) - np.outer(probability, probability)) @ design
    directions = 1e-5 * np.eye(eta.size)
    gradient_fd = np.array([
        (loss(eta + direction) - loss(eta - direction)) / 2e-5
        for direction in directions
    ])
    hessian_fd = np.column_stack([
        (gradient(eta + direction) - gradient(eta - direction)) / 2e-5
        for direction in directions
    ])
    np.testing.assert_allclose(gradient(eta), gradient_fd, atol=1e-8, rtol=0)
    np.testing.assert_allclose(hessian, hessian_fd, atol=1e-8, rtol=0)
    print("MNL Fenchel–Young derivatives match central differences.")


def verify_trajectory(dimension, alpha):
    rng = np.random.default_rng(20261126 + dimension)
    periods, products, offers = 64, 10, 5
    contexts = rng.normal(size=(periods, products, dimension))
    contexts /= np.linalg.norm(contexts, axis=2, keepdims=True)
    contexts = contexts.astype(np.float32)
    assortment = np.array([
        rng.choice(products, size=offers, replace=False) for _ in range(periods)
    ], dtype=np.int8)
    signs = 2 * rng.integers(0, 2, size=(periods, offers), dtype=np.int8) - 1
    uniforms = rng.random(periods)
    theta = rng.normal(size=dimension)
    theta *= 4.0 / np.linalg.norm(theta)
    beta = 1.65
    horizons = np.arange(1, periods + 1, dtype=np.int64)

    expected_regret, expected_estimates = reference_trajectory(
        contexts, assortment, signs, uniforms, theta, beta, alpha
    )
    regret, estimates = run_trajectory(
        contexts, assortment, signs, uniforms, theta, beta, alpha, horizons
    )
    np.testing.assert_allclose(regret, expected_regret, atol=5e-6, rtol=0)
    np.testing.assert_allclose(estimates, expected_estimates, atol=5e-6, rtol=0)
    assert np.min(np.diff(regret)) >= -1e-12
    assert np.max(np.linalg.norm(estimates[:, :-1], axis=1)) <= 5.0 + 1e-10
    assert np.min(estimates[:, -1]) >= 1.0 - 1e-10
    assert np.max(estimates[:, -1]) <= 2.0 + 1e-10
    regret_error = np.max(np.abs(regret - expected_regret))
    estimate_error = np.max(np.abs(estimates - expected_estimates))
    print(
        f"d={dimension}: {periods} periods, maximum regret difference={regret_error:.3e}, "
        f"maximum estimate difference={estimate_error:.3e}."
    )


def main():
    epsilon, alpha = mnl_constants(5, 5.0, 2.0)
    verify_reduced_pricing(epsilon)
    verify_derivatives()
    for dimension in (2, 10, 50):
        verify_trajectory(dimension, alpha)


if __name__ == "__main__":
    main()
