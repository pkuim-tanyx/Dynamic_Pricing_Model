"""Algorithm 1 with zero unit costs and marginal-distribution demand."""

import math

import numpy as np
from numba import njit

from .model import _choice_probabilities, _greedy_prices


THETA_RADIUS = 5.0
BETA_LOWER, BETA_UPPER = 1.0, 2.0
BETA_INITIAL = 1.0
LAMBDA_0 = 1.0
MU = 0.1


# The Hessian-metric projection and solve are shared with the MNL kernel
# (c8bb30d); they depend only on the parameter set and the Hessian.
@njit(cache=True)
def _ball_minimizer(matrix, linear_term, radius):
    solution = np.linalg.solve(matrix, linear_term)
    if np.dot(solution, solution) <= radius * radius:
        return solution

    # For an active ball, (matrix + multiplier I) theta = linear_term.
    # Diagonalize once and bisect the strictly decreasing norm of theta.
    eigenvalues, basis = np.linalg.eigh(matrix)
    coefficients = basis.T @ linear_term
    lower = 0.0
    upper = math.sqrt(np.dot(linear_term, linear_term)) / radius
    for _ in range(55):
        multiplier = (lower + upper) / 2.0
        coordinates = coefficients / (eigenvalues + multiplier)
        if np.dot(coordinates, coordinates) > radius * radius:
            lower = multiplier
        else:
            upper = multiplier
    return basis @ (coefficients / (eigenvalues + upper))


@njit(cache=True)
def _project(hessian_lower, point, theta_radius, beta_lower, beta_upper):
    """Project in the accumulated Hessian metric onto the ball times interval."""
    d = point.size - 1
    hessian = hessian_lower.copy()
    for row in range(d + 1):
        for col in range(row):
            hessian[col, row] = hessian[row, col]

    linear_term = hessian @ point
    theta_matrix = np.ascontiguousarray(hessian[:d, :d])
    coupling = np.ascontiguousarray(hessian[d, :d])
    beta_curvature = hessian[d, d]

    # Eliminate the unrestricted beta and enforce the theta ball first.
    schur = theta_matrix - np.outer(coupling, coupling) / beta_curvature
    theta = _ball_minimizer(
        schur, linear_term[:d] - coupling * linear_term[d] / beta_curvature, theta_radius
    )
    beta = (linear_term[d] - np.dot(coupling, theta)) / beta_curvature
    if beta < beta_lower or beta > beta_upper:
        # The value after minimizing over theta is convex in beta, so the
        # endpoint between its unrestricted minimizer and the interval is active.
        beta = min(beta_upper, max(beta_lower, beta))
        theta = _ball_minimizer(theta_matrix, linear_term[:d] - coupling * beta, theta_radius)

    projection = np.empty_like(point)
    projection[:d] = theta
    projection[d] = beta
    return projection


@njit(cache=True, fastmath={"contract"})
def _solve_factored(factor, rhs, solution):
    """Solve a positive definite system with its lower Cholesky factor."""
    dimension = rhs.size
    for row in range(dimension):
        value = rhs[row]
        for col in range(row):
            value -= factor[row, col] * solution[col]
        solution[row] = value / factor[row, row]

    for row in range(dimension - 1, -1, -1):
        solution[row] /= factor[row, row]
        for col in range(row):
            solution[col] -= factor[row, col] * solution[row]


@njit(cache=True, nogil=True, fastmath={"contract"})
def run_trajectory(features, assortment, signs, uniforms, theta_star, beta_star, alpha_g, horizons, distribution, epsilon_g):
    """Run a zero-cost MDM trajectory and record regret and updated estimates."""
    dimension = theta_star.size
    parameter_dimension = dimension + 1
    products = assortment.shape[1]

    eta = np.zeros(parameter_dimension)
    eta[-1] = BETA_INITIAL
    hessian_lower = LAMBDA_0 * np.eye(parameter_dimension)
    inverse_step = 1.0 / MU

    regret_at_horizon = np.empty(horizons.size)
    estimate_at_horizon = np.empty((horizons.size, parameter_dimension))
    design = np.empty((products, parameter_dimension))
    values = np.empty(products)
    true_values = np.empty(products)
    prices = np.empty(products)
    oracle_prices = np.empty(products)
    utilities = np.zeros(products + 1)
    true_utilities = np.zeros(products + 1)
    probabilities = np.empty(products + 1)
    true_probabilities = np.empty(products + 1)
    curvature_weights = np.empty(products + 1)
    true_weights = np.empty(products + 1)
    weighted_design = np.empty(parameter_dimension)
    gradient = np.empty(parameter_dimension)
    direction = np.empty(parameter_dimension)
    coupling_correction = np.empty(dimension)
    point = np.empty(parameter_dimension)

    cumulative_regret = 0.0
    checkpoint = 0
    for row in range(horizons[-1]):
        step = row + 1
        beta = eta[-1]
        for item in range(products):
            product = assortment[row, item]
            value = 0.0
            true_value = 0.0
            for col in range(dimension):
                feature = features[row, product, col]
                design[item, col] = feature
                value += eta[col] * feature
                true_value += theta_star[col] * feature
            values[item] = value
            true_values[item] = true_value

        _, greedy_choice_dual, greedy_min_share = _greedy_prices(values, beta, prices, distribution)
        oracle_revenue, oracle_choice_dual, oracle_min_share = _greedy_prices(
            true_values, beta_star, oracle_prices, distribution
        )
        # The interior maximizers also solve the share-truncated problem.
        if min(greedy_min_share, oracle_min_share) < epsilon_g:
            raise RuntimeError("Greedy probability violates the certified share floor")
        delta = alpha_g * min(1.0, math.sqrt(math.sqrt(parameter_dimension / step)))
        for item in range(products):
            prices[item] += delta * signs[row, item]
            design[item, -1] = -prices[item]
            utilities[item + 1] = values[item] - beta * prices[item]
            true_utilities[item + 1] = true_values[item] - beta_star * prices[item]

        _choice_probabilities(
            true_utilities, oracle_choice_dual, true_probabilities, true_weights, distribution
        )
        _choice_probabilities(
            utilities, greedy_choice_dual, probabilities, curvature_weights, distribution
        )
        posted_revenue = 0.0
        for item in range(products):
            posted_revenue += prices[item] * true_probabilities[item + 1]
        regret = oracle_revenue - posted_revenue
        if regret < -1e-10 or not math.isfinite(regret):
            raise RuntimeError("Invalid one-period MDM regret")
        cumulative_regret += regret

        choice = products
        cumulative_probability = 0.0
        for alternative in range(products):
            cumulative_probability += true_probabilities[alternative]
            if uniforms[row] < cumulative_probability:
                choice = alternative
                break

        # J(u)=diag(v)-vv^T/sum(v), with v_i=1/V''(q_i). The outside
        # option has a zero design row but contributes to the denominator.
        weight_sum = np.sum(curvature_weights)
        weighted_design[:] = 0.0
        gradient[:] = 0.0
        for item in range(products):
            weight = curvature_weights[item + 1]
            residual = probabilities[item + 1] - (1.0 if item + 1 == choice else 0.0)
            for index in range(parameter_dimension):
                weighted = weight * design[item, index]
                weighted_design[index] += weighted
                gradient[index] += residual * design[item, index]
                for col in range(index + 1):
                    hessian_lower[index, col] += weighted * design[item, col]
        for index in range(parameter_dimension):
            mean = weighted_design[index] / weight_sum
            for col in range(index + 1):
                hessian_lower[index, col] -= mean * weighted_design[col]

        factor = np.linalg.cholesky(hessian_lower)
        _solve_factored(factor, gradient, direction)
        theta_squared_norm = 0.0
        for index in range(parameter_dimension):
            point[index] = eta[index] - inverse_step * direction[index]
            if index < dimension:
                theta_squared_norm += point[index] * point[index]
        if theta_squared_norm > THETA_RADIUS * THETA_RADIUS:
            eta[:] = _project(hessian_lower, point, THETA_RADIUS, BETA_LOWER, BETA_UPPER)
        elif point[-1] < BETA_LOWER or point[-1] > BETA_UPPER:
            # With theta already feasible, minimizing over its ball alone
            # leaves point unchanged. Only the nearer beta endpoint can be active.
            beta_endpoint = min(BETA_UPPER, max(BETA_LOWER, point[-1]))
            beta_gap = point[-1] - beta_endpoint
            _solve_factored(factor, hessian_lower[-1, :dimension], coupling_correction)
            eta[:-1] = point[:-1] + beta_gap * coupling_correction
            if np.dot(eta[:-1], eta[:-1]) > THETA_RADIUS * THETA_RADIUS:
                eta[:] = _project(hessian_lower, point, THETA_RADIUS, BETA_LOWER, BETA_UPPER)
            else:
                eta[-1] = beta_endpoint
        else:
            eta[:] = point

        if step == horizons[checkpoint]:
            regret_at_horizon[checkpoint] = cumulative_regret
            estimate_at_horizon[checkpoint] = eta
            checkpoint += 1

    return regret_at_horizon, estimate_at_horizon
