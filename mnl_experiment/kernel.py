"""Compiled MNL specialization of the paper's online Newton pricing policy."""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _optimal_markup_multiplier(sum_exp):
    """Return 1 + W₀(sum_exp / e) using Halley's method on the positive branch."""
    argument = sum_exp / math.e
    w = math.log1p(argument)
    for _ in range(10):
        exp_w = math.exp(w)
        residual = w * exp_w - argument
        slope = w + 1.0
        update = residual / (exp_w * slope - residual * (w + 2.0) / (2.0 * slope))
        w -= update
        if abs(update) <= 2.0e-15 * slope:
            return 1.0 + w
    raise RuntimeError("The MNL pricing equation did not converge")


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
def _cholesky_solve(hessian_lower, gradient, solution):
    """Solve the positive definite Newton system using the lower triangle."""
    dimension = gradient.size
    factor = np.linalg.cholesky(hessian_lower)
    for row in range(dimension):
        value = gradient[row]
        for col in range(row):
            value -= factor[row, col] * solution[col]
        solution[row] = value / factor[row, row]

    for row in range(dimension - 1, -1, -1):
        solution[row] /= factor[row, row]
        for col in range(row):
            solution[col] -= factor[row, col] * solution[row]


@njit(cache=True, nogil=True, fastmath={"contract"})
def run_trajectory(features, assortment, signs, uniforms, theta_star, beta_star, alpha_g, horizons):
    """Run one zero-cost MNL trajectory and return regret and post-update estimates at horizons.

    Rows of assortment and signs are aligned, and feature columns contain the
    supplied product covariates. Each uniform draws one categorical choice with
    the outside option first. Horizons count the number of completed rounds.
    """
    dimension = theta_star.size
    parameter_dimension = dimension + 1
    products = assortment.shape[1]
    theta_radius, beta_lower, beta_upper = 5.0, 1.0, 2.0
    inverse_step = 10.0  # 1 / mu, with mu = 0.1
    eta = np.zeros(parameter_dimension)
    eta[-1] = 1.0
    hessian_lower = np.eye(parameter_dimension)  # H_0 = lambda_0 I, lambda_0 = 1

    regret_at_horizon = np.empty(horizons.size)
    estimate_at_horizon = np.empty((horizons.size, parameter_dimension))
    design = np.empty((products, parameter_dimension))
    exp_values = np.empty(products)
    exp_true_values = np.empty(products)
    probabilities = np.empty(products)
    true_weights = np.empty(products)
    mean_design = np.empty(parameter_dimension)
    gradient = np.empty(parameter_dimension)
    direction = np.empty(parameter_dimension)
    point = np.empty(parameter_dimension)

    cumulative_regret = 0.0
    checkpoint = 0
    for row in range(horizons[-1]):
        step = row + 1
        beta = eta[-1]
        sum_exp = 0.0
        sum_exp_true = 0.0
        for item in range(products):
            product = assortment[row, item]
            value = 0.0
            true_value = 0.0
            for col in range(dimension):
                feature = features[row, product, col]
                design[item, col] = feature
                value += eta[col] * feature
                true_value += theta_star[col] * feature
            exp_values[item] = math.exp(value)
            exp_true_values[item] = math.exp(true_value)
            sum_exp += exp_values[item]
            sum_exp_true += exp_true_values[item]

        # The MNL optimum satisfies beta p = 1 / q_0. Its shares lie in
        # the admissible truncated simplex, so the exact price is unchanged.
        multiplier = _optimal_markup_multiplier(sum_exp)
        greedy_price = multiplier / beta
        oracle_revenue = (_optimal_markup_multiplier(sum_exp_true) - 1.0) / beta_star
        delta = alpha_g * min(1.0, math.sqrt(math.sqrt(parameter_dimension / step)))
        scale_low = math.exp(-beta * (greedy_price - delta))
        scale_high = math.exp(-beta * (greedy_price + delta))
        true_scale_low = math.exp(-beta_star * (greedy_price - delta))
        true_scale_high = math.exp(-beta_star * (greedy_price + delta))
        normalizer = 1.0
        true_normalizer = 1.0
        true_revenue_numerator = 0.0
        for item in range(products):
            if signs[row, item] < 0:
                price = greedy_price - delta
                probabilities[item] = exp_values[item] * scale_low
                true_weights[item] = exp_true_values[item] * true_scale_low
            else:
                price = greedy_price + delta
                probabilities[item] = exp_values[item] * scale_high
                true_weights[item] = exp_true_values[item] * true_scale_high
            design[item, -1] = -price
            normalizer += probabilities[item]
            true_normalizer += true_weights[item]
            true_revenue_numerator += price * true_weights[item]

        cumulative_regret += oracle_revenue - true_revenue_numerator / true_normalizer
        draw = uniforms[row] * true_normalizer
        choice = -1
        if draw >= 1.0:
            downstream = 1.0
            choice = products - 1
            for item in range(products):
                downstream += true_weights[item]
                if draw < downstream:
                    choice = item
                    break

        # Gradient X̃ᵀ(q−e_y) and Hessian X̃ᵀdiag(q)X̃−(X̃ᵀq)(X̃ᵀq)ᵀ
        # at the posted prices. The outside-option design row is zero.
        mean_design[:] = 0.0
        for item in range(products):
            probability = probabilities[item] / normalizer
            for col in range(parameter_dimension):
                mean_design[col] += probability * design[item, col]
            for index in range(parameter_dimension):
                weighted = probability * design[item, index]
                for col in range(index + 1):
                    hessian_lower[index, col] += weighted * design[item, col]

        for index in range(parameter_dimension):
            gradient[index] = mean_design[index]
            if choice >= 0:
                gradient[index] -= design[choice, index]
            for col in range(index + 1):
                hessian_lower[index, col] -= mean_design[index] * mean_design[col]

        _cholesky_solve(hessian_lower, gradient, direction)
        theta_squared_norm = 0.0
        for index in range(parameter_dimension):
            point[index] = eta[index] - inverse_step * direction[index]
            if index < dimension:
                theta_squared_norm += point[index] * point[index]
        if theta_squared_norm > theta_radius * theta_radius or point[-1] < beta_lower or point[-1] > beta_upper:
            eta[:] = _project(hessian_lower, point, theta_radius, beta_lower, beta_upper)
        else:
            eta[:] = point

        if step == horizons[checkpoint]:
            regret_at_horizon[checkpoint] = cumulative_regret
            estimate_at_horizon[checkpoint] = eta
            checkpoint += 1

    return regret_at_horizon, estimate_at_horizon
