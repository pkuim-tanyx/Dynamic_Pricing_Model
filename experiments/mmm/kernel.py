"""Numerical kernel for Algorithm 1 with unit-scale MMM perturbations."""

import math

import numpy as np
from numba import njit


EPSILON_G = 0.0005
THETA_RADIUS = 5.0
BETA_LOWER, BETA_UPPER = 1.0, 2.0
BETA_INITIAL = 1.0
LAMBDA_0 = 1.0
MU = 0.1

# Seed the exact inverse of A at a uniform grid of dual arguments. The
# interpolation below only initializes a Halley step on the original equation.
_GRID_START = -16.0
_GRID_SCALE = 64
_grid = _GRID_START + np.arange(2049) / _GRID_SCALE
_left = np.zeros_like(_grid)
_right = np.full_like(_grid, 5.0)
for _ in range(55):
    _mid = (_left + _right) / 2
    _below = 0.25 * _mid**3 + _mid - 0.25 / _mid < _grid
    _left = np.where(_below, _mid, _left)
    _right = np.where(_below, _right, _mid)
_ROOT_GRID = (_left + _right) / 2


@njit(cache=True, inline="always")
def _inverse_markup(argument):
    """Return r=sqrt(q/(1-q)), q and dq/dA at A(q)=argument."""
    index = (argument - _GRID_START) * _GRID_SCALE
    low = int(index)
    r = _ROOT_GRID[low] + (index - low) * (_ROOT_GRID[low + 1] - _ROOT_GRID[low])
    inverse_r = 1.0 / r
    residual = 0.25 * (r * r * r - inverse_r) + r - argument
    slope = 1.0 + 0.75 * r * r + 0.25 * inverse_r * inverse_r
    curvature = 1.5 * r - 0.5 * inverse_r * inverse_r * inverse_r
    r -= residual / (slope - 0.5 * residual * curvature / slope)

    square = r * r
    inv_sum = 1.0 / (1.0 + square)
    slope = 1.0 + 0.75 * square + 0.25 / square
    return r, square * inv_sum, 2.0 * r * inv_sum * inv_sum / slope


@njit(cache=True)
def _greedy_prices(values, beta, prices):
    """Solve the interior pricing KKT system in the scalar dual variable."""
    # Writing s=sum(q_i) and A(q)=V'(q)+qV''(q), the KKT system is
    # A(q_i)=value_i-A(s). The root sum(q_i)-s is decreasing in A(s).
    # At -8 it is positive and at 8 it is negative for K<=5 and |b_i|<=5.
    lower, upper = -8.0, 8.0
    dual = 0.7
    for _ in range(32):
        r_total, total, total_derivative = _inverse_markup(dual)
        residual = -total
        derivative = -total_derivative
        for item in range(values.size):
            r, probability, slope = _inverse_markup(values[item] - dual)
            prices[item] = r  # Reuse this buffer for the final price calculation.
            residual += probability
            derivative -= slope
        if abs(residual) < 4e-14:
            if 1.0 - total < EPSILON_G:
                raise RuntimeError("Greedy outside probability violates the margin")
            total_markup = (1.0 + r_total * r_total) ** 2 / (4.0 * r_total)
            revenue = 0.0
            for item in range(values.size):
                r = prices[item]
                square = r * r
                probability = square / (1.0 + square)
                if probability < EPSILON_G:
                    raise RuntimeError("Greedy product probability violates the margin")
                # Equivalent to price recovery by the KKT conditions.
                prices[item] = ((1.0 + square) ** 2 / (4.0 * r) + total_markup) / beta
                revenue += prices[item] * probability
            return revenue, 0.5 * (r_total - 1.0 / r_total)

        if residual > 0.0:
            lower = dual
        else:
            upper = dual
        candidate = dual - residual / derivative
        dual = candidate if lower < candidate < upper else (lower + upper) / 2.0
    raise RuntimeError("The MMM greedy-price equation did not converge")


@njit(cache=True)
def greedy_prices(values, beta):
    """Return the greedy product prices and their expected revenue."""
    prices = np.empty_like(values)
    revenue, _ = _greedy_prices(values, beta, prices)
    return prices, revenue


@njit(cache=True)
def _choice_probabilities(utilities, initial_dual, probabilities):
    """Solve the choice simplex equality using the inverse of V'."""
    lower = np.min(utilities)
    upper = np.max(utilities) + 2.0
    dual = min(upper, max(lower, initial_dual))
    for _ in range(45):
        residual = -1.0
        derivative = 0.0
        for item in range(utilities.size):
            link = utilities[item] - dual
            scale = math.sqrt(1.0 + link * link)
            # Rationalize 1 + link / scale for negative link.
            probability = (
                0.5 / (scale * (scale - link)) if link < 0.0 else 0.5 * (1.0 + link / scale)
            )
            probabilities[item] = probability
            residual += probability
            derivative -= 0.5 / (scale * scale * scale)
        if abs(residual) < 4e-14:
            return

        if residual > 0.0:
            lower = dual
        else:
            upper = dual
        candidate = dual - residual / derivative
        dual = candidate if lower < candidate < upper else (lower + upper) / 2.0
    raise RuntimeError("The MMM choice equation did not converge")


@njit(cache=True)
def choice_probabilities(utilities):
    """Return the MMM choice vector, including the outside option first."""
    probabilities = np.empty_like(utilities)
    _choice_probabilities(utilities, 0.0, probabilities)
    return probabilities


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
    """Run a zero-cost MMM trajectory and record regret and updated estimates."""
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
    curvature_weights = np.empty(products)
    weighted_design = np.empty(parameter_dimension)
    gradient = np.empty(parameter_dimension)
    direction = np.empty(parameter_dimension)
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

        _, greedy_choice_dual = _greedy_prices(values, beta, prices)
        oracle_revenue, oracle_choice_dual = _greedy_prices(true_values, beta_star, oracle_prices)
        delta = alpha_g * min(1.0, math.sqrt(math.sqrt(parameter_dimension / step)))
        for item in range(products):
            prices[item] += delta * signs[row, item]
            design[item, -1] = -prices[item]
            utilities[item + 1] = values[item] - beta * prices[item]
            true_utilities[item + 1] = true_values[item] - beta_star * prices[item]

        _choice_probabilities(true_utilities, oracle_choice_dual, true_probabilities)
        _choice_probabilities(utilities, greedy_choice_dual, probabilities)
        posted_revenue = 0.0
        for item in range(products):
            posted_revenue += prices[item] * true_probabilities[item + 1]
        regret = oracle_revenue - posted_revenue
        if regret < -1e-10 or not math.isfinite(regret):
            raise RuntimeError("Invalid one-period MMM regret")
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
        outside_product = probabilities[0] * (1.0 - probabilities[0])
        weight_sum = 4.0 * outside_product * math.sqrt(outside_product)
        for item in range(products):
            probability = probabilities[item + 1]
            product = probability * (1.0 - probability)
            curvature_weights[item] = 4.0 * product * math.sqrt(product)
            weight_sum += curvature_weights[item]
        weighted_design[:] = 0.0
        gradient[:] = 0.0
        for item in range(products):
            weight = curvature_weights[item]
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

        _cholesky_solve(hessian_lower, gradient, direction)
        theta_squared_norm = 0.0
        for index in range(parameter_dimension):
            point[index] = eta[index] - inverse_step * direction[index]
            if index < dimension:
                theta_squared_norm += point[index] * point[index]
        if (
            theta_squared_norm > THETA_RADIUS * THETA_RADIUS
            or point[-1] < BETA_LOWER
            or point[-1] > BETA_UPPER
        ):
            eta[:] = _project(hessian_lower, point, THETA_RADIUS, BETA_LOWER, BETA_UPPER)
        else:
            eta[:] = point

        if step == horizons[checkpoint]:
            regret_at_horizon[checkpoint] = cumulative_regret
            estimate_at_horizon[checkpoint] = eta
            checkpoint += 1

    return regret_at_horizon, estimate_at_horizon
