"""MDM choice and greedy pricing with standard logistic, Gumbel and Gaussian marginals."""

import math

import numpy as np
from numba import njit
from scipy.special import erfcx, expit, ndtr


LOGISTIC = 0
GUMBEL = 1
GAUSSIAN = 2
_REFLECTED_GUMBEL = 3
_SQRT_TWO = math.sqrt(2.0)
_INV_SQRT_TWO_PI = 1.0 / math.sqrt(2.0 * math.pi)
_GRID_MIN = -16.0
_GRID_SCALE = 128
_GRID_SEGMENTS = 32 * _GRID_SCALE


def _inverse_grid_fields(link, distribution):
    """Evaluate A(S(link)), its link derivative, the survival S and density."""
    if distribution == LOGISTIC:
        share = expit(-link)
        density = share * expit(link)
        ratio = 1.0 + np.exp(-link)
        slope = -ratio
    elif distribution == GUMBEL:
        scale = np.exp(-link)
        share = -np.expm1(-scale)
        density = scale * np.exp(-scale)
        ratio = np.expm1(scale) / scale
        slope = -1.0 + ratio - np.exp(scale)
    elif distribution == GAUSSIAN:
        share = ndtr(-link)
        density = _INV_SQRT_TWO_PI * np.exp(-0.5 * link * link)
        ratio = math.sqrt(math.pi / 2.0) * erfcx(link / _SQRT_TWO)
        slope = -2.0 + link * ratio
    else:
        scale = np.exp(link)
        share = np.exp(-scale)
        density = scale * share
        ratio = np.exp(-link)
        slope = -1.0 - ratio
    return -link + ratio, slope, share, density


def _hermite_coefficients(values, slopes):
    """Convert nodal values and derivatives to cell-wise cubic coefficients."""
    left_slope = slopes[:-1] / _GRID_SCALE
    right_slope = slopes[1:] / _GRID_SCALE
    difference = np.diff(values)
    return np.stack((
        values[:-1], left_slope,
        3.0 * difference - 2.0 * left_slope - right_slope,
        left_slope + right_slope - 2.0 * difference,
    ), axis=1)


def _build_inverse_grid():
    arguments = _GRID_MIN + np.arange(_GRID_SEGMENTS + 1) / _GRID_SCALE
    shares = []
    links = []
    for distribution in range(4):
        lower = np.full_like(arguments, -4.0)
        upper = np.full_like(arguments, 40.0)
        for _ in range(56):
            midpoint = (lower + upper) / 2.0
            markup, _, _, _ = _inverse_grid_fields(midpoint, distribution)
            lower = np.where(markup > arguments, midpoint, lower)
            upper = np.where(markup > arguments, upper, midpoint)
        link = (lower + upper) / 2.0
        _, slope, share, density = _inverse_grid_fields(link, distribution)
        shares.append(_hermite_coefficients(share, -density / slope))
        links.append(_hermite_coefficients(link, 1.0 / slope))
    return np.stack(shares), np.stack(links)


_SHARE_GRID, _LINK_GRID = _build_inverse_grid()


@njit(cache=True, inline="always")
def _inverse_share(argument, distribution):
    index = (argument - _GRID_MIN) * _GRID_SCALE
    cell = int(index)
    fraction = index - cell
    polynomial = _SHARE_GRID[distribution, cell]
    share = polynomial[0] + fraction * (
        polynomial[1] + fraction * (polynomial[2] + fraction * polynomial[3])
    )
    slope = (polynomial[1] + fraction * (
        2.0 * polynomial[2] + 3.0 * fraction * polynomial[3]
    )) * _GRID_SCALE
    return share, slope


@njit(cache=True, inline="always")
def _inverse_link(argument, distribution):
    index = (argument - _GRID_MIN) * _GRID_SCALE
    cell = int(index)
    fraction = index - cell
    polynomial = _LINK_GRID[distribution, cell]
    return polynomial[0] + fraction * (
        polynomial[1] + fraction * (polynomial[2] + fraction * polynomial[3])
    )


@njit(cache=True, inline="always")
def _refine_inverse(argument, distribution):
    # Correct the grid seed with Newton on the original KKT equation
    # -link + S(link)/f(link) = argument. The first-order share correction
    # has the same second-order error as the Newton correction itself.
    link = _inverse_link(argument, distribution)
    if distribution == LOGISTIC:
        scale = math.exp(-link)
        ratio = 1.0 + scale
        share = scale / ratio
        density = share / ratio
        derivative = -ratio
    elif distribution == GUMBEL:
        scale = math.exp(-link)
        share = -math.expm1(-scale)
        density = scale * math.exp(-scale)
        ratio = math.expm1(scale) / scale
        derivative = (1.0 - scale) * ratio - 2.0
    elif distribution == GAUSSIAN:
        share = 0.5 * math.erfc(link / _SQRT_TWO)
        density = _INV_SQRT_TWO_PI * math.exp(-0.5 * link * link)
        ratio = share / density
        derivative = -2.0 + link * ratio
    else:
        ratio = math.exp(-link)
        scale = 1.0 / ratio
        share = math.exp(-scale)
        density = scale * share
        derivative = -1.0 - ratio
    correction = (argument + link - ratio) / derivative
    return link + correction, share - density * correction, -density / derivative


@njit(cache=True)
def _finish_greedy(values, beta, prices, distribution, outside, dual):
    for _ in range(4):
        outside_reflected_link, total, total_slope = _refine_inverse(dual, outside)
        revenue = 0.0
        residual = -total
        derivative = -total_slope
        min_share = 1.0 - total
        for item in range(values.size):
            link, share, slope = _refine_inverse(values[item] - dual, distribution)
            prices[item] = (values[item] + link + outside_reflected_link) / beta
            residual += share
            derivative -= slope
            revenue += prices[item] * share
            min_share = min(min_share, share)
        if abs(residual) < 4e-14:
            return revenue, -outside_reflected_link, min_share
        dual -= residual / derivative
    raise RuntimeError("The MDM greedy-price refinement did not converge")


@njit(cache=True)
def _greedy_prices(values, beta, prices, distribution):
    """Fill greedy product prices and return revenue, choice dual and min share.

    Let s denote total product share and A(q)=V'(q)+q V''(q). Then the
    interior KKT system is A(q_i)=b_i-D, where D=-A_0(1-s). The map
    from s to D is A for a symmetric marginal and A of reflected Gumbel
    for the outside option in the Gumbel experiment.
    """
    outside = _REFLECTED_GUMBEL if distribution == GUMBEL else distribution
    # For 1–5 products and |b_i| <= 5.000001, the sum of implied product
    # shares minus the implied total is positive at -10 and negative at 10.
    lower, upper = -10.0, 10.0
    dual = 1.0
    for _ in range(40):
        total, total_slope = _inverse_share(dual, outside)
        residual = -total
        derivative = -total_slope
        for item in range(values.size):
            share, slope = _inverse_share(values[item] - dual, distribution)
            residual += share
            derivative -= slope

        if abs(residual) < 4e-14:
            return _finish_greedy(values, beta, prices, distribution, outside, dual)

        if residual > 0.0:
            lower = dual
        else:
            upper = dual
        candidate = dual - residual / derivative
        dual = candidate if lower < candidate < upper else (lower + upper) / 2.0
    raise RuntimeError("The MDM greedy-price equation did not converge")


@njit(cache=True, inline="always")
def _survival_and_density(link, distribution):
    if distribution == LOGISTIC:
        scale = math.exp(-abs(link))
        denominator = 1.0 + scale
        share = (scale if link >= 0.0 else 1.0) / denominator
        return share, scale / (denominator * denominator)
    if distribution == GUMBEL:
        if link < -7.0:
            return 1.0, 0.0
        scale = math.exp(-link)
        return -math.expm1(-scale), scale * math.exp(-scale)
    return (0.5 * math.erfc(link / _SQRT_TWO),
            _INV_SQRT_TWO_PI * math.exp(-0.5 * link * link))


@njit(cache=True)
def _choice_probabilities(utilities, initial_dual, probabilities, weights, distribution):
    """Fill choice shares and inverse perturbation curvatures at posted utilities."""
    # Each survival at -1 is greater than 1/2 and each survival at 2 is
    # less than 1/6. This brackets the root for two through six alternatives.
    lower, upper = np.min(utilities) - 1.0, np.max(utilities) + 2.0
    dual = min(upper, max(lower, initial_dual))
    for _ in range(60):
        residual = -1.0
        density_sum = 0.0
        for item in range(utilities.size):
            share, density = _survival_and_density(dual - utilities[item], distribution)
            probabilities[item] = share
            weights[item] = density
            residual += share
            density_sum += density
        if abs(residual) < 4e-14:
            return

        if residual > 0.0:
            lower = dual
        else:
            upper = dual
        if density_sum > 0.0:
            candidate = dual + residual / density_sum
            if lower < candidate < upper:
                dual = candidate
                continue
        dual = (lower + upper) / 2.0
    raise RuntimeError("The MDM choice equation did not converge")
