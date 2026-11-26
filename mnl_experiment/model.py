"""Exact pricing and uniform share bounds for MNL with zero unit cost."""

import math

from scipy.special import logsumexp, wrightomega


def mnl_constants(assortment_size, theta_radius, beta_max):
    """Return the experiment's admissible epsilon_g and Eq. (13) alpha_g."""
    max_scaled_price = 1 + wrightomega(math.log(assortment_size) + theta_radius - 1)
    # The optimal outside share is 1/z and each product share is exp(v_i-z)/z,
    # with z = beta * price. Thus this floor applies to every coordinate.
    epsilon_g = min(1 / 8, math.exp(-theta_radius - max_scaled_price) / max_scaled_price)
    min_perturbation_curvature = 1 / (1 - epsilon_g)
    alpha_g = 2 * epsilon_g * min_perturbation_curvature / beta_max
    return epsilon_g, alpha_g


def mnl_optimum(valuations, beta):
    """Return the common optimal price and its revenue, along the final axis."""
    # omega(a) solves w + log(w) = a, so this is W_0(sum(exp(v_i))/e).
    w = wrightomega(logsumexp(valuations, axis=-1) - 1)
    return (1 + w) / beta, w / beta
