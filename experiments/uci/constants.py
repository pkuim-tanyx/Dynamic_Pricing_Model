"""Uniform share margins and constants in paper equations (13) and (17)."""

import math
from dataclasses import asdict, dataclass

from scipy.optimize import brentq
from scipy.special import erfcx, log_expit, log_ndtr, logsumexp, ndtri_exp, wrightomega


_LOG_TWO = math.log(2.0)
_LOG_NORMAL_PEAK = -0.5 * math.log(2.0 * math.pi)
_REFLECTED_GUMBEL = "reflected_gumbel"
_CURVATURE_MINIMA = {
    "logistic": 4.0,
    "gumbel": math.e,
    "gaussian": math.sqrt(2.0 * math.pi),
    "mmm": 2.0,
}


@dataclass(frozen=True)
class PricingConstants:
    epsilon_g: float
    epsilon_log: float
    m2_g: float
    alpha_g: float
    alpha_log: float
    product_margin_log: float
    outside_margin_log: float
    product_mass_upper_bound: float
    outside_mass_upper_bound: float
    max_utility_difference: float
    m1_g: float
    p_g: float
    p_max: float
    u_max: float
    epsilon_a_log: float
    v_min_log: float
    v_max_log: float
    mu_eq17: float
    mu_eq17_log: float
    mu_upper_bound: float
    mu: float

    def as_config(self):
        return {
            **asdict(self),
            "epsilon_g_scientific": _format_log_value(self.epsilon_log),
            "alpha_g_scientific": _format_log_value(self.alpha_log),
            "epsilon_a_scientific": _format_log_value(self.epsilon_a_log),
            "mu_eq17_scientific": _format_log_value(self.mu_eq17_log),
        }


def _format_log_value(log_value):
    log_ten = math.log(10.0)
    exponent = math.floor(log_value / log_ten)
    mantissa = math.exp(log_value - exponent * log_ten)
    return f"{mantissa:.12g}e{exponent:+d}"


def _increasing_root(function):
    lower, upper = -1.0, 1.0
    while function(lower) > 0.0:
        lower *= 2.0
    while function(upper) < 0.0:
        upper *= 2.0
    return brentq(function, lower, upper, xtol=5e-13)


def _product_derivative_at_link(model, link):
    # At r = -V'(q), the product's A(q) is -r + q V''(q).
    if model == "logistic":
        return -link + 1.0 + math.exp(-link)
    if model == "gumbel":
        scale = math.exp(-link)
        if scale > 700.0:
            return math.inf
        return -link + math.expm1(scale) / scale
    if model == _REFLECTED_GUMBEL:
        return -link + math.exp(-link)
    if model == "gaussian":
        mills_ratio = math.sqrt(math.pi / 2.0) * erfcx(link / math.sqrt(2.0))
        return -link + mills_ratio
    radius = math.hypot(1.0, link)
    radius_minus_link = 1.0 / (radius + link) if link >= 0.0 else radius - link
    return -link + radius * radius * radius_minus_link


def _inverse_product_derivative(model, argument):
    return _increasing_root(
        lambda link: argument - _product_derivative_at_link(model, link)
    )


def _link_log_share(model, link, complementary=False):
    if model == "gumbel":
        if link < -7.0 and not complementary:
            return 0.0  # share rounds to one
        if link > 37.0 and not complementary:
            return -link  # remainder is below binary64 precision
        if link < -709.0:
            return -math.inf  # log complementary share is outside binary64 range
        exponent = -math.exp(-link)
        return exponent if complementary else math.log(-math.expm1(exponent))
    if model == _REFLECTED_GUMBEL:
        exponent = -math.exp(link)
        return math.log(-math.expm1(exponent)) if complementary else exponent

    signed_link = -link if complementary else link
    if model == "logistic":
        return float(log_expit(-signed_link))
    if model == "gaussian":
        return float(log_ndtr(-signed_link))
    radius = math.hypot(1.0, signed_link)
    if signed_link >= 0.0:
        return -_LOG_TWO - math.log(radius) - math.log(radius + signed_link)
    return math.log1p(-signed_link / radius) - _LOG_TWO


def _product_log_share(model, argument):
    if model == "mnl":
        # A(q) = log(q) + 2, with its inverse capped at 1.
        return min(argument - 2.0, 0.0)
    link = _inverse_product_derivative(model, argument)
    return _link_log_share(model, link)


def _outside_log_share(model, argument):
    if model == "mnl":
        # A_0(q) = log(q) + 2 - 1/q. Setting w = 1/q gives
        # w + log(w) = 2 - A_0(q), solved by the Wright omega function.
        return -math.log(wrightomega(2.0 - argument)) if argument < 1.0 else 0.0

    # A_0(q) = -A_reflected(1-q). The other perturbations are symmetric.
    reflected = _REFLECTED_GUMBEL if model == "gumbel" else model
    link = _inverse_product_derivative(reflected, -argument)
    return _link_log_share(reflected, link, complementary=True)


def _log_neg_log_complement(log_share):
    if log_share < -37.0:
        return log_share  # log(-log(1 - share)) = log(share) + O(share)
    return math.log(-math.log1p(-math.exp(log_share)))


def _max_abs_perturbation_slope(model, epsilon_log):
    epsilon = math.exp(epsilon_log)
    log_complement = math.log1p(-epsilon)
    if model == "mnl":
        return max(abs(epsilon_log + 1.0), abs(log_complement + 1.0))
    if model == "logistic":
        return log_complement - epsilon_log
    if model == "gumbel":
        return max(abs(_log_neg_log_complement(epsilon_log)), abs(math.log(-epsilon_log)))
    if model == "gaussian":
        return float(-ndtri_exp(epsilon_log))
    return (1.0 - 2.0 * epsilon) * math.exp(-0.5 * (epsilon_log + log_complement)) / 2.0


def _lowest_choice_log_share(model, highest_utility_count, other_gaps):
    """Solve the choice KKT system using gaps from the highest utility."""
    lowest_utility_gap = max(other_gaps)
    if model == "mnl":
        normalizer = logsumexp([math.log(highest_utility_count), *(-gap for gap in other_gaps)])
        return float(-lowest_utility_gap - normalizer)

    def residual(link):
        resting_log_shares = [_link_log_share(model, link + gap) for gap in other_gaps]
        if highest_utility_count > 1:
            resting_log_shares.append(
                math.log(highest_utility_count - 1) + _link_log_share(model, link)
            )
        log_complement = _link_log_share(model, link, complementary=True)
        return log_complement - logsumexp(resting_log_shares)

    # Match the complement of one highest-utility choice to the sum of the
    # remaining shares. Log space keeps both sides accurate in thin tails.
    link = _increasing_root(residual)
    return _link_log_share(model, link + lowest_utility_gap)


def _epsilon_a_log(model, products, u_max):
    # The share decreases in all competing utilities and increases in its
    # own utility. Competition also increases when an alternative is added.
    outside_log = _lowest_choice_log_share(model, products, (u_max,))
    if products == 1:
        return outside_log
    product_log = _lowest_choice_log_share(model, products - 1, (u_max, 2.0 * u_max))
    return min(outside_log, product_log)


def _log_curvature_weight_bounds(model, epsilon_a_log):
    log_complement = math.log1p(-math.exp(epsilon_a_log))
    if model == "mnl":
        return epsilon_a_log, log_complement
    if model == "logistic":
        return epsilon_a_log + log_complement, -2.0 * _LOG_TWO
    if model == "gumbel":
        lower = log_complement + _log_neg_log_complement(epsilon_a_log)
        upper = epsilon_a_log + math.log(-epsilon_a_log)
        maximum = -1.0 if epsilon_a_log <= -1.0 else upper
        return min(lower, upper), maximum
    if model == "gaussian":
        quantile = float(ndtri_exp(epsilon_a_log))
        return _LOG_NORMAL_PEAK - 0.5 * quantile * quantile, _LOG_NORMAL_PEAK
    return 2.0 * _LOG_TWO + 1.5 * (epsilon_a_log + log_complement), -_LOG_TWO


def model_constants(model, products, theta_radius, beta_upper, max_feature_distance, *, beta_lower=1.0):
    """Bound the greedy shares for the zero-cost, unit-norm catalog.

    KKT gives A(q_i) = b_i + A_0(q_0) and b_i = x_i @ theta. If a
    focal product has A(q_i) <= a, then A_0(q_0) <= a + W_theta
    and every other A(q_j) <= a + W_theta max||x_j - x_i||. The
    corresponding inverse derivatives bound total probability from above.
    The outside share is bounded by applying b_i <= W_theta to all products.
    """
    if model != "mnl" and model not in _CURVATURE_MINIMA:
        raise ValueError(f"Unknown model {model!r}")
    if (products < 1 or theta_radius <= 0.0 or not 0.0 < beta_lower <= beta_upper
            or max_feature_distance < 0.0):
        raise ValueError("Invalid catalog or parameter bounds")

    utility_difference = theta_radius * max_feature_distance

    def product_mass_upper_bound(a):
        focal = math.exp(_product_log_share(model, a))
        outside = math.exp(_outside_log_share(model, a + theta_radius))
        others = math.exp(_product_log_share(model, a + utility_difference))
        return focal + outside + (products - 1) * others

    def outside_mass_upper_bound(a):
        outside = math.exp(_outside_log_share(model, a))
        each_product = math.exp(_product_log_share(model, a + theta_radius))
        return outside + products * each_product

    # Move each threshold a full derivative unit below its root. This
    # leaves strict slack in the certificate despite numerical root error.
    product_a = _increasing_root(lambda a: product_mass_upper_bound(a) - 1.0) - 1.0
    outside_a = _increasing_root(lambda a: outside_mass_upper_bound(a) - 1.0) - 1.0
    product_mass = product_mass_upper_bound(product_a)
    outside_mass = outside_mass_upper_bound(outside_a)
    if max(product_mass, outside_mass) >= 1.0 - 1e-10:
        raise RuntimeError("The greedy-share margin lacks numerical slack")

    product_margin_log = _product_log_share(model, product_a)
    outside_margin_log = _outside_log_share(model, outside_a)
    epsilon_log = min(product_margin_log, outside_margin_log, -3.0 * _LOG_TWO)
    epsilon_g = math.exp(epsilon_log)
    if model == "mnl":
        m2_g = 1.0 / (1.0 - epsilon_g)
    else:
        m2_g = _CURVATURE_MINIMA[model]
    alpha_log = epsilon_log + math.log(2.0 * m2_g / beta_upper)
    alpha_g = math.exp(alpha_log)
    m1_g = _max_abs_perturbation_slope(model, epsilon_log)
    p_g = (theta_radius + 2.0 * m1_g) / beta_lower
    p_max = p_g + alpha_g
    u_max = theta_radius + beta_upper * p_max

    epsilon_a_log = _epsilon_a_log(model, products, u_max)
    v_min_log, v_max_log = _log_curvature_weight_bounds(model, epsilon_a_log)
    mu_upper_bound = 1.0 / (2.0 * (products + 1))
    mu_eq17_log = 2.0 * (v_min_log - v_max_log) + math.log(mu_upper_bound)
    mu_eq17 = math.exp(mu_eq17_log)
    return PricingConstants(
        epsilon_g=epsilon_g,
        epsilon_log=epsilon_log,
        m2_g=m2_g,
        alpha_g=alpha_g,
        alpha_log=alpha_log,
        product_margin_log=product_margin_log,
        outside_margin_log=outside_margin_log,
        product_mass_upper_bound=product_mass,
        outside_mass_upper_bound=outside_mass,
        max_utility_difference=utility_difference,
        m1_g=m1_g,
        p_g=p_g,
        p_max=p_max,
        u_max=u_max,
        epsilon_a_log=epsilon_a_log,
        v_min_log=v_min_log,
        v_max_log=v_max_log,
        mu_eq17=mu_eq17,
        mu_eq17_log=mu_eq17_log,
        mu_upper_bound=mu_upper_bound,
        mu=max(mu_eq17, 0.1),
    )
