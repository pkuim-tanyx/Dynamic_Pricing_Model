"""Shared spline PUM, its Fenchel–Young derivatives, and joint box pricing."""

import math

import numpy as np
from numba import njit
from numpy.polynomial import Polynomial
from scipy.interpolate import BSpline, PPoly


INTERVALS = 6
BASIS_SEED = 170658
ENTROPY_WEIGHTS = np.array([1.0, 0.1, 0.1, 0.1, 0.1])
KNOTS = np.r_[np.zeros(4), np.arange(1, INTERVALS) / INTERVALS, np.ones(4)]
_GRID_STEP = 1.0 / 256.0
_ROOT_TOL = 3e-13


def _polynomial_minimum(poly, width):
    points = [0.0, width]
    points.extend(float(p.real) for p in poly.deriv().roots() if abs(p.imag) < 1e-12 and 0 < p.real < width)
    return float(min(poly(p) for p in points))


def _curvature_bounds(coefficients):
    """Evaluate the exact one-sided polynomial minima, including stationary points."""
    bounds = []
    width = 1.0 / INTERVALS
    for segment, coefficients_at_segment in enumerate(coefficients):
        coordinate = Polynomial([segment * width, 1.0])
        second = Polynomial(coefficients_at_segment).deriv(2)
        third = second.deriv()
        bounds.append([
            _polynomial_minimum(second, width),
            _polynomial_minimum(2 * second + coordinate * third, width),
            _polynomial_minimum(2 * second - (1.0 - coordinate) * third, width),
        ])
    return np.asarray(bounds)


def _normalized_spline(controls):
    derivative = BSpline(KNOTS, controls, 3)
    primitive = derivative.antiderivative()
    polynomial = PPoly.from_spline(primitive)
    coefficients = polynomial.c[:, np.diff(polynomial.x) > 0][::-1].T.copy()
    endpoint_difference = float(primitive(1.0) - primitive(0.0))
    coefficients[:, 0] -= float(primitive(0.0)) + np.arange(INTERVALS) / INTERVALS * endpoint_difference
    coefficients[:, 1] -= endpoint_difference
    width = 1.0 / INTERVALS
    powers = np.arange(1, coefficients.shape[1] + 1)
    integral = np.sum(coefficients * (width ** powers / powers))
    return coefficients * (-0.25 / integral)


def generate_bases():
    """Rebuild the four spline shapes when historical coefficients are unavailable.

    Generate 256 controls from positive derivative coefficients, contract each
    toward the linear derivative until its interval curvatures pass, and choose
    four by greedy maximum-minimum angle of normalized function-value vectors,
    with the entropy shape as the fixed first member.
    """
    rng = np.random.default_rng(BASIS_SEED)
    linear_derivative = (KNOTS[1:-3] + KNOTS[2:-2] + KNOTS[3:-1]) / 3
    spacing = np.diff(linear_derivative)
    grid = np.arange(1, 240) / 240
    cell = np.minimum((grid * INTERVALS).astype(int), INTERVALS - 1)
    local = grid - cell / INTERVALS
    candidates = []
    features = []
    for _ in range(256):
        # Adjacent derivative coefficients share some variation; using positive
        # coefficients grants positive H'' before checking the two pricing signs.
        noise = rng.normal(size=spacing.size + 2)
        derivative_controls = np.exp(0.6 * (noise[:-2] + noise[1:-1] + noise[2:]))
        controls = np.r_[0.0, np.cumsum(spacing * derivative_controls)]
        controls /= controls[-1]
        for _ in range(24):
            coefficients = _normalized_spline(controls)
            if np.min(_curvature_bounds(coefficients)) >= -1e-12:
                break
            controls = (controls + linear_derivative) * 0.5
        else:
            raise RuntimeError("Failed to construct a pricing-concave spline basis")
        mixed = 0.9 * coefficients
        candidates.append(mixed)
        shape = 0.1 * grid * np.log(grid) + np.sum(mixed[cell] * local[:, None] ** np.arange(5), axis=1)
        features.append(shape / np.linalg.norm(shape))

    features = np.asarray(features)
    entropy_shape = grid * np.log(grid)
    max_similarity = features @ (entropy_shape / np.linalg.norm(entropy_shape))
    chosen = []
    for _ in range(4):
        pick = int(np.argmin(max_similarity))
        chosen.append(pick)
        max_similarity = np.maximum(max_similarity, features @ features[pick])
        max_similarity[chosen] = np.inf
    return np.stack([np.zeros_like(candidates[0]), *(candidates[pick] for pick in chosen)])


def basis_verification(bases):
    """Return segment bounds, continuity and normalization for archival checks."""
    result = []
    width = 1.0 / INTERVALS
    power = np.arange(1, 6)
    for basis, coefficients in enumerate(np.asarray(bases)):
        polys = [Polynomial(row) for row in coefficients]
        discontinuities = [
            float(max(abs(left.deriv(order)(width) - right.deriv(order)(0.0))
                      for left, right in zip(polys[:-1], polys[1:])))
            for order in range(4)
        ]
        result.append({
            "basis": basis,
            "entropy_weight": float(ENTROPY_WEIGHTS[basis]),
            "spline_component_segment_minima": _curvature_bounds(coefficients).tolist(),
            "segment_minimum_order": ["H''", "2H''+zH'''", "2H''-(1-z)H'''"],
            "maximum_node_errors_orders_0_to_3": discontinuities,
            "value_at_zero": float(polys[0](0.0)),
            "value_at_one": float(polys[-1](width)),
            "negative_integral": float(ENTROPY_WEIGHTS[basis] / 4 - np.sum(coefficients * width ** power / power)),
        })
    return result


def _numpy_poly_d1_d2(q, coefficients):
    cell = np.minimum((q * INTERVALS).astype(int), INTERVALS - 1)
    x = q - cell / INTERVALS
    _, b, c, d, e = coefficients[cell].T
    d1 = b + x * (2.0 * c + x * (3.0 * d + x * 4.0 * e))
    d2 = 2.0 * c + x * (6.0 * d + x * 12.0 * e)
    d3 = 6.0 * d + x * 24.0 * e
    return d1, d2, d3


def _inverse_table(coefficients, entropy, markup):
    lower_grid = float(coefficients[0, 1] + entropy * (-35.0 + 1.0 + markup))
    d1, d2, _ = _numpy_poly_d1_d2(np.ones(1), coefficients)
    upper_grid = float(d1[0] + entropy + markup * (entropy + d2[0]))
    size = int(np.ceil((upper_grid - lower_grid) / _GRID_STEP)) + 1
    grid = lower_grid + _GRID_STEP * np.arange(size)
    lower, upper = np.full(size, -40.0), np.zeros(size)
    for _ in range(49):
        logarithm = (lower + upper) / 2.0
        q = np.exp(logarithm)
        d1, d2, _ = _numpy_poly_d1_d2(q, coefficients)
        y = entropy * (1.0 + logarithm + markup) + d1 + markup * q * d2
        lower = np.where(y < grid, logarithm, lower)
        upper = np.where(y < grid, upper, logarithm)
    logarithm = (lower + upper) / 2.0
    q = np.exp(logarithm)
    _, d2, d3 = _numpy_poly_d1_d2(q, coefficients)
    slope = _GRID_STEP / (entropy + q * d2 + markup * (q * d2 + q * q * d3))
    # Cubic Hermite coefficients for log(q) as a function of the dual link.
    difference = np.diff(logarithm)
    table = np.stack((logarithm[:-1], slope[:-1], 3 * difference - 2 * slope[:-1] - slope[1:],
                      -2 * difference + slope[:-1] + slope[1:]), axis=1)
    return table, lower_grid, upper_grid


def make_model(bases, omega):
    """Freeze a mixture and the inverse seeds shared by all pricing/choice calls."""
    weights = np.asarray(omega, dtype=float)
    if weights.shape != (5,) or not np.all(np.isfinite(weights)) or np.any(weights < -1e-12):
        raise ValueError("Perturbation weights must be five finite nonnegative numbers")
    if abs(np.sum(weights) - 1.0) > 1e-9:
        raise ValueError("Perturbation weights must sum to one")
    weights = np.maximum(weights, 0.0)
    weights /= np.sum(weights)
    coefficients = np.ascontiguousarray(np.tensordot(weights, bases, axes=1))
    entropy = float(weights @ ENTROPY_WEIGHTS)
    choice_table, choice_min, choice_max = _inverse_table(coefficients, entropy, 0)
    markup_table, markup_min, markup_max = _inverse_table(coefficients, entropy, 1)
    return coefficients, entropy, choice_table, choice_min, choice_max, markup_table, markup_min, markup_max


@njit(cache=True, inline="always")
def _poly_values(q, coefficients):
    cell = min(int(q * INTERVALS), INTERVALS - 1)
    x = q - cell / INTERVALS
    a, b, c, d, e = coefficients[cell]
    return (a + x * (b + x * (c + x * (d + x * e))),
            b + x * (2.0 * c + x * (3.0 * d + 4.0 * x * e)),
            2.0 * c + x * (6.0 * d + 12.0 * x * e),
            6.0 * d + 24.0 * x * e)


@njit(cache=True, inline="always")
def v(q, model):
    if q == 0.0:
        return 0.0
    polynomial, _, _, _ = _poly_values(q, model[0])
    return polynomial + model[1] * q * math.log(q)


@njit(cache=True, inline="always")
def vprime(q, model):
    _, d1, _, _ = _poly_values(q, model[0])
    return d1 + model[1] * (1.0 + math.log(q))


@njit(cache=True, inline="always")
def vsecond(q, model):
    _, _, d2, _ = _poly_values(q, model[0])
    return d2 + model[1] / q


@njit(cache=True, inline="always")
def basis_prime(q, bases, base_index):
    _, d1, _, _ = _poly_values(q, bases[base_index])
    return d1 + ENTROPY_WEIGHTS[base_index] * (1.0 + math.log(q))


@njit(cache=True, inline="always")
def _inverse(link, model, markup):
    coefficients, entropy, choice_table, choice_min, choice_max, markup_table, markup_min, markup_max = model
    if markup:
        table, lower, upper = markup_table, markup_min, markup_max
    else:
        table, lower, upper = choice_table, choice_min, choice_max
    if link >= upper:
        return 1.0, 0.0
    if link <= lower:
        log_q = max(-700.0, (link - coefficients[0, 1]) / entropy - 1.0 - markup)
    else:
        index = (link - lower) / _GRID_STEP
        cell = int(index)
        x = index - cell
        a, b, c, d = table[cell]
        log_q = min(0.0, a + x * (b + x * (c + x * d)))
    # An exact log-domain correction also covers the final interpolation cell,
    # whose upper node may lie beyond the physical endpoint q=1.
    for _ in range(10):
        q = math.exp(log_q)
        _, d1, d2, d3 = _poly_values(q, coefficients)
        if markup:
            residual = entropy * (2.0 + log_q) + d1 + q * d2 - link
            log_slope = entropy + 2.0 * q * d2 + q * q * d3
        else:
            residual = entropy * (1.0 + log_q) + d1 - link
            log_slope = entropy + q * d2
        correction = residual / log_slope
        if abs(correction) <= 8e-15 or log_q == -700.0 and correction > 0.0:
            return q, q / log_slope
        log_q = max(-700.0, min(0.0, log_q - correction))
    return q, q / log_slope


@njit(cache=True)
def _fill_choice(u, model, q):
    if model[1] == 1.0:
        maximum = np.max(u)
        total = 0.0
        for i in range(u.size):
            q[i] = math.exp(u[i] - maximum)
            total += q[i]
        return (q / total, 1.0 - maximum - math.log(total))
    uniform_link = vprime(1.0 / u.size, model)
    maximum, minimum = np.max(u), np.min(u)
    lower, upper = uniform_link - maximum, uniform_link - minimum
    if maximum == minimum:
        q[:] = 1.0 / u.size
        return q, lower
    # Entropy gives a good seed, corrected to the full link of the largest share.
    total = 0.0
    seed_scale = max(0.5, model[1])
    for item in range(u.size):
        total += math.exp((u[item] - maximum) / seed_scale)
    a = min(upper, max(lower, vprime(1.0 / total, model) - maximum))
    for _ in range(72):
        total, derivative = 0.0, 0.0
        for i in range(u.size):
            share, slope = _inverse(u[i] + a, model, 0)
            q[i] = share
            total += share
            derivative += slope
        error = total - 1.0
        if abs(error) <= _ROOT_TOL:
            return q, a
        if error > 0.0:
            upper = a
        else:
            lower = a
        candidate = a - error / derivative if derivative > 0.0 else upper
        a = candidate if lower < candidate < upper else (lower + upper) / 2.0
    raise RuntimeError("Shared PUM choice probabilities did not converge")


@njit(cache=True)
def choice(u, model):
    """Evaluate choice probabilities, retaining outside option as coordinate zero."""
    q, _ = _fill_choice(u, model, np.empty_like(u))
    return q


@njit(cache=True, inline="always")
def _box_utility_residual(values, a, z, lower_markup, upper_markup, model, q, slopes, statuses, markups):
    q[0], slopes[0] = _inverse(a, model, 0)
    total = q[0]
    for i in range(values.size):
        link = values[i] + a
        free_share, free_slope = _inverse(link - z, model, 1)
        _, _, d2, _ = _poly_values(free_share, model[0])
        markup = z + model[1] + free_share * d2
        if markup < lower_markup:
            share, slope = _inverse(link - lower_markup, model, 0)
            q[i + 1], slopes[i + 1], statuses[i], markups[i] = share, slope, -1, lower_markup
        elif markup > upper_markup:
            share, slope = _inverse(link - upper_markup, model, 0)
            q[i + 1], slopes[i + 1], statuses[i], markups[i] = share, slope, 1, upper_markup
        else:
            q[i + 1], slopes[i + 1], statuses[i], markups[i] = free_share, free_slope, 0, markup
        total += q[i + 1]
    return total - 1.0


@njit(cache=True)
def _box_dual(values, a, z, lower_markup, upper_markup, model, q, slopes, statuses, markups, a_min, a_max):
    lower, upper = a_min, a_max
    a = min(upper, max(lower, a))
    for _ in range(72):
        residual = _box_utility_residual(values, a, z, lower_markup, upper_markup, model, q, slopes,
                                         statuses, markups)
        if abs(residual) <= _ROOT_TOL:
            return a
        if residual > 0:
            upper = a
        else:
            lower = a
        derivative = np.sum(slopes)
        candidate = a - residual / derivative if derivative > 0.0 else upper
        a = candidate if lower < candidate < upper else (lower + upper) / 2
    raise RuntimeError("Bounded pricing choice link did not converge")


@njit(cache=True)
def _box_score_slope(z, model, q, slopes, statuses, markups):
    outside_var = 1.0 / vsecond(q[0], model)
    _, _, _, outside_poly_d3 = _poly_values(q[0], model[0])
    score = -outside_var * z
    active_var = outside_var
    free_slope = 0.0
    outside_third_times_var_cubed = outside_poly_d3 * outside_var ** 3 - model[1] * (outside_var / q[0]) ** 2 * outside_var
    d_by_a = outside_third_times_var_cubed * z
    for i in range(markups.size):
        if statuses[i] == 0:
            score += q[i + 1]
            free_slope += slopes[i + 1]
        else:
            share = q[i + 1]
            weight = 1.0 / vsecond(share, model)
            _, _, _, poly_d3 = _poly_values(share, model[0])
            third_times_weight_cubed = poly_d3 * weight ** 3 - model[1] * (weight / share) ** 2 * weight
            active_var += weight
            score += weight * (markups[i] - z)
            d_by_a -= third_times_weight_cubed * (markups[i] - z)
    da_dz = free_slope / (active_var + free_slope)
    derivative = -(1.0 + da_dz) * active_var + da_dz * d_by_a
    return score, derivative, active_var


@njit(cache=True)
def _pricing_residual(beta, q, prices_out, lo, hi, model):
    total_weight = 1.0 / vsecond(q[0], model)
    weighted_p = 0.0
    for i in range(prices_out.size):
        w = 1.0 / vsecond(q[i + 1], model)
        total_weight += w
        weighted_p += w * prices_out[i]
    weighted_p /= total_weight
    residual = abs(np.sum(q) - 1.0)
    for i in range(prices_out.size):
        gradient = q[i + 1] * vsecond(q[i + 1], model) - beta * (prices_out[i] - weighted_p)
        if prices_out[i] == lo:
            violation = max(0.0, gradient)
        elif prices_out[i] == hi:
            violation = max(0.0, -gradient)
        else:
            violation = abs(gradient)
        residual = max(residual, violation)
    return residual


@njit(cache=True)
def prices(values, beta, lo, hi, model):
    """Jointly optimize on a common price box, with a global certificate when available.

    Write a=V'(q0), M_i=beta*p_i, w_i=1/V''(q_i), and
    z=sum_i(M_i*w_i)/sum_j(w_j). Each stationarity system is the root
    D(z)=sum_i(w_i*(M_i-z))-w0*z. For each z, recover a by enforcing
    probability normalization with free A^{-1} shares or the appropriate
    V'^{-1} share at a binding price. If beta*lo<=the entropy coefficient,
    no lower constraint is active at a root. Then, writing W=w0+sum of
    active weights and s=da/dz in [0,1), D' = -(1+s)*W+s*B. At a root
    0<=M_i-z<=q_i/w_i for upper-active options and z<= (1-q0)/w0;
    the two strict pricing-curvature inequalities imply B<2*W. Hence D
    crosses zero only downwards even at active-set changes, and the unique
    stationary point is global. When only the local check applies, the
    fourth result is False so callers can track the distinction.
    """
    out = np.full(values.size, hi)
    utilities = np.empty(values.size + 1)
    utilities[0], utilities[1:] = 0.0, values - beta * hi
    q, previous_a = _fill_choice(utilities, model, np.empty_like(utilities))
    certified = beta * lo <= model[1]
    if hi == lo:
        return out, hi * np.sum(q[1:]), abs(np.sum(q) - 1.0), True
    all_upper_residual = _pricing_residual(beta, q, out, lo, hi, model)
    if all_upper_residual <= _ROOT_TOL:
        return out, hi * np.sum(q[1:]), all_upper_residual, certified

    lower_markup, upper_markup = beta * lo, beta * hi
    uniform_link = vprime(1.0 / q.size, model)
    a_min = uniform_link - max(0.0, np.max(values) - lower_markup)
    a_max = uniform_link - min(0.0, np.min(values) - upper_markup)
    slopes = np.empty(q.size)
    statuses = np.empty(values.size, dtype=np.int64)
    markups = np.empty(values.size)
    # The all-upper weighted markup is a useful warm start for the remaining
    # cases. Both endpoints bracket a root by the definition of z.
    outside_weight = 1.0 / vsecond(q[0], model)
    hotel_weight = 0.0
    for i in range(values.size):
        hotel_weight += 1.0 / vsecond(q[i + 1], model)
    z_min, z_max = 0.0, upper_markup
    z = upper_markup * hotel_weight / (outside_weight + hotel_weight)
    for _ in range(72):
        previous_a = _box_dual(values, previous_a, z, lower_markup, upper_markup, model, q, slopes,
                               statuses, markups, a_min, a_max)
        residual, derivative, active_var = _box_score_slope(z, model, q, slopes, statuses, markups)
        if abs(residual) <= _ROOT_TOL * active_var:
            revenue = 0.0
            for i in range(values.size):
                if statuses[i] == -1:
                    out[i] = lo
                elif statuses[i] == 0:
                    out[i] = markups[i] / beta
                revenue += out[i] * q[i + 1]
            return out, revenue, _pricing_residual(beta, q, out, lo, hi, model), certified
        if residual > 0.0:
            z_min = z
        else:
            z_max = z
        candidate = z - residual / derivative if derivative < 0.0 else z_max
        z = candidate if z_min < candidate < z_max else (z_min + z_max) / 2
    raise RuntimeError("Bounded joint price stationarity did not converge")
