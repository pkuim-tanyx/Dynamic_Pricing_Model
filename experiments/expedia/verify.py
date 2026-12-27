"""Run numerical cross-checks for Expedia calibration and online pricing."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import brentq, differential_evolution, minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from .data import DEFAULT_SOURCE, build_market, preprocess, read_data
from .demand import basis_verification, choice, generate_bases, make_model, prices, vprime, vsecond
from .simulate import DIAGNOSTICS, Market, Settings, _project_if_needed, json_write, load_market, metric_initial
from .simulate import sample_catalog, simulate_block, trajectory


def _reference_choice(utility, model):
    """Scalar Brent roots for the simplex and for each inverse marginal."""
    utility = np.asarray(utility, dtype=float)
    cap = vprime(1.0, model)
    lower = vprime(1e-40, model)

    def probabilities(multiplier):
        result = []
        for value in utility + multiplier:
            if value <= lower:
                result.append(0.0)
            elif value >= cap:
                result.append(1.0)
            else:
                result.append(brentq(lambda q: vprime(q, model) - value, 1e-40, 1.0, xtol=1e-15))
        return np.asarray(result)

    uniform = vprime(1.0 / utility.size, model)
    lo, hi = uniform - utility.max() - 1, uniform - utility.min() + 1
    multiplier = brentq(lambda multiplier: probabilities(multiplier).sum() - 1, lo, hi, xtol=1e-14)
    return probabilities(multiplier)


def verify_probabilities(bases, rng):
    weights = np.r_[1.0, np.zeros(4)]
    entropy = make_model(bases, weights)
    softmax_error = 0.0
    for utility in (rng.normal(size=k) for k in (2, 5, 15, 30, 39)):
        utility[0] = 0.0
        softmax_error = max(softmax_error, np.max(abs(choice(utility, entropy) - softmax(utility))))

    normalization, inverse_error, jacobian_error = (0.0, 0.0, 0.0)
    for mixture in [*np.eye(5), rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))]:
        model = make_model(bases, mixture)
        utility = np.r_[0.0, rng.normal(scale=1.2, size=10)]
        probabilities = choice(utility, model)
        normalization = max(normalization, abs(probabilities.sum() - 1.0))
        inverse_error = max(inverse_error, np.max(abs(probabilities - _reference_choice(utility, model))))
        w = np.array([1 / vsecond(q, model) for q in probabilities])
        jacobian = np.diag(w) - np.outer(w, w) / w.sum()
        steps = np.eye(len(utility)) * 1e-5
        finite_difference = np.column_stack([
            (choice(utility + step, model) - choice(utility - step, model)) / 2e-5 for step in steps
        ])
        jacobian_error = max(jacobian_error, np.max(abs(jacobian - finite_difference)))

    assert softmax_error < 1e-13 and normalization < 1e-10 and inverse_error < 1e-10
    assert jacobian_error < 1e-7
    return {'maximum_entropy_softmax_error': softmax_error, 'maximum_probability_sum_error': normalization,
            'maximum_independent_brent_choice_error': inverse_error,
            'maximum_finite_difference_choice_jacobian_error': jacobian_error}


def _revenue(prices_in, value, beta, model):
    return float(prices_in @ choice(np.r_[0.0, value - beta * prices_in], model)[1:])


def verify_pricing(bases, rng):
    max_gap = max_abs_reported = max_residual = 0.0
    certified_cases = upper_cases = lower_cases = global_checks = 0
    cases = [(rng.normal(scale=1.6, size=k), rng.uniform(0.4, 10.0), lo, hi,
              rng.dirichlet(np.ones(5)))
             for k in (1, 2, 2, 3, 5) for lo, hi in ((0.0, 1.0), (0.005, 0.995), (0.7, 1.0)) for _ in range(3)]
    cases += [
        (np.array([-1.0, 1.0]), 2.0, 0.5, 0.5, np.array([1, 0, 0, 0, 0])),
        (np.array([-1.0, 1.0]), 0.5, 0.0, 1.0, np.array([1, 0, 0, 0, 0])),
        (np.array([-1.0, 1.0]), 1.0, 0.0, 1.0, np.array([0, 0, 0, 1, 0])),
    ]
    for index, (value, beta, lo, hi, mixture) in enumerate(cases):
        model = make_model(bases, mixture)
        price_vector, oracle_revenue, residual, certified = prices(value, beta, lo, hi, model)
        assert np.min(price_vector) >= lo - 1e-12 and np.max(price_vector) <= hi + 1e-12
        max_residual = max(max_residual, residual)
        directly_scored = _revenue(price_vector, value, beta, model)
        max_abs_reported = max(max_abs_reported, abs(oracle_revenue - directly_scored))
        certified_cases += certified
        upper_cases += bool(np.any(np.isclose(price_vector, hi, atol=1e-10, rtol=0)))
        lower_cases += bool(np.any(np.isclose(price_vector, lo, atol=1e-10, rtol=0)))
        if lo == hi:
            continue
        bounds = [(lo, hi)] * value.size

        def objective(p):
            return -_revenue(p, value, beta, model)

        benchmark = -np.inf
        for start in (np.full(value.size, lo), np.full(value.size, hi), rng.uniform(lo, hi, size=value.size)):
            result = minimize(objective, start, bounds=bounds, method='L-BFGS-B', options={'ftol': 1e-14})
            assert np.isfinite(result.fun)
            benchmark = max(benchmark, -result.fun)
        if value.size == 2:
            ext = differential_evolution(objective, bounds, seed=911 + index, tol=1e-10, polish=True)
            grid = np.linspace(lo, hi, 41)
            coarse = max(-objective(np.array([p1, p2])) for p1 in grid for p2 in grid)
            benchmark = max(benchmark, -ext.fun, coarse)
            global_checks += 1
        max_gap = max(max_gap, benchmark - directly_scored)

    assert upper_cases > 0 and lower_cases > 0 and certified_cases > 0
    assert max_residual <= 2e-8 and max_abs_reported < 1e-10 and max_gap < 1e-8
    return {'cases': len(cases), 'cases_with_two_dimensional_grid_and_global_comparison': global_checks,
            'cases_with_certificate': certified_cases, 'cases_touching_lower_price': lower_cases,
            'cases_touching_upper_price': upper_cases, 'maximum_kkt_residual': max_residual,
            'maximum_returned_vs_direct_oracle_revenue_error': max_abs_reported,
            'maximum_independent_benchmark_advantage': max_gap}


def _reference_projection(hessian, point, radius, beta_lo, beta_hi):
    start = point.copy()
    start[:-1] *= min(1.0, radius / max(1e-12, np.linalg.norm(start[:-1])))
    start[-1] = np.clip(start[-1], beta_lo, beta_hi)

    def objective(x):
        error = x - point
        return 0.5 * error @ hessian @ error

    return minimize(
        objective, start, jac=lambda x: hessian @ (x - point), method='SLSQP',
        bounds=[(None, None)] * (point.size - 1) + [(beta_lo, beta_hi)],
        constraints=[{'type': 'ineq', 'fun': lambda x: radius ** 2 - x[:-1] @ x[:-1],
                      'jac': lambda x: np.r_[-2 * x[:-1], 0.0]}],
        options={'ftol': 1e-12, 'maxiter': 500},
    )


def verify_projection(rng):
    radius, beta_lo, beta_hi = 1.0, 0.5, 3.0
    cases = [(np.eye(4), np.array([2.0, 0.0, 0.0, beta])) for beta in (-1.0, 4.0)]
    for _ in range(30):
        factor = rng.normal(size=(4, 4))
        hessian = 0.5 * np.eye(4) + factor.T @ factor
        point = rng.normal(scale=1.7, size=4)
        point[-1] += 1.7
        cases.append((hessian, point))
    max_position = max_objective = max_kkt = 0.0
    both_caps = 0
    for hessian, point in cases:
        projected, kkt, _ = _project_if_needed(hessian, point, radius, beta_lo, beta_hi)
        reference = _reference_projection(hessian, point, radius, beta_lo, beta_hi)
        assert np.all(np.isfinite(reference.x))
        assert np.linalg.norm(reference.x[:-1]) <= radius + 1e-7
        assert np.linalg.norm(projected[:-1]) <= radius + 1e-10 and beta_lo <= projected[-1] <= beta_hi
        error = projected - point
        max_objective = max(max_objective, abs(reference.fun - 0.5 * error @ hessian @ error))
        max_position = max(max_position, np.linalg.norm(reference.x - projected, ord=np.inf))
        max_kkt = max(max_kkt, kkt)
        both_caps += (abs(np.linalg.norm(projected[:-1]) - radius) < 1e-10
                      and projected[-1] in (beta_lo, beta_hi))
    assert both_caps >= 2 and max_position < 3e-6 and max_objective < 1e-6 and max_kkt < 1e-8
    return {'cases': len(cases), 'simultaneous_theta_and_beta_bound_cases': int(both_caps),
            'maximum_position_difference': max_position, 'maximum_objective_difference': max_objective,
            'maximum_projection_kkt_error': max_kkt}


def _mock_market(bases):
    hotels = np.array([[0.1], [0.5], [0.8], [1.0], [0.2]])
    consumers = np.array([[0.15], [0.75], [1.0]])
    theta = np.array([-1.5, 0.8, 1.4])
    return Market(hotels, consumers, np.array([0.6, 0.27, 0.13]),
                  (theta[0] + hotels[:, 0] * theta[1]) / np.sqrt(theta.size),
                  consumers[:, 0] * theta[2] / np.sqrt(theta.size),
                  3, 3.8, theta, make_model(bases, np.array([0.0, 0.4, 0.6, 0.0, 0.0])),
                  795.0, 'synthetic-cross-check-market')


def verify_repeated_customer(market, rng):
    settings = Settings(0.3, 1.3, 0.025)
    rounds = 12
    d, k = market.theta.size, market.k
    eta = np.r_[np.zeros(d), 1.0]
    hessian = settings.lambda0 * np.eye(d + 1)
    stats, seen = metric_initial(), np.zeros(market.probabilities.size, dtype=bool)
    customers = np.zeros(rounds, dtype=np.int64)
    candidates = sample_catalog(rng.integers(np.arange(len(market.hotels) - k + 1, len(market.hotels) + 1),
                                             size=(rounds, k)), len(market.hotels))
    signs = rng.choice(np.array([-1, 1]), size=(rounds, k))
    uniforms = rng.random(rounds)
    eta_cmp, regret = simulate_block(
        0, market.hotels, market.consumers, market.hotel_base, market.consumer_base,
        customers, candidates, signs, uniforms, market.beta, market.model,
        eta.copy(), hessian.copy(), 0.0, stats, seen, *market.bounds, settings.mu, settings.delta0,
    )
    expected_regret, outside = 0.0, 0
    for index, (assortment, shock, uniform) in enumerate(zip(candidates, signs, uniforms), start=1):
        p = (np.column_stack([np.ones(k), market.hotels[assortment], np.repeat(market.consumers[:1], k, axis=0)])
             / np.sqrt(d))
        delta = min(settings.delta0 * index ** -0.25, 0.5)
        center, _, _, _ = prices(p @ eta[:-1], eta[-1], delta, 1.0 - delta, market.model)
        posted = center + delta * shock
        _, r_oracle, _, _ = prices(p @ market.theta, market.beta, 0.0, 1.0, market.model)
        q_truth = _reference_choice(np.r_[0.0, p @ market.theta - market.beta * posted], market.model)
        expected_regret += r_oracle - posted @ q_truth[1:]
        design = np.vstack([np.zeros(d + 1), np.column_stack([p, -posted])])
        q = _reference_choice(design @ eta, market.model)
        observed = min(k, int(np.searchsorted(q_truth.cumsum(), uniform, side='right')))
        outside += observed == 0
        w = np.array([1 / vsecond(qj, market.model) for qj in q])
        hessian += design.T @ (np.diag(w) - np.outer(w, w) / w.sum()) @ design
        gradient = design.T @ (q - np.eye(k + 1)[observed])
        update = eta - np.linalg.solve(hessian, gradient) / settings.mu
        eta = _reference_projection(hessian, update, *market.bounds).x
    assert len(set(map(tuple, np.sort(candidates, axis=1)))) > 1
    assert stats[0] == rounds and stats[1] == outside and seen.sum() == 1
    assert max(abs(regret - expected_regret), np.max(abs(eta - eta_cmp))) < 2e-6
    comparator_price, direct, _, _ = prices(market.hotel_base[:k], market.beta, 0.0, 1.0, market.model)
    self_regret = direct - _revenue(comparator_price, market.hotel_base[:k], market.beta, market.model)
    assert abs(self_regret) < 1e-10
    return {'same_type_rounds': rounds, 'distinct_customer_types': int(seen.sum()),
            'offline_independent_updates': rounds, 'outside_choices': outside,
            'assortment_distinct_sets_in_block': len(set(map(tuple, np.sort(candidates, axis=1)))),
            'independent_block_regret_difference': abs(regret - expected_regret),
            'independent_final_estimate_maximum_difference': np.max(abs(eta - eta_cmp)),
            'self_oracle_revenue_difference': self_regret}


def verify_sampling_and_resume(market, rng, output_dir):
    rounds, population, k = 100_000, 11, 4
    target = market.probabilities
    empirical = np.bincount(rng.choice(len(target), size=rounds, p=target), minlength=len(target)) / rounds
    max_customer_error = np.max(abs(target - empirical))
    assert max_customer_error < 0.007
    draws = rng.integers(np.arange(population - k + 1, population + 1), size=(rounds, k))
    chosen = sample_catalog(draws, population)
    chosen_sorted = np.sort(chosen, axis=1)
    assert np.all((chosen >= 0) & (chosen < population)) and np.all(np.diff(chosen_sorted, axis=1) > 0)
    max_inclusion_error = np.max(abs(np.bincount(chosen.ravel(), minlength=population) / rounds - k / population))
    pair_01 = np.mean(np.any(chosen == 0, axis=1) & np.any(chosen == 1, axis=1))
    assert max_inclusion_error < 0.007 and abs(pair_01 - k * (k - 1) / (population * (population - 1))) < 0.007

    settings = Settings(0.3, 1.3, 0.03)
    with TemporaryDirectory(dir=output_dir, prefix='resume-check-') as temporary:
        continuous, resumed = Path(temporary) / 'continuous', Path(temporary) / 'resumed'
        continuous.mkdir()
        resumed.mkdir()
        trajectory(market, settings, 9500, 257, continuous)
        trajectory(market, settings, 9500, 173, resumed)
        trajectory(market, settings, 9500, 257, resumed)
        continuous_state = json.loads((continuous / '9500.json').read_text())
        resumed_state = json.loads((resumed / '9500.json').read_text())
        for field in ('horizon', 'regret', 'eta', 'H', 'stats', 'seen_types', 'rng_states'):
            assert continuous_state[field] == resumed_state[field], f'Resume mismatch for {field}'
        checks = dict(zip(DIAGNOSTICS, continuous_state['stats'], strict=True))
    return {'draws': rounds, 'max_consumer_frequency_error': max_customer_error,
            'max_hotel_inclusion_probability_error': max_inclusion_error,
            'pair_inclusion_probability_error': abs(pair_01 - k * (k - 1) / (population * (population - 1))),
            'resume_split_at': 173, 'resume_verified_periods': int(checks['observations']),
            'resume_four_rng_streams_and_learning_state_bit_exact': True}


def verify_source(source_dir):
    train, test, audit = read_data(source_dir)
    full = preprocess(train)
    data, unlabeled = full.transform(train), full.transform(test)
    outside = data.offsets[:-1]
    hotel_choices = np.ones(len(data.design), dtype=bool)
    hotel_choices[outside] = False
    assert unlabeled.chosen is None and not audit['comparison']['shared_search_keys']
    assert np.all(data.design[outside] == 0) and np.all(data.chosen >= 0)
    assert np.all(data.chosen < np.diff(data.offsets))
    predicted_usd = -data.design[hotel_choices, -1] * full.pmax
    np.testing.assert_allclose(predicted_usd, train.rows.price_usd.to_numpy(), rtol=0, atol=1e-12)
    assert np.max(-data.design[:, -1]) == 1.0
    assert np.max(np.linalg.norm(data.design[:, :-1], axis=1)) <= 1.0 + 1e-12
    folds = train.make_folds()
    fold_sizes = np.bincount(folds)
    assert fold_sizes.size == 5 and fold_sizes.max() - fold_sizes.min() <= 1
    catalog = build_market(train, full, np.ones(full.d))
    assert catalog.consumer_table['count'].sum() == train.n_searches
    assert len(catalog.hotel_ids) == train.rows.prop_id.nunique()
    assert abs(catalog.consumer_probabilities.sum() - 1.0) < 1e-12
    assert catalog.K <= len(catalog.hotel_ids)
    return {'training_searches': train.n_searches, 'unlabeled_searches': test.n_searches,
            'price_max_usd': full.pmax, 'maximum_usd_roundtrip_error': np.max(abs(predicted_usd - train.rows.price_usd)),
            'design_rank': full.design_rank, 'd': full.d, 'fold_sizes': fold_sizes.tolist(),
            'hotels': len(catalog.hotel_ids), 'types': len(catalog.consumer_probabilities), 'K': catalog.K}


def verify(source_dir, directory, market_dir=None):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(62441)
    with threadpool_limits(limits=1, user_api='blas'):
        bases = np.load(market_dir / 'bases.npy', allow_pickle=False) if market_dir else generate_bases()
        checks = basis_verification(bases)
        assert all(abs(row['negative_integral'] - 0.25) < 1e-10 for row in checks)
        assert all(abs(row['value_at_zero']) < 1e-10 and abs(row['value_at_one']) < 1e-10 for row in checks)
        assert all(max(row['maximum_node_errors_orders_0_to_3']) < 1e-9 for row in checks)
        assert all(np.min(row['spline_component_segment_minima']) >= -1e-10 for row in checks)
        market = _mock_market(bases)
        summary = {'verification_seed': 62441, 'basis_checks': checks,
                   'probability': verify_probabilities(bases, rng), 'pricing': verify_pricing(bases, rng),
                   'projection': verify_projection(rng), 'repeated_consumer': verify_repeated_customer(market, rng),
                   'sampling_and_resume': verify_sampling_and_resume(market, rng, directory),
                   'csv_sources': verify_source(source_dir)}
        if market_dir:
            calibrated = load_market(market_dir)
            hotels = rng.integers(len(calibrated.hotels), size=100)
            consumers = rng.integers(len(calibrated.consumers), size=100)
            design = np.column_stack([np.ones(100), calibrated.hotels[hotels], calibrated.consumers[consumers]])
            direct_utility = design @ calibrated.theta / np.sqrt(calibrated.theta.size)
            precomputed_utility = calibrated.hotel_base[hotels] + calibrated.consumer_base[consumers]
            utility_error = np.max(np.abs(direct_utility - precomputed_utility))
            assert utility_error < 1e-12
            summary['loaded_calibration'] = {'market_sha256': calibrated.artifact_id, 'beta': calibrated.beta,
                                             'price_max_usd': calibrated.pmax, 'K': calibrated.k,
                                             'maximum_direct_vs_precomputed_utility_error': utility_error}
            sample_size, sample_seed = 100_000, 62442
            probabilities = calibrated.probabilities
            sample = np.random.default_rng(sample_seed).choice(len(probabilities), size=sample_size,
                                                               p=probabilities)
            counts = np.bincount(sample, minlength=len(probabilities))
            top_types = np.argsort(-probabilities, kind='stable')[:10]
            expected = probabilities[top_types]
            sampled = counts[top_types] / sample_size
            se = np.sqrt(expected * (1.0 - expected) / sample_size)
            error = abs(sampled - expected)
            assert np.all(error <= 6.0 * se)
            scaled_error = np.divide(error, se, out=np.zeros_like(error), where=se > 0)
            summary['frozen_consumer_sampling'] = {
                'draws': sample_size, 'seed': sample_seed,
                'most_frequent_type_indices': top_types.tolist(),
                'target_probabilities': expected.tolist(), 'sampled_frequencies': sampled.tolist(),
                'max_marginal_standard_error_units': np.max(scaled_error),
            }
    path = directory / 'verification.json'
    json_write(path, summary)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--market-dir', type=Path)
    args = parser.parse_args()
    print(verify(args.source, args.output, args.market_dir))


if __name__ == '__main__':
    main()
