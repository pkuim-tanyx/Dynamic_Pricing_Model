"""Run and resume the bounded Expedia variant of Algorithm 1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..mdm.kernel import _project, _solve_factored
from .demand import choice, make_model, prices, vsecond


HORIZONS = (100, 500, 1_000, 2_000, 5_000, 6_547, 10_000, 20_000, 50_000, 100_000,
            200_000, 500_000, 1_000_000)
PILOT_SEEDS = tuple(range(21001, 21006))
FORMAL_SEEDS = tuple(range(31001, 31021))
DIAGNOSTICS = (
    "observations", "outside_choices", "center_bound_periods", "oracle_bound_periods",
    "center_bound_items", "oracle_bound_items", "posted_bound_items", "projections",
    "max_probability_error", "max_pricing_residual", "max_projection_residual",
    "min_instant_regret", "min_posted_price", "max_posted_price", "min_oracle_price",
    "max_oracle_price", "least_cholesky_diagonal", "uncertified_center_periods",
    "uncertified_oracle_periods", "oracle_revenue", "posted_revenue",
)


@dataclass(frozen=True)
class Settings:
    mu: float
    lambda0: float
    delta0: float


PILOT_SETTINGS = (Settings(0.1, 1.0, 0.01), Settings(0.2, 1.0, 0.01),
                  Settings(0.1, 1.0, 0.005))


def json_write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def metric_initial():
    summary = np.zeros(len(DIAGNOSTICS))
    summary[[11, 12, 14, 16]] = np.inf
    return summary


@njit(cache=True)
def sample_catalog(draws, population):
    """Floyd's uniform subset sampler, using one fixed-size block of draws."""
    count, k = draws.shape
    selected = np.empty((count, k), dtype=np.int32)
    for step in range(count):
        for position in range(k):
            candidate = draws[step, position]
            for earlier in range(position):
                if selected[step, earlier] == candidate:
                    candidate = population - k + position
                    break
            selected[step, position] = candidate
    return selected


@njit(cache=True)
def _project_if_needed(hessian, point, radius, beta_lo, beta_hi):
    d = point.size - 1
    if np.dot(point[:d], point[:d]) <= radius * radius and beta_lo <= point[d] <= beta_hi:
        return point, 0.0, 0.0

    projected = _project(hessian, point, radius, beta_lo, beta_hi)
    residual = projected - point
    gradient = hessian @ residual
    norm = np.linalg.norm(projected[:d])
    if norm >= radius - 1e-9:
        multiplier = max(0.0, -np.dot(gradient[:d], projected[:d]) / (norm * norm))
    else:
        multiplier = 0.0
    stationarity = gradient[:d] + multiplier * projected[:d]
    beta_gradient = gradient[d]
    if projected[d] == beta_lo:
        beta_gradient = min(0.0, beta_gradient)
    elif projected[d] == beta_hi:
        beta_gradient = max(0.0, beta_gradient)
    kkt = max(np.linalg.norm(stationarity), abs(beta_gradient)) / (1.0 + np.linalg.norm(gradient))
    infeasibility = max(0.0, norm - radius, beta_lo - projected[d], projected[d] - beta_hi)
    return projected, max(kkt, infeasibility), 1.0


@njit(cache=True, nogil=True)
def simulate_block(start, hotel_features, consumer_features, hotel_base, consumer_base,
                   consumers, assortments, signs, uniforms, beta_star, model, eta, hessian,
                   regret, stats, seen, radius, beta_lo, beta_hi, mu, delta0):
    k = assortments.shape[1]
    n_hotel_features = hotel_features.shape[1]
    n_consumer_features = consumer_features.shape[1]
    m = eta.size
    d = m - 1
    scale = 1.0 / np.sqrt(d)
    design = np.zeros((k, m))
    design[:, 0] = scale
    value = np.empty(k)
    true_value = np.empty(k)
    utility = np.zeros(k + 1)
    true_utility = np.zeros(k + 1)
    weighted = np.empty(m)
    gradient = np.empty(m)
    direction = np.empty(m)
    for row in range(consumers.size):
        step = start + row + 1
        customer = consumers[row]
        seen[customer] = True
        beta = eta[d]
        for item in range(k):
            hotel = assortments[row, item]
            for col in range(n_hotel_features):
                design[item, 1 + col] = hotel_features[hotel, col] * scale
            for col in range(n_consumer_features):
                design[item, 1 + n_hotel_features + col] = consumer_features[customer, col] * scale
            value[item] = np.dot(design[item, :d], eta[:d])
            true_value[item] = hotel_base[hotel] + consumer_base[customer]

        # The unboxed maximizer, when feasible, also maximizes on the interior box.
        delta = min(delta0 / np.sqrt(np.sqrt(step)), 0.5)
        center, _, center_error, center_certified = prices(value, beta, delta, 1.0 - delta, model)
        oracle, oracle_revenue, oracle_error, oracle_certified = prices(true_value, beta_star, 0.0, 1.0, model)
        stats[17] += not center_certified
        stats[18] += not oracle_certified
        stats[9] = max(stats[9], center_error, oracle_error)
        tolerance = 2e-8
        if (not np.isfinite(oracle_revenue) or not np.isfinite(center_error)
                or not np.isfinite(oracle_error) or stats[9] > tolerance):
            raise ValueError("Pricing solver residual exceeds tolerance at period", step, stats[9])

        center_hits = 0
        oracle_hits = 0
        for item in range(k):
            center_hits += min(center[item] - delta, 1.0 - delta - center[item]) <= 1e-8
            oracle_hits += min(oracle[item], 1.0 - oracle[item]) <= 1e-8
            price = center[item] + delta * signs[row, item]
            if (not np.isfinite(price) or price < -1e-12 or price > 1.0 + 1e-12
                    or oracle[item] < -1e-12 or oracle[item] > 1.0 + 1e-12):
                raise ValueError("Infeasible price at period", step, price, oracle[item])
            stats[6] += min(price, 1.0 - price) <= 1e-8
            stats[12] = min(stats[12], price)
            stats[13] = max(stats[13], price)
            stats[14] = min(stats[14], oracle[item])
            stats[15] = max(stats[15], oracle[item])
            design[item, d] = -price
            utility[item + 1] = value[item] - beta * price
            true_utility[item + 1] = true_value[item] - beta_star * price
        stats[2] += center_hits > 0
        stats[3] += oracle_hits > 0
        stats[4] += center_hits
        stats[5] += oracle_hits

        true_q = choice(true_utility, model)
        q = choice(utility, model)
        stats[8] = max(stats[8], abs(np.sum(true_q) - 1.0), abs(np.sum(q) - 1.0))
        if stats[8] > 1e-10 or np.min(q) <= 0.0 or np.min(true_q) <= 0.0:
            raise ValueError("Invalid probability vector at period", step)
        posted_revenue = -np.dot(design[:, d].copy(), true_q[1:])
        period_regret = oracle_revenue - posted_revenue
        stats[11] = min(stats[11], period_regret)
        if not np.isfinite(period_regret) or period_regret < -tolerance:
            raise ValueError("Oracle loses to posted prices at period", step, period_regret)
        regret += period_regret
        stats[19] += oracle_revenue
        stats[20] += posted_revenue

        observed = k
        cumulative = 0.0
        for index in range(k):
            cumulative += true_q[index]
            if uniforms[row] < cumulative:
                observed = index
                break
        stats[0] += 1.0
        stats[1] += observed == 0

        # X^T J X with J = diag(w) - w w^T / sum(w); X0 is zero.
        weight_sum = 1.0 / vsecond(q[0], model)
        weighted[:] = 0.0
        gradient[:] = 0.0
        for item in range(k):
            weight = 1.0 / vsecond(q[item + 1], model)
            weight_sum += weight
            residual = q[item + 1] - (observed == item + 1)
            for col in range(m):
                wx = weight * design[item, col]
                weighted[col] += wx
                gradient[col] += residual * design[item, col]
                for other in range(col + 1):
                    hessian[col, other] += wx * design[item, other]
        for col in range(m):
            mean = weighted[col] / weight_sum
            for other in range(col + 1):
                hessian[col, other] -= mean * weighted[other]
                hessian[other, col] = hessian[col, other]

        factor = np.linalg.cholesky(hessian)
        for col in range(m):
            stats[16] = min(stats[16], factor[col, col])
        _solve_factored(factor, gradient, direction)
        point = eta - direction / mu
        eta, project_error, projected = _project_if_needed(hessian, point, radius, beta_lo, beta_hi)
        stats[7] += projected
        stats[10] = max(stats[10], project_error)
        if not np.isfinite(project_error) or project_error > 1e-8 or not np.all(np.isfinite(eta)):
            raise ValueError("Invalid projected Newton update at period", step, project_error)
    return eta, regret


@dataclass
class Market:
    hotels: np.ndarray
    consumers: np.ndarray
    probabilities: np.ndarray
    hotel_base: np.ndarray
    consumer_base: np.ndarray
    k: int
    beta: float
    theta: np.ndarray
    model: tuple
    pmax: float
    artifact_id: str

    @property
    def bounds(self):
        radius, lower, upper = 5.0, 1.0, 3.0
        while np.linalg.norm(self.theta) >= radius:
            radius *= 2.0
        while self.beta <= lower:
            lower *= 0.5
        while self.beta >= upper:
            upper *= 2.0
        return radius, lower, upper


def load_market(directory):
    archive = directory / "market.npz"
    fitted = directory / "calibration.json"
    splines = directory / "bases.npy"
    metadata = json.loads(fitted.read_text(encoding="utf-8"))
    theta = np.asarray(metadata["theta"], dtype=np.float64)
    beta = float(metadata["beta"])
    model = make_model(np.load(splines, allow_pickle=False), np.asarray(metadata["omega"], dtype=np.float64))
    with np.load(archive, allow_pickle=False) as data:
        hotels = np.ascontiguousarray(data["hotel_features"], dtype=np.float64)
        consumers = np.ascontiguousarray(data["consumer_features"], dtype=np.float64)
        probabilities = np.asarray(data["consumer_probabilities"], dtype=np.float64)
        hotel_base = np.asarray(data["hotel_base_utilities"], dtype=np.float64)
        k = int(data["K"].item())
    assert beta > 0.0 and theta.size == 1 + hotels.shape[1] + consumers.shape[1]
    assert 1 <= k <= hotels.shape[0] and abs(probabilities.sum() - 1.0) <= 1e-12
    assert probabilities.shape == (consumers.shape[0],) and np.min(probabilities) > 0.0
    assert np.all((hotels >= 0.0) & (hotels <= 1.0)) and np.all((consumers >= 0.0) & (consumers <= 1.0))
    scale = 1.0 / np.sqrt(theta.size)
    np.testing.assert_allclose(hotel_base, scale * (theta[0] + hotels @ theta[1:1 + hotels.shape[1]]),
                               atol=1e-12, rtol=1e-12)
    consumer_base = scale * (consumers @ theta[1 + hotels.shape[1]:])
    digest = sha256()
    for path in (archive, fitted, splines):
        digest.update(path.read_bytes())
    return Market(hotels, consumers, probabilities, hotel_base, consumer_base, k, beta, theta, model,
                  float(metadata["pmax"]), digest.hexdigest())


def trajectory(market, settings, seed, end, directory):
    checkpoint = directory / f"{seed}.json"
    identity = {"market_sha256": market.artifact_id, "settings": asdict(settings), "seed": seed,
                "bounds": list(market.bounds)}
    rngs = [np.random.default_rng(sequence) for sequence in np.random.SeedSequence(seed).spawn(4)]
    start, regret = 0, 0.0
    estimates = np.zeros(market.theta.size + 1)
    estimates[-1] = 1.0
    hessian = settings.lambda0 * np.eye(estimates.size)
    stats = metric_initial()
    seen = np.zeros(market.probabilities.size, dtype=np.bool_)
    rows = []
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["identity"] != identity:
            raise ValueError(f"Checkpoint does not match the market or parameters at {checkpoint}")
        start, regret = state["horizon"], state["regret"]
        estimates = np.array(state["eta"])
        hessian = np.array(state["H"])
        stats = np.array(state["stats"])
        seen[state["seen_types"]] = True
        rows = state["rows"]
        for rng, bit_state in zip(rngs, state["rng_states"], strict=True):
            rng.bit_generator.state = bit_state

    high = np.arange(market.hotels.shape[0] - market.k + 1, market.hotels.shape[0] + 1)
    checkpoints = sorted(set((*HORIZONS, end)))
    for horizon in checkpoints:
        if not start < horizon <= end:
            continue
        before = perf_counter()
        size = horizon - start
        customers = rngs[0].choice(seen.size, size=size, p=market.probabilities)
        draws = rngs[1].integers(high, size=(size, market.k))
        assortments = sample_catalog(draws, market.hotels.shape[0])
        signs = 2 * rngs[2].integers(2, size=(size, market.k), dtype=np.int64) - 1
        uniforms = rngs[3].random(size)
        estimates, regret = simulate_block(
            start, market.hotels, market.consumers, market.hotel_base, market.consumer_base,
            customers, assortments, signs, uniforms, market.beta, market.model, estimates, hessian,
            regret, stats, seen, *market.bounds, settings.mu, settings.delta0,
        )
        minimum_eigenvalue = np.linalg.eigvalsh(hessian)[0]
        if minimum_eigenvalue < settings.lambda0 - 1e-8 or stats[0] != horizon:
            raise ValueError(f"Inconsistent Hessian or update count: seed {seed}, t={horizon}")
        types = int(seen.sum())
        row = {"seed": seed, "horizon": horizon, "cumulative_regret": regret,
               "cumulative_regret_usd": market.pmax * regret, "distinct_consumer_types": types,
               "repeat_type_fraction": 1.0 - types / horizon, "theta_l2": np.linalg.norm(estimates[:-1]),
               "beta_estimate": estimates[-1], "min_checkpoint_hessian_eigenvalue": minimum_eigenvalue,
               **dict(zip(DIAGNOSTICS, stats.tolist(), strict=True))}
        row.update({f"theta_{col}": estimates[col] for col in range(estimates.size - 1)})
        rows.append(row)
        state = {"identity": identity, "horizon": horizon, "regret": regret,
                 "eta": estimates.tolist(), "H": hessian.tolist(), "stats": stats.tolist(),
                 "seen_types": np.flatnonzero(seen).tolist(), "rows": rows,
                 "rng_states": [rng.bit_generator.state for rng in rngs]}
        json_write(checkpoint, state)
        start = horizon
        print(f"{directory.name} seed={seed} t={horizon} regret={regret:.8g} "
              f"block_s={perf_counter() - before:.2f}", flush=True)
    return [row for row in rows if row["horizon"] <= end]


def batch(market, settings, seeds, end, directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        # Compiling with one seed keeps concurrent threads out of the JIT cold path.
        first_seed, *other_seeds = seeds
        rows = trajectory(market, settings, first_seed, end, directory)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(lambda seed: trajectory(market, settings, seed, end, directory), other_seeds):
                rows.extend(result)
    result = pd.DataFrame(rows).sort_values(["seed", "horizon"])
    result.to_csv(directory / "runs.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--stage", choices=("pilot", "formal", "smoke"), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--end", type=int, choices=(100_000, 1_000_000), default=100_000)
    args = parser.parse_args()
    market = load_market(args.results_dir)
    if args.stage == "smoke":
        batch(market, PILOT_SETTINGS[0], (22001,), 200, args.results_dir / "smoke", 1)
    elif args.stage == "pilot":
        results = []
        for index, settings in enumerate(PILOT_SETTINGS):
            folder = args.results_dir / "pilot" / f"candidate_{index + 1}"
            rows = batch(market, settings, PILOT_SEEDS, 10_000, folder, args.workers)
            endpoints = rows.loc[rows.horizon == 10_000]
            certified = (endpoints.uncertified_center_periods + endpoints.uncertified_oracle_periods).sum() == 0
            results.append({"settings": asdict(settings), "candidate": index + 1,
                            "mean_regret": endpoints.cumulative_regret.mean(),
                            "se_regret": endpoints.cumulative_regret.sem(), "certified": bool(certified)})
        selected = min((row for row in results if row["certified"]), key=lambda row: row["mean_regret"])
        json_write(args.results_dir / "pilot" / "selection.json", {"selected": selected, "results": results})
    else:
        selection = json.loads((args.results_dir / "pilot" / "selection.json").read_text(encoding="utf-8"))
        settings = Settings(**selection["selected"]["settings"])
        json_write(args.results_dir / "online_config.json", {
            "market_sha256": market.artifact_id, "settings": asdict(settings), "formal_seeds": FORMAL_SEEDS,
            "pilot_seeds": PILOT_SEEDS, "K": market.k, "end": args.end,
            "checkpoints": [t for t in HORIZONS if t <= args.end], "theta_beta_bounds": market.bounds,
            "dimension": market.theta.size, "pricing_residual_tolerance": 2e-8,
            "rng_streams": ["consumer", "hotel", "exploration", "choice"],
            "package_versions": {package: version(package) for package in ("numpy", "pandas", "scipy", "numba")},
        })
        batch(market, settings, FORMAL_SEEDS, args.end, args.results_dir / "formal", args.workers)


if __name__ == "__main__":
    main()
