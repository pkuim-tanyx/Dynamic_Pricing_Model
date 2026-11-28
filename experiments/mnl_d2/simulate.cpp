#include "projection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace {
constexpr int products = 10;
constexpr int offered = 5;
constexpr int assortment_count = 252;
constexpr int dimension = 3;
constexpr double inverse_mu = 10.0;
using Assortment = std::array<int, offered>;
using Weights = std::array<double, offered>;

// Lexicographic enumeration of all uniform, unordered subsets of size five.
const auto assortments = [] {
    std::array<Assortment, assortment_count> sets{};
    std::size_t index = 0;
    for (int a = 0; a < products; ++a)
        for (int b = a + 1; b < products; ++b)
            for (int c = b + 1; c < products; ++c)
                for (int d = c + 1; d < products; ++d)
                    for (int e = d + 1; e < products; ++e)
                        sets[index++] = {a, b, c, d, e};
    return sets;
}();

const Assortment& draw_assortment(std::mt19937_64& random) {
    constexpr auto rejection_floor = -std::uint64_t{assortment_count} % assortment_count;
    std::uint64_t draw;
    do {
        draw = random();
    } while (draw < rejection_floor);
    return assortments[draw % assortment_count];
}

// With zero costs, Eq. (12) gives beta*p = 1/q0 = 1 + w for
// all products. MNL normalization gives w*exp(w) = sum(exp(x*theta))/e.
double optimal_scaled_profit(double attraction) {
    const double target = attraction / std::exp(1.0);
    double w = target < 1.0 ? target : std::log1p(target);
    for (int iteration = 0; iteration < 12; ++iteration) {
        const double exponential = std::exp(w);
        const double residual = w * exponential - target;
        const double slope = (w + 1.0) * exponential;
        const double step = residual / (slope - (w + 2.0) * residual / (2.0 * (w + 1.0)));
        w -= step;
        if (std::abs(step) <= 2e-15 * (1.0 + w))
            return w;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

// Exposed for computing the uniform share bound with the same scalar solver.
extern "C" double mnl_scaled_profit(double attraction) {
    return optimal_scaled_profit(attraction);
}

extern "C" int mnl_run(const float* features, const double* true_attractions,
                       const double* shocks, int horizon, std::uint64_t seed,
                       double beta_star, double* result) {
    try {
        std::mt19937_64 random(seed);
        Vector parameter{0.0, 0.0, 1.0};
        Matrix metric{{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
        double regret = 0.0;
        double smallest_gap = std::numeric_limits<double>::infinity();

        for (int t = 0; t < horizon; ++t) {
            const auto& assortment = draw_assortment(random);
            const auto signs = random() >> (64 - offered);
            const double choice_uniform = static_cast<double>(random() >> 11) * 0x1.0p-53;
            const double beta = parameter[2];
            std::array<Vector, offered> design{};
            Weights estimated_weights{}, true_weights{};
            double estimated_attraction = 0.0;
            double true_attraction = 0.0;
            for (int i = 0; i < offered; ++i) {
                const int row = t * products + assortment[i];
                design[i][0] = features[2 * row];
                design[i][1] = features[2 * row + 1];
                estimated_weights[i] = std::exp(design[i][0] * parameter[0] + design[i][1] * parameter[1]);
                true_weights[i] = true_attractions[row];
                estimated_attraction += estimated_weights[i];
                true_attraction += true_weights[i];
            }

            const double scaled_price = 1.0 + optimal_scaled_profit(estimated_attraction);
            const double greedy_price = scaled_price / beta;
            const double oracle_profit = optimal_scaled_profit(true_attraction) / beta_star;
            const double shock = shocks[t];
            const double estimated_baseline = std::exp(-scaled_price);
            const double true_baseline = std::exp(-beta_star * greedy_price);
            const double estimated_positive = std::exp(-beta * shock);
            const double true_positive = std::exp(-beta_star * shock);
            double estimated_total = 1.0;
            double true_total = 1.0;
            double weighted_revenue = 0.0;
            for (int i = 0; i < offered; ++i) {
                const bool positive = (signs >> i) & 1;
                const double price = greedy_price + (positive ? shock : -shock);
                design[i][2] = -price;
                estimated_weights[i] *= positive ? estimated_baseline * estimated_positive
                                                 : estimated_baseline / estimated_positive;
                true_weights[i] *= positive ? true_baseline * true_positive
                                            : true_baseline / true_positive;
                estimated_total += estimated_weights[i];
                true_total += true_weights[i];
                weighted_revenue += price * true_weights[i];
            }

            const double gap = oracle_profit - weighted_revenue / true_total;
            if (!std::isfinite(gap) || gap < -1e-11)
                return 1;
            regret += gap;
            smallest_gap = std::min(smallest_gap, gap);

            double remaining = choice_uniform * true_total - 1.0;  // outside option first
            int choice = -1;
            for (int i = 0; remaining >= 0.0 && i < offered; ++i) {
                choice = i;
                remaining -= true_weights[i];
            }

            // MNL FY Hessian is the choice covariance of the augmented rows.
            Vector mean{};
            Matrix second_moment{};
            for (int i = 0; i < offered; ++i) {
                const double probability = estimated_weights[i] / estimated_total;
                for (int row = 0; row < dimension; ++row) {
                    const double weighted = probability * design[i][row];
                    mean[row] += weighted;
                    for (int column = 0; column <= row; ++column)
                        second_moment[row][column] += weighted * design[i][column];
                }
            }
            Vector gradient = mean;
            for (int row = 0; row < dimension; ++row) {
                if (choice >= 0)
                    gradient[row] -= design[choice][row];
                for (int column = 0; column <= row; ++column) {
                    metric[row][column] += second_moment[row][column] - mean[row] * mean[column];
                    metric[column][row] = metric[row][column];
                }
            }
            const Vector direction = solve_spd(metric, gradient);
            for (int row = 0; row < dimension; ++row)
                parameter[row] -= inverse_mu * direction[row];
            parameter = project(metric, parameter);
        }

        result[0] = regret;
        std::copy(parameter.begin(), parameter.end(), result + 1);
        result[4] = smallest_gap;
        return 0;
    } catch (...) {
        return 2;
    }
}
