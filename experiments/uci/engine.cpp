#include "pum.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace uci {

constexpr int catalog_size = 1728;
constexpr int dimensions = 22;
constexpr int parameters = dimensions + 1;
constexpr int active_features = 7;
constexpr double feature_scale = 0.37796447300922722721;  // 1/sqrt(7)
constexpr double theta_initial = 1.0;
constexpr double beta_initial = 2.0;
// Eq. (17) is at most 1/(2(K+1)), so max(Eq. (17), 0.1) is 0.1.
constexpr double mu = 0.1;
constexpr double lambda_0 = 1.0;
using Parameter = std::array<double, parameters>;
using Matrix = std::array<Parameter, parameters>;
using Active = std::array<std::uint8_t, active_features>;

double squared_norm(const Parameter& vector, int size) {
    return std::inner_product(vector.begin(), vector.begin() + size, vector.begin(), 0.0);
}

void cholesky(const Matrix& matrix, Matrix& factor, int size, double shift = 0.0) {
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < row; ++col) {
            double product = 0.0;
            for (int i = 0; i < col; ++i) {
                product += factor[row][i] * factor[col][i];
            }
            factor[row][col] = (matrix[row][col] - product) / factor[col][col];
        }
        double residual = matrix[row][row] + shift - squared_norm(factor[row], row);
        if (!(residual > 0.0)) {
            throw std::runtime_error("Accumulated Hessian is not positive definite");
        }
        factor[row][row] = std::sqrt(residual);
    }
}

void forward_solve(const Matrix& factor, const Parameter& rhs, Parameter& result, int size) {
    for (int row = 0; row < size; ++row) {
        double product = 0.0;
        for (int col = 0; col < row; ++col) {
            product += factor[row][col] * result[col];
        }
        result[row] = (rhs[row] - product) / factor[row][row];
    }
}

Parameter solve(const Matrix& factor, const Parameter& rhs, int size) {
    Parameter result{};
    forward_solve(factor, rhs, result, size);
    for (int row = size - 1; row >= 0; --row) {
        result[row] /= factor[row][row];
        for (int col = 0; col < row; ++col) {
            result[col] -= factor[row][col] * result[row];
        }
    }
    return result;
}

Parameter ball_minimizer(const Matrix& metric, const Parameter& rhs, double radius) {
    Matrix factor;
    cholesky(metric, factor, dimensions);
    Parameter theta = solve(factor, rhs, dimensions);
    const double radius_squared = radius * radius;
    double norm_squared = squared_norm(theta, dimensions);
    if (norm_squared <= radius_squared) {
        return theta;
    }

    // Find the KKT multiplier for (metric + multiplier I) theta = rhs.
    // The derivative of ||theta||^2 is -2 ||L^{-1}theta||^2.
    double lower = 0.0;
    double upper = std::sqrt(squared_norm(rhs, dimensions)) / radius;
    double multiplier = 0.0;
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double residual = norm_squared - radius_squared;
        if (std::abs(residual) <= 4e-13 * radius_squared) {
            return theta;
        }
        if (residual > 0.0) {
            lower = multiplier;
        } else {
            upper = multiplier;
        }
        Parameter whitened;
        forward_solve(factor, theta, whitened, dimensions);
        const double candidate = multiplier + residual / (2.0 * squared_norm(whitened, dimensions));
        multiplier = (candidate > lower && candidate < upper) ? candidate : (lower + upper) / 2.0;
        cholesky(metric, factor, dimensions, multiplier);
        theta = solve(factor, rhs, dimensions);
        norm_squared = squared_norm(theta, dimensions);
    }
    throw std::runtime_error("Hessian-metric ball projection did not converge");
}

Parameter project(const Matrix& metric, const Matrix& factor, const Parameter& point,
                  double radius, double beta_lower, double beta_upper) {
    const double radius_squared = radius * radius;
    const double point_norm = squared_norm(point, dimensions);
    const bool beta_feasible = point.back() >= beta_lower && point.back() <= beta_upper;
    if (point_norm <= radius_squared && beta_feasible) {
        return point;
    }

    const Parameter& coupling = metric.back();
    double beta = point.back();
    if (point_norm > radius_squared) {
        // Eliminate free beta, then project theta in the Schur complement.
        Matrix schur;
        Parameter rhs{};
        for (int row = 0; row < dimensions; ++row) {
            for (int col = 0; col <= row; ++col) {
                const double value = metric[row][col] - coupling[row] * coupling[col] / coupling.back();
                schur[row][col] = value;
                rhs[row] += value * point[col];
                if (row != col) {
                    rhs[col] += value * point[row];
                }
            }
        }
        Parameter theta = ball_minimizer(schur, rhs, radius);
        for (int i = 0; i < dimensions; ++i) {
            beta += coupling[i] * (point[i] - theta[i]) / coupling.back();
        }
        if (beta >= beta_lower && beta <= beta_upper) {
            theta.back() = beta;
            return theta;
        }
    }

    // The value after minimizing over theta is convex in beta. If its
    // unconstrained minimum is outside the interval, the nearer endpoint is active.
    beta = std::clamp(beta, beta_lower, beta_upper);
    const Parameter correction = solve(factor, coupling, dimensions);
    Parameter theta = point;
    for (int i = 0; i < dimensions; ++i) {
        theta[i] += (point.back() - beta) * correction[i];
    }
    if (squared_norm(theta, dimensions) > radius_squared) {
        Parameter rhs{};
        for (int row = 0; row < dimensions; ++row) {
            for (int col = 0; col <= row; ++col) {
                rhs[row] += metric[row][col] * theta[col];
                if (row != col) {
                    rhs[col] += metric[row][col] * theta[row];
                }
            }
        }
        theta = ball_minimizer(metric, rhs, radius);
    }
    theta.back() = beta;
    return theta;
}

struct Update {
    Matrix hessian{};
    Parameter eta{};

    Update() {
        eta.fill(theta_initial);
        eta.back() = beta_initial;
        for (int i = 0; i < parameters; ++i) {
            hessian[i][i] = lambda_0;
        }
    }

    void step(const Active* features, const double* prices, const double* probabilities,
              const double* weights, int chosen, double radius, double beta_lower, double beta_upper) {
        Parameter gradient{};
        Parameter weighted_design{};
        Matrix weighted_gram{};
        double weight_sum = weights[0];
        for (int item = 0; item < products; ++item) {
            const Active& active = features[item];
            const double weight = weights[item + 1];
            const double residual = probabilities[item + 1] - (item + 1 == chosen ? 1.0 : 0.0);
            const double price_feature = -prices[item];
            const double weighted_price = weight * price_feature;
            weight_sum += weight;
            for (int row = 0; row < active_features; ++row) {
                const int index = active[row];
                gradient[index] += residual;
                weighted_design[index] += weight;
                weighted_gram.back()[index] += weighted_price;
                for (int col = 0; col <= row; ++col) {
                    weighted_gram[index][active[col]] += weight;
                }
            }
            gradient.back() += residual * price_feature;
            weighted_design.back() += weighted_price;
            weighted_gram.back().back() += weighted_price * price_feature;
        }
        if (!(weight_sum > 0.0)) {
            throw std::runtime_error("Choice Jacobian has zero total curvature weight");
        }

        // Include the outside option in sum(v), with a zero outside design row.
        // Apply nonzero feature magnitudes after the sparse one-hot accumulation.
        for (int row = 0; row < parameters; ++row) {
            const double scale = row < dimensions ? feature_scale : 1.0;
            const double mean = weighted_design[row] / weight_sum;
            gradient[row] *= scale;
            for (int col = 0; col <= row; ++col) {
                const double col_scale = col < dimensions ? feature_scale : 1.0;
                hessian[row][col] += scale * col_scale *
                    (weighted_gram[row][col] - mean * weighted_design[col]);
            }
        }

        Matrix factor;
        cholesky(hessian, factor, parameters);
        const Parameter direction = solve(factor, gradient, parameters);
        Parameter point;
        for (int i = 0; i < parameters; ++i) {
            point[i] = eta[i] - direction[i] / mu;
        }
        eta = project(hessian, factor, point, radius, beta_lower, beta_upper);
    }
};

struct Catalog {
    std::array<Active, catalog_size> features;
    std::array<double, catalog_size> values;
    double beta;

    explicit Catalog(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        file.read(reinterpret_cast<char*>(features.data()), catalog_size * active_features);
        file.read(reinterpret_cast<char*>(values.data()), catalog_size * sizeof(double));
        file.read(reinterpret_cast<char*>(&beta), sizeof(double));
        if (!file || file.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("Invalid binary UCI catalog: " + path);
        }
        for (const auto& row : features) {
            if (row.front() != 0 || row.back() >= dimensions || !std::is_sorted(row.begin(), row.end()) ||
                std::adjacent_find(row.begin(), row.end()) != row.end()) {
                throw std::runtime_error("Invalid one-hot feature indices");
            }
        }
    }
};

std::uint64_t splitmix(std::uint64_t& state) {
    std::uint64_t word = (state += UINT64_C(0x9e3779b97f4a7c15));
    word = (word ^ (word >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    word = (word ^ (word >> 27)) * UINT64_C(0x94d049bb133111eb);
    return word ^ (word >> 31);
}

class Random {
public:
    explicit Random(std::uint64_t seed) {
        for (auto& word : state) {
            word = splitmix(seed);
        }
    }

    std::uint64_t next() {
        const std::uint64_t output = rotate(state[1] * 5, 7) * 9;
        const std::uint64_t shifted = state[1] << 17;
        state[2] ^= state[0];
        state[3] ^= state[1];
        state[1] ^= state[2];
        state[0] ^= state[3];
        state[2] ^= shifted;
        state[3] = rotate(state[3], 45);
        return output;
    }

    unsigned bounded(unsigned size) {
        // Multiply a uniform 32-bit word by size, rejecting the biased tail.
        std::uint64_t scaled = static_cast<std::uint32_t>(next()) * std::uint64_t(size);
        if (static_cast<std::uint32_t>(scaled) < size) {
            const unsigned threshold = -size % size;
            while (static_cast<std::uint32_t>(scaled) < threshold) {
                scaled = static_cast<std::uint32_t>(next()) * std::uint64_t(size);
            }
        }
        return static_cast<unsigned>(scaled >> 32);
    }

    double uniform() {
        return static_cast<double>(next() >> 11) * 0x1p-53;
    }

private:
    static std::uint64_t rotate(std::uint64_t word, int amount) {
        return (word << amount) | (word >> (64 - amount));
    }

    std::array<std::uint64_t, 4> state;
};

struct MarketRandom {
    Random assortments;
    Random shocks;
    Random choices;
    std::array<std::uint16_t, catalog_size> index;

    explicit MarketRandom(std::uint64_t seed)
        : assortments(splitmix(seed)), shocks(splitmix(seed)), choices(splitmix(seed)) {
        std::iota(index.begin(), index.end(), 0);
    }

    std::array<std::uint16_t, products> draw_assortment() {
        std::array<std::uint16_t, products> selected;
        std::array<std::uint16_t, products> swap_with;
        for (int i = 0; i < products; ++i) {
            const unsigned other = i + assortments.bounded(catalog_size - i);
            swap_with[i] = static_cast<std::uint16_t>(other);
            std::swap(index[i], index[other]);
            selected[i] = index[i];
        }
        for (int i = products - 1; i >= 0; --i) {
            std::swap(index[i], index[swap_with[i]]);
        }
        return selected;
    }
};

struct Settings {
    double alpha;
    double epsilon_log;
    double radius;
    double beta_lower;
    double beta_upper;
    int rounds;
};

template<Model model>
void trajectory(const Catalog& catalog, const Settings& settings, std::uint64_t seed, std::ostream& out,
                std::ostream* diagnostics = nullptr) {
    MarketRandom random(seed);
    Update update;
    std::array<Active, products> features;
    std::array<double, products> values, true_values, prices, oracle_prices;
    std::array<double, products + 1> utilities{}, true_utilities{}, probabilities, true_probabilities, weights;
    double regret_sum = 0.0;
    double posted_sum = 0.0;
    double oracle_sum = 0.0;
    double previous_dual = no_seed;
    double previous_oracle_dual = previous_dual;
    double previous_posted_dual = previous_dual;
    std::uint64_t changed = 0;

    out << "T,regret,pseudo_revenue,oracle_revenue,beta,theta_norm,shocks_changed,shocks_total\n"
        << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (int t = 1; t <= settings.rounds; ++t) {
        const auto assortment = random.draw_assortment();
        const double beta = update.eta.back();
        for (int i = 0; i < products; ++i) {
            const unsigned index = assortment[i];
            const Active& row = catalog.features[index];
            features[i] = row;
            double value = 0.0;
            for (const auto col : row) {
                value += update.eta[col];
            }
            values[i] = value * feature_scale;
            true_values[i] = catalog.values[index];
        }

        Greedy learned, oracle;
        try {
            if constexpr (model == Model::mmm) {
                learned = greedy<model>(values.data(), beta, prices.data(), previous_dual);
            } else {
                learned = greedy<model>(values.data(), beta, prices.data(), previous_dual,
                                        probabilities.data(), weights.data());
            }
            oracle = greedy<model>(true_values.data(), catalog.beta, oracle_prices.data(), previous_oracle_dual);
        } catch (const std::exception& error) {
            throw std::runtime_error("Period " + std::to_string(t) + ": " + error.what());
        }
        previous_dual = learned.pricing_dual;
        previous_oracle_dual = oracle.pricing_dual;
        if (std::min(learned.min_log_share, oracle.min_log_share) < settings.epsilon_log) {
            throw std::runtime_error("Greedy share violates certified floor at period " + std::to_string(t));
        }

        const double magnitude = settings.alpha * std::min(1.0, std::sqrt(std::sqrt(double(parameters) / t)));
        std::uint64_t signs = 0;
        bool prices_changed = false;
        for (int i = 0; i < products; ++i) {
            if (i % 64 == 0) {
                signs = random.shocks.next();
            }
            const double shock = (signs & 1) ? magnitude : -magnitude;
            signs >>= 1;
            const double posted = prices[i] + shock;
            changed += posted != prices[i];
            prices_changed |= posted != prices[i];
            prices[i] = posted;
            utilities[i + 1] = values[i] - beta * posted;
            true_utilities[i + 1] = true_values[i] - catalog.beta * posted;
        }

        if (diagnostics != nullptr) {
            double squared_price_error = 0.0;
            for (int i = 0; i < products; ++i) {
                const double difference = prices[i] - oracle_prices[i];
                squared_price_error += difference * difference;
            }
            // At this point prices contain the shocks and beta is the estimate used to set them.
            const std::array<double, 2> record{beta, std::sqrt(squared_price_error / products)};
            diagnostics->write(reinterpret_cast<const char*>(record.data()), sizeof(double) * record.size());
        }

        if (model == Model::mmm || prices_changed) {
            choice<model>(utilities.data(), learned.dual, probabilities.data(), weights.data());
        }
        const double posted_seed = t == 1 ? oracle.dual : previous_posted_dual;
        previous_posted_dual = choice<model>(true_utilities.data(), posted_seed, true_probabilities.data(), nullptr);
        double posted_revenue = 0.0;
        for (int i = 0; i < products; ++i) {
            posted_revenue += prices[i] * true_probabilities[i + 1];
        }
        const double regret = oracle.revenue - posted_revenue;
        if (!std::isfinite(regret) || regret < -2e-9) {
            throw std::runtime_error("Invalid one-period regret at period " + std::to_string(t));
        }
        regret_sum += regret;
        posted_sum += posted_revenue;
        oracle_sum += oracle.revenue;

        const double uniform = random.choices.uniform();
        int chosen = 0;
        double cdf = true_probabilities[0];
        while (uniform >= cdf && chosen < products) {
            cdf += true_probabilities[++chosen];
        }
        update.step(features.data(), prices.data(), probabilities.data(), weights.data(), chosen,
                    settings.radius, settings.beta_lower, settings.beta_upper);

        if (t == settings.rounds || (t >= 10000 && (t - 10000) % 49500 == 0)) {
            out << t << ',' << regret_sum << ',' << posted_sum << ',' << oracle_sum << ',' << update.eta.back()
                << ',' << std::sqrt(squared_norm(update.eta, dimensions)) << ',' << changed << ','
                << std::uint64_t(t) * products << std::endl;
        }
    }
}

}  // namespace uci

#ifndef UCI_ENGINE_LIBRARY
int main(int argc, char** argv) {
    using namespace uci;
    try {
        if ((argc != 11 && argc != 12) || std::string(argv[1]) != "trajectory") {
            throw std::runtime_error("Usage: engine trajectory MODEL SEED ALPHA EPS_LOG RADIUS BETA_LOWER BETA_UPPER ROUNDS CATALOG [DIAGNOSTICS]");
        }
        const std::string model = argv[2];
        const std::uint64_t seed = std::stoull(argv[3]);
        const Settings settings{std::stod(argv[4]), std::stod(argv[5]), std::stod(argv[6]), std::stod(argv[7]),
                                std::stod(argv[8]), std::stoi(argv[9])};
        const Catalog catalog(argv[10]);
        if (!(settings.alpha >= 0.0 && settings.epsilon_log < 0.0 && settings.radius >= std::sqrt(dimensions) &&
              settings.beta_lower > 0.0 && settings.beta_lower <= beta_initial && settings.beta_upper >= beta_initial &&
              catalog.beta >= settings.beta_lower && catalog.beta <= settings.beta_upper &&
              settings.rounds > 0 && settings.rounds <= 1000000)) {
            throw std::runtime_error("Invalid trajectory settings");
        }
        std::ofstream diagnostics;
        if (argc == 12) {
            diagnostics.exceptions(std::ios::badbit | std::ios::failbit);
            diagnostics.open(argv[11], std::ios::binary);
        }
        auto* trace = diagnostics.is_open() ? &diagnostics : nullptr;
        if (model == "mnl") {
            trajectory<Model::mnl>(catalog, settings, seed, std::cout, trace);
        } else if (model == "logistic") {
            trajectory<Model::logistic>(catalog, settings, seed, std::cout, trace);
        } else if (model == "gumbel") {
            trajectory<Model::gumbel>(catalog, settings, seed, std::cout, trace);
        } else if (model == "gaussian") {
            trajectory<Model::gaussian>(catalog, settings, seed, std::cout, trace);
        } else if (model == "mmm") {
            trajectory<Model::mmm>(catalog, settings, seed, std::cout, trace);
        } else {
            throw std::runtime_error("Unknown demand model: " + model);
        }
        if (trace != nullptr) {
            diagnostics.close();
        }
    } catch (const std::exception& error) {
        std::cerr << "UCI trajectory failed: " << error.what() << '\n';
        return 1;
    }
}
#endif
