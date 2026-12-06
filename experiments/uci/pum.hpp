#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace uci {

constexpr int products = 100;
enum class Model { mnl, logistic, gumbel, gaussian, mmm, reflected_gumbel };
constexpr double no_seed = std::numeric_limits<double>::quiet_NaN();

struct Greedy {
    double revenue;
    double dual;          // consumer choice dual at the greedy prices
    double pricing_dual;  // warm start for the pricing subproblem
    double min_log_share;
};

namespace pum_detail {

constexpr double sqrt_two = 1.4142135623730950488;
constexpr double normal_peak = 0.39894228040143267794;
constexpr double log_normal_peak = -0.91893853320467274178;
constexpr double tolerance = 2e-14;

struct Tail {
    double share;
    double density;
    double score;
    double score_derivative;
};

// Tail share is (V')^{-1}(-link), and density is 1/V'' at that share.
// The score fields are used to build the Hermite interpolants once.
template<Model model>
inline Tail tail(double link) {
    if constexpr (model == Model::logistic) {
        const double scale = std::exp(-std::abs(link));
        const double denominator = 1.0 + scale;
        const double share = (link >= 0.0 ? scale : 1.0) / denominator;
        const double density = scale / (denominator * denominator);
        return {share, density, 2.0 * share - 1.0, -2.0 * density};
    } else if constexpr (model == Model::gumbel) {
        if (link < -7.0) {
            return {1.0, 0.0, 0.0, 0.0};
        }
        const double scale = std::exp(-link);
        return {-std::expm1(-scale), scale * std::exp(-scale), scale - 1.0, -scale};
    } else if constexpr (model == Model::reflected_gumbel) {
        const double scale = std::exp(link);
        const double share = std::exp(-scale);
        return {share, scale * share, 1.0 - scale, -scale};
    } else if constexpr (model == Model::gaussian) {
        // Both the smaller tail and the density round to zero in binary64.
        if (std::abs(link) >= 39.0) {
            return {link < 0.0 ? 1.0 : 0.0, 0.0, -link, -1.0};
        }
        return {0.5 * std::erfc(link / sqrt_two), normal_peak * std::exp(-0.5 * link * link),
                -link, -1.0};
    } else {
        const double square = 1.0 + link * link;
        const double root = std::sqrt(square);
        const double small = 0.5 / (root * (root + std::abs(link)));
        return {link >= 0.0 ? small : 1.0 - small, 0.5 / (square * root),
                -3.0 * link / square, 3.0 * (link * link - 1.0) / (square * square)};
    }
}

inline double gaussian_mills(double link) {
    if (link <= 8.0) {
        const auto fields = tail<Model::gaussian>(link);
        return fields.share / fields.density;
    }
    // Laplace's continued fraction evaluates S/f without Gaussian underflow.
    double remainder = 0.0;
    for (int term = 16; term > 0; --term) {
        remainder = term / (link + remainder);
    }
    return 1.0 / (link + remainder);
}

struct Polynomial {
    std::array<double, 6> coefficients;

    double value(double x) const {
        const auto& c = coefficients;
        return c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * (c[4] + x * c[5]))));
    }

    double derivative(double x) const {
        const auto& c = coefficients;
        return c[1] + x * (2.0 * c[2] + x * (3.0 * c[3] + x * (4.0 * c[4] + x * 5.0 * c[5])));
    }
};

struct Field {
    double value;
    double first;
    double second;
};

// The quintic matches the function and its first two derivatives at both
// endpoints. x is the fraction of the distance across one grid cell.
constexpr double grid_scale = 64.0;
constexpr double grid_width = 1.0 / grid_scale;

inline Polynomial fit(Field left, Field right) {
    const double c0 = left.value;
    const double c1 = left.first * grid_width;
    const double c2 = 0.5 * left.second * grid_width * grid_width;
    const double a = right.value - c0 - c1 - c2;
    const double b = right.first * grid_width - c1 - 2.0 * c2;
    const double c = right.second * grid_width * grid_width - 2.0 * c2;
    return {{c0, c1, c2, 10.0 * a - 4.0 * b + 0.5 * c,
             -15.0 * a + 7.0 * b - c, 6.0 * a - 3.0 * b + 0.5 * c}};
}

struct PricingFields {
    Field share;
    Field link;
};

// A(S(l)) = -l + S(l)/f(l). D = -A_0(1-S) equals this same
// expression using the reflected outside distribution, with S=1-q_0.
template<Model model>
inline Field pricing_argument(double link) {
    if constexpr (model == Model::reflected_gumbel) {
        const double ratio = std::exp(-link);
        return {-link + ratio, -1.0 - ratio, ratio};
    }
    const auto fields = tail<model>(link);
    double ratio;
    if constexpr (model == Model::gaussian) {
        ratio = gaussian_mills(link);
    } else if constexpr (model == Model::gumbel) {
        const double scale = std::exp(-link);
        ratio = std::expm1(scale) / scale;
    } else if constexpr (model == Model::logistic) {
        ratio = 1.0 + std::exp(-link);
    } else {
        const double square = 1.0 + link * link;
        const double root = std::sqrt(square);
        ratio = link >= 0.0 ? square / (root + link) : square * (root - link);
    }
    const double slope = -2.0 - ratio * fields.score;
    const double curvature = (1.0 + ratio * fields.score) * fields.score
                             - ratio * fields.score_derivative;
    return {-link + ratio, slope, curvature};
}

template<Model model>
PricingFields pricing_node(double argument, double& link) {
    // Neighboring nodes give a close seed. The first node has a tail seed
    // chosen from A(S(l)) ~ -l (MDM) or ~ -l/2 (MMM).
    for (int iteration = 0; iteration < 12; ++iteration) {
        const auto a = pricing_argument<model>(link);
        const double correction = (argument - a.value) / a.first;
        link += correction;
        if (std::abs(correction) < 4e-15 * std::max(1.0, std::abs(link))) {
            break;
        }
        if (iteration == 11) {
            throw std::runtime_error("Pricing interpolation grid did not converge");
        }
    }
    const auto a = pricing_argument<model>(link);
    const auto fields = tail<model>(link);
    const double inverse = 1.0 / a.first;
    const double link_curvature = -a.second * inverse * inverse * inverse;
    return {{fields.share, -fields.density * inverse,
             -fields.density * (fields.score * inverse * inverse + link_curvature)},
            {link, inverse, link_curvature}};
}

constexpr double pricing_grid_minimum = -128.0;
constexpr int pricing_cells = 256 * static_cast<int>(grid_scale);

struct PricingGrid {
    std::vector<Polynomial> shares;
    std::vector<Polynomial> links;
};

template<Model model>
const PricingGrid& pricing_grid() {
    static const PricingGrid grid = [] {
        PricingGrid result;
        result.shares.reserve(pricing_cells);
        result.links.reserve(pricing_cells);
        double link = model == Model::mmm ? 256.0 : 129.0;
        auto left = pricing_node<model>(pricing_grid_minimum, link);
        for (int index = 1; index <= pricing_cells; ++index) {
            const auto right = pricing_node<model>(pricing_grid_minimum + index * grid_width, link);
            result.shares.push_back(fit(left.share, right.share));
            result.links.push_back(fit(left.link, right.link));
            left = right;
        }
        return result;
    }();
    return grid;
}

constexpr double choice_grid_minimum = -8.0;
template<Model model>
constexpr double choice_grid_maximum = model == Model::gaussian ? 39.0 : 32.0;

template<Model model>
const std::vector<Polynomial>& choice_grid() {
    static const std::vector<Polynomial> grid = [] {
        constexpr int choice_cells = static_cast<int>(
            (choice_grid_maximum<model> - choice_grid_minimum) * grid_scale);
        std::vector<Polynomial> result;
        result.reserve(choice_cells);
        auto tail_left = tail<model>(choice_grid_minimum);
        for (int index = 1; index <= choice_cells; ++index) {
            const auto tail_right = tail<model>(choice_grid_minimum + index * grid_width);
            result.push_back(fit({tail_left.share, -tail_left.density,
                                  -tail_left.density * tail_left.score},
                                 {tail_right.share, -tail_right.density,
                                  -tail_right.density * tail_right.score}));
            tail_left = tail_right;
        }
        return result;
    }();
    return grid;
}

struct Share {
    double value;
    double derivative;
};

inline Share pricing_share(const PricingGrid& grid, double argument) {
    const double index = (argument - pricing_grid_minimum) * grid_scale;
    const int cell = static_cast<int>(index);
    const double fraction = index - cell;
    const auto& polynomial = grid.shares[cell];
    return {std::max(0.0, polynomial.value(fraction)),
            std::max(0.0, polynomial.derivative(fraction) * grid_scale)};
}

inline double pricing_link(const PricingGrid& grid, double argument) {
    const double index = (argument - pricing_grid_minimum) * grid_scale;
    const int cell = static_cast<int>(index);
    return grid.links[cell].value(index - cell);
}

template<Model model>
inline Share choice_share(const Polynomial* grid, double link) {
    if constexpr (model == Model::mmm) {
        const auto fields = tail<model>(link);
        return {fields.share, fields.density};
    } else {
        if (link >= choice_grid_minimum && link < choice_grid_maximum<model>) {
            const double index = (link - choice_grid_minimum) * grid_scale;
            const int cell = static_cast<int>(index);
            const double fraction = index - cell;
            const auto& polynomial = grid[cell];
            return {std::clamp(polynomial.value(fraction), 0.0, 1.0),
                    std::max(0.0, -polynomial.derivative(fraction) * grid_scale)};
        }
        const auto fields = tail<model>(link);
        return {fields.share, fields.density};
    }
}

template<Model model>
inline Share outside_complement(double link) {
    if constexpr (model == Model::gumbel) {
        if (link < -7.0) {
            return {0.0, 0.0};
        }
        const double scale = std::exp(-link);
        const double share = std::exp(-scale);
        return {share, scale * share};
    } else {
        const auto fields = tail<model>(-link);
        return {fields.share, fields.density};
    }
}

inline double mnl_markup_extra(double argument, double seed) {
    if (argument < -33.0) {
        return std::exp(argument);
    }
    double extra = std::max(0.0, seed);
    if (!(extra > 0.0 && std::abs(extra + std::log(extra) - argument) < 0.5)) {
        extra = argument < 0.0 ? std::exp(argument) : 1.0 + argument - std::log1p(argument);
    }
    for (int iteration = 0; iteration < 20; ++iteration) {
        const double correction = (extra + std::log(extra) - argument) * (extra / (1.0 + extra));
        extra -= correction;
        if (std::abs(correction) <= 3e-15 * extra) {
            return extra;
        }
    }
    throw std::runtime_error("MNL greedy pricing did not converge");
}

}  // namespace pum_detail

template<Model model>
Greedy greedy(const double* values, double beta, double* prices, double seed_dual = no_seed,
              double* probabilities = nullptr, double* weights = nullptr) {
    using namespace pum_detail;
    if constexpr (model == Model::mnl) {
        std::array<double, products> exponentials;
        double sum = 0.0;
        double minimum = std::numeric_limits<double>::infinity();
        for (int item = 0; item < products; ++item) {
            const double value = std::exp(values[item]);
            exponentials[item] = value;
            sum += value;
            minimum = std::min(minimum, value);
        }
        const double extra = mnl_markup_extra(std::log(sum) - 1.0, seed_dual);
        const double outside = 1.0 / (1.0 + extra);
        const double scale = (extra / sum) * outside;
        std::fill_n(prices, products, (1.0 + extra) / beta);
        if (probabilities != nullptr || weights != nullptr) {
            for (int item = 1; item <= products; ++item) {
                const double share = exponentials[item - 1] * scale;
                if (probabilities != nullptr) {
                    probabilities[item] = share;
                }
                if (weights != nullptr) {
                    weights[item] = share;
                }
            }
        }
        if (probabilities != nullptr) {
            probabilities[0] = outside;
        }
        if (weights != nullptr) {
            weights[0] = outside;
        }
        const double minimum_share = std::min(outside, minimum * scale);
        return {extra / beta, std::log1p(extra), extra, std::log(minimum_share)};
    } else {
        constexpr Model outside_model = model == Model::gumbel ? Model::reflected_gumbel : model;
        const auto& product_grid = pricing_grid<model>();
        const auto& outside_grid = pricing_grid<outside_model>();
        // Throughout the theta ball, |x^T theta| <= 50. At D=-64 all
        // product arguments are >=14; at D=64 they are <=-14. These
        // endpoints bracket the root for every one of the four models.
        double lower = -64.0;
        double upper = 64.0;
        double dual = std::isfinite(seed_dual) ? std::clamp(seed_dual, lower, upper) : 2.0;
        std::array<double, products> shares;
        double total;
        for (int iteration = 0; ; ++iteration) {
            const auto outside = pricing_share(outside_grid, dual);
            total = outside.value;
            double sum = 0.0;
            double product_slope = 0.0;
            for (int item = 0; item < products; ++item) {
                const auto result = pricing_share(product_grid, values[item] - dual);
                shares[item] = result.value;
                sum += result.value;
                product_slope += result.derivative;
            }
            const double residual = sum - total;
            if (std::abs(residual) <= tolerance * std::max(sum, total)) {
                break;
            }
            if (iteration == 159) {
                throw std::runtime_error("Greedy pricing did not converge");
            }
            if (residual > 0.0) {
                lower = dual;
            } else {
                upper = dual;
            }
            double next = (lower + upper) / 2.0;
            if (iteration < 24 && sum > 0.0 && total > 0.0) {
                double candidate = dual + residual / (product_slope + outside.derivative);
                if (std::abs(residual) > 0.75 * std::max(sum, total)) {
                    // Log-domain Newton avoids tiny steps in one tail when
                    // the two sides differ by orders of magnitude.
                    candidate = dual + (std::log(sum) - std::log(total))
                                          / (product_slope / sum + outside.derivative / total);
                }
                if (lower < candidate && candidate < upper) {
                    next = candidate;
                }
            }
            if (next == dual) {
                break;  // no representable movement remains inside the bracket
            }
            dual = next;
        }
        const double outside_link = pricing_link(outside_grid, dual);
        const double outside_share = 1.0 - total;
        double minimum_share = outside_share;
        double maximum_link = -outside_link;
        double revenue = 0.0;
        const Polynomial* grid = nullptr;
        if constexpr (model != Model::mmm) {
            if (weights != nullptr) {
                grid = choice_grid<model>().data();
            }
        }
        if (probabilities != nullptr) {
            probabilities[0] = outside_share;
        }
        if (weights != nullptr) {
            weights[0] = choice_share<model>(grid, -outside_link).derivative;
        }
        for (int item = 0; item < products; ++item) {
            const double link = pricing_link(product_grid, values[item] - dual);
            const double price = (values[item] + link + outside_link) / beta;
            prices[item] = price;
            revenue += price * shares[item];
            minimum_share = std::min(minimum_share, shares[item]);
            maximum_link = std::max(maximum_link, link);
            if (probabilities != nullptr) {
                probabilities[item + 1] = shares[item];
            }
            if (weights != nullptr) {
                weights[item + 1] = choice_share<model>(grid, link).derivative;
            }
        }
        double minimum_log_share;
        if constexpr (model == Model::gaussian) {
            minimum_log_share = maximum_link > 8.0
                                    ? -0.5 * maximum_link * maximum_link + log_normal_peak
                                          + std::log(gaussian_mills(maximum_link))
                                    : std::log(minimum_share);
        } else {
            minimum_log_share = std::log(minimum_share);
        }
        return {revenue, -outside_link, dual, minimum_log_share};
    }
}

template<Model model>
double choice(const double* utilities, double seed_dual, double* probabilities, double* weights) {
    using namespace pum_detail;
    if constexpr (model == Model::mnl) {
        double sum = 0.0;
        for (int item = 0; item <= products; ++item) {
            probabilities[item] = std::exp(utilities[item]);
            sum += probabilities[item];
        }
        const double reciprocal = 1.0 / sum;
        for (int item = 0; item <= products; ++item) {
            probabilities[item] *= reciprocal;
        }
        if (weights != nullptr) {
            std::copy_n(probabilities, products + 1, weights);
        }
        return std::log(sum);
    } else {
        int best = 0;
        double minimum = utilities[0];
        double second = -std::numeric_limits<double>::infinity();
        for (int item = 1; item <= products; ++item) {
            const double value = utilities[item];
            minimum = std::min(minimum, value);
            if (value > utilities[best]) {
                second = utilities[best];
                best = item;
            } else {
                second = std::max(second, value);
            }
        }
        const double maximum = utilities[best];
        // At +6 each MDM tail is below 1/101. The heavier MMM tail
        // also satisfies the bound. For symmetric tails the top-two
        // midpoint alone already gives two shares totaling one.
        double lower = model == Model::gumbel ? minimum - 2.0 : (maximum + second) / 2.0;
        double upper = maximum + 6.0;
        double dual = std::isfinite(seed_dual) ? std::clamp(seed_dual, lower, upper) : maximum;
        const Polynomial* grid = nullptr;
        if constexpr (model != Model::mmm) {
            grid = choice_grid<model>().data();
        }
        for (int iteration = 0; iteration < 160; ++iteration) {
            // Keep the complement of a dominant alternative in its own
            // variable so that tiny positive residuals are not rounded away.
            const auto complement = outside_complement<model>(dual - maximum);
            probabilities[best] = 1.0 - complement.value;
            if (weights != nullptr) {
                weights[best] = complement.derivative;
            }
            double sum = 0.0;
            double rest_density = 0.0;
            for (int item = 0; item <= products; ++item) {
                if (item != best) {
                    const auto result = choice_share<model>(grid, dual - utilities[item]);
                    probabilities[item] = result.value;
                    if (weights != nullptr) {
                        weights[item] = result.derivative;
                    }
                    sum += result.value;
                    rest_density += result.derivative;
                }
            }
            const double residual = sum - complement.value;
            if (std::abs(residual) <= tolerance * std::max({sum, complement.value, 1e-280})) {
                return dual;
            }
            if (residual > 0.0) {
                lower = dual;
            } else {
                upper = dual;
            }
            double next = (lower + upper) / 2.0;
            // With one tail rounded to zero, Newton on the other tail can
            // take many tiny steps before the two overlap again.
            if (iteration < 24 && sum > 0.0 && complement.value > 0.0) {
                double candidate = dual + residual / (rest_density + complement.derivative);
                if (std::abs(residual) > 0.75 * std::max(sum, complement.value)) {
                    candidate = dual + (std::log(sum) - std::log(complement.value))
                                          / (rest_density / sum + complement.derivative / complement.value);
                }
                if (lower < candidate && candidate < upper) {
                    next = candidate;
                }
            }
            if (next == dual) {
                return dual;
            }
            dual = next;
        }
        throw std::runtime_error("Consumer choice did not converge");
    }
}

inline Greedy greedy(Model model, const double* values, double beta, double* prices,
                     double seed_dual = no_seed, double* probabilities = nullptr, double* weights = nullptr) {
    switch (model) {
    case Model::mnl: return greedy<Model::mnl>(values, beta, prices, seed_dual, probabilities, weights);
    case Model::logistic: return greedy<Model::logistic>(values, beta, prices, seed_dual, probabilities, weights);
    case Model::gumbel: return greedy<Model::gumbel>(values, beta, prices, seed_dual, probabilities, weights);
    case Model::gaussian: return greedy<Model::gaussian>(values, beta, prices, seed_dual, probabilities, weights);
    case Model::mmm: return greedy<Model::mmm>(values, beta, prices, seed_dual, probabilities, weights);
    default: throw std::invalid_argument("Unknown PUM");
    }
}

inline double choice(Model model, const double* utilities, double seed_dual, double* probabilities,
                     double* weights) {
    switch (model) {
    case Model::mnl: return choice<Model::mnl>(utilities, seed_dual, probabilities, weights);
    case Model::logistic: return choice<Model::logistic>(utilities, seed_dual, probabilities, weights);
    case Model::gumbel: return choice<Model::gumbel>(utilities, seed_dual, probabilities, weights);
    case Model::gaussian: return choice<Model::gaussian>(utilities, seed_dual, probabilities, weights);
    case Model::mmm: return choice<Model::mmm>(utilities, seed_dual, probabilities, weights);
    default: throw std::invalid_argument("Unknown PUM");
    }
}

}  // namespace uci
