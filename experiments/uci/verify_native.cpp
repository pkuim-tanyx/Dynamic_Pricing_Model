// Deterministic inputs for the independent SciPy verifier in verify.py.
#define UCI_ENGINE_LIBRARY
#include "engine.cpp"

#include <iomanip>
#include <limits>
#include <string>

namespace {

using uci::Active;
using uci::Model;
using uci::Update;
using Products = std::array<double, uci::products>;
using Alternatives = std::array<double, uci::products + 1>;
using Features = std::array<Active, uci::products>;

const double unseeded = std::numeric_limits<double>::quiet_NaN();

template <typename Range>
void read(Range& values) {
    for (auto& value : values) std::cin >> value;
}

template <typename Range>
void write(const Range& values) {
    for (const auto value : values) std::cout << value << ' ';
}

Features read_features() {
    Features features;
    for (auto& row : features) {
        for (auto& index : row) {
            int value;
            std::cin >> value;
            index = static_cast<std::uint8_t>(value);
        }
    }
    return features;
}

void write_update(const Update& update) {
    write(update.eta);
    for (int i = 0; i < uci::parameters; ++i) {
        for (int j = 0; j <= i; ++j) std::cout << update.hessian[i][j] << ' ';
    }
}

void check_solver(Model model) {
    Products values, prices;
    Alternatives utilities, probabilities, weights;
    double beta;
    std::cin >> beta;
    read(values);
    read(utilities);
    const auto policy = uci::greedy(model, values.data(), beta, prices.data(), unseeded);
    uci::choice(model, utilities.data(), unseeded, probabilities.data(), weights.data());
    std::cout << policy.revenue << ' ' << policy.min_log_share << ' ';
    write(prices);
    write(probabilities);
    write(weights);
}

void check_update() {
    Update update;
    double radius, beta_lower, beta_upper;
    int chosen;
    std::cin >> radius >> beta_lower >> beta_upper >> chosen;
    read(update.eta);
    for (int i = 0; i < uci::parameters; ++i) {
        for (int j = 0; j <= i; ++j) std::cin >> update.hessian[i][j];
    }
    const auto features = read_features();
    Products prices;
    Alternatives probabilities, weights;
    read(prices);
    read(probabilities);
    read(weights);
    update.step(features.data(), prices.data(), probabilities.data(), weights.data(), chosen,
                radius, beta_lower, beta_upper);
    write_update(update);
}

void draw_inputs() {
    std::uint64_t seed;
    int steps;
    std::cin >> seed >> steps;
    uci::MarketRandom random(seed);
    for (int t = 1; t <= steps; ++t) {
        write(random.draw_assortment());
        std::uint64_t signs = 0;
        for (int i = 0; i < uci::products; ++i) {
            if (i % 64 == 0) signs = random.shocks.next();
            std::cout << ((signs & 1) ? 1 : -1) << ' ';
            signs >>= 1;
        }
        std::cout << random.choices.uniform() << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    std::cout << std::setprecision(17);
    if (argc < 2) throw std::invalid_argument("Expected a verification mode");
    const std::string mode = argv[1];
    if (mode == "update") {
        check_update();
    } else if (mode == "random") {
        draw_inputs();
    } else {
        if (argc != 3) throw std::invalid_argument("Expected a model number");
        const auto model = static_cast<Model>(std::stoi(argv[2]));
        if (mode == "solver") {
            check_solver(model);
        } else {
            throw std::invalid_argument("Unknown verification mode");
        }
    }
    return 0;
}
