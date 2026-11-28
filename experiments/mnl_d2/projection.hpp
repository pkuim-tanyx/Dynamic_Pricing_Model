#pragma once

#include <algorithm>
#include <array>
#include <cmath>

using Vector = std::array<double, 3>;
using Matrix = std::array<Vector, 3>;

inline constexpr double theta_radius = 5.0;
inline constexpr double beta_min = 1.0;
inline constexpr double beta_max = 2.0;

inline Vector solve_spd(const Matrix& matrix, const Vector& target) {
    // LDL^T factorization of the symmetric positive definite metric.
    const double d0 = matrix[0][0];
    const double l10 = matrix[1][0] / d0;
    const double l20 = matrix[2][0] / d0;
    const double d1 = matrix[1][1] - matrix[1][0] * l10;
    const double off_diagonal = matrix[2][1] - matrix[2][0] * l10;
    const double l21 = off_diagonal / d1;
    const double d2 = matrix[2][2] - matrix[2][0] * l20 - off_diagonal * l21;

    const double y0 = target[0];
    const double y1 = target[1] - l10 * y0;
    const double y2 = target[2] - l20 * y0 - l21 * y1;
    const double x2 = y2 / d2;
    const double x1 = y1 / d1 - l21 * x2;
    const double x0 = y0 / d0 - l10 * x1 - l20 * x2;
    return {x0, x1, x2};
}

namespace projection_detail {
using Theta = std::array<double, 2>;

struct DiskMetric {
    double a00;
    double a01;
    double a11;

    Theta solve(const Theta& target, double shift = 0.0) const {
        const double first_pivot = a00 + shift;
        const double factor = a01 / first_pivot;
        const double y = (target[1] - factor * target[0]) / (a11 + shift - a01 * factor);
        return {target[0] / first_pivot - factor * y, y};
    }
};

inline bool inside_disk(const Theta& point) {
    return point[0] * point[0] + point[1] * point[1] <= theta_radius * theta_radius;
}

inline Theta project_disk(const DiskMetric& metric, const Theta& center) {
    if (inside_disk(center)) {
        return center;
    }

    const Theta target{
        metric.a00 * center[0] + metric.a01 * center[1],
        metric.a01 * center[0] + metric.a11 * center[1],
    };
    // The norm of (M + lambda I)^(-1) M center decreases with lambda.
    // At the upper endpoint it is bounded above by ||M center|| / lambda.
    double lower = 0.0;
    double upper = 2.0 * std::hypot(target[0], target[1]) / theta_radius;
    Theta feasible = metric.solve(target, upper);
    for (int iteration = 0; iteration < 60; ++iteration) {
        const double middle = lower + (upper - lower) / 2.0;
        if (middle == lower || middle == upper) {
            break;
        }
        const Theta candidate = metric.solve(target, middle);
        if (inside_disk(candidate)) {
            upper = middle;
            feasible = candidate;
        } else {
            lower = middle;
        }
    }
    return feasible;
}
}  // namespace projection_detail

inline Vector project(const Matrix& metric, const Vector& point) {
    using projection_detail::DiskMetric;
    using projection_detail::Theta;
    using projection_detail::inside_disk;
    using projection_detail::project_disk;

    const Theta original_theta{point[0], point[1]};
    const bool theta_feasible = inside_disk(original_theta);
    if (theta_feasible && point[2] >= beta_min && point[2] <= beta_max) {
        return point;
    }

    const DiskMetric theta_metric{metric[0][0], metric[1][0], metric[1][1]};
    const Theta cross{metric[2][0], metric[2][1]};
    double free_beta = point[2];
    if (!theta_feasible) {
        // Eliminate beta first, then solve the disk problem in the Schur metric.
        const Theta beta_response{cross[0] / metric[2][2], cross[1] / metric[2][2]};
        const DiskMetric schur_metric{
            theta_metric.a00 - cross[0] * beta_response[0],
            theta_metric.a01 - cross[0] * beta_response[1],
            theta_metric.a11 - cross[1] * beta_response[1],
        };
        const Theta theta = project_disk(schur_metric, original_theta);
        free_beta -= beta_response[0] * (theta[0] - point[0])
                   + beta_response[1] * (theta[1] - point[1]);
        if (free_beta >= beta_min && free_beta <= beta_max) {
            return {theta[0], theta[1], free_beta};
        }
    }

    // The objective after minimizing over the disk is convex in beta, so
    // the constrained beta is the nearest endpoint to the free optimum.
    const double beta = std::clamp(free_beta, beta_min, beta_max);
    const double beta_delta = point[2] - beta;
    const Theta shift = theta_metric.solve({cross[0] * beta_delta, cross[1] * beta_delta});
    const Theta theta = project_disk(theta_metric, {point[0] + shift[0], point[1] + shift[1]});
    return {theta[0], theta[1], beta};
}
