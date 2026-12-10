// Gravity-constrained floor geometry, inspired by the official FloorDetector's
// elevation bands. Independent of the SDK; all positions/distances are mm.
#pragma once

#include "gravity.hpp"

#include <numeric>

namespace pdse_floor {
using pdse_gravity::Vector;
using pdse_gravity::angle_degrees;
using pdse_gravity::finite;
using pdse_gravity::norm;

inline double dot(const Vector &a, const Vector &b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Vector scale(Vector a, double factor) {
    for (auto &value : a) value *= factor;
    return a;
}
inline Vector subtract(Vector a, const Vector &b) {
    for (std::size_t i = 0; i < 3; ++i) a[i] -= b[i];
    return a;
}
inline Vector cross(const Vector &a, const Vector &b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
}
inline double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const double index = fraction * (values.size() - 1);
    const auto lower = static_cast<std::size_t>(index);
    const auto upper = std::min(lower + 1, values.size() - 1);
    return values[lower] + (index - lower) * (values[upper] - values[lower]);
}

struct Limits {
    double minimum_depth_mm = 300, maximum_depth_mm = 6000;
    double minimum_height_mm = 100, maximum_height_mm = 5000;
    double candidate_band_mm = 50, histogram_bin_mm = 50.0 / 6;
    std::size_t minimum_inliers = 512;
    double minimum_inlier_ratio = 0.05;
    double free_plane_inlier_distance_mm = 25;
    double maximum_normal_difference_degrees = 5;
    double minimum_secondary_spread_mm = 100;
    double minimum_central_span_mm = 500;
    double maximum_rms_mm = 15, maximum_p95_mm = 30;
    std::size_t requested_frames = 10, minimum_accepted_frames = 8;
    double maximum_height_stddev_mm = 10;
};

struct PlaneFit {
    Vector centroid{}, normal{};
    std::array<double, 3> eigenvalues{};
};

// Symmetric 3x3 Jacobi eigensolver for a total least-squares plane.
inline PlaneFit fit_plane(const std::vector<Vector> &points, const Vector &up) {
    PlaneFit fit;
    if (points.size() < 3) return fit;
    pdse_gravity::Moments moments;
    for (const auto &p : points) moments.add(p);
    fit.centroid = moments.mean;
    double a[3][3]{}, v[3][3]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (const auto &p : points) {
        const auto delta = subtract(p, fit.centroid);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) a[i][j] += delta[i] * delta[j] / points.size();
    }
    for (int iteration = 0; iteration < 32; ++iteration) {
        int p = 0, q = 1;
        if (std::abs(a[0][2]) > std::abs(a[p][q])) { p = 0; q = 2; }
        if (std::abs(a[1][2]) > std::abs(a[p][q])) { p = 1; q = 2; }
        if (std::abs(a[p][q]) < 1e-12 * std::max(1.0, a[0][0] + a[1][1] + a[2][2])) break;
        const double angle = 0.5 * std::atan2(2 * a[p][q], a[q][q] - a[p][p]);
        const double c = std::cos(angle), s = std::sin(angle);
        const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
        a[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
        a[p][q] = a[q][p] = 0;
        for (int k = 0; k < 3; ++k) {
            if (k != p && k != q) {
                const double akp = a[k][p], akq = a[k][q];
                a[k][p] = a[p][k] = c * akp - s * akq;
                a[k][q] = a[q][k] = s * akp + c * akq;
            }
            const double vkp = v[k][p], vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    std::array<int, 3> order{0, 1, 2};
    std::sort(order.begin(), order.end(), [&](int i, int j) { return a[i][i] < a[j][j]; });
    for (int i = 0; i < 3; ++i) {
        fit.normal[i] = v[i][order[0]];
        fit.eigenvalues[i] = std::max(0.0, a[order[i]][order[i]]);
    }
    if (dot(fit.normal, up) < 0) fit.normal = scale(fit.normal, -1);
    return fit;
}

struct FrameResult {
    bool accepted = false;
    bool height_histogram_evaluated = false, independent_plane_evaluated = false, gravity_residual_evaluated = false;
    std::vector<std::string> rejection_reasons;
    std::size_t input_points = 0, valid_points = 0, inliers = 0, candidate_groups = 0;
    std::size_t points_in_height_range = 0, maximum_band_points = 0;
    double required_band_points = 0, minimum_elevation_mm = 0, maximum_elevation_mm = 0;
    // Each pair is [candidate camera height in mm, points in the 50 mm band].
    std::vector<std::array<double, 2>> strongest_height_bands;
    Vector bounds_min_mm{}, bounds_max_mm{}, n{}, p_mm{}, free_normal{};
    double d_mm = 0, inlier_ratio = 0, normal_difference_degrees = 0;
    double secondary_spread_mm = 0, span_u_mm = 0, span_v_mm = 0;
    double rms_mm = 0, p95_mm = 0;
};

inline FrameResult fit_frame(const std::vector<Vector> &input, const Vector &up, const Limits &limits = {}) {
    FrameResult result;
    result.input_points = input.size();
    if (!finite(up) || std::abs(norm(up) - 1) > 1e-6) {
        result.rejection_reasons.emplace_back("invalid_up_direction");
        return result;
    }
    std::vector<Vector> points;
    for (const auto &p : input) {
        if (!finite(p) || p[2] < limits.minimum_depth_mm || p[2] > limits.maximum_depth_mm) continue;
        if (points.empty()) result.bounds_min_mm = result.bounds_max_mm = p;
        for (int i = 0; i < 3; ++i) {
            result.bounds_min_mm[i] = std::min(result.bounds_min_mm[i], p[i]);
            result.bounds_max_mm[i] = std::max(result.bounds_max_mm[i], p[i]);
        }
        points.push_back(p);
    }
    result.valid_points = points.size();
    if (points.size() < limits.minimum_inliers) {
        result.rejection_reasons.emplace_back("insufficient_valid_cloud_points");
        return result;
    }
    // Fixed bounded histogram. Increasing elevation means searching from low
    // surfaces upwards; unsupported isolated low points do not define a floor.
    const double origin = -limits.maximum_height_mm;
    const auto bins = static_cast<std::size_t>(std::ceil(
        (limits.maximum_height_mm - limits.minimum_height_mm) / limits.histogram_bin_mm)) + 1;
    const auto band_bins = static_cast<std::size_t>(std::lround(limits.candidate_band_mm / limits.histogram_bin_mm));
    std::vector<std::size_t> histogram(bins), counts(bins);
    bool first_elevation = true;
    for (const auto &p : points) {
        const double h = dot(up, p);
        if (first_elevation) result.minimum_elevation_mm = result.maximum_elevation_mm = h;
        first_elevation = false;
        result.minimum_elevation_mm = std::min(result.minimum_elevation_mm, h);
        result.maximum_elevation_mm = std::max(result.maximum_elevation_mm, h);
        if (h >= origin && h <= -limits.minimum_height_mm) {
            ++histogram[static_cast<std::size_t>((h - origin) / limits.histogram_bin_mm)];
            ++result.points_in_height_range;
        }
    }
    for (std::size_t start = 0; start < bins; ++start)
        for (std::size_t j = start; j < std::min(bins, start + band_bins); ++j) counts[start] += histogram[j];
    const double minimum_support = std::max(double(limits.minimum_inliers), limits.minimum_inlier_ratio * points.size());
    result.height_histogram_evaluated = true;
    result.required_band_points = minimum_support;
    result.maximum_band_points = *std::max_element(counts.begin(), counts.end());
    std::vector<std::size_t> ranked_bands(bins), selected_bands;
    std::iota(ranked_bands.begin(), ranked_bands.end(), 0);
    std::stable_sort(ranked_bands.begin(), ranked_bands.end(), [&](std::size_t a, std::size_t b) {
        return counts[a] > counts[b];
    });
    for (auto index : ranked_bands) {
        if (!counts[index] || selected_bands.size() == 5) break;
        bool overlaps = false;
        for (auto selected : selected_bands)
            overlaps = overlaps || std::max(index, selected) - std::min(index, selected) < band_bins;
        if (overlaps) continue;
        selected_bands.push_back(index);
        result.strongest_height_bands.push_back({-(origin + index * limits.histogram_bin_mm + limits.candidate_band_mm / 2),
                                                double(counts[index])});
    }
    if (result.maximum_band_points < minimum_support) {
        result.rejection_reasons.emplace_back("insufficient_height_band_support");
        return result;
    }
    for (std::size_t start = 0; start < bins;) {
        if (counts[start] < minimum_support) { ++start; continue; }
        // Choose the densest band in this connected group, avoiding a fit to
        // only the extreme tail of an otherwise well-supported surface.
        std::size_t peak = start;
        do {
            if (counts[start] > counts[peak]) peak = start;
            ++start;
        } while (start < bins && counts[start] >= minimum_support);
        ++result.candidate_groups;
        const double low = origin + peak * limits.histogram_bin_mm;
        std::vector<Vector> inliers;
        for (const auto &p : points) {
            const double h = dot(up, p);
            if (h >= low && h < low + limits.candidate_band_mm) inliers.push_back(p);
        }
        auto free = fit_plane(inliers, up);
        result.independent_plane_evaluated = true;
        result.free_normal = free.normal;
        result.normal_difference_degrees = angle_degrees(free.normal, up);
        result.secondary_spread_mm = std::sqrt(free.eigenvalues[1]);
        if (result.normal_difference_degrees > limits.maximum_normal_difference_degrees ||
            free.eigenvalues[1] < limits.minimum_secondary_spread_mm * limits.minimum_secondary_spread_mm) continue;

        // Recover the full plane footprint using the independently fitted
        // normal, so tilting a broad floor cannot pass by clipping its heights
        // to the initial 50 mm band. Then refine the unconstrained fit twice.
        for (int refinement = 0; refinement < 2; ++refinement) {
            inliers.clear();
            for (const auto &p : points)
                if (std::abs(dot(free.normal, subtract(p, free.centroid))) <= limits.free_plane_inlier_distance_mm)
                    inliers.push_back(p);
            free = fit_plane(inliers, up);
        }
        result.inliers = inliers.size();
        result.inlier_ratio = double(inliers.size()) / points.size();
        result.free_normal = free.normal;
        result.normal_difference_degrees = angle_degrees(free.normal, up);
        result.secondary_spread_mm = std::sqrt(free.eigenvalues[1]);
        Vector u = cross(up, {0, 0, 1});
        if (norm(u) < 0.1) u = cross(up, {1, 0, 0});
        u = scale(u, 1 / norm(u));
        const auto v = cross(up, u);
        std::vector<double> positions_u, positions_v, residuals;
        for (const auto &p : inliers) {
            positions_u.push_back(dot(u, p));
            positions_v.push_back(dot(v, p));
        }
        result.span_u_mm = percentile(positions_u, 0.95) - percentile(positions_u, 0.05);
        result.span_v_mm = percentile(positions_v, 0.95) - percentile(positions_v, 0.05);
        // Recompute the offset for the gravity-constrained unit normal.
        const double d = -dot(up, free.centroid);
        result.gravity_residual_evaluated = true;
        double squared_sum = 0;
        for (const auto &p : inliers) {
            const double distance = std::abs(dot(up, p) + d);
            residuals.push_back(distance);
            squared_sum += distance * distance;
        }
        result.rms_mm = inliers.empty() ? 0 : std::sqrt(squared_sum / inliers.size());
        result.p95_mm = percentile(residuals, 0.95);
        auto reject = [&](bool condition, const char *reason) {
            if (condition) result.rejection_reasons.emplace_back(reason);
        };
        reject(inliers.size() < limits.minimum_inliers || result.inlier_ratio < limits.minimum_inlier_ratio,
               "insufficient_floor_support");
        reject(result.normal_difference_degrees > limits.maximum_normal_difference_degrees, "point_cloud_gravity_disagreement");
        reject(result.secondary_spread_mm < limits.minimum_secondary_spread_mm ||
                   result.span_u_mm < limits.minimum_central_span_mm || result.span_v_mm < limits.minimum_central_span_mm,
               "insufficient_floor_coverage");
        reject(d < limits.minimum_height_mm || d > limits.maximum_height_mm, "height_out_of_range");
        reject(result.rms_mm > limits.maximum_rms_mm || result.p95_mm > limits.maximum_p95_mm,
               "gravity_constrained_residual_too_large");
        // A supported horizontal candidate that fails quality checks is not
        // silently replaced by a higher table or other horizontal surface.
        if (!result.rejection_reasons.empty()) return result;
        result.n = up;
        result.p_mm = free.centroid;
        result.d_mm = d;
        result.accepted = true;
        return result;
    }
    result.rejection_reasons.emplace_back("no_supported_horizontal_floor_candidate");
    return result;
}

struct Summary {
    bool accepted = false;
    std::vector<std::string> rejection_reasons;
    std::size_t total_frames = 0, accepted_frames = 0;
    double height_stddev_mm = 0, rms_mm = 0, p95_upper_bound_mm = 0;
    Vector n{}, p_mm{};
    double d_mm = 0;
};

inline Summary summarize(const std::vector<FrameResult> &frames, const Vector &up, const Limits &limits = {}) {
    Summary summary;
    summary.total_frames = frames.size();
    std::vector<double> heights;
    Vector centroid{};
    for (const auto &frame : frames) {
        if (!frame.accepted) continue;
        heights.push_back(frame.d_mm);
        for (int i = 0; i < 3; ++i) centroid[i] += frame.p_mm[i];
    }
    summary.accepted_frames = heights.size();
    if (frames.size() < limits.requested_frames) summary.rejection_reasons.emplace_back("insufficient_depth_frames_in_gravity_window");
    if (heights.size() < limits.minimum_accepted_frames || heights.size() < 0.8 * frames.size())
        summary.rejection_reasons.emplace_back("insufficient_accepted_floor_frames");
    if (heights.empty()) return summary;
    const double mean = std::accumulate(heights.begin(), heights.end(), 0.0) / heights.size();
    double squared_sum = 0;
    for (double height : heights) squared_sum += (height - mean) * (height - mean);
    summary.height_stddev_mm = heights.size() > 1 ? std::sqrt(squared_sum / (heights.size() - 1)) : 0;
    const double d = percentile(heights, 0.5);
    double residual_squared_sum = 0;
    std::size_t point_count = 0;
    for (const auto &frame : frames) {
        if (!frame.accepted) continue;
        residual_squared_sum += frame.inliers * (frame.rms_mm * frame.rms_mm + (d - frame.d_mm) * (d - frame.d_mm));
        point_count += frame.inliers;
        summary.p95_upper_bound_mm = std::max(summary.p95_upper_bound_mm, frame.p95_mm + std::abs(d - frame.d_mm));
    }
    summary.rms_mm = point_count ? std::sqrt(residual_squared_sum / point_count) : 0;
    if (summary.height_stddev_mm > limits.maximum_height_stddev_mm)
        summary.rejection_reasons.emplace_back("floor_height_unstable");
    if (summary.rms_mm > limits.maximum_rms_mm || summary.p95_upper_bound_mm > limits.maximum_p95_mm)
        summary.rejection_reasons.emplace_back("aggregate_floor_residual_too_large");
    if (!summary.rejection_reasons.empty()) return summary;
    summary.n = up;
    summary.d_mm = d;
    centroid = scale(centroid, 1.0 / heights.size());
    summary.p_mm = subtract(centroid, scale(up, dot(up, centroid) + d));
    summary.accepted = true;
    return summary;
}
} // namespace pdse_floor
