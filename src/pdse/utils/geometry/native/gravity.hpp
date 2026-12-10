// SDK-independent stationary-window gravity estimation shared by PDSE and its probe.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

namespace pdse_gravity {
using Vector = std::array<double, 3>;
using Rotation = std::array<double, 9>;

inline double norm(const Vector &v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

inline bool finite(const Vector &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

inline double angle_degrees(const Vector &a, const Vector &b) {
    const double denominator = norm(a) * norm(b);
    if (!(denominator > 0)) {
        return 180;
    }
    const double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return std::acos(std::clamp(dot / denominator, -1.0, 1.0)) * (180.0 / std::acos(-1.0));
}

// The default camera vertical is +Y down in depth-camera coordinates.
inline double camera_tilt_from_gravity_degrees(const Vector &gravity_direction_depth) {
    return angle_degrees({0, 1, 0}, gravity_direction_depth);
}

struct Limits {
    // Initial engineering gates, to be checked against physical camera runs.
    uint64_t warmup_usec = 2000000;
    uint64_t window_usec = 5000000;
    uint64_t minimum_samples = 100;
    uint64_t maximum_gap_usec = 100000;
    std::size_t maximum_buffer_samples = 20000;
    double maximum_arrival_age_seconds = 0.25;
    double reference_gravity_m_s2 = 9.81;
    double maximum_mean_norm_error_m_s2 = 0.20;
    double maximum_sample_norm_error_m_s2 = 0.30;
    double maximum_accel_vector_stddev_m_s2 = 0.05;
    double maximum_gyro_norm_rad_s = 0.05;
    double maximum_gyro_vector_stddev_rad_s = 0.005;
    double maximum_direction_rms_degrees = 0.30;
    double maximum_direction_deviation_degrees = 1.0;
    double maximum_direction_drift_degrees = 0.30;
};

struct Sample {
    uint64_t acc_timestamp_usec;
    uint64_t gyro_timestamp_usec;
    Vector acceleration_m_s2;
    Vector angular_velocity_rad_s;
};

struct Moments {
    uint64_t count = 0;
    Vector mean{}, m2{};
    void add(const Vector &value) {
        ++count;
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double delta = value[axis] - mean[axis];
            mean[axis] += delta / count;
            m2[axis] += delta * (value[axis] - mean[axis]);
        }
    }
    Vector stddev() const {
        Vector result{};
        if (count > 1) {
            for (std::size_t axis = 0; axis < 3; ++axis) {
                result[axis] = std::sqrt(std::max(0.0, m2[axis] / (count - 1)));
            }
        }
        return result;
    }
};

struct Result {
    bool accepted = false;
    std::vector<std::string> rejection_reasons;
    uint64_t total_samples = 0, warmup_samples = 0, invalid_samples = 0;
    uint64_t timestamp_errors = 0, buffer_evictions = 0;
    uint64_t samples = 0, first_usec = 0, last_usec = 0, duration_usec = 0, maximum_gap_usec = 0;
    double arrival_age_seconds = 0;
    Moments acceleration, gyro;
    double mean_acceleration_norm_m_s2 = 0, maximum_acceleration_norm_error_m_s2 = 0;
    double acceleration_vector_stddev_m_s2 = 0;
    double maximum_gyro_norm_rad_s = 0, gyro_vector_stddev_rad_s = 0;
    double direction_rms_degrees = 0, maximum_direction_deviation_degrees = 0;
    double first_last_third_drift_degrees = 0;
    Vector measured_acceleration_depth_m_s2{};
    Vector estimated_gravity_depth_m_s2{}, up_direction_depth{}, gravity_direction_depth{};
    double tilt_from_depth_negative_y_degrees = 0;
};

class Estimator {
public:
    explicit Estimator(Limits limits = {}) : limits_(limits) {
        if (limits_.window_usec == 0 || limits_.minimum_samples < 2 ||
            limits_.maximum_buffer_samples < limits_.minimum_samples) {
            throw std::invalid_argument("Invalid gravity window limits");
        }
    }

    const Limits &limits() const { return limits_; }

    void add(const Sample &sample) {
        ++total_samples_;
        if (!finite(sample.acceleration_m_s2) || !finite(sample.angular_velocity_rad_s) ||
            !(norm(sample.acceleration_m_s2) > 0)) {
            ++invalid_samples_;
            return;
        }
        if (has_timestamp_ && (sample.acc_timestamp_usec <= last_acc_timestamp_ ||
                               sample.gyro_timestamp_usec <= last_gyro_timestamp_)) {
            ++timestamp_errors_;
            return;
        }
        if (!has_timestamp_) {
            first_acc_timestamp_ = sample.acc_timestamp_usec;
            has_timestamp_ = true;
        }
        last_acc_timestamp_ = sample.acc_timestamp_usec;
        last_gyro_timestamp_ = sample.gyro_timestamp_usec;
        if (sample.acc_timestamp_usec - first_acc_timestamp_ < limits_.warmup_usec) {
            ++warmup_samples_;
            return;
        }
        samples_.push_back(sample);
        const uint64_t cutoff = sample.acc_timestamp_usec > limits_.window_usec
                                    ? sample.acc_timestamp_usec - limits_.window_usec
                                    : 0;
        // Retain one boundary sample so the actual timestamp span covers the
        // requested window instead of silently accepting a shorter interval.
        while (samples_.size() > 1 && samples_[1].acc_timestamp_usec <= cutoff) {
            samples_.pop_front();
        }
        while (samples_.size() > limits_.maximum_buffer_samples) {
            samples_.pop_front();
            ++buffer_evictions_;
        }
    }

    Result estimate(const Rotation &accel_to_depth, double arrival_age_seconds = 0) const {
        Result result;
        result.total_samples = total_samples_;
        result.warmup_samples = warmup_samples_;
        result.invalid_samples = invalid_samples_;
        result.timestamp_errors = timestamp_errors_;
        result.buffer_evictions = buffer_evictions_;
        result.samples = samples_.size();
        result.arrival_age_seconds = arrival_age_seconds;
        auto reject = [&](bool condition, const char *reason) {
            if (condition) {
                result.rejection_reasons.emplace_back(reason);
            }
        };
        reject(invalid_samples_ != 0, "invalid_imu_samples");
        reject(timestamp_errors_ != 0, "non_monotonic_imu_timestamps");
        reject(result.samples < limits_.minimum_samples, "insufficient_window_samples");
        reject(!std::isfinite(arrival_age_seconds) || arrival_age_seconds < 0 ||
                   arrival_age_seconds > limits_.maximum_arrival_age_seconds,
               "stale_imu_stream");
        if (samples_.empty()) {
            result.rejection_reasons.emplace_back("insufficient_window_duration");
            return result;
        }
        result.first_usec = samples_.front().acc_timestamp_usec;
        result.last_usec = samples_.back().acc_timestamp_usec;
        result.duration_usec = result.last_usec - result.first_usec;
        reject(result.duration_usec < limits_.window_usec, "insufficient_window_duration");
        uint64_t previous_acc = result.first_usec;
        uint64_t previous_gyro = samples_.front().gyro_timestamp_usec;
        for (const auto &sample : samples_) {
            result.maximum_gap_usec = std::max({result.maximum_gap_usec,
                                               sample.acc_timestamp_usec - previous_acc,
                                               sample.gyro_timestamp_usec - previous_gyro});
            previous_acc = sample.acc_timestamp_usec;
            previous_gyro = sample.gyro_timestamp_usec;
            result.acceleration.add(sample.acceleration_m_s2);
            result.gyro.add(sample.angular_velocity_rad_s);
            result.maximum_acceleration_norm_error_m_s2 =
                std::max(result.maximum_acceleration_norm_error_m_s2,
                         std::abs(norm(sample.acceleration_m_s2) - limits_.reference_gravity_m_s2));
            result.maximum_gyro_norm_rad_s =
                std::max(result.maximum_gyro_norm_rad_s, norm(sample.angular_velocity_rad_s));
        }
        result.mean_acceleration_norm_m_s2 = norm(result.acceleration.mean);
        result.acceleration_vector_stddev_m_s2 = norm(result.acceleration.stddev());
        result.gyro_vector_stddev_rad_s = norm(result.gyro.stddev());
        Moments first_third, last_third;
        double angle_square_sum = 0;
        for (const auto &sample : samples_) {
            const double angle = angle_degrees(sample.acceleration_m_s2, result.acceleration.mean);
            angle_square_sum += angle * angle;
            result.maximum_direction_deviation_degrees =
                std::max(result.maximum_direction_deviation_degrees, angle);
            if (sample.acc_timestamp_usec - result.first_usec <= result.duration_usec / 3) {
                first_third.add(sample.acceleration_m_s2);
            }
            if (result.last_usec - sample.acc_timestamp_usec <= result.duration_usec / 3) {
                last_third.add(sample.acceleration_m_s2);
            }
        }
        result.direction_rms_degrees = std::sqrt(angle_square_sum / result.samples);
        result.first_last_third_drift_degrees = angle_degrees(first_third.mean, last_third.mean);
        reject(result.maximum_gap_usec > limits_.maximum_gap_usec, "imu_timestamp_gap");
        reject(std::abs(result.mean_acceleration_norm_m_s2 - limits_.reference_gravity_m_s2) >
                   limits_.maximum_mean_norm_error_m_s2,
               "mean_acceleration_magnitude_out_of_range");
        reject(result.maximum_acceleration_norm_error_m_s2 > limits_.maximum_sample_norm_error_m_s2,
               "acceleration_magnitude_spike");
        reject(result.acceleration_vector_stddev_m_s2 > limits_.maximum_accel_vector_stddev_m_s2,
               "acceleration_unstable");
        reject(result.maximum_gyro_norm_rad_s > limits_.maximum_gyro_norm_rad_s,
               "angular_velocity_above_limit");
        reject(result.gyro_vector_stddev_rad_s > limits_.maximum_gyro_vector_stddev_rad_s,
               "angular_velocity_unstable");
        reject(result.direction_rms_degrees > limits_.maximum_direction_rms_degrees ||
                   result.maximum_direction_deviation_degrees > limits_.maximum_direction_deviation_degrees,
               "gravity_direction_unstable");
        reject(result.first_last_third_drift_degrees > limits_.maximum_direction_drift_degrees,
               "gravity_direction_drift");

        bool valid_rotation = std::all_of(accel_to_depth.begin(), accel_to_depth.end(),
                                          [](double x) { return std::isfinite(x); });
        for (std::size_t row = 0; row < 3 && valid_rotation; ++row) {
            for (std::size_t col = 0; col < 3; ++col) {
                double dot = 0;
                for (std::size_t k = 0; k < 3; ++k) {
                    dot += accel_to_depth[row * 3 + k] * accel_to_depth[col * 3 + k];
                }
                valid_rotation = valid_rotation && std::abs(dot - (row == col ? 1.0 : 0.0)) <= 1e-3;
            }
        }
        const auto &r = accel_to_depth;
        const double determinant = r[0] * (r[4] * r[8] - r[5] * r[7]) -
                                   r[1] * (r[3] * r[8] - r[5] * r[6]) +
                                   r[2] * (r[3] * r[7] - r[4] * r[6]);
        valid_rotation = valid_rotation && std::abs(determinant - 1) <= 1e-3;
        reject(!valid_rotation, "invalid_accel_to_depth_rotation");
        if (!result.rejection_reasons.empty()) {
            return result;
        }
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t col = 0; col < 3; ++col) {
                result.measured_acceleration_depth_m_s2[row] += r[row * 3 + col] * result.acceleration.mean[col];
            }
        }
        const double magnitude = norm(result.measured_acceleration_depth_m_s2);
        for (std::size_t axis = 0; axis < 3; ++axis) {
            result.up_direction_depth[axis] = result.measured_acceleration_depth_m_s2[axis] / magnitude;
            result.gravity_direction_depth[axis] = -result.up_direction_depth[axis];
            result.estimated_gravity_depth_m_s2[axis] = -result.measured_acceleration_depth_m_s2[axis];
        }
        result.tilt_from_depth_negative_y_degrees = camera_tilt_from_gravity_degrees(result.gravity_direction_depth);
        result.accepted = true;
        return result;
    }

private:
    Limits limits_;
    std::deque<Sample> samples_;
    bool has_timestamp_ = false;
    uint64_t first_acc_timestamp_ = 0, last_acc_timestamp_ = 0, last_gyro_timestamp_ = 0;
    uint64_t total_samples_ = 0, warmup_samples_ = 0, invalid_samples_ = 0;
    uint64_t timestamp_errors_ = 0, buffer_evictions_ = 0;
};
} // namespace pdse_gravity
