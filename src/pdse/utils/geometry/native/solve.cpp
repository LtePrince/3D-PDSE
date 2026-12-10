// SDK-free JSON boundary around the physically validated gravity/floor solver.
#include "floor.hpp"
#include <nlohmann/json.hpp>

using json = nlohmann::json;
namespace {
thread_local std::string response;

json solve(const json &input) {
    const auto &imu = input.at("imu");
    const auto &frames = input.at("frames");
    if (imu.size() > 40000 || frames.size() > 32) throw std::runtime_error("Calibration input exceeds bounded window");
    pdse_gravity::Estimator estimator;
    for (const auto &sample : imu)
        estimator.add({sample.at("acc_timestamp_usec").get<uint64_t>(), sample.at("gyro_timestamp_usec").get<uint64_t>(),
                       sample.at("acceleration_m_s2").get<pdse_gravity::Vector>(),
                       sample.at("angular_velocity_rad_s").get<pdse_gravity::Vector>()});
    const auto gravity = estimator.estimate(input.at("accel_to_depth_rotation").get<pdse_gravity::Rotation>(),
                                           input.at("imu_age_seconds").get<double>());
    json result = {
        {"schema_version", "pdse.floor-calibration.v1"}, {"status", "rejected"},
        {"coordinate_system", "depth_camera"}, {"position_unit", "mm"},
        {"method", "stationary-imu-constrained-depth-plane.v1"},
        {"accel_to_depth_rotation", input.at("accel_to_depth_rotation")},
        {"camera_tilt_definition", "angle between camera default down (+Y) and IMU gravity in depth coordinates"},
        {"camera_tilt_degrees", nullptr}, {"plane", nullptr}, {"rejection_reasons", gravity.rejection_reasons},
        {"gravity", {{"accepted", gravity.accepted}, {"samples", gravity.samples},
                     {"first_timestamp_usec", gravity.first_usec}, {"last_timestamp_usec", gravity.last_usec},
                     {"window_seconds", gravity.duration_usec / 1e6},
                     {"acceleration_norm_m_s2", gravity.mean_acceleration_norm_m_s2},
                     {"up_direction_depth", gravity.up_direction_depth},
                     {"gravity_direction_depth", gravity.gravity_direction_depth},
                     {"acceleration_vector_stddev_m_s2", gravity.acceleration_vector_stddev_m_s2},
                     {"maximum_gyro_norm_rad_s", gravity.maximum_gyro_norm_rad_s},
                     {"direction_rms_degrees", gravity.direction_rms_degrees},
                     {"direction_drift_degrees", gravity.first_last_third_drift_degrees}}},
        {"frames", json::array()}, {"quality", nullptr},
        {"validity", "Applies to this camera pose. Recalibrate after moving the camera. Absolute accuracy has not been independently measured."}};
    if (!gravity.accepted) return result;
    result["camera_tilt_degrees"] = pdse_gravity::camera_tilt_from_gravity_degrees(gravity.gravity_direction_depth);
    const pdse_floor::Limits limits;
    std::vector<const json *> matched, selected;
    for (const auto &frame : frames) {
        const auto timestamp = frame.at("timestamp_usec").get<uint64_t>();
        if (timestamp >= gravity.first_usec && timestamp <= gravity.last_usec) matched.push_back(&frame);
    }
    if (matched.size() <= limits.requested_frames) selected = matched;
    else for (std::size_t i = 0; i < limits.requested_frames; ++i)
        selected.push_back(matched[i * (matched.size() - 1) / (limits.requested_frames - 1)]);
    std::vector<pdse_floor::FrameResult> fits;
    for (const auto *frame : selected) {
        if (frame->at("points").size() > 65536) throw std::runtime_error("Point cloud exceeds bounded frame size");
        fits.push_back(pdse_floor::fit_frame(frame->at("points").get<std::vector<pdse_gravity::Vector>>(), gravity.up_direction_depth));
        const auto &fit = fits.back();
        result["frames"].push_back({
            {"timestamp_usec", frame->at("timestamp_usec")}, {"accepted", fit.accepted}, {"rejection_reasons", fit.rejection_reasons},
            {"valid_points", fit.valid_points}, {"maximum_band_points", fit.maximum_band_points},
            {"required_band_points", fit.required_band_points}, {"inlier_points", fit.inliers}, {"inlier_ratio", fit.inlier_ratio},
            {"rms_mm", fit.gravity_residual_evaluated ? json(fit.rms_mm) : json(nullptr)},
            {"p95_mm", fit.gravity_residual_evaluated ? json(fit.p95_mm) : json(nullptr)},
            {"normal_difference_degrees", fit.independent_plane_evaluated ? json(fit.normal_difference_degrees) : json(nullptr)}});
    }
    auto summary = pdse_floor::summarize(fits, gravity.up_direction_depth);
    if (selected.empty() || selected.back()->at("timestamp_usec").get<uint64_t>() -
                            selected.front()->at("timestamp_usec").get<uint64_t>() < 4000000) {
        summary.accepted = false;
        summary.rejection_reasons.emplace_back("insufficient_depth_time_coverage");
    }
    result["rejection_reasons"] = summary.rejection_reasons;
    result["quality"] = {{"total_frames", summary.total_frames}, {"accepted_frames", summary.accepted_frames},
                          {"rms_mm", summary.accepted_frames ? json(summary.rms_mm) : json(nullptr)},
                          {"maximum_frame_p95_bound_mm", summary.accepted_frames ? json(summary.p95_upper_bound_mm) : json(nullptr)},
                          {"height_stddev_mm", summary.accepted_frames ? json(summary.height_stddev_mm) : json(nullptr)}};
    if (summary.accepted) {
        result["status"] = "accepted";
        result["plane"] = {{"n", summary.n}, {"p", summary.p_mm}, {"d", summary.d_mm},
                            {"p_unit", "mm"}, {"d_unit", "mm"},
                            {"equation", "n dot x + d = 0; d = -n dot p"}, {"normal_direction", "up"}};
    }
    return result;
}
} // namespace

extern "C" const char *pdse_solve_floor(const char *input) noexcept {
    try { response = solve(json::parse(input)).dump(); }
    catch (const std::exception &error) { response = json{{"error", error.what()}}.dump(); }
    return response.c_str();
}
