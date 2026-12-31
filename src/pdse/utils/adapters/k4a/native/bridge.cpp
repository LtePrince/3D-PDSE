// Small C ABI bridge: the installed SDK headers define all native SDK layouts.
// Python exchanges owned image bytes and JSON, never SDK structure guesses.
#include <k4a/k4a.h>
#include <k4abt.h>
#include <k4arecord/playback.h>
#include <k4arecord/record.h>
#include <nlohmann/json.hpp>
#include <dlfcn.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace {
thread_local std::string error_message;
thread_local std::string json_result;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename F, typename T> T checked(F function, T failure) noexcept {
  try {
    error_message.clear();
    return function();
  } catch (const std::exception &error) {
    error_message = error.what();
  } catch (...) {
    error_message = "Unknown native SDK error";
  }
  return failure;
}

template <typename T, void (*Release)(T)> struct Scoped {
  T value = nullptr;
  ~Scoped() {
    if (value)
      Release(value);
  }
  Scoped() = default;
  Scoped(const Scoped &) = delete;
  Scoped &operator=(const Scoped &) = delete;
};

std::string device_serial(k4a_device_t device) {
  size_t size = 0;
  require(k4a_device_get_serialnum(device, nullptr, &size) ==
              K4A_BUFFER_RESULT_TOO_SMALL && size > 1,
          "Cannot query camera serial number");
  std::vector<char> serial(size);
  require(k4a_device_get_serialnum(device, serial.data(), &size) ==
              K4A_BUFFER_RESULT_SUCCEEDED && size == serial.size() &&
              serial.back() == '\0' && std::strlen(serial.data()) + 1 == size,
          "Cannot read camera serial number");
  return serial.data();
}

k4a_depth_mode_t depth_mode(const std::string &name) {
  if (name == "OFF")
    return K4A_DEPTH_MODE_OFF;
  if (name == "NFOV_2X2BINNED")
    return K4A_DEPTH_MODE_NFOV_2X2BINNED;
  if (name == "NFOV_UNBINNED")
    return K4A_DEPTH_MODE_NFOV_UNBINNED;
  if (name == "WFOV_2X2BINNED")
    return K4A_DEPTH_MODE_WFOV_2X2BINNED;
  if (name == "WFOV_UNBINNED")
    return K4A_DEPTH_MODE_WFOV_UNBINNED;
  if (name == "PASSIVE_IR")
    return K4A_DEPTH_MODE_PASSIVE_IR;
  throw std::runtime_error("Unsupported depth mode: " + name);
}
std::string depth_name(k4a_depth_mode_t mode) {
  switch (mode) {
  case K4A_DEPTH_MODE_OFF:
    return "OFF";
  case K4A_DEPTH_MODE_NFOV_2X2BINNED:
    return "NFOV_2X2BINNED";
  case K4A_DEPTH_MODE_NFOV_UNBINNED:
    return "NFOV_UNBINNED";
  case K4A_DEPTH_MODE_WFOV_2X2BINNED:
    return "WFOV_2X2BINNED";
  case K4A_DEPTH_MODE_WFOV_UNBINNED:
    return "WFOV_UNBINNED";
  case K4A_DEPTH_MODE_PASSIVE_IR:
    return "PASSIVE_IR";
  default:
    throw std::runtime_error("Unknown SDK depth mode");
  }
}
k4a_color_resolution_t color_resolution(const std::string &name) {
  if (name == "OFF")
    return K4A_COLOR_RESOLUTION_OFF;
  if (name == "720p")
    return K4A_COLOR_RESOLUTION_720P;
  if (name == "1080p")
    return K4A_COLOR_RESOLUTION_1080P;
  if (name == "1440p")
    return K4A_COLOR_RESOLUTION_1440P;
  if (name == "1536p")
    return K4A_COLOR_RESOLUTION_1536P;
  if (name == "2160p")
    return K4A_COLOR_RESOLUTION_2160P;
  if (name == "3072p")
    return K4A_COLOR_RESOLUTION_3072P;
  throw std::runtime_error("Unsupported color resolution: " + name);
}
std::string color_name(k4a_color_resolution_t resolution) {
  switch (resolution) {
  case K4A_COLOR_RESOLUTION_OFF:
    return "OFF";
  case K4A_COLOR_RESOLUTION_720P:
    return "720p";
  case K4A_COLOR_RESOLUTION_1080P:
    return "1080p";
  case K4A_COLOR_RESOLUTION_1440P:
    return "1440p";
  case K4A_COLOR_RESOLUTION_1536P:
    return "1536p";
  case K4A_COLOR_RESOLUTION_2160P:
    return "2160p";
  case K4A_COLOR_RESOLUTION_3072P:
    return "3072p";
  default:
    throw std::runtime_error("Unknown SDK color resolution");
  }
}
std::string calibration_text(const std::vector<uint8_t> &bytes) {
  size_t size = bytes.size();
  while (size && bytes[size - 1] == 0)
    --size;
  return std::string(reinterpret_cast<const char *>(bytes.data()), size);
}

struct Source {
  k4a_playback_t playback = nullptr;
  k4a_device_t device = nullptr;
  k4a_capture_t capture = nullptr;
  k4a_record_t recording = nullptr;
  k4a_device_configuration_t config = K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
  bool started = false;
  bool imu_started = false;
  bool restore_exposure = false;
  k4a_color_control_mode_t previous_mode = K4A_COLOR_CONTROL_MODE_AUTO;
  int32_t previous_exposure = 0;
  k4a_calibration_t calibration{};
  k4a_transformation_t transformation = nullptr;
  std::vector<uint8_t> raw_calibration;
  k4a_depth_mode_t depth = K4A_DEPTH_MODE_OFF;
  k4a_color_resolution_t color = K4A_COLOR_RESOLUTION_OFF;
  std::string serial;
  ~Source() {
    if (transformation)
      k4a_transformation_destroy(transformation);
    if (recording)
      k4a_record_close(recording);
    if (capture)
      k4a_capture_release(capture);
    if (playback)
      k4a_playback_close(playback);
    if (device) {
      if (imu_started)
        k4a_device_stop_imu(device);
      if (started)
        k4a_device_stop_cameras(device);
      if (restore_exposure)
        k4a_device_set_color_control(device, K4A_COLOR_CONTROL_EXPOSURE_TIME_ABSOLUTE,
                                     previous_mode, previous_exposure);
      k4a_device_close(device);
    }
  }
};

void configure_sync(Source &source, const json &config, k4a_device_configuration_t &settings) {
  const auto mode = config.value("wired_sync_mode", std::string("standalone"));
  if (mode == "standalone")
    return;
  Dl_info info{};
  require(dladdr(reinterpret_cast<const void *>(&k4a_device_start_cameras), &info) && info.dli_fname &&
              std::string(info.dli_fname).rfind("/opt/orbbec-k4a/lib/", 0) == 0,
          "Wired capture must use the Orbbec SDK environment via orbbec-exec");
  require((mode == "master" || mode == "subordinate") && settings.synchronized_images_only,
          "Wired capture requires an RGBD master or subordinate");
  const int delay = config.at("subordinate_delay_off_master_usec");
  require(mode == "master" ? delay == 0 : (delay >= 160 && delay <= 1000),
          "Invalid subordinate delay");
  settings.wired_sync_mode = mode == "master" ? K4A_WIRED_SYNC_MODE_MASTER : K4A_WIRED_SYNC_MODE_SUBORDINATE;
  settings.subordinate_delay_off_master_usec = delay;
  // Femto Bolt does not implement k4a_device_get_sync_jack. The rig worker
  // requires actual timestamp-matched frames, including from the subordinate.
  const int exposure = config.at("exposure_us");
  require(exposure >= 500 && exposure <= 30000 && exposure % 100 == 0, "Invalid rig exposure");
  require(k4a_device_get_color_control(source.device, K4A_COLOR_CONTROL_EXPOSURE_TIME_ABSOLUTE,
              &source.previous_mode, &source.previous_exposure) == K4A_RESULT_SUCCEEDED,
          "Cannot read current color exposure");
  source.restore_exposure = true;
  require(k4a_device_set_color_control(source.device, K4A_COLOR_CONTROL_EXPOSURE_TIME_ABSOLUTE,
              K4A_COLOR_CONTROL_MODE_MANUAL, exposure) == K4A_RESULT_SUCCEEDED,
          "Cannot configure manual color exposure for wired capture");
}

struct Tracker {
  k4abt_tracker_t handle = nullptr;
  k4a_image_t body_index_map = nullptr;
  uint64_t body_index_timestamp_usec = 0;
  k4a_calibration_t calibration{};
  int timeout_ms = 60000;
  std::string model_path;
  ~Tracker() {
    if (body_index_map)
      k4a_image_release(body_index_map);
    if (handle) {
      k4abt_tracker_shutdown(handle);
      k4abt_tracker_destroy(handle);
    }
  }
};
struct Projection {
  k4a_calibration_t calibration{};
  k4a_transformation_t transformation = nullptr;
  k4a_image_t xyz = nullptr;
  ~Projection() {
    if (xyz) k4a_image_release(xyz);
    if (transformation) k4a_transformation_destroy(transformation);
  }
};
} // namespace

extern "C" {
// This structure is owned by PDSE, not an SDK ABI structure.
struct pdse_image_view {
  const uint8_t *data;
  size_t size;
  int width;
  int height;
  int stride;
  int format;
  uint64_t timestamp_usec;
};

const char *pdse_last_error() { return error_message.c_str(); }
const char *pdse_sdk_version() { return K4ABT_VERSION_STR; }
int pdse_abi_version() { return 3; }

// Additive offline geometry API. No camera or body tracker is opened.
const char *pdse_color_geometry(const char *raw_json, const char *depth, const char *color) {
  return checked([&]() -> const char * {
    k4a_calibration_t calibration{};
    std::string raw(raw_json);
    require(!raw.empty() && depth_mode(depth) != K4A_DEPTH_MODE_OFF &&
                color_resolution(color) != K4A_COLOR_RESOLUTION_OFF,
            "Color geometry requires RGBD calibration");
    require(k4a_calibration_get_from_raw(&raw[0], raw.size() + 1, depth_mode(depth),
                color_resolution(color), &calibration) == K4A_RESULT_SUCCEEDED,
            "Cannot decode camera calibration for color geometry");
    const auto &camera = calibration.color_camera_calibration;
    const auto &p = camera.intrinsics.parameters.param;
    require(camera.intrinsics.type == K4A_CALIBRATION_LENS_DISTORTION_MODEL_BROWN_CONRADY &&
                camera.intrinsics.parameter_count >= 14 && p.codx == 0 && p.cody == 0,
            "Color lens model is incompatible with OpenCV Brown-Conrady distortion");
    const auto &transform = calibration.extrinsics[K4A_CALIBRATION_TYPE_DEPTH][K4A_CALIBRATION_TYPE_COLOR];
    const auto &r = transform.rotation;
    const auto &t = transform.translation;
    json_result = json{
        {"width", camera.resolution_width}, {"height", camera.resolution_height},
        {"matrix", {{p.fx, 0, p.cx}, {0, p.fy, p.cy}, {0, 0, 1}}},
        {"distortion", {p.k1, p.k2, p.p1, p.p2, p.k3, p.k4, p.k5, p.k6}},
        {"depth_to_color", {{"rotation", {{r[0], r[1], r[2]}, {r[3], r[4], r[5]}, {r[6], r[7], r[8]}}},
                            {"translation_mm", {t[0], t[1], t[2]}}}}}.dump();
    return json_result.c_str();
  }, static_cast<const char *>(nullptr));
}

void *pdse_projection_create(const char *raw_json, const char *depth, const char *color) {
  return checked([&]() -> void * {
    auto projection = std::make_unique<Projection>();
    std::string raw(raw_json);
    require(!raw.empty(), "Calibration JSON is empty");
    // Validate the saved source mode, but this private context only projects
    // depth pixels into the depth camera's XYZ frame. Enabling color would also
    // start the SDK's GPU depth/color transform engine, which is unnecessary
    // here and can fail without a graphics context in a headless process.
    color_resolution(color);
    require(k4a_calibration_get_from_raw(&raw[0], raw.size() + 1, depth_mode(depth),
                K4A_COLOR_RESOLUTION_OFF, &projection->calibration) == K4A_RESULT_SUCCEEDED,
            "Cannot decode depth projection calibration");
    projection->transformation = k4a_transformation_create(&projection->calibration);
    require(projection->transformation != nullptr, "Cannot create depth-only projection");
    return projection.release();
  }, static_cast<void *>(nullptr));
}

// The XYZ view is owned by Projection until the next conversion or close.
int pdse_projection_depth_to_xyz(void *handle, const uint8_t *buffer, size_t size,
                                int width, int height, int stride, uint64_t timestamp,
                                pdse_image_view *view) {
  return checked([&]() {
    require(handle && view, "Depth projection is not open");
    auto &projection = *static_cast<Projection *>(handle);
    const auto &camera = projection.calibration.depth_camera_calibration;
    require(width > 0 && height > 0 && width == camera.resolution_width && height == camera.resolution_height,
            "Depth dimensions do not match projection calibration");
    require(buffer && stride >= width * 2 && size == size_t(stride) * height,
            "Invalid depth image buffer");
    Scoped<k4a_image_t, k4a_image_release> depth;
    require(k4a_image_create(K4A_IMAGE_FORMAT_DEPTH16, width, height, stride, &depth.value) == K4A_RESULT_SUCCEEDED,
            "Cannot allocate projection depth image");
    std::memcpy(k4a_image_get_buffer(depth.value), buffer, size);
    if (projection.xyz) k4a_image_release(projection.xyz);
    projection.xyz = nullptr;
    require(k4a_image_create(K4A_IMAGE_FORMAT_CUSTOM, width, height, width * 6, &projection.xyz) == K4A_RESULT_SUCCEEDED,
            "Cannot allocate organized XYZ image");
    require(k4a_transformation_depth_image_to_point_cloud(projection.transformation, depth.value,
                K4A_CALIBRATION_TYPE_DEPTH, projection.xyz) == K4A_RESULT_SUCCEEDED,
            "Offline depth-to-point-cloud conversion failed");
    *view = {k4a_image_get_buffer(projection.xyz), k4a_image_get_size(projection.xyz), width, height,
             k4a_image_get_stride_bytes(projection.xyz), K4A_IMAGE_FORMAT_CUSTOM, timestamp};
    return 0;
  }, -1);
}

void pdse_projection_close(void *handle) { delete static_cast<Projection *>(handle); }

void *pdse_recording_open(const char *path) {
  return checked(
      [&]() -> void * {
        auto source = std::make_unique<Source>();
        require(k4a_playback_open(path, &source->playback) ==
                    K4A_RESULT_SUCCEEDED,
                "Cannot open K4A-compatible MKV recording");
        k4a_record_configuration_t config{};
        require(k4a_playback_get_record_configuration(
                    source->playback, &config) == K4A_RESULT_SUCCEEDED,
                "Cannot read recording configuration");
        require(config.depth_track_enabled, "Recording has no depth track");
        source->depth = config.depth_mode;
        source->color = config.color_resolution;
        size_t size = 0;
        require(k4a_playback_get_raw_calibration(source->playback, nullptr,
                                                 &size) ==
                    K4A_BUFFER_RESULT_TOO_SMALL,
                "Recording has no raw camera calibration");
        source->raw_calibration.resize(size);
        require(k4a_playback_get_raw_calibration(
                    source->playback, source->raw_calibration.data(), &size) ==
                    K4A_BUFFER_RESULT_SUCCEEDED,
                "Cannot read recording calibration");
        source->raw_calibration.resize(size);
        return source.release();
      },
      static_cast<void *>(nullptr));
}

// Enumerate in the same index space used for capture. Open one handle at a
// time to read its identity without starting streams or configuring sync.
const char *pdse_camera_devices() {
  return checked(
      []() -> const char * {
        const uint32_t count = k4a_device_get_installed_count();
        require(count <= 256, "Too many camera devices");
        json devices = json::array();
        for (uint32_t index = 0; index < count; ++index) {
          Scoped<k4a_device_t, k4a_device_close> device;
          require(k4a_device_open(index, &device.value) == K4A_RESULT_SUCCEEDED,
                  "Cannot open a camera for discovery. Check USB access and close other camera apps.");
          const auto serial = device_serial(device.value);
          devices.push_back({{"index", index}, {"serial_number", serial}});
        }
        json_result = json{{"devices", devices}}.dump();
        return json_result.c_str();
      },
      static_cast<const char *>(nullptr));
}

void *pdse_camera_open(const char *settings) {
  return checked(
      [&]() -> void * {
        const auto config = json::parse(settings);
        auto source = std::make_unique<Source>();
        const uint32_t index = config.at("device_index").get<uint32_t>();
        require(index < k4a_device_get_installed_count(),
                "Camera index is unavailable; check USB access and Orbbec "
                "library selection");
        require(k4a_device_open(index, &source->device) == K4A_RESULT_SUCCEEDED,
                "Cannot open camera");
        source->serial = device_serial(source->device);
        const auto requested = config.value("serial_number", std::string());
        require(requested.empty() || requested == source->serial,
                "Camera serial does not match the requested device index. Rescan cameras and check the roles.");
        k4a_device_configuration_t capture_config =
            K4A_DEVICE_CONFIG_INIT_DISABLE_ALL;
        capture_config.color_format = K4A_IMAGE_FORMAT_COLOR_MJPG;
        capture_config.color_resolution =
            color_resolution(config.at("color_resolution").get<std::string>());
        capture_config.depth_mode =
            config.at("mode") == "rgbd"
                ? depth_mode(config.at("depth_mode").get<std::string>())
                : K4A_DEPTH_MODE_OFF;
        const int fps = config.at("fps");
        require(fps == 5 || fps == 15 || fps == 30, "Unsupported frame rate");
        capture_config.camera_fps =
            fps == 5 ? K4A_FRAMES_PER_SECOND_5
                     : (fps == 15 ? K4A_FRAMES_PER_SECOND_15
                                  : K4A_FRAMES_PER_SECOND_30);
        capture_config.synchronized_images_only =
            capture_config.depth_mode != K4A_DEPTH_MODE_OFF;
        configure_sync(*source, config, capture_config);
        source->depth = capture_config.depth_mode;
        source->color = capture_config.color_resolution;
        size_t size = 0;
        require(
            k4a_device_get_raw_calibration(source->device, nullptr, &size) ==
                K4A_BUFFER_RESULT_TOO_SMALL,
            "Cannot query camera calibration");
        source->raw_calibration.resize(size);
        require(k4a_device_get_raw_calibration(
                    source->device, source->raw_calibration.data(), &size) ==
                    K4A_BUFFER_RESULT_SUCCEEDED,
                "Cannot read camera calibration");
        source->raw_calibration.resize(size);
        require(k4a_device_start_cameras(source->device, &capture_config) ==
                    K4A_RESULT_SUCCEEDED,
                "Cannot start requested RGB/RGBD mode; check device "
                "capabilities and USB connection");
        source->started = true;
        source->config = capture_config;
        return source.release();
      },
      static_cast<void *>(nullptr));
}

// Recording and preview consume the same camera capture; no second device open.
int pdse_camera_start_recording(void *handle, const char *path) {
  return checked(
      [&]() -> int {
        auto &source = *static_cast<Source *>(handle);
        require(source.device && source.started, "Camera is not open");
        require(!source.recording, "Camera is already recording");
        require(k4a_record_create(path, source.device, source.config,
                                  &source.recording) == K4A_RESULT_SUCCEEDED,
                "Cannot create RGBD recording");
        require(k4a_record_write_header(source.recording) == K4A_RESULT_SUCCEEDED,
                "Cannot write RGBD recording header");
        return 0;
      },
      -1);
}

int pdse_camera_stop_recording(void *handle) {
  return checked(
      [&]() -> int {
        auto &source = *static_cast<Source *>(handle);
        if (source.recording) {
          const auto status = k4a_record_flush(source.recording);
          k4a_record_close(source.recording);
          source.recording = nullptr;
          require(status == K4A_RESULT_SUCCEEDED, "Cannot flush RGBD recording");
        }
        return 0;
      },
      -1);
}

// Additive opt-in API: ABI 3 recording/playback callers remain compatible.
const char *pdse_camera_start_imu(void *handle) {
  return checked([&]() -> const char * {
    auto &source = *static_cast<Source *>(handle);
    require(source.device && source.started, "Camera is not open");
    require(!source.imu_started, "IMU is already running");
    // ctypes loads this bridge locally. Inspect the functions actually bound to
    // it; RTLD_DEFAULT would miss dependencies in that local loader scope.
    for (const void *symbol : {reinterpret_cast<const void *>(&k4a_device_start_imu),
                               reinterpret_cast<const void *>(&k4a_device_get_imu_sample),
                               reinterpret_cast<const void *>(&k4a_transformation_depth_image_to_point_cloud)}) {
      Dl_info info{};
      require(symbol && dladdr(symbol, &info) && info.dli_fname &&
                  std::string(info.dli_fname).rfind("/opt/orbbec-k4a/lib/", 0) == 0,
              "Calibration must use the Orbbec SDK environment via orbbec-exec");
    }
    require(k4a_device_get_calibration(source.device, source.depth, source.color, &source.calibration) == K4A_RESULT_SUCCEEDED,
            "Cannot read camera/IMU calibration");
    source.transformation = k4a_transformation_create(&source.calibration);
    require(source.transformation != nullptr, "Cannot create point-cloud transformation");
    require(k4a_device_start_imu(source.device) == K4A_RESULT_SUCCEEDED, "Cannot start camera IMU");
    source.imu_started = true;
    const auto &rotation = source.calibration.extrinsics[K4A_CALIBRATION_TYPE_ACCEL][K4A_CALIBRATION_TYPE_DEPTH].rotation;
    json_result = json{{"serial_number", source.serial},
                       {"accel_to_depth_rotation", std::vector<float>(rotation, rotation + 9)}}.dump();
    return json_result.c_str();
  }, static_cast<const char *>(nullptr));
}

const char *pdse_camera_imu_samples(void *handle) {
  return checked([&]() -> const char * {
    auto &source = *static_cast<Source *>(handle);
    require(source.imu_started, "IMU is not running");
    json samples = json::array();
    for (int i = 0; i < 256; ++i) {
      k4a_imu_sample_t sample{};
      const auto status = k4a_device_get_imu_sample(source.device, &sample, 0);
      if (status == K4A_WAIT_RESULT_TIMEOUT) break;
      require(status == K4A_WAIT_RESULT_SUCCEEDED, "IMU acquisition failed");
      samples.push_back({{"acc_timestamp_usec", sample.acc_timestamp_usec}, {"gyro_timestamp_usec", sample.gyro_timestamp_usec},
                         {"acceleration_m_s2", {sample.acc_sample.xyz.x, sample.acc_sample.xyz.y, sample.acc_sample.xyz.z}},
                         {"angular_velocity_rad_s", {sample.gyro_sample.xyz.x, sample.gyro_sample.xyz.y, sample.gyro_sample.xyz.z}}});
    }
    json_result = samples.dump();
    return json_result.c_str();
  }, static_cast<const char *>(nullptr));
}

const char *pdse_camera_point_cloud(void *handle, int step) {
  return checked([&]() -> const char * {
    auto &source = *static_cast<Source *>(handle);
    require(source.transformation && source.capture, "Calibration camera has no capture");
    require(step >= 4 && step <= 16, "Point-cloud step must be 4 to 16 pixels");
    Scoped<k4a_image_t, k4a_image_release> depth, cloud;
    depth.value = k4a_capture_get_depth_image(source.capture);
    require(depth.value != nullptr, "Capture has no depth image");
    const int width = k4a_image_get_width_pixels(depth.value), height = k4a_image_get_height_pixels(depth.value);
    require(width > 0 && height > 0 && width == source.calibration.depth_camera_calibration.resolution_width &&
                height == source.calibration.depth_camera_calibration.resolution_height,
            "Depth dimensions do not match camera calibration");
    require(k4a_image_create(K4A_IMAGE_FORMAT_CUSTOM, width, height, width * 6, &cloud.value) == K4A_RESULT_SUCCEEDED,
            "Cannot allocate XYZ image");
    require(k4a_transformation_depth_image_to_point_cloud(source.transformation, depth.value, K4A_CALIBRATION_TYPE_DEPTH,
                                                         cloud.value) == K4A_RESULT_SUCCEEDED,
            "Depth-to-point-cloud conversion failed");
    const auto *buffer = k4a_image_get_buffer(cloud.value);
    const int stride = k4a_image_get_stride_bytes(cloud.value);
    require(buffer && stride >= width * 6 && k4a_image_get_size(cloud.value) >= size_t(stride) * height,
            "Invalid XYZ image layout");
    json points = json::array();
    for (int y = 0; y < height; y += step) for (int x = 0; x < width; x += step) {
      int16_t xyz[3]{};
      std::memcpy(xyz, buffer + size_t(y) * stride + size_t(x) * 6, sizeof(xyz));
      if (xyz[2] > 0) points.push_back({xyz[0], xyz[1], xyz[2]});
    }
    json_result = json{{"timestamp_usec", k4a_image_get_device_timestamp_usec(depth.value)},
                       {"points", points}, {"pixel_step", step}}.dump();
    return json_result.c_str();
  }, static_cast<const char *>(nullptr));
}

const char *pdse_source_metadata(void *handle) {
  return checked(
      [&]() -> const char * {
        auto &source = *static_cast<Source *>(handle);
        json_result =
            json{{"raw_calibration", calibration_text(source.raw_calibration)},
                 {"depth_mode", depth_name(source.depth)},
                 {"color_resolution", color_name(source.color)},
                 {"serial_number", source.serial},
                 {"wired_sync_mode", source.config.wired_sync_mode == K4A_WIRED_SYNC_MODE_MASTER ? "master" :
                                      source.config.wired_sync_mode == K4A_WIRED_SYNC_MODE_SUBORDINATE ? "subordinate" :
                                      "standalone"},
                 {"subordinate_delay_off_master_usec", source.config.subordinate_delay_off_master_usec}}
                .dump();
        return json_result.c_str();
      },
      static_cast<const char *>(nullptr));
}

// 1 = capture, 0 = recording EOF, 2 = camera timeout, -1 = failure.
int pdse_source_read(void *handle, int timeout_ms) {
  return checked(
      [&]() -> int {
        auto &source = *static_cast<Source *>(handle);
        if (source.capture) {
          k4a_capture_release(source.capture);
          source.capture = nullptr;
        }
        if (source.playback) {
          const auto status =
              k4a_playback_get_next_capture(source.playback, &source.capture);
          if (status == K4A_STREAM_RESULT_EOF)
            return 0;
          require(status == K4A_STREAM_RESULT_SUCCEEDED,
                  "Recording read failed before end of file");
        } else {
          const auto status = k4a_device_get_capture(
              source.device, &source.capture, timeout_ms);
          if (status == K4A_WAIT_RESULT_TIMEOUT)
            return 2;
          require(status == K4A_WAIT_RESULT_SUCCEEDED, "Camera capture failed");
        }
        if (source.recording)
          require(k4a_record_write_capture(source.recording, source.capture) ==
                      K4A_RESULT_SUCCEEDED,
                  "Cannot write RGBD camera capture");
        return 1;
      },
      -1);
}

// The returned buffer remains owned by Source.capture until read/close.
int pdse_source_image(void *handle, int kind, pdse_image_view *view) {
  return checked(
      [&]() -> int {
        auto &source = *static_cast<Source *>(handle);
        require(source.capture != nullptr, "No active capture");
        Scoped<k4a_image_t, k4a_image_release> image;
        if (kind == 0)
          image.value = k4a_capture_get_color_image(source.capture);
        else if (kind == 1)
          image.value = k4a_capture_get_depth_image(source.capture);
        else if (kind == 2)
          image.value = k4a_capture_get_ir_image(source.capture);
        else
          throw std::runtime_error("Unknown image kind");
        if (!image.value)
          return 0;
        *view = {k4a_image_get_buffer(image.value),
                 k4a_image_get_size(image.value),
                 k4a_image_get_width_pixels(image.value),
                 k4a_image_get_height_pixels(image.value),
                 k4a_image_get_stride_bytes(image.value),
                 static_cast<int>(k4a_image_get_format(image.value)),
                 k4a_image_get_device_timestamp_usec(image.value)};
        return 1;
      },
      -1);
}
void pdse_source_close(void *handle) { delete static_cast<Source *>(handle); }

void *pdse_tracker_create(const char *raw_json, const char *depth,
                          const char *color, const char *settings) {
  return checked(
      [&]() -> void * {
        const auto options = json::parse(settings);
        auto tracker = std::make_unique<Tracker>();
        std::string raw(raw_json);
        require(!raw.empty(), "Calibration JSON is empty");
        require(k4a_calibration_get_from_raw(
                    &raw[0], raw.size() + 1, depth_mode(depth),
                    color_resolution(color),
                    &tracker->calibration) == K4A_RESULT_SUCCEEDED,
                "Cannot decode calibration for the selected depth/color modes");
        k4abt_tracker_configuration_t config = K4ABT_TRACKER_CONFIG_DEFAULT;
        const std::string device = options.at("device");
        require(device == "cpu" || device == "cuda",
                "Unsupported tracker device");
        config.processing_mode = device == "cuda"
                                     ? K4ABT_TRACKER_PROCESSING_MODE_GPU_CUDA
                                     : K4ABT_TRACKER_PROCESSING_MODE_CPU;
        config.gpu_device_id = options.at("gpu_device_id");
        tracker->model_path = options.at("model_path").get<std::string>();
        config.model_path = tracker->model_path.c_str();
        tracker->timeout_ms = options.at("timeout_ms");
        require(k4abt_tracker_create(&tracker->calibration, config,
                                     &tracker->handle) == K4A_RESULT_SUCCEEDED,
                "K4ABT initialization failed; check model path, SDK libraries "
                "and requested CPU/CUDA runtime");
        return tracker.release();
      },
      static_cast<void *>(nullptr));
}

const char *pdse_tracker_predict(void *handle, const uint8_t *bytes,
                                 size_t size, int width, int height, int stride,
                                 uint64_t timestamp_usec, const uint8_t *ir_bytes,
                                 size_t ir_size, int ir_stride,
                                 uint64_t ir_timestamp_usec) {
  return checked(
      [&]() -> const char * {
        auto &tracker = *static_cast<Tracker *>(handle);
        // A failed prediction must never leave the preceding frame's mask readable.
        if (tracker.body_index_map)
          k4a_image_release(tracker.body_index_map);
        tracker.body_index_map = nullptr;
        tracker.body_index_timestamp_usec = 0;
        require(width > 0 && height > 0 && stride >= width * 2,
                "Invalid DEPTH16 dimensions or stride");
        require(width == tracker.calibration.depth_camera_calibration
                             .resolution_width &&
                    height == tracker.calibration.depth_camera_calibration
                                  .resolution_height,
                "Depth image dimensions do not match tracker calibration");
        require(bytes && size == static_cast<size_t>(stride) *
                                     static_cast<size_t>(height),
                "DEPTH16 byte count does not match stride and height");
        require(ir_bytes && ir_stride >= width * 2 &&
                    ir_size == static_cast<size_t>(ir_stride) *
                                   static_cast<size_t>(height),
                "IR16 byte count does not match depth dimensions and IR stride");
        Scoped<k4a_image_t, k4a_image_release> infrared;
        Scoped<k4a_image_t, k4a_image_release> depth;
        Scoped<k4a_capture_t, k4a_capture_release> capture;
        Scoped<k4abt_frame_t, k4abt_frame_release> result;
        require(k4a_image_create(K4A_IMAGE_FORMAT_DEPTH16, width, height,
                                 stride, &depth.value) == K4A_RESULT_SUCCEEDED,
                "Cannot allocate depth image");
        std::memcpy(k4a_image_get_buffer(depth.value), bytes, size);
        k4a_image_set_device_timestamp_usec(depth.value, timestamp_usec);
        require(k4a_image_create(K4A_IMAGE_FORMAT_IR16, width, height,
                                 ir_stride, &infrared.value) == K4A_RESULT_SUCCEEDED,
                "Cannot allocate infrared image");
        std::memcpy(k4a_image_get_buffer(infrared.value), ir_bytes, ir_size);
        k4a_image_set_device_timestamp_usec(infrared.value, ir_timestamp_usec);
        require(k4a_capture_create(&capture.value) == K4A_RESULT_SUCCEEDED,
                "Cannot allocate capture");
        k4a_capture_set_depth_image(capture.value, depth.value);
        k4a_capture_set_ir_image(capture.value, infrared.value);
        require(k4abt_tracker_enqueue_capture(tracker.handle, capture.value,
                                              tracker.timeout_ms) ==
                    K4A_WAIT_RESULT_SUCCEEDED,
                "K4ABT enqueue failed or timed out");
        require(k4abt_tracker_pop_result(tracker.handle, &result.value,
                                         tracker.timeout_ms) ==
                    K4A_WAIT_RESULT_SUCCEEDED,
                "K4ABT result failed or timed out");
        json bodies = json::array();
        for (uint32_t i = 0; i < k4abt_frame_get_num_bodies(result.value);
             ++i) {
          k4abt_skeleton_t skeleton{};
          require(k4abt_frame_get_body_skeleton(result.value, i, &skeleton) ==
                      K4A_RESULT_SUCCEEDED,
                  "Cannot read body skeleton");
          json joints = json::array();
          for (int j = 0; j < K4ABT_JOINT_COUNT; ++j) {
            const auto &joint = skeleton.joints[j];
            joints.push_back(
                {{"position",
                  {joint.position.xyz.x, joint.position.xyz.y,
                   joint.position.xyz.z}},
                 {"orientation",
                  {joint.orientation.wxyz.w, joint.orientation.wxyz.x,
                   joint.orientation.wxyz.y, joint.orientation.wxyz.z}},
                 {"confidence", static_cast<int>(joint.confidence_level)}});
          }
          bodies.push_back(
              {{"body_id", k4abt_frame_get_body_id(result.value, i)},
               {"joints", joints}});
        }
        json_result = json{
            {"timestamp_usec",
             k4abt_frame_get_device_timestamp_usec(result.value)},
            {"bodies",
             bodies}}.dump();
        // The returned image owns a reference independent of the body frame.
        tracker.body_index_map = k4abt_frame_get_body_index_map(result.value);
        tracker.body_index_timestamp_usec = k4abt_frame_get_device_timestamp_usec(result.value);
        return json_result.c_str();
      },
      static_cast<const char *>(nullptr));
}
int pdse_tracker_body_index_map(void *handle, pdse_image_view *view) {
  return checked([&]() -> int {
    require(handle && view, "Invalid body-index image request");
    *view = {};
    auto &tracker = *static_cast<Tracker *>(handle);
    const auto image = tracker.body_index_map;
    if (!image)
      return 0;
    const int width = k4a_image_get_width_pixels(image);
    const int height = k4a_image_get_height_pixels(image);
    const int stride = k4a_image_get_stride_bytes(image);
    const auto *buffer = k4a_image_get_buffer(image);
    require(width > 0 && height > 0 && stride >= width && buffer &&
                k4a_image_get_format(image) == K4A_IMAGE_FORMAT_CUSTOM8 &&
                k4a_image_get_size(image) >= size_t(stride) * size_t(height),
            "Invalid K4ABT body-index image layout");
    *view = {buffer, size_t(stride) * size_t(height), width, height, stride,
             K4A_IMAGE_FORMAT_CUSTOM8, tracker.body_index_timestamp_usec};
    return 1;
  }, -1);
}
void pdse_tracker_close(void *handle) { delete static_cast<Tracker *>(handle); }
} // extern C
