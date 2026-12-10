# 3D-PDSE

An independent RGBD analysis core, CLI, and FastAPI service for [3D-VisualPanel](https://github.com/LtePrince/3D-VisualPanel).

## Current Capabilities

- Femto Bolt RGBD recording and interval photography with a shared RGB preview.
- Offline K4ABT CPU/CUDA inference on compatible MKV recordings and complete RGBD photo folders, producing keypoint JSON and separate lossless body masks.
- IMU-assisted floor calibration with saved camera-pose references.
- Single-photo back-surface analysis: calibrated point clouds, surface contours, and an estimated spinal surface line.
- Resource upload/download/deletion, serialized jobs, cancellation, and SSE progress.

The current workflows have been verified with a physical Femto Bolt in the SDK container. Pure RGB inference, real-time human pose analysis, video surface fusion, extended skeletal estimation, and general posture/motion metrics remain planned. See the [functional design](docs/design/features.md) for scope and limitations.

## Requirements

- Linux x86-64 (`amd64`), Docker Engine, and network access for SDK/package downloads during image builds.
- A USB 3.x connection for camera acquisition.
- An NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured on the host for CUDA inference. CPU inference does not require them.
- Sufficient disk space for SDKs, models, recordings, and results.

Commands below use `sudo docker`; omit `sudo` if your account already has Docker access.

## Quick Start

### 1. Build the development image

Run on the host from the **3D-PDSE** repository root. `ACCEPT_EULA=Y` accepts the Microsoft SDK installation agreements.

```bash
sudo docker build \
  --build-arg ACCEPT_EULA=Y \
  --tag pdse-dev:ubuntu20.04 \
  .
```

The image includes the SDKs, isolated Orbbec runtime, Python/API dependencies, and native build tools. Project source is mounted at runtime.

### 2. Create and enter the container

Run from the same host repository directory:

```bash
sudo docker run -it \
  --name pdse-dev \
  --gpus all \
  --mount 'type=bind,source=/dev/bus/usb,target=/dev/bus/usb' \
  --device-cgroup-rule='c 189:* rw' \
  --mount "type=bind,source=$(pwd),target=/workspace/3D-PDSE" \
  --workdir /workspace/3D-PDSE \
  --publish 127.0.0.1:8000:8000 \
  pdse-dev:ubuntu20.04 bash
```

For CPU inference, omit `--gpus all`. For use without a camera, omit the USB mount and device cgroup rule. If the container already exists, use the commands under [Re-enter the container](#re-enter-the-container).

### 3. Build and install the project

Inside the container:

```bash
cd /workspace/3D-PDSE
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
python3 -m pip install -e '.[api]'
```

This builds `build/lib/libpdse_k4a.so` and `build/lib/libpdse_geometry.so` and installs the `pdse` command. For an existing build directory, reuse its CMake generator. Rebuild after native-source changes; source changes do not require rebuilding the SDK image.

### 4. Start the service

In the same container terminal:

```bash
pdse serve --host 0.0.0.0 --port 8000
```

Keep that terminal open. VisualPanel's Next.js server connects through `PDSE_BACKEND_URL`, defaulting to `http://localhost:8000`; its browser uses same-origin API routes. Set resource directory `outputs` in VisualPanel and start the frontend separately using its [README](https://github.com/LtePrince/3D-VisualPanel). Interactive API documentation is at [localhost:8000/docs](http://localhost:8000/docs).

Start the service in the normal Microsoft SDK environment. Camera workers select the isolated Orbbec environment themselves; do not launch `pdse serve` through `orbbec-exec`.

CORS allows `http://localhost:3000` and `http://127.0.0.1:3000` by default. Use repeatable `--origin` options for other frontend origins; `pdse serve --help` lists service options.

### Re-enter the container

On the host, enter a stopped container:

```bash
sudo docker start -ai pdse-dev
```

Or open another shell in a running container:

```bash
sudo docker exec -it -w /workspace/3D-PDSE pdse-dev bash
```

Use `docker run` only to create the container. Rebuilding an image does not update an existing container.

## Basic Usage

### Offline Keypoint Analysis

Inside the container, replace the input path with your RGBD recording:

```bash
pdse offline outputs/videos/recording.mkv \
  --output outputs/json/recording-keypoints.json \
  --device cuda
```

Use `--device cpu` for CPU inference. The same command accepts a complete `outputs/photos/<photo-name>` folder as input. It saves keypoints and a separate `outputs/masks/<source>-masks-<run-id>/` group from one prediction. Existing keypoint output requires explicit `--overwrite`; masks always use a new group.

Use `pdse offline --help` for model, timeout, GPU index, capture limit, and output options. Offline inference uses the normal Microsoft SDK environment and requires no connected camera.

### IMU-assisted floor calibration

In VisualPanel **Calibration**, select **Start camera**, keep the camera fixed with a broad floor patch visible, then select **Calibrate floor (10 s)**. Inspect the accepted n/p/d or rejection reasons, and stop the camera before acquisition. Accepted references are saved under `outputs/calibrations`.

Recalibrate after any camera movement. Inference snapshots the newest accepted floor reference; original model coordinates remain unchanged. See [calibration and display conventions](docs/design/features.md#35-acquisition-and-imu-assisted-floor-calibration).

### RGBD photography

Use VisualPanel **RGBD recording** for video, or enable **Photo mode** for interval photography. Each photo is one complete RGB/depth/IR capture. **Stop photos** retains completed photos. Upload/select photos or MKV files on **RGBD inference** for CPU/CUDA processing.

See the [VisualPanel guide](https://github.com/LtePrince/3D-VisualPanel) for acquisition controls, previews, uploads, and resource actions.

### Photo back-surface analysis

In VisualPanel **Analysis → Photo**, select an inferred, back-facing RGBD photo with matching keypoints/masks and an accepted floor reference, then select **Analyze photo**. The workflow requires one unambiguous tracked person and runs **Masks → Calibrated back point cloud → Surface contours → Estimated spinal surface line**.

Completed stages and diagnostics remain readable after later rejection/cancellation or a service restart. Saved runs use four-stage v2. The line describes visible surface evidence, not vertebral anatomy. See the [surface-analysis design](docs/design/features.md#37-single-photo-back-surface-analysis) and [implementation](docs/impletement/architecture.md#implemented-visualpanel-boundary).

## Data and Resource Paths

The service creates these directories without moving existing files:

```text
outputs/
├── json/          # Keypoint results
├── videos/        # RGBD MKV recordings
├── photos/        # One complete folder per RGBD photo
├── masks/         # Indexed, lossless body-mask groups
├── calibrations/  # Accepted floor references
├── analyses/      # Photo-analysis manifests and stage artifacts
└── .jobs/         # Task logs and private staging/preview files
```

- Paths are interpreted inside the backend container. Relative paths resolve from the PDSE repository root; `--base-dir` or `PDSE_BASE_DIR` can change it. Additional external resource roots require mounts and `--allow-root` options.
- Each photo contains `color.jpg`, `depth.raw`, `infrared.raw`, and `metadata.json`. Preserve the original buffers, row strides, timestamps, checksums, and calibration; incomplete groups cannot be inferred.
- Keypoints retain depth-camera coordinates in mm: X right, Y down, Z forward. Confidence levels are `0=none`, `1=low`, `2=medium`, `3=high`; `no_body`, `partial`, and `missing_depth` are separate states. Floor alignment affects display and derived analysis, not raw keypoint export.
- Masks align to the depth image. Their index maps per-frame body labels to tracking IDs; they remain separate from keypoint JSON.
- Actual deletion is performed by PDSE after path confirmation. Hiding and external references stay in the browser. Resource files persist across service restarts; in-memory job history does not.

## SDK Environment

Versions are pinned in the [Dockerfile](Dockerfile):

| Component | Version |
| --- | --- |
| Azure Kinect Sensor SDK | 1.4.1 |
| Azure Kinect Body Tracking SDK | 1.1.2 |
| Orbbec K4A Wrapper / bundled Orbbec SDK | 1.10.5 / 1.10.28 |

Body Tracking 1.1.2 requires Sensor SDK 1.4.1. The image isolates Orbbec libraries and their C++ runtime from the Microsoft SDK environment. Use `orbbec-exec COMMAND ...` only for standalone camera tools, passing absolute file paths; offline inference and surface analysis use the Microsoft libraries. Active capture must be stopped and reopened after camera disconnection.

The default tracking model is `/usr/bin/dnn_model_2_0_op11.onnx`. Use `--model` for CLI inference or `PDSE_MODEL_PATH` for the service to select another compatible model. Custom native build locations use `PDSE_K4A_LIBRARY` and `PDSE_GEOMETRY_LIBRARY`.

## Tests

From the repository root, run standard-library unit and synthetic workflow tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

HTTP tests additionally need `httpx` and the `api` extra. SDK/camera tests are opt-in. For an SDK recording test inside the container:

```bash
PDSE_TEST_RECORDING=/workspace/3D-PDSE/outputs/videos/recording.mkv \
PDSE_TEST_DEVICE=cuda \
PYTHONPATH=src \
python3 -m unittest discover -s tests -p test_sdk_integration.py -v
```

Camera-test options are documented in [test_sdk_integration.py](tests/test_sdk_integration.py). Run camera and Microsoft playback tests in separate processes with their respective library environments.

## Documentation

- [Functional design](docs/design/features.md) / [Chinese version](docs/design/features_zh.md): current scope, planned features, and acceptance criteria.
- [Architecture](docs/impletement/architecture.md): source structure, algorithms, task/data flow, SDK ownership, and persistence.
- [VisualPanel](https://github.com/LtePrince/3D-VisualPanel): frontend setup and interaction workflows.
- [API reference](http://localhost:8000/docs): resource, job, calibration, and analysis endpoints while the service is running.

## License

This project is licensed under the [MIT License](LICENSE). Microsoft SDKs and other third-party dependencies retain their own licenses.
