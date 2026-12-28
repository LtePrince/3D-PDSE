# 3D-PDSE

An independent RGBD analysis core, CLI, and FastAPI service for [3D-VisualPanel](https://github.com/LtePrince/3D-VisualPanel).

## Current Capabilities

- Femto Bolt RGBD recording and interval photography with a shared RGB preview.
- Offline K4ABT CPU/CUDA inference on compatible MKV recordings and complete RGBD photo folders, producing keypoint JSON and separate lossless body masks.
- IMU-assisted floor calibration with saved camera-pose references.
- Single-photo back-surface analysis: calibrated point clouds, surface contours, and an estimated spinal surface line.
- Resource upload/download/deletion, serialized jobs, cancellation, and SSE progress.
- Single-frame [SKEL fitting](#single-frame-skel-fitting) from saved K4ABT keypoints in the CLI and VisualPanel, with automatic shape estimation, pose fitting, diagnostics and both skeleton and skin meshes.
- [Standing posture measurements](#standing-posture-measurements) from one fitted skeleton in Python or over HTTP.

Camera acquisition and K4ABT inference have been verified with a physical Femto Bolt in the SDK container. Pure RGB inference, real-time human pose analysis, video surface fusion, posture classification and motion metrics remain planned. See the [functional design](docs/design/features.md) for scope and limitations.

## Requirements

- Linux x86-64 (`amd64`), Docker Engine, and network access for SDK/package downloads during image builds.
- A USB 3.x connection for camera acquisition.
- An NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured on the host for CUDA inference and SKEL fitting. CPU K4ABT inference and SKEL input checks can run without a GPU.
- Sufficient disk space for SDKs, models, recordings, and results.

Commands below use `sudo docker`; omit `sudo` if your account already has Docker access.

## Quick Start

### 1. Get the project and SKEL source

Review the [SKEL license](https://skel.is.tue.mpg.de/license.html) before cloning or using SKEL. The project pins the [official SKEL repository](https://github.com/MarilynKeller/SKEL) at commit `771950b9` (v3.0.2) in `third_party/SKEL`. Model weights are obtained separately.

For a new checkout, clone the project and its submodules on the host.

```bash
git clone --recurse-submodules https://github.com/LtePrince/3D-PDSE.git
cd 3D-PDSE
```

For an existing checkout, update the submodules from the repository root after pulling changes.

```bash
git submodule update --init --recursive
git submodule status -- third_party/SKEL
```

### 2. Build the development image

Run on the host from the **3D-PDSE** repository root. `ACCEPT_EULA=Y` accepts the Microsoft SDK installation agreements.

```bash
sudo docker build \
  --build-arg ACCEPT_EULA=Y \
  --tag pdse-dev:skel-cu121 \
  .
```

The image includes the SDKs, isolated Orbbec runtime, native build tools, Python/API dependencies, CUDA PyTorch, NumPy and SciPy. Its Python search path includes `src` and `third_party/SKEL` under `/workspace/3D-PDSE`. The single project mount provides both source trees at runtime. The image build checks the CUDA version of PyTorch. The next step checks access to the GPU.

### 3. Verify GPU access and the SKEL import

Run this temporary container from the host repository root. It needs no weights, USB devices or published ports. Skip the GPU check for CPU-only K4ABT workflows.

```bash
sudo docker run --rm --gpus all \
  --mount "type=bind,source=$PWD,target=/workspace/3D-PDSE,readonly" \
  pdse-dev:skel-cu121 python3 -B -c '
import torch
from skel.skel_model import SKEL
assert torch.cuda.is_available()
assert torch.ones(2, device="cuda").sum().item() == 2
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), SKEL.__name__)'
```

### 4. Create and enter the container

If you are replacing an older `pdse-dev` container, finish any active jobs and stop the service first. The following host commands preserve the old container under a backup name. Skip them for a first installation. Choose another backup name if this one is in use.

```bash
sudo docker stop pdse-dev
sudo docker rename pdse-dev pdse-dev-ubuntu20.04
```

Run from the same host repository directory. The project mount also exposes [local SKEL weights](#single-frame-skel-fitting) added after the container starts.

```bash
sudo docker run -it \
  --name pdse-dev \
  --gpus all \
  --mount 'type=bind,source=/dev/bus/usb,target=/dev/bus/usb' \
  --device-cgroup-rule='c 189:* rw' \
  --mount "type=bind,source=$(pwd),target=/workspace/3D-PDSE" \
  --workdir /workspace/3D-PDSE \
  --publish 127.0.0.1:8000:8000 \
  pdse-dev:skel-cu121 bash
```

For CPU K4ABT inference, omit `--gpus all`. For use without a camera, omit the USB mount and device cgroup rule. If the new container already exists, use the commands under [Re-enter the container](#re-enter-the-container).

### 5. Build and install the project

Inside the container:

```bash
cd /workspace/3D-PDSE
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
python3 -m pip install -e '.[api]'
```

This builds `build/lib/libpdse_k4a.so` and `build/lib/libpdse_geometry.so` and installs the `pdse` command. For an existing build directory, reuse its CMake generator. Rebuild after native-source changes; source changes do not require rebuilding the SDK image.

### 6. Start the service

In the same container terminal:

```bash
pdse serve --host 0.0.0.0 --port 8000
```

Keep that terminal open. VisualPanel's Next.js server connects through `PDSE_BACKEND_URL`, defaulting to `http://localhost:8000`; its browser uses same-origin API routes. Set resource directory `outputs` in VisualPanel and start the frontend separately using its [README](https://github.com/LtePrince/3D-VisualPanel). Interactive API documentation is at [localhost:8000/docs](http://localhost:8000/docs).

Start the service in the normal Microsoft SDK environment. Camera workers select the isolated Orbbec environment themselves; do not launch `pdse serve` through `orbbec-exec`.

After updating the SKEL mapping or result format, stop the running service with Ctrl+C and start it again with the command above. Each fit starts a fresh Python worker. A service still using an older result validator can reject a completed worker output with `Incomplete or invalid skeleton result`. Retry the fit from the saved keypoints after restarting the service.

CORS allows `http://localhost:3000` and `http://127.0.0.1:3000` by default. Use repeatable `--origin` options for other frontend origins; `pdse serve --help` lists service options.

### Re-enter the container

Choose one of the following options on the host.

**Start a stopped container and attach to its shell**

```bash
sudo docker start -ai pdse-dev
```

**Open another shell in a running container**

```bash
sudo docker exec -it -w /workspace/3D-PDSE pdse-dev bash
```

**Restart the container and open a new shell**

Restarting stops the API service and interrupts any active jobs.

```bash
sudo docker restart pdse-dev
sudo docker exec -it -w /workspace/3D-PDSE pdse-dev bash
```

After starting or restarting the container, run the API service inside the container and keep the terminal open.

```bash
pdse serve --host 0.0.0.0 --port 8000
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

### Single-frame SKEL fitting

Use an existing `pdse.keypoints.v1` result from a photo or recording. Inside the container, replace the example path and IDs with values from the JSON. A recording requires a recorded `frame_id`. A frame with multiple people requires a `body_id`. Both may be omitted for a single-person photo.

The pipeline checks the observation before loading SKEL. It requires at least eight of twelve limb positions, including both hips, both shoulders, one knee and one elbow. A reliable head center adds a thirteenth position. Each position requires a valid flag and confidence of at least 2. Additional keypoints and optional SDK orientations can supply angular constraints.

For a fit, obtain trusted weights from the [SKEL download page](https://skel.is.tue.mpg.de/download) under the applicable license. Place the template files under `models/skel/` in the PDSE checkout. Git ignores this directory and the Docker build context excludes it. The running container can read the files immediately through the existing project mount.

The official `skel_models_v1.1.zip` archive contains v1.1.1 weights. To extract just the two templates, run these commands on the host from the project root, replacing the archive path as needed.

```bash
mkdir -p models/skel/v1.1.1
unzip -n -j /path/to/skel_models_v1.1.zip \
  skel_models_v1.1/skel_female.pkl skel_models_v1.1/skel_male.pkl \
  -d models/skel/v1.1.1
```

| Model version | Model directory | Female template | Male template |
| --- | --- | --- | --- |
| 1.1.1 | `models/skel/v1.1.1` | `skel_female.pkl` | `skel_male.pkl` |
| 3.0.2 | `models/skel/v3.0.2` | `skel_female_v3.0.2.pkl` | `skel_male_v3.0.2.pkl` |

Inside the GPU container, choose the template and version explicitly and specify a new output directory. This example uses the female v1.1.1 template.

```bash
INPUT=outputs/json/photo-keypoints.json
python3 -B -m pdse skeleton "$INPUT" \
  --frame-id 91 --body-id 1 \
  --gender female --version 1.1.1 \
  --output outputs/skeletons/photo-91-body-1
```

The CLI defaults to `models/skel/v<version>` and accepts a trusted directory override via `--model-dir`. The same options are available through `python3 -B -m pdse.runtime.skeleton`.

The CLI arguments and HTTP request fields are unchanged. PDSE automatically estimates ten shape coefficients (`betas`) from limb lengths, hip width and less heavily weighted shoulder and torso measurements. The normal range is [−2, 2]. A reliable path from the hip midpoint through the navel, chest and neck to the head adds the `spine_to_head` measurement and allows [−3, 3]. No height or weight input is required. If too few reliable segments remain or estimation fails, the fit uses the selected template with zero coefficients and records the reason in `shape.reason`.

The pose solver holds that shape fixed (`parameters.betas_fixed` is true). It aligns the hips and shoulders and initializes each limb from observed directions. When angular constraints are available, it also tests a whole-body adjustment before the four optimization stages for the root, torso, limbs and full pose. All 46 pose parameters are eligible. Missing or inconsistent observations can leave parameters frozen. For example, a head center alone cannot resolve a head turn. The solver uses compatible SDK orientation axes and directions from landmarks such as the nose and ears. See the [mapping and solver details](docs/impletement/architecture.md#pipeline-and-runtime).

Mapping `k4abt32-skel24.v3` estimates the offset between SDK `HEAD` and SKEL `head` using the nose and reliable pairs of ears or eyes. It accounts for this offset during shape estimation and uses the corrected target for initialization and pose fitting. When landmarks are insufficient or inconsistent, a reliable HEAD still supplies a direct position. **FIT QUALITY** reports corrected head errors and shows the raw joint distance separately when a correction was applied. Refit a saved observation to use the new mapping.

Each new output directory contains `result.json` (`pdse.skeleton.v2`), `skeleton.obj` and `skin.obj`. The service also reads existing `pdse.skeleton.v1` results. The JSON preserves the selected observation, input SHA-256, template identity, 24 fitted joints and their orientations, topology, solver parameters and diagnostics. Joint positions and mesh vertices use depth-camera millimeters. Any floor reference is preserved for display. Existing output paths are protected against overwrite.

Check `shape.source`, the stage termination reasons and warnings even when a run completes. Position errors compare the same targets before and after pose optimization. Angular errors are reported separately in degrees. The warning `initial_joint_positions_retained` means the optimizer would have increased the weighted position RMSE. PDSE kept the initial constrained joint centers and may have retained improved head, wrist or foot rotations. A single frame can support several plausible shapes and poses. Small residuals measure agreement with the SDK and cannot establish anatomical accuracy.

#### Standing posture measurements

Choose a complete saved fit of a standing subject. The analysis uses the embedded floor calibration and leaves the fit unchanged. It requires neither the original capture nor the model weights.

With the service running, use `GET /api/v1/skeletons?directory=outputs` to find the fit by `source_file`, `input_type`, frame and body. Pass its `id` as `skeleton_id` in the same directory. The service returns the report with a top-level `skeleton_id` without starting a job or saving a new file.

```bash
curl --get 'http://localhost:8000/api/v1/analyses/posture' \
  --data-urlencode 'skeleton_id=photo-91-body-1' --data-urlencode 'directory=outputs'
```

To compute the same measurements locally, run this standard-library Python example from the repository root.

```bash
PYTHONPATH=src python3 -B - <<'PY'
import json
from pathlib import Path
from pdse.analysis.posture import analyze_posture
from pdse.utils.storage.skeleton import read_skeleton_result

fit = read_skeleton_result(Path("outputs/skeletons/photo-91-body-1"))
print(json.dumps(analyze_posture(fit), indent=2, allow_nan=False))
PY
```

The `pdse.posture.v1` report contains four groups under `metrics`. For shoulders and hips, positive values mean the subject's left joint centre is higher. Trunk lean is positive to the subject's left or forward. Head offset is positive forward from the shoulder midpoint. Field names include units in millimetres or degrees.

Check each group's `status`, `reason` and the report's `fit_warnings`. Missing evidence produces `values: null`. A fit without an accepted floor reference cannot support these measurements. Head offset also requires a landmark-corrected head constraint. See [measurement definitions and limitations](docs/design/features.md#34-posture-and-bending-analysis).

#### Fitting and reviewing results in VisualPanel

Start the [service](#6-start-the-service) in the GPU container. In **Skeleton display**, open a photo or pause a recording at the desired frame. Under **SKEL FIT**, confirm **Body**, **Version** and **Gender**, then select **Fit skeleton**. Wait for any other active job to finish before starting a fit. Cancelled and failed tasks publish no result.

By default the service saves each fit in `outputs/skeletons/<capture>-skeleton-<short-id>/`. The capture name comes from the original photo directory or the recording filename without `.mkv`. The short ID is the first eight hexadecimal characters of the job ID. For example, fitting `walk-31049b59.mkv` can produce `walk-31049b59-skeleton-08d85567/`. CLI runs keep the directory supplied via `--output`.

**SKELETON FILES** lists complete, accessible fits under the selected resource directory’s `skeletons/` folder, newest first, with the frame, body, gender and model version below each directory name. JSON exports use that name with a `.json` extension. Opening a saved fit requires read access to its three files and works after a service restart, even without the original input or weights.

After fitting or opening a saved result, select **FIT QUALITY** in the left sidebar. The button shows the final position RMSE. The dialog compares joint errors, reports shoulder width and midpoint errors, and shows the shape estimate, angular constraints, optimization stages and the initial and final pose parameters with any freeze reasons. Older results show the diagnostics they recorded.

| API under `/api/v1` | Contract |
| --- | --- |
| `GET /capabilities` | `skeleton.templates` reports available local files. CUDA execution is checked at fit time. |
| `GET /resources/file?path=…&fingerprint=sha256` | Returns original keypoint JSON bytes and the quoted SHA256 in `ETag`. |
| `POST /jobs/skeleton` | Send `path`, `keypoints_sha256` (unquoted digest), integer `frame_id` and `body_id`, `gender` and `version`. The service chooses the model and output directories. |
| `GET /jobs/events`, `GET /jobs/{id}`, `POST /jobs/{id}/stop` | Follow progress, inspect completion or cancel. A completed job supplies `skeleton_id`. |
| `GET /resources/rgb/preview` | Returns the original JPEG when the photo or MKV `path`, `frame_id`, `timestamp_usec` and `camera_calibration_id` match. |
| `GET /skeletons` | Lists saved fits with optional `keypoints_sha256`, `frame_id`, `body_id` filters. Each item includes the directory name as `id`, the original `source_file` and its `input_type`. |
| `GET /skeletons/file?id=…&artifact=…` | Reads `result.json` (default), `skeleton.obj` or `skin.obj` from one complete run. |
| `GET /analyses/posture?skeleton_id=…&directory=outputs` | Returns an uncached `pdse.posture.v1` report for one complete v1 or v2 fit. |

For a fingerprint request and fit submission, use the absolute resource path returned by the service or a path relative to the selected resource directory, such as `json/photo-keypoints.json`. The service checks the selected file at submission and before publishing. If it changes, use **Refresh** in **Skeleton display**, check the frame and person, then retry.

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
├── skeletons/     # One result.json and two OBJ files per saved fit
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
| PyTorch / CUDA build | 2.4.1+cu121 / 12.1 |
| NumPy / SciPy | 1.24.4 / 1.10.1 |

Body Tracking 1.1.2 requires Sensor SDK 1.4.1. The image isolates Orbbec libraries and their C++ runtime from the Microsoft SDK environment. Use `orbbec-exec COMMAND ...` only for standalone camera tools, passing absolute file paths; offline inference and surface analysis use the Microsoft libraries. Active capture must be stopped and reopened after camera disconnection.

The default tracking model is `/usr/bin/dnn_model_2_0_op11.onnx`. Use `--model` for CLI inference or `PDSE_MODEL_PATH` for the service to select another compatible model. Custom native build locations use `PDSE_K4A_LIBRARY` and `PDSE_GEOMETRY_LIBRARY`.

## Tests

Inside the container, run the standard-library unit and synthetic workflow tests from the repository root. The image already sets `PYTHONPATH`.

```bash
python3 -B -m unittest discover -s tests -v
```

For local tests without a GPU or model dependencies, use a separate host environment. Run from the repository root with Python 3.8 or newer. Skip the first command if the environment already exists.

```bash
python3 -m venv --without-pip .venv
PYTHONPATH=src:third_party/SKEL .venv/bin/python -B -m unittest discover -s tests -p 'test_skel*.py' -v
PYTHONPATH=src:tests .venv/bin/python -B -m unittest -v test_keypoints test_offline test_back_analysis.GeometryTests test_posture
```

Tests that need numerical dependencies skip when those packages are absent. The SKEL integration tests are opt-in. To enable synthetic pose recovery, numerical failure handling and a real photo fit, run inside the GPU container with local weights in the directory above. Set `INPUT` and the IDs as in the fitting example. These tests write temporary results.

```bash
PDSE_TEST_SKEL_DIR=models/skel/v1.1.1 \
PDSE_TEST_SKEL_GENDER=female \
PDSE_TEST_SKEL_VERSION=1.1.1 \
PDSE_TEST_SKEL_INPUT="$INPUT" \
PDSE_TEST_SKEL_FRAME_ID=91 \
PDSE_TEST_SKEL_BODY_ID=1 \
python3 -B -m unittest discover -s tests -p 'test_skel*.py' -v
```

HTTP tests additionally need `httpx` and the `api` extra. SDK/camera tests are opt-in. For an SDK recording test inside the container:

```bash
PDSE_TEST_RECORDING=/workspace/3D-PDSE/outputs/videos/recording.mkv \
PDSE_TEST_DEVICE=cuda \
python3 -m unittest discover -s tests -p test_sdk_integration.py -v
```

Camera-test options are documented in [test_sdk_integration.py](tests/test_sdk_integration.py). Run camera and Microsoft playback tests in separate processes with their respective library environments.

## Documentation

- [Functional design](docs/design/features.md) / [Chinese version](docs/design/features_zh.md): current scope, planned features, and acceptance criteria.
- [Architecture](docs/impletement/architecture.md): source structure, algorithms, task/data flow, SDK ownership, and persistence.
- [VisualPanel](https://github.com/LtePrince/3D-VisualPanel): frontend setup and interaction workflows.
- [API reference](http://localhost:8000/docs): resource, job, calibration, and analysis endpoints while the service is running.

## License

PDSE is licensed under the [MIT License](LICENSE). Microsoft SDKs and other third-party dependencies retain their own licenses. The SKEL source and weights are subject to the separate [SKEL license](https://skel.is.tue.mpg.de/license.html). Keep the weights local and exclude them from Git commits and distributed images.
