# 3D-PDSE

An independent RGBD analysis core, CLI, and FastAPI service for [3D-VisualPanel](https://github.com/LtePrince/3D-VisualPanel).

## Current Capabilities

- Femto Bolt RGBD recording and interval photography with a shared RGB preview.
- [Dual-camera capture and calibration](#dual-camera-capture-and-calibration) for two wired Femto Bolts on one host, including live RGB and aligned point-cloud previews, synchronized RGBD photo pairs, a printable ChArUco target, extrinsics and point-cloud overlap checks.
- Offline K4ABT CPU/CUDA inference on compatible MKV recordings, RGBD photo folders and [calibrated dual-camera sessions](#dual-camera-keypoint-inference). Two-camera inference associates people and fuses joints in the master depth frame.
- IMU-assisted floor calibration with saved camera-pose references.
- Single-photo back-surface analysis: calibrated point clouds, surface contours, and an estimated spinal surface line.
- Resource upload/download/deletion, serialized jobs, cancellation, and SSE progress.
- Single-frame [SKEL fitting](#single-frame-skel-fitting) from saved K4ABT keypoints in the CLI and VisualPanel, with automatic shape estimation, optional local point cloud refinement, diagnostics and both skeleton and skin meshes.
- [Standing posture measurements](#standing-posture-measurements) from one fitted skeleton in Python or over HTTP.

Single-camera acquisition and K4ABT inference have been verified with a physical Femto Bolt in the SDK container. Live RGB preview and timestamp pairing have been exercised on two wired Femto Bolts. Board calibration and overlap metrics still need physical validation. Pure RGB inference, real-time human pose analysis, video surface fusion, posture classification and motion metrics remain planned. See the [functional design](docs/design/features.md) for scope and limitations.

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

The image includes the SDKs, isolated Orbbec runtime, native build tools, Python/API dependencies, CUDA PyTorch, NumPy, SciPy and headless OpenCV with ChArUco support. Its Python search path includes `src` and `third_party/SKEL` under `/workspace/3D-PDSE`. The single project mount provides both source trees at runtime. The image build checks the CUDA version of PyTorch. The next step checks access to the GPU.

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
python3 -m pip install -e '.[api,rig]'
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

### Dual-camera keypoint inference

Select a **DUAL** session in VisualPanel’s existing inference list or supply its whole directory to `pdse offline`. The session must have a linked calibration that matches both devices and stream modes. Use the normal Microsoft SDK environment with the `rig` dependencies. Calibration and capture do not need to run again.

```bash
pdse offline outputs/videos/walk_dual_1080p_NFOV_UNBINNED_15fps-12345678 \
  --output outputs/json/walk-keypoints.json --device cuda --max-frames 30
```

Replace the example path with the session on disk. The limit counts synchronized pairs and can be omitted. The same command accepts `outputs/photos/<session>`. Keep results outside the session. The panel and HTTP service support keypoint JSON up to 50 MB. A long recording or several people can require a smaller pair limit.

The default `kinematic` strategy combines torso joints by confidence. For each matched person it selects A, B or a blend separately for the head and each limb, using joint confidence and bone length consistency. Photo pairs are independent, even in an interval series. For video, the solver also considers motion and source changes over consecutive matches of the same two tracking IDs. A missing or ambiguous match, a change in either ID, or an A timestamp that fails to advance or jumps more than 500 ms starts a new segment.

For a per-joint confidence baseline, rerun the same input and pair limit with `--fusion-strategy confidence` and a different output filename. For `POST /api/v1/jobs/inference`, send the session path from the resource list and optionally set `"fusion_strategy": "confidence"` or `"fusion_strategy": "kinematic"`. Progress counts synchronized pairs. This option has no effect on single-camera inference.

Two K4ABT trackers produce one keypoint JSON and two lossless mask groups, one per camera. The second mask directory has the suffix `-b`. The fused joints use the master camera’s depth coordinates. The viewer keeps the master camera at the origin and aligns the joints and grid to the embedded floor when available. Use A’s original frame and body IDs when fitting a skeleton. This stage fuses SDK keypoints only. It does not fit a mesh to depth data or impose foot contact.

Check `processing.fusion_strategy` and `summary.pairs_with_matches` in the JSON. Each frame preserves the raw observations in `views.a` and `views.b`. Ambiguous or unmatched A bodies keep their original joints. B-only bodies remain in `views.b`. Under `frames[].association.bodies[]`, matched `kinematic` entries add `chain_sources` (`a`, `b` or `both`) and `uncertain_chains`. Joints beyond an uncertain chain’s anchor have at most low confidence. Match counts describe coverage. Measuring accuracy requires independent reference data.

### Single-frame SKEL fitting

Use an existing `pdse.keypoints.v1` result from a photo or recording. Inside the container, replace the example path and IDs with values from the JSON. A recording requires a recorded `frame_id`. A frame with multiple people requires a `body_id`. Both may be omitted for a single-person photo.

Single- and dual-camera inputs use the same single-frame solver. For dual results, select the fused person in `frames[].bodies` using camera A’s recorded `frame_id` and `body_id`. Both strategies reuse the saved observation without repeating fusion. The fit retains `input.rig`, `input.pair_index` and the embedded floor reference for preview.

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
  --fit-strategy keypoints --gender female --version 1.1.1 \
  --output outputs/skeletons/photo-91-body-1
```

The default `keypoints` strategy needs only the saved JSON and model. To refine the same observation against measured depth, rerun with `--fit-strategy local_point_cloud` and a new output directory. No previous fit is required. The optional `--resource-root outputs` selects the media and mask library. By default PDSE uses the parent of `json/`.

Local refinement requires SciPy and the native Microsoft K4A adapter. Keep the original photo or recording under `photos/` or `videos/`, and the depth masks from the same inference run under `masks/`. For a dual session keep the entire session and its linked calibration. A matched person uses A and B with their own mask labels. An unmatched or ambiguous person uses A alone.

The CLI defaults to `models/skel/v<version>` and accepts a trusted directory override via `--model-dir`. The same options are available through `python3 -B -m pdse.runtime.skeleton`.

PDSE automatically estimates ten shape coefficients (`betas`) from limb lengths, hip width and less heavily weighted shoulder and torso measurements. The normal range is [−2, 2]. A reliable path from the hip midpoint through the navel, chest and neck to the head adds the `spine_to_head` measurement and allows [−3, 3]. No height or weight input is required. If too few reliable segments remain or estimation fails, the fit uses the selected template with zero coefficients and records the reason in `shape.reason`.

The pose solver holds that shape fixed (`parameters.betas_fixed` is true). It aligns the hips and shoulders and initializes each limb from observed directions. When angular constraints are available, it also tests a whole-body adjustment before the four optimization stages for the root, torso, limbs and full pose. All 46 pose parameters are eligible. Missing or inconsistent observations can leave parameters frozen. For example, a head center alone cannot resolve a head turn. The solver uses compatible SDK orientation axes and directions from landmarks such as the nose and ears. See the [mapping and solver details](docs/impletement/architecture.md#pipeline-and-runtime).

Mapping `k4abt32-skel24.v3` estimates the offset between SDK `HEAD` and SKEL `head` using the nose and reliable pairs of ears or eyes. It accounts for this offset during shape estimation and uses the corrected target for initialization and pose fitting. When landmarks are insufficient or inconsistent, a reliable HEAD still supplies a direct position. **FIT QUALITY** reports corrected head errors and shows the raw joint distance separately when a correction was applied. Refit a saved observation to use the new mapping.

Each new output directory contains `result.json` (`pdse.skeleton.v2`), `skeleton.obj` and `skin.obj`. The service also reads existing `pdse.skeleton.v1` results. The JSON records `fit_strategy` at the top level and preserves the selected observation, input SHA-256, template identity, 24 fitted joints and their orientations, topology, solver parameters and diagnostics. Joint positions and mesh vertices use depth-camera millimeters. Any floor reference is preserved for display. Existing output paths are protected against overwrite.

Local refinement holds `betas` fixed and adjusts pose and translation. Missing or mismatched inputs and insufficient initial surface overlap fail the fit. If no refinement step passes the surface and joint checks, PDSE keeps the keypoint fit and records `keypoint_fit_retained`. Check `quality.surface` for the decision, contributing cameras, correspondence counts and point-to-plane RMSE by region. Compare `quality.surface.keypoint_rmse_mm` with `quality.after.weighted_rmse_mm` for weighted joint error before and after refinement.

Check `shape.source`, the stage termination reasons and warnings even when a run completes. Position errors compare the same targets before and after pose optimization. Angular errors are reported separately in degrees. During the keypoint stage, `initial_joint_positions_retained` means the optimizer would have increased the weighted position RMSE. PDSE kept the initial constrained joint centers and may have retained improved head, wrist or foot rotations. A single frame can support several plausible shapes and poses. Small joint or surface residuals cannot establish anatomical accuracy.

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

Start the [service](#6-start-the-service) in the GPU container. In **Skeleton display**, open a photo or pause a recording at the desired frame. Under **SKEL FIT**, choose **Keypoints** or **Local point cloud** under **Strategy**, confirm **Body**, **Version** and **Gender**, then select **Fit skeleton**. Wait for any other active job to finish before starting a fit. Cancelled and failed tasks publish no result. **Direct depth fitting** remains disabled.

By default the service saves each fit in `outputs/skeletons/<capture>-skeleton-<short-id>/`. The capture name comes from the original photo directory or the recording filename without `.mkv`. The short ID is the first eight hexadecimal characters of the job ID. For example, fitting `walk-31049b59.mkv` can produce `walk-31049b59-skeleton-08d85567/`. CLI runs keep the directory supplied via `--output`.

**SKELETON FILES** lists complete, accessible fits under the selected resource directory’s `skeletons/` folder, newest first, with the frame, body, gender and model version below each directory name. JSON exports use that name with a `.json` extension. Opening a saved fit requires read access to its three files and works after a service restart, even without the original input or weights.

To inspect the measured surface, select a person in a photo or paused recording. Enable **Point cloud A** or **Point cloud B** (dual only) in **DISPLAY LAYERS**. These optional previews require the original media and matching masks. Visibility does not change the fitting strategy.

After fitting or opening a saved result, select **FIT QUALITY** in the left sidebar. The button shows the final position RMSE. The dialog compares joint errors, reports shoulder width and midpoint errors, and shows the shape estimate, angular constraints, optimization stages and the initial and final pose parameters with any freeze reasons. Older results show the diagnostics they recorded.

| API under `/api/v1` | Contract |
| --- | --- |
| `GET /capabilities` | `skeleton.templates` reports available local files. CUDA execution is checked at fit time. |
| `GET /resources/file?path=…&fingerprint=sha256` | Returns original keypoint JSON bytes and the quoted SHA256 in `ETag`. |
| `POST /jobs/skeleton` | Send `path`, `keypoints_sha256` (unquoted digest), integer `frame_id` and `body_id`, `gender` and `version`. Optional `fit_strategy` accepts `keypoints` (default) or `local_point_cloud`. The service chooses the model and output directories. |
| `GET /jobs/events`, `GET /jobs/{id}`, `POST /jobs/{id}/stop` | Follow progress, inspect completion or cancel. The job reports `fit_strategy` and supplies `skeleton_id` on completion. |
| `GET /resources/rgb/preview` | Returns the original JPEG when the photo or MKV `path`, `frame_id`, `timestamp_usec` and `camera_calibration_id` match. |
| `GET /skeletons/point-cloud` | Supply the keypoint JSON `path`, unquoted `keypoints_sha256`, `frame_id`, `body_id` and optional `directory` (default `outputs`). Returns flat XYZ `points_mm` in A’s depth frame for `views.a` and matched `views.b`, up to 18,000 points per view. |
| `GET /skeletons` | Lists saved fits with optional `keypoints_sha256`, `frame_id`, `body_id` filters. Each item includes the directory name as `id`, `source_file`, `input_type` and `fit_strategy`. |
| `GET /skeletons/file?id=…&artifact=…` | Reads `result.json` (default), `skeleton.obj` or `skin.obj` from one complete run. |
| `GET /analyses/posture?skeleton_id=…&directory=outputs` | Returns an uncached `pdse.posture.v1` report for one complete v1 or v2 fit. |

For a fingerprint request and fit submission, use the absolute resource path returned by the service or a path relative to the selected resource directory, such as `json/photo-keypoints.json`. The service checks the selected file at submission and before publishing. If it changes, use **Refresh** in **Skeleton display**, check the frame and person, then retry.

### IMU-assisted floor calibration

In VisualPanel **Calibration**, select **Start camera**, keep the camera fixed with a broad floor patch visible, then select **Calibrate floor (10 s)**. Inspect the accepted n/p/d or rejection reasons, and stop the camera before acquisition. Accepted references are saved under `outputs/calibrations`.

Recalibrate after any camera movement. Inference snapshots the newest accepted floor reference; original model coordinates remain unchanged. See [calibration and display conventions](docs/design/features.md#35-acquisition-and-imu-assisted-floor-calibration).

### RGBD photography

Use VisualPanel **RGBD recording** for video, or enable **Photo mode** for interval photography. Each photo is one complete RGB/depth/IR capture. **Stop photos** retains completed photos. Upload/select photos or MKV files on **RGBD inference** for CPU/CUDA processing.

See the [VisualPanel guide](https://github.com/LtePrince/3D-VisualPanel) for acquisition controls, previews, uploads, and resource actions.

### Dual-camera capture and calibration

Use **Calibration → Dual camera** in VisualPanel to check frame pairing, capture a board sequence, estimate camera extrinsics and inspect the aligned point clouds alongside both RGB feeds. Quantitative point-cloud overlap checks are available through the PDSE API. The workflow runs independently of the single-camera floor session, K4ABT and SKEL. Use **RGBD recording → Dual** for recordings or photos of a subject. Run [dual-camera inference](#dual-camera-keypoint-inference) on the recorded session to fuse keypoints.

#### Update an existing container

Reuse the development container with the repository and USB bus mounted. Leveling during extrinsic calibration uses the same geometry library as single-camera floor calibration. If `.[api,rig]` is already installed, stop the API, build the native libraries and restart the service in the container.

```bash
cd /workspace/3D-PDSE
cmake --build build --target pdse_k4a pdse_geometry
pdse serve --host 0.0.0.0 --port 8000
```

For an older container missing the rig dependencies, run `python3 -m pip install -e '.[api,rig]'` in the project directory before rebuilding. The Dockerfile includes OpenCV for fresh builds. For a new build directory follow [step 5](#5-build-and-install-the-project) first. Leave the service in its standard environment. The discovery and capture workers select the isolated Orbbec environment themselves.

To check discovery from the host while the cameras are idle, run `curl http://localhost:8000/api/v1/rigs/devices`. The response lists each camera’s SDK index and serial number. The scan opens the devices briefly without starting their streams.

For board calibration, you can also check the OpenCV detector and native color geometry support inside the container.

```bash
python3 -c 'import cv2; from pdse.utils.adapters.k4a._native import NativeLibrary; assert hasattr(cv2.aruco, "CharucoDetector"); assert NativeLibrary().lib.pdse_color_geometry; print(cv2.__version__)'
```

#### Preview and check frame pairing

1. Fix both cameras on stable mounts and connect both USB 3 links to the same host. Follow the [Femto Bolt wired synchronization guide](https://doc.orbbec.com/documentation/Orbbec%20Femto%20Bolt%20Documentation/Synchronize%20Multiple%20Femto%20Bolt%20Devices) for the sync hub and cables. Use separate USB controllers if bandwidth is limited.
2. Open **Calibration → Dual camera** to scan for cameras. The master (A) and subordinate (B) dropdowns above **Start camera** show the SDK index and serial number. The page preselects the first two distinct devices. Check them against the wiring and use **Swap roles** if reversed. Each dropdown disables the other role’s camera. Starting requires two distinct devices.
   The top right of **RGB preview** shows VisualPanel’s fixed 1080p color resolution, `NFOV_UNBINNED` depth mode, 15 FPS and ±1000 µs skew tolerance even before startup. **Camera and sync settings** lets you adjust only **Exposure** (default 8,000 µs) and **B delay** (default 160 µs).
3. Select **Start camera** and allow several seconds for both streams to start. Check the two RGB views and pairing status. For both depth and color, the signed skew is B’s device timestamp minus A’s device timestamp minus the B delay, in µs. Both RGB feeds can appear while synchronization is pending. If pairing fails, check the roles, sync cables and B delay. Read the job log in `outputs/.jobs/` from the container shell.
4. **Point cloud preview** stays below **RGB preview**. Live points appear automatically once PDSE has matching extrinsics and valid synchronized depth data from both cameras. Keep the preview running for board capture or select **Stop camera** to release both devices. Leaving this view stops a preview opened there. Preview alone saves no sequence and ends after ten minutes.

The page scans again after preview stops. If you change USB connections while idle, select **Rescan cameras**. Roles follow the serial numbers of connected devices even when their SDK indices change.

If the job log reports `UVC_ERROR_NO_MEM`, stop the preview and check the Linux **host** USB buffer limit. For a low limit such as 16 MB, [Orbbec’s multi-camera FAQ](https://github.com/orbbec/OrbbecSDK_v2/blob/main/docs/FAQ.md) recommends trying 128 MB. Run these commands on the host outside Docker, then restart the preview. The change lasts until the next host reboot.

```bash
cat /sys/module/usbcore/parameters/usbfs_memory_mb
echo 128 | sudo tee /sys/module/usbcore/parameters/usbfs_memory_mb
```

#### Leveling during extrinsic calibration

**Calibrate sequence** also measures level when the selected master A matches the board sequence’s master serial number. Keep A fixed with a broad patch of floor visible for about 10 seconds while PDSE samples its IMU and depth data. If the mounts have stayed fixed, you can reuse a saved board sequence.

PDSE saves a valid `level` only in the new extrinsic calibration result. The board sequence and single-camera floor history stay unchanged. **Start camera** uses the latest matching extrinsics and any level saved with them. Opening the cameras takes no new level measurement.

- `floor` levels both clouds with +Y down and draws the measured floor grid.
- `gravity` uses the IMU to correct tilt without a floor height or grid.
- If leveling is unavailable, the preview indicates that the clouds remain in camera A coordinates. Extrinsic calibration can still succeed.

Leveling affects only the display. Both point sets remain in camera A coordinates. The initial view and **Reset view** use **Front**.

#### Capture and calibrate in VisualPanel

1. In **Board capture**, download **ChArUco PDF** and print the 7 × 5 target on A4 landscape at actual size. Mount it flat and measure the printed square size. Keep both cameras fixed.
2. Set **Sequence name** (default `dual`), **Pair count** (5–40, default 12) and **Interval / s** (default 2). When the selected cameras show **PAIRED**, select **Capture RGBD pairs**. Hold the board still in both views for each shot and vary its tilt, distance and position between shots.
3. Capture uses the same open cameras and continues if you navigate away. **Stop camera** ends it early and preserves completed pairs. At least five usable pairs are required for calibration.
4. Once idle, select the saved **Board sequence** under **Extrinsic calibration**. Enter the actual **Measured square / mm** (default 35), then select **Calibrate sequence**. You can follow progress or cancel. Review the reprojection RMS in pixels, baseline in mm and used and rejected pair counts. Download the saved calibration via **Extrinsics JSON**.
5. After a calibration submitted on this page succeeds, VisualPanel rescans the cameras. Preview starts automatically with the previous settings if the selected serial numbers match the board sequence in A/B order. The cameras stay off if the pair differs, calibration fails or is cancelled, or you leave the page. Browsing history alone never starts preview. Use **Start camera** for manual startup.
6. PDSE loads the newest matching calibration. Inspect the live clouds while both RGB feeds remain visible. The legend identifies **A · Master** and **B · Subordinate**. **Live clouds** filters the points to **A and B**, **A only** or **B only**. Orbit the view, choose a preset or select **Reset view**. Recalibrate after moving either camera.

#### Record a subject with two cameras

1. Stop the calibration preview before recording. Open **RGBD recording**, select **Dual** and verify the master and subordinate serial numbers against the sync wiring. Keep the camera mounts fixed. The default 1080p color, `NFOV_UNBINNED` depth and 15 FPS match the calibration panel.
2. Select **Video** and set a duration, or **Photo** and set an interval and pair count. The paired RGB preview shows corrected depth and color skew. Startup counts toward video duration. **Stop & save recording** flushes both tracks. **Stop photos** preserves finished pairs.
3. Inspect the output path and calibration ID in **Jobs**. PDSE links the newest valid calibration available at job start with matching ordered serials and factory calibration IDs. This includes the color and depth modes. With no match, `calibration_id` is `null` and raw capture still works. Recording never measures level or transforms the buffers.

The API accepts `POST /api/v1/jobs/rig-recording` with `duration` (1–3600 seconds), or `POST /api/v1/jobs/rig-photo` with `count` (1–1000) and `delay` (0–300 seconds). Both accept a display `name`, require `master_serial` and `subordinate_serial`, and take the same indices and stream settings as preview. Obtain the index and serial pairs from `GET /api/v1/rigs/devices`. The service determines the calibration ID. Retrieve published sessions from `GET /api/v1/rigs` under `recordings` and `photos`.

| Output under `outputs/` | Contents |
| --- | --- |
| `videos/<name>_dual_<color>_<depth>_<fps>fps-<id8>/` | `a.mkv`, `b.mkv`, `pairs.jsonl` and `manifest.json` |
| `photos/<name>_dual_<color>_<depth>-<id8>/` | `manifest.json` plus `0001/pair.json`, `0001/a/`, `0001/b/` and subsequent numbered pairs |

Each MKV stores every SDK capture read from that camera. Use the index to find matching frames across the two tracks. The same frame number can refer to different times after a dropped frame. Only complete synchronized matches enter the index. A recording requires at least one match and successful playback checks on both closed files. If validation fails after data was recorded, check the job error for a private recovery path under `.jobs/`. These files are unverified.

In **Resources**, each session appears once under **RGBD videos** or **RGBD photos** with a **DUAL** badge. The count refers to synchronized pairs. You can hide and restore the row, download the session as a ZIP, or confirm deletion of the entire session. Inference accepts the full session and resolves the linked calibration automatically. The single-photo back-surface workflow still takes a single-camera source.

The 32-character session ID in the manifest remains the rig API identifier. Board sequences stay under `rigs/captures/`.

#### Capture a board sequence through the API

The API serves the existing [ChArUco PDF](tools/charuco-7x5-35mm.pdf). To regenerate it from the detector's board definition, run `PYTHONPATH=src python3 tools/print_rig_board.py` from the repository root with the `rig` dependencies and ReportLab installed. The script writes the PDF beside itself. Only regeneration needs ReportLab.

The following routes use the `/api/v1` prefix. The [interactive API docs](http://localhost:8000/docs) list request fields. Rig jobs share one job slot. Check `GET /jobs/{id}` for completion and `GET /rigs` for saved IDs.

While idle, choose two distinct devices from `GET /rigs/devices`. For `POST /jobs/rig-preview` or `POST /jobs/rig-capture`, send `master_index` and `subordinate_index` with the matching `master_serial` and `subordinate_serial`. The worker checks the serials when opening the cameras. Index-only requests remain supported. Both routes still accept supported values for `color`, `depth`, `fps` and `tolerance_us` independently of VisualPanel’s fixed settings.

`POST /jobs/rig-preview` optionally accepts a specific `calibration_id` for live display. Omit this field from `POST /jobs/rig-capture`. Including it in a direct capture request returns HTTP 422.

1. Print the [ChArUco target](tools/charuco-7x5-35mm.pdf) on A4 landscape at actual size. Keep the white border and mount it flat. The 7 × 5 grid spans 245 × 175 mm. Measure the printed square pitch across several squares, dividing by their count. Retain the same proportions if printing larger.
2. From idle, use `POST /jobs/rig-capture` with the camera settings and schedule. Alternatively, use `POST /jobs/{id}/rig-capture` with `name`, `count` and `delay` to start a sequence on the open preview cameras. The default schedule saves 12 pairs at two-second intervals after warm-up.
3. Acquire 5–40 distinct poses visible to both cameras. Keep the board still at each exposure and vary its tilt, distance and position across the common field of view. Provide enough light for sharp marker edges. PDSE saves only complete synchronized pairs and retains completed pairs if capture stops early.

#### Estimate and check extrinsics through the API

1. Submit the sequence’s `capture_id` and measured `square_mm` to `POST /jobs/rig-calibration`. Include the current `master_index` for the recorded master serial number to request leveling. Omit it for offline extrinsic calibration. At least five distinct views must survive corner matching and rejection. Fetch the result from `GET /rigs/calibrations/{id}`. Inspect rejected pairs, RMS in pixels and baseline in mm. Check the baseline against the physical camera spacing. An incorrect printed scale can produce a low pixel RMS.
2. Each successful calibration creates `outputs/rigs/calibrations/<id>/manifest.json` and preserves earlier files. The calibration result identifies its source board sequence through `capture_id`. Live preview uses the newest valid extrinsics matching both serial numbers and factory calibration IDs in A/B order. Recalibrate after moving either camera.
3. Leave the cameras fixed and capture a separate scene with depth variation in the shared field of view. Submit its `capture_id`, one-based `pair_index` and a compatible `calibration_id` to `POST /jobs/rig-overlap`. The transform uses column vectors, `p_A_mm = rotation @ p_B_mm + translation_mm`, in the original depth camera coordinates.
4. Fetch the metrics and point sets from `GET /rigs/overlaps/{id}`. The median, P95 and fraction within 20 mm use nearest neighbors in both directions and weight each camera equally. They include occlusions and surfaces visible to only one camera. Only preview points are sampled. There is no ICP correction, automatic pass threshold or inferred anatomical accuracy.

Each board or verification run has a directory in `outputs/rigs/{captures,calibrations,overlaps}/<id>/`. Its `manifest.json` survives restart. A capture stores `0001/pair.json` and two ordinary RGBD photo folders `0001/a/` and `0001/b/` for the first pair. Raw images remain unchanged. The overlap run also stores `cloud.json`.

Board capture is independent of previous extrinsics, even when started from a live preview. New capture manifests and `pair.json` files omit the top-level `calibration_id`. PDSE ignores this legacy field, and `GET /rigs` omits it from older capture entries without rewriting saved files. Each camera’s factory calibration ID is still checked. [API and processing details](docs/impletement/architecture.md#dual-camera-workflow) cover the independent job commands and input validation.

### Photo back-surface analysis

In VisualPanel **Analysis → Photo**, select an inferred, back-facing RGBD photo with matching keypoints/masks and an accepted floor reference, then select **Analyze photo**. The workflow requires one unambiguous tracked person and runs **Masks → Calibrated back point cloud → Surface contours → Estimated spinal surface line**.

Completed stages and diagnostics remain readable after later rejection/cancellation or a service restart. Saved runs use four-stage v2. The line describes visible surface evidence, not vertebral anatomy. See the [surface-analysis design](docs/design/features.md#37-single-photo-back-surface-analysis) and [implementation](docs/impletement/architecture.md#implemented-visualpanel-boundary).

## Data and Resource Paths

The service uses the following resource directories.

```text
outputs/
├── json/          # Keypoint results
├── videos/        # Single MKVs and dual recording folders
├── photos/        # Single RGBD photos and dual photo sessions
├── masks/         # Indexed, lossless body-mask groups
├── calibrations/  # Accepted floor references
├── rigs/          # Board sequences, extrinsics and overlap reports
├── analyses/      # Photo-analysis manifests and stage artifacts
├── skeletons/     # One result.json and two OBJ files per saved fit
└── .jobs/         # Private task logs, staging and preview files
```

PDSE publishes new resources under `outputs/` with directory mode `0755` and file mode `0644`. Host users who can reach the mounted directory can browse and read the results, including images. Only the owner has write permission. Keep the parent directory accessible only to people authorized to view the data. PDSE creates `outputs/.jobs/` with mode `0700` and preserves permissions on existing directories.

Older SKEL fits may have owner-only permissions. To make these fits readable on the host, run the following once from the repository root inside the container that created them.

```bash
find outputs/skeletons -mindepth 1 -maxdepth 1 -type d ! -name '.*' -exec chmod 755 {} +
find outputs/skeletons -mindepth 2 -maxdepth 2 -type f \
  \( -name result.json -o -name skeleton.obj -o -name skin.obj \) -exec chmod 644 {} +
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
| OpenCV contrib headless | 4.10.0.84 |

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

Add `PDSE_TEST_SKEL_STRATEGY=local_point_cloud` to the command to test refinement on the selected real frame. Keep the original RGBD media, calibration and matched masks in the same resource library. The test checks every SKEL forward pass against the saved beta vector.

HTTP tests additionally need `httpx` and the `api` extra. SDK/camera tests are opt-in. For an SDK recording test inside the container:

```bash
PDSE_TEST_RECORDING=/workspace/3D-PDSE/outputs/videos/recording.mkv \
PDSE_TEST_DEVICE=cuda \
python3 -m unittest discover -s tests -p test_sdk_integration.py -v
```

For a dual-camera replay test, set `PDSE_TEST_RECORDING` to the whole calibrated session directory instead of a single MKV. The test processes up to five pairs, checks both native mask groups and verifies that A body IDs and pair references agree with the fused result. It writes only to a temporary directory.

With the API stopped and both cameras connected to the sync hub, this optional test uses indices 0 and 1 and stores one temporary RGBD pair. Run it from the container.

```bash
PDSE_TEST_RIG=1 orbbec-exec python3 -B -m unittest discover -s /workspace/3D-PDSE/tests -p 'test_rig_capture.py' -v
```

To check dual video, stop the API and run this optional eight-second test from the normal SDK shell inside the container. It uses SDK indices 0 and 1 by default. Set `PDSE_TEST_MASTER_INDEX` and `PDSE_TEST_SUBORDINATE_INDEX` to match the wiring. The test opens the cameras in a separate Orbbec worker, checks both MKVs with Microsoft playback, and removes the temporary session when finished.

```bash
PDSE_TEST_RIG_VIDEO=1 python3 -B -m unittest discover -s tests -p 'test_rig_recording.py' -v
```

Camera-test options are documented in [test_sdk_integration.py](tests/test_sdk_integration.py). Run camera and Microsoft playback tests in separate processes with their respective library environments.

## Documentation

- [Functional design](docs/design/features.md) / [Chinese version](docs/design/features_zh.md): current scope, planned features, and acceptance criteria.
- [Architecture](docs/impletement/architecture.md): source structure, algorithms, task/data flow, SDK ownership, and persistence.
- [VisualPanel](https://github.com/LtePrince/3D-VisualPanel): frontend setup and interaction workflows.
- [API reference](http://localhost:8000/docs): resource, job, calibration, and analysis endpoints while the service is running.

## License

PDSE is licensed under the [MIT License](LICENSE). Microsoft SDKs and other third-party dependencies retain their own licenses. The SKEL source and weights are subject to the separate [SKEL license](https://skel.is.tue.mpg.de/license.html). Keep the weights local and exclude them from Git commits and distributed images.
