# Source Code Architecture

## Scope

This document covers single and dual-camera RGBD acquisition, inter-camera calibration, offline keypoints and masks, IMU-assisted floor calibration, single-photo back-surface analysis, single-frame SKEL fitting and posture measurements, and the optional FastAPI service.

## Current Source Layout

Only implemented modules are shown. Package initialization files are omitted.

```text
src/pdse/
├── __main__.py                   # python -m pdse entry point
├── types/
│   ├── config.py                  # Offline, K4ABT and SKEL settings
│   ├── frames.py                  # Owned images, layouts and timestamps
│   ├── calibration.py             # Portable device calibration
│   ├── keypoints.py               # Joint quality and provenance
│   ├── results.py                 # Keypoints and optional body-index image
│   ├── skeleton.py                # Selected observation, constraints, fit and mesh types
│   └── analysis.py                # Photo-analysis schema, stages and artifacts
├── inputs/
│   ├── base.py                    # Frame input contract
│   ├── images.py                  # Complete RGBD photo input
│   ├── recordings.py              # Sequential MKV capture access
│   ├── preview.py                 # Matched JPEG from a saved photo or MKV
│   ├── human_point_cloud.py       # Match media and masks, project the selected person
│   └── cameras/
│       ├── config.py              # Camera/capture validation
│       ├── rig.py                 # Bounded wired timestamp pairing
│       ├── factory.py             # Explicit camera creation
│       └── femto_bolt.py           # Acquisition, recording, IMU and points
├── inference/keypoints/rgbd/
│   └── k4abt.py                   # Explicit model and native skeleton definition
├── inference/skeleton/
│   └── skel.py                    # SKEL loading, rest joints and batched forward passes
├── analysis/
│   ├── posture.py                 # SKEL evidence checks and posture report
│   ├── posture_metrics.py         # Standing posture strategies and body axes
│   ├── back_surface.py            # Visible torso/back candidate extraction
│   ├── back_contours.py           # Height/depth sections and profiles
│   └── spinal_surface.py          # Surface-evidence candidates and estimated path
├── pipeline/
│   ├── rig.py                    # Extrinsic calibration and independent overlap checks
│   ├── rig_fusion.py             # Cross-camera association, tracks and strategy selection
│   ├── fusion/
│   │   ├── base.py               # Matched observations and BodyFusion protocol
│   │   ├── confidence.py         # Per-joint weighting and quaternion blending
│   │   └── kinematic.py          # Chain candidates and temporal source selection
│   ├── skeleton_fitting.py        # Dispatch a strategy and publish one final fit
│   ├── fitting/                   # Shared inputs, keypoint and local cloud strategies
│   ├── keypoints_to_skeleton.py   # Observation, keypoint solver and final geometry
│   ├── skel_surface_optimization.py # Bounded local pose and translation refinement
│   ├── skel_shape_optimization.py # Bounded shape estimation from segment lengths
│   ├── skel_pose_initialization.py # Torso alignment and limb inverse kinematics
│   ├── skel_pose_optimization.py  # Robust losses and staged pose optimization
│   └── back_surface.py            # Explicit four-stage photo workflow
├── runtime/
│   ├── offline.py                 # Dispatch single and paired inputs
│   ├── rig_inference.py           # Synchronized K4ABT inference and publication
│   ├── jobs.py                    # Serialized tasks, processes and job events
│   ├── workers.py                 # Shared environment and Orbbec worker commands
│   ├── camera_discovery.py        # Isolated Orbbec SDK enumeration and serial numbers
│   ├── rig_jobs.py               # Rig command dispatch and staging lifecycle
│   ├── rig_capture.py            # Orbbec preview session and paired acquisition worker
│   ├── rig_recording.py          # Two native MKV writers and synchronized preview
│   ├── rig_preview.py            # Bounded RGB and aligned live point-cloud snapshots
│   ├── rig_analysis.py           # Offline Microsoft SDK geometry worker
│   ├── rig_level.py              # Optional Orbbec measurement from the master camera
│   ├── capture.py                 # Recording/photography and shared RGB preview
│   ├── calibration.py             # Exclusive live IMU/depth calibration worker
│   ├── skeleton.py                # Fit worker, result summary and error reporting
│   ├── skeleton_preview.py        # Fingerprinted A/B point-cloud preview
│   └── analysis.py                # Offline photo-analysis worker
├── utils/
│   ├── constants/
│   │   ├── analysis_configs.py    # Joint names and geometric tolerances
│   │   ├── fusion_configs.py      # Strategies, association gates, chains and costs
│   │   ├── fitting_configs.py     # Surface regions, sampling and refinement limits
│   │   └── error.py               # Posture error and unavailability codes
│   ├── adapters/k4a/
│   │   ├── _native.py             # Native reads, capture advance and owned copies
│   │   ├── sensor.py              # Camera/recording/IMU/point SDK calls
│   │   ├── playback.py            # Recording SDK ownership
│   │   ├── body_tracking.py       # Tracker ownership
│   │   ├── geometry.py            # Offline depth projection and color camera geometry
│   │   └── native/bridge.cpp      # C++ SDK boundary
│   ├── geometry/
│   │   ├── rig_calibration.py     # ChArUco correspondence and stereo solve
│   │   ├── rig_level.py           # Master identity and level validation
│   │   ├── rig_overlap.py         # Bidirectional cloud agreement
│   │   ├── floor.py               # Python boundary for the native floor solver
│   │   ├── transforms.py          # Floor frames, SKEL conversions and Kabsch rotation
│   │   ├── skel_landmarks.py      # Virtual landmarks and angular residuals
│   │   ├── point_cloud.py         # Depth normals, downsampling and preview samples
│   │   ├── correspondence.py      # Per-camera skin visibility and surface matching
│   │   ├── surface.py             # Pixel mesh and torso frame
│   │   ├── contours.py            # Shared-edge marching triangles
│   │   └── native/
│   │       ├── gravity.hpp        # Stationary IMU/gravity checks
│   │       ├── floor.hpp          # SDK-independent floor estimation
│   │       └── solve.cpp          # Solver JSON boundary
│   ├── processing/
│   │   ├── rig_timing.py          # Shared live and saved RGBD timing checks
│   │   ├── k4abt_skel.py          # Joint centers, directions and SDK orientation checks
│   │   ├── skel_surface_losses.py # Point-to-plane, joint and floor terms
│   │   └── skel_pose_parameters.py # Pose support, limits and prior weights
│   └── storage/
│       ├── permissions.py        # Output modes and creation of host-readable directories
│       ├── results.py            # Keypoint JSON publication
│       ├── rig_pairs.py          # Atomic paired photos and sync metadata
│       ├── rig_recordings.py     # Streaming pair index and dual MKV validation
│       ├── rig_resources.py      # Dual session inventory, ZIP streaming and deletion
│       ├── rigs.py               # Versioned media, board, calibration and overlap repository
│       ├── photos.py             # Complete photo groups
│       ├── masks.py              # Lossless mask writer
│       ├── mask_resources.py     # Mask validation/transfer/deletion
│       ├── library.py            # Resource roots and exact-path operations
│       ├── calibrations.py       # Accepted references and live snapshots
│       ├── skel_models.py        # SKEL weight directories and available templates
│       ├── skeleton.py           # SKEL result groups, discovery and reads
│       └── analyses.py           # Versioned manifests and stage artifacts
├── cli/
│   ├── main.py                   # Public offline, skeleton and serve commands
│   └── skeleton.py               # Shared skeleton command and worker arguments
└── api/
    ├── rigs.py                   # Dual-camera API router and printable PDF
    ├── app.py                    # HTTP routes and protocol handling
    └── schemas.py                # Request validation
```

The repository-root `CMakeLists.txt` builds `pdse_k4a` and the SDK-independent `pdse_geometry` library. Python discovers their checkout build paths or uses explicit environment overrides. Docker, SDK setup, tests, and generated `outputs` remain outside `src`.

## Planned Extensions

These are design locations, not existing modules or a requirement to create placeholders.

| Area | Planned modules and responsibilities |
| --- | --- |
| Shared types | `types/status.py` when additional status contracts are needed |
| Inputs | `inputs/factory.py`, conventional RGB image/video readers, additional camera drivers and shared camera bases as needed |
| Keypoint inference | Explicit `inference/keypoints/rgb/<model_name>.py` implementations and shared bases when multiple callers/models require them |
| Skeletal estimation | Additional validated landmarks and joint estimation of a shared shape over multiple frames |
| General analysis | `analysis/angles.py`, `curvature.py`, `motion.py`, and `statistics.py` for declared pose/motion metrics |
| Shared orchestration | `pipeline/analyzer.py`, `pipeline/config.py`, and explicit RGB/RGBD workflows when shared composition is needed |
| Real-time runtime | `runtime/realtime.py` and session lifecycle modules for bounded acquisition/inference scheduling |
| Supporting functions | Additional geometry utilities, reusable filters and joint mapping helpers under `utils/processing`, and generated previews/annotations under `utils/rendering` as introduced |
| API organization | Separate `api/routes/` modules when route splitting is warranted; capability discovery expands only with supported backend behavior |

## Module Responsibilities

### Shared Types

`types` defines the data exchanged between modules independently of camera SDKs, model frameworks and HTTP. `types/config.py` holds `OfflineConfig`, `K4ABTConfig` and `SKELConfig`. The CLI, API schemas, template discovery and result validation share the SKEL template choices (`female`, `male`) and versions (`1.1.1`, `3.0.2`). `SKELConfig` resolves the weight filename and loader version, including unversioned files for `1.1.1`. Camera settings live in `inputs/cameras/config.py`, and `types/analysis.py` declares the surface-analysis schema and stages.

Frame types retain acquisition timestamps and identifiers. Results separately record processing times, model versions, quality, and provenance. Two-dimensional coordinates, relative three-dimensional estimates, and physically scaled three-dimensional positions must remain distinguishable.

`types/skeleton.py` defines `SkeletonObservation`, positional `JointConstraint` and `AngularConstraint` records, `TriangleMesh`, `SkeletonFit` and `SkeletonFitError`. The `pdse.skeleton.v2` output separates the original observation from the shape estimate, model parameters, topology, positions, orientations and residuals. The reader also accepts `pdse.skeleton.v1` results.

### Inputs and Camera Factories

`inputs` obtains data and returns a common frame representation. It does not perform human pose inference. File readers and camera implementations share lifecycle operations and report their available streams and calibration information.

`runtime/offline.py` selects `RGBDPhoto` for a directory or `RGBDRecording` for a recording. Camera workers use `inputs/cameras/factory.py` to create `FemtoBoltCamera` and validate device selection, RGB/RGBD mode, resolution, depth mode and frame rate.

`inputs/preview.py` returns the original MJPEG color bytes only when the camera calibration ID, capture ID and capture timestamp match the observation. Photos retain their original IDs. Each MKV preview scans forward from capture zero, counting captures without depth. `RGBDRecording.read_at` uses the adapter method `advance` to skip intermediate captures without copying their image buffers into Python. The target uses the same read path as offline inference. Cost grows with the capture index.

RGB input may omit depth and depth calibration. RGBD input must preserve stream correspondence, timestamps, depth units, alignment status, and the calibration required by downstream operations. Camera factories do not manage analysis queues or inference threads.

### Dual-camera workflow

`api/rigs.py` registers the rig router on the existing application. It shares the allowed-root resolver and the serialized job manager. The API accepts run IDs scoped to the selected resource directory. The sequence name is a display label only.

| Relative to `/api/v1` | Purpose |
| --- | --- |
| `GET /rigs/devices` | While idle, list connected cameras in SDK order with their indices and serial numbers |
| `POST /jobs/rig-preview` | Open both cameras with shared modes and sync settings. Resolve compatible extrinsics automatically or use an explicit `calibration_id` |
| `GET /jobs/{id}/rig-preview?include_rgb=true` | Read both RGB images, timing and any aligned points from one snapshot. A running job waiting for a fresh snapshot returns 204. A stopped or unknown job returns 404 |
| `GET /jobs/{id}/rig-preview` | Read the preview metadata and any aligned points without requesting RGB. This form retains the 404 response for missing or stale snapshots |
| `POST /jobs/{id}/rig-capture` | Start one sequence on the open cameras with `name`, `count` and `delay`, retaining the job ID |
| `POST /jobs/rig-capture` | Start a wired RGBD interval sequence directly with settings from `RigCaptureRequest`. Including `calibration_id` returns HTTP 422 |
| `GET /jobs/{id}/preview?camera=a` or `b` | Read a recent live RGB JPEG without reopening a camera |
| `POST /jobs/rig-recording` | Start a two-track video with a duration and both device serials |
| `POST /jobs/rig-photo` | Start interval photography with a pair count, delay and both device serials |
| `GET /rigs` | Discover recordings, photos, board captures, calibrations and overlap manifests newest first |
| `GET /rigs/photos/{id}/pairs/{index}/preview?camera=a` or `b` | Validate a saved subject photo pair and return one JPEG |
| `GET /rigs/captures/{id}/pairs/{index}/preview?camera=a` or `b` | Validate a one-based saved pair and read the selected JPEG |
| `GET /rigs/board.pdf` | Serve [the A4 target](../../tools/charuco-7x5-35mm.pdf) generated by `tools/print_rig_board.py` from the detector's board definition |
| `POST /jobs/rig-calibration` | Solve a board sequence with `capture_id` and measured `square_mm`. Optional `master_index` requests leveling |
| `GET /rigs/calibrations/{id}` | Download depth B to depth A rotation, translation in mm, source identities and diagnostics |
| `POST /jobs/rig-overlap` | Verify a fixed transform with `capture_id`, `pair_index` and `calibration_id` |
| `GET /rigs/overlaps/{id}` | Fetch the metrics and both colored point sets for inspection in depth A coordinates |

`JobManager` shares one scan across concurrent discovery requests and prevents camera capture during a scan. `runtime/camera_discovery.py` runs in the isolated Orbbec environment with a 15-second timeout. The `pdse_camera_devices` function in `pdse_k4a` uses the same SDK enumeration order as the capture worker. Each handle opens briefly to read a serial number, then closes without starting streams. USB device order in Linux sysfs can differ from SDK order. A two-camera response from `GET /api/v1/rigs/devices` looks like this.

```json
{
  "devices": [
    {"index": 0, "serial_number": "EXAMPLE-A"},
    {"index": 1, "serial_number": "EXAMPLE-B"}
  ]
}
```

Preview and direct capture require distinct `master_index` and `subordinate_index` values. Send `master_serial` and `subordinate_serial` together with distinct serial numbers or omit both fields. VisualPanel sends both so the worker can verify the actual cameras at open time. If a USB change puts a different camera at a selected index, startup fails. Rescan while idle and retry with the current index for each serial number.

`runtime/rig_jobs.py` implements the command pattern. Each operation builds its worker arguments and validates results. The shared lifecycle stages work in a private directory, publishes through `RigRepository` under the cancellation lock, then clears previews and staging. Cancellation discards a derived result. A stopped or interrupted camera sequence retains already completed pairs. A completed pair has two ordinary photo folders and one manifest, renamed together after checksum verification. Board sequences, extrinsics and overlap reports under `rigs/` are excluded from generic resource operations. The one-job rule and existing progress, SSE and stop endpoints also apply to these commands.

`runtime/rig_capture.py` opens the subordinate before the master through the existing camera factory. Each adapter owns an independent SDK handle. Both use the isolated Orbbec wrapper, matching image modes and manual exposure. A preview-only session lasts up to 600 seconds and publishes no sequence. A single atomic command changes it to capture in the same process. Capture starts with fresh frames. The matcher holds at most one pending frame per side. When the corrected depth gap is at least half a frame but less than one second, preview tries one more frame from the lagging camera before displaying the result. Each displayed candidate consumes both frames, including unsynchronized RGB previews. During capture it drops the older frame on a depth timestamp mismatch and times out after ten seconds without a match. A saved pair requires complete RGB, depth and IR, increasing depth times and synchronized colors.

`RecordRig` and `PhotographRig` reuse the camera command lifecycle, paired RGB preview and ordered device checks. The photo command reuses the paired photo writer. Only board sessions request live cloud projection. Both media commands associate the newest compatible calibration as of job creation using the verified serials and factory calibration IDs. `calibration_id` can be null. They publish `pdse.rig-recording.v1` and `pdse.rig-photo.v1` manifests in [named directories](../../README.md#record-a-subject-with-two-cameras) under `videos/` and `photos/`. Each retains its 32-character logical ID.

`runtime/rig_recording.py` arms both MKV writers before the first SDK read. Each writer retains all of its own reads. The strict matcher streams one JSON line per accepted pair to `pairs.jsonl`. Each one-based `index` carries separate `a` and `b` entries with zero-based `frame_id`, depth/IR `timestamp_usec` and `color_timestamp_usec`, plus signed `skew_us` and `color_skew_us`. `captures_read` counts accepted pairs. The live recording view publishes synchronized RGB and timing without point-cloud projection.

Stop and duration expiry both close and flush the two writers. The parent passes Microsoft SDK playback into the storage validator after the isolated worker exits. It checks file sizes, camera calibrations, the first indexed RGBD pair in both MKVs, and every index row for continuity, monotonicity and timing. The manifest stores the pair count, maximum absolute depth skew and index SHA256. Only a validated, nonempty recording becomes visible. If a late error leaves an index and recorded data, the service keeps the unverified group under `.jobs/` for recovery.

Board capture runs independently of prior extrinsics, whether started directly or from preview. New capture manifests and `pair.json` files omit the top-level `calibration_id`. Readers ignore that legacy field without looking up or validating a previous extrinsic calibration. They still check the factory calibration IDs in `calibration_a` and `calibration_b` against each pair’s `a.calibration_id` and `b.calibration_id`. `GET /rigs` omits the legacy field from older capture entries and leaves the files unchanged.

Each accepted calibration has its own `rigs/calibrations/<id>/manifest.json`. Its `capture_id` identifies the source board sequence. Live preview defaults to the most recent valid extrinsics matching both serial numbers and factory calibration IDs in A/B order. Overlap verification remains API-only and requires the `calibration_id` of the transform under test.

VisualPanel enables **Capture RGBD pairs** on a live synchronized preview matching the selected cameras. It posts the schedule to `/jobs/{id}/rig-capture` and keeps the same session. Navigating away stops a preview owned by that page and leaves an accepted capture running. **Stop camera** preserves completed pairs. **Extrinsic calibration** lists saved sequences from `GET /rigs` and submits `capture_id` and `square_mm` to `POST /jobs/rig-calibration` while idle. The user can track progress, cancel or download the saved result from `GET /rigs/calibrations/{id}`.

VisualPanel requests a new preview with the previous settings after a calibration submitted by the current page succeeds. It waits for a fresh device scan and verifies both selected serial numbers against the board sequence in A/B order. The cameras stay off on history selection, navigation, failure, cancellation or a serial mismatch. **Start camera** remains available for manual use.

`runtime/rig_preview.py` publishes temporary JPEGs and an atomic JSON snapshot at up to 5 Hz. VisualPanel requests `include_rgb=true` to receive the base64 JPEGs `rgb_a` and `rgb_b` from the same snapshot as their timing data. For each stream, the signed skew is B’s device timestamp minus A’s timestamp minus `offset_us`. The fields `depth_skew_us` and `color_skew_us` remain available for unmatched frames with `synchronized=false` and `skew_us=null`. Pairing requires both absolute skews within `tolerance_us` and RGB and depth timestamps less than half a frame apart on each camera.

For **Calibrate sequence**, VisualPanel includes the current `master_index` when the selected master serial matches the sequence’s `serial_a`. After solving the extrinsics, `runtime/rig_analysis.py` requests a separate Orbbec worker to verify the master identity and collect about ten seconds of IMU and depth samples from A for the single-camera `FloorSolver`. Omitting the index keeps the entire job offline. A failed level measurement does not block publication of valid extrinsics.

Only the new calibration manifest stores a valid `level`. The source sequence and single-camera floor history remain unchanged. An existing sequence can be recalibrated while the mounts remain fixed. Preview startup reads the optional `level` from the selected extrinsics without opening a leveling session.

The preview keeps both point sets in A’s depth coordinates. VisualPanel applies one display rotation with +Y down to both clouds. `floor` supplies the measured grid and `gravity` supplies orientation without floor height. Without a valid level, VisualPanel indicates that the clouds remain in camera A coordinates. Leveling leaves the RGBD data and extrinsic transform unchanged.

Live cloud projection requires valid depth data from both cameras, a synchronized pair and extrinsics matching both serial numbers and factory calibration IDs in order. Two depth projectors sample at most 4,000 display points each, with B transformed to A in millimeters. VisualPanel keeps **Point cloud preview** below **RGB preview**. Missing or stale alignment data leaves a placeholder in the point-cloud panel. Both RGB feeds remain visible when the worker reports an alignment or projection failure. Preview sampling leaves saved images and offline metrics unchanged.

`pipeline/rig.py` accepts a calibration strategy, a lens reader, a depth projector and a point-distance function as applicable. The extrinsic solve and overlap checks use Microsoft SDK geometry with the stored raw calibration and camera modes. Only the optional Orbbec leveling worker opens a live camera during calibration. `ChArUcoCalibrator` intersects corner IDs, checks coverage and duplicate poses, and fits color B to color A using fixed intrinsics. Each view needs at least eight common corners spanning three rows and columns. It removes the worst pair when either view exceeds 2 px RMS and refits. At least five pairs and overall RMS at most 1.5 px are required. These thresholds are implementation choices for rejecting suspect observations.

With column vectors, let `C_A` and `C_B` map each depth camera to its color camera and let `S` map color B to color A. The saved depth transform is `inverse(C_A) @ S @ C_B`. The solver projects small factory rotation scale errors onto proper rotations and records the correction. It rejects reflections and singular-value deviations above 1%. An incorrect print size or moved camera can still yield plausible pixel residuals.

`evaluate_overlap` receives two organized XYZ16 buffers with row strides. A fixed transform places the full valid cloud B in A. Two exact nearest-neighbor queries contribute equal weight per view, including single-view surfaces. Only the preview is sampled to at most 50,000 points per camera. The comparison includes no fitting, floor rotation or body tracking. Exposure skew, reprojection error in pixels and 3D agreement in mm measure separate properties.

### Inference

`inference/keypoints/rgbd/k4abt.py` exposes the 32 joints estimated by the Azure Kinect Body Tracking SDK (K4ABT).

`inference/skeleton/skel.py` loads and validates the SKEL model on CUDA. Its differentiable `forward(poses, betas, trans, mesh=False)` evaluates one pose, shape and translation. `forward_batch` evaluates multiple pose candidates together. `rest_joints_by_shape` applies the model's anatomical joint regressor to the template and its ten linear shape directions, producing the neutral joint positions for zero and each unit coefficient. The fitting pipeline requests both meshes only for the final result.

Inference has no factories, model registries, or dynamic string-based model loading. Workflows directly import and instantiate the concrete implementations they use. Shared base interfaces describe lifecycle, accepted inputs, output types, and supported capabilities; introduce them when multiple implementations or callers require a common contract.

A skeletal model may consume images or RGBD data directly, or consume keypoint results. Full skeletal estimation must not be forced through a keypoint-only interface. The selected workflow explicitly defines these dependencies.

Skeleton definitions preserve native joint names, topology, left/right semantics, and versions. Mapping between models is explicit and only performed when the correspondence is defined; different models are not automatically converted into a universal 32-joint skeleton.

### Analysis

`analysis` interprets fitted joints, depth points, person masks, reliable keypoints, floor references and derived surface geometry. The back-surface modules select the visible back candidate, extract contours and estimate a surface-evidence path. The pipeline owns depth projection and SDK access.

`analysis/posture.py` accepts the validated manifest returned by `read_skeleton_result` or `write_skeleton_result`. It checks each position constraint against its original observation, indexes fitted centres by name and uses the embedded floor normal. The in-memory `pdse.posture.v1` report retains the frame, body, input digest, model version, calibration ID, upward direction and fit warnings. The skeleton artifacts and CLI stay unchanged.

`analyze_posture(result, strategies=...)` accepts a nonempty iterable of `PostureStrategy` implementations. Each supplies a unique `key`, required `joints` and `measure(frame)` returning numeric values with unit suffixes. The default strategies reuse `BilateralLine` for two joint pairs, then measure trunk lean and head offset. Each receives a read-only `PostureFrame`. A strategy raises `MetricUnavailable` with a reason code when its geometry is insufficient. Other groups can still succeed. See [the measurement definitions](../design/features.md#34-posture-and-bending-analysis).

Estimated skeletal structures and research measurements retain their definitions and sources. Spinal reference-line estimates are not treated as measured vertebral anatomy or automatically interpreted as clinical diagnoses.

### Pipeline and Runtime

`runtime/offline.py` runs single-camera photos and MKVs through `K4ABTModel` and writes the keypoints and masks. It dispatches paired inputs to `runtime/rig_inference.py`, which manages the two trackers, progress and output publication. `pipeline/rig_fusion.py` associates people within each pair and delegates matched observations to a [fusion strategy](#synchronized-k4abt-inference).

Current surface analysis is `runtime/analysis.py` → `pipeline/back_surface.py` → depth-projection adapter and the three `analysis` modules → per-stage storage. The photo workflow can be called independently of HTTP. A general `pipeline/analyzer.py` and explicit RGB/RGBD compositions remain future extensions, introduced only when reuse requires them.

`runtime/skeleton.py` calls `fit_skeleton` in `pipeline/skeleton_fitting.py`, which reads and fingerprints the keypoints, dispatches a `SkeletonFittingStrategy` from `pipeline/fitting/` and publishes one final result. HTTP preflight and the worker share `prepare_observation` in `pipeline/keypoints_to_skeleton.py`. It checks the `pdse.keypoints.v1` source, `k4abt-32-v1.1` joint names, raw depth-camera coordinates, IDs and timestamp. Only `detected` or `partial` frames qualify. The selected body needs finite positions, integer confidence values (0–3) and boolean validity flags for all 32 joints. The result preserves optional WXYZ orientations and the floor calibration snapshot for display. The CLI requires a frame ID for recordings and a tracking ID for multiple bodies. Both paths validate the mapping and constraints before loading the model.

The CLI `--fit-strategy` and the optional `fit_strategy` field of `POST /api/v1/jobs/skeleton` accept `keypoints` (default) or `local_point_cloud`. Both camera modes use the same solver. Dual inputs select the fused `frames[].bodies` by camera A’s recorded `frame_id` and `body_id`, preserving `input.rig` and `input.pair_index` for provenance. Neither strategy repeats fusion. The job, the top level of `result.json` and each `GET /api/v1/skeletons` entry report `fit_strategy`.

`KeypointFitting` calls `fit_observation` with the saved joints. `LocalPointCloudFitting` supplies an additional refinement step before final mesh export. Both use the same angular constraints and keypoint stages.

1. **Shape estimation.** `pipeline/skel_shape_optimization.py` fits all ten `betas` with SciPy L-BFGS-B. The bounds are [−2, 2] unless a reliable `spine_to_head` measurement contributes, which allows [−3, 3]. A small CPU solve evaluates segment lengths from the affine rest joints. It uses the thighs, shins, upper arms, forearms and hip width, with lower weights for shoulder width and the distance between the hip and shoulder midpoints. Those two lengths depend on pose. The additional spine measurement follows the SDK hip midpoint, navel, chest, neck and head to reduce foreshortening during bending. The corresponding neutral span ends at the virtual SDK head center for each candidate shape. The solver removes gross outliers, downweights disagreement between sides, scales residuals by nominal segment uncertainty and combines a Cauchy loss with a unit Gaussian prior. It requires support from at least two limb segment types. Insufficient support, an unusable shape basis or a failed estimate selects the zero-coefficient template and records a reason. The estimated or fallback coefficients remain fixed for pose fitting.
2. **Initialization.** `pipeline/skel_pose_initialization.py` aligns the selected shape's resting hips and shoulders with a Kabsch rotation without scaling. Translation matches the two hip midpoints because SDK `PELVIS` and the SKEL pelvis can have different origins. A short damped inverse kinematics solve uses observed segment directions and batched finite differences. Each limb keeps the lowest weighted position error among valid rest, lowered-arm and inverse kinematics candidates. A head position alone can seed bending and extension. When angular constraints are available, a further damped step refines active angles across the body while holding the root fixed. The solver compares half and full steps with the original candidate, rejecting any increase in weighted position error.
3. **Pose optimization.** `pipeline/skel_pose_optimization.py` runs four PyTorch L-BFGS stages. The root stage aligns rotation and translation to the hips and shoulders. The torso stage adds supported spine and scapular motion. Limb refinement holds the torso fixed. The final stage jointly refines translation and all active angles. The loss combines robust position and angular terms, joint-specific priors and limits. The optimizer gives shoulders extra weight while the reported position errors retain the original mapping weights. A stage that increases its objective reverts to its starting values.
4. **Optional local refinement.** `inputs/human_point_cloud.py` reopens the selected original capture and verifies the corresponding inference masks against source, calibration, frame, timestamps, ordered body IDs, dimensions and checksum. Dual sessions also require the recorded calibration and synchronized pair. A provides the reference observation. A matched B body also contributes, using its own mask label and the B-to-A transform. Native K4A projection produces one organized cloud per participating view. The worker uses the selected resource directory, overridable on the CLI via `--resource-root`.

`utils/geometry/correspondence.py` uses SciPy nearest-neighbor searches per view, filtering by distance, visibility, normal agreement and body region. Missing inputs or too few initial correspondences fail the job. `pipeline/skel_surface_optimization.py` holds `betas` fixed and updates translation and supported pose angles using robust point-to-plane, joint and angular losses. An accepted embedded floor can penalize foot penetration. Contact attraction requires supporting depth samples. The independent spinal surface estimate never enters the fit.

The solver tries shorter steps when a candidate fails a check. Accepted steps retain sufficient overlap, reduce surface RMSE and region-weighted loss on the same initial correspondences, avoid increasing the objective and keep weighted joint error within the configured tolerance of the keypoint fit. Rejected passes retain the last accepted pose. If none qualifies, `quality.surface.accepted` is false and `keypoint_fit_retained` records the fallback. `quality.surface` reports contributing views, counts and surface RMSE overall and per region. Its `keypoint_rmse_mm` is the weighted joint RMSE before refinement, comparable to `quality.after.weighted_rmse_mm`.

After optimization, `fit_observation` runs the final forward pass and evaluates residuals. It returns 24 SKEL joint positions and both meshes in depth-camera millimeters, plus rotation matrices from each bone’s local frame to the depth camera. Pose angles and translation remain in solver coordinates (radians and meters). Single-frame segment lengths cannot uniquely identify all ten coefficients or establish individual bone geometry.

Before/after position errors use the same active pairs, comparing the initialized pose with the final pose. A reliable pelvis **position** has a separate diagnostic and carries no weight in these errors. A compatible pelvis **orientation** can still constrain the root. The result reports angular residuals in degrees, signed shoulder width error (fitted minus observed) and shoulder midpoint distance in millimeters.

If the four stages increase weighted position RMSE, the solver restores the initial constrained joint centers and records `initial_joint_positions_retained`. It can keep the optimized head twist, wrist and foot rotations when together they reduce weighted angular error without moving those centers. Bending and extension move the SKEL head center, so the fallback restores both angles when the head position is constrained. The `keypoints` strategy rejects a result whose weighted position RMSE still exceeds the initial value after fallback. A completed fit can reach an iteration or evaluation limit. Stage termination reasons and warnings are retained. Small joint or surface residuals cannot establish anatomical accuracy.

`runtime/jobs.py` serializes recording, photography, inference, calibration, surface-analysis, and skeleton jobs. Acquisition and live floor calibration run in isolated Orbbec processes. Offline extrinsic calibration and overlap checks use Microsoft SDK geometry. K4ABT inference and offline surface projection use Microsoft SDK processes. SKEL fitting runs in a separate Python worker with `third_party/SKEL` on its import path. Calibration keeps acquisition responsive while a geometry thread fits immutable windows. Real-time human analysis scheduling, bounded inference queues, frame policies, and latency reporting remain planned and must reuse applicable workflows when introduced.

Tracking, filtering, and historical state belong to an analysis instance or session, not global variables. Session changes and discontinuities trigger the appropriate state reset. Real-time results preserve frame association and never substitute stale results for the current frame.

### Utilities

`utils` groups supporting functionality into explicit subpackages. Modules import the tools they need from their specific location; avoid a catch-all utility file or broad package-level re-exports.

| Subpackage | Responsibility |
| --- | --- |
| `constants` | Posture joint pairs, numerical tolerances and machine-readable reason codes |
| `geometry` | Reusable spatial mathematics, projection, and coordinate transformations |
| `processing` | Joint mapping, quality filtering and constraint validation |
| `adapters` | External SDK calls, native data conversion, handle ownership, and resource release |
| `storage` | Serialization and persistence of inputs and analysis results |
| `rendering` (planned) | Generated annotation images and depth previews; current acquisition JPEGs reuse camera captures |

`utils/geometry/transforms.py` converts camera millimeters to solver meters via `(x, -y, -z) / 1000`, converts fitted geometry and bone orientations back to camera coordinates, and provides the Kabsch rotation used for initialization. `quaternion_axes` normalizes near-unit WXYZ quaternions and rotates the world basis while preserving local axes.

`utils/processing/k4abt_skel.py` maps up to 13 positions to SKEL joint centers, including the optional head. On each side, hip, knee, ankle, shoulder, elbow and wrist map respectively to `femur`, `tibia`, `talus`, `humerus`, `ulna` and `hand`. A joint must be valid with confidence ≥ 2 and have its proximal chain available. A fit requires at least eight active limb pairs, including both hips, both shoulders, one knee and one elbow. Degenerate torso geometry and inconsistent left/right directions are rejected. The mapping records active weights and exclusion reasons.

Mapping `k4abt32-skel24.v3` adds `HEAD` → `head` when the center is consistent with shoulder and available neck geometry. `rest_face_offsets_by_shape` evaluates the nose and bilateral ear or eye landmarks on the 6,890-vertex skin at zero and each unit beta. `estimate_head_alignment` subtracts SKEL head-to-landmark vectors from measured SDK vectors in neutral head coordinates. It uses the verified SDK orientation or a rigid fit of the ears and nose. The mean difference estimates the SKEL origin relative to the SDK origin. The template check rejects shifts of 40 mm or more and deviations of 35 mm or more from the mean. Missing or inconsistent evidence leaves the raw position unchanged.

The shape stage subtracts the offset from the neutral SKEL head to predict the SDK center. After choosing betas, the pose stage rotates the offset into solver coordinates and adds it to the raw SDK center. The initializer, optimizer and residual calculation share this target. The HEAD residual retains `observed_mm` and `fitted_mm`. Its optional `head_alignment` records the camera-frame target and offset in millimeters, the contributing landmarks and the original center-to-center distance. Older v2 mappings remain readable with the original coefficient bounds.

The mapping also builds directions, virtual landmarks and full orientation frames. The position count excludes these angular observations. A joint without a matching SKEL center may still supply a direction. For example, the SDK clavicle starts closer to the body midline than the SKEL scapula. `utils/geometry/skel_landmarks.py` compares clavicle-to-shoulder direction with a ray from a virtual thorax attachment to the humerus. The ankle-to-foot ray targets the SKEL metatarsal joint. Hand and thumb directions help distinguish wrist motion from forearm rotation.

SDK and SKEL local axes differ. The mapping checks the spine and head axes against observed longitudinal and lateral or facial directions, then reorders compatible SDK axes into the SKEL neutral convention. Foot orientation also requires a side-dependent sign correction and consistency with the observed foot direction. When a full frame is unavailable the solver can use supported point directions. The predicted rotation is measured relative to that bone's neutral orientation for the chosen shape. These checks do not provide a subject-specific calibration.

`utils/processing/skel_pose_parameters.py` selects active entries from all 46 pose parameters and supplies limits and prior weights. For example, head twist needs a face direction or validated head frame, and toe flexion needs a compatible foot frame. Unsupported parameters retain their initial values. The result records their indices and reasons in `optimization.frozen_reasons`. An active parameter may still be weakly constrained or coupled to other angles.

Pure calculations use functions where suitable. SDK resources and temporal processing may require stateful objects; placing them under `utils` does not make them global or stateless. Native SDK handles remain within adapters, and external callers receive project data types with explicit ownership rules for any shared buffers.

Input readers and storage modules have separate roles: readers expose frames for analysis, while storage tools handle persistence and encoding. Current K4ABT topology lives with its concrete model. Future reusable skeletal definitions belong under `inference/skeleton/definitions`, with their shared data structures under `types`.

### CLI and API

`cli/main.py` exposes `offline`, `skeleton` and `serve`. The public `pdse skeleton` command and the API's `pdse.runtime.skeleton` worker share the argument definitions in `cli/skeleton.py`. Both call `runtime/skeleton.py` to run the fit and report its result. The API also submits acquisition, calibration and surface-analysis workers through internal module entry points.

`GET /api/v1/capabilities` reports supported inputs, device options and local file availability. `utils/storage/skel_models.py` resolves the default `models/skel/v<version>` directory and lists templates with nonempty local weight files. The CLI accepts a trusted model directory override. HTTP clients select only a listed template and version. The fit worker loads the trusted local weights, records their SHA-256, checks model compatibility and requires CUDA.

The API manages external calls and delegates task and session execution to `runtime`. Interactive 3D visualization, user controls, and playback interfaces belong in the separate 3D-VisualPanel repository. Backend rendering is limited to generated previews and exportable annotations.

## Dependency and Data Rules

- Shared types do not depend on implementations, entry points, or transport layers.
- Input and inference implementations use SDK adapters rather than exposing native handles to workflows.
- Workflows select concrete inference implementations explicitly and reuse supporting utilities.
- Runtime invokes analysis workflows; analysis components do not depend on real-time scheduling or HTTP requests.
- Raw model output remains distinguishable from filtered, completed, or constrained results. Derived data records its source and applicable quality information.
- Model weights, third-party repositories, recordings, and generated results remain outside `src`. Generated outputs belong in the Git-ignored `outputs` directory.
- Tests, deployment configuration, and environment setup remain outside the application package.

## Current Implementation Scope

The CLI and FastAPI both support RGBD photo and MKV inference with masks. Both can fit SKEL to one saved observation. FastAPI also exposes camera recording, interval photography, dual-camera capture, extrinsics, overlap validation, live and saved RGB previews, live aligned point clouds, IMU-assisted floor calibration and four-stage single-photo surface analysis. The service manages resources and reports serialized task updates through SSE.

Single-frame posture measurements are available through Python and FastAPI. RGB-only inference, real-time analysis, video surface fusion, multi-frame fitting and motion metrics remain planned.

### Synchronized K4ABT inference

`inputs/rig.py` verifies the recorded calibration ID and ordered devices. It reads numbered photos or streams the two MKV tracks by their separate capture IDs from the validated pair index. Playback clocks can have different origins. Each track must maintain a fixed offset from its original depth, IR and color timestamps.

`runtime/rig_inference.py` runs a tracker per lens. The camera A frame remains the primary observation. A single photo pair uses `rgbd_photo`. A sequence uses the multi-frame `rgbd_recording` contract and keeps the original kind in `rig.media_kind`. Only a validated A floor from the linked calibration becomes a floor reference. Each pair records the original bodies, live and playback timestamps, pair index, corrected depth skew, association and per-joint sources. The two native mask groups retain their own body ID order. The HTTP worker stages both groups and the result privately. The service validates their correspondence, checks cancellation and publishes the JSON last.

`pipeline/rig_fusion.py` transforms B points by R and t in millimetres and left-composes R with valid WXYZ orientations. Association requires three or more reliable shared torso anchors. The median distance must be within 150 mm and each person must be the other's nearest candidate with at least 60 mm separation from alternatives. Association does not require equal tracking IDs. Ambiguous or unmatched A bodies retain their original observations. The two raw body lists stay in `frames[].views`, including B-only people in `views.b`.

The CLI `--fusion-strategy` and HTTP `fusion_strategy` field populate `OfflineConfig.fusion_strategy`. Dual-camera results record the choice in `processing.fusion_strategy`. Single-camera inference is unchanged. `utils/constants/fusion_configs.py` defines the choices, thresholds, chains and costs. Both strategies implement `BodyFusion.apply` from `pipeline/fusion/base.py` and write output joints and diagnostics separately from the source observations.

- **`confidence` baseline.** `pipeline/fusion/confidence.py` processes each pair independently. Medium and high confidence have weights 1 and 2. Reliable B joints can fill low or missing A observations. If two reliable positions disagree by more than 150 mm, A wins. Otherwise the solver weights their positions and blends compatible orientations.
- **`kinematic` default.** `pipeline/fusion/kinematic.py` uses the same rule for torso joints. For the head and each limb, it evaluates A, B and a blend relative to the neck, shoulder or hip anchor. A blend uses one pair of weights for the whole chain and requires at least medium confidence throughout both views, absolute differences within 150 mm and anchor-relative differences within 100 mm. The solver scores confidence and deviations from median segment lengths estimated from reliable raw observations in the current track. A length deviation over 20% rules out the blend. The selected chain attaches to the fused torso anchor.

Each photo pair forms its own track, including photos in a multi-frame session. For `kinematic` video, the runtime detaches RGBD and mask buffers before accumulating keypoints and metadata. `fuse_sequence` groups consecutive matches by `(body_id_a, body_id_b)`. Missing or ambiguous matches, a change in either ID, a non-increasing A timestamp or a gap above 500 ms break continuity. Second-order dynamic programming selects one source per chain per frame, penalizing relative velocity, acceleration and source changes. The solver can use later observations within the same segment. Results retain A’s frame and body order.

Each `frames[].association.bodies[]` entry reports match status and joint sources. Matched `kinematic` entries add `chain_sources` (`a`, `b`, `both`) and `uncertain_chains`. Weak anchors and inconsistent lengths flag a chain. When views disagree by more than 150 mm, the solver also compares the best full-track costs conditioned on choosing A or B at that frame. A margin below the cost of dropping one joint from medium to low confidence flags the chain as uncertain. Its non-anchor joints receive at most low confidence. These thresholds and costs are engineering settings that require evaluation against independent reference data.

## Implemented VisualPanel boundary

The optional `api/app.py` and `api/schemas.py` expose file listing/inspection/read/upload/deletion and serialized jobs. `utils/storage/library.py` creates `json`, `videos`, `photos`, `masks`, `calibrations`, `analyses`, `skeletons`, `rigs` and private `.jobs` directories, validates allowed filesystem roots, and performs exact-file operations without storing any browser hiding/reference metadata.

`RigRepository` resolves dual media IDs in the public video and photo directories using the short ID suffix and the full manifest ID. The library exposes each session as a single resource with `camera_mode=dual`, pair count, ordered serials and optional calibration ID. The resource API accepts the whole session for inference, master previews, inspection, ZIP download and deletion. It rejects access to individual members. `rig_resources.py` checks the inventory, verifies the pair index or photo data before export and removal, streams the ZIP in bounded chunks, and deletes only known files.

Published resources under `outputs/` use mode `0755` for directories and `0644` for regular files. These modes let host users with access to the parent path read results across the Docker bind mount. Only the owner has write permission. The publication rules exclude the private `.jobs/` directory and its logs, staging data and previews.

`GET /api/v1/resources/rgb/preview` uses the saved capture reader above. Each app instance allows two concurrent MKV previews and returns HTTP 429 when both slots are busy. Previewing requires the source capture. Keypoint-only fitting and reading a saved fit work without it.

`GET /api/v1/skeletons/point-cloud` shares the preview semaphore and uses `runtime/skeleton_preview.py` to verify the selected `path`, `keypoints_sha256`, `frame_id` and `body_id` in `directory`. It reuses the same media and mask loader without loading SKEL. Each view carries its own capture identity and a deterministic sample of XYZ triples in camera A millimeters. The response is uncached and independent of the fitting strategy.

`GET /api/v1/resources/file` with `fingerprint=sha256` returns the keypoint JSON bytes and their SHA-256 in a quoted ETag. The viewer and HTTP fit checks share a 50 MiB JSON limit. The CLI can read larger inputs. `POST /api/v1/jobs/skeleton` requires the resource path, unquoted digest, recorded `frame_id` and `body_id`, template `gender` and `version`. The job manager verifies the digest, observation, constraints and local template before starting a serialized worker.

`utils/storage/skeleton.py` writes `skeleton.obj` and `skin.obj` to a new directory and atomically publishes `result.json` last. The CLI uses its requested output directory. Service workers stage under `.jobs`. Before publication, `runtime/jobs.py` validates the group, matches the strategy, source path, digest, frame, timestamp, body and template to the request, and rechecks the source digest. Under the job lock it checks cancellation and destination availability, then renames the group to `skeletons/<capture>-skeleton-<short-id>`. The name uses the sanitized original capture basename without `.mkv` and the first eight characters of the job ID. The job reports the directory name as `skeleton_id` and cleans staging before the completion event.

`GET /api/v1/skeletons` lists complete CLI and service runs under `skeletons` newest first, optionally filtered by `keypoints_sha256`, `frame_id` and `body_id`. Each item includes `source_file` and `input_type` from the recorded input so a client can match the original photo or recording. Both discovery and `GET /api/v1/skeletons/file` validate the manifest (up to 2 MiB) and require all three artifacts to be nonempty regular files. The list skips incomplete, invalid or inaccessible entries. The manifest requires a positive constraint count matching the active position mapping and residual counts. The minimum of eight applies when preparing a fit. The file endpoint accepts a directory `id` and only `result.json` (default), `skeleton.obj` or `skin.obj`. Generic resource operations exclude staging and published skeleton files. The [usage guide](../../README.md#single-frame-skel-fitting) describes the client contract.

`GET /api/v1/analyses/posture?skeleton_id=…&directory=outputs` uses `read_skeleton_by_id` to apply the same ID and complete-group checks as the skeleton file endpoint. It passes the validated v1 or v2 manifest directly to `analyze_posture` and returns the report with a top-level `skeleton_id` and `Cache-Control: no-store`. The request creates no analysis job or report file.

The CLI accepts an optional `--resource-root` for local refinement. HTTP jobs use the selected library. Neither interface requests height or weight. New writes use `pdse.skeleton.v2`. In v2, `parameters.betas_fixed` means the pose optimizer and local refinement hold the ten coefficients fixed. `shape.source` distinguishes an estimate with segment diagnostics from a template fallback with a reason. The reader also validates v1 runs, which require ten fixed zero coefficients. VisualPanel's **FIT QUALITY** button opens the diagnostics dialog for either version. The backend supplies all fit metrics, including the v2 shoulder and angular errors, shape estimate, stage losses and pose parameter states.

`pipeline/back_surface.py` implements the explicit single-photo workflow: validate existing inference resources, retain original frame/body identity, freeze inputs and the accepted floor reference, project depth, select the torso candidate, and publish results. It directly uses `utils/adapters/k4a/geometry.py` and `analysis/back_surface.py`; API handlers contain no geometry. `runtime/analysis.py` runs the workflow in an isolated Microsoft SDK process through the existing serialized job manager. Video selection and fusion will be separate modules around this reusable photo workflow.

The additive native projection API takes raw calibration and a complete depth buffer, independently of camera/IMU/tracker state, and returns an organized XYZ image copied before native release. `utils/geometry/transforms.py` matches the existing camera-origin viewer frame with `+Y=-n`. `analysis/back_surface.py` uses masks, reliable shoulders/hips/neck, depth continuity and a connected torso component; it preserves original pixels and full points. `utils/geometry/surface.py` builds a measured pixel mesh and a fixed torso frame; `utils/geometry/contours.py` implements shared-edge marching triangles. `analysis/back_contours.py` produces dense horizontal profiles plus independent height/depth previews. `analysis/spinal_surface.py` detects multi-scale depth-curvature candidates, connects them with a second-order dynamic path, and regularizes/reprojects a spinal surface estimate. It never substitutes a geometric centre line when depth evidence is insufficient. Hole boundaries stay open and original geometry is retained. All four stages run explicitly in `pipeline/back_surface.py`, without new SDK/model calls for the final two stages. `utils/storage/analyses.py` publishes v2 manifests and per-stage artifacts atomically under `analyses`, with input paths/fingerprints and a frozen floor snapshot. Failed/cancelled stages preserve earlier results; complete rejected-reference diagnostics are allowlisted separately from incomplete artifacts. Old two-stage v1 records are intentionally unsupported. Dedicated discovery and allowlisted read endpoints survive service restarts without introducing a browser-state registry. Temporal fusion and asymmetry analysis remain planned.

Masks are complete resource groups. `utils/storage/mask_resources.py` validates their index and exact frame layout, verifies decoded sizes/checksums and tracking-ID mappings during transfer, exports ZIPs through temporary disk, and deletes only the validated group. Uploads are validated privately before unique publication under `masks`; source and keypoint references remain in the index. Resource listing exposes those references and completion status without adding fields to keypoint JSON. The API reuses listing, inspection, upload, download and deletion operations rather than introducing an Analysis-specific resource registry.

`runtime/jobs.py` serializes recording, photography, inference, calibration, analysis and skeleton fitting. `runtime/capture.py` owns one camera input in an Orbbec subprocess. Its SDK adapter writes the same captures to MKV and its RGB MJPEG bytes provide a bounded latest-frame preview. The camera factory still only creates inputs; SDK recording handles remain inside the adapter. Recording is published only after orderly flush/close and an SDK depth/IR playback check. The API serves a current JPEG without opening the camera, rejects stale frames, and removes temporary preview files when a job ends. Inference invokes the project CLI in a separate Microsoft SDK process. This preserves environment isolation and does not move analysis algorithms into API handlers. A job's active input/output cannot be deleted through the API. In-memory job state and per-job diagnostics are runtime concerns, separate from the browser's resource list preferences.

The CLI `serve` command runs this optional FastAPI wrapper. Existing offline CLI operation remains available. Generated uploads, recordings, results and logs stay under Git-ignored `outputs`.

`runtime/calibration.py` owns an exclusive camera session created by `inputs/cameras/factory.py`, in the same isolated Orbbec environment as recording. Additive adapter functions expose IMU samples, ACCEL-to-DEPTH rotation and sampled depth-camera XYZ points without leaking SDK handles. `utils/geometry/native` contains the repository-owned, SDK-independent stationary-gravity and floor algorithms. The `pdse_geometry` target exposes their JSON boundary to `utils/geometry/floor.py`. A single geometry thread consumes immutable windows while SDK acquisition remains on the camera thread. No model factory, inference registry, or API-side geometry is introduced.

`utils/storage/calibrations.py` publishes atomic latest snapshots and immutable accepted attempt files, and discovers validated accepted references independently of camera jobs. `GET /api/v1/calibrations` exposes that discovery within the allowed resource root. The job manager provides camera exclusion, stop/timeout cleanup, bounded latest-state SSE, duplicate-request prevention, and stale-data handling. Accepted planes retain millimetres and the depth-camera coordinate definition. Live calibration data uses its own SSE stream only while the calibration page is active; general job events retain small progress payloads. The frontend draws these backend results and does not fit planes.

Before processing any frame, `runtime/offline.py` snapshots the latest accepted floor reference from the job's resource directory. `ResultWriter` embeds its complete JSON and identity/path in `floor_calibration`, with selection/application metadata; absent references are null. K4ABT positions, the input's intrinsic/extrinsic camera calibration, timestamps and quality remain unchanged. The UI uses this frozen reference for display; legacy files may fall back to the latest accepted reference. The CLI can select a separate floor-reference directory, while HTTP jobs explicitly pass their own resource root. No SDK handles or mutable live-session state enter result metadata.

The same K4ABT frame also supplies a depth-aligned CUSTOM8 body-index map. The native tracker owns the image reference until its next prediction or close; `_native.py` copies it into an owned `Image` after validating dimensions and timestamp. `types/results.py` carries this optional image to the workflow but excludes it from keypoint serialization. There is no extra inference stage or model registry.

`utils/storage/masks.py` streams a separate `pdse.body-masks.v1` index and zlib-compressed per-frame maps under `outputs/masks/<source-name>-masks-<run-id>/`. Its index preserves frame identity, per-frame index-to-tracking-ID mappings, row strides, checksums, missing/unavailable states and source/keypoint paths. The original resource name determines the group name; keypoint JSON contains no mask reference. `runtime/offline.py` feeds both writers from one prediction and retains existing frame limits. `runtime/jobs.py` stages child mask output privately, validates correspondence, publishes only after successful child completion, and cleans staging after cancellation or failure. Mask storage introduces no new third-party dependencies. Frame selection, back-region extraction and derived surface artifacts remain outside this inference change.

Job state changes use a condition and bounded latest snapshot in `runtime/jobs.py`. The API exposes general job changes through one shared SSE connection per client page/service: progress is pushed without job queries, while completion triggers a fresh task/resource snapshot. A separate completion revision prevents a slow client from losing a completion when several updates coalesce. Completion notifications follow file publication/cleanup; idle streams send keepalive comments rather than repeated requests. Reconnection reads a fresh snapshot instead of persisting an event history.

The calibration page additionally opens a dedicated, session-scoped calibration SSE stream for live IMU/point data. It closes that stream on cleanup; this does not add idle job polling.
