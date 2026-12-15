# Source Code Architecture

## Scope

This document covers RGBD acquisition, offline keypoints and masks, IMU-assisted floor calibration, single-photo back-surface analysis, single-frame SKEL fitting, and the optional FastAPI service.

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
│   └── cameras/
│       ├── config.py              # Camera/capture validation
│       ├── factory.py             # Explicit camera creation
│       └── femto_bolt.py           # Acquisition, recording, IMU and points
├── inference/keypoints/rgbd/
│   └── k4abt.py                   # Explicit model and native skeleton definition
├── inference/skeleton/
│   └── skel.py                    # SKEL loading, validation and forward pass
├── analysis/
│   ├── back_surface.py            # Visible torso/back candidate extraction
│   ├── back_contours.py           # Height/depth sections and profiles
│   └── spinal_surface.py          # Surface-evidence candidates and estimated path
├── pipeline/
│   ├── keypoints_to_skeleton.py   # Select one observation, fit and publish
│   ├── skel_pose_optimization.py  # Initialization, losses and L-BFGS stages
│   └── back_surface.py            # Explicit four-stage photo workflow
├── runtime/
│   ├── offline.py                 # Photo/MKV -> one prediction -> JSON and masks
│   ├── jobs.py                    # Serialized tasks, processes and job events
│   ├── capture.py                 # Recording/photography and shared RGB preview
│   ├── calibration.py             # Exclusive live IMU/depth calibration worker
│   ├── skeleton.py                # Fit worker, result summary and error reporting
│   └── analysis.py                # Offline photo-analysis worker
├── utils/
│   ├── adapters/k4a/
│   │   ├── _native.py             # Native reads, capture advance and owned copies
│   │   ├── sensor.py              # Camera/recording/IMU/point SDK calls
│   │   ├── playback.py            # Recording SDK ownership
│   │   ├── body_tracking.py       # Tracker ownership
│   │   ├── geometry.py            # Offline depth projection context
│   │   └── native/bridge.cpp      # C++ SDK boundary
│   ├── geometry/
│   │   ├── floor.py               # Python boundary for the native floor solver
│   │   ├── transforms.py          # Floor frames, SKEL conversions and Kabsch rotation
│   │   ├── surface.py             # Pixel mesh and torso frame
│   │   ├── contours.py            # Shared-edge marching triangles
│   │   └── native/
│   │       ├── gravity.hpp        # Stationary IMU/gravity checks
│   │       ├── floor.hpp          # SDK-independent floor estimation
│   │       └── solve.cpp          # Solver JSON boundary
│   ├── processing/
│   │   └── k4abt_skel.py          # Joint mapping, filtering and constraint validation
│   └── storage/
│       ├── results.py            # Keypoint JSON publication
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
| Skeletal estimation | Additional constraints, individual shape and multi-frame estimation when supported by the observations |
| General analysis | `analysis/angles.py`, `posture.py`, `curvature.py`, `motion.py`, and `statistics.py` for declared pose/motion metrics |
| Shared orchestration | `pipeline/analyzer.py`, `pipeline/config.py`, and explicit RGB/RGBD workflows when shared composition is needed |
| Real-time runtime | `runtime/realtime.py` and session lifecycle modules for bounded acquisition/inference scheduling |
| Supporting functions | Additional geometry utilities, temporal filtering, association and completion under `utils/processing`, and generated previews/annotations under `utils/rendering` as introduced |
| API organization | Separate `api/routes/` modules when route splitting is warranted; capability discovery expands only with supported backend behavior |

## Module Responsibilities

### Shared Types

`types` defines the data exchanged between modules independently of camera SDKs, model frameworks and HTTP. `types/config.py` holds `OfflineConfig`, `K4ABTConfig` and `SKELConfig`. The CLI, API schemas, template discovery and result validation share the SKEL template choices (`female`, `male`) and versions (`1.1.1`, `3.0.2`). `SKELConfig` resolves the weight filename and loader version, including unversioned files for `1.1.1`. Camera settings live in `inputs/cameras/config.py`, and `types/analysis.py` declares the surface-analysis schema and stages.

Frame types retain acquisition timestamps and identifiers. Results separately record processing times, model versions, quality, and provenance. Two-dimensional coordinates, relative three-dimensional estimates, and physically scaled three-dimensional positions must remain distinguishable.

`types/skeleton.py` defines `SkeletonObservation`, `JointConstraint`, `TriangleMesh`, `SkeletonFit`, and `SkeletonFitError`. The `pdse.skeleton.v1` output records the original observation separately from model parameters, topology, positions, orientations and residuals.

### Inputs and Camera Factories

`inputs` obtains data and returns a common frame representation. It does not perform human pose inference. File readers and camera implementations share lifecycle operations and report their available streams and calibration information.

`runtime/offline.py` selects `RGBDPhoto` for a directory or `RGBDRecording` for a recording. Camera workers use `inputs/cameras/factory.py` to create `FemtoBoltCamera` and validate device selection, RGB/RGBD mode, resolution, depth mode and frame rate.

`inputs/preview.py` returns the original MJPEG color bytes only when the camera calibration ID, capture ID and capture timestamp match the observation. Photos retain their original IDs. Each MKV preview scans forward from capture zero, counting captures without depth. `RGBDRecording.read_at` uses the adapter method `advance` to skip intermediate captures without copying their image buffers into Python. The target uses the same read path as offline inference. Cost grows with the capture index.

RGB input may omit depth and depth calibration. RGBD input must preserve stream correspondence, timestamps, depth units, alignment status, and the calibration required by downstream operations. Camera factories do not manage analysis queues or inference threads.

### Inference

`inference/keypoints/rgbd/k4abt.py` exposes the 32 joints estimated by the Azure Kinect Body Tracking SDK (K4ABT).

`inference/skeleton/skel.py` loads and validates the SKEL model on CUDA. Its differentiable `forward(poses, betas, trans, mesh=False)` evaluates the supplied pose, shape and translation. The fitting pipeline calls it repeatedly to evaluate joint positions and requests the meshes for the final result.

Inference has no factories, model registries, or dynamic string-based model loading. Workflows directly import and instantiate the concrete implementations they use. Shared base interfaces describe lifecycle, accepted inputs, output types, and supported capabilities; introduce them when multiple implementations or callers require a common contract.

A skeletal model may consume images or RGBD data directly, or consume keypoint results. Full skeletal estimation must not be forced through a keypoint-only interface. The selected workflow explicitly defines these dependencies.

Skeleton definitions preserve native joint names, topology, left/right semantics, and versions. Mapping between models is explicit and only performed when the correspondence is defined; different models are not automatically converted into a universal 32-joint skeleton.

### Analysis

`analysis` interprets depth points, person masks, reliable keypoints, floor references, and derived surface geometry. Current modules select the visible back candidate, extract contours/profiles, and estimate a surface-evidence path. SDK depth projection is invoked by `pipeline` through an adapter; analysis modules do not acquire frames or invoke SDKs. General posture classifications, skeletal measurements, angles, and motion metrics remain planned. Each derived result declares inputs, coordinates, units, quality, provenance, and rejection/unavailability reasons.

Estimated skeletal structures and research measurements retain their definitions and sources. Spinal reference-line estimates are not treated as measured vertebral anatomy or automatically interpreted as clinical diagnoses.

### Pipeline and Runtime

Current offline inference is organized directly in `runtime/offline.py`: photo/MKV input → concrete `K4ABTModel` → keypoint and mask writers from one prediction. Current surface analysis is `runtime/analysis.py` → `pipeline/back_surface.py` → depth-projection adapter and the three `analysis` modules → per-stage storage. The photo workflow can be called independently of HTTP. A general `pipeline/analyzer.py` and explicit RGB/RGBD compositions remain future extensions, introduced only when reuse requires them.

`runtime/skeleton.py` delegates to `pipeline/keypoints_to_skeleton.py`. `prepare_skeleton` hashes and parses the same keypoint bytes, then checks the `pdse.keypoints.v1` source, `k4abt-32-v1.1` joint names, raw depth-camera coordinates, IDs and timestamp. Only `detected` or `partial` frames qualify. The selected body needs finite positions, integer confidence values (0–3) and boolean validity flags for all 32 joints. The result preserves optional WXYZ orientations and the floor calibration snapshot for display. The CLI requires a frame ID for recordings and a tracking ID for multiple bodies. `prepare_skeleton` validates the mapping and joint constraints before the fit loads PyTorch or model weights. It reads only the saved keypoints.

`fit_skeleton` reads the input through `prepare_skeleton`, passes the selected observation and constraints to `fit_observation`, and writes a new result group. `fit_observation` works in memory. It loads the model and calls the optimizer in `pipeline/skel_pose_optimization.py`.

The optimizer aligns the rest hips and shoulders with a Kabsch rotation without scaling, initializes translation from a reliable SDK pelvis or both hips, and compares lowered and rest arm poses independently on each side. PyTorch L-BFGS first fits root rotation and translation to both hips and shoulders (up to 30 iterations). The second stage refines them and selected local angles using all active pairs (up to 80 iterations). The loss combines weighted position errors with a pose prior and soft limits on selected angles. Inactive entries of the 46 pose parameters stay at their initial values. The solver has no independent head rotation constraint and keeps the head pose parameters fixed. All ten shape coefficients stay zero. SDK orientations, floor alignment and the depth-derived spinal surface line do not constrain the solver.

After optimization, `fit_observation` runs the final forward pass and evaluates residuals. It returns 24 SKEL joint positions and both meshes in depth-camera millimeters, plus rotation matrices from each bone’s local frame to the depth camera. Pose angles and translation remain in solver coordinates (radians and meters). The meshes show the posed template and cannot establish individual bone geometry or a clinical diagnosis.

Before/after errors use the same active pairs. A reliable pelvis has a separate diagnostic and carries no weight in the loss or aggregate errors. Residuals measure agreement with SDK estimates. They cannot establish anatomical accuracy. A successful fit may have reached an iteration or evaluation limit, so the result records stage termination reasons and warnings.

`runtime/jobs.py` serializes recording, photography, inference, calibration, surface-analysis, and skeleton jobs. Acquisition/calibration workers run in an isolated Orbbec process. K4ABT inference and offline surface projection use Microsoft SDK processes. SKEL fitting runs in a separate Python worker with `third_party/SKEL` on its import path. Calibration keeps acquisition responsive while a geometry thread fits immutable windows. Real-time human analysis scheduling, bounded inference queues, frame policies, and latency reporting remain planned and must reuse applicable workflows when introduced.

Tracking, filtering, and historical state belong to an analysis instance or session, not global variables. Session changes and discontinuities trigger the appropriate state reset. Real-time results preserve frame association and never substitute stale results for the current frame.

### Utilities

`utils` groups supporting functionality into explicit subpackages. Modules import the tools they need from their specific location; avoid a catch-all utility file or broad package-level re-exports.

| Subpackage | Responsibility |
| --- | --- |
| `geometry` | Reusable spatial mathematics, projection, and coordinate transformations |
| `processing` | Joint mapping, quality filtering and constraint validation |
| `adapters` | External SDK calls, native data conversion, handle ownership, and resource release |
| `storage` | Serialization and persistence of inputs and analysis results |
| `rendering` (planned) | Generated annotation images and depth previews; current acquisition JPEGs reuse camera captures |

`utils/geometry/transforms.py` converts camera millimeters to solver meters via `(x, -y, -z) / 1000`, converts fitted geometry and bone orientations back to camera coordinates, and provides the Kabsch rotation used for initialization.

`utils/processing/k4abt_skel.py` maps up to 12 positions to SKEL joint centers. On each side, hip, knee, ankle, shoulder, elbow and wrist map respectively to `femur`, `tibia`, `talus`, `humerus`, `ulna` and `hand`. A joint must be valid with confidence ≥ 2 and have its proximal chain available. A fit requires at least eight active pairs, including both hips, both shoulders, one knee and one elbow. Degenerate torso geometry and inconsistent left/right directions are rejected. The mapping records active weights and exclusion reasons.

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

The CLI and FastAPI both support RGBD photo and MKV inference with masks. Both can fit SKEL to one saved observation. FastAPI also exposes camera recording, interval photography, live and saved RGB previews, IMU-assisted floor calibration and four-stage single-photo surface analysis. The service manages resources and reports serialized task updates through SSE.

RGB-only inference, real-time human analysis, video surface fusion, individual shape fitting, multi-frame fitting and general posture/motion metrics remain planned.

## Implemented VisualPanel boundary

The optional `api/app.py` and `api/schemas.py` expose file listing/inspection/read/upload/deletion and serialized jobs. `utils/storage/library.py` creates `json`, `videos`, `photos`, `masks`, `calibrations`, `analyses`, `skeletons` and private `.jobs` directories without moving existing files, validates allowed filesystem roots, and performs exact-file operations without storing any browser hiding/reference metadata.

`GET /api/v1/resources/rgb/preview` uses the saved capture reader above. Each app instance allows two concurrent MKV previews and returns HTTP 429 when both slots are busy. Previewing requires the source capture. Fitting and reading saved fits work without it.

`GET /api/v1/resources/file` with `fingerprint=sha256` returns the keypoint JSON bytes and their SHA-256 in a quoted ETag. The viewer and HTTP fit checks share a 50 MiB JSON limit. The CLI can read larger inputs. `POST /api/v1/jobs/skeleton` requires the resource path, unquoted digest, recorded `frame_id` and `body_id`, template `gender` and `version`. The job manager verifies the digest, observation, constraints and local template before starting a serialized worker.

`utils/storage/skeleton.py` writes `skeleton.obj` and `skin.obj` to a new directory and atomically publishes `result.json` last. The CLI uses its requested output directory. Service workers stage under `.jobs`. Before publication, `runtime/jobs.py` validates the group, matches the source path, digest, frame, timestamp, body and template to the request, and rechecks the source digest. Under the job lock it checks cancellation and destination availability, then renames the group to `skeletons/<capture>-skeleton-<short-id>`. The name uses the sanitized original capture basename without `.mkv` and the first eight characters of the job ID. The job reports the directory name as `skeleton_id` and cleans staging before the completion event.

`GET /api/v1/skeletons` lists complete CLI and service runs under `skeletons` newest first, optionally filtered by `keypoints_sha256`, `frame_id` and `body_id`. Both discovery and `GET /api/v1/skeletons/file` validate the `pdse.skeleton.v1` manifest (up to 2 MiB) and require all three artifacts to be nonempty regular files. The list skips incomplete, invalid or inaccessible entries. The manifest requires a positive constraint count matching the active mapping and residual counts. The minimum of eight applies when preparing a fit. The file endpoint accepts a directory `id` and only `result.json` (default), `skeleton.obj` or `skin.obj`. Generic resource operations exclude staging and published skeleton files. The [usage guide](../../README.md#single-frame-skel-fitting) describes the client contract.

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
