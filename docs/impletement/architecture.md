# Source Code Architecture

## Scope

This document defines the planned source structure for 3D-PDSE. It covers static RGB and RGBD analysis, offline recordings, real-time camera analysis, keypoint detection, skeletal estimation, and subsequent pose and motion analysis.

The structure is a development plan, not a statement that all modules are implemented. Create modules as their functionality is introduced. Package initialization files are omitted from the tree for readability.

## Source Layout

```text
src/
└── pdse/
    ├── types/                         # Shared project data types
    │   ├── config.py                  # Input and model configuration types
    │   ├── frames.py                  # RGB/RGBD frames, IDs, acquisition times
    │   ├── calibration.py             # Camera calibration, coordinates, units
    │   ├── keypoints.py               # Keypoints, confidence, validity, provenance
    │   ├── skeleton.py                # Topology, skeletal poses, extended structures
    │   ├── results.py                 # Structured frame-level analysis results
    │   └── status.py                  # Detection, error, and execution states
    │
    ├── inputs/                        # File input and device acquisition
    │   ├── base.py                    # Common input lifecycle and frame interface
    │   ├── factory.py                 # Input selection from configuration
    │   ├── images.py                  # RGB images and static RGBD input groups
    │   ├── video.py                   # Conventional video input
    │   ├── recordings.py              # RGBD recording input, including K4A MKV
    │   └── cameras/
    │       ├── base.py                # Camera interface and supported capabilities
    │       ├── config.py              # Device selection, capture modes, stream settings
    │       ├── factory.py             # Camera construction and mode validation
    │       ├── rgb_camera.py          # Conventional RGB camera acquisition
    │       ├── femto_bolt.py          # Orbbec Femto Bolt acquisition
    │       └── azure_kinect.py        # Future Azure Kinect acquisition
    │
    ├── inference/                     # Keypoint inference and skeletal estimation
    │   ├── keypoints/
    │   │   ├── base.py                # Common keypoint model interface
    │   │   ├── rgb/
    │   │   │   └── <model_name>.py    # Individual RGB model implementations
    │   │   └── rgbd/
    │   │       └── k4abt.py           # Azure Kinect Body Tracking implementation
    │   └── skeleton/
    │       ├── base.py                # Skeletal estimator interface and capabilities
    │       ├── definitions/           # Named and versioned skeletal definitions
    │       ├── construction.py        # Basic skeleton construction from keypoints
    │       ├── constraints.py         # Bone-length and kinematic constraints
    │       ├── segments.py            # Body segments and local reference frames
    │       ├── extensions/
    │       │   ├── pelvis.py          # Pelvic orientation and derived joints
    │       │   ├── trunk.py           # Trunk axes and related derived structures
    │       │   └── spine.py           # Research estimates of spinal reference lines
    │       └── models/
    │           └── <model_name>.py    # Full skeletal estimation model implementations
    │
    ├── analysis/                      # Pose interpretation and motion measurements
    │   ├── angles.py                  # Joint and segment angles
    │   ├── posture.py                 # Posture categories, alignment, asymmetry
    │   ├── curvature.py               # Reference-line deviation, bending, curvature
    │   ├── motion.py                  # Trajectories and range of motion
    │   └── statistics.py              # Temporal summaries and valid-data proportions
    │
    ├── pipeline/                      # Analysis composition and public analysis entry
    │   ├── analyzer.py                # Shared analysis orchestration
    │   ├── config.py                  # Workflow settings and enabled analysis steps
    │   └── workflows/
    │       ├── rgb.py                 # Explicit RGB model and processing composition
    │       └── rgbd.py                # Explicit RGBD model and processing composition
    │
    ├── runtime/                       # Task execution and continuous operation
    │   ├── offline.py                 # Static, video, and recording analysis execution
    │   ├── realtime.py                # Capture scheduling, bounded queues, frame policies
    │   └── sessions.py                # Session lifecycle, cancellation, execution state
    │
    ├── utils/                         # Supporting modules grouped by responsibility
    │   ├── geometry/
    │   │   ├── projection.py          # Projection and depth back-projection
    │   │   ├── transforms.py          # Coordinate-frame transformations
    │   │   └── rotations.py           # Quaternion and rotation-matrix operations
    │   ├── processing/
    │   │   ├── quality.py             # Quality assessment and anomaly flags
    │   │   ├── mapping.py             # Explicit keypoint and skeleton mappings
    │   │   ├── filtering.py           # Temporal filtering and smoothing
    │   │   ├── association.py         # Cross-frame person association when required
    │   │   └── completion.py          # Missing-data completion with provenance
    │   ├── adapters/
    │   │   └── k4a/
    │   │       ├── sensor.py          # Sensor SDK bindings and calibration access
    │   │       ├── playback.py        # Recording playback SDK bindings
    │   │       └── body_tracking.py   # Tracking SDK bindings and native resource handling
    │   ├── storage/
    │   │   ├── serialization.py       # Versioned result encoding and decoding
    │   │   ├── recordings.py          # Raw input and recording persistence
    │   │   └── results.py             # Analysis result persistence and retrieval
    │   └── rendering/
    │       ├── overlay.py             # Exportable 2D keypoint and skeleton annotations
    │       └── depth_preview.py       # Depth visualization for preview
    │
    ├── cli/
    │   └── main.py                    # Command-line arguments and application entry
    │
    └── api/
        ├── app.py                     # FastAPI application assembly
        ├── schemas.py                 # HTTP request and response schemas
        └── routes/
            ├── capabilities.py        # Supported inputs, models, skeletons, measurements
            ├── analysis.py            # Single-input analysis endpoints
            ├── tasks.py               # Offline task submission, progress, results
            └── sessions.py            # Real-time session control and result delivery
```

`<model_name>.py` denotes a future file named after the selected model; it is not a literal filename to create.

## Module Responsibilities

### Shared Types

`types` defines the data exchanged between modules without depending on camera SDKs, model frameworks, or HTTP transport. Input and model configuration types belong in `types/config.py`; workflow composition belongs in `pipeline/config.py`; camera-specific capture settings belong in `inputs/cameras/config.py`.

Frame types retain acquisition timestamps and identifiers. Results separately record processing times, model versions, quality, and provenance. Two-dimensional coordinates, relative three-dimensional estimates, and physically scaled three-dimensional positions must remain distinguishable.

`types/skeleton.py` supports more than joint locations: skeletal topology, segment orientation, local rotations, model parameters, and derived structures can be represented as supported by each estimator. Extended results remain distinguishable from basic keypoint results.

### Inputs and Camera Factories

`inputs` obtains data and returns a common frame representation. It does not perform human pose inference. File readers and camera implementations share lifecycle operations and report their available streams and calibration information.

`inputs/factory.py` selects the input source category. Camera creation is delegated to `inputs/cameras/factory.py`, which selects a concrete camera implementation using user configuration and validates device selection, RGB/RGBD mode, resolution, depth mode, and frame rate. Unsupported combinations produce explicit errors rather than silently selecting different settings.

RGB input may omit depth and depth calibration. RGBD input must preserve stream correspondence, timestamps, depth units, alignment status, and the calibration required by downstream operations. Camera factories do not manage analysis queues or inference threads.

### Inference

`inference/keypoints` contains the concrete RGB and RGBD keypoint models. `inference/skeleton` contains basic construction, geometric or kinematic estimation, extended structures, and future models that estimate complete skeletal representations.

Inference has no factories, model registries, or dynamic string-based model loading. Workflows directly import and instantiate the concrete implementations they use. Shared base interfaces describe lifecycle, accepted inputs, output types, and supported capabilities; introduce them when multiple implementations or callers require a common contract.

A skeletal model may consume images or RGBD data directly, or consume keypoint results. Full skeletal estimation must not be forced through a keypoint-only interface. The selected workflow explicitly defines these dependencies.

Skeleton definitions preserve native joint names, topology, left/right semantics, and versions. Mapping between models is explicit and only performed when the correspondence is defined; different models are not automatically converted into a universal 32-joint skeleton.

### Analysis

`analysis` interprets keypoints and skeletal structures to produce posture classifications and measurements. It does not acquire frames or invoke device SDKs. Each measurement declares its required inputs, reference frame, units, quality conditions, and reasons for being unavailable.

Estimated skeletal structures and research measurements retain their definitions and sources. Spinal reference-line estimates are not treated as measured vertebral anatomy or automatically interpreted as clinical diagnoses.

### Pipeline and Runtime

`pipeline/analyzer.py` provides the independent analysis entry and shared orchestration. Explicit RGB and RGBD workflows compose model calls, quality processing, skeletal estimation, and selected measurements. Shared orchestration is kept in the analyzer or reusable components rather than duplicated between workflows.

`runtime` controls how that analysis is executed over time. Offline execution traverses images, videos, or recordings. Real-time execution coordinates acquisition and inference, bounds queues, applies frame dropping or backpressure policies, and reports delays. Both reuse the same applicable workflows.

Tracking, filtering, and historical state belong to an analysis instance or session, not global variables. Session changes and discontinuities trigger the appropriate state reset. Real-time results preserve frame association and never substitute stale results for the current frame.

### Utilities

`utils` groups supporting functionality into explicit subpackages. Modules import the tools they need from their specific location; avoid a catch-all utility file or broad package-level re-exports.

| Subpackage | Responsibility |
| --- | --- |
| `geometry` | Reusable spatial mathematics, projection, and coordinate transformations |
| `processing` | Quality handling, semantic mapping, temporal filtering, association, and completion |
| `adapters` | External SDK calls, native data conversion, handle ownership, and resource release |
| `storage` | Serialization and persistence of inputs and analysis results |
| `rendering` | Backend-generated annotation images and depth previews |

Pure calculations use functions where suitable. SDK resources and temporal processing may require stateful objects; placing them under `utils` does not make them global or stateless. Native SDK handles remain within adapters, and external callers receive project data types with explicit ownership rules for any shared buffers.

Input readers and storage modules have separate roles: readers expose frames for analysis, while storage tools handle persistence and encoding. Skeletal definitions live under `inference/skeleton/definitions`; the data structures used to represent those definitions live under `types`.

### CLI and API

`cli` parses commands and invokes analysis or runtime operations. `api` exposes the same capabilities through FastAPI and translates between HTTP schemas and project types. Neither layer implements pose algorithms, skeletal estimation, or measurement calculations.

The API manages external calls and delegates task and session execution to `runtime`. Interactive 3D visualization, user controls, and playback interfaces belong in the separate 3D-VisualPanel repository. Backend rendering is limited to generated previews and exportable annotations.

## Dependency and Data Rules

- Shared types do not depend on implementations, entry points, or transport layers.
- Input and inference implementations use SDK adapters rather than exposing native handles to workflows.
- Workflows select concrete inference implementations explicitly and reuse supporting utilities.
- Runtime invokes analysis workflows; analysis components do not depend on real-time scheduling or HTTP requests.
- Raw model output remains distinguishable from filtered, completed, or constrained results. Derived data records its source and applicable quality information.
- Model weights, third-party repositories, recordings, and generated results remain outside `src`. Generated outputs belong in the Git-ignored `outputs` directory.
- Tests, deployment configuration, and environment setup remain outside the application package.

## Initial Implementation Scope

Start with the shared frame and result types, K4A adapters, RGBD recording input, the K4ABT keypoint implementation, an explicit RGBD workflow, and the CLI. Preserve joint confidence and detection states from the start.

Add static RGBD and RGB input paths to meet the first-version functional scope. Introduce live camera input, real-time scheduling, additional RGB models, skeletal estimation models, and extended measurements as their capabilities are implemented. The architecture accommodates these additions without requiring placeholder implementations for every planned module.


## Implemented VisualPanel boundary

The optional `api/app.py` and `api/schemas.py` expose file listing/inspection/read/upload/deletion and recording/inference/calibration/analysis jobs. `utils/storage/library.py` creates `json`, `videos`, `photos`, `masks`, `calibrations`, `analyses` and private `.jobs` directories without moving existing files, validates allowed filesystem roots, and performs exact-file operations without storing any browser hiding/reference metadata.

`pipeline/back_surface.py` implements the explicit single-photo workflow: validate existing inference resources, retain original frame/body identity, freeze inputs and the accepted floor reference, project depth, select the torso candidate, and publish results. It directly uses `utils/adapters/k4a/geometry.py` and `analysis/back_surface.py`; API handlers contain no geometry. `runtime/analysis.py` runs the workflow in an isolated Microsoft SDK process through the existing serialized job manager. Video selection and fusion will be separate modules around this reusable photo workflow.

The additive native projection API takes raw calibration and a complete depth buffer, independently of camera/IMU/tracker state, and returns an organized XYZ image copied before native release. `utils/geometry/transforms.py` matches the existing camera-origin viewer frame with `+Y=-n`. `analysis/back_surface.py` uses masks, reliable shoulders/hips/neck, depth continuity and a connected torso component; it preserves original pixels and full points. `utils/geometry/surface.py` builds a measured pixel mesh and a fixed torso frame; `utils/geometry/contours.py` implements shared-edge marching triangles. `analysis/back_contours.py` produces dense horizontal profiles plus independent height/depth previews. `analysis/spinal_surface.py` detects multi-scale depth-curvature candidates, connects them with a second-order dynamic path, and regularizes/reprojects a spinal surface estimate. It never substitutes a geometric centre line when depth evidence is insufficient. Hole boundaries stay open and original geometry is retained. All four stages run explicitly in `pipeline/back_surface.py`, without new SDK/model calls for the final two stages. `utils/storage/analyses.py` publishes v2 manifests and per-stage artifacts atomically under `analyses`, with input paths/fingerprints and a frozen floor snapshot. Failed/cancelled stages preserve earlier results; complete rejected-reference diagnostics are allowlisted separately from incomplete artifacts. Old two-stage v1 records are intentionally unsupported. Dedicated discovery and allowlisted read endpoints survive service restarts without introducing a browser-state registry. Temporal fusion and asymmetry analysis remain planned.

Masks are complete resource groups. `utils/storage/mask_resources.py` validates their index and exact frame layout, verifies decoded sizes/checksums and tracking-ID mappings during transfer, exports ZIPs through temporary disk, and deletes only the validated group. Uploads are validated privately before unique publication under `masks`; source and keypoint references remain in the index. Resource listing exposes those references and completion status without adding fields to keypoint JSON. The API reuses listing, inspection, upload, download and deletion operations rather than introducing an Analysis-specific resource registry.

`runtime/jobs.py` serializes recording and offline inference. `runtime/capture.py` owns one camera input in an Orbbec subprocess: its SDK adapter writes the same captures to MKV and its RGB MJPEG bytes provide a bounded latest-frame preview. The camera factory still only creates inputs; SDK recording handles remain inside the adapter. Recording is published only after orderly flush/close and an SDK depth/IR playback check. The API serves a current JPEG without opening the camera, rejects stale frames, and removes temporary preview files when a job ends. Inference invokes the project CLI in a separate Microsoft SDK process. This preserves environment isolation and does not move analysis algorithms into API handlers. A job's active input/output cannot be deleted through the API. In-memory job state and per-job diagnostics are runtime concerns, separate from the browser's resource list preferences.

The CLI `serve` command runs this optional FastAPI wrapper. Existing offline CLI operation remains available. Generated uploads, recordings, results and logs stay under Git-ignored `outputs`.

`runtime/calibration.py` owns an exclusive camera session created by `inputs/cameras/factory.py`, in the same isolated Orbbec environment as recording. Additive adapter functions expose IMU samples, ACCEL-to-DEPTH rotation and sampled depth-camera XYZ points without leaking SDK handles. `utils/geometry/native` contains the SDK-independent stationary-gravity and floor algorithms shared with the diagnostic probe. The `pdse_geometry` target exposes their JSON boundary to `utils/geometry/floor.py`. A single geometry thread consumes immutable windows while SDK acquisition remains on the camera thread. No model factory, inference registry, or API-side geometry is introduced.

`utils/storage/calibrations.py` publishes atomic latest snapshots and immutable accepted attempt files, and discovers validated accepted references independently of camera jobs. `GET /api/v1/calibrations` exposes that discovery within the allowed resource root. The job manager provides camera exclusion, stop/timeout cleanup, bounded latest-state SSE, duplicate-request prevention, and stale-data handling. Accepted planes retain millimetres and the depth-camera coordinate definition. Live calibration data uses its own SSE stream only while the calibration page is active; general job events retain small progress payloads. The frontend draws these backend results and does not fit planes.

Before processing any frame, `runtime/offline.py` snapshots the latest accepted floor reference from the job's resource directory. `ResultWriter` embeds its complete JSON and identity/path in `floor_calibration`, with selection/application metadata; absent references are null. K4ABT positions, the input's intrinsic/extrinsic camera calibration, timestamps and quality remain unchanged. The UI uses this frozen reference for display; legacy files may fall back to the latest accepted reference. The CLI can select a separate floor-reference directory, while HTTP jobs explicitly pass their own resource root. No SDK handles or mutable live-session state enter result metadata.

The same K4ABT frame also supplies a depth-aligned CUSTOM8 body-index map. The native tracker owns the image reference until its next prediction or close; `_native.py` copies it into an owned `Image` after validating dimensions and timestamp. `types/results.py` carries this optional image to the workflow but excludes it from keypoint serialization. There is no extra inference stage or model registry.

`utils/storage/masks.py` streams a separate `pdse.body-masks.v1` index and zlib-compressed per-frame maps under `outputs/masks/<source-name>-masks-<run-id>/`. Its index preserves frame identity, per-frame index-to-tracking-ID mappings, row strides, checksums, missing/unavailable states and source/keypoint paths. The original resource name determines the group name; keypoint JSON contains no mask reference. `runtime/offline.py` feeds both writers from one prediction and retains existing frame limits. `runtime/jobs.py` stages child mask output privately, validates correspondence, publishes only after successful child completion, and cleans staging after cancellation or failure. Mask storage introduces no new third-party dependencies. Frame selection, back-region extraction and derived surface artifacts remain outside this inference change.

Job state changes use a condition and bounded latest snapshot in `runtime/jobs.py`. The API exposes these through one SSE connection per client page: progress is pushed without job queries, while completion triggers a fresh task/resource snapshot. A separate completion revision prevents a slow client from losing a completion when several updates coalesce. Completion notifications follow file publication/cleanup; idle streams send keepalive comments rather than repeated requests. Reconnection reads a fresh snapshot instead of persisting an event history.
