# 3D-PDSE Functional Design

## 1. Purpose and Goals

3D-PDSE supports medical research and prototype validation in human pose and surface analysis. It provides RGBD keypoint inference, single-frame SKEL fitting, IMU-assisted floor calibration and single-photo back-surface analysis.

The analysis modules run independently of the frontend. Python and the CLI support offline keypoint inference and single-frame fitting. FastAPI exposes resources and jobs to 3D-VisualPanel. See the [architecture](../impletement/architecture.md) for implementation details and the [Chinese version](features_zh.md) for the same functional scope.

### Current Implementation Scope

- Inputs: K4A-compatible RGBD MKV recordings and complete RGBD photo folders. Every saved photo contains `color.jpg`, `depth.raw`, `infrared.raw`, and `metadata.json`, including its camera calibration and image layout. The default SKEL fit reads a saved keypoint JSON file. Local refinement also requires the original media and matching masks.
- Acquisition: Femto Bolt RGBD recording, interval photography with a configurable count, and RGB preview from the same captures. The camera factory validates device and capture configuration before acquisition.
- Inference: explicit K4ABT CPU/CUDA selection, native joint definitions and orientations, confidence and validity, original frame identities and timestamps, and separate depth-aligned body-index masks from the same prediction.
- Floor reference: live IMU/depth inspection and stationary-window plane estimation, with immutable accepted calibration files and explicit rejection reasons.
- Surface analysis: a separate single-photo workflow with Masks, Calibrated back point cloud, Surface contours, and Estimated spinal surface line stages. It reuses existing inference outputs and a frozen accepted floor reference.
- Fit one person in a photo or recording frame from saved K4ABT observations. Save the fitted joints, skeleton and skin meshes, and fit diagnostics separately from the source.
- Measure shoulder and hip height differences and tilt, trunk lean and head offset from a single standing pose in Python.
- Run `offline`, `skeleton` or `serve` from the CLI. The service serializes jobs and provides progress over SSE, cancellation and versioned results.
- Boundaries: PDSE owns algorithms, SDKs, resource I/O, and actual deletion. VisualPanel owns interactive views, playback, browser preferences, hiding, and external path references.

Planned work includes pure RGB inference, real-time pose analysis, continuous RGB playback with 2D overlays, video surface fusion, multi-frame fitting, posture classification and motion metrics. Annotation refers to automatic visualization. Manual editing and dataset management are outside the current scope.

## 2. Inputs and Use Cases

### 2.1 RGB Path

Pure RGB inference is planned. The current system captures color images and serves RGB previews for acquisition, photo analysis and comparison with a selected skeleton.

- Accept a single color image, color video, or live camera color stream.
- Detect people and 2D keypoints in images, producing 2D poses and skeletons.
- Models with the relevant capabilities may additionally produce relative 3D keypoints, 3D poses, or skeletal estimates. Trajectory capabilities for continuous input are declared by the model and analysis workflow. Outputs must state their scale basis, coordinate system, and estimated quality; unsupported capabilities must be identified explicitly.
- Distinguish 3D poses in body-relative coordinates from absolute positions in the scene. Do not promise real dimensions or global motion trajectories without sufficient scale or localization evidence.

### 2.2 RGBD Path

Current analysis accepts complete photo groups or compatible recordings with the required depth, IR, and calibration. Camera acquisition is implemented separately from offline inference; live acquisition does not imply real-time pose inference. RGBD photos preserve their original row strides and depth units. Saved depth zero remains invalid; display images do not replace raw depth.

- Accept corresponding color and depth images, supporting recorded data and live RGBD camera acquisition.
- Inputs include frame correspondence, timing information, depth units, and the necessary camera calibration. The system checks for missing, unsynchronized, or unalignable data.
- Depending on the method, use depth and calibration, or combine color and depth, to estimate 3D human keypoints and poses with physical scale. Motion trajectories for continuous input are provided according to supported capabilities; not every method is required to fuse RGB and depth during inference.
- Validate input completeness, model inference requirements, and annotation projection requirements separately. Color images may support previews or overlays; the absence of a display capability must not be treated as a core inference failure.
- Identify missing depth, occlusion, and abnormal depth while retaining the corresponding quality flags. Clearly distinguish observed surface depth from estimated internal joint centers.

### 2.3 Main Use Cases

- Static posture assessment: standard standing posture and front, side, and back views.
- Dynamic posture observation: trunk flexion and extension, lateral bending, rotation, and limb movements.
- Offline research: repeat analysis and compare results for images, videos, and RGBD recordings.
- Integration and demonstration: provide synchronized images, keypoints, skeletons, and analysis results to the visualization frontend.

Pose inference and back analysis each consume one input. Dual-camera sequences have a separate calibration workflow. Keypoint inference retains every SDK-returned body and its session-scoped tracking ID; VisualPanel can select between returned bodies. Back-surface analysis requires exactly one unambiguous tracked person in a back-facing photo. Cross-session identity, multi-person surface analysis, and explicit loss/redetection trajectory analysis are not implemented. Calibrated sessions support cross-camera association within each synchronized pair. Multi-view surface fitting and scene localization remain planned.

## 3. Core Features

### 3.1 Human Keypoint Detection

Current K4ABT output contains 32-joint 3D depth-camera positions in millimeters, WXYZ orientations, SDK confidence levels, validity, and native topology. Visibility is unavailable. `no_body`, `partial`, and `missing_depth` remain distinct. No project smoothing, completion, or skeletal constraint stage modifies the original model output. Tracking IDs do not constitute a separate trajectory-analysis feature.

The following requirements also cover future models and continuous-analysis extensions:

- Detect people and estimate keypoints for the head and neck, torso, pelvis, and upper and lower limbs.
- Provide 2D image coordinates and available 3D coordinates according to model capabilities. Record confidence or quality levels, visibility, and validity separately. Information not provided by the model must remain explicitly unknown or unsupported; these concepts must not substitute for one another or receive fabricated defaults.
- Associate the same person and keypoints across continuous input, forming trajectories with timing information and marking loss, redetection, and trajectory discontinuities.
- Report detection failure, local occlusion, and missing keypoints explicitly. Any completion must identify its source.
- Define each output skeleton's keypoint names, left/right semantics, connections, and version to avoid semantic ambiguity across input paths or models.

### 3.2 Pose Recognition and Skeleton Construction

The SDK supplies the original K4ABT topology. Single-frame SKEL fitting produces a separate model skeleton as described in Section 3.3. Posture classification, general joint-angle analysis and time-series analysis remain planned.

- Construct a human skeleton from keypoints and a consistent connection definition, covering the head and neck, torso, pelvis, and limbs.
- Output body-segment directions, joint angles, and overall posture descriptions; support recognition of predefined postures or actions such as standing, flexion and extension, and lateral bending.
- Define posture categories clearly and report unknown or low-quality states when reliable classification is not possible.
- Support time-varying pose and angle analysis for continuous input, preserving provenance for both unfiltered and processed data.
- Complete skeleton connectivity does not imply valid observations for every keypoint. Visualization and analysis must retain missing and inferred states.

### 3.3 Single-frame SKEL Fitting

Select one person in one `detected` or `partial` frame of a `pdse.keypoints.v1` photo or recording. The `k4abt-32-v1.1` observation must include joint positions in depth-camera millimeters, confidence and validity. Both camera modes start with the same single-frame keypoint solver. Dual inputs use the fused `frames[].bodies` and camera A’s recorded `frame_id` and `body_id`. Neither strategy repeats fusion.

- **Keypoints** (`keypoints`, default) fits the saved observation. **Local point cloud** (`local_point_cloud`) adds a pose and translation adjustment at fixed shape. It projects the selected person’s depth using masks from the same inference run. A matched B body contributes in A’s depth frame. Ambiguous or missing matches use A alone. **Direct depth fitting** remains disabled.

- The mapping considers 12 limb positions across both hips, knees, ankles, shoulders, elbows and wrists, plus an optional head position. Each must be valid with confidence ≥ 2 and have its required proximal joint. At least eight limb positions must qualify, including both hips, both shoulders, at least one knee and one elbow. The torso geometry must be consistent.
- PDSE estimates ten shape coefficients from reliable limb lengths, hip width and lower-weight shoulder and torso measurements. The range expands from [−2, 2] to [−3, 3] when a reliable hip-to-head path through the navel, chest and neck contributes to the estimate. It accounts for left/right disagreement and regularizes the estimate toward the selected template. Insufficient support or an estimation failure selects the template with ten zero coefficients and records a reason. No height or weight is required.
- The solver estimates the difference between the SDK and SKEL head origins from the nose and bilateral ear or eye landmarks. It accounts for the offset when estimating shape and uses the same corrected target for pose initialization and optimization. If the facial geometry is unreliable, a valid head position can still be used directly. **FIT QUALITY** shows the applied offset, landmark names and raw distance alongside the corrected errors.
- The solver holds the resulting shape fixed, aligns the torso and hip midpoints, and initializes the limbs from observed segment directions. When angular observations are available it tests one additional whole-body adjustment. Four optimization stages then fit the root, torso, limbs and full pose. All 46 pose parameters are eligible. Parameters without the required observations stay at their initial values.
- Additional keypoints can constrain directions through the spine, face, clavicles, hands and feet. The solver uses virtual landmarks where the SDK and SKEL have different joint centers. Optional WXYZ orientations contribute only where the mapped axes agree with observed directions. For example, head twist needs a validated head orientation or facial landmarks. Missing or inconsistent evidence can leave it frozen.
- The result contains 24 model joints and their orientations, the joint tree, and skeleton and skin meshes. The fit records `fit_strategy`, the selected observation and any floor reference for preview. Dual results retain `input.rig` and `input.pair_index`. Joint positions and mesh vertices stay in depth-camera millimeters.
- Missing depth, invalid masks or insufficient initial overlap stop local refinement. If no step qualifies, the solver retains the keypoint fit. In **FIT QUALITY**, `quality.surface` supplies the decision, contributing cameras, regional correspondence counts and point-to-plane errors. Weighted joint RMSE is reported separately.
- After loading a fit in VisualPanel, select **FIT QUALITY** to open the diagnostics dialog. Compare position errors in millimeters and angular errors in degrees, then inspect shoulder width and midpoint errors, shape coefficients, segment lengths, optimization stages and frozen parameters. A reliable pelvis position is reported separately. Check warnings and stop reasons even for a completed run.

Joint errors measure agreement with SDK observations. Surface errors measure agreement with visible depth samples. One frame cannot uniquely determine body shape, bone geometry or all joint rotations. Section 3.7 describes a separate estimate of a line on the visible back surface. Multi-frame shape calibration and vertebral or deformity estimates remain future work.

### 3.4 Posture and Bending Analysis

Select a standing frame from a completed v1 or v2 SKEL fit and request a report [in Python or over HTTP](../../README.md#standing-posture-measurements). The embedded accepted floor normal defines up. The horizontal projection from the right hip to the left hip defines the subject's left axis. Left crossed with up gives forward. These directions follow the subject when they turn.

| Group | Fitted landmarks and calculation | Positive sign |
| --- | --- | --- |
| `shoulders` | Left and right `humerus` centres. Subtract right height from left height (mm) and compute atan2 of the difference and horizontal span (degrees). | Left shoulder higher |
| `hips` | Left and right `femur` centres, using the same height and angle definitions. | Left hip higher |
| `trunk` | Project the hip-to-shoulder midpoint vector onto the subject's frontal and sagittal planes. Measure both angles from vertical (degrees). | Lean left and forward |
| `head` | Project the shoulder-midpoint-to-`head` vector onto the forward axis (mm). Require a valid head constraint and recorded facial landmark correction. | Head ahead of shoulders |

The `pdse.posture.v1` report retains frame, body, calibration and fit warnings. Missing calibration, insufficient joint support or degenerate geometry yields `unavailable`, null values and a reason for each affected group. These measures describe SKEL joint centres. Acromion and ASIS measurements and the tragus-to-C7 angle require separate landmarks and validation. The analysis provides no diagnosis or risk score.

Further work includes the following goals.

- Extend the measurements to surface landmark definitions of shoulder and pelvic asymmetry, forward head posture, joint angles and range of motion.
- For inputs with suitable structural estimates and data quality, support research metrics such as lateral deviations, bending angles, and curvature of trunk or spinal reference lines.
- Each metric specifies its reference plane, measured object, definition, units, applicable postures, and required keypoints. When requirements are not met, report that the metric cannot be computed and explain why.
- Support single-frame measurements and time-series statistics such as angle changes, maximum range of motion, and the proportion of valid data.
- Name surface-posture metrics, skeletal model estimates, and imaging-derived metrics separately. Without the corresponding validation, do not label surface bending angles as clinical Cobb angles or automatically diagnose skeletal deformities.

### 3.5 Acquisition and IMU-assisted Floor Calibration

- Record RGB/depth/IR and calibration, or capture complete RGBD photos with an interval and requested count. RGB previews reuse acquisition rather than opening another camera. Stopping photography preserves completed photos.
- Inspect acceleration and angular velocity in IMU axes, source timestamps, depth-camera points, and camera default-down (+Y) tilt relative to gravity. Live tilt assumes a stationary camera.
- Collect a fresh stationary window, constrain depth-plane estimation with gravity, and report support, residuals, temporal stability, and specific rejection reasons. Save only accepted attempts.
- Accepted planes use depth-camera coordinates and an up-facing unit normal `n`, a point `p` in mm, and `d = -n dot p` in mm for `n dot x + d = 0`. These define a reusable reference for the camera pose.
- Snapshot the newest accepted reference once at inference start into `floor_calibration`, preserving original model coordinates. Later calibrations do not alter that snapshot. VisualPanel uses the embedded reference, or a labelled latest-reference fallback for older files, to rotate display coordinates with the camera origin retained.
- Recalibrate after any camera movement. Orientation mismatch can be reported during a live session; translation is not tracked, and the latest reference is not proof of a pose match. Stop, timeout, and disconnection release the camera and clear live values.

### 3.6 Body Masks and Resource Management

- Export depth-aligned K4ABT body-index maps from the same prediction as the keypoints. Masks are lossless separate groups with a versioned index, frame/timestamp association, row strides, checksums, and per-frame label-to-tracking-ID mappings.
- Preserve background, missing depth, and unavailable SDK masks as distinct states. Do not fabricate masks or add mask payloads/paths to keypoint JSON.
- List and inspect JSON, video, photo, and masks resources; upload complete supported inputs, download files or group ZIPs, and delete the exact confirmed resource through the backend. Photo and mask groups are validated before publication and deletion.
- Deleting masks preserves their source and keypoint resources. Hiding/restoring and external references belong to browser storage; PDSE creates no corresponding registry and never automatically migrates or cleans user resources.
- Saved fits have a dedicated history and artifact API. A complete fit can be reopened without the original source or model weights. RGB preview requires matching media, frame ID, timestamp and calibration ID. The optional **Point cloud A/B** layers also require the matching masks and keypoint fingerprint. Changing visibility does not alter the fit.

### 3.7 Single-photo Back-surface Analysis

Back-surface analysis runs independently of SKEL fitting. It consumes measured depth, existing person masks, reliable torso keypoints, and an accepted floor reference. The current workflow requires one complete, back-facing RGBD photo and exactly one unambiguous tracked person. It performs no new body-tracking inference and opens no live camera or IMU session.

1. **Masks:** validate source/run association, calibration identity, original frame ID/timestamp, image dimensions, checksums, and body mapping. Expose the depth-aligned mask for inspection; the frontend separately reads the original RGB photo.
2. **Calibrated back point cloud:** project raw depth with its own camera calibration, retain full valid person points and source pixels, and extract a connected visible torso/back candidate using masks, torso geometry, and depth continuity. Preserve original camera coordinates and separately provide floor-aligned coordinates with the camera origin retained and +Y opposite `n`.
3. **Surface contours:** build a pixel-connected measured surface without closing depth holes; extract gravity-height sections, signed torso-depth contours, and dense horizontal profiles in a fixed torso frame. Preserve full geometry independently of sampled previews.
4. **Estimated spinal surface line:** derive curvature/prominence candidates from the depth profiles, use skeletal joints only as weak search priors, and constrain a continuous path to supported surface evidence. Label short interpolated intervals and retain gaps. Reject insufficient evidence without substituting a geometric center line.

Freeze input fingerprints and the accepted floor reference at submission. Prefer the reference embedded in keypoints; otherwise freeze the newest accepted reference with an explicit fallback warning. Calibration identity checks do not prove that the photo camera pose matches the saved floor reference.

Persist versioned manifests, per-stage artifacts, parameters, quality, candidate evidence, and rejection diagnostics under `outputs/analyses`. Completed stages remain readable after later failure/cancellation or a service restart; interrupted runs are not resumed automatically. Current records use four-stage v2; old two-stage records are unsupported. A rejected reference estimate keeps completed contours and diagnostics.

Clothing, occlusion, limited visible surface, and camera-pose mismatch limit interpretation. The back candidate is not anatomical part segmentation, and the surface line is not measured vertebral anatomy. Sampling intervals and evidence scores do not establish measurement accuracy or anatomical probabilities. Video frame selection/fusion and asymmetry remain planned extensions of this route.

### 3.8 Synchronized RGBD pairs and camera extrinsics

VisualPanel scans connected cameras on entering **Calibration → Dual camera** and after preview stops. Use **Rescan cameras** after changing USB connections while idle. The A/master and B/subordinate dropdowns above **Start camera** show SDK indices and serial numbers. Each dropdown disables the other role’s camera. Check the preselected pair against the wiring and use **Swap roles** if needed. Starting requires two distinct devices. PDSE checks the selected serial numbers when opening the cameras.

Connect both wired Femto Bolts to the same host. The top right of **RGB preview** shows VisualPanel’s fixed 1080p color resolution, `NFOV_UNBINNED` depth mode, 15 FPS and ±1000 µs skew tolerance even before startup. **Camera and sync settings** lets you adjust only the shared **Exposure** and **B delay**. API clients can configure all six parameters.

The page shows startup progress, both RGB views and the pairing state. The signed depth and color skews in µs each equal the B timestamp minus the A timestamp minus the B delay. Both images can be visible before the frames synchronize. A preview expires after ten minutes and saves no sequence. Leaving the page stops a preview opened there.

The [PDSE API](../impletement/architecture.md#dual-camera-workflow) supports direct capture and starting a sequence on open preview cameras. The service saves only complete, synchronized RGBD pairs, including both serial numbers, factory calibration IDs, original buffers and timing metadata. A stop preserves completed pairs. All rig jobs share the global job slot.

In **Board capture**, download **ChArUco PDF**, print the [7 × 5 board](../../tools/charuco-7x5-35mm.pdf) at actual size and measure one square. Set **Sequence name** (default `dual`), **Pair count** (5–40, default 12) and **Interval / s** (default 2). **Capture RGBD pairs** requires a live synchronized preview from the selected cameras. It starts capture on the same open cameras. Vary the board pose in the common field of view between shots. Capture continues after navigation. **Stop camera** keeps completed pairs.

While idle, choose a saved **Board sequence** under **Extrinsic calibration**, enter the actual **Measured square / mm** (default 35) and select **Calibrate sequence**. You can follow progress or cancel. The page shows reprojection RMS, baseline, used and rejected pair counts and an **Extrinsics JSON** download for the saved result.

PDSE matches corner IDs and fits the two color views with factory intrinsics fixed. It rejects poorly supported views and converts the solution to a rigid transform from depth B to depth A in millimeters. It reports the baseline, per-view errors, global reprojection RMS and rejected pairs. This transform is separate from the floor reference. Recalibrate if a mount moves.

Board sequences and their pairs retain both factory calibration IDs and are independent of previous extrinsics. New records omit the top-level `calibration_id`. PDSE ignores that field in older captures. Each successful calibration creates its own `outputs/rigs/calibrations/<id>/manifest.json` with a `capture_id` identifying the source sequence. Live preview automatically selects the newest valid extrinsics matching both serial numbers and factory calibration IDs in A/B order.

After a calibration submitted on this page succeeds, VisualPanel rescans the cameras. Preview starts automatically with the previous settings if the selected serial numbers match the board sequence in A/B order. The cameras stay off if the pair differs, calibration fails or is cancelled, or you leave the page. Browsing history alone never starts preview. Use **Start camera** for manual startup.

When master A’s serial number matches the saved sequence, **Calibrate sequence** includes its `master_index`. PDSE collects about 10 seconds of IMU and depth data from A. Keep A stationary with the floor visible. An unchanged setup can reuse an existing sequence. Omitting `master_index` runs the offline extrinsic solve only. A failed level measurement still allows a valid extrinsic result.

Only the new extrinsic result stores a valid `level`. The board sequence and single-camera floor history remain unchanged. Preview startup reads the latest matching result without measuring again. Both clouds share a display rotation with +Y down. `floor` adds a measured grid and `gravity` corrects tilt only. Without a valid level, the viewer indicates that the clouds remain in camera A coordinates. **Front** is the initial and reset view.

**Point cloud preview** stays below **RGB preview** and automatically replaces its placeholder with live points once matching extrinsics and valid synchronized depth data from both cameras are available. PDSE supplies both clouds in depth A coordinates at up to 5 Hz and 4,000 points per view. The legend identifies **A · Master** and **B · Subordinate**. **Live clouds** filters the points to **A and B**, **A only** or **B only**. Orbit, view presets and **Reset view** leave both RGB feeds visible.

For verification, submit a saved `capture_id`, a one-based `pair_index` and a compatible `calibration_id` to the overlap API. Prefer a new sequence with unchanged mounts. PDSE projects the full depth buffers independently and transforms cloud B to camera A. Median distance, P95 and the fraction within 20 mm use bidirectional nearest neighbors with equal weight per camera, including non-overlapping surfaces. Display sampling has no effect on metrics. No further alignment is fitted. This check describes scene agreement. It cannot establish joint accuracy. Multi-view SKEL fitting remains future work.

### 3.9 Dual-camera recording and interval photography

In **RGBD recording → Dual**, use the two wired cameras for a subject after closing preview in Calibration. A video records both original RGBD MKVs and a separate index of synchronized frame pairs. A photo sequence saves one complete RGBD folder per side for each accepted pair. Both workflows show the paired RGB preview, count pairs and use the shared job slot. Stopping video requests a flush and playback check. Stopping photos preserves complete pairs.

PDSE uses descriptive session names under `videos/` and `photos/`. The manifest retains the full session ID. Resources shows each session as one **DUAL** entry in the corresponding media list. Downloads and confirmed deletions include both cameras, the manifest and all pair metadata. The manifest references the newest matching calibration at job start or records `null` if none matches. Matching checks camera order, serials and factory calibration IDs, including color and depth modes. Raw streams retain their original camera frames and timestamps. See the [recording guide](../../README.md#record-a-subject-with-two-cameras).

### 3.10 Dual-camera keypoints

Select a calibrated **DUAL** session in the existing inference list. The linked calibration must match the ordered devices and their factory calibration identifiers. The frame limit counts synchronized pairs. Each camera has a separate K4ABT tracker and depth-aligned mask group.

PDSE transforms B’s joints and orientations into A’s depth coordinates and matches people using reliable torso joints in both views. Only mutual, unambiguous matches contribute B joints. Ambiguous and unmatched A bodies retain their observations. B-only bodies remain in the raw B results. The viewer keeps the origin at A and aligns the joints and grid to the embedded floor when available.

The default `kinematic` strategy weights torso joints by confidence and selects a source for the head and each limb using confidence and bone length consistency. Each photo pair is independent. For video, dynamic programming also considers velocity, acceleration and source changes within each continuous segment. A segment ends if a match is lost or ambiguous, either tracking ID changes, or A’s timestamp stops increasing or advances by more than 500 ms. The `confidence` baseline weights each joint independently in each pair. Select it with `--fusion-strategy confidence` or the HTTP `fusion_strategy` field. Single-camera inference is unchanged.

The JSON records the strategy in `processing.fusion_strategy`. The primary result keeps A’s frame, timestamp, body order and IDs. Each pair preserves both raw observations in `views` and reports matches and joint sources in `association.bodies`. Matched `kinematic` entries add `chain_sources` and `uncertain_chains`. These diagnostics describe source selection and uncertainty. Accuracy evaluation requires independent reference data. See [dual-camera keypoint inference](../../README.md#dual-camera-keypoint-inference).

## 4. Execution and Invocation

### 4.1 Independent Module

Python callers can run offline inference, single-frame SKEL fitting and photo surface analysis without the frontend or HTTP. The service shares one active job slot across recording, photography, inference, calibration, fitting and surface analysis. Camera workers use the isolated Orbbec environment. Offline inference and surface projection use the Microsoft SDK environment.

The following lifecycle requirements apply to supported workflows; RGB analysis, selectable alternative skeletons, and real-time pose scheduling remain planned:

- Core analysis can run independently of the frontend and web service.
- Provide consistent task lifecycles and result conventions for RGB and RGBD, allowing capabilities and result fields to differ with input conditions.
- Support selecting input types, analysis features, skeleton definitions, and relevant configuration. Retain the actual configuration for reproducibility.
- Camera input supports device selection, RGB/RGBD acquisition modes, and supported resolutions, depth modes, and frame rates. Reject unsupported combinations explicitly rather than silently switching modes.
- Continuous analysis uses bounded buffering, declares its waiting, backpressure, or frame-dropping policy, and reports acquisition and analysis rates, latency, and dropped frames. Do not promise a fixed real-time frame rate or zero latency by default.
- Reset or isolate the relevant tracking and filtering state on camera disconnection, input changes, session restarts, or time discontinuities to prevent stale results from entering the current analysis.

### 4.2 Command-Line Invocation and Testing

`offline` produces RGBD keypoints and masks. `pdse skeleton` validates the selected observation and joint constraints before loading SKEL. A fit requires CUDA, a template gender and version, and a new output directory. Pass the recorded ID with `--frame-id` for video and select `--body-id` for multi-person frames. See the [CLI examples](../../README.md#single-frame-skel-fitting). `serve` starts FastAPI. Acquisition, calibration and surface analysis use internal workers. Broader CLI support remains planned.

- Accept a specified image, video, or RGBD recording, execute analysis, and save results to a specified location.
- Support analysis of live camera input, stopping acquisition, and saving session results.
- Support input completeness checks, execution status inspection, and error explanations.
- Support repeatable runs on fixed examples to check keypoint validity, result structure, and metric output. Where reference annotations exist, evaluate position errors, angle errors, and repeatability.
- Retain optional result previews or image overlays for algorithm debugging and manual inspection.

### 4.3 FastAPI Service

Use `source_file` and `input_type` in `GET /api/v1/skeletons` to match a fit to a photo or recording. Pass the selected `id` to `GET /api/v1/analyses/posture?skeleton_id=…&directory=outputs` in the same resource directory. This read-only request returns the report with `skeleton_id` and creates no job or saved analysis.

FastAPI supports resources, camera discovery, acquisition, offline inference, floor calibration, photo surface analysis, SKEL fitting, job cancellation and SSE updates. The calibration stream is separate. Capabilities report installed templates by file availability. The worker checks CUDA when fitting. Real-time pose sessions remain outside the current scope.

- Wrap the core module in a FastAPI service to expose analysis capabilities consistent with the command line.
- Support submission of offline analysis tasks, progress queries, result retrieval, and cancellation.
- Support creating and ending real-time analysis sessions, querying camera and session status, and continuously delivering results.
- Provide queries for available devices, acquisition modes, input types, model capabilities, skeleton definitions, metrics, and execution capabilities.
- Explicitly report input errors, unavailable devices, analysis failures, and partial results to callers.
- The service layer handles external calls and session management. Core analysis does not depend on frontend pages or the HTTP request environment.

## 5. Output and Data Conventions

Analysis results are organized by task, session, and frame where applicable, distinguishing common required information from results supplied according to capabilities. Not every model or analysis workflow must output every result category.

| Category | Contents | Requirement |
| --- | --- | --- |
| Input and time | Input type, task or session identity where applicable, frame identity, acquisition timestamps; retain the original video timeline | Required |
| Execution and detection status | Success, partial results, no person, unsupported, unmet input conditions, or computation failure, with specific reasons | Required |
| Reproducibility | Model or algorithm version, actual configuration, processing history, and necessary device information | Required |
| Spatial definition | Image dimensions, coordinate origin and axis directions, units, scale basis, and calibration identity | Required when the corresponding spatial data exists |
| People and keypoints | Person identities, keypoint names, 2D or 3D coordinates, and model-provided confidence, visibility, and validity | According to capabilities |
| Skeletons and extended structures | Skeleton definitions and versions, connections, body segments, rotations, model parameters, extended points or curves, and estimation provenance | According to capabilities |
| Single-frame SKEL fit | `result.json` with input SHA-256, observation, template, shape, mapping, parameters, joints and diagnostics, plus `skeleton.obj` and `skin.obj` | Write `pdse.skeleton.v2` for each completed fit and read both v1 and v2 |
| Body masks | Depth-image layout, lossless label maps, frame/body association, source/keypoint references, and unavailable states in separate resource groups | Current RGBD inference |
| Floor reference | Accepted n/p/d, units, camera identity, creation time, quality, and frozen selection/application metadata | When available or required by surface analysis |
| Surface analysis | Input fingerprints, measured points/pixels, mesh, contours/profiles, surface-line candidates/segments, stage quality, and rejection diagnostics | Current photo workflow |
| Analysis results | Posture states, joint angles, alignment and bending metrics, trajectories, and reasons a metric is unavailable | According to enabled features |
| Execution quality | Missing and abnormal data, processing times, latency, dropped frames, and the proportion of valid data | According to input and execution mode |

Each model retains its own skeleton definition and version; no fixed keypoint count is imposed across models. Cross-model mappings require explicit semantic correspondence. Distinguish 2D results, relative 3D results, and 3D results with physical scale.

Raw inference results must remain distinguishable from smoothed, completed, or constrained results. Postprocessed results record their provenance and processing configuration. Confidence, visibility, and validity are separate concepts. Preserve explicit unknown or unsupported states rather than treating the existence of coordinates as evidence of reliable observation.

Images, depth data, and analysis results for the same frame must be accurately associated. Distinguish acquisition times from processing completion times to avoid interpreting inference latency as human motion time.

Results support persistence and export. Raw-data recording must be configurable and retain the correspondence between inputs and results. Users explicitly control the storage and access scope of data containing human images.

Newly published resources under `outputs/` use directory mode `0755` and file mode `0644`. Host users with access to the parent path can read these resources. Only the owner has write permission. Logs, staging data and previews under `outputs/.jobs/` remain private.

## 6. Boundary with 3D-VisualPanel

- 3D-PDSE owns acquisition, calibration, keypoint and mask inference, SKEL fitting, surface analysis, quality calculations, resource I/O and deletion. Future metrics and generated 2D overlays also belong to PDSE.
- 3D-VisualPanel owns operation entry points, playback, layer controls, display coordinate transforms, point-cloud/contour/line visualization, preferences, and browser-local hiding/references. Image overlays and general metric views remain planned. It does not fit floors, extract backs, estimate surface lines, or manufacture analysis metrics.
- The system provides associated images and results, execution states, coordinate definitions, and skeleton descriptions to support synchronized frontend presentation.
- The repositories are maintained independently and collaborate through explicit, versionable data contracts. The frontend does not perform core pose-analysis computation.

## 7. Current Acceptance Criteria

The current workflows meet the following functional scope:

- Complete RGBD photos and compatible MKV inputs retain calibration, layout, frame identity, timestamps, units, joint quality, and explicit missing/no-person states through inference.
- One prediction produces the associated keypoints and separate lossless masks without changing original model coordinates. Interrupted inference preserves pre-existing keypoints and exposes no incomplete mask group as valid. If mask publication fails after keypoint publication, the error identifies the successfully saved keypoint file; the two outputs are not one atomic filesystem transaction.
- Fitting preserves the source JSON. The service checks its SHA-256 at submission and before publication. It publishes a matching result only when all three files are complete. Failed and cancelled jobs leave no published fit. An unreadable or incomplete run does not hide valid history entries.
- A v2 fit records the shape source, active and frozen pose indices, freeze reasons and per-stage diagnostics. Position errors compare the same joint pairs before and after optimization. Angular errors stay separate. If the keypoint stage worsens weighted position RMSE, the solver retains the initial constrained joint centers, can keep improved terminal rotations and records `initial_joint_positions_retained`. Existing v1 fits retain their fixed template and original diagnostics.
- Acquisition validates supported settings, uses one camera for recording/photography and RGB preview, and preserves complete photos when stopped.
- Calibration accepts a sufficiently supported stationary window and rejects motion or insufficient floor evidence. Stop, timeout, navigation-triggered stop, and disconnection clear live data and release resources.
- New inference freezes the floor reference once. Surface analysis validates input association and uses its frozen reference, preserving original coordinates and pixels alongside derived results.
- All four photo stages expose completion, cancellation/failure, or evidence rejection, with earlier complete artifacts and diagnostic reasons retained. Insufficient reference-line evidence produces no substitute curve.
- Resource operations honor allowed paths and active-job exclusions. Actual deletion affects only the confirmed file/group; hiding and references remain outside the backend.
- Tests cover input and output contracts, task lifecycles, publication and synthetic surface geometry. Optional CUDA tests cover synthetic pose recovery, numerical failure and a saved Femto Bolt sample.

## 8. Planned Feature Acceptance

Future work extends the current single-frame workflow to additional input models, continuous analysis, synchronized overlays and multi-frame shape and pose estimation.

- Both RGB and RGBD paths independently complete input handling, keypoint output, skeleton construction, and result persistence.
- Supported inputs produce 3D skeletons, with explicit states for unknown scale, invalid depth, or estimation failure.
- Continuous input can produce keypoint and metric time series, with identifiable frame loss and discontinuities.
- Core functionality runs and can be tested through the command line, with the same capabilities callable through FastAPI.
- The frontend can display images and detection results synchronously using frame and timing information.
- Extended skeletal and bending metrics have traceable definitions, provenance, and applicability. Prototype completion and medical-validity verification are evaluated separately.
