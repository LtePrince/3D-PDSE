# 3D-PDSE

A research prototype for human pose detection and skeletal estimation from RGB and RGBD inputs.

3D-PDSE is designed to provide an independent analysis core, a command-line interface, and a FastAPI service for clients such as **3D-VisualPanel**. See the [functional design](docs/design/features.md) for the planned scope and system boundaries.

## Project Status

The project supports offline keypoint inference on K4A-compatible Femto Bolt RGBD recordings and self-contained RGBD photo folders, with explicit CPU/CUDA selection, per-joint confidence, versioned keypoint JSON, and separate lossless body-index masks. A Femto Bolt camera input is also provided through the Python input interface. A local FastAPI service exposes resource management, interval photography with a configurable count, RGBD recording, and offline inference for VisualPanel. Real-time analysis scheduling, RGB inference models, skeletal estimation, and measurements are not implemented.

The environment has been validated in a manually configured Ubuntu 20.04 container with an Orbbec Femto Bolt (firmware 1.1.3): RGB, depth, and IR recording at 15 FPS, CPU body-tracking inference on recorded data, and NVIDIA GPU visibility via `nvidia-smi`. The reference offline sample has also been verified to execute CUDA inference on an RTX 4060 using process-level GPU monitoring. The Dockerfile captures the installed SDK and camera dependencies; the project native adapter has completed 266-capture offline CPU/CUDA validation, while a clean image rebuild and the new HTTP camera workflow still require container validation. Graphical viewers and USB reconnection during active capture have not been validated.

## Requirements

- Docker Engine with access to the Docker daemon.
- A Linux x86-64 (`amd64`) host for the documented development setup.
- Internet access to Ubuntu and Microsoft package repositories, GitHub Releases, and the Ubuntu Toolchain test PPA during the build.
- Sufficient disk space for the SDKs, body-tracking models, and image layers.

Commands below use `sudo docker`. If your account already has Docker access, omit `sudo`.

## Quick Start

### 1. Build the development image

Run the following command from the root of your local **3D-PDSE** checkout. Review the Microsoft SDK license terms before passing `ACCEPT_EULA=Y`; this option accepts the SDK installation agreements for the noninteractive build.

```bash
sudo docker build \
  --build-arg ACCEPT_EULA=Y \
  --tag pdse-dev:ubuntu20.04 \
  .
```

The image includes the Microsoft SDKs, Orbbec K4A Wrapper, its isolated C++ runtime, EGL loader, USB inspection tools, and build tools. Project source code is mounted at runtime, so source changes do not require rebuilding the image.

### 2. Create and enter a container

From the same repository directory:

```bash
sudo docker run -it \
  --name pdse-dev \
  --mount "type=bind,source=$(pwd),target=/workspace/3D-PDSE" \
  --workdir /workspace/3D-PDSE \
  --publish 127.0.0.1:8000:8000 \
  pdse-dev:ubuntu20.04 bash
```

The quoted mount argument supports paths containing spaces. Files edited under `/workspace/3D-PDSE` are saved in your host checkout. The container runs as root by default, so files it creates in the mounted directory may be owned by root on the host.

To mount an entire workspace containing sibling repositories instead, run this alternative command from the workspace directory when creating the container:

```bash
sudo docker run -it \
  --name pdse-dev \
  --mount "type=bind,source=$(pwd),target=/workspace" \
  --workdir /workspace/3D-PDSE \
  --publish 127.0.0.1:8000:8000 \
  pdse-dev:ubuntu20.04 bash
```

Choose one creation command. Both use the same container name. The second command expects a directory named `3D-PDSE` inside the workspace.

### 3. Verify SDK installation

Inside the container, run:

```bash
dpkg-query -W -f='${Package}\t${Version}\t${Status}\n' \
  libk4a1.4 libk4a1.4-dev k4a-tools \
  libk4abt1.1 libk4abt1.1-dev
```

Expected output (spacing may vary):

```text
k4a-tools       1.4.1  hold ok installed
libk4a1.4       1.4.1  hold ok installed
libk4a1.4-dev   1.4.1  hold ok installed
libk4abt1.1     1.1.2  hold ok installed
libk4abt1.1-dev 1.1.2  hold ok installed
```

This verifies package installation, not device access or inference functionality.

## Offline Keypoint Analysis

### Build the project SDK adapter

The Python package has no third-party Python runtime dependencies and supports Python 3.8 or later. A small C++ shared library uses the installed SDK headers for native structure layouts and resource management. It does not invoke the official sample executable or depend on files under `/tmp`.

Inside the SDK container, run from `/workspace/3D-PDSE`:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

The adapter is written to `build/lib/libpdse_k4a.so`. The package discovers that path in a source checkout. For an installed package or a different build directory, set `PDSE_K4A_LIBRARY` to the absolute shared-library path. SDK shared libraries must also be available to the dynamic loader.

New images include Python 3. If an older manually configured container does not have it, install it there with `apt-get update` followed by `apt-get install -y python3`.

### Analyze a recording

From the repository root inside the container:

```bash
PYTHONPATH=src python3 -m pdse offline \
  outputs/videos/femto-bolt-rgbd-20s-usb.mkv \
  --output outputs/femto-bolt-project-keypoints.json \
  --device cuda
```

Use `--device cpu` for CPU inference. The default model is `/usr/bin/dnn_model_2_0_op11.onnx`; `--model` selects another compatible model. Use `--max-frames 5` for a short integration check. `--timeout-ms` bounds each SDK enqueue/result operation. The output directory is created if needed; an existing output is rejected unless `--overwrite` is explicitly supplied.

For this offline workflow, use the normal Microsoft SDK library environment that was validated with the reference sample. A recording requires no connected camera or USB mapping. CUDA inference requires GPU access and compatible runtime libraries in the container. The result records the requested device; it does not replace process-level GPU monitoring as evidence of GPU execution.

Run `PYTHONPATH=src python3 -m pdse offline --help` for all options. For Ubuntu 20.04's Python 3.8, first upgrade pip with `python3 -m pip install --upgrade 'pip>=21.3,<25.1'` before editable installation. Alternatively, install the Python package with `python3 -m pip install -e .` to use the `pdse` command directly; the native adapter must still be built separately.

### Results and failure behavior

The JSON retains the reference sample's `source_file`, `k4abt_sdk_version`, `joint_names`, `bone_list`, and `frames` fields. Bodies retain `body_id`, `joint_positions`, and `joint_orientations`, and add `joint_confidences` and `joint_validity`.

Confidence values follow the SDK's ordinal levels: `0=none`, `1=low`, `2=medium`, `3=high`. Nonzero confidence marks a joint as usable in the validity mask; it does not guarantee accurate measurement or direct visibility. Visibility is explicitly unavailable from this model. Coordinates use the depth camera frame in millimeters; quaternions use WXYZ order. No additional project smoothing, completion, skeletal estimation, or measurements are applied.

Every capture receives a frame result. `no_body` means depth was analyzed without detecting a person; `missing_depth` means inference could not be attempted. `partial` indicates a detected body with one or more NONE-confidence joints. A frame without color may still yield depth-based keypoints. Per-stream timestamps are retained instead of assuming identical image timestamps.

Results are streamed to a temporary file and published only after successful completion. Failed or interrupted analysis discards the incomplete output and preserves an existing destination. Native captures, images, playback handles, and trackers are released through the adapter layer. Camera and playback inputs return owned image bytes that remain valid after reading the next frame.

### Separate body-mask output

Video and RGBD photo inference save the K4ABT body-index map from the **same prediction** as the keypoints. There is no second model invocation. Rebuild the existing native target after updating this interface, then restart the backend in its normal Microsoft SDK environment:

```bash
cd /workspace/3D-PDSE
cmake --build /workspace/3D-PDSE/build --target pdse_k4a -j2
```

For input `outputs/videos/back-view.mkv`, each inference creates a new `outputs/masks/back-view-masks-<8-hex-id>/` group. The suffix is a random run identifier. A photo uses its complete directory name, including any dots. Naming is independent of the keypoint JSON filename. Existing keypoint JSON structure and storage remain unchanged; it contains no mask data or mask path. Repeated inference produces separate groups, including when `--overwrite` replaces a keypoint file; older groups are retained.

HTTP jobs use `masks/` under their configured resource root. CLI defaults to `masks/` beside the keypoint output, or one level above when the output is inside `json/`. `--masks-output /absolute/path/to/new-group` overrides this destination; an existing mask group is always rejected.

```text
outputs/masks/back-view-masks-a1b2c3d4/
├── index.json
└── frames/
    ├── 00000000.raw.zlib
    └── ...
```

`index.json` uses schema `pdse.body-masks.v1`. It records the source path, keypoint path, input type, camera-calibration identifier, model settings, frame entries, and summary counts. Each frame retains its original `frame_id`, timestamp, detection status and ordered `body_ids`. Available masks include a relative file path, dimensions, row stride, timestamp, compressed/decoded byte counts and SHA-256 of the decoded bytes.

Each file is zlib-compressed, lossless, row-major **CUSTOM8** data aligned to the original **depth image**, not the color image. Decode with `zlib.decompress`, and honor `stride_bytes` when selecting each row's first `width` pixels. Pixel `255` is background. Other values are body **indices**: pixel value `i` selects that frame's `body_ids[i]`, which is the SDK tracking ID. Tracking IDs are scoped to the inference session. No accepted floor transform is applied to this image-space map.

A valid no-person result retains an all-background map. A missing-depth frame has `mask_status: missing_depth` and no mask file. An unavailable SDK map has `mask_status: unavailable`, rather than fabricated pixels, and marks the mask group `partial`; normal groups are `completed`. Missing-depth entries alone do not make a group partial. All processed captures are indexed, respecting existing `--max-frames`; the future Analysis selection of frames 30–60 does not limit inference.

Incomplete groups remain in temporary staging directories and are discarded on exceptions or orderly interruption. HTTP jobs additionally clean private mask staging after a failed or cancelled child process. Groups become visible only after completion; a mask publication error after keypoint publication explicitly reports the preserved keypoint path. Job snapshots expose `masks_path` and `masks_status`.

Resources lists masks as complete groups alongside JSON, videos and photos. Inspection exposes the index's source/keypoint references and completion status for Analysis discovery; keypoint JSON is unchanged. Upload chooses one complete masks folder and transfers a stored ZIP using `resource_kind=masks`. The backend checks the schema, exact indexed file layout, decoded sizes, SHA-256 and body-index mappings before publishing a unique `<source>-masks-<id>` group. Limits are 512 MiB total data, 65,535 files, a 50 MiB index and 64 MiB per frame. Download exports the complete group as ZIP; confirmed deletion removes only its index and indexed frames, preserving source and keypoints. Hiding and external references remain browser-local. These resource-management Python changes need a backend restart; the photo-analysis projection entry below additionally needs a native rebuild.

The storage, frame association and cleanup paths have simulated tests. The opt-in SDK integration test also checks actual mask dimensions, labels and keypoint correspondence; native compilation and actual SDK mask extraction still require execution in the existing container.

### Photo back-surface analysis

Analysis accepts one complete RGBD photo folder and its existing masks/keypoint resources. Its four stages are **Masks**, **Calibrated back point cloud**, **Surface contours**, and **Estimated spinal surface line**, independently of inference. It opens no camera, starts no IMU, and creates no body tracker. Video frame selection, temporal fusion and asymmetry analysis remain planned.

The expanded Masks stage shows compact original-RGB and depth-aligned mask previews side by side. `GET /api/v1/resources/photo/preview?path=<photo-folder>` validates the photo through the existing allowed-root and checksum checks, then returns its original JPEG with `Cache-Control: no-store`. It creates no additional resource or analysis artifact and remains usable for existing analyses. The new Python endpoint requires a backend restart; this preview/UI change does not require a native rebuild.

The service checks source association, the paired keypoint filename, original frame ID/timestamp, depth dimensions, camera-calibration IDs, and one unambiguous body. Photo IDs are preserved (for example, frame 90 is not changed to frame zero). Input fingerprints are frozen at submission; photo image checksums and decoded mask checksums are verified before projection. Low-confidence required joints, inconsistent left/right anatomy, apparent front/side views, insufficient connected points and insufficient vertical coverage produce explicit rejection reasons.

The additive `pdse_projection_*` functions decode the photo's own raw camera calibration and call the same `k4a_transformation_depth_image_to_point_cloud` used by live calibration. Their private projection context uses the original depth mode with color disabled, avoiding the unnecessary GPU depth/color transform engine in headless workers. The saved source calibration and RGB data are unchanged. They return an owned, organized XYZ16 image with row stride and pixel correspondence, without live-camera state or preview sampling. `analysis/back_surface.py` intersects the person mask with a shoulder/hip/neck torso envelope, removes one-pixel body/depth boundaries, and retains the largest connected torso component. This is a visible back **candidate**, not anatomical part segmentation or reconstruction behind occlusions. Clothing and contact between arms and torso can affect the result.

Floor alignment prioritizes the reference embedded in keypoints. If absent, it freezes the latest accepted reference and records that fallback. The camera pose must still match; matching camera intrinsics does not prove matching camera pose. The right-handed display retains the camera origin and uses `+Y = -n`, with the floor at `Y = d / ||n||` mm. Height above floor is `(n dot X + d) / ||n||`. No point is flattened onto the floor or a fitted back plane.

Surface geometry uses full back candidates and complete adjacent depth-pixel cells. It rejects long/depth-discontinuous edges and does not close holes. Marching triangles extracts dense horizontal sections every 10 mm and torso-depth isolines every 10 mm; the displayed height interval is 20 mm. Profiles resample supported measured segments every 5 mm for computation; these intervals do not imply measurement accuracy. The fixed torso frame uses the hip midpoint, gravity up, and the saved shoulder lateral/depth axes, keeping absolute floor height and signed relative torso depth explicit. Full raw points remain unchanged.

The spinal surface estimate consumes the dense horizontal depth profiles. Weighted quadratic fits at 15/25 mm scales detect negative transverse curvature and relative depth prominence; weak skeletal search priors do not define the output line. A second-order dynamic path constrains continuity, followed by evidence-weighted regularization and projection onto supported surface profiles. Short unsupported-feature intervals are labelled interpolated only when measured surface exists; missing surface splits the curve. Insufficient supported span/coverage rejects the reference stage without a centre-line fallback. Candidate evidence scores are uncalibrated geometric support, not probabilities or anatomical accuracy. Clothing, occlusion and weak grooves can invalidate the estimate.

Each explicit run creates `outputs/analyses/<photo-name>-analysis-<run-id>/`:

| File | Contents |
| --- | --- |
| `manifest.json` | Versioned stage state, input paths/fingerprints, frozen floor-reference path and snapshot, frame/body IDs, parameters, warnings and published artifact names |
| `request.json` | Private worker configuration; unavailable through the artifact API |
| `mask-preview.json` | Tightly packed depth-aligned labels, selected body and original frame identity |
| `cloud.json` | Full valid person points in camera and floor-aligned mm coordinates, original depth-pixel positions, back-point indices, ROI and quality |
| `cloud-preview.json` | At most 8,000 display points and selection flags; full cloud remains unchanged |
| `surface.json` | Pixel-connected mesh, full selected vertices, fixed torso frame and joint search priors |
| `height-contours.json` | Full horizontal intersection curves and dense depth profiles used by the reference stage |
| `depth-contours.json` | Full signed torso-depth isolines |
| `contours-preview.json` | Sampled display context and height/depth polylines in camera and torso coordinates |
| `reference-line.json` | Surface path segments, candidate evidence, interpolation flags, quality and rejection diagnostics |

Manifests and artifacts publish atomically. Cancelled/failed runs retain completed stages and expose no incomplete output. A rejected reference publishes its complete diagnostic payload with an empty estimated curve; earlier contours remain accessible. New runs use `pdse.back-analysis.v2`; old two-stage manifests are not supported or rewritten. Saved v2 manifests remain discoverable after a backend restart; interrupted work is not automatically resumed. Active source, mask, keypoint, calibration and output paths are protected by the existing job exclusion. The worker uses the normal Microsoft SDK environment, independently of CPU/CUDA model settings, and stage changes reuse the shared job SSE stream.

The contour/reference stages use the Python standard library and require a backend restart, without a native rebuild or new packages. For initial setup of the native depth-projection entry, build only its target in the existing container:

```bash
cd /workspace/3D-PDSE
cmake --build /workspace/3D-PDSE/build --target pdse_k4a -j2
```

Open VisualPanel **Analysis → Photo**, select an already inferred RGBD photo, and choose **Analyze photo**. All four stages run in order. The cloud offers **Back only**, a floor visible by default, view controls and full JSON download. Contours offer separate height/depth visibility, a selectable horizontal depth profile and torso-coordinate depth plots. The reference offers an estimated path, optional candidates, quality and download; rejected evidence remains explicit. SDK-free synthetic tests cover known curved/flat surfaces, frame invariance, holes, cancellation, rejection and HTTP publication. Surface-line accuracy against independently identified anatomical landmarks has not been established.

### Tests

Unit tests run without SDK libraries, cameras, or additional Python packages:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

To exercise the actual adapter, SDK, and model inside the container:

```bash
PDSE_TEST_RECORDING=/workspace/3D-PDSE/outputs/videos/femto-bolt-rgbd-20s-usb.mkv \
PDSE_TEST_DEVICE=cuda \
PYTHONPATH=src \
python3 -m unittest discover -s tests -p test_sdk_integration.py -v
```

Camera input is separate from offline execution. The camera factory creates `FemtoBoltCamera` from `CameraConfig`: RGB/RGBD mode, 720p/1080p color, binned/unbinned NFOV and WFOV depth modes, device index with optional serial verification, and 5/15/30 FPS (5/15 only for unbinned WFOV). Unsupported settings are rejected or reported by the SDK. It provides acquisition only, without real-time inference scheduling or a camera CLI command.

The camera input needs the Orbbec library environment and USB access. An optional camera smoke test can be run from the repository root:

```bash
PDSE_TEST_CAMERA=1 \
PYTHONPATH="$(pwd)/src" \
sh docker/orbbec-exec python3 -m unittest discover \
  -s /workspace/3D-PDSE/tests -p test_sdk_integration.py -v
```

Run camera and Microsoft playback checks in separate processes so each uses the intended SDK implementation. SDK adapters and models belong to one input/session and must not be shared concurrently.

## Container Lifecycle

Exit the initial container shell with `exit`. This stops the container while preserving installed software and changes in its writable layer.

Restart and enter a stopped container from the host:

```bash
sudo docker start -ai pdse-dev
```

Open an additional shell in a running container:

```bash
sudo docker exec -it -w /workspace/3D-PDSE pdse-dev bash
```

Check its status:

```bash
sudo docker ps -a --filter name=pdse-dev
```

Use `docker run` only when creating a container. If a container named `pdse-dev` already exists, use the lifecycle commands above to enter it; it retains the image and environment used when it was created. Building a new image does not update an existing container.

Changes in bind-mounted directories survive container deletion. Other changes made inside a container do not. SDKs installed by this Dockerfile remain available in the built image for new containers.

## SDK Configuration

| Component | Packages | Version |
| --- | --- | --- |
| Azure Kinect Sensor SDK | `libk4a1.4`, `libk4a1.4-dev` | 1.4.1 |
| Sensor SDK tools | `k4a-tools` | 1.4.1 |
| Azure Kinect Body Tracking SDK | `libk4abt1.1`, `libk4abt1.1-dev` | 1.1.2 |
| Orbbec SDK K4A Wrapper | Release ZIP under `/opt/orbbec-k4a` | 1.10.5 |
| Orbbec SDK bundled with the wrapper | `libOrbbecSDK.so` | 1.10.28 |
| Isolated GNU C++ runtime | Extracted `libstdc++6` and `libgcc-s1` | 16-20260315-1ubuntu1~20~ppa1 |

Body Tracking SDK 1.1.2 requires Sensor SDK **1.4.1 exactly**. Installing Sensor SDK 1.4.2 causes an APT dependency conflict.

The image uses Microsoft's Ubuntu 20.04 package source and supplements it with the Ubuntu 18.04 source for Sensor SDK packages. APT preferences lower the priority of unrelated packages from the supplementary source. The five SDK packages are installed at fixed versions and held to prevent incompatible upgrades.

Orbbec release libraries require `GLIBCXX_3.4.30`, which the stock Ubuntu 20.04 C++ runtime does not provide. The image extracts focal runtime packages from the Ubuntu Toolchain test PPA into `/opt/orbbec-runtime`, without adding that PPA to APT or replacing system libraries. The wrapper and runtime downloads are pinned by URL and SHA-256. If upstream removes a pinned asset, the build fails rather than silently selecting another version.

Use `orbbec-exec COMMAND ...` to select the Orbbec tools and libraries for one process. It also selects the packaged configuration directory; supply absolute paths for input and output files. Normal commands retain the Microsoft SDK library selection.

Build-time package installation is noninteractive, and the default container timezone is UTC. To update the SDKs, revise and verify the complete compatible version set in the Dockerfile. Base-image updates and upstream package availability can still affect future builds; this is not a fully offline or bit-for-bit reproducible image.

## Frontend Integration

The optional FastAPI service listens on `0.0.0.0:8000` inside the container when started with `pdse serve`. A 3D-VisualPanel development server on the same host can proxy API requests to `http://127.0.0.1:8000`.

Direct browser requests across origins require an appropriate CORS configuration. The Dockerfile installs the HTTP dependencies but still starts Bash; launch the service explicitly. Existing manually configured containers need the dependency installation below.

## Camera and GPU Access

### Host setup

Connect the Femto Bolt through a USB 3.x data connection. The validated connection reports `5000M` in `lsusb -t`. NVIDIA GPU access additionally requires a working host driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured for Docker. The Dockerfile does not install host drivers or configure the host Docker daemon.

### Create a container with USB and GPU access

From the repository root on the host, use this command instead of the basic Quick Start command:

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

This Linux configuration exposes all host USB bus devices to the root user in the container. It follows changing USB device addresses without requiring a new container. Active capture does not automatically recover from disconnection; stop the application and reopen the device after reconnection. For CPU-only development, omit `--gpus all`. To include sibling reference repositories, replace the project mount with a mount of the parent workspace to `/workspace`, as shown in Quick Start.

Verify access inside the container:

```bash
lsusb -d 2bc5:066b
nvidia-smi
orbbec-exec timeout -k 5s 20s k4arecorder --list
```

Device enumeration has been observed to hang during shutdown with this wrapper version. A timeout does not establish a successful end-to-end capture; confirm that the device is listed, the depth engine loads, and recording succeeds. NVIDIA visibility alone does not validate CUDA inference or graphical viewers.

### Record RGBD data

Inside the container:

```bash
mkdir -p /workspace/3D-PDSE/outputs/videos

orbbec-exec timeout --signal=INT --kill-after=10s 20s \
  k4arecorder \
    -c 720p \
    -d NFOV_UNBINNED \
    -r 15 \
    /workspace/3D-PDSE/outputs/videos/femto-bolt-rgbd-20s.mkv

echo "Exit code: $?"
```

Choose a new output name for each recording. This uses elapsed wall time instead of the recorder's `-l` option, which stopped recordings too early in the validated environment. Initialization is included in the 20-second limit, so the recorded duration is shorter. Exit status `124` is expected when `timeout` initiates shutdown; also check for `Saving recording... Done` and validate the recording contents. A forced kill or an incomplete file is not a successful recording.

The image includes `libegl1` because the bundled Orbbec depth engine requires `libEGL.so.1`. Device enumeration, plugin loading, and depth-engine initialization are separate checks. Additional graphics configuration may be needed on other hosts.

Recorded files and analysis results belong in `outputs/`, which is ignored by Git and excluded from the Docker build context. The reference offline processor has consumed Femto Bolt recordings using the Microsoft SDK libraries in CPU and CUDA modes. The project CLI implements this workflow through its own native adapter; build it using the instructions above.

## Repository Structure

```text
.
├── CMakeLists.txt              # Native SDK adapter build
├── Dockerfile                 # SDK development image
├── pyproject.toml             # Python package and CLI entry point
├── docker/                    # SDK sources and scoped Orbbec launcher
├── docs/
│   ├── design/                # Functional design
│   └── impletement/           # Source architecture
├── src/pdse/
│   ├── types/                 # Frames, calibration, keypoints, results, configuration
│   ├── inputs/                # MKV playback and Femto Bolt camera input
│   ├── inference/keypoints/   # Explicit K4ABT model
│   ├── runtime/offline.py     # Offline keypoint workflow
│   ├── cli/                   # Offline command
│   └── utils/                 # Native SDK adapters and result persistence
└── tests/                     # Unit tests and opt-in SDK/camera checks
```

## Contributing

Review the functional design before proposing implementation changes. Include a description of the problem, the intended behavior, and relevant validation results with contributions. Keep the analysis core independent of the frontend and HTTP transport.

## License

A project license has not yet been selected; this repository does not currently include a `LICENSE` file. Microsoft SDKs and other dependencies remain subject to their respective license terms. This Dockerfile does not relicense those dependencies.

## References

- [Azure Kinect Sensor SDK installation](https://github.com/microsoft/Azure-Kinect-Sensor-SDK/blob/develop/docs/usage.md#debian-package)
- [Azure Kinect SDK samples](https://github.com/microsoft/Azure-Kinect-Samples)
- [Orbbec K4A Wrapper v1.10.5](https://github.com/orbbec/OrbbecSDK-K4A-Wrapper/releases/tag/v1.10.5)
- [Ubuntu Toolchain test PPA](https://launchpad.net/~ubuntu-toolchain-r/+archive/ubuntu/test)


## VisualPanel HTTP service

In the existing SDK container, install the optional HTTP dependencies once and launch the service in the normal Microsoft SDK environment:

```bash
cd /workspace/3D-PDSE
apt-get update
apt-get install -y python3-pip
python3 -m pip install --upgrade 'pip>=21.3,<25.1'
python3 -m pip install -e '.[api]'
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
PYTHONPATH=src python3 -m pdse serve --host 0.0.0.0 --port 8000
```

Relative resource paths are resolved against the PDSE repository root, independent of the shell working directory. Use `--base-dir /workspace/3D-PDSE` or `PDSE_BASE_DIR` to explicitly set that root. Keep that terminal running. The container must already publish `127.0.0.1:8000:8000` to the host. Set VisualPanel's service URL to `http://localhost:8000` and resource directory to `outputs`. Existing SDK installations can be reused. Rebuild the native adapter after pulling changes to its C++ interface; recording with preview requires ABI version 3. Restart the service after rebuilding. Do not launch the service with `orbbec-exec`; only the camera capture subprocess uses the Orbbec library environment.

The service creates the following directories, but never moves existing files on startup:

```text
outputs/
├── json/          # Skeleton results and uploaded JSON
├── videos/        # Uploaded and newly recorded RGBD MKV files
├── photos/        # One self-contained directory per RGBD photo
├── masks/         # Separate source-masks-id groups with per-frame body-index maps
├── calibrations/  # Accepted IMU-assisted floor references, one JSON per attempt
├── analyses/      # Independent photo-analysis manifests and stage artifacts
└── .jobs/         # Logs, temporary live RGB frames, and recoverable failed recordings
```

Move any existing top-level output files manually in the container, then use the new paths in CLI commands:

```bash
cd /workspace/3D-PDSE/outputs
mkdir -p json videos
find . -maxdepth 1 -type f -iname '*.json' -exec mv -nv -t json -- {} +
find . -maxdepth 1 -type f -iname '*.mkv' -exec mv -nv -t videos -- {} +
```

These commands skip existing destination names. The service contains no legacy migration or automatic file-moving logic.

Hidden entries and external JSON, MKV, and photo-folder references are stored exclusively in VisualPanel's browser local storage, scoped by service URL and directory. The backend neither registers references nor stores hidden lists. Path inspection/read/deletion validates supported file types and allowed roots. By default paths are limited to the PDSE repository's parent (`/workspace` in this container). Additional mounted roots can be permitted explicitly:

```bash
PYTHONPATH=src python3 -m pdse serve   --allow-root /workspace --allow-root /mnt/research   --origin http://localhost:3000 --origin http://127.0.0.1:3000
```

Resource paths are container paths, not host paths. External files must be mounted into the container. Backend deletion removes the exact selected JSON/MKV file, or the four known data files and directory of one selected RGBD photo. It refuses to delete a photo folder containing extra files or subdirectories, resource directories, or a job's active input/output. Removing an item from a Panel list does not delete it.

### Operations

| Endpoint | Behavior |
| --- | --- |
| `GET /api/v1/resources?directory=outputs` | List JSON, video, photo and masks resources; mark incomplete groups invalid |
| `GET /api/v1/resources/inspect?directory=outputs&path=...` | Inspect an existing path without registering it |
| `GET /api/v1/resources/file?directory=outputs&path=...` | Stream a result/video or download one photo/masks group as ZIP |
| `DELETE /api/v1/resources/file?directory=outputs` | Delete the exact file or complete data group specified by `{"path":"..."}` |
| `POST /api/v1/resources/upload?directory=outputs&filename=...` | Stream MKV (default 8 GiB), JSON (50 MiB), a photo-group ZIP (66 MiB transfer limit), or a masks ZIP with `resource_kind=masks` (528 MiB transfer, 512 MiB data) |
| `POST /api/v1/jobs/recording?directory=outputs` | Record with name, wall-clock duration, color/depth modes, and FPS |
| `POST /api/v1/jobs/photo?directory=outputs` | Capture 1–1000 RGBD photos with name, count, interval (`delay`), color resolution and depth mode |
| `POST /api/v1/jobs/inference?directory=outputs` | Analyze a photo folder or MKV with CPU/CUDA, GPU index, timeout, and capture limit |
| `POST /api/v1/jobs/analysis?directory=outputs` | Submit a photo back-cloud workflow with `path`, `masks_path` and `keypoints_path` |
| `GET /api/v1/analyses?directory=outputs` | Discover persisted manifests; optional exact `source_path`, `masks_path`, `keypoints_path` filters |
| `GET /api/v1/analyses/file?directory=outputs&path=...&artifact=...` | Read a run manifest or a completed, allowlisted JSON artifact within `outputs/analyses` |
| `POST /api/v1/jobs/calibration?directory=outputs` | Open one exclusive Femto Bolt session for IMU and depth points, limited to 10 minutes |
| `GET /api/v1/jobs/{id}/calibration` | Latest calibration state; stale/stopped streams have no live IMU or points |
| `GET /api/v1/jobs/{id}/calibration/events` | Latest-state SSE for IMU, bounded point clouds, and calibration results |
| `POST /api/v1/jobs/{id}/calibrate` | Collect a fresh 10-second stationary window and fit a horizontal floor |
| `GET /api/v1/jobs/{id}/calibration/result` | Download the last accepted result in this service session |
| `GET /api/v1/jobs` | Read a current service-session job snapshot |
| `GET /api/v1/jobs/events` | Shared SSE stream for task progress and completion notifications |
| `GET /api/v1/jobs/{id}/preview` | Live RGB JPEG during acquisition, or the captured photo for 10 seconds after completion; uncached |
| `POST /api/v1/jobs/{id}/stop` | Stop/save a recording, stop a calibration camera, cancel a photo, inference or analysis |

One capture or inference runs at a time. Names receive unique suffixes. Recorded files are published only after orderly shutdown and a depth/IR playback check; initialization counts toward the requested wall-clock duration. A force-killed/unusable recording remains in `.jobs` for recovery and is marked failed. Inference runs the project CLI in a separate Microsoft SDK process, preserving the previously validated workflow. SDK/model/CUDA failures become job errors. Uploading MKV validates its container header; inference subsequently validates depth and calibration through the SDK. A color-only MKV will fail rather than produce fictitious keypoints.

### IMU-assisted floor calibration

VisualPanel's **Camera calibration** page starts one camera through the existing camera factory in an `orbbec-exec` subprocess. The main service remains in the Microsoft SDK environment. IMU acquisition and depth-to-XYZ conversion share that camera. Latest snapshots are sent at up to 5 Hz with at most 4,000 display points; the fit uses the larger sampled clouds. A calculation thread fits immutable samples while acquisition continues. No graphical window or X11 mapping is required in the container.

For an existing checkout and SDK installation, run each stage in the existing container. Reuse the current build directory and generator. Do not recreate the container or reinstall SDKs. Configuration:

```bash
cd /workspace/3D-PDSE
cmake -S /workspace/3D-PDSE -B /workspace/3D-PDSE/build -DCMAKE_BUILD_TYPE=Release
```

Only after `Configuring done` and `Generating done`, build the two required targets:

```bash
cd /workspace/3D-PDSE
cmake --build /workspace/3D-PDSE/build --target pdse_k4a pdse_geometry -j2
```

Both targets must succeed and produce `build/lib/libpdse_k4a.so` and `build/lib/libpdse_geometry.so`. Stop at the first failed stage and preserve its output. The adapter adds optional calibration symbols while retaining ABI 3 for existing clients. `PDSE_GEOMETRY_LIBRARY` can override the solver library path. After a successful build, restart the backend using its normal Microsoft SDK environment; use the existing service command shown above. The user performs container builds, service restarts, and camera operations.

In the page, select **Start camera**, confirm changing IMU timestamps and visible depth points, then fix the camera with a broad floor patch visible and select **Calibrate floor (10 s)**. The solver excludes initial IMU warmup, validates the trailing five-second stationary window, and checks up to ten overlapping depth frames. Support, footprint, normal agreement, residual, frame coverage, and height-stability gates can reject a window. Rejected attempts show reasons and do not create a calibration file. Accepted results are immutable files under the configured resource root's `calibrations/` directory, separate from skeleton JSON. Stop the camera before recording; leaving the page requests a stop, and the worker also has a ten-minute lifetime limit.

Results use depth-camera coordinates: X right, Y down, Z forward. Tilt is the angle between camera default down **+Y** and IMU gravity, not the optical axis. The unit normal `n` points up; `p` is a point on the plane in **mm**; `n dot x + d = 0`, with `d = -n dot p` in **mm**. Raw acceleration and angular velocity retain IMU axes and units m/s² and rad/s. Live tilt assumes a stationary camera. The backend warns when measured orientation differs from the saved normal by more than one degree; translation is not tracked. Recalibrate after any camera movement. This page saves a floor reference; recording and skeleton coordinates are not automatically transformed by it. Job history and the last-result download are service memory; accepted JSON files survive a restart.

At the start of video or photo inference, `runtime/offline.py` snapshots the newest valid accepted reference by its `created` time into the result's optional `floor_calibration` field. It contains the calibration file's `id`, `path` and complete `result` (including n/p/d, units, serial and quality), with `selection: latest_at_inference` and `application: preview`. Later calibration attempts cannot change that embedded snapshot. K4ABT still writes original depth-camera joint positions and camera-calibration metadata; the floor reference defines the subsequent display transform, not model postprocessing. If no accepted reference exists, the field is null. HTTP jobs use their configured resource root's `calibrations/`; standalone CLI defaults to `calibrations/` beside the output, or one level above when writing to a `json/` directory. `--floor-calibration-dir` selects another reference directory.

`GET /api/v1/calibrations?directory=outputs` lists validated accepted references from that resource root, newest first, without a camera job. It skips symlinks, invalid/incomplete files, incompatible coordinates/units and inconsistent planes. Discovery survives service restarts. VisualPanel prefers a keypoint file's embedded reference; older files without one default to the newest saved reference for preview. It retains the camera origin, aligns +Y with -n, and locates the floor at Y=d mm for a unit normal. Legacy files must have been captured from the matching camera pose. No existing result file is rewritten.

The earlier diagnostic prototype has passed physical-camera IMU/floor checks. The new adapter, HTTP session, and browser workflow require their own container build and hardware acceptance. Unit tests and simulated browser fixtures do not establish hardware success or absolute measurement accuracy. For acceptance, verify a stationary window, intentional movement rejection, insufficient-floor rejection, stop/navigation cleanup, and a camera disconnect that clears live values. Compare `d` with an independent height measurement.

### RGBD photography

In VisualPanel's Record page, enable **Photo mode** in the acquisition form. Select 720p/1080p color, one of the four active depth modes, a **Capture interval** from 0 to 300 seconds, and a **Photo count** from 1 to 1000 (default 1). The camera opens once, discards an initial two-second warmup, then waits one interval before the first photo. Subsequent photos use the same interval, measured from the preceding capture. Zero selects consecutive available complete captures. The camera keeps supplying RGB preview throughout the sequence. Photography uses a fixed 15 FPS acquisition stream internally; each saved photo contains exactly one RGB/depth/IR capture. Startup, file I/O and data availability can add latency, so this is not a precise timestamp trigger.

Each photo is stored in a separate `outputs/photos/<name>_<color>_<depth>-<session-id>_<sequence>/` folder. The session prefix is shared by the sequence; four-digit numbering starts at `0001`, including single-photo jobs. For example, a three-photo session creates `stand_720p_NFOV_UNBINNED-a1b2c3d4_0001`, `..._0002` and `..._0003`. Each directory contains:

```text
photo-folder/
├── color.jpg       # Original camera MJPEG frame
├── depth.raw       # Original DEPTH16 buffer, little-endian millimeters
├── infrared.raw    # Original IR16 buffer, little-endian intensity values
└── metadata.json   # pdse.rgbd-photo.v1: dimensions, strides, timestamps,
                    # checksums, depth/color modes and full camera calibration
```

Raw files retain row padding; read them using the manifest's `stride_bytes`, not an assumed tightly packed width. Depth zero remains an invalid depth measurement. IR intensity is not a distance. Do not replace these files with 8-bit previews or depth registered into color coordinates. The original raw calibration JSON text is preserved alongside its parsed form and identifier.

The worker writes one private staging group per photo. When the sequence finishes or stops, the parent validates and publishes completed photos as separate resources. **Stop photos** stops further acquisition and retains completed photos; unusable interrupted groups remain private in `.jobs`. A failed sequence can also retain its earlier valid photos. Job progress reports captured/requested photo counts, and resource discovery refreshes when the task ends. Incomplete groups are marked invalid in Resources and cannot start inference; before inference the service checks all four files, image sizes/formats, checksums and calibration metadata. SDK calibration decoding and its agreement with actual depth dimensions are additionally checked by the existing native inference adapter. The last saved RGB photo remains in the right-hand preview for 10 seconds after the sequence ends, including a stopped sequence with completed photos. Expiry clears the preview without deleting any files.

In RGBD inference, the single upload row follows the **Input type** selector: **Photo** opens a local directory chooser and **Video** opens an MKV file chooser. Resources also provides **Upload file** for photos. The browser transfers the four required photo files together in a stored ZIP; no manual backend path or ZIP preparation is needed. The backend accepts only one complete group, writes regular files under a private staging directory, and validates data sizes, checksums and calibration before publishing a new folder in `outputs/photos`. Incomplete, corrupt, oversized or unsafe archives are rejected without publishing a partial resource. Extra local files are not uploaded. This adds no package dependencies. A photo produces the same result schema with one frame and `input_type: rgbd_photo`; it has no temporal history from an earlier photo. Analyze an existing photo directly in the normal Microsoft SDK environment:

```bash
PYTHONPATH=src python3 -m pdse offline \
  outputs/photos/your-photo-folder \
  --output outputs/json/photo-keypoints.json \
  --device cuda
```

Replace `your-photo-folder` with the actual directory name. The model's camera-coordinate output does not imply ground-plane calibration. Resources offers a separate **RGBD photos** view; download exports the complete group as ZIP, hiding affects browser state only, and **Delete photo** deletes the selected group after confirmation. Keypoints display separates video and photo JSON using the `input_type` metadata exposed by resource listing and inspection. Photo results render as static skeletons with joint quality and coordinate inspection, without playback controls. Restart the service after updating Python source to expose this metadata.

This feature reuses native ABI 3 and the installed SDKs. Restart the backend and refresh VisualPanel after updating Python/frontend source; no new Python dependencies or native rebuild are needed when ABI 3 is already built. Automated tests use lossless synthetic photo data and simulated camera/model processes. The new photography flow must still be smoke-tested with the physical camera inside the SDK container.

HTTP recording filenames include the chosen color resolution, depth mode, and frame rate: `<name>_<color>_<depth>_<fps>fps-<unique-id>.mkv`, for example `femto-bolt_720p_NFOV_UNBINNED_15fps-a1b2c3d4.mkv`. Long user names are shortened to preserve these settings in the filename.

The camera input and HTTP recording API accept `NFOV_UNBINNED`, `NFOV_2X2BINNED`, `WFOV_2X2BINNED`, and `WFOV_UNBINNED`. All support the project's 5/15/30 FPS choices except `WFOV_UNBINNED`, which accepts only 5 or 15 FPS. Invalid depth/FPS combinations are rejected before starting a recording job. The native adapter already maps all four modes; enabling the WFOV choices requires restarting the service, with no native rebuild for this change. WFOV capture and inference still require verification with the actual camera/container.

HTTP recording uses `runtime/capture.py` in the Orbbec environment. One camera input writes its native captures to MKV through the SDK adapter and supplies RGB JPEGs from those same captures to VisualPanel. Preview is available during recording at up to 5 Hz; the MKV retains all captured RGB/depth/IR frames at the selected capture rate and includes calibration. Reading a preview never opens another camera. Frames older than three seconds are unavailable, and temporary preview images are removed when the job ends. Stopping flushes and closes the MKV before playback validation. The standalone `k4arecorder` commands above remain available for terminal capture.

Job history is in memory and resets on service restart; resource files and browser metadata persist. CORS permits localhost/127.0.0.1 port 3000 by default; use repeatable `--origin` options for another frontend origin. Bind the published Docker port to loopback for this local development service.

VisualPanel queries jobs and resources once on page entry and once after a task ends, including failure/cancellation. One shared SSE connection per browser page/service pushes `job-update` progress and `jobs-finished` notifications; it does not poll the job endpoint. Start/stop responses update controls directly. Completion is announced after output publication/cleanup, so the subsequent resource query sees the final files. The stream keeps only the latest task snapshot and a completion revision, preserving completion notifications when updates are coalesced. Idle connections receive heartbeat comments every 15 seconds without additional HTTP requests. Reconnection resynchronizes once to recover missed changes. Uploads, deletion, references, and explicit refresh retain their action-triggered resource queries; external filesystem edits can be picked up with Refresh or by re-entering a page. Restart the backend after updating this HTTP code; no native-adapter rebuild is required for the event stream.

`pdse serve` limits HTTP connection draining to five seconds during shutdown so an open event stream cannot keep Ctrl+C waiting indefinitely. Application cleanup then stops active SDK jobs using their normal stop/flush path.

For HTTP tests, additionally install `httpx` and run the existing unittest discovery. API tests use temporary files and simulated SDK processes, not the real camera. The new HTTP camera path still requires validation in the SDK container.
