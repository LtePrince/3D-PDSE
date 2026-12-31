"""Stereo calibration strategies. Transforms act on column vectors in millimetres."""

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from numpy import ndarray


BOARD_SIZE = (7, 5)
MARKER_RATIO = 0.75
MIN_CORNERS = 8
MIN_PAIRS = 5
MAX_VIEW_RMS_PX = 2.0
MAX_RMS_PX = 1.5
MAX_FACTORY_SCALE_ERROR = 0.01


class RigCalibrator(Protocol):
    """Collect synchronized RGB views, then return the depth B to depth A transform."""

    def add_pair(self, index: int, jpeg_a: bytes, jpeg_b: bytes) -> None:
        ...

    def solve(self, geometry_a: dict, geometry_b: dict) -> dict:
        ...


def _opencv():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("Rig calibration requires opencv-contrib-python-headless 4.10") from error
    if not hasattr(getattr(cv2, "aruco", None), "CharucoDetector"):
        raise RuntimeError("Install opencv-contrib-python-headless 4.10 for ChArUco detection")
    return cv2


def _board(square_mm):
    aruco = _opencv().aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    return aruco.CharucoBoard(BOARD_SIZE, square_mm, square_mm * MARKER_RATIO, dictionary)


def board_png() -> bytes:
    """Render the borderless target. The print layout supplies the physical scale and margin."""
    cv = _opencv()
    pixels = _board(35.0).generateImage(tuple(n * 200 for n in BOARD_SIZE))
    ok, data = cv.imencode(".png", pixels)
    if not ok:
        raise RuntimeError("Could not encode the ChArUco board")
    return data.tobytes()


@dataclass(frozen=True)
class _Camera:
    size: tuple
    matrix: "ndarray"
    distortion: "ndarray"
    depth_to_color: "ndarray"
    correction: float

    @classmethod
    def from_geometry(cls, data):
        import numpy as np

        try:
            size = (data["width"], data["height"])
            matrix = np.asarray(data["matrix"], dtype=float)
            distortion = np.asarray(data["distortion"], dtype=float)
            rotation = np.asarray(data["depth_to_color"]["rotation"], dtype=float)
            translation = np.asarray(data["depth_to_color"]["translation_mm"], dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Malformed factory color geometry") from error
        if (any(type(n) is not int or n <= 0 for n in size)
                or matrix.shape != (3, 3) or distortion.shape != (8,)
                or rotation.shape != (3, 3) or translation.shape != (3,)
                or not all(np.isfinite(item).all() for item in (matrix, distortion, rotation, translation))
                or min(matrix[0, 0], matrix[1, 1]) <= 0 or not np.allclose(matrix[2], [0, 0, 1])):
            raise ValueError("Invalid factory color geometry")
        # Some Femto Bolt calibration blobs contain slight scale in the RGB rotation.
        # Keep the closest proper rotation and report the scale removed from each lens.
        u, scales, vt = np.linalg.svd(rotation)
        correction = float(np.max(np.abs(scales - 1)))
        rotation = u @ vt
        if correction > MAX_FACTORY_SCALE_ERROR or np.linalg.det(rotation) < 0:
            raise ValueError("Invalid factory color geometry rotation")
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, translation
        return cls(size, matrix, distortion, transform, correction)


@dataclass(frozen=True)
class _Pair:
    index: int
    target: "ndarray"
    a: "ndarray"
    b: "ndarray"
    projection: "ndarray"


def _fit(pairs, a, b):
    """Pass B first so OpenCV estimates color B to color A, with factory intrinsics fixed."""
    cv = _opencv()
    try:
        fit = cv.stereoCalibrateExtended(
            [pair.target for pair in pairs], [pair.b for pair in pairs], [pair.a for pair in pairs],
            b.matrix.copy(), b.distortion.copy(), a.matrix.copy(), a.distortion.copy(), a.size,
            None, None, flags=cv.CALIB_FIX_INTRINSIC | cv.CALIB_RATIONAL_MODEL)
    except cv.error as error:
        raise ValueError("Stereo calibration failed. Check board visibility and camera geometry.") from error
    return fit[0], fit[5], fit[6], fit[-1]


class ChArUcoCalibrator:
    """Keep only the common corner observations. No image buffers survive add_pair()."""

    board_png = staticmethod(board_png)

    def __init__(self, square_mm: float = 35.0):
        if type(square_mm) not in (int, float) or not math.isfinite(square_mm) or square_mm <= 0:
            raise ValueError("Measure the printed square side in millimetres")
        self.square_mm = float(square_mm)
        board = _board(self.square_mm)
        self._target = board.getChessboardCorners()
        self._detector = _opencv().aruco.CharucoDetector(board)
        self._size = None
        self._seen = set()
        self._pairs = []
        self._rejected = []

    def _detect(self, jpeg):
        import numpy as np

        cv = _opencv()
        image = cv.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError("invalid_color_image")
        size = (image.shape[1], image.shape[0])
        if self._size is not None and size != self._size:
            raise ValueError("inconsistent_color_resolution")
        corners, ids, _, _ = self._detector.detectBoard(image)
        if ids is None or len(ids) < MIN_CORNERS:
            raise ValueError("too_few_visible_corners")
        self._size = size
        return corners.reshape(-1, 2), ids.ravel()

    def _match(self, index, jpeg_a, jpeg_b):
        import numpy as np

        cv = _opencv()
        if jpeg_a == jpeg_b:
            raise ValueError("identical_color_images")
        a, ids_a = self._detect(jpeg_a)
        b, ids_b = self._detect(jpeg_b)
        common, select_a, select_b = np.intersect1d(ids_a, ids_b, return_indices=True)
        if len(common) < MIN_CORNERS:
            raise ValueError("too_few_common_corners")
        target, a, b = self._target[common], a[select_a], b[select_b]
        if any(len(np.unique(axis)) < 3 for axis in target[:, :2].T):
            raise ValueError("insufficient_board_coverage")
        # Compare a fixed set of points even when different markers are occluded.
        projected = []
        for points in (a, b):
            homography, _ = cv.findHomography(target[:, :2], points)
            if homography is None:
                raise ValueError("degenerate_board")
            projected.append(cv.perspectiveTransform(self._target[:, None, :2], homography))
        projection = np.vstack(projected)
        for previous in self._pairs:
            shift_px = np.linalg.norm(previous.projection - projection, axis=-1)
            if np.median(shift_px) < 0.01 * min(self._size):
                raise ValueError("duplicate_board_pose")
        return _Pair(index, target, a, b, projection)

    def add_pair(self, index: int, jpeg_a: bytes, jpeg_b: bytes) -> None:
        if type(index) is not int or index < 1 or index in self._seen:
            raise ValueError("Expected a unique positive capture index")
        self._seen.add(index)
        cv = _opencv()
        try:
            self._pairs.append(self._match(index, jpeg_a, jpeg_b))
        except (ValueError, cv.error) as error:
            reason = "detection_failed" if isinstance(error, cv.error) else str(error)
            self._rejected.append({"index": index, "reason": reason})

    def solve(self, geometry_a: dict, geometry_b: dict) -> dict:
        import numpy as np

        a, b = _Camera.from_geometry(geometry_a), _Camera.from_geometry(geometry_b)
        if a.size != b.size or (self._size and a.size != self._size):
            raise ValueError("Captured color resolution must match both factory calibrations")
        pairs, rejected = self._pairs.copy(), self._rejected.copy()
        # Discard the worst entire pair, then recompute the common transform and errors.
        while len(pairs) >= MIN_PAIRS:
            rms, rotation, translation, errors = _fit(pairs, a, b)
            if not math.isfinite(rms) or not np.isfinite(errors).all():
                raise ValueError("Non-finite stereo reprojection error")
            worst = int(np.argmax(errors.max(axis=1)))
            if errors[worst].max() <= MAX_VIEW_RMS_PX:
                break
            rejected.append({"index": pairs.pop(worst).index, "reason": "high_reprojection_error",
                             "rms_a_px": float(errors[worst, 1]), "rms_b_px": float(errors[worst, 0])})
        else:
            reasons = ", ".join(sorted({item["reason"] for item in rejected}))
            raise ValueError("Need at least {} distinct, sharp ChArUco pairs. Usable {} of {}. {}".format(
                MIN_PAIRS, len(pairs), len(self._seen), reasons))
        if rms > MAX_RMS_PX:
            raise ValueError("Stereo RMS {:.2f} px exceeds {} px".format(rms, MAX_RMS_PX))

        color_b_to_a = np.eye(4)
        color_b_to_a[:3, :3], color_b_to_a[:3, 3] = rotation, translation.ravel()
        depth_b_to_a = np.linalg.inv(a.depth_to_color) @ color_b_to_a @ b.depth_to_color
        baseline = float(np.linalg.norm(depth_b_to_a[:3, 3]))
        if not np.isfinite(depth_b_to_a).all() or min(baseline, np.linalg.norm(translation)) < 1.0:
            raise ValueError("Invalid stereo baseline. Check that the two cameras are distinct.")
        views = [{"index": pair.index, "corners": len(pair.target),
                  "rms_a_px": float(row[1]), "rms_b_px": float(row[0])}
                 for pair, row in zip(pairs, errors)]
        return {"rotation": depth_b_to_a[:3, :3].tolist(), "translation_mm": depth_b_to_a[:3, 3].tolist(),
                "baseline_mm": baseline, "rms_px": float(rms), "used_indices": [pair.index for pair in pairs],
                "factory_rotation_correction": {"a": a.correction, "b": b.correction},
                "views": views, "rejected": sorted(rejected, key=lambda item: item["index"]),
                "board": {"type": "ChArUco", "dictionary": "DICT_4X4_50", "squares": list(BOARD_SIZE),
                          "square_mm": self.square_mm, "marker_mm": self.square_mm * MARKER_RATIO}}
