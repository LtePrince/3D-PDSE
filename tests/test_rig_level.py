"""Stationary master leveling with synthetic IMU data and a tilted floor."""

import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from pdse.runtime.rig_level import measure_level, request_level
from pdse.utils.geometry.floor import FloorSolver
from pdse.utils.geometry.rig_level import level_from_result, validate_level
from pdse.utils.geometry.transforms import in_frame, normal_aligned_frame
from test_rig_capture import frame
from test_rig_preview import rig_cameras


class RigLevelTests(unittest.TestCase):
    def setUp(self):
        serial, lens = rig_cameras()[0]
        self.identity = {"serial_a": serial, "calibration_a": lens.identifier}
        self.capture = {**self.identity, "id": "a" * 32,
                        "settings": {"color": "720p", "depth": "NFOV_UNBINNED", "fps": 15}}
        self.sensor = Mock(metadata={"serial_number": serial}, calibration=lens)
        self.sensor.start_imu.return_value = {"serial_number": serial,
                                             "accel_to_depth_rotation": [1, 0, 0, 0, 0, 1, 0, -1, 0]}
        self.gravity = {"accepted": True, "up_direction_depth": [0, -0.8, -0.6]}
        self.result = {"status": "rejected", "gravity": self.gravity, "plane": None,
                       "camera_tilt_degrees": math.degrees(math.acos(0.8))}

    def measure(self, solver, points):
        now = 0

        def read(*args):
            nonlocal now
            now += 50000
            return frame(now)

        self.sensor.read.side_effect = read
        self.sensor.read_imu.side_effect = lambda: [
            {"acc_timestamp_usec": t, "gyro_timestamp_usec": t, "angular_velocity_rad_s": [0, 0, 0],
             "acceleration_m_s2": [0, 9.81 * 0.6, -9.81 * 0.8]} for t in range(now - 40000, now + 1, 10000)]
        self.sensor.point_cloud.side_effect = lambda: {"timestamp_usec": now, "points": points}
        with patch("pdse.inputs.cameras.femto_bolt.Sensor", return_value=self.sensor) as open_sensor:
            level = measure_level(self.capture, 2, solver=solver, clock=lambda: now / 1e6)
        config, = open_sensor.call_args.args
        self.assertEqual((config["device_index"], config["serial_number"], config["wired_sync_mode"]),
                         (2, "A", "standalone"))
        self.sensor.close.assert_called_once()
        return level

    def test_tilted_floor_with_native_solver(self):
        try:
            solver = FloorSolver()
        except RuntimeError as error:
            self.skipTest(str(error))
        points = [[x, (1500 - 0.6 * z) / 0.8, z]
                  for x in range(-1000, 1001, 75) for z in range(1000, 3100, 75)]
        level = self.measure(solver, points)
        self.assertEqual(level["status"], "floor")
        self.assertAlmostEqual(level["tilt_degrees"], 36.86989765)
        self.assertAlmostEqual(level["plane"]["d"], 1500)
        axes = normal_aligned_frame(level["up"])
        for point in points:
            self.assertAlmostEqual(in_frame(point, axes)[1], 1500)

    def test_gravity_only_never_invents_floor_height(self):
        solver = Mock()
        solver.solve.return_value = self.result
        level = self.measure(solver, [])
        samples, clouds, rotation, age = solver.solve.call_args.args
        self.assertEqual((len(samples), len(clouds), age), (1000, 32, 0))
        self.assertEqual(rotation, self.sensor.start_imu.return_value["accel_to_depth_rotation"])
        self.assertEqual(level["status"], "gravity")
        self.assertNotIn("plane", level)
        self.gravity["accepted"] = False
        with self.assertRaises(ValueError):
            level_from_result(self.result, self.identity)

    def test_wrong_master_is_closed_before_imu_sampling(self):
        self.sensor.metadata["serial_number"] = "B"
        with self.assertRaisesRegex(ValueError, "Master camera"):
            self.measure(Mock(), [])
        self.sensor.start_imu.assert_not_called()
        self.sensor.close.assert_called_once()

    def test_isolated_worker_and_invalid_measurements(self):
        level = level_from_result(self.result, self.identity)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "level.json"

            def run(command, **kwargs):
                self.assertIn("orbbec-exec", command[1])
                self.assertIn("pdse.runtime.rig_level", command)
                self.assertEqual(command[command.index("--master-index") + 1], "0")
                path.write_text(json.dumps(level))

            with patch("pdse.runtime.rig_level.subprocess.run", run):
                self.assertEqual(request_level(root, self.capture, 0, root), level)
                self.assertFalse(path.exists())
            with patch("pdse.runtime.rig_level.subprocess.run", side_effect=subprocess.TimeoutExpired("test", 30)):
                with self.assertLogs("pdse", "WARNING"):
                    self.assertIsNone(request_level(root, self.capture, 0, root))
        for change in ({"up": [0, 1, 0]}, {"tilt_degrees": float("nan")}, {"plane": {}},
                       {"status": "floor", "plane": {"n": [0, -1, 0]}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_level({**level, **change}, self.identity)
