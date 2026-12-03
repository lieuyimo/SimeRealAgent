import importlib.util
import unittest


@unittest.skipUnless(
    all(importlib.util.find_spec(module) for module in ("cv2", "numpy", "matplotlib", "scipy")),
    "requires camera analysis dependencies",
)
class TestReferenceReacquisition(unittest.TestCase):
    def test_reference_availability_and_held_out_height(self):
        import sys
        from pathlib import Path
        from unittest.mock import patch

        import cv2
        import numpy as np

        tools = Path(__file__).resolve().parents[1] / "paper/revision_20261126/tools"
        with patch.object(sys, "path", [str(tools), *sys.path]):
            from analyze_reference_reacquisition import measure_frame

        K = np.array([[700., 0, 400.], [0, 700., 300.], [0, 0, 1.]])
        origin = np.array([0., 400., 100.])
        rotation, _ = cv2.Rodrigues(np.array([-np.pi / 2, 0., 0.]))
        rvec, _ = cv2.Rodrigues(rotation)
        distortion = np.array([0.02, -0.005, 0.001, -0.002, 0.])
        fixture = {
            "plane_y_mm": 0.,
            "reference_heights_mm": {"10": 50., "11": 85., "12": 120.},
            "target_height_mm": 68.,
        }
        markers = {}
        for marker, x, z in ((10, -50, 50), (11, 0, 85), (12, 50, 120), (13, 45, 68)):
            corners = np.array([[x + dx, 0., z + dz] for dx, dz in
                                ((-15, 15), (15, 15), (15, -15), (-15, -15))])
            pixels, _ = cv2.projectPoints(corners, rvec, -rotation @ origin, K, distortion)
            markers[marker] = pixels.reshape(4, 2)

        occluded = {i: markers[i] for i in (10, 13)}
        missing = measure_frame(occluded, rotation, origin, K, distortion, fixture, 9.)
        self.assertFalse(missing["available"])
        self.assertIsNone(missing["offset_estimate_mm"])

        recovered = measure_frame(markers, rotation, origin, K, distortion, fixture, 9.)
        self.assertTrue(recovered["available"])
        self.assertAlmostEqual(recovered["offset_estimate_mm"], 9., places=5)
        self.assertAlmostEqual(recovered["target_error_mm"] - recovered["offset_estimate_mm"], 0., places=5)
