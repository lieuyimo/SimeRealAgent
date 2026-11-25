import unittest

try:
    import numpy as np
    from scripts.fit_splat_alignment import fit_alignment
except ModuleNotFoundError:
    np = None
    fit_alignment = None


@unittest.skipIf(np is None, "NumPy unavailable in minimal Python environment")
class TestSplatAlignment(unittest.TestCase):
    def setUp(self):
        self.anchors = [
            {
                "id": str(index),
                "use": "fit" if index < 4 else "holdout",
                "splat_xyz": [x, y, z],
                "bench_mm": [120 - 40 * y, 230 + 40 * x, 350 + 40 * z],
            }
            for index, (x, y, z) in enumerate(
                [(0, 0, 0), (2, 0, 0), (0, 1, 0), (2, 1, 0), (0.5, 0.25, 1.25)]
            )
        ]

    def test_planar_fit_recovers_meter_transform_and_scores_height(self):
        report = fit_alignment({"anchors": self.anchors}, max_holdout_mm=0.1)
        transform = np.asarray(report["bench_from_splat_m"])
        np.testing.assert_allclose(
            transform @ [0.5, 0.25, 1.25, 1], [0.11, 0.25, 0.40, 1], atol=1e-12
        )
        self.assertAlmostEqual(report["scale_mm_per_splat_unit"], 40)
        self.assertEqual(report["fit_rank"], {"splat": 2, "bench": 2})
        self.assertEqual(report["holdout_distances_to_fit_plane_mm"], [50])
        self.assertTrue(report["passes_holdout_tolerance"])

    def test_holdout_error_does_not_change_transform(self):
        baseline = fit_alignment({"anchors": self.anchors})
        self.anchors[-1]["bench_mm"][2] += 4
        report = fit_alignment({"anchors": self.anchors}, max_holdout_mm=3)
        self.assertEqual(report["bench_from_splat_m"], baseline["bench_from_splat_m"])
        self.assertAlmostEqual(report["scores_mm"]["holdout"]["max_error_mm"], 4)
        self.assertFalse(report["passes_holdout_tolerance"])

    def test_collinear_fit_is_rejected(self):
        for index, anchor in enumerate(self.anchors[:-1]):
            anchor["splat_xyz"] = [index, 0, 0]
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            fit_alignment({"anchors": self.anchors})
