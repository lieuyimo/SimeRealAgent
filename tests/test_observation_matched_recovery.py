import math
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_observation_matched_recovery as experiment


class ObservationMatchedRecoveryTests(unittest.TestCase):
    def test_fault_pair_has_same_mapped_point_and_distinct_latent_causes(self):
        for seed in (*experiment.PILOT_SEEDS, *experiment.HELD_OUT_SEEDS):
            pair = experiment.reason_pairs(seed, "nominal")
            drift = pair["cases"]["true_drift"]
            click = pair["cases"]["wrong_click"]
            self.assertEqual(drift.mapped_mm, click.mapped_mm)
            self.assertEqual(drift.click_mm, pair["intended_mm"])
            self.assertEqual(click.mapping_offset_mm, 0)
            self.assertNotEqual(drift.click_mm, click.click_mm)

    def test_realign_uses_measured_offset_and_repick_preserves_mapping(self):
        pointing = experiment.Pointing(click_mm=108, mapping_offset_mm=29)
        noisy_estimate = {"available": True, "vertical_offset_mm": 28.2}
        self.assertTrue(math.isclose(
            experiment.corrected_height("REALIGN", pointing, 108, noisy_estimate), 108.8,
        ))
        self.assertEqual(experiment.corrected_height("REPICK", pointing, 108, noisy_estimate), 137)
        self.assertEqual(experiment.corrected_height("REALIGN", pointing, 108, {"available": False}), 137)

    def test_occluded_probe_exposes_no_offset_and_actuation_uses_a_separate_capture(self):
        seed = experiment.PILOT_SEEDS[0]
        scene, _ = experiment.BENCHMARK._make_scene_pair(seed, barrier_h=0.164, mass_scale=6.0, friction=0.14)
        experiment.BENCHMARK._aim_oblique_camera(scene, seed)
        pair = experiment.reason_pairs(seed, "occluded")
        observations = [
            experiment.measure_registration(scene, pointing, "occluded")["evidence"]
            for pointing in pair["cases"].values()
        ]
        self.assertEqual(observations[0], observations[1])
        self.assertFalse(observations[0]["available"])
        self.assertIsNone(observations[0]["vertical_offset_mm"])
        drift = pair["cases"]["true_drift"]
        calibration = experiment.measure_registration(scene, drift, "occluded", actuation=True)["evidence"]
        self.assertTrue(calibration["available"])
        self.assertLess(abs(calibration["vertical_offset_mm"] - drift.mapping_offset_mm), 2.0)

    def test_exact_sign_flip_respects_pair_level_deltas(self):
        self.assertEqual(experiment.sign_flip_p([2, 0, 2]), 0.5)
        self.assertEqual(experiment.sign_flip_p([1, -1, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
