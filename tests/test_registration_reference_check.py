import sys
import unittest
from dataclasses import replace
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_recovery_registration_check as experiment


class RegistrationReferenceCheckTests(unittest.TestCase):
    def test_reference_measurement_separates_matched_camera_offsets(self):
        for seed in experiment.PILOT_SEEDS:
            with self.subTest(seed=seed):
                scene, _ = experiment.BENCHMARK._make_scene_pair(
                    seed, barrier_h=0.164, mass_scale=6.0, friction=0.14,
                )
                experiment.BENCHMARK._aim_oblique_camera(scene, seed)
                aligned = experiment.measure_reference(scene)["evidence"]
                scene.grounding = replace(scene.grounding, drift_offset_mm=26.0)
                shifted = experiment.measure_reference(scene)["evidence"]

                self.assertTrue(aligned["available"])
                self.assertTrue(shifted["available"])
                self.assertLessEqual(abs(aligned["vertical_offset_mm"]), experiment.TOLERANCE_MM)
                self.assertAlmostEqual(
                    shifted["vertical_offset_mm"] - aligned["vertical_offset_mm"], 26.0, places=3,
                )

    def test_unavailable_reference_preserves_baseline_decision(self):
        baseline = {"canonical_action": "REALIGN"}
        state = {"bottleneck_stage": "grasp"}
        self.assertIs(experiment.action_for_check(baseline, state, None), baseline)
        self.assertIs(experiment.action_for_check(baseline, state, {"available": False}), baseline)

    def test_aligned_reference_cancels_realign_at_the_observed_stage(self):
        check = {"available": True, "vertical_offset_mm": 6.0, "tolerance_mm": 6.0}
        baseline = {"canonical_action": "REALIGN"}
        grasp = experiment.action_for_check(baseline, {"bottleneck_stage": "grasp"}, check)
        transport = experiment.action_for_check(baseline, {"bottleneck_stage": "transport"}, check)
        self.assertEqual(experiment.action_key(grasp), ("REPICK", None))
        self.assertEqual(experiment.action_key(transport), ("PHYSICAL_REFINE", "transport"))

    def test_supported_offset_realigns_even_when_original_rule_repicks(self):
        check = {"available": True, "vertical_offset_mm": -6.1, "tolerance_mm": 6.0}
        baseline = {"canonical_action": "REPICK"}
        revised = experiment.action_for_check(baseline, {"bottleneck_stage": "grasp"}, check)
        self.assertEqual(experiment.action_key(revised), ("REALIGN", None))
