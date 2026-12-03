import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_transport_clearance as experiment
from eval_physical_repair_closed_loop import propose_repair
from eval_release_state_gate import SPEED_LIMIT_MPS, release_speed_bound
from webar_bbo.protocol import SkillParams, StageName


class TransportClearanceTests(unittest.TestCase):
    def test_rotated_box_bounds_use_world_axes(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for MuJoCo geometry")
        shapes = SimpleNamespace(mjGEOM_BOX=1, mjGEOM_MESH=2)
        model = SimpleNamespace(geom_type=[shapes.mjGEOM_BOX], geom_size=[np.array([1, 2, 3])])
        data = SimpleNamespace(
            geom_xpos=[np.array([10, 20, 30])],
            geom_xmat=[np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).flatten()],
        )
        evaluator = SimpleNamespace(
            _mujoco=SimpleNamespace(mjtGeom=shapes),
            _np=np,
            _expert=SimpleNamespace(model=model, data=data),
        )
        lower, upper = experiment.hull_bounds(evaluator, 0)
        np.testing.assert_equal(lower, [7, 18, 29])
        np.testing.assert_equal(upper, [13, 22, 31])

    def test_summary_requires_reproduction_of_original_tube_contact(self):
        collision = {
            "success": False, "failed_stage": "transport",
            "executed_stages": ["grasp", "lift", "transport"], "wall_contact_samples": {"tube": 1},
        }
        successful = {
            "success": True, "failed_stage": None,
            "executed_stages": ["grasp", "lift", "transport", "insert"], "wall_contact_samples": {},
        }
        cases = [
            {
                "env_seed": 344, "trial": 6,
                "arms": {arm: collision if arm == "original" else successful for arm in experiment.ARMS},
            },
            {"env_seed": 347, "trial": 1, "arms": {arm: successful for arm in experiment.ARMS}},
        ]
        summary = experiment.summarize(cases)
        self.assertEqual(summary["matched_original_collisions"], 1)
        self.assertEqual(summary["original_mismatch_keys"], [(347, 1)])
        self.assertEqual(summary["by_arm"]["floor_plus_15mm"]["cleared_transport"], 1)

    def test_clearance_and_release_repairs_each_change_one_parameter(self):
        params = SkillParams(0.110, 0.060, 0.015, 0.15, 0.131, 0.09, 0.014)
        result = SimpleNamespace(params=params, success=False, runtime_error=None, failed_stage=StageName.TRANSPORT)
        telemetry = {"stage_peaks": {"transport": {"peak_barrier_contact_N": 8.0}},
                     "scalars": {"max_drop_vz": 0.44}}

        kind, lifted = propose_repair(result, telemetry, 0.205, set())
        self.assertEqual(kind, "clearance")
        self.assertEqual(lifted.to_dict(), {**params.to_dict(), "pre_place_height": 0.205})
        self.assertIsNone(propose_repair(result, telemetry, 0.205, {"clearance"}))
        self.assertIsNone(propose_repair(result, telemetry, 0.221, set()))

        result.failed_stage = StageName.INSERT
        result.params = lifted
        kind, released = propose_repair(result, telemetry, 0.205, {"clearance"})
        self.assertEqual(kind, "release")
        self.assertEqual(released.to_dict(), {**lifted.to_dict(), "release_height": 0.002})

    def test_release_gate_estimate_accounts_for_measured_gap_and_velocity(self):
        self.assertGreater(release_speed_bound(0.01365, -0.092, 9.81), SPEED_LIMIT_MPS)
        self.assertLess(release_speed_bound(0.003, 0.005, 9.81), SPEED_LIMIT_MPS)
        self.assertAlmostEqual(release_speed_bound(-0.001, -0.0004, 9.81), 0.0004)
