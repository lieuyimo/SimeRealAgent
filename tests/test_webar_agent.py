"""Unit and regression tests for src/webar_agent and P0 closed-loop driver."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "runs" / "check05-20261217"))

from webar_agent.evoi import (
    DEFAULT_LOSS,
    EVOIAgentPolicy,
    EntropyRelookPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
)
from webar_agent.gateway import (
    BudgetExhaustedError,
    CausalProtocolError,
    ObservationGateway,
)
from webar_agent.perception import bayesian_update_belief
from webar_agent.scorer import hole_world_pos, score_tube_placement
from webar_agent.types import (
    Checkpoint,
    Disposition,
    Hypothesis,
    ObservationFeatures,
    UserOrder,
    ViewSpec,
)
import run_closed_loop_abc as cl_runner


class TestGatewayIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.order = UserOrder("centrifuge_10slot_2", 2, 0)
        self.front = ObservationFeatures("front", 0.11, 0.0001, True, False, True)
        self.back = ObservationFeatures("back", 0.20, 0.0050, True, True, False)
        self.right = ObservationFeatures("right", 0.04, 0.0000, True, False, True)
        self.hyps = (
            Hypothesis("h1", "normal", (2, 0), False, 0.52, Disposition.ACCEPT_COMPLETE, (2, 0)),
            Hypothesis("h2", "neighbor", (3, 0), False, 0.48, Disposition.FLAG_MISPLACED, (2, 0)),
        )
        self.views = [
            ViewSpec("back", p_vis=0.9444, c_move=0.08, reachable=True),
            ViewSpec("right", p_vis=0.2778, c_move=0.12, reachable=False),
        ]

    def test_pre_reveal_logging_order_and_single_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "causal.jsonl"
            gw = ObservationGateway(
                "ep_test",
                self.order,
                self.front,
                {"back": self.back, "right": self.right},
                budget=1,
                log_path=log_path,
            )
            pol = EVOIAgentPolicy(DEFAULT_LOSS)
            dec = pol.decide(Checkpoint.POST_RELEASE, self.hyps, self.views, gw.budget)
            self.assertTrue(dec.should_relook)
            self.assertEqual(dec.chosen_view, "back")

            # Must reject revealing before pre_reveal log
            with self.assertRaises(CausalProtocolError):
                gw.request_relook("back", dec)

            gw.log_decision_before_reveal(dec)
            revealed = gw.request_relook("back", dec)
            self.assertEqual(revealed.view_id, "back")
            self.assertEqual(gw.budget, 0)

            # Second relook must raise without leaking
            dec2 = pol.decide(Checkpoint.PRE_GRASP, self.hyps, self.views, gw.budget)
            self.assertFalse(dec2.should_relook)
            with self.assertRaises((BudgetExhaustedError, CausalProtocolError)):
                gw.log_decision_before_reveal(dec)
                gw.request_relook("back", dec)

            lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertGreaterEqual(len(lines), 2)
            self.assertEqual(lines[0]["phase"], "pre_reveal")
            self.assertEqual(lines[1]["phase"], "post_reveal")
            self.assertLess(lines[0]["seq"], lines[1]["seq"])


class TestEVOIPolicies(unittest.TestCase):
    def setUp(self) -> None:
        self.views = [
            ViewSpec("back", p_vis=0.9444, c_move=0.08, reachable=True),
            ViewSpec("right", p_vis=0.2778, c_move=0.12, reachable=False),
        ]

    def test_divergent_occlusion_triggers_evoi_and_flips_disposition(self) -> None:
        hyps = (
            Hypothesis("h_ok", "normal", (2, 0), False, 0.55, Disposition.ACCEPT_COMPLETE, (2, 0)),
            Hypothesis("h_nb", "neighbor", (3, 0), False, 0.45, Disposition.FLAG_MISPLACED, (2, 0)),
        )
        evoi = EVOIAgentPolicy(DEFAULT_LOSS)
        dec = evoi.decide(Checkpoint.POST_RELEASE, hyps, self.views, budget_remaining=1)
        self.assertTrue(dec.should_relook)
        self.assertEqual(dec.chosen_view, "back")
        self.assertGreater(dec.net_gain_by_view["back"], 0.0)

        # Back view reveals tube actually in R3C1 -> flips from FLAG_MISPLACED to ACCEPT_COMPLETE
        back_obs = ObservationFeatures("back", 0.20, 0.005, True, True, False)
        post = bayesian_update_belief(hyps, back_obs, p_vis=0.9444, observed_slot_rc=(2, 0))
        final_dec = NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, post, self.views, 0)
        self.assertEqual(final_dec.recommended_action, Disposition.ACCEPT_COMPLETE)

    def test_non_divergent_ambiguity_skips_evoi_but_entropy_wastes_relook(self) -> None:
        # High Shannon entropy (~0.99 bits), but both plausible slots require FLAG_MISPLACED.
        hyps = (
            Hypothesis("nb_a", "neighbor", (3, 0), False, 0.55, Disposition.FLAG_MISPLACED, (2, 0)),
            Hypothesis("nb_b", "neighbor", (3, 1), False, 0.45, Disposition.FLAG_MISPLACED, (2, 0)),
        )
        evoi = EVOIAgentPolicy(DEFAULT_LOSS)
        ent = EntropyRelookPolicy(0.45, DEFAULT_LOSS)
        fix = FixedRelookPolicy("back", DEFAULT_LOSS)

        d_evoi = evoi.decide(Checkpoint.POST_RELEASE, hyps, self.views, budget_remaining=1)
        d_ent = ent.decide(Checkpoint.POST_RELEASE, hyps, self.views, budget_remaining=1)
        d_fix = fix.decide(Checkpoint.POST_RELEASE, hyps, self.views, budget_remaining=1)

        self.assertFalse(d_evoi.should_relook)
        self.assertAlmostEqual(d_evoi.net_gain_by_view["back"], -0.08, places=6)
        self.assertEqual(d_evoi.recommended_action, Disposition.FLAG_MISPLACED)
        self.assertTrue(d_ent.should_relook)
        self.assertTrue(d_fix.should_relook)

    def test_high_move_cost_skips_relook(self) -> None:
        hyps = (
            Hypothesis("h_ok", "normal", (2, 0), False, 0.52, Disposition.ACCEPT_COMPLETE, (2, 0)),
            Hypothesis("h_nb", "neighbor", (3, 0), False, 0.48, Disposition.FLAG_MISPLACED, (2, 0)),
        )
        expensive_views = [ViewSpec("back", p_vis=0.9444, c_move=0.60, reachable=True)]
        dec = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps, expensive_views, 1)
        self.assertFalse(dec.should_relook)
        self.assertLess(dec.net_gain_by_view["back"], 0.0)


class TestDerivedTruthScorer(unittest.TestCase):
    def test_run_b_legacy_false_pass_vs_derived_fail_and_run_c_pass(self) -> None:
        r_mat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        sp_init = np.array([-0.10, -0.72, 0.006])
        target_rc = (2, 0)
        cached_target = hole_world_pos(sp_init, r_mat, *target_rc)

        # Rack shifted +45 mm along +x
        sp_moved = sp_init + np.array([0.045, 0.0, 0.0])

        # Run B: tube dropped at old cached position (misses moved rack!)
        res_b = score_tube_placement(
            tube_root_w=cached_target + np.array([0.001, 0.0, 0.0]),
            cached_target_w=cached_target,
            rack_site_pos=sp_moved,
            rack_site_xmat=r_mat,
            target_rc=target_rc,
        )
        self.assertTrue(res_b["legacy_cached_success"])
        self.assertFalse(res_b["derived_truth_success"])
        self.assertGreater(res_b["xy_err_derived_mm"], 40.0)

        # Run C: tube inserted into moved rack's R3C1
        moved_hole = hole_world_pos(sp_moved, r_mat, *target_rc)
        res_c = score_tube_placement(
            tube_root_w=moved_hole + np.array([0.001, -0.001, 0.0]),
            cached_target_w=cached_target,
            rack_site_pos=sp_moved,
            rack_site_xmat=r_mat,
            target_rc=target_rc,
        )
        self.assertFalse(res_c["legacy_cached_success"])
        self.assertTrue(res_c["derived_truth_success"])
        self.assertLess(res_c["xy_err_derived_mm"], 15.0)


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=float)
        self.dtype = np.float32
        self.device = "cpu"

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def to(self, *args, **kwargs) -> "_FakeTensor":
        del args, kwargs
        return self

    def __array__(self, dtype=None):
        return np.asarray(self._arr, dtype=dtype or float)

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def __setitem__(self, item, val):
        self._arr[item] = np.asarray(val, dtype=float)

    def __add__(self, other):
        return _FakeTensor(self._arr + np.asarray(other, dtype=float))


# Build a lightweight torch stub inside the unit test only if torch is absent locally.
class TestClosedLoopDriverMock(unittest.TestCase):
    def test_driver_calls_policy_reset_and_never_mutates_qpos_on_relook(self) -> None:
        class _TorchStub:
            @staticmethod
            def tensor(val, dtype=None, device=None):
                del dtype, device
                return _FakeTensor(np.asarray(val, dtype=float))

        sys.modules.setdefault("torch", _TorchStub())  # type: ignore[arg-type]

        r_mat = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        sp_init = np.array([-0.10, -0.72, 0.006])
        tgt_rc = (2, 0)
        tgt_init = hole_world_pos(sp_init, r_mat, *tgt_rc)

        class MockSim:
            def __init__(self) -> None:
                qpos = np.zeros((1, 25), dtype=float)
                qpos[0, 18:21] = np.array([0.05, -0.72, 0.006])
                self.data = SimpleNamespace(
                    qpos=_FakeTensor(qpos),
                    mocap_pos=_FakeTensor(np.array([[[0.0, 0.0, 0.0], [-0.10, -0.72, 0.03]]])),
                    site_xpos=_FakeTensor(np.array([[sp_init]])),
                    site_xmat=_FakeTensor(np.array([[r_mat.reshape(-1)]])),
                )
                self.step_count = 0

            def forward(self) -> None:
                # Recompute site_xpos[0,0] from mocap_pos[0,1] shift
                delta = self.data.mocap_pos._arr[0, 1, :2] - np.array([-0.10, -0.72])
                self.data.site_xpos._arr[0, 0, :2] = sp_init[:2] + delta

        class MockRawEnv:
            def __init__(self) -> None:
                self.sim = MockSim()
                self.abpp_xhand_tube_insert_target_tube_pose_w = _FakeTensor(
                    np.array([[tgt_init[0], tgt_init[1], tgt_init[2], 1.0, 0.0, 0.0, 0.0]])
                )

        class MockWrapper:
            def __init__(self) -> None:
                self.unwrapped = MockRawEnv()
                self.step_idx = 0

            def reset(self):
                self.step_idx = 0
                return {"target_tube_pose_w": _FakeTensor(self.unwrapped.abpp_xhand_tube_insert_target_tube_pose_w._arr.copy())}, {}

            def step(self, action):
                self.step_idx += 1
                if self.step_idx == 2:
                    # Tube lifted above 30 mm during LIFT stage
                    self.unwrapped.sim.data.qpos._arr[0, 18:21] = np.array([0.05, -0.72, 0.060])
                elif self.step_idx >= 5:
                    # Drop tube at whatever target policy latched during MOVE
                    self.unwrapped.sim.data.qpos._arr[0, 18:21] = action
                obs = {"target_tube_pose_w": _FakeTensor(self.unwrapped.abpp_xhand_tube_insert_target_tube_pose_w._arr.copy())}
                return obs, 0.0, np.array([False]), {}

        class MockPolicy:
            def __init__(self) -> None:
                self.reset_called = False
                self.stage = np.array([3], dtype=int)  # LIFT
                self.latched_target = None
                self.calls = 0

            def reset(self) -> None:
                self.reset_called = True
                self.stage[0] = 3
                self.latched_target = None
                self.calls = 0

            def __call__(self, obs):
                self.calls += 1
                if self.calls == 3:
                    # Transition to MOVE and latch obs["target_tube_pose_w"]
                    self.stage[0] = 4
                    self.latched_target = np.asarray(obs["target_tube_pose_w"])[0, :3].copy()
                elif self.calls >= 5:
                    self.stage[0] = 10  # HOLD
                return self.latched_target if self.latched_target is not None else tgt_init

        env = MockWrapper()
        pol = MockPolicy()
        qpos_observed_before_relook = []

        def fake_relook(rc):
            # Confirm qpos has NOT been teleported to moved hole
            qpos_observed_before_relook.append(env.unwrapped.sim.data.qpos._arr[0, 18:21].copy())
            sp_now = env.unwrapped.sim.data.site_xpos._arr[0, 0]
            return hole_world_pos(sp_now, r_mat, *rc), {"source": "mock_icp"}

        res = cl_runner.run_episode(
            env=env,
            policy=pol,
            rack_body_id=0,
            rack_site_id=0,
            rack_mocap_id=1,
            mode="moved_relook",
            delta_xy=(0.045, 0.0),
            relook_fn=fake_relook,
            max_steps=40,
            settle_steps=3,
        )
        self.assertTrue(pol.reset_called)
        self.assertTrue(res["moved"])
        self.assertTrue(res["relooked"])
        self.assertEqual(len(qpos_observed_before_relook), 1)
        # Tube was still at lifted height during relook, NOT teleported to z=0.006
        self.assertGreater(qpos_observed_before_relook[0][2], 0.030)
        self.assertTrue(res["derived_truth_success"])
        self.assertFalse(res["legacy_cached_success"])


if __name__ == "__main__":
    unittest.main()
