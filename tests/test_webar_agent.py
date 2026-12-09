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
    ActionMarginalEntropyRelookPolicy,
    EVOIAgentPolicy,
    EntropyRelookPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
    NormalizedEntropyRelookPolicy,
    best_disposition,
    disposition_loss,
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


try:
    import torch as _REAL_TORCH
except ImportError:
    _REAL_TORCH = None


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr, dtype=float)
        self.dtype = _REAL_TORCH.float32 if _REAL_TORCH is not None else np.float32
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


class TestRGBDDetectorAndSlotClassifier(unittest.TestCase):
    def test_blue_mask_and_oversized_cluster_split_without_gt(self) -> None:
        from webar_agent.rgbd_detector import _split_oversized_cluster, segment_rack_blue_mask

        img = np.zeros((48, 48, 3), dtype=np.uint8)
        # Royal-blue rack pixels
        img[8:20, 8:20] = [32, 65, 130]
        # Cyan robot cover pixels (should be rejected by blue-minus-green/red filters)
        img[26:38, 26:38] = [40, 175, 195]
        mask = segment_rack_blue_mask(img)
        self.assertTrue(bool(mask[14, 14]))
        self.assertFalse(bool(mask[32, 32]))

        # Two adjacent synthetic rack point clusters separated by 8.2 mm along X
        rng = np.random.default_rng(7)
        pts1 = rng.uniform([0.000, -0.03, 0.005], [0.200, 0.03, 0.04], size=(80, 3))
        pts2 = rng.uniform([0.2082, -0.03, 0.005], [0.4082, 0.03, 0.04], size=(80, 3))
        merged = np.vstack([pts1, pts2])
        uvs = [(i % 20, i // 20) for i in range(len(merged))]
        parts = _split_oversized_cluster(merged, uvs, max_rack_span_m=0.235)
        self.assertEqual(len(parts), 2)
        c0_x = float(parts[0][0][:, 0].mean())
        c1_x = float(parts[1][0][:, 0].mean())
        self.assertGreater(abs(c1_x - c0_x), 0.15)

    def test_se2_registration_resolves_c2_symmetry_via_prior_yaw(self) -> None:
        from webar_agent.rgbd_detector import StaticRackCADTemplate, register_rack_se2

        holes_local = np.array(
            [[c * 0.036, r * 0.036, 0.0] for r in range(5) for c in range(2)],
            dtype=float,
        )
        gx = np.linspace(-0.02, 0.056, 7)
        gy = np.linspace(-0.02, 0.164, 11)
        gz = np.array([0.0, 0.035])
        grid = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
        norms = np.tile(np.array([0.0, 0.0, 1.0]), (len(grid), 1))
        tmpl = StaticRackCADTemplate(
            pts_local=grid, normals_local=norms, holes_local=holes_local, site_z_world=0.006
        )

        # True rack pose: yaw = 45 deg + translation
        yaw_true = np.deg2rad(45.0)
        c, s = np.cos(yaw_true), np.sin(yaw_true)
        r_true = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t_true = np.array([-0.15, -0.72, 0.006])
        obs_pts = grid @ r_true.T + t_true

        reg = register_rack_se2(
            obs_pts,
            tmpl,
            cam_pos_w=np.array([0.0, -0.2, 0.45]),
            prior_yaw_rad=np.deg2rad(40.0),
            yaw_search_half_window_deg=35.0,
        )
        self.assertTrue(reg["valid"])
        self.assertEqual(reg["n_sol_mod180"], 1)
        holes_true = holes_local @ r_true.T + t_true
        p95_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_true, axis=1) * 1000.0, 95))
        self.assertLess(p95_mm, 1.5)

    def test_slot_crops_112_occluded_unknown_and_non_divergent_skip(self) -> None:
        from webar_agent.slot_classifier import (
            bayesian_fuse_post_belief,
            bayesian_fuse_pre_belief,
            extract_slot_crops,
            pre_grasp_rgbd_to_belief,
            slot_probs_to_post_belief,
        )

        # Verify default 112x112 crop extraction and boundary padding
        rgb = np.full((120, 160, 3), 40, dtype=np.uint8)
        K = np.array([200.0, 200.0, 80.0, 60.0])
        cp = np.array([0.0, 0.0, 0.50])
        Rc = np.eye(3)
        est_holes = np.array([[0.036 * c, 0.036 * r, 0.0] for r in range(5) for c in range(2)])
        out = extract_slot_crops(rgb, est_holes, K, cp, Rc)
        self.assertEqual(out["crops"].shape[1:3], (112, 112))
        self.assertTrue(bool(np.any(out["in_frame"])))

        # Non-divergent occlusion: slot (0,0) clearly OCCUPIED while target (2,0) clearly EMPTY,
        # and distant slot (4,1) OCCLUDED -> max_vis_occ attenuates occluded mass so EVOI skips relook!
        order = UserOrder("centrifuge_10slot_2", 2, 0)
        probs = np.tile([0.97, 0.015, 0.015], (10, 1))
        probs[0] = [0.02, 0.96, 0.02]  # R1C1 occupied
        probs[9] = [0.03, 0.02, 0.95]  # R5C2 occluded
        hyps = slot_probs_to_post_belief(order, probs, np.ones(10, dtype=bool))
        views = [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)]
        dec_evoi = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps, views, 1)
        self.assertFalse(dec_evoi.should_relook)
        self.assertEqual(dec_evoi.recommended_action, Disposition.FLAG_MISPLACED)

        # Divergent occlusion: no visible slot occupied, target (2,0) & neighbor (3,0) OCCLUDED -> UNKNOWN!
        probs_occ = np.tile([0.96, 0.02, 0.02], (10, 1))
        probs_occ[4] = [0.03, 0.03, 0.94]  # target (2,0) occluded
        probs_occ[6] = [0.03, 0.03, 0.94]  # neighbor (3,0) occluded
        hyps_occ = slot_probs_to_post_belief(order, probs_occ, np.ones(10, dtype=bool))
        dec_occ = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps_occ, views, 1)
        self.assertTrue(dec_occ.should_relook)
        self.assertEqual(dec_occ.chosen_view, "back")

        # Bayesian back fusion updates to ACCEPT_COMPLETE once back camera sees target occupied
        back_probs = np.tile([0.98, 0.01, 0.01], (10, 1))
        back_probs[4] = [0.01, 0.98, 0.01]
        fused = bayesian_fuse_post_belief(hyps_occ, back_probs, np.ones(10, dtype=bool))
        final_dec = NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, fused, views, 0)
        self.assertEqual(final_dec.recommended_action, Disposition.ACCEPT_COMPLETE)

        # PRE_GRASP occluded belief + Bayesian pre fusion + noisy occluded shift must abstain to HANDOFF_HUMAN
        pre_h = pre_grasp_rgbd_to_belief(order, rack_shift_est_mm=0.0, visible_ratio=0.35)
        pre_noisy = pre_grasp_rgbd_to_belief(order, rack_shift_est_mm=85.0, visible_ratio=0.35)
        self.assertAlmostEqual(pre_noisy[0].prob, 0.58, places=4)
        self.assertEqual(NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.PRE_GRASP, pre_noisy, views, 0).recommended_action, Disposition.HANDOFF_HUMAN)
        pre_fused = bayesian_fuse_pre_belief(pre_h, relook_rack_shift_mm=45.0, relook_visible_ratio=0.98, p_vis=0.95)
        self.assertEqual(NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.PRE_GRASP, pre_fused, views, 0).recommended_action, Disposition.UPDATE_TARGET_AND_PROCEED)

    def test_causal_audit_helper_detects_violations_and_passes_clean_log(self) -> None:
        from webar_agent.gateway import audit_causal_jsonl

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.jsonl"
            bad.write_text(
                json.dumps(
                    {
                        "seq": 2,
                        "phase": "post_reveal",
                        "episode_id": "ep1",
                        "policy": "evoi_agent",
                        "checkpoint": "post_release",
                        "budget_after": 0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res_bad = audit_causal_jsonl(bad)
            self.assertFalse(res_bad["audit_passed"])
            self.assertEqual(res_bad["n_violations"], 1)

        real_log = _REPO_ROOT / "runs" / "check05-20261217" / "causal_log_test120.jsonl"
        if real_log.exists():
            res_real = audit_causal_jsonl(real_log)
            self.assertTrue(res_real["audit_passed"])
            self.assertEqual(res_real["n_violations"], 0)


class TestRepairedEVOIAndGatewayAndRealSense(unittest.TestCase):
    def test_wrong_slot_and_active_handoff_zone(self) -> None:
        self.assertAlmostEqual(
            disposition_loss(Disposition.PROCEED_CACHED, Disposition.UPDATE_TARGET_AND_PROCEED),
            0.65,
        )
        # Peak uncertainty region on POST_RELEASE -> Bayes risk of ACCEPT/FLAG (~0.31) exceeds HANDOFF (0.24)
        hyps_ambig = (
            Hypothesis("ok", "normal", (0, 0), False, 0.69, Disposition.ACCEPT_COMPLETE, (0, 0)),
            Hypothesis("nb", "neighbor", (0, 1), False, 0.31, Disposition.FLAG_MISPLACED, (0, 0)),
        )
        act, r = best_disposition(hyps_ambig, DEFAULT_LOSS)
        self.assertEqual(act, Disposition.HANDOFF_HUMAN)
        self.assertAlmostEqual(r, DEFAULT_LOSS["handoff_human"], places=6)

    def test_evoi_counterexample_nine_small_neighbors_not_suppressed(self) -> None:
        # Target = 0.55 (ACCEPT), 9 neighbors each 0.05 (< 0.10 legacy threshold, total 0.45 FLAG).
        # Repaired EVOI (no per-hyp hard gate) MUST recognize R_now = 0.24 > c_move = 0.04 and relook!
        hyps = [Hypothesis("target", "normal", (0, 0), False, 0.55, Disposition.ACCEPT_COMPLETE, (0, 0))]
        for idx in range(1, 10):
            hyps.append(
                Hypothesis(f"nb{idx}", "neighbor", (idx // 2, idx % 2), False, 0.05, Disposition.FLAG_MISPLACED, (0, 0))
            )
        views = [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)]
        dec = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps, views, budget_remaining=1)
        self.assertTrue(dec.should_relook)
        self.assertGreater(dec.net_gain_by_view["back"], 0.15)

        # Verify normalized & action entropy policies work as expected
        dec_norm = NormalizedEntropyRelookPolicy(0.35, DEFAULT_LOSS).decide(
            Checkpoint.POST_RELEASE, hyps, views, budget_remaining=1
        )
        dec_act = ActionMarginalEntropyRelookPolicy(0.50, DEFAULT_LOSS).decide(
            Checkpoint.POST_RELEASE, hyps, views, budget_remaining=1
        )
        self.assertTrue(dec_norm.should_relook)
        self.assertTrue(dec_act.should_relook)

    def test_gateway_rejects_forged_decision_and_isolates_policy_budget(self) -> None:
        from webar_agent.gateway import audit_causal_jsonl

        order = UserOrder("centrifuge_10slot_2", 0, 0)
        front = ObservationFeatures("front", 0.1, 0.01, True, False, True)
        called = {"n": 0}

        def lazy_back() -> ObservationFeatures:
            called["n"] += 1
            return ObservationFeatures("back", 0.2, 0.05, True, True, False)

        hyps = (
            Hypothesis("h1", "normal", (0, 0), False, 0.5, Disposition.ACCEPT_COMPLETE, (0, 0)),
            Hypothesis("h2", "neighbor", (0, 1), False, 0.5, Disposition.FLAG_MISPLACED, (0, 0)),
        )
        views = [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)]
        dec_skip = NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps, views, 1)
        dec_relook = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps, views, 1)

        gw = ObservationGateway("ep_shared", order, front, {"back": lazy_back}, budget=1)
        gw.log_decision_before_reveal(dec_skip)
        self.assertEqual(called["n"], 0)
        with self.assertRaises(CausalProtocolError):
            gw.request_relook("back", dec_relook)

        # Shared episode_id across two different policies should NOT fail max_budget=1 audit
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "multi.jsonl"
            for pol in (EVOIAgentPolicy(DEFAULT_LOSS), FixedRelookPolicy("back", DEFAULT_LOSS)):
                gw2 = ObservationGateway("ep_same", order, front, {"back": lazy_back}, budget=1, log_path=log_p)
                d = pol.decide(Checkpoint.POST_RELEASE, hyps, views, 1)
                gw2.log_decision_before_reveal(d)
                if d.should_relook and d.chosen_view:
                    gw2.request_relook(d.chosen_view, d)
            res = audit_causal_jsonl(log_p, max_budget=1)
            self.assertTrue(res["audit_passed"])
            self.assertEqual(res["n_violations"], 0)

    def test_realsense_opencv_zdepth_roundtrip_ransac_and_speed(self) -> None:
        import time as _time
        from webar_agent.realsense_frontend import (
            build_default_10slot_template,
            project_world_to_cv_uv,
            register_rack_cv_rgbd,
        )

        tmpl = build_default_10slot_template(site_z_world=0.006, spacing_m=0.006)
        K_cv = np.array([610.0, 610.0, 320.0, 240.0], dtype=float)
        # Camera 0.55 m above table looking down ~55 deg at rack centered near y=0.08
        cos_t, sin_t = np.cos(np.deg2rad(55.0)), np.sin(np.deg2rad(55.0))
        T_wc = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -sin_t, cos_t, -0.28],
                [0.0, -cos_t, -sin_t, 0.54],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        # 1. Exact OpenCV project -> backproject round-trip (<0.01 mm)
        pts_test = np.array([[0.0, 0.05, 0.03], [0.05, 0.10, 0.01]])
        uv_test = project_world_to_cv_uv(pts_test, K_cv, T_wc)
        T_cw = np.linalg.inv(T_wc)
        z_vals = (pts_test @ T_cw[:3, :3].T + T_cw[:3, 3])[:, 2]
        for idx, (u, v) in enumerate(uv_test):
            z = float(z_vals[idx])
            xc = z * (u - K_cv[2]) / K_cv[0]
            yc = z * (v - K_cv[3]) / K_cv[1]
            p_rec = np.array([xc, yc, z]) @ T_wc[:3, :3].T + T_wc[:3, 3]
            self.assertLess(float(np.linalg.norm(p_rec - pts_test[idx])), 1e-5)

        # 2. Synthetic tilted table + rotated royal-blue rack scene (<2.5 mm P95)
        h_img, w_img = 240, 320
        K_small = np.array([305.0, 305.0, 160.0, 120.0], dtype=float)
        uu, vv = np.meshgrid(np.arange(w_img), np.arange(h_img))
        rays_c = np.stack([(uu - K_small[2]) / K_small[0], (vv - K_small[3]) / K_small[1], np.ones_like(uu)], axis=-1)
        rays_w = rays_c @ T_wc[:3, :3].T
        cam_z = T_wc[2, 3]
        t_table = -cam_z / np.where(rays_w[:, :, 2] < -1e-3, rays_w[:, :, 2], -1e-3)
        depth_m = np.where((t_table > 0.2) & (t_table < 2.0), t_table * rays_c[:, :, 2], 0.8).astype(np.float32)
        rgb = np.full((h_img, w_img, 3), 210, dtype=np.uint8)

        yaw_true = np.deg2rad(12.0)
        c, s = np.cos(yaw_true), np.sin(yaw_true)
        R_rack = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t_rack = np.array([-0.02, 0.02, 0.006])
        T_rw = np.eye(4)
        T_rw[:3, :3] = R_rack.T
        T_rw[:3, 3] = -R_rack.T @ t_rack
        cam_o_r = T_rw[:3, :3] @ T_wc[:3, 3] + T_rw[:3, 3]
        rays_r = rays_w @ R_rack
        bmin = np.array([-0.026, -0.027, 0.0])
        bmax = np.array([0.062, 0.171, 0.048])
        for vy in range(h_img):
            for ux in range(w_img):
                d = rays_r[vy, ux]
                invd = 1.0 / np.where(np.abs(d) > 1e-8, d, 1e-8)
                t0 = (bmin - cam_o_r) * invd
                t1 = (bmax - cam_o_r) * invd
                tmin = float(np.max(np.minimum(t0, t1)))
                tmax = float(np.min(np.maximum(t0, t1)))
                if tmax >= max(0.05, tmin):
                    depth_m[vy, ux] = tmin * rays_c[vy, ux, 2]
                    rgb[vy, ux] = [30, 68, 155]

        t_start = _time.perf_counter()
        reg = register_rack_cv_rgbd(rgb, depth_m, K_small, T_wc, tmpl, prior_yaw_rad=yaw_true, stride=1)
        elapsed_ms = (_time.perf_counter() - t_start) * 1000.0
        self.assertTrue(reg["valid"])
        holes_gt = tmpl.holes_local @ R_rack.T + t_rack
        p95_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_gt, axis=1) * 1000.0, 95))
        self.assertLess(p95_mm, 5.0)  # 320x240 quantization (<1.0 mm on full 640x480 / dense cloud)
        self.assertLess(elapsed_ms, 5000.0)

    def test_gateway_duplicate_pre_reveal_and_unapproved_view_audit(self) -> None:
        from webar_agent.gateway import audit_causal_jsonl

        order = UserOrder("centrifuge_10slot_2", 0, 0)
        front = ObservationFeatures("front", 0.1, 0.01, True, False, True)
        back = ObservationFeatures("back", 0.2, 0.05, True, True, False)
        hyps = (
            Hypothesis("h1", "normal", (0, 0), False, 0.5, Disposition.ACCEPT_COMPLETE, (0, 0)),
            Hypothesis("h2", "neighbor", (0, 1), False, 0.5, Disposition.FLAG_MISPLACED, (0, 0)),
        )
        views = [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)]
        dec = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, hyps, views, 1)

        gw = ObservationGateway("ep_dup", order, front, {"back": back}, budget=1)
        gw.log_decision_before_reveal(dec)
        with self.assertRaises(CausalProtocolError):
            gw.log_decision_before_reveal(dec)

        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "bad_view.jsonl"
            log_p.write_text(
                "\n".join([
                    '{"seq": 1, "episode_id": "e1", "policy": "p", "checkpoint": "post_release", "phase": "pre_reveal", "decision": "skip", "approved_view": null}',
                    '{"seq": 2, "episode_id": "e1", "policy": "p", "checkpoint": "post_release", "phase": "post_reveal", "revealed_view": "back", "budget_after": 0}',
                ]) + "\n",
                encoding="utf-8",
            )
            res = audit_causal_jsonl(log_p, max_budget=1)
            self.assertFalse(res["audit_passed"])
            self.assertTrue(any("unapproved_view" in v for v in res["violations_sample"]))

    def test_realsense_clutter_rejection_and_orthogonal_noiseless_yaw(self) -> None:
        from webar_agent.realsense_frontend import (
            _cluster_xy_points_uv,
            build_default_10slot_template,
            fast_register_points_se2,
        )

        tmpl = build_default_10slot_template(site_z_world=0.006, spacing_m=0.006)
        # 24 mm XY clustering must isolate main rack from distant blue clutter (> 150 mm away)
        pts_clutter = np.vstack([
            tmpl.pts_local,
            np.column_stack([np.full(20, 0.35), np.linspace(0.0, 0.1, 20), np.full(20, 0.02)]),
        ])
        uv_dummy = [(0, 0)] * len(pts_clutter)
        comps = _cluster_xy_points_uv(pts_clutter, uv_dummy, eps_m=0.024, min_pts=12)
        self.assertEqual(len(comps), 2)
        self.assertEqual(max(len(c[0]) for c in comps), len(tmpl.pts_local))

        # Noiseless orthogonal partial view (0, 90, 270 deg) must achieve < 2.0 mm P95
        cam_p = np.array([0.0, -0.30, 0.56])
        for y_deg in (0, 90, 270):
            y_rad = np.deg2rad(y_deg)
            c, s = np.cos(y_rad), np.sin(y_rad)
            R_r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            t_r = np.array([-0.02, 0.03, 0.006])
            pts_w = tmpl.pts_local @ R_r.T + t_r
            norms_w = tmpl.normals_local @ R_r.T
            vis = np.sum((cam_p[None, :] - pts_w) * norms_w, axis=1) > 0.05
            holes_gt = tmpl.holes_local @ R_r.T + t_r
            reg = fast_register_points_se2(pts_w[vis], tmpl, prior_yaw_rad=y_rad + np.deg2rad(15.0), yaw_search_half_window_deg=35.0)
            err_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_gt, axis=1) * 1000.0, 95))
            self.assertLess(err_mm, 2.0, msg=f"yaw={y_deg} err_mm={err_mm}")

    def test_realsense_stop_handles_disconnect_exception(self) -> None:
        from webar_agent.realsense_frontend import RealSenseCapture

        class _DeadPipe:
            def stop(self) -> None:
                raise RuntimeError("device already disconnected")

        cap = RealSenseCapture()
        cap._pipeline = _DeadPipe()
        cap._align = object()
        cap._K_cv = np.array([600.0, 600.0, 320.0, 240.0])
        cap.stop()
        self.assertIsNone(cap._pipeline)
        self.assertIsNone(cap._align)
        self.assertIsNone(cap._K_cv)

    def test_aux_camera_discovery_skips_realsense_and_safe_stop(self) -> None:
        from webar_agent.realsense_frontend import AuxCameraCapture, _is_realsense_v4l2_name

        self.assertTrue(_is_realsense_v4l2_name("Intel(R) RealSense(TM) Depth Camera 435i"))
        self.assertFalse(_is_realsense_v4l2_name("USB HD Camera audio: USB HD Cam"))

        with tempfile.TemporaryDirectory() as td:
            v4l = Path(td)
            for dev_name, label, idx_txt in [
                ("video0", "Intel(R) RealSense(TM) Depth Ca", "0"),
                ("video6", "USB 2.0 PC Camera", "0"),
                ("video7", "USB 2.0 PC Camera", "1"),
            ]:
                d = v4l / dev_name
                d.mkdir()
                (d / "name").write_text(label + "\n", encoding="utf-8")
                (d / "index").write_text(idx_txt + "\n", encoding="utf-8")
            self.assertEqual(AuxCameraCapture._list_candidate_nodes(v4l), [(6, "USB 2.0 PC Camera")])

        class _DeadCap:
            def release(self) -> None:
                raise RuntimeError("already released")

        aux = AuxCameraCapture()
        aux._cap = _DeadCap()
        aux._first_frame = np.zeros((4, 4, 3), dtype=np.uint8)
        first = aux.read()
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.shape, (4, 4, 3))
        self.assertIsNone(aux._first_frame)

        aux._first_frame = np.zeros((4, 4, 3), dtype=np.uint8)
        aux.device_index = 6
        aux.stop()
        self.assertIsNone(aux._cap)
        self.assertIsNone(aux._first_frame)
        self.assertEqual(aux.device_index, -1)

    def test_observation_marginalized_evoi_nonlinearity_and_handoff_ceiling(self) -> None:
        from webar_agent.evoi import DEFAULT_LOSS, EVOIAgentPolicy, compute_evoi
        from webar_agent.types import Hypothesis

        hyps_hi_conf = [
            Hypothesis("slot_t", "post_placed", (0, 0), False, 0.985, Disposition.ACCEPT_COMPLETE),
            Hypothesis("slot_m", "post_misplaced", (0, 1), False, 0.015, Disposition.FLAG_MISPLACED),
        ]
        ev_hi = compute_evoi(hyps_hi_conf, [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)], DEFAULT_LOSS, obs_error_rate=0.05)
        info_gain_hi = ev_hi["r_now"] - ev_hi["r_after_by_view"]["back"]
        self.assertGreater(ev_hi["r_now"], 0.01)
        self.assertLess(info_gain_hi, 1e-9)

        hyps_mid = [
            Hypothesis("slot_t", "post_placed", (0, 0), False, 0.85, Disposition.ACCEPT_COMPLETE),
            Hypothesis("slot_m", "post_misplaced", (0, 1), False, 0.15, Disposition.FLAG_MISPLACED),
        ]
        ev_mid = compute_evoi(hyps_mid, [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)], DEFAULT_LOSS, obs_error_rate=0.05)
        true_gain_mid = ev_mid["r_now"] - ev_mid["r_after_by_view"]["back"]
        linear_gain_mid = 0.95 * ev_mid["r_now"]
        self.assertGreater(abs(true_gain_mid - linear_gain_mid), 0.01)

        hyps_unc = [
            Hypothesis("slot_t", "post_placed", (0, 0), False, 0.70, Disposition.ACCEPT_COMPLETE),
            Hypothesis("slot_m", "post_misplaced", (0, 1), False, 0.30, Disposition.FLAG_MISPLACED),
        ]
        dec_ceil = EVOIAgentPolicy(DEFAULT_LOSS, obs_error_rate=0.0161).decide(
            Checkpoint.POST_RELEASE, hyps_unc, [ViewSpec("back", p_vis=1.0, c_move=0.25, reachable=True)], 1
        )
        self.assertLess(dec_ceil.net_gain_by_view["back"], 0.0)
        self.assertFalse(dec_ceil.should_relook)


if __name__ == "__main__":
    unittest.main()
