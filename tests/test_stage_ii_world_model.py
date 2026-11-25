"""Unit and integration tests for Stage II 3D Virtual Workspace, World Model, and Grounding modules."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from webar_bbo import (  # noqa: E402
    BENCHMARK_TASKS,
    HELD_OUT_MULTILAYOUT_SEEDS,
    OOD_TEST_MIN_SEED,
    PhysicsSkillSimulator,
    PortableStageWorldModel,
    PortableVisionGroundingModel,
    SchemaValidationError,
    SimulatedWebARHumanOracle,
    VirtualSceneSpec,
    assert_split_seed_valid,
    compute_click_grounding_sample,
    compute_world_model_surprise,
    default_studio_presets,
    extract_stage_targets,
    make_click_heatmap_grid,
    metadata_vector_from_sample,
    run_world_model_guided_episode,
    sample_virtual_scene_spec,
)
from webar_bbo.virtual_space import GroundingSpec, SCENE_FEATURE_DIM  # noqa: E402
from webar_bbo.world_model import STAGE_NAMES, STAGE_PARAM_INDICES, TELE_SUMMARY_DIM  # noqa: E402


def _make_dummy_portable_wm(bias_grasp_logit: float = 2.0, bias_margin: float = 0.6) -> PortableStageWorldModel:
    def _lin(in_d: int, out_d: int, bias: float = 0.0, scale: float = 0.01) -> dict:
        w = [[(scale if i == j % in_d else 0.0) for j in range(in_d)] for i in range(out_d)]
        b = [bias for _ in range(out_d)]
        return {"type": "linear", "weight": w, "bias": b}

    members = []
    for k in range(3):
        lat = 8
        transitions = {}
        heads = {}
        for st in STAGE_NAMES:
            p_dim = len(STAGE_PARAM_INDICES[st])
            transitions[st] = [_lin(lat + p_dim, lat, bias=0.05 * (k - 1)), {"type": "silu"}]
            b_pass = bias_grasp_logit if st == "grasp" else 0.5
            heads[st] = [{"type": "linear", "weight": [[0.01] * lat, [0.02] * lat], "bias": [bias_margin, b_pass]}]
        members.append(
            {
                "scene_encoder": [_lin(SCENE_FEATURE_DIM, lat, bias=0.1), {"type": "silu"}],
                "transitions": transitions,
                "stage_heads": heads,
                "tele_head": [_lin(lat, TELE_SUMMARY_DIM, bias=0.75 if bias_grasp_logit > 0 else 0.05)],
                "obj_head": [_lin(lat, 1, bias=0.4)],
            }
        )
    return PortableStageWorldModel({"model_type": "stage_transition_ensemble", "members": members})


class TestStageIIVirtualSpaceAndWorldModel(unittest.TestCase):
    def test_virtual_scene_spec_schema_and_ood_split_guard(self) -> None:
        schema_path = ROOT / "schemas" / "virtual_scene_spec.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        for req in ("scene_id", "split", "env_seed", "tube", "barrier", "camera", "grounding"):
            self.assertIn(req, schema["required"])

        # Strict OOD guard rejects held-out multilayout seeds and >=100 seeds inside train/val
        for bad_seed in sorted(HELD_OUT_MULTILAYOUT_SEEDS) + [OOD_TEST_MIN_SEED]:
            with self.assertRaises(SchemaValidationError):
                assert_split_seed_valid("train", bad_seed)
            with self.assertRaises(SchemaValidationError):
                assert_split_seed_valid("val", bad_seed)

        rng = random.Random(123)
        for idx in range(25):
            sp_tr = sample_virtual_scene_spec("train", rng, idx)
            self.assertEqual(len(sp_tr.feature_vector()), SCENE_FEATURE_DIM)
            self.assertNotIn(sp_tr.env_seed, HELD_OUT_MULTILAYOUT_SEEDS)
            reloaded = VirtualSceneSpec.from_dict(sp_tr.to_dict(), check_split_guard=True)
            self.assertEqual(reloaded.scene_id, sp_tr.scene_id)

    def test_exact_3d_ray_cylinder_grounding_math(self) -> None:
        presets = default_studio_presets()
        spec = presets["cluttered_wet_s0"]
        spec.grounding = GroundingSpec(drift_offset_mm=9.5, pnp_reproj_err_px=1.4, is_low_residual_fn=True)
        click = compute_click_grounding_sample(spec, target_h_true_mm=95.0, azimuth_surface_offset_rad=0.0)
        self.assertIsNotNone(click)
        assert click is not None
        self.assertAlmostEqual(click["h_cylinder_mm"], 95.0, delta=0.05)
        self.assertAlmostEqual(click["delta_click_mm"], 9.5, delta=0.05)
        self.assertTrue(click["is_drifted"])
        self.assertTrue(click["is_low_residual_fn"])
        # Oblique camera hitting tube front radius 14mm produces systematic planar parallax bias > 2mm
        self.assertGreater(abs(click["parallax_bias_mm"]), 2.0)

        hm = make_click_heatmap_grid(64, 64, click["u_norm"], click["v_norm"], sigma_px=4.0)
        self.assertEqual(len(hm), 64)
        self.assertEqual(len(hm[0]), 64)
        self.assertGreater(max(max(row) for row in hm), 0.90)
        self.assertEqual(len(metadata_vector_from_sample(click)), 6)

    def test_extract_targets_portable_wm_surprise_and_closed_loop(self) -> None:
        eval_dict = {
            "success": False,
            "failed_stage": "grasp",
            "executed_stages": ["grasp"],
            "stage_margins": {"grasp": -1.0, "lift": 0.0, "transport": 0.0, "insert": 0.0},
            "pos_error_m": 0.25,
            "objective_score": -1.8,
        }
        tele_dict = {
            "scalars": {"lift_rise_mm": -0.5, "lift_in_hand_slip_mm": 0.0, "final_z_dev_mm": 0.0},
            "stage_peaks": {
                "grasp": {"peak_gripper_normal_N": 0.0, "peak_rack_contact_N": 0.0, "peak_tilt_deg": 0.0},
                "lift": {"peak_gripper_normal_N": 0.0, "peak_barrier_contact_N": 0.0, "max_slip_mm": 0.0},
            },
        }
        tg = extract_stage_targets(eval_dict, tele_dict)
        self.assertEqual(tg["stage_masks"], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(tg["tele_masks"][0], 1.0)
        self.assertEqual(tg["tele_masks"][1], 0.0)

        # High confidence solid grasp expected by WM -> observed 0N air-grasp triggers SURPRISE drift signal
        wm_high = _make_dummy_portable_wm(bias_grasp_logit=2.2, bias_margin=0.7)
        pred_high = wm_high.predict([0.2] * SCENE_FEATURE_DIM, [0.5] * 7)
        surp_drift = compute_world_model_surprise(pred_high, success=False, failed_stage="grasp", telemetry=tele_dict)
        self.assertTrue(surp_drift["drift_suspected_by_wm"])
        self.assertGreater(surp_drift["surprise_score"], 0.5)

        # Low grasp probability predicted by WM -> failure confirms bad suggestion (no drift surprise)
        wm_low = _make_dummy_portable_wm(bias_grasp_logit=-2.0, bias_margin=-0.7)
        pred_low = wm_low.predict([0.2] * SCENE_FEATURE_DIM, [0.95] * 7)
        surp_bad = compute_world_model_surprise(pred_low, success=False, failed_stage="grasp", telemetry=tele_dict)
        self.assertFalse(surp_bad["drift_suspected_by_wm"])
        self.assertTrue(surp_bad["bad_suggestion_confirmed_by_wm"])

        # Closed-loop Residual-GP + WM Imagination episode on surrogate simulator
        spec = default_studio_presets()["nominal_s0"]
        ctx = BENCHMARK_TASKS["standard_transfer"]
        oracle = SimulatedWebARHumanOracle(regime="misleading", seed=3)
        hints, _, _ = oracle.initial_hints(ctx)
        res_ep = run_world_model_guided_episode(
            evaluator=PhysicsSkillSimulator(seed=2),
            ctx=ctx,
            scene_spec=spec,
            oracle=SimulatedWebARHumanOracle(regime="misleading", seed=3),
            initial_hints=hints,
            residual_mm=1.6,
            wm=wm_high,
            arbiter_mode="rule_wm",
            budget=12,
            human_budget=2,
            seed=17,
        )
        self.assertEqual(len(res_ep["trials"]), 12)
        self.assertTrue(res_ep["final_success"])

    def test_calibrated_wm_surprise_numpy_fastpath_and_no_dup_repick(self) -> None:
        # Scalar surrogate (tele_pred['pred_grip_N'] == 0) must not false-trigger drift surprise
        scalar_mem = {
            "net": [
                {"type": "linear", "weight": [[0.02] * (SCENE_FEATURE_DIM + 7) for _ in range(8)], "bias": [0.1] * 8},
                {"type": "layernorm", "weight": [1.0] * 8, "bias": [0.0] * 8},
                {"type": "silu"},
                {"type": "linear", "weight": [[0.1] * 8, [0.05] * 8], "bias": [2.0, 0.4]},
            ]
        }
        wm_scalar = PortableStageWorldModel({"model_type": "scalar_surrogate_ensemble", "members": [scalar_mem, scalar_mem]})
        wm_stage = _make_dummy_portable_wm(bias_grasp_logit=2.2, bias_margin=0.7)
        scene_v = [0.25] * SCENE_FEATURE_DIM
        u_batch = [[0.1 * ((i + j) % 9) + 0.05 for j in range(7)] for i in range(6)]

        for wm_obj in (wm_stage, wm_scalar):
            py_preds = wm_obj._predict_batch_python(scene_v, u_batch)
            fast_preds = wm_obj.predict_batch(scene_v, u_batch)
            self.assertEqual(len(py_preds), len(fast_preds))
            for p_py, p_np in zip(py_preds, fast_preds):
                self.assertAlmostEqual(p_py.joint_pof, p_np.joint_pof, places=6)
                self.assertAlmostEqual(p_py.objective_mean, p_np.objective_mean, places=6)
                self.assertAlmostEqual(p_py.epistemic_std, p_np.epistemic_std, places=6)
                for k in p_py.stage_pof:
                    self.assertAlmostEqual(p_py.stage_pof[k], p_np.stage_pof[k], places=6)

        tele_air = {"scalars": {"lift_rise_mm": 0.0}, "stage_peaks": {"grasp": {"peak_gripper_normal_N": 0.0}}}
        sc_surp = compute_world_model_surprise(
            wm_scalar.predict(scene_v, u_batch[0]),
            success=False,
            failed_stage="grasp",
            telemetry=tele_air,
        )
        self.assertFalse(sc_surp["drift_suspected_by_wm"])

        # Uncertain grasp (epistemic_std >= 0.18) must not trigger drift surprise either
        wm_uncertain = _make_dummy_portable_wm(bias_grasp_logit=2.2, bias_margin=0.7)
        pred_unc = wm_uncertain.predict(scene_v, u_batch[0])
        pred_unc.epistemic_std = 0.22
        unc_surp = compute_world_model_surprise(pred_unc, success=False, failed_stage="grasp", telemetry=tele_air)
        self.assertFalse(unc_surp["drift_suspected_by_wm"])

        # Closed-loop episode must never ask the exact same repick stage twice
        spec = default_studio_presets()["nominal_s0"]
        ctx = BENCHMARK_TASKS["standard_transfer"]
        oracle = SimulatedWebARHumanOracle(regime="misleading", seed=7)
        hints, _, _ = oracle.initial_hints(ctx)
        res_dup = run_world_model_guided_episode(
            evaluator=PhysicsSkillSimulator(seed=7),
            ctx=ctx,
            scene_spec=spec,
            oracle=SimulatedWebARHumanOracle(regime="misleading", seed=7),
            initial_hints=hints,
            residual_mm=1.6,
            wm=wm_scalar,
            arbiter_mode="scalar_wm",
            budget=10,
            human_budget=2,
            seed=5,
        )
        repicks = [t["recovery_op"] for t in res_dup["trials"] if str(t["recovery_op"]).startswith("repick:")]
        self.assertEqual(len(repicks), len(set(repicks)))

        # Hidden drift (low residual_mm=1.6) must trigger exactly 1 realign_fn via WM surprise
        realign_hits: list[int] = []

        def _fake_realign(cur_hints: list, trial_idx: int) -> tuple[list, float]:
            realign_hits.append(trial_idx)
            return cur_hints, 1.0

        from webar_bbo.protocol import BlackBoxEvaluator, SkillEvalResult, StageName

        class _FailGraspUntilRealign(BlackBoxEvaluator):
            def __init__(self) -> None:
                self.inner = PhysicsSkillSimulator(seed=2)
                self.last_telemetry = None

            def evaluate(self, _ctx, _params, is_verification: bool = False) -> SkillEvalResult:
                if not realign_hits:
                    self.last_telemetry = tele_air
                    return SkillEvalResult(
                        params=_params,
                        success=False,
                        failed_stage=StageName.GRASP,
                        dropped=False,
                        collided=False,
                        max_tilt_rad=0.0,
                        pos_error_m=0.25,
                        exec_time_sec=2.0,
                        stage_margins={st: (-1.0 if st == StageName.GRASP else 0.0) for st in StageName},
                        objective_score=-1.8,
                        executed_stages=[StageName.GRASP],
                    )
                self.last_telemetry = {"scalars": {"lift_rise_mm": 120.0}, "stage_peaks": {"grasp": {"peak_gripper_normal_N": 85.0}}}
                return SkillEvalResult(
                    params=_params,
                    success=True,
                    failed_stage=None,
                    dropped=False,
                    collided=False,
                    max_tilt_rad=0.01,
                    pos_error_m=0.002,
                    exec_time_sec=4.0,
                    stage_margins={st: 0.7 for st in StageName},
                    objective_score=0.75,
                    executed_stages=list(StageName),
                    is_verification=is_verification,
                )

        res_hd = run_world_model_guided_episode(
            evaluator=_FailGraspUntilRealign(),
            ctx=ctx,
            scene_spec=spec,
            oracle=SimulatedWebARHumanOracle(regime="misleading", seed=3),
            initial_hints=hints,
            residual_mm=1.6,
            wm=wm_stage,
            arbiter_mode="rule_wm",
            budget=8,
            human_budget=2,
            seed=11,
            realign_fn=_fake_realign,
        )
        self.assertEqual(len(realign_hits), 1)
        self.assertEqual(res_hd["realign_calls"], 1)
        self.assertTrue(res_hd["final_success"])

    def test_studio3d_http_endpoints_and_stage_i_isolation(self) -> None:
        from http.server import ThreadingHTTPServer
        from serve_webar_pilot import make_handler
        from webar_bbo.pilot_log import init_pilot_log_files, read_pilot_trials_csv

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pilot_dir = tmp / "pilot"
            studio_dir = tmp / "studio3d"
            robo_dir = tmp / "robo"
            formal10_dir = tmp / "formal10"
            pilot_dir.mkdir()
            robo_dir.mkdir()
            formal10_dir.mkdir()
            init_pilot_log_files(pilot_dir / "pilot_trials.csv", pilot_dir / "pilot_trials.jsonl")

            handler = make_handler(
                pilot_dir,
                ROOT / "web" / "webar_pilot",
                robocoin_dir=robo_dir,
                formal10_dir=formal10_dir,
                route_a_cam_dir=tmp / "cam",
                studio3d_dir=studio_dir,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/studio_3d.html") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("WebAR 3D Virtual Workspace", resp.read().decode("utf-8"))
                with urllib.request.urlopen(f"{base}/studio_3d.js") as resp:
                    self.assertEqual(resp.status, 200)
                with urllib.request.urlopen(f"{base}/api/studio3d/presets?randomize=1&seed=77") as resp:
                    pdata = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("randomized", pdata["presets"])
                    preset = pdata["presets"]["cluttered_wet_s0"]

                req_scene = urllib.request.Request(
                    f"{base}/api/studio3d/scenes",
                    data=json.dumps(preset).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_scene) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

                ann_payload = {
                    "scene_spec": preset,
                    "u_px": 410.0,
                    "v_px": 290.0,
                    "h_true_mm": 100.0,
                    "h_cylinder_mm": 100.0,
                    "h_planar_mm": 107.2,
                    "h_sys_mm": 100.0,
                }
                req_ann = urllib.request.Request(
                    f"{base}/api/studio3d/annotations",
                    data=json.dumps(ann_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_ann) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

                req_wm = urllib.request.Request(
                    f"{base}/api/studio3d/predict_wm",
                    data=json.dumps({"scene_spec": preset, "params": {"grasp_height": 0.11}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_wm) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "no_checkpoint")

                # Frozen Stage I log must stay completely untouched!
                self.assertEqual(read_pilot_trials_csv(pilot_dir / "pilot_trials.csv"), [])
            finally:
                server.shutdown()
                server.server_close()

    def test_autobio_lab_props_catalog_and_preset_schema(self) -> None:
        from webar_bbo import AUTOBIO_LAB_PROP_CATALOG, LabPropSpec

        autobio_dir = ROOT / "third_party" / "AutoBio" / "autobio"
        for ptype, meta in AUTOBIO_LAB_PROP_CATALOG.items():
            xml_file = autobio_dir / str(meta["rel_xml"])
            self.assertTrue(xml_file.is_file(), f"Missing AutoBio prop XML for {ptype}: {xml_file}")

        presets = default_studio_presets()
        self.assertIn("bio_lab_cluttered_s0", presets)
        bio = presets["bio_lab_cluttered_s0"]
        self.assertGreaterEqual(len(bio.lab_props), 4)
        self.assertIsInstance(bio.lab_props[0], LabPropSpec)
        self.assertEqual(len(bio.feature_vector()), SCENE_FEATURE_DIM)

        reloaded = VirtualSceneSpec.from_dict(bio.to_dict(), check_split_guard=True)
        self.assertEqual(len(reloaded.lab_props), len(bio.lab_props))
        self.assertEqual(reloaded.lab_props[0].prop_type, bio.lab_props[0].prop_type)

        bad_dict = bio.to_dict()
        bad_dict["lab_props"] = [{"prop_type": "invalid_xyz", "pos_m": [0.0, 0.0, 0.8]}]
        with self.assertRaises(SchemaValidationError):
            VirtualSceneSpec.from_dict(bad_dict, check_split_guard=True)

    def test_portable_vision_grounding_npz_inference(self) -> None:
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("NumPy unavailable in minimal Python environment")

        weights = {
            "conv0_w": np.full((24, 4, 3, 3), 0.01, dtype=np.float32),
            "conv0_b": np.zeros((24,), dtype=np.float32),
            "conv1_w": np.full((48, 24, 3, 3), 0.01, dtype=np.float32),
            "conv1_b": np.zeros((48,), dtype=np.float32),
            "conv2_w": np.full((96, 48, 3, 3), 0.01, dtype=np.float32),
            "conv2_b": np.zeros((96,), dtype=np.float32),
            "conv3_w": np.full((128, 96, 3, 3), 0.01, dtype=np.float32),
            "conv3_b": np.zeros((128,), dtype=np.float32),
            "meta_l0_w": np.full((6, 32), 0.02, dtype=np.float32),
            "meta_l0_b": np.zeros((32,), dtype=np.float32),
            "meta_ln_w": np.ones((32,), dtype=np.float32),
            "meta_ln_b": np.zeros((32,), dtype=np.float32),
            "meta_l1_w": np.full((32, 32), 0.02, dtype=np.float32),
            "meta_l1_b": np.zeros((32,), dtype=np.float32),
            "fus_l0_w": np.full((160, 96), 0.01, dtype=np.float32),
            "fus_l0_b": np.zeros((96,), dtype=np.float32),
            "fus_ln_w": np.ones((96,), dtype=np.float32),
            "fus_ln_b": np.zeros((96,), dtype=np.float32),
            "fus_l1_w": np.full((96, 64), 0.02, dtype=np.float32),
            "fus_l1_b": np.zeros((64,), dtype=np.float32),
            "height_w": np.zeros((64, 2), dtype=np.float32),
            "height_b": np.array([0.25, -0.5], dtype=np.float32),
            "drift_w": np.zeros((64, 2), dtype=np.float32),
            "drift_b": np.array([1.2, 0.0], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "vision_test.npz"
            np.savez_compressed(npz_path, **weights)
            model = PortableVisionGroundingModel.from_npz_file(npz_path)
            rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
            out = model.predict(
                rgb,
                {
                    "u_norm": 0.45,
                    "v_norm": 0.55,
                    "pnp_reproj_err_px": 1.6,
                    "cam_elev_deg": 32.0,
                    "cam_fovy_deg": 45.0,
                    "h_sys_mm": 105.0,
                },
            )
            self.assertAlmostEqual(out["h_pred_mm"], 105.0, delta=0.05)
            self.assertGreater(out["sigma_h_mm"], 0.0)
            self.assertGreater(out["p_drift"], 0.70)
