"""Unit and integration tests for Stage III Apple-aligned SemLang, Spoken Verification, and Impact Agent."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

from webar_bbo.protocol import (
    BlackBoxEvaluator,
    PARAM_BOUNDS,
    PARAM_NAMES,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
)
from webar_bbo.stage_iii_agent import (
    ImpactWorldModelAgent,
    NaiveSpokenParser,
    RegexKeywordCompiler,
    SemLangCompiler,
    SpokenConflictVerifier,
    compute_wm_mismatch_report,
    default_weak_click_hints,
    evaluate_hypothesis_impact,
    run_stage_iii_agentic_episode,
)
from webar_bbo.virtual_space import BarrierSpec, TubeGeometrySpec, VirtualSceneSpec
from webar_bbo.world_model import WorldModelPrediction


_TEST_CTX = TaskContext(
    task_id="test_stage_iii",
    tube_diameter_m=0.028,
    tube_height_m=0.11965,
    tube_mass_kg=0.202,
    com_height_m=0.060,
    surface_friction=0.10,
    rack_height_m=0.092,
    slot_clearance_mm=1.5,
    obstacle_height_m=0.192,
    obstacle_lateral_gap_m=0.015,
)


def _mock_openai_json_transport(response_obj: dict[str, Any]):
    def _transport(_url: str, _body: dict[str, Any], _hdrs: dict[str, str], _timeout: float) -> dict[str, Any]:
        return {
            "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(response_obj)},
                }
            ],
        }

    return _transport


class _SyntheticBarrierEvaluator(BlackBoxEvaluator):
    """Synthetic contact physics requiring pre_place_height >= 0.195 and un-drifted grasp."""

    def __init__(self, *, drifted: bool = False) -> None:
        self.drifted = drifted
        self.last_telemetry: dict[str, Any] | None = None

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        del ctx
        if self.drifted:
            self.last_telemetry = {
                "scalars": {"lift_rise_mm": 0.0, "lift_in_hand_slip_mm": 0.0},
                "stage_peaks": {
                    "grasp": {"peak_gripper_normal_N": 0.5, "peak_barrier_contact_N": 0.0},
                    "lift": {"peak_gripper_normal_N": 0.0, "peak_barrier_contact_N": 0.0},
                    "transport": {"peak_barrier_contact_N": 0.0},
                },
            }
            return SkillEvalResult(
                params=params,
                success=False,
                failed_stage=StageName.GRASP,
                dropped=True,
                collided=False,
                max_tilt_rad=0.0,
                pos_error_m=0.05,
                exec_time_sec=0.5,
                stage_margins={StageName.GRASP: -0.9, StageName.LIFT: 0.0, StageName.TRANSPORT: 0.0, StageName.INSERT: 0.0},
                objective_score=-1.8,
                is_verification=is_verification,
            )

        if params.pre_place_height < 0.195:
            self.last_telemetry = {
                "scalars": {"lift_rise_mm": 90.0, "lift_in_hand_slip_mm": 1.2},
                "stage_peaks": {
                    "grasp": {"peak_gripper_normal_N": 95.0, "peak_barrier_contact_N": 0.0},
                    "lift": {"peak_gripper_normal_N": 95.0, "peak_barrier_contact_N": 0.0},
                    "transport": {"peak_barrier_contact_N": 34.0},
                },
            }
            return SkillEvalResult(
                params=params,
                success=False,
                failed_stage=StageName.TRANSPORT,
                dropped=False,
                collided=True,
                max_tilt_rad=0.25,
                pos_error_m=0.04,
                exec_time_sec=1.0,
                stage_margins={StageName.GRASP: 0.8, StageName.LIFT: 0.7, StageName.TRANSPORT: -0.8, StageName.INSERT: 0.0},
                objective_score=-0.7,
                is_verification=is_verification,
            )

        self.last_telemetry = {
            "scalars": {"lift_rise_mm": 110.0, "lift_in_hand_slip_mm": 0.8},
            "stage_peaks": {
                "grasp": {"peak_gripper_normal_N": 98.0, "peak_barrier_contact_N": 0.0},
                "lift": {"peak_gripper_normal_N": 98.0, "peak_barrier_contact_N": 0.0},
                "transport": {"peak_barrier_contact_N": 0.0},
            },
        }
        return SkillEvalResult(
            params=params,
            success=True,
            failed_stage=None,
            dropped=False,
            collided=False,
            max_tilt_rad=0.02,
            pos_error_m=0.001,
            exec_time_sec=2.0,
            stage_margins={StageName.GRASP: 0.85, StageName.LIFT: 0.8, StageName.TRANSPORT: 0.75, StageName.INSERT: 0.8},
            objective_score=0.62,
            is_verification=is_verification,
        )


class TestStageIIIAgentic(unittest.TestCase):
    def test_pure_stdlib_import_boundary(self) -> None:
        import subprocess

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, webar_bbo.stage_iii_agent, webar_bbo.autobio_evaluator; "
                "assert not ({'numpy', 'torch', 'mujoco'} & set(sys.modules))",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)

    def test_grasp_zone_and_pad_contact_mode_classification(self) -> None:
        from webar_bbo.autobio_evaluator import (
            classify_grasp_contact_mode,
            classify_grasp_height_zone,
        )

        self.assertEqual(classify_grasp_height_zone(0.085), "body_zone")
        self.assertEqual(classify_grasp_height_zone(0.10724), "body_zone")
        self.assertEqual(classify_grasp_height_zone(0.10725), "cap_zone")
        self.assertEqual(classify_grasp_height_zone(0.11465), "cap_zone")
        self.assertEqual(classify_grasp_height_zone(0.11965), "cap_zone")
        self.assertEqual(classify_grasp_height_zone(0.11966), "cap_top_envelope")

        self.assertEqual(
            classify_grasp_contact_mode(120, 0, pad_body_peak_N=12.4, pad_cap_peak_N=0.0),
            "body",
        )
        self.assertEqual(
            classify_grasp_contact_mode(0, 85, pad_body_peak_N=0.0, pad_cap_peak_N=9.1),
            "cap",
        )
        self.assertEqual(
            classify_grasp_contact_mode(40, 25, pad_body_peak_N=11.0, pad_cap_peak_N=4.5),
            "mixed",
        )
        self.assertEqual(
            classify_grasp_contact_mode(5, 0, pad_body_peak_N=0.2, pad_cap_peak_N=0.0),
            "none",
        )
        self.assertEqual(
            classify_grasp_contact_mode(50, 12, pad_body_peak_N=14.0, pad_cap_peak_N=0.3),
            "body",
        )

    def test_regex_negation_trap_vs_semlang_compiler(self) -> None:
        utterance = "Tall 19 cm shield today: do not skim low, do not grip loosely, and don't pull fast."
        rx_hints, rx_trust, _ = RegexKeywordCompiler().compile(utterance, click_grasp_height_m=0.112)
        low_bounds = [h.hard_bounds.get("pre_place_height") for h in rx_hints if "pre_place_height" in h.hard_bounds]
        self.assertEqual(low_bounds, [(0.085, 0.155)])
        self.assertEqual(rx_trust[StageName.TRANSPORT], 1.0)

        mock_resp = {
            "interpreted_conditions": "tall 19cm divider + tight grip + slow lift",
            "stage_hints": [
                {
                    "target_stage": "transport",
                    "prior_center_updates": [{"param": "pre_place_height", "value": 0.208}],
                    "hard_bounds": [{"param": "pre_place_height", "low": 0.195, "high": 0.220}],
                    "confidence": 0.90,
                    "transfer_scope": "clearance_dependent",
                },
                {
                    "target_stage": "lift",
                    "prior_center_updates": [{"param": "lift_speed", "value": 0.08}],
                    "hard_bounds": [{"param": "lift_speed", "low": 0.05, "high": 0.14}],
                    "confidence": 0.88,
                    "transfer_scope": "task_specific",
                },
            ],
            "wm_stage_trust": {"grasp": 0.9, "lift": 0.2, "transport": 0.15, "insert": 0.9},
            "rationale": "Negations interpreted physically; discount stale WM on transport and lift.",
        }
        comp = SemLangCompiler(transport=_mock_openai_json_transport(mock_resp))
        sem_hints, sem_trust, _ = comp.compile(utterance, click_grasp_height_m=0.112)
        self.assertEqual(sem_trust[StageName.TRANSPORT], 0.15)
        self.assertTrue(any(h.hard_bounds.get("pre_place_height") == (0.195, 0.220) for h in sem_hints))
        self.assertTrue(any("grasp_height" in h.hard_bounds for h in sem_hints))

    def test_spoken_conflict_verifier_override_false_alarm_and_missed_drift(self) -> None:
        ev = _SyntheticBarrierEvaluator(drifted=False)
        spec = VirtualSceneSpec(
            scene_id="test_2c",
            split="ood_test",
            env_seed=2,
            variant="cluttered_wet",
            barrier=BarrierSpec(enabled=True, height_m=0.164),
            tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
        )
        fake_reply = _mock_openai_json_transport(
            {
                "human_consistency": "CONFLICT_FALSE_DRIFT_ALARM",
                "action": "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
                "target_stage": "transport",
                "bound_adjustments": [
                    {"param": "pre_place_height", "low": 0.196, "high": 0.220},
                    {"param": "grasp_height", "low": 0.098, "high": 0.125},
                ],
                "wm_stage_trust_updates": [{"stage": "transport", "trust": 0.15}],
                "rationale": "50Hz grip force 95N proves aligned grasp; skip REALIGN and clear divider.",
            }
        )
        requests = []

        def capture_transport(url, body, headers, timeout):
            requests.append(body)
            return fake_reply(url, body, headers, timeout)

        verifier = SpokenConflictVerifier(transport=capture_transport)
        out = run_stage_iii_agentic_episode(
            evaluator=ev,
            ctx=_TEST_CTX,
            scene_spec=spec,
            initial_hints=default_weak_click_hints(0.110),
            residual_mm=None,
            pnp_reproj_err_px=4.2,
            wm=None,
            mode="qwen_verified_wm",
            spoken_verifier=verifier,
            spoken_feedback_fn=lambda _b, _q, _r: "The overlay looks wrong. Please recalibrate.",
            budget=6,
            human_budget=2,
            seed=0,
        )
        state = json.loads(requests[0]["messages"][1]["content"])
        self.assertEqual(state["pnp_reproj_err_px"], 4.2)
        self.assertIsNone(state["grounding_residual_mm"])
        self.assertTrue(all(trial["residual_mm"] is None for trial in out["trials"]))
        self.assertTrue(out["final_success"])
        self.assertEqual(out["realign_calls"], 0)
        self.assertEqual(out["override_calls"], 1)
        self.assertEqual(out["wm_stage_trust"]["transport"], 0.15)

        ev_drift = _SyntheticBarrierEvaluator(drifted=True)
        verifier_drift = SpokenConflictVerifier(
            transport=_mock_openai_json_transport(
                {
                    "human_consistency": "CONFLICT_DRIFT_MISSED",
                    "action": "REALIGN",
                    "target_stage": "none",
                    "bound_adjustments": [],
                    "wm_stage_trust_updates": [],
                    "rationale": "50Hz shows 0.5N air-grasp despite low residual.",
                }
            )
        )

        def _fix_drift(hints, _t):
            ev_drift.drifted = False
            return hints, 1.0

        out_drift = run_stage_iii_agentic_episode(
            evaluator=ev_drift,
            ctx=_TEST_CTX,
            scene_spec=spec,
            initial_hints=default_weak_click_hints(0.110),
            residual_mm=1.6,
            wm=None,
            mode="qwen_verified_wm",
            spoken_verifier=verifier_drift,
            spoken_feedback_fn=lambda _b, _q, _r: "No need to recalibrate, fingers touched fine.",
            realign_fn=_fix_drift,
            budget=6,
            human_budget=2,
            seed=1,
        )
        self.assertEqual(out_drift["realign_calls"], 1)
        self.assertFalse(ev_drift.drifted)

        with self.assertRaises(AssertionError):
            verifier.verify_and_act({"is_drifted": True})

    def test_wm_mismatch_report_and_impact_rescue_h0(self) -> None:
        pred = WorldModelPrediction(
            stage_margin_mean={"grasp": 0.8, "lift": 0.7, "transport": 0.75, "insert": 0.4},
            stage_margin_std={"grasp": 0.1, "lift": 0.1, "transport": 0.1, "insert": 0.15},
            stage_pof={"grasp": 0.9, "lift": 0.9, "transport": 0.92, "insert": 0.7},
            joint_pof=0.52,
            epistemic_std=0.11,
            objective_mean=0.5,
            objective_std=0.1,
            tele_pred={"pred_grip_N": 95.0, "pred_barrier_N": 0.0, "pred_lift_slip_mm": 1.0},
        )
        ev = _SyntheticBarrierEvaluator(drifted=False)
        res = ev.evaluate(_TEST_CTX, SkillParams(0.110, 0.055, 0.015, 0.10, 0.172, 0.10, 0.006))
        mm = compute_wm_mismatch_report(pred, params=res.params, res=res, telemetry=ev.last_telemetry)
        self.assertIn("transport", mm["mismatched_stages"])
        self.assertTrue(any(c.startswith("WM_MISMATCH_TRANSPORT") for c in mm["cues"]))

        mock_impact = ImpactWorldModelAgent(
            transport=_mock_openai_json_transport(
                {
                    "mismatched_stages": ["transport"],
                    "physical_diagnosis": "Unexpected tall barrier hit in transport",
                    "hypotheses": [
                        {
                            "name": "high_clearance_arc",
                            "rationale": "Raise pre_place_height above barrier",
                            "bound_adjustments": [
                                {"param": "pre_place_height", "low": 0.198, "high": 0.220},
                                {"param": "grasp_height", "low": 0.100, "high": 0.120},
                            ],
                            "anchor_mode": "farthest_from_failure",
                        }
                    ],
                }
            )
        )
        spec = VirtualSceneSpec(scene_id="test_3", split="ood_test", env_seed=4, variant="cluttered_wet")
        class FixedWorldModel:
            def predict(self, scene, candidate):
                return pred

            def predict_batch(self, scene, candidates):
                return [pred] * len(candidates)

        def check_rebased_preview(hypotheses, **kwargs):
            gp = kwargs["stage_res_gps"][StageName.TRANSPORT]
            candidate = kwargs["failed_points_u"][0]
            self.assertAlmostEqual(kwargs["wm_stage_trust"][StageName.TRANSPORT], 0.15)
            # Both failed trials observe a -0.8 margin and a 0.75 model mean.
            self.assertAlmostEqual(gp.predict(candidate)[0], -0.8 - 0.15 * 0.75)
            return evaluate_hypothesis_impact(hypotheses, **kwargs)

        with patch("webar_bbo.stage_iii_agent.evaluate_hypothesis_impact", side_effect=check_rebased_preview):
            out = run_stage_iii_agentic_episode(
                evaluator=ev,
                ctx=_TEST_CTX,
                scene_spec=spec,
                initial_hints=default_weak_click_hints(0.110),
                residual_mm=1.6,
                wm=FixedWorldModel(),
                mode="qwen_impact_wm",
                impact_agent=mock_impact,
                budget=6,
                human_budget=0,
                seed=0,
            )
        self.assertTrue(out["final_success"])
        self.assertEqual(out["human_queries_used"], 0)
        self.assertGreaterEqual(out["impact_refines"], 1)
        self.assertEqual(out["wm_stage_trust"]["transport"], 0.15)

    def test_studio3d_semlang_and_interaction_log_endpoints(self) -> None:
        from http.server import ThreadingHTTPServer

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from serve_webar_pilot import compile_studio3d_semlang, make_handler
        from webar_bbo.pilot_log import init_pilot_log_files, read_pilot_trials_csv

        root = Path(__file__).resolve().parents[1]
        utterance = "Do not skim low over the 19cm divider, and don't grip loosely on this icy tube."

        # Direct unit test of compile_studio3d_semlang with Qwen mock transport
        qwen_compile = compile_studio3d_semlang(
            {"utterance": utterance, "click_grasp_height_m": 0.112, "backend": "qwen"},
            studio3d_dir=root / "experiments" / "stage_ii_virtual_space",
            transport=_mock_openai_json_transport(
                {
                    "interpreted_conditions": "19cm wall + tight grip on icy tube",
                    "stage_hints": [
                        {
                            "target_stage": "transport",
                            "prior_center_updates": [{"param": "pre_place_height", "value": 0.208}],
                            "hard_bounds": [{"param": "pre_place_height", "low": 0.195, "high": 0.220}],
                            "confidence": 0.92,
                            "transfer_scope": "clearance_dependent",
                        }
                    ],
                    "wm_stage_trust": {"grasp": 0.85, "lift": 0.25, "transport": 0.18, "insert": 0.95},
                    "rationale": "Negated low clearance compiled cleanly.",
                }
            ),
        )
        self.assertEqual(qwen_compile["status"], "ok")
        self.assertEqual(qwen_compile["wm_stage_trust"]["transport"], 0.18)
        self.assertEqual(qwen_compile["hard_bounds"]["pre_place_height"], [0.195, 0.22])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pilot_dir = tmp / "pilot"
            studio_dir = tmp / "studio3d"
            stage_iii_dir = tmp / "stage_iii"
            robo_dir = tmp / "robo"
            formal10_dir = tmp / "formal10"
            for d in (pilot_dir, studio_dir, robo_dir, formal10_dir):
                d.mkdir(parents=True, exist_ok=True)
            init_pilot_log_files(pilot_dir / "pilot_trials.csv", pilot_dir / "pilot_trials.jsonl")

            handler = make_handler(
                pilot_dir,
                root / "web" / "webar_pilot",
                robocoin_dir=robo_dir,
                formal10_dir=formal10_dir,
                route_a_cam_dir=tmp / "cam",
                studio3d_dir=studio_dir,
                stage_iii_dir=stage_iii_dir,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/studio_3d.html") as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("compileSemlangBtn", html)
                    self.assertIn("logInteractionBtn", html)
                with urllib.request.urlopen(f"{base}/studio_3d.js") as resp:
                    self.assertIn("/api/studio3d/semlang_compile", resp.read().decode("utf-8"))

                with urllib.request.urlopen(f"{base}/api/studio3d/presets") as resp:
                    preset = json.loads(resp.read().decode("utf-8"))["presets"]["cluttered_wet_s0"]

                req_comp = urllib.request.Request(
                    f"{base}/api/studio3d/semlang_compile",
                    data=json.dumps(
                        {
                            "utterance": utterance,
                            "click_grasp_height_m": 0.112,
                            "backend": "regex",
                            "scene_spec": preset,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_comp) as resp:
                    comp_out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(comp_out["status"], "ok")
                    self.assertEqual(comp_out["backend"], "regex")

                req_int = urllib.request.Request(
                    f"{base}/api/studio3d/interactions",
                    data=json.dumps(
                        {
                            "participant_id": "test_subj_01",
                            "event_type": "user_study_semlang",
                            "elapsed_sec": 4.25,
                            "scene_id": preset["scene_id"],
                            "utterance": utterance,
                            "compile_result": qwen_compile,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_int) as resp:
                    int_out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(int_out["status"], "ok")
                    self.assertEqual(int_out["record"]["participant_id"], "test_subj_01")

                with urllib.request.urlopen(f"{base}/api/studio3d/interactions") as resp:
                    rows_out = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(rows_out["count"], 2)
                    self.assertEqual(rows_out["interactions"][0]["event_type"], "web_semlang_compile")

                self.assertEqual(read_pilot_trials_csv(pilot_dir / "pilot_trials.csv"), [])
                self.assertFalse((studio_dir / "interactive_sessions").exists())
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
