"""Tests for Option 3 Human-Readable Belief View engine, HTTP endpoint, and Studio hooks."""

from __future__ import annotations

import copy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from webar_bbo.belief_view import HEIGHT_RIBBON_MM, belief_color_rgb, compute_belief_view  # noqa: E402
from webar_bbo.protocol import SkillParams, StageName  # noqa: E402
from webar_bbo.virtual_space import VirtualSceneSpec, default_studio_presets  # noqa: E402
from serve_webar_pilot import make_handler  # noqa: E402


def _make_base_spec(**overrides: object) -> VirtualSceneSpec:
    spec = default_studio_presets()["cluttered_wet_s0"]
    raw = copy.deepcopy(spec.to_dict())
    raw.update(overrides)
    return VirtualSceneSpec.from_dict(raw, check_split_guard=False)


def _nominal_params(
    *,
    grasp_height: float = 0.112,
    pre_place_height: float = 0.190,
    grip_width: float = 0.016,
    lift_speed: float = 0.15,
    release_height: float = 0.006,
) -> SkillParams:
    return SkillParams(
        grasp_height=grasp_height,
        approach_offset=0.055,
        grip_width=grip_width,
        lift_speed=lift_speed,
        pre_place_height=pre_place_height,
        insert_speed=0.12,
        release_height=release_height,
    )


class BeliefViewTests(unittest.TestCase):
    def test_pure_stdlib_top_level_import_isolation(self) -> None:
        code = (
            "import sys; "
            "import webar_bbo.belief_view as bv; "
            "import serve_webar_pilot as srv; "
            "bad = [m for m in ('numpy', 'torch', 'mujoco', 'scipy') if m in sys.modules]; "
            "assert not bad, f'Forbidden top-level imports: {bad}'; "
            "assert len(bv.HEIGHT_RIBBON_MM) == 15 and hasattr(srv, 'compute_studio3d_belief_view')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env={"PYTHONPATH": f"{SRC_DIR}:{SCRIPTS_DIR}", "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_belief_color_rgb_ramp(self) -> None:
        low = belief_color_rgb(0.0)
        mid = belief_color_rgb(0.5)
        high = belief_color_rgb(1.0)
        self.assertGreater(low[0], low[1])
        self.assertGreater(high[1], high[0])
        self.assertNotEqual(low, mid)
        for col in (low, mid, high):
            self.assertEqual(len(col), 3)
            self.assertTrue(all(0 <= c <= 255 for c in col))

    def test_eq5_trust_fusion_and_height_ribbon_heuristic(self) -> None:
        spec = _make_base_spec()
        spec.barrier.include_cryo_collar = False
        spec.grounding.drift_offset_mm = 0.0
        spec.grounding.pnp_reproj_err_px = 1.2
        params = _nominal_params()

        full_trust = {st.value: 1.0 for st in StageName}
        low_grasp_trust = {"grasp": 0.2, "lift": 1.0, "transport": 1.0, "insert": 1.0}

        bv_full = compute_belief_view(None, spec, params, wm_stage_trust=full_trust)
        bv_low = compute_belief_view(None, spec, params, wm_stage_trust=low_grasp_trust)

        self.assertEqual(len(bv_full["height_ribbon"]), len(HEIGHT_RIBBON_MM))
        self.assertEqual([pt["h_mm"] for pt in bv_full["height_ribbon"]], list(HEIGHT_RIBBON_MM))

        raw_g = bv_low["counterfactuals"]["current"]["raw_stage_pof"]["grasp"]
        eff_g = bv_low["counterfactuals"]["current"]["eff_stage_pof"]["grasp"]
        self.assertAlmostEqual(eff_g, round(0.2 * raw_g + 0.8 * 0.5, 4), places=4)

        std_full = bv_full["counterfactuals"]["current"]["stage_margin_std"]["grasp"]
        std_low = bv_low["counterfactuals"]["current"]["stage_margin_std"]["grasp"]
        self.assertAlmostEqual(std_low, round(std_full / 0.25, 4), places=4)

    def test_ood_warnings_and_body_only_cap_enforcement(self) -> None:
        spec = _make_base_spec()
        spec.barrier.enabled = True
        spec.barrier.height_m = 0.21
        spec.tube.friction = 0.08
        spec.tube.mass_scale = 8.0
        spec.barrier.include_cryo_collar = True
        params = _nominal_params(grasp_height=0.130)

        bv = compute_belief_view(
            None,
            spec,
            params,
            contact_mode_pref="body_only",
        )
        warns = "\n".join(bv["ood_warnings"])
        self.assertIn("barrier_above_185mm_train_support", warns)
        self.assertIn("friction_below_0.12_train_support", warns)
        self.assertIn("mass_above_6x_train_support", warns)
        self.assertIn("cryo_collar_blocks_pure_body", warns)
        self.assertIn("cap_top_capture_cliff", warns)
        self.assertIn("exceeds_body_only_82mm", warns)
        self.assertEqual(bv["recommended_action"], "REPICK")
        self.assertLessEqual(bv["counterfactuals"]["repick"]["params"]["grasp_height"], 0.082 + 1e-6)

    def test_realign_vs_repick_vs_proceed_arbitration(self) -> None:
        spec_clean = _make_base_spec()
        spec_clean.barrier.include_cryo_collar = False
        spec_clean.barrier.height_m = 0.12
        spec_clean.tube.friction = 0.35
        spec_clean.grounding.drift_offset_mm = 0.0
        spec_clean.grounding.pnp_reproj_err_px = 1.2
        bv_ok = compute_belief_view(
            None,
            spec_clean,
            _nominal_params(grasp_height=0.110, pre_place_height=0.195),
        )
        self.assertEqual(bv_ok["recommended_action"], "PROCEED")

        spec_drift = _make_base_spec()
        spec_drift.barrier.include_cryo_collar = False
        spec_drift.grounding.drift_offset_mm = 26.0
        spec_drift.grounding.pnp_reproj_err_px = 1.4
        bv_drift = compute_belief_view(
            None,
            spec_drift,
            _nominal_params(grasp_height=0.112, pre_place_height=0.195),
            last_surprise={"drift_suspected_by_wm": True},
        )
        self.assertEqual(bv_drift["recommended_action"], "REALIGN")
        self.assertGreater(bv_drift["counterfactuals"]["realign"]["delta_joint_pof"], 0.05)

        spec_false_pnp = _make_base_spec()
        spec_false_pnp.barrier.include_cryo_collar = False
        spec_false_pnp.barrier.enabled = True
        spec_false_pnp.barrier.height_m = 0.15
        spec_false_pnp.grounding.drift_offset_mm = 0.0
        spec_false_pnp.grounding.pnp_reproj_err_px = 4.2
        bv_noisy_pnp = compute_belief_view(
            None,
            spec_false_pnp,
            _nominal_params(grasp_height=0.110, pre_place_height=0.060),
        )
        self.assertEqual(bv_noisy_pnp["recommended_action"], "REPICK")

    def test_with_portable_wm_when_available(self) -> None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy not installed in current interpreter")
        ckpt = ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"
        if not ckpt.is_file():
            self.skipTest(f"Portable WM checkpoint missing at {ckpt}")
        from webar_bbo.world_model import PortableStageWorldModel

        wm = PortableStageWorldModel.from_json_file(ckpt)
        spec = _make_base_spec()
        spec.grounding.drift_offset_mm = 26.0
        bv = compute_belief_view(
            wm,
            spec,
            _nominal_params(grasp_height=0.112, pre_place_height=0.195),
            last_surprise={"drift_suspected_by_wm": True},
        )
        self.assertTrue(bv["model_loaded"])
        self.assertEqual(len(bv["height_ribbon"]), 15)
        self.assertEqual(bv["recommended_action"], "REALIGN")

    def test_http_belief_view_and_isolated_interaction_logging(self) -> None:
        with tempfile.TemporaryDirectory(prefix="belief_http_") as tmpdir:
            tmp = Path(tmpdir)
            pilot_dir = tmp / "pilot"
            pilot_dir.mkdir()
            studio3d_dir = tmp / "studio3d"
            studio3d_dir.mkdir()
            stage_iii_dir = tmp / "stage_iii"
            stage_iii_dir.mkdir()

            handler_cls = make_handler(
                pilot_dir,
                ROOT / "web" / "webar_pilot",
                studio3d_dir=studio3d_dir,
                stage_iii_dir=stage_iii_dir,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                html = urlopen(f"http://127.0.0.1:{port}/studio_3d.html", timeout=5).read().decode("utf-8")
                js = urlopen(f"http://127.0.0.1:{port}/studio_3d.js", timeout=5).read().decode("utf-8")
                for marker in (
                    "beliefPanel",
                    "beliefViewToggle",
                    "contactModeSelect",
                    "applyRealignBtn",
                    "applyRepickBtn",
                ):
                    self.assertIn(marker, html)
                for marker in (
                    "/api/studio3d/belief_view",
                    "applyCounterfactualDecision",
                    "drawBeliefOverlays3D",
                    "0.0|1.5|0",
                ):
                    self.assertIn(marker, js)

                spec = default_studio_presets()["cluttered_wet_s0"].to_dict()
                req_bv = Request(
                    f"http://127.0.0.1:{port}/api/studio3d/belief_view",
                    data=json.dumps(
                        {
                            "scene_spec": spec,
                            "params": _nominal_params().to_dict(),
                            "contact_mode_pref": "body_only",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_bv, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(out["height_ribbon"]), 15)
                self.assertEqual(out["recommended_action"], "REPICK")
                self.assertLessEqual(out["counterfactuals"]["repick"]["params"]["grasp_height"], 0.082 + 1e-6)

                req_log = Request(
                    f"http://127.0.0.1:{port}/api/studio3d/interactions",
                    data=json.dumps(
                        {
                            "participant_id": "test_p1",
                            "event_type": "belief_decision_repick",
                            "elapsed_sec": 1.25,
                            "scene_id": spec["scene_id"],
                            "params": out["counterfactuals"]["repick"]["params"],
                            "compile_result": {"delta_joint_pof": out["counterfactuals"]["repick"]["delta_joint_pof"]},
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req_log, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    logged = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(logged["status"], "ok")
                log_file = stage_iii_dir / "interactive_sessions" / "web_studio_sessions.jsonl"
                self.assertTrue(log_file.is_file())
                lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 1)
                self.assertIn("belief_decision_repick", lines[0])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
