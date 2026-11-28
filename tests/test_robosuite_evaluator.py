"""Tests for robosuite external 7D BBO evaluator, WebAR oracle, and import boundary."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_bbo.protocol import (  # noqa: E402
    SkillEvalResult,
    StageName,
    validate_hint,
    validate_params,
    validate_task_context,
)
from webar_bbo.robosuite_evaluator import (  # noqa: E402
    ROBOSUITE_ROUND_CTX,
    ROBOSUITE_ROUND_REF_PARAMS,
    RobosuiteWebAROracle,
)


class RobosuiteEvaluatorTests(unittest.TestCase):
    def test_pure_stdlib_top_level_import_boundary(self) -> None:
        code = (
            "import sys; "
            "import webar_bbo.robosuite_evaluator as rs; "
            "bad = [m for m in ('numpy', 'scipy', 'mujoco', 'robosuite') if m in sys.modules]; "
            "assert not bad, f'Forbidden top-level imports: {bad}'; "
            "assert rs.ROBOSUITE_ROUND_CTX.task_id == 'robosuite_nut_assembly_round_7d'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            env={"PYTHONPATH": str(SRC_DIR), "PATH": "/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_canonical_context_and_reference_params_valid(self) -> None:
        validate_task_context(ROBOSUITE_ROUND_CTX)
        validate_params(ROBOSUITE_ROUND_REF_PARAMS)
        self.assertEqual(ROBOSUITE_ROUND_CTX.task_id, "robosuite_nut_assembly_round_7d")
        self.assertAlmostEqual(ROBOSUITE_ROUND_REF_PARAMS.grasp_height, 0.028, places=5)
        self.assertAlmostEqual(ROBOSUITE_ROUND_REF_PARAMS.grip_width, 0.018, places=5)

    def test_oracle_noisy_misleading_hints_and_queries(self) -> None:
        noisy_oracle = RobosuiteWebAROracle(regime="noisy", seed=17)
        noisy_hints, clicks, sec = noisy_oracle.initial_hints(ROBOSUITE_ROUND_CTX)
        self.assertEqual(clicks, 4)
        self.assertAlmostEqual(sec, 8.5, places=3)
        self.assertEqual(len(noisy_hints), 3)
        for h in noisy_hints:
            validate_hint(h)
            self.assertEqual(h.hard_bounds, {})

        mis_oracle = RobosuiteWebAROracle(regime="misleading", seed=17)
        mis_hints, _, _ = mis_oracle.initial_hints(ROBOSUITE_ROUND_CTX)
        self.assertEqual(len(mis_hints), 3)
        grasp_hint = mis_hints[0]
        self.assertEqual(grasp_hint.target_stage, StageName.GRASP)
        self.assertIn("grasp_height", grasp_hint.hard_bounds)
        self.assertGreater(grasp_hint.prior_center["grasp_height"], 0.070)
        self.assertGreater(grasp_hint.prior_center["grip_width"], 0.036)
        for h in mis_hints:
            validate_hint(h)

        dummy_fail = SkillEvalResult(
            params=ROBOSUITE_ROUND_REF_PARAMS,
            success=False,
            failed_stage=StageName.GRASP,
            dropped=True,
            collided=False,
            max_tilt_rad=0.05,
            pos_error_m=0.05,
            exec_time_sec=2.0,
            stage_margins={st: -0.2 for st in StageName},
            objective_score=-1.2,
        )
        q_stage, q_clicks, q_sec = mis_oracle.answer_query(ROBOSUITE_ROUND_CTX, StageName.GRASP, dummy_fail)
        validate_hint(q_stage)
        self.assertEqual(q_stage.target_stage, StageName.GRASP)
        self.assertLess(q_stage.prior_center["grasp_height"], 0.050)
        self.assertEqual(q_clicks, 2)
        self.assertEqual(q_sec, 4.0)

        q_global, g_clicks, g_sec = mis_oracle.answer_query(ROBOSUITE_ROUND_CTX, None, dummy_fail)
        validate_hint(q_global)
        self.assertIsNone(q_global.target_stage)
        self.assertEqual(g_clicks, 3)
        self.assertEqual(g_sec, 7.5)

    def test_external_robosuite_summary_artifact_when_present(self) -> None:
        summary_path = ROOT / "experiments" / "external_robosuite" / "robosuite_bbo_summary.json"
        if not summary_path.is_file():
            self.skipTest(f"External robosuite benchmark summary not generated yet: {summary_path}")
        doc = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["task_id"], "robosuite_nut_assembly_round_7d")
        self.assertEqual(doc["budget"], 12)
        self.assertEqual(doc["human_budget"], 2)
        self.assertEqual(doc["runtime_error_count"], 0)
        self.assertEqual(len(doc["rows"]), 12)
        self.assertEqual(doc["total_rollouts"], 1440)


if __name__ == "__main__":
    unittest.main()
