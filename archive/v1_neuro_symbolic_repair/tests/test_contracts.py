"""Unit tests for schemas, protocol serialization, validation invariants, contracts, and Springer LaTeX scaffold."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_ns.contracts import (  # noqa: E402
    BASELINE_CAPABILITY_MATRIX,
    CostBreakdown,
    EvaluationRecord,
    MechanismDiagnostics,
    MethodId,
    QualityOutcome,
    RepairTier,
)
from webar_ns.protocol import (  # noqa: E402
    EventType,
    ReplayScenario,
    SchemaValidationError,
    SpatialInstructionRecord,
    TaskProgram,
    validate_instruction,
    validate_program,
    validate_replay_scenario,
    validate_world_state,
)


class TestSchemasAndProtocol(unittest.TestCase):
    def test_json_schemas_valid_draft_2020_12(self) -> None:
        expected_defs = {
            "instruction_and_binding.schema.json": [
                "BindingType",
                "SelectionPolicy",
                "BindingTime",
                "ScopeLevel",
                "ScopeSpec",
                "SelectorSpec",
                "ZoneGeometry",
                "SpatialInstructionRecord",
                "InstructionSet",
            ],
            "task_program.schema.json": [
                "SkillName",
                "PredicateName",
                "StateSource",
                "VerificationStatus",
                "PredicateExpr",
                "IntentDep",
                "BindingDep",
                "GeometryDep",
                "StateDep",
                "DependencyTuple",
                "VerificationEvidence",
                "ExecutionStatus",
                "SkillStepFragment",
                "ConditionalBranchFragment",
                "BatchLoopFragment",
                "ProgramFragment",
                "RoleBinding",
                "UserConstraint",
                "TaskProgram",
            ],
            "replay_event.schema.json": [
                "Pose3D",
                "AABB3D",
                "StateSource",
                "CapState",
                "SlotState",
                "RackState",
                "TubeRealState",
                "TubeSimState",
                "ObstacleState",
                "RealSceneSnapshot",
                "VirtualExecutionState",
                "DualWorldState",
                "EventType",
                "ReplayEvent",
                "ReplayScenario",
                "CostBreakdown",
                "QualityOutcome",
                "MechanismDiagnostics",
                "EvaluationRecord",
            ],
        }
        schemas_dir = ROOT / "schemas"
        for filename, defs in expected_defs.items():
            raw = json.loads((schemas_dir / filename).read_text(encoding="utf-8"))
            self.assertEqual(
                raw["$schema"], "https://json-schema.org/draft/2020-12/schema"
            )
            self.assertIn("$defs", raw)
            for def_name in defs:
                self.assertIn(def_name, raw["$defs"], f"Missing {def_name} in {filename}")

    def test_example_task_program_valid_and_roundtrips(self) -> None:
        raw = json.loads(
            (ROOT / "examples" / "task_decap_batch.json").read_text(encoding="utf-8")
        )
        prog = TaskProgram.from_dict(raw)
        validate_program(prog)
        serialized = prog.to_dict()
        self.assertEqual(serialized, raw)
        prog2 = TaskProgram.from_dict(serialized)
        validate_program(prog2)
        self.assertEqual(prog2.to_dict(), raw)

    def test_example_replay_scenario_valid_and_roundtrips(self) -> None:
        raw = json.loads(
            (ROOT / "examples" / "replay_scenario_sample.json").read_text(
                encoding="utf-8"
            )
        )
        scenario = ReplayScenario.from_dict(raw)
        validate_replay_scenario(scenario)
        serialized = scenario.to_dict()
        self.assertEqual(serialized, raw)
        scenario2 = ReplayScenario.from_dict(serialized)
        validate_replay_scenario(scenario2)
        self.assertEqual(scenario2.to_dict(), raw)
        self.assertEqual(len(scenario.events), 7)
        self.assertEqual(scenario.events[-1].event_id, "ev_07_explicit_conflict")

    def test_negative_instruction_validation(self) -> None:
        scen_raw = json.loads(
            (ROOT / "examples" / "replay_scenario_sample.json").read_text(
                encoding="utf-8"
            )
        )
        dyn_raw = copy.deepcopy(scen_raw["initial_instructions"][2])

        # Missing selector on dynamic_selector
        bad_no_sel = copy.deepcopy(dyn_raw)
        bad_no_sel["selector"] = None
        with self.assertRaises(SchemaValidationError):
            validate_instruction(SpatialInstructionRecord.from_dict(bad_no_sel))

        # selection_policy == "none" on dynamic_selector
        bad_none_policy = copy.deepcopy(dyn_raw)
        bad_none_policy["selector"]["selection_policy"] = "none"
        with self.assertRaises(SchemaValidationError):
            validate_instruction(SpatialInstructionRecord.from_dict(bad_none_policy))

        # satisficing selector with allow_substitution=False must raise
        sat_raw = copy.deepcopy(scen_raw["initial_instructions"][3])
        sat_raw["allow_substitution"] = False
        with self.assertRaises(SchemaValidationError):
            validate_instruction(SpatialInstructionRecord.from_dict(sat_raw))

        # strict_target slot_role with allow_substitution=True must raise
        slot_raw = copy.deepcopy(scen_raw["initial_instructions"][1])
        slot_raw["allow_substitution"] = True
        with self.assertRaises(SchemaValidationError):
            validate_instruction(SpatialInstructionRecord.from_dict(slot_raw))

        # single_item scope missing target_ref
        bad_scope = copy.deepcopy(scen_raw["initial_instructions"][5])
        bad_scope["scope"]["target_ref"] = None
        with self.assertRaises(SchemaValidationError):
            validate_instruction(SpatialInstructionRecord.from_dict(bad_scope))

    def test_negative_program_validation(self) -> None:
        prog_raw = json.loads(
            (ROOT / "examples" / "task_decap_batch.json").read_text(encoding="utf-8")
        )

        # Unknown skill_name
        bad_skill = copy.deepcopy(prog_raw)
        bad_skill["fragments"][0]["body"][0]["skill_name"] = "teleport_magic"
        with self.assertRaises(SchemaValidationError):
            TaskProgram.from_dict(bad_skill)

        # Duplicate fragment_id across nested branches
        bad_dup = copy.deepcopy(prog_raw)
        bad_dup["fragments"][0]["body"][1]["fragment_id"] = "frag_approach_src"
        with self.assertRaises(SchemaValidationError):
            validate_program(TaskProgram.from_dict(bad_dup))

        # Inconsistent verification_evidence: status="verified" with passed=False
        bad_ev = copy.deepcopy(prog_raw)
        bad_ev["fragments"][0]["verification_evidence"]["passed"] = False
        with self.assertRaises(SchemaValidationError):
            validate_program(TaskProgram.from_dict(bad_ev))

        # Empty validator_config_hash
        bad_hash = copy.deepcopy(prog_raw)
        bad_hash["fragments"][0]["verification_evidence"]["validator_config_hash"] = " "
        with self.assertRaises(SchemaValidationError):
            validate_program(TaskProgram.from_dict(bad_hash))

        # custom_unverified predicate with footprint_complete=True violates conservative fallback
        bad_unverified = copy.deepcopy(prog_raw)
        bad_unverified["fragments"][0]["body"][0]["preconditions"].append(
            {"predicate": "custom_unverified", "args": {"note": "opaque"}, "negated": False}
        )
        bad_unverified["fragments"][0]["body"][0]["dependencies"]["footprint_complete"] = True
        with self.assertRaises(SchemaValidationError):
            validate_program(TaskProgram.from_dict(bad_unverified))

        # Setting footprint_complete=False satisfies conservative fallback invariant
        bad_unverified["fragments"][0]["body"][0]["dependencies"]["footprint_complete"] = False
        validate_program(TaskProgram.from_dict(bad_unverified))

        # Invalid AABB bounds in d_geometry
        bad_aabb = copy.deepcopy(prog_raw)
        bad_aabb["fragments"][0]["body"][0]["dependencies"]["d_geometry"][0][
            "swept_corridor_aabb"
        ]["aabb_min"] = [1.0, 0.0, 0.0]
        with self.assertRaises(SchemaValidationError):
            validate_program(TaskProgram.from_dict(bad_aabb))

    def test_negative_world_state_validation(self) -> None:
        scen_raw = json.loads(
            (ROOT / "examples" / "replay_scenario_sample.json").read_text(
                encoding="utf-8"
            )
        )
        # Zero-norm quaternion
        bad_quat = copy.deepcopy(scen_raw)
        bad_quat["initial_world"]["camera_pose_world"]["quat_xyzw"] = [0.0, 0.0, 0.0, 0.0]
        scen_obj = ReplayScenario.from_dict(bad_quat)
        with self.assertRaises(SchemaValidationError):
            validate_world_state(scen_obj.initial_world)

        # Wrong position vector length
        bad_pos = copy.deepcopy(scen_raw)
        bad_pos["initial_world"]["camera_pose_world"]["position"] = [0.0, 0.0]
        scen_obj2 = ReplayScenario.from_dict(bad_pos)
        with self.assertRaises(SchemaValidationError):
            validate_world_state(scen_obj2.initial_world)

        # Invalid CapState enum
        bad_cap = copy.deepcopy(scen_raw)
        bad_cap["initial_world"]["sim_state"]["tubes"]["T1"]["cap_state"] = "melted"
        with self.assertRaises(SchemaValidationError):
            ReplayScenario.from_dict(bad_cap)

        # Invalid StateSource enum
        bad_src = copy.deepcopy(scen_raw)
        bad_src["initial_world"]["real_snapshot"]["tubes"]["T1"]["state_source"] = "hallucinated"
        with self.assertRaises(SchemaValidationError):
            ReplayScenario.from_dict(bad_src)


class TestBaselineContracts(unittest.TestCase):
    def test_capability_matrix_and_b4_separation(self) -> None:
        self.assertEqual(set(BASELINE_CAPABILITY_MATRIX.keys()), set(MethodId))

        b1 = BASELINE_CAPABILITY_MATRIX[MethodId.B1_PARAM_BT]
        self.assertFalse(b1.uses_llm)
        self.assertFalse(b1.supports_local_repair)
        self.assertFalse(b1.lazy_frontier_verification)

        b4 = BASELINE_CAPABILITY_MATRIX[MethodId.B4_INCREMENTAL_CAUSAL_REPAIR]
        full = BASELINE_CAPABILITY_MATRIX[MethodId.FULL_DEPENDENCY_AWARE_NS]

        # Fair perception input shared by B4 and Full
        self.assertTrue(b4.supports_local_repair)
        self.assertTrue(b4.tracks_negative_corridor_footprints)
        self.assertTrue(full.tracks_negative_corridor_footprints)

        # Strict architectural separation between B4 and Full Method
        self.assertFalse(b4.uses_four_tuple_deps)
        self.assertFalse(b4.respects_selection_policy)
        self.assertFalse(b4.isolates_instruction_scope)
        self.assertFalse(b4.uses_frame_relative_geometry)
        self.assertFalse(b4.lazy_frontier_verification)

        self.assertTrue(full.uses_four_tuple_deps)
        self.assertTrue(full.respects_selection_policy)
        self.assertTrue(full.isolates_instruction_scope)
        self.assertTrue(full.uses_frame_relative_geometry)
        self.assertTrue(full.lazy_frontier_verification)

    def test_cost_accumulation_and_evaluation_record(self) -> None:
        c1 = CostBreakdown(
            model_input_tokens=120,
            model_output_tokens=45,
            llm_calls=1,
            dependency_eval_ms=2.5,
        )
        c2 = CostBreakdown(
            model_input_tokens=80,
            model_output_tokens=30,
            llm_calls=1,
            human_clicks=2,
            symbolic_check_ms=1.5,
        )
        total = c1.add(c2)
        self.assertEqual(total.total_tokens, 275)
        self.assertEqual(total.llm_calls, 2)
        self.assertEqual(total.human_clicks, 2)
        self.assertAlmostEqual(total.dependency_eval_ms, 2.5)
        self.assertAlmostEqual(total.symbolic_check_ms, 1.5)

        diag = MechanismDiagnostics(
            dirty_fragment_ratio=0.25,
            reverified_count=2,
            reused_without_recheck_count=5,
            local_patch_fragment_count=0,
            event_to_recovery_ms=3.2,
            candidate_rejected_count=0,
        )
        rec = EvaluationRecord(
            scenario_id="scen_s6_composite_001",
            method_id=MethodId.FULL_DEPENDENCY_AWARE_NS,
            event_index=3,
            event_type=EventType.TUBE_SWAP,
            tier_used=RepairTier.TIER2_SYMBOLIC_REBIND,
            quality=QualityOutcome(
                task_completed=True,
                wrong_object_or_target=False,
                constraint_violated=False,
                stale_constraint_used=False,
                plan_edit_distance=1,
            ),
            cost=total,
            diagnostics=diag,
        )
        rec_dict = rec.to_dict()
        rec_roundtrip = EvaluationRecord.from_dict(rec_dict)
        self.assertEqual(rec_roundtrip.to_dict(), rec_dict)


class TestSpringerLatexScaffold(unittest.TestCase):
    def test_bibtex_has_all_16_proposal_references(self) -> None:
        bib_path = ROOT / "paper" / "latex" / "references.bib"
        bib_text = bib_path.read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_text))
        expected_keys = {
            "springer_vr_si2026",
            "azuma1997survey",
            "huang2023instruct2act",
            "snegirev2026orcestra",
            "mcgowan2025tim",
            "huang2024rekep",
            "ren2023knowno",
            "threejs",
            "opencv_aruco",
            "robosuite",
            "mujoco",
            "schoonbeek2024industreal",
            "wang2023holoassist",
            "abouagour2026mind",
            "ikeda2024programar",
            "fox2006planstability",
        }
        self.assertEqual(bib_keys, expected_keys)

    def test_main_tex_overleaf_sn_jnl_compatibility_and_citations(self) -> None:
        latex_dir = ROOT / "paper" / "latex"
        tex_path = latex_dir / "main.tex"
        bib_path = latex_dir / "references.bib"
        tex = tex_path.read_text(encoding="utf-8")
        bib = bib_path.read_text(encoding="utf-8")

        self.assertIn(r"\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}", tex)
        self.assertIn(r"\section*{Declarations}", tex)
        for mandatory_decl in [
            "Funding",
            "Competing interests",
            "Ethics approval",
            "Data availability",
            "Code availability",
            "Author contribution",
        ]:
            self.assertIn(mandatory_decl, tex)

        # Overleaf sn-jnl lint rules: no option clashes, no \and in keywords, no raw backticks, pure ASCII
        self.assertIn(r"\usepackage{xcolor}", tex)
        self.assertIn(r"\usepackage{hyperref}", tex)
        self.assertNotRegex(tex, r"\\usepackage\[[^\]]+\]\{(?:xcolor|hyperref)\}")

        kw_match = re.search(r"\\keywords\{([^}]*)\}", tex)
        self.assertIsNotNone(kw_match, "main.tex must define \\keywords{...}")
        self.assertNotIn(r"\and", kw_match.group(1))

        # Every \Return inside algorithmic blocks must be preceded by \State on the same line
        for line_no, line in enumerate(tex.splitlines(), start=1):
            if r"\Return" in line:
                self.assertIn(
                    r"\State",
                    line,
                    f"Line {line_no} uses \\Return without \\State",
                )
        self.assertNotRegex(tex, r"\\If\{[^}]*\}.*\\Then")

        # Verify zero backticks and pure ASCII in main.tex and all figure .tex files
        tex_files = [tex_path] + sorted((latex_dir / "figures").glob("*.tex"))
        self.assertEqual(len(tex_files), 3, "Expected main.tex plus fig1 and fig2")
        for fpath in tex_files:
            content = fpath.read_text(encoding="utf-8")
            self.assertNotIn("`", content, f"Raw Markdown backtick in {fpath}")
            self.assertTrue(
                all(ord(ch) < 128 for ch in content),
                f"Non-ASCII character found in {fpath}",
            )
            begins = Counter(re.findall(r"\\begin\{([^}]+)\}", content))
            ends = Counter(re.findall(r"\\end\{([^}]+)\}", content))
            self.assertEqual(begins, ends, f"Unbalanced environments in {fpath}")

        # Verify all \input{...} targets exist under paper/latex/
        input_targets = re.findall(r"\\input\{([^}]+)\}", tex)
        self.assertGreaterEqual(len(input_targets), 2)
        for target in input_targets:
            rel = target if target.endswith(".tex") else f"{target}.tex"
            self.assertTrue(
                (latex_dir / rel).is_file(),
                f"Missing \\input target {rel}",
            )

        # Verify all cited keys exist in references.bib
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
        cited_keys = {
            k.strip() for group in cited_raw for k in group.split(",") if k.strip()
        }
        self.assertTrue(cited_keys, "main.tex must contain citations")
        self.assertEqual(cited_keys, bib_keys)

    def test_pack_overleaf_script_builds_complete_archive(self) -> None:
        import tempfile
        import zipfile

        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from pack_overleaf import pack_overleaf  # noqa: E402

        with tempfile.TemporaryDirectory() as tmpdir:
            out_zip = Path(tmpdir) / "test_overleaf.zip"
            manifest = pack_overleaf(ROOT / "paper" / "latex", out_zip)
            self.assertEqual(len(manifest), 4)
            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(
                    names,
                    {
                        "main.tex",
                        "references.bib",
                        "figures/fig1_webar_architecture.tex",
                        "figures/fig2_repair_pipeline.tex",
                    },
                )


if __name__ == "__main__":
    unittest.main()
