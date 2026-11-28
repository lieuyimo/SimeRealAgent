"""Comprehensive unit and integration tests for WebAR Agentic BBO v2 and Overleaf Springer LaTeX bundle."""

from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_bbo import (  # noqa: E402
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AgentActionType,
    AutoBioWebARHumanOracle,
    BBOAblationConfig,
    BENCHMARK_TASKS,
    FullAgenticWebARBBOOptimizer,
    GaussianProcessRBF,
    JsonlTrialLogger,
    MethodId,
    OptimizationTrialRecord,
    PhysicsSkillSimulator,
    PilotActionType,
    PilotFailedStage,
    PilotSourceBackend,
    PilotTrialRecord,
    SchemaValidationError,
    SimulatedWebARHumanOracle,
    SkillParams,
    StageName,
    TransferScope,
    append_pilot_trial,
    create_optimizer,
    expected_improvement,
    init_pilot_log_files,
    optimal_reference_params,
    read_pilot_trials_csv,
    read_pilot_trials_jsonl,
    render_pilot_latex_tables,
    summarize_pilot_trials,
    transfer_hints_across_tasks,
    update_hint_reliabilities,
)


class TestArchiveAndSchemas(unittest.TestCase):
    def test_v1_archive_preserved(self) -> None:
        v1_main = ROOT / "archive" / "v1_neuro_symbolic_repair" / "paper" / "latex" / "main.tex"
        self.assertTrue(v1_main.is_file(), "v1 archive must preserve paper/latex/main.tex")

    def test_v2_json_schemas_valid_draft_2020_12(self) -> None:
        expected = {
            "skill_params_and_eval.schema.json": [
                "StageName",
                "SkillParams7D",
                "TaskContext",
                "SkillEvalResult",
            ],
            "spatial_hint_and_trial.schema.json": [
                "HintKind",
                "TransferScope",
                "WebARSpatialHint",
                "AgentActionType",
                "MethodId",
                "OptimizationTrialRecord",
                "RunSummary",
            ],
            "pilot_experiment_log.schema.json": [
                "PilotSourceBackend",
                "PilotFailedStage",
                "PilotActionType",
                "PilotTrialRecord",
                "PilotSummaryReport",
            ],
        }
        schemas_dir = ROOT / "schemas"
        for fname, defs in expected.items():
            raw = json.loads((schemas_dir / fname).read_text(encoding="utf-8"))
            self.assertEqual(raw["$schema"], "https://json-schema.org/draft/2020-12/schema")
            for d in defs:
                self.assertIn(d, raw["$defs"], f"Missing {d} in {fname}")


class TestPhysicsSimulatorAndGP(unittest.TestCase):
    def test_all_6_tasks_optimal_reference_and_four_stage_failures(self) -> None:
        sim = PhysicsSkillSimulator(noise_std=0.0, seed=0)
        for tid, ctx in BENCHMARK_TASKS.items():
            ref = optimal_reference_params(ctx)
            res = sim.evaluate(ctx, ref)
            self.assertTrue(res.success, f"Reference params failed on {tid}: {res.failed_stage}")
            self.assertIsNone(res.failed_stage)
            self.assertTrue(all(m > 0 for m in res.stage_margins.values()))

        std_ctx = BENCHMARK_TASKS["standard_transfer"]
        ref = optimal_reference_params(std_ctx)

        # Stage 1 GRASP failure: cap-top grasp height or too-wide grip
        bad_grasp = copy.deepcopy(ref)
        bad_grasp.grasp_height = 0.13
        res_g = sim.evaluate(std_ctx, bad_grasp)
        self.assertFalse(res_g.success)
        self.assertEqual(res_g.failed_stage, StageName.GRASP)

        # Stage 2 LIFT failure: excessive lift_speed causes drop/tilt on heavy_wet_tube
        wet_ctx = BENCHMARK_TASKS["heavy_wet_tube"]
        bad_lift = optimal_reference_params(wet_ctx)
        bad_lift.lift_speed = 0.58
        res_l = sim.evaluate(wet_ctx, bad_lift)
        self.assertFalse(res_l.success)
        self.assertEqual(res_l.failed_stage, StageName.LIFT)
        self.assertTrue(res_l.dropped)

        # Stage 3 TRANSPORT failure: too low pre_place_height over tall clutter obstacle
        clutter_ctx = BENCHMARK_TASKS["cluttered_transport"]
        bad_trans = optimal_reference_params(clutter_ctx)
        bad_trans.pre_place_height = 0.09
        res_t = sim.evaluate(clutter_ctx, bad_trans)
        self.assertFalse(res_t.success)
        self.assertEqual(res_t.failed_stage, StageName.TRANSPORT)
        self.assertTrue(res_t.collided)

        # Stage 4 INSERT failure: excessive insert_speed on tight_tolerance_insert
        tight_ctx = BENCHMARK_TASKS["tight_tolerance_insert"]
        bad_ins = optimal_reference_params(tight_ctx)
        bad_ins.insert_speed = 0.42
        res_i = sim.evaluate(tight_ctx, bad_ins)
        self.assertFalse(res_i.success)
        self.assertEqual(res_i.failed_stage, StageName.INSERT)
        self.assertTrue(res_i.collided)

    def test_gp_fit_uncertainty_and_ei(self) -> None:
        gp = GaussianProcessRBF(lengthscale=0.30, noise_var=1e-4)
        X = [[0.1] * 7, [0.5] * 7, [0.9] * 7]
        y = [0.2, 0.9, 0.3]
        gp.fit(X, y)

        mean_mid, std_mid = gp.predict([0.5] * 7)
        mean_far, std_far = gp.predict([0.7] * 7)
        self.assertAlmostEqual(mean_mid, 0.9, places=2)
        self.assertLess(std_mid, std_far)
        self.assertGreater(expected_improvement(mean_far, std_far, 0.5), 0.0)


class TestSpatialGuidanceAndOptimizers(unittest.TestCase):
    def test_per_hint_reliability_discount_and_selective_transfer(self) -> None:
        ctx = BENCHMARK_TASKS["standard_transfer"]
        oracle = SimulatedWebARHumanOracle(regime="misleading", seed=7)
        hints, _, _ = oracle.initial_hints(ctx)
        sim = PhysicsSkillSimulator(noise_std=0.0, seed=0)

        # Evaluate at misleading grasp hint center
        gh = next(h for h in hints if h.hint_id == "hint_grasp_point")
        ins_h = next(h for h in hints if h.hint_id == "hint_insert_axis")
        ref = optimal_reference_params(ctx)
        bad_params = copy.deepcopy(ref)
        bad_params.grasp_height = gh.prior_center["grasp_height"]
        bad_params.grip_width = gh.prior_center["grip_width"]
        res = sim.evaluate(ctx, bad_params)
        self.assertEqual(res.failed_stage, StageName.GRASP)

        updated = update_hint_reliabilities(hints, bad_params, res)
        gh_after = next(h for h in updated if h.hint_id == "hint_grasp_point")
        ins_after = next(h for h in updated if h.hint_id == "hint_insert_axis")
        self.assertLess(gh_after.confidence, gh.confidence)
        self.assertGreaterEqual(ins_after.confidence, ins_h.confidence)

        # Selective transfer: rigid rack shift keeps frame_relative_invariant; slender tube drops object_geometry
        acc_hints, _, _ = SimulatedWebARHumanOracle(regime="accurate", seed=1).initial_hints(ctx)
        shifted_ctx = BENCHMARK_TASKS["shifted_rack_transfer"]
        xfer_shift = transfer_hints_across_tasks(ctx, shifted_ctx, acc_hints)
        self.assertEqual(len(xfer_shift), len(acc_hints))

        slender_ctx = BENCHMARK_TASKS["fragile_slender_tube"]
        xfer_slender = transfer_hints_across_tasks(ctx, slender_ctx, acc_hints)
        self.assertFalse(any(h.transfer_scope == TransferScope.OBJECT_GEOMETRY_DEPENDENT for h in xfer_slender))
        self.assertTrue(any(h.transfer_scope == TransferScope.FRAME_RELATIVE_INVARIANT for h in xfer_slender))

        # Relative-clearance shift when obstacle height rises (standard -> cluttered_transport)
        clutter_ctx = BENCHMARK_TASKS["cluttered_transport"]
        xfer_clutter = transfer_hints_across_tasks(ctx, clutter_ctx, acc_hints)
        src_tr = next(h for h in acc_hints if h.hint_id == "hint_avoid_box")
        dst_tr = next(h for h in xfer_clutter if h.hint_id == "hint_avoid_box")
        self.assertGreater(
            dst_tr.prior_center["pre_place_height"],
            src_tr.prior_center["pre_place_height"],
        )
        self.assertEqual(dst_tr.hard_bounds, {})
        self.assertLess(dst_tr.confidence, src_tr.confidence)

    def test_five_optimizers_noisy_and_misleading_regimes(self) -> None:
        ctx = BENCHMARK_TASKS["tight_tolerance_insert"]
        budget = 20
        human_budget = 3

        # 1. Noisy hints: compare B1, B3, B4, Full
        noisy_oracle = SimulatedWebARHumanOracle(regime="noisy", seed=11)
        noisy_hints, _, _ = noisy_oracle.initial_hints(ctx)

        full_opt = create_optimizer(MethodId.FULL_AGENTIC_WEBAR_BBO)
        full_recs, full_sum = full_opt.optimize(
            PhysicsSkillSimulator(seed=1),
            ctx,
            budget=budget,
            human_budget=human_budget,
            oracle=SimulatedWebARHumanOracle(regime="noisy", seed=11),
            initial_hints=noisy_hints,
            seed=42,
            prior_regime="noisy",
        )
        self.assertTrue(full_sum.final_success, "Full method must succeed on tight_tolerance_insert")
        self.assertIsNotNone(full_sum.best_feasible_objective)
        self.assertTrue(full_sum.verified_best)
        self.assertEqual(full_recs[-1].action_type, AgentActionType.VERIFY)

        b1_recs, b1_sum = create_optimizer(MethodId.B1_STANDARD_CBO).optimize(
            PhysicsSkillSimulator(seed=1), ctx, budget=budget, seed=42
        )
        b3_recs, b3_sum = create_optimizer(MethodId.B3_GENERIC_LLM_BBO).optimize(
            PhysicsSkillSimulator(seed=1), ctx, budget=budget, seed=42
        )
        b4_recs, b4_sum = create_optimizer(MethodId.B4_INTERACTIVE_BO).optimize(
            PhysicsSkillSimulator(seed=1),
            ctx,
            budget=budget,
            human_budget=human_budget,
            oracle=SimulatedWebARHumanOracle(regime="noisy", seed=11),
            seed=42,
        )
        self.assertEqual(len(b1_recs), budget)
        self.assertEqual(len(b3_recs), budget)
        self.assertEqual(len(b4_recs), budget)
        self.assertLess(full_sum.total_llm_tokens, b3_sum.total_llm_tokens)
        self.assertLessEqual(full_sum.human_queries_used, b4_sum.human_queries_used)
        if b1_sum.best_feasible_objective is not None:
            self.assertGreaterEqual(full_sum.best_feasible_objective, b1_sum.best_feasible_objective - 0.05)

        # 2. Misleading hints: Full method recovers via per-hint revision while static B2 stalls
        mis_oracle = SimulatedWebARHumanOracle(regime="misleading", seed=3)
        mis_hints, _, _ = mis_oracle.initial_hints(ctx)

        _, full_mis_sum = full_opt.optimize(
            PhysicsSkillSimulator(seed=2),
            ctx,
            budget=budget,
            human_budget=human_budget,
            oracle=SimulatedWebARHumanOracle(regime="misleading", seed=3),
            initial_hints=mis_hints,
            seed=17,
            prior_regime="misleading",
        )
        _, b2_mis_sum = create_optimizer(MethodId.B2_STATIC_PRIOR_BO).optimize(
            PhysicsSkillSimulator(seed=2),
            ctx,
            budget=budget,
            initial_hints=mis_hints,
            seed=17,
            prior_regime="misleading",
        )
        self.assertTrue(full_mis_sum.final_success, "Full method must recover from misleading grasp prior")
        self.assertFalse(b2_mis_sum.final_success, "Static B2 should fail under misleading hard grasp bounds")

        # 3. JSONL trial log roundtrip
        with tempfile.TemporaryDirectory() as tmpdir2:
            p = Path(tmpdir2) / "trials.jsonl"
            JsonlTrialLogger.write_trials(p, full_recs)
            loaded = JsonlTrialLogger.read_trials(p)
            self.assertEqual([r.to_dict() for r in loaded], [r.to_dict() for r in full_recs])

    def test_early_stop_unexecuted_stage_mask_and_runtime_error_isolation(self) -> None:
        from webar_bbo import BlackBoxEvaluator, SkillEvalResult, derive_executed_stages

        # 1. Early termination at Stage 1 (grasp) must not populate downstream stage observations
        res_early = SkillEvalResult(
            params=optimal_reference_params(BENCHMARK_TASKS["standard_transfer"]),
            success=False,
            failed_stage=StageName.GRASP,
            dropped=True,
            collided=False,
            max_tilt_rad=0.1,
            pos_error_m=0.05,
            exec_time_sec=1.0,
            stage_margins={
                StageName.GRASP: -0.5,
                StageName.LIFT: 0.0,
                StageName.TRANSPORT: 0.0,
                StageName.INSERT: 0.0,
            },
            objective_score=-1.55,
        )
        self.assertEqual(res_early.executed_stages, [StageName.GRASP])
        self.assertEqual(
            derive_executed_stages(StageName.TRANSPORT),
            [StageName.GRASP, StageName.LIFT, StageName.TRANSPORT],
        )

        # Unexecuted downstream positive margin must NOT reinforce a downstream hint
        insert_hint = SimulatedWebARHumanOracle(regime="accurate", seed=0).initial_hints(
            BENCHMARK_TASKS["standard_transfer"]
        )[0][-1]
        insert_hint.confidence = 0.70
        res_bogus_margin = copy.deepcopy(res_early)
        res_bogus_margin.stage_margins[StageName.INSERT] = 0.99  # unexecuted placeholder!
        from webar_bbo import update_hint_reliabilities  # noqa: E402

        revised = update_hint_reliabilities(
            [insert_hint],
            res_bogus_margin.params,
            res_bogus_margin,
        )
        self.assertAlmostEqual(revised[0].confidence, 0.70, places=6)

        # 2. Runtime crash evaluator: must not crash GP, must not assign failed_stage, must not discount hints
        class FlakyEvaluator(BlackBoxEvaluator):
            def __init__(self) -> None:
                self.inner = PhysicsSkillSimulator(seed=7)
                self.calls = 0

            def evaluate(self, ctx, params, is_verification=False):  # type: ignore[override]
                self.calls += 1
                if self.calls <= 3:
                    return SkillEvalResult(
                        params=params,
                        success=False,
                        failed_stage=None,
                        dropped=False,
                        collided=False,
                        max_tilt_rad=0.0,
                        pos_error_m=0.0,
                        exec_time_sec=0.0,
                        stage_margins={st: 0.0 for st in StageName},
                        objective_score=-2.0,
                        is_verification=is_verification,
                        executed_stages=[],
                        runtime_error="SimulatedMujocoCrash: NaN qacc",
                    )
                return self.inner.evaluate(ctx, params, is_verification=is_verification)

        ctx = BENCHMARK_TASKS["standard_transfer"]
        hints, _, _ = SimulatedWebARHumanOracle(regime="accurate", seed=1).initial_hints(ctx)
        flaky_ev = FlakyEvaluator()
        recs, rsum = FullAgenticWebARBBOOptimizer().optimize(
            flaky_ev,
            ctx,
            budget=8,
            human_budget=1,
            oracle=SimulatedWebARHumanOracle(regime="accurate", seed=1),
            initial_hints=hints,
            seed=5,
        )
        self.assertEqual(len(recs), 8)
        self.assertEqual(rsum.total_trials, 8)
        self.assertEqual(recs[0].eval_result.executed_stages, [])
        self.assertIsNotNone(recs[0].eval_result.runtime_error)
        self.assertIsNone(recs[0].eval_result.failed_stage)
        # Hint confidence on trial 1 (runtime crash) must stay untouched (0.85+) rather than discounted!
        for hid, conf in recs[0].active_hint_confidences.items():
            self.assertGreaterEqual(conf, 0.80, f"Runtime crash must not discount {hid}")

    def test_paired_recovery_3method_surrogate_separation(self) -> None:
        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from run_paired_recovery_3method import (  # noqa: E402
            RecoveryMethodId,
            run_single_paired_recovery_episode,
        )

        # In C3_drift_good on cluttered_wet surrogate, DUAL_EVIDENCE_SCHEDULER detects high E_ground
        # and runs REALIGN immediately (1 query), whereas FIXED_ORDER wastes query 1 on REPICK.
        ctx = BENCHMARK_TASKS["cluttered_transport"]
        ev = PhysicsSkillSimulator(seed=4)
        _, sum_static = run_single_paired_recovery_episode(
            ev,
            ctx,
            variant="cluttered_wet",
            condition_id="C3_drift_good",
            is_drifted=True,
            is_good_suggestion=True,
            method=RecoveryMethodId.STATIC_PRIOR_BO,
            opt_seed=0,
            budget=12,
            human_budget=2,
        )
        _, sum_fixed = run_single_paired_recovery_episode(
            ev,
            ctx,
            variant="cluttered_wet",
            condition_id="C3_drift_good",
            is_drifted=True,
            is_good_suggestion=True,
            method=RecoveryMethodId.FIXED_ORDER_RECOVERY,
            opt_seed=0,
            budget=12,
            human_budget=2,
        )
        _, sum_dual = run_single_paired_recovery_episode(
            ev,
            ctx,
            variant="cluttered_wet",
            condition_id="C3_drift_good",
            is_drifted=True,
            is_good_suggestion=True,
            method=RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER,
            opt_seed=0,
            budget=12,
            human_budget=2,
        )
        self.assertFalse(sum_static["final_success"])
        self.assertGreaterEqual(sum_fixed["repick_calls"], 1)
        self.assertEqual(sum_dual["realign_calls"], 1)
        self.assertLessEqual(sum_dual["repick_calls"], sum_fixed["repick_calls"])
        self.assertTrue(sum_dual["final_success"])

    def test_selective_cross_task_transfer_advantage(self) -> None:
        src_ctx = BENCHMARK_TASKS["standard_transfer"]
        dst_ctx = BENCHMARK_TASKS["fragile_slender_tube"]
        src_hints, _, _ = SimulatedWebARHumanOracle(regime="accurate", seed=5).initial_hints(src_ctx)
        # Add stale hard grip_width bound calibrated for 24mm tube
        src_hints[0].hard_bounds = {"grip_width": (0.020, 0.024)}

        sel_opt = FullAgenticWebARBBOOptimizer(BBOAblationConfig(use_selective_transfer=True))
        naive_opt = FullAgenticWebARBBOOptimizer(
            BBOAblationConfig(use_selective_transfer=False, use_prior_revision=False)
        )

        sel_hints = sel_opt.prepare_transferred_hints(src_ctx, dst_ctx, src_hints)
        naive_hints = naive_opt.prepare_transferred_hints(src_ctx, dst_ctx, src_hints)

        _, sel_sum = sel_opt.optimize(
            PhysicsSkillSimulator(seed=9), dst_ctx, budget=15, human_budget=0,
            oracle=None,
            initial_hints=sel_hints, seed=9,
        )
        _, naive_sum = naive_opt.optimize(
            PhysicsSkillSimulator(seed=9), dst_ctx, budget=15, human_budget=0,
            oracle=None,
            initial_hints=naive_hints, seed=9,
        )
        self.assertTrue(sel_sum.final_success)
        self.assertFalse(naive_sum.final_success)


class TestSpringerLatexV2(unittest.TestCase):
    def test_bibtex_has_manuscript_references(self) -> None:
        bib_text = (ROOT / "paper" / "latex" / "references.bib").read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_text))
        expected = {
            "azuma1997survey",
            "mayr2022userpriors",
            "hvarfner2022pibo",
            "gardner2014cbo",
            "feith2024ibo",
            "yang2024opro",
            "liu2024llambo",
            "ikeda2024programar",
            "snegirev2026orcestra",
            "abouagour2026mind",
            "huang2023instruct2act",
            "ren2023knowno",
            "threejs",
            "opencv_aruco",
            "robosuite",
            "mujoco",
            "lan2025autobio",
            "butterworth2023vial",
            "chen2024tuberack",
            "weisz2017argrasp",
            "kaarlela2023xr",
            "monteiro2023teachable",
            "adachi2024coexbo",
            "tran2025mrbo",
            "ungredda2022bico",
            "ungredda2023elicit",
            "chen2026agenticbbo",
            "chen2022clearpose",
            "laurent2026fmac",
            "wu2025robocoin",
        }
        self.assertEqual(bib_keys, expected)

    def test_main_tex_v2_overleaf_lint_and_pack_archive(self) -> None:
        latex_dir = ROOT / "paper" / "latex"
        tex_path = latex_dir / "main.tex"
        bib_path = latex_dir / "references.bib"
        tex = tex_path.read_text(encoding="utf-8")
        bib = bib_path.read_text(encoding="utf-8")

        self.assertIn(r"\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}", tex)
        self.assertIn(r"\section*{Declarations}", tex)
        for mandatory in [
            "Funding",
            "Competing interests",
            "Ethics approval",
            "Data availability",
            "Code availability",
            "Author contribution",
        ]:
            self.assertIn(mandatory, tex)

        self.assertIn(r"\usepackage{xcolor}", tex)
        self.assertIn(r"\usepackage{hyperref}", tex)
        self.assertNotRegex(tex, r"\\usepackage\[[^\]]+\]\{(?:xcolor|hyperref)\}")
        kw_match = re.search(r"\\keywords\{([^}]*)\}", tex)
        self.assertIsNotNone(kw_match)
        self.assertNotIn(r"\and", kw_match.group(1))

        for line_no, line in enumerate(tex.splitlines(), start=1):
            if r"\Return" in line:
                self.assertIn(r"\State", line, f"Line {line_no} missing \\State before \\Return")
        self.assertNotRegex(tex, r"\\If\{[^}]*\}.*\\Then")

        tex_files = [tex_path] + sorted((latex_dir / "figures").glob("*.tex"))
        self.assertEqual(len(tex_files), 3)
        all_labels: set[str] = set()
        all_refs: set[str] = set()
        for fpath in tex_files:
            content = fpath.read_text(encoding="utf-8")
            self.assertNotIn("`", content, f"Raw backtick found in {fpath}")
            self.assertTrue(all(ord(ch) < 128 for ch in content), f"Non-ASCII char in {fpath}")
            self.assertNotIn("amber", content, f"Undefined xcolor 'amber' in {fpath}")
            begins = Counter(re.findall(r"\\begin\{([^}]+)\}", content))
            ends = Counter(re.findall(r"\\end\{([^}]+)\}", content))
            self.assertEqual(begins, ends, f"Unbalanced environments in {fpath}")
            all_labels.update(re.findall(r"\\label\{([^}]+)\}", content))
            all_refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", content))

        self.assertEqual(sorted(all_refs - all_labels), [], "Undefined LaTeX \\ref/\\eqref targets")

        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from audit_draft_1130 import find_unescaped_underscores_in_texttt, strip_latex_math  # noqa: E402
        from pack_overleaf import pack_overleaf  # noqa: E402

        for fpath in tex_files:
            content = fpath.read_text(encoding="utf-8")
            self.assertEqual(
                find_unescaped_underscores_in_texttt(content),
                [],
                f"Unescaped underscore inside \\texttt in {fpath}",
            )
            self.assertNotRegex(
                strip_latex_math(content),
                r"\\text\{",
                f"Found \\text{{...}} outside math mode in {fpath}",
            )

        bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", tex)
        cited_keys = {k.strip() for grp in cited_raw for k in grp.split(",") if k.strip()}
        self.assertEqual(cited_keys, bib_keys)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_zip = Path(tmpdir) / "test_bbo.zip"
            manifest = pack_overleaf(latex_dir, out_zip)
            self.assertEqual(len(manifest), 5)
            with zipfile.ZipFile(out_zip, "r") as zf:
                self.assertEqual(
                    set(zf.namelist()),
                    {
                        "main.tex",
                        "references.bib",
                        "figures/fig1_webar_bbo_loop.tex",
                        "figures/fig2_stage_credit_and_prior.tex",
                        "figures/robocoin_replay.jpg",
                    },
                )


class TestPilotExperimentLog(unittest.TestCase):
    def test_init_append_roundtrip_and_force_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "pilot_trials.csv"
            jsonl_path = tmp / "pilot_trials.jsonl"
            init_pilot_log_files(csv_path, jsonl_path)
            self.assertEqual(read_pilot_trials_csv(csv_path), [])
            self.assertEqual(read_pilot_trials_jsonl(jsonl_path), [])

            sim_ok = PilotTrialRecord(
                trial_id="sim_01",
                date="2026-11-24",
                source_backend=PilotSourceBackend.AUTOBIO_SIM,
                tube_id="tube_15ml",
                target_slot="rack_b_s01",
                grasp_height_mm=68.0,
                failed_stage=PilotFailedStage.NONE,
                approach_ok=True,
                tube_slipped=False,
                stable_insert=True,
                human_time_sec=11.5,
                sim_count=1,
                action_taken=PilotActionType.SWEEP,
                raw_score=1.0,
            )
            append_pilot_trial(sim_ok, csv_path, jsonl_path)

            sim_fail = PilotTrialRecord(
                trial_id="sim_02",
                date="2026-11-24",
                source_backend=PilotSourceBackend.AUTOBIO_SIM,
                tube_id="tube_15ml",
                target_slot="rack_b_s01",
                grasp_height_mm=45.0,
                failed_stage=PilotFailedStage.GRASP,
                approach_ok=True,
                tube_slipped=True,
                stable_insert=False,
                human_time_sec=9.0,
                sim_count=1,
                action_taken=PilotActionType.SWEEP,
                raw_score=0.0,
            )
            append_pilot_trial(sim_fail, csv_path, jsonl_path)

            cam_realign = PilotTrialRecord(
                trial_id="cam_01",
                date="2026-11-26",
                source_backend=PilotSourceBackend.CAMERA_OBLIQUE,
                tube_id="grad_tube",
                target_slot="rack_b_s01",
                true_height_mm=70.0,
                system_est_height_mm=73.5,
                human_time_sec=14.0,
                sim_count=0,
                action_taken=PilotActionType.REALIGN,
            )
            saved_cam = append_pilot_trial(cam_realign, csv_path, jsonl_path)
            self.assertAlmostEqual(saved_cam.pointing_error_mm, 3.5)
            self.assertAlmostEqual(saved_cam.abs_error_mm, 3.5)

            from_csv = read_pilot_trials_csv(csv_path)
            from_jsonl = read_pilot_trials_jsonl(jsonl_path)
            self.assertEqual([r.to_dict() for r in from_csv], [r.to_dict() for r in from_jsonl])

            with self.assertRaises(FileExistsError):
                init_pilot_log_files(csv_path, jsonl_path, force=False)

            with self.assertRaises(SchemaValidationError):
                append_pilot_trial(sim_ok, csv_path, jsonl_path)

    def test_validation_guards_summary_math_and_latex_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "pilot.csv"
            jsonl_path = tmp / "pilot.jsonl"
            init_pilot_log_files(csv_path, jsonl_path)

            with self.assertRaises(SchemaValidationError):
                append_pilot_trial(
                    PilotTrialRecord(
                        trial_id="bad_sim",
                        date="2026-11-24",
                        source_backend=PilotSourceBackend.AUTOBIO_SIM,
                        tube_id="tube_1",
                        target_slot="slot_1",
                        grasp_height_mm=None,
                    ),
                    csv_path,
                    jsonl_path,
                )

            with self.assertRaises(SchemaValidationError):
                append_pilot_trial(
                    PilotTrialRecord(
                        trial_id="bad_cam",
                        date="2026-11-26",
                        source_backend=PilotSourceBackend.CAMERA_OBLIQUE,
                        tube_id="tube_1",
                        target_slot="slot_1",
                        true_height_mm=None,
                        system_est_height_mm=70.0,
                    ),
                    csv_path,
                    jsonl_path,
                )

        # Verify delta_h_sens_mm, delta_click, isolation of python_surrogate, and LaTeX export
        records = [
            PilotTrialRecord(
                trial_id="s1",
                date="2026-11-24",
                source_backend=PilotSourceBackend.AUTOBIO_SIM,
                tube_id="t1",
                target_slot="r1",
                grasp_height_mm=60.0,
                failed_stage=PilotFailedStage.GRASP,
                approach_ok=True,
                tube_slipped=True,
                stable_insert=False,
                human_time_sec=5.0,
                sim_count=1,
                action_taken=PilotActionType.SWEEP,
            ),
            PilotTrialRecord(
                trial_id="s2",
                date="2026-11-24",
                source_backend=PilotSourceBackend.AUTOBIO_SIM,
                tube_id="t1",
                target_slot="r1",
                grasp_height_mm=66.0,
                failed_stage=PilotFailedStage.NONE,
                approach_ok=True,
                tube_slipped=False,
                stable_insert=True,
                human_time_sec=4.0,
                sim_count=1,
                action_taken=PilotActionType.SWEEP,
            ),
            PilotTrialRecord(
                trial_id="s3",
                date="2026-11-24",
                source_backend=PilotSourceBackend.AUTOBIO_SIM,
                tube_id="t1",
                target_slot="r1",
                grasp_height_mm=76.0,
                failed_stage=PilotFailedStage.NONE,
                approach_ok=True,
                tube_slipped=False,
                stable_insert=True,
                human_time_sec=4.0,
                sim_count=1,
                action_taken=PilotActionType.SWEEP,
            ),
            PilotTrialRecord(
                trial_id="surrogate_ignored",
                date="2026-11-24",
                source_backend=PilotSourceBackend.PYTHON_SURROGATE,
                tube_id="t1",
                target_slot="r1",
                grasp_height_mm=10.0,
                failed_stage=PilotFailedStage.NONE,
                approach_ok=True,
                tube_slipped=False,
                stable_insert=True,
                human_time_sec=0.0,
                sim_count=1,
                action_taken=PilotActionType.SWEEP,
            ),
            PilotTrialRecord(
                trial_id="c1",
                date="2026-11-26",
                source_backend=PilotSourceBackend.CAMERA_OBLIQUE,
                tube_id="grad",
                target_slot="r1",
                true_height_mm=70.0,
                system_est_height_mm=74.0,
                human_time_sec=10.0,
                sim_count=0,
                action_taken=PilotActionType.REALIGN,
            ),
            PilotTrialRecord(
                trial_id="c2",
                date="2026-11-26",
                source_backend=PilotSourceBackend.CAMERA_OBLIQUE,
                tube_id="grad",
                target_slot="r1",
                true_height_mm=70.0,
                system_est_height_mm=64.0,
                human_time_sec=12.0,
                sim_count=0,
                action_taken=PilotActionType.REPICK,
            ),
            PilotTrialRecord(
                trial_id="bench_c1",
                date="2026-11-26",
                source_backend=PilotSourceBackend.AUTOBIO_CAMERA_BENCH,
                tube_id="centrifuge_50ml_screw",
                target_slot="rack2_r0_c4",
                grasp_height_mm=122.8,
                true_height_mm=122.0,
                system_est_height_mm=122.8,
                human_time_sec=0.0,
                sim_count=1,
                action_taken=PilotActionType.REALIGN,
            ),
        ]
        from webar_bbo import validate_pilot_trial

        validated = [validate_pilot_trial(r) for r in records]
        rep = summarize_pilot_trials(validated, sim_backend=PilotSourceBackend.AUTOBIO_SIM)
        self.assertEqual(rep.sim_trial_count, 3)
        self.assertEqual(rep.camera_trial_count, 2)
        self.assertEqual(rep.open_source_camera_trial_count, 1)
        self.assertEqual(rep.sim_success_count, 2)
        self.assertEqual(rep.sim_failure_count, 1)
        self.assertEqual(rep.surrogate_trial_count, 1)
        self.assertAlmostEqual(rep.feasible_min_mm, 66.0)
        self.assertAlmostEqual(rep.feasible_max_mm, 76.0)
        self.assertAlmostEqual(rep.delta_h_sens_mm, 10.0)
        self.assertAlmostEqual(rep.nearest_fail_gap_mm, 6.0)
        self.assertAlmostEqual(rep.mean_abs_error_mm, 5.0)
        self.assertAlmostEqual(rep.magnitude_ratio, 0.5)
        self.assertEqual(rep.magnitude_assessment, "comparable_order")
        self.assertIn("realign", rep.camera_action_stats)
        self.assertIn("repick", rep.camera_action_stats)

        rep_bench = summarize_pilot_trials(
            validated,
            sim_backend=PilotSourceBackend.AUTOBIO_SIM,
            camera_backend=PilotSourceBackend.AUTOBIO_CAMERA_BENCH,
        )
        self.assertEqual(rep_bench.camera_trial_count, 1)
        self.assertAlmostEqual(rep_bench.mean_abs_error_mm, 0.8)

        tex_out = render_pilot_latex_tables(validated, sim_backend=PilotSourceBackend.AUTOBIO_SIM)
        self.assertNotIn("`", tex_out)
        self.assertTrue(all(ord(ch) < 128 for ch in tex_out))
        begins = Counter(re.findall(r"\\begin\{([^}]+)\}", tex_out))
        ends = Counter(re.findall(r"\\end\{([^}]+)\}", tex_out))
        self.assertEqual(begins, ends)
        self.assertIn(r"\texttt{grasp}", tex_out)
        self.assertIn("60.0", tex_out)

    def test_autobio_evaluator_stdlib_import_and_oracle(self) -> None:
        self.assertEqual(AUTOBIO_7D_TASK_CONTEXT.task_id, "autobio_insert_7d")
        noisy = AutoBioWebARHumanOracle(regime="noisy_oblique", seed=0)
        hints_n, clicks_n, sec_n = noisy.initial_hints(AUTOBIO_7D_TASK_CONTEXT)
        self.assertEqual(len(hints_n), 3)
        self.assertGreater(clicks_n, 0)
        self.assertGreater(sec_n, 0.0)

        mis = AutoBioWebARHumanOracle(regime="misleading", seed=0)
        hints_m, _, _ = mis.initial_hints(AUTOBIO_7D_TASK_CONTEXT)
        gh = next(h for h in hints_m if h.hint_id == "hint_grasp_point")
        self.assertGreater(gh.prior_center["grasp_height"], 0.130)
        q_hint, q_clicks, q_sec = mis.answer_query(AUTOBIO_7D_TASK_CONTEXT, StageName.GRASP, None)
        self.assertLess(q_hint.prior_center["grasp_height"], 0.125)
        self.assertEqual(q_clicks, 2)
        self.assertEqual(q_sec, 6.0)

        self.assertEqual(AUTOBIO_HARD_7D_TASK_CONTEXT.task_id, "autobio_cluttered_wet_7d")
        hard_noisy = AutoBioWebARHumanOracle(regime="noisy_oblique", seed=0, variant="cluttered_wet")
        h_n, hn_clicks, hn_sec = hard_noisy.initial_hints(AUTOBIO_HARD_7D_TASK_CONTEXT)
        self.assertEqual(len(h_n), 4)
        self.assertEqual(hn_clicks, 4)
        self.assertEqual(hn_sec, 8.5)

        hard_mis = AutoBioWebARHumanOracle(regime="misleading", seed=0, variant="cluttered_wet")
        h_m, _, _ = hard_mis.initial_hints(AUTOBIO_HARD_7D_TASK_CONTEXT)
        th = next(h for h in h_m if h.hint_id == "hint_transport_clear")
        self.assertLess(th.prior_center["pre_place_height"], 0.13)
        tq, tq_clicks, tq_sec = hard_mis.answer_query(AUTOBIO_HARD_7D_TASK_CONTEXT, StageName.TRANSPORT, None)
        self.assertGreater(tq.prior_center["pre_place_height"], 0.17)
        self.assertEqual(tq_clicks, 2)
        self.assertEqual(tq_sec, 6.0)
        uq, uq_clicks, uq_sec = hard_mis.answer_query(AUTOBIO_HARD_7D_TASK_CONTEXT, None, None)
        self.assertIsNone(uq.target_stage)
        self.assertEqual(uq_clicks, 3)
        self.assertEqual(uq_sec, 9.0)

    def test_live_pilot_log_valid_and_sync_without_surrogate_pollution(self) -> None:
        pilot_dir = ROOT / "experiments" / "pilot_1130"
        csv_path = pilot_dir / "pilot_trials.csv"
        jsonl_path = pilot_dir / "pilot_trials.jsonl"
        self.assertTrue(csv_path.is_file(), "experiments/pilot_1130/pilot_trials.csv must exist")
        self.assertTrue(jsonl_path.is_file(), "experiments/pilot_1130/pilot_trials.jsonl must exist")
        from_csv = read_pilot_trials_csv(csv_path)
        from_jsonl = read_pilot_trials_jsonl(jsonl_path)
        self.assertEqual([r.to_dict() for r in from_csv], [r.to_dict() for r in from_jsonl])
        self.assertFalse(
            any(r.source_backend == PilotSourceBackend.PYTHON_SURROGATE for r in from_jsonl),
            "Live pilot logs must never mix python_surrogate rows into pilot_trials",
        )

    def test_autobio_7d_bbo_summary_integrity(self) -> None:
        pilot_dir = ROOT / "experiments" / "pilot_1130"
        summary_path = pilot_dir / "autobio_7d_bbo_summary.json"
        trials_path = pilot_dir / "autobio_7d_bbo_trials.jsonl"
        self.assertTrue(summary_path.is_file(), "autobio_7d_bbo_summary.json must exist")
        self.assertTrue(trials_path.is_file(), "autobio_7d_bbo_trials.jsonl must exist")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["task_id"], "autobio_insert_7d")
        self.assertEqual(summary["completed_jobs"], 21)
        self.assertEqual(summary["total_jobs"], 21)
        self.assertEqual(summary["total_mujoco_rollouts"], 210)
        self.assertEqual(len(summary["per_run_summaries"]), 21)

        trial_lines = [ln for ln in trials_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(trial_lines), 210)

        expected_pairs = {
            ("B1_STANDARD_CBO", "cold_start"),
            ("B2_STATIC_PRIOR_BO", "noisy_oblique"),
            ("B2_STATIC_PRIOR_BO", "misleading"),
            ("B4_INTERACTIVE_BO", "noisy_oblique"),
            ("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"),
            ("FULL_AGENTIC_WEBAR_BBO", "misleading"),
            ("ABLATION_NO_PRIOR_REV", "misleading"),
        }
        rows_by_key = {(row["label"], row["regime"]): row for row in summary["rows"]}
        self.assertEqual(set(rows_by_key.keys()), expected_pairs)
        self.assertFalse(any("B3" in lbl or "LLM" in lbl for lbl, _ in rows_by_key))

        for (lbl, reg), row in rows_by_key.items():
            self.assertEqual(row["runs"], 3, f"Expected 3 seeds for {(lbl, reg)}")
            for field in (
                "success_rate_pct",
                "mean_human_queries",
                "mean_human_sec",
                "verified_rate_pct",
                "mean_wall_sec",
            ):
                self.assertTrue(math.isfinite(float(row[field])))
            if row["mean_best_feasible_obj"] is not None:
                self.assertTrue(math.isfinite(float(row["mean_best_feasible_obj"])))

        self.assertEqual(rows_by_key[("B2_STATIC_PRIOR_BO", "misleading")]["success_count"], 0)
        self.assertEqual(rows_by_key[("FULL_AGENTIC_WEBAR_BBO", "misleading")]["success_count"], 3)
        self.assertEqual(rows_by_key[("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique")]["success_count"], 3)
        self.assertTrue(all(r["total_llm_tokens"] == 0 for r in summary["per_run_summaries"]))

    def test_autobio_hard_7d_bbo_summary_integrity(self) -> None:
        pilot_dir = ROOT / "experiments" / "pilot_1130"
        summary_path = pilot_dir / "autobio_hard_7d_bbo_summary.json"
        trials_path = pilot_dir / "autobio_hard_7d_bbo_trials.jsonl"
        self.assertTrue(summary_path.is_file(), "autobio_hard_7d_bbo_summary.json must exist")
        self.assertTrue(trials_path.is_file(), "autobio_hard_7d_bbo_trials.jsonl must exist")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["task_id"], "autobio_cluttered_wet_7d")
        self.assertEqual(summary["variant"], "cluttered_wet")
        self.assertEqual(summary["completed_jobs"], 40)
        self.assertEqual(summary["total_jobs"], 40)
        self.assertEqual(summary["total_mujoco_rollouts"], 480)
        self.assertEqual(len(summary["per_run_summaries"]), 40)

        trial_lines = [ln for ln in trials_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(trial_lines), 480)

        expected_pairs = {
            ("B1_STANDARD_CBO", "cold_start"),
            ("B2_STATIC_PRIOR_BO", "noisy_oblique"),
            ("B2_STATIC_PRIOR_BO", "misleading"),
            ("B4_INTERACTIVE_BO", "noisy_oblique"),
            ("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"),
            ("FULL_AGENTIC_WEBAR_BBO", "misleading"),
            ("ABLATION_NO_PRIOR_REV", "misleading"),
            ("ABLATION_NO_STAGE_CREDIT", "misleading"),
        }
        rows_by_key = {(row["label"], row["regime"]): row for row in summary["rows"]}
        self.assertEqual(set(rows_by_key.keys()), expected_pairs)
        self.assertFalse(any("B3" in lbl or "LLM" in lbl for lbl, _ in rows_by_key))

        for (lbl, reg), row in rows_by_key.items():
            self.assertEqual(row["runs"], 5, f"Expected 5 seeds for {(lbl, reg)}")
            for field in (
                "success_rate_pct",
                "mean_human_queries",
                "mean_human_sec",
                "verified_rate_pct",
                "mean_wall_sec",
            ):
                self.assertTrue(math.isfinite(float(row[field])))
            if row["mean_best_feasible_obj"] is not None:
                self.assertTrue(math.isfinite(float(row["mean_best_feasible_obj"])))

        self.assertEqual(rows_by_key[("B1_STANDARD_CBO", "cold_start")]["success_count"], 0)
        self.assertEqual(rows_by_key[("B2_STATIC_PRIOR_BO", "misleading")]["success_count"], 0)
        self.assertEqual(rows_by_key[("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique")]["success_count"], 5)
        self.assertEqual(rows_by_key[("FULL_AGENTIC_WEBAR_BBO", "misleading")]["success_count"], 5)
        self.assertTrue(all(r["total_llm_tokens"] == 0 for r in summary["per_run_summaries"]))

    def test_autobio_exp_a_summary_integrity(self) -> None:
        pilot_dir = ROOT / "experiments" / "pilot_1130"
        summary_path = pilot_dir / "autobio_exp_a_summary.json"
        trials_path = pilot_dir / "autobio_exp_a_trials.jsonl"
        self.assertTrue(summary_path.is_file(), "autobio_exp_a_summary.json must exist")
        self.assertTrue(trials_path.is_file(), "autobio_exp_a_trials.jsonl must exist")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["task_id"], "autobio_cluttered_wet_7d")
        self.assertEqual(summary["completed_jobs"], 37)
        self.assertEqual(summary["total_jobs"], 37)
        self.assertEqual(summary["total_mujoco_rollouts"], 444)
        self.assertEqual(len(summary["per_run_summaries"]), 37)

        trial_lines = [ln for ln in trials_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(trial_lines), 444)

        expected_keys = {
            ("voi_ablation", "ABLATION_NO_VOI_GATE", "noisy_oblique"): 5,
            ("selective_transfer", "TRANSFER_COLD_START", "transfer_cold"): 5,
            ("selective_transfer", "TRANSFER_NAIVE_STATIC", "transfer_naive_static"): 5,
            ("selective_transfer", "TRANSFER_NAIVE_WITH_REV", "transfer_naive_rev"): 5,
            ("selective_transfer", "TRANSFER_SELECTIVE_SCOPE", "transfer_selective"): 5,
            ("multi_layout", "MULTI_B1_STANDARD_CBO", "cold_start"): 3,
            ("multi_layout", "MULTI_B2_STATIC_PRIOR_BO", "misleading"): 3,
            ("multi_layout", "MULTI_FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"): 3,
            ("multi_layout", "MULTI_FULL_AGENTIC_WEBAR_BBO", "misleading"): 3,
        }
        rows_by_key = {(row["block"], row["label"], row["regime"]): row for row in summary["rows"]}
        self.assertEqual(set(rows_by_key.keys()), set(expected_keys.keys()))
        self.assertFalse(any("B3" in lbl or "LLM" in lbl for _, lbl, _ in rows_by_key))

        for key, exp_runs in expected_keys.items():
            row = rows_by_key[key]
            self.assertEqual(row["runs"], exp_runs)
            for field in (
                "success_rate_pct",
                "mean_human_queries",
                "mean_human_sec",
                "verified_rate_pct",
                "mean_wall_sec",
            ):
                self.assertTrue(math.isfinite(float(row[field])))
            if row["mean_best_feasible_obj"] is not None:
                self.assertTrue(math.isfinite(float(row["mean_best_feasible_obj"])))

        self.assertEqual(rows_by_key[("voi_ablation", "ABLATION_NO_VOI_GATE", "noisy_oblique")]["success_count"], 5)
        self.assertEqual(rows_by_key[("selective_transfer", "TRANSFER_COLD_START", "transfer_cold")]["success_count"], 0)
        self.assertEqual(rows_by_key[("selective_transfer", "TRANSFER_NAIVE_STATIC", "transfer_naive_static")]["success_count"], 0)
        self.assertEqual(rows_by_key[("selective_transfer", "TRANSFER_SELECTIVE_SCOPE", "transfer_selective")]["success_count"], 5)
        self.assertEqual(rows_by_key[("multi_layout", "MULTI_B1_STANDARD_CBO", "cold_start")]["success_count"], 0)
        self.assertEqual(rows_by_key[("multi_layout", "MULTI_B2_STATIC_PRIOR_BO", "misleading")]["success_count"], 0)
        self.assertEqual(rows_by_key[("multi_layout", "MULTI_FULL_AGENTIC_WEBAR_BBO", "noisy_oblique")]["success_count"], 1)
        self.assertEqual(rows_by_key[("multi_layout", "MULTI_FULL_AGENTIC_WEBAR_BBO", "misleading")]["success_count"], 1)
        self.assertTrue(all(r["total_llm_tokens"] == 0 for r in summary["per_run_summaries"]))


class TestWebARPilotPrototype(unittest.TestCase):
    def test_calibration_sheet_svg_is_valid_a4_xml(self) -> None:
        import xml.etree.ElementTree as ET

        svg_path = ROOT / "web" / "webar_pilot" / "calibration_sheet_a4.svg"
        self.assertTrue(svg_path.is_file())
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        self.assertEqual(root.attrib.get("width"), "210mm")
        self.assertEqual(root.attrib.get("height"), "297mm")
        ids = {elem.attrib["id"] for elem in root.iter() if "id" in elem.attrib}
        for group_id in ("chessboard-8x6", "tube-ruler-strip", "tube-base-reticle", "scale-bar-100mm"):
            self.assertIn(group_id, ids)

    def test_webar_server_status_and_isolated_demo_vs_live_logging(self) -> None:
        from http.server import ThreadingHTTPServer
        import threading
        import urllib.request

        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from serve_webar_pilot import build_status_payload, make_handler, record_webar_ui_trial  # noqa: E402

        frozen_status = build_status_payload(ROOT / "experiments" / "pilot_1130")
        self.assertEqual(frozen_status["frozen_counts"]["total_mujoco_rollouts"], 1161)
        self.assertEqual(frozen_status["frozen_counts"]["open_source_projections_n"], 240)
        self.assertEqual(frozen_status["frozen_counts"]["camera_oblique_count"], 0)
        self.assertEqual(frozen_status["frozen_counts"]["python_surrogate_count"], 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pilot = Path(tmpdir)
            demo_res = record_webar_ui_trial(
                {
                    "trial_id": "demo_synthetic_01",
                    "true_height_mm": 105.0,
                    "system_est_height_mm": 102.5,
                    "human_time_sec": 2.4,
                    "action_taken": "initial",
                    "is_live_webcam": False,
                },
                pilot_dir=tmp_pilot,
            )
            self.assertEqual(demo_res["stored_target"], "webar_ui_demo_trials.jsonl")
            self.assertFalse((tmp_pilot / "pilot_trials.csv").exists())

            unconfirmed_res = record_webar_ui_trial(
                {
                    "trial_id": "demo_unconfirmed_cam_02",
                    "true_height_mm": 105.0,
                    "system_est_height_mm": 104.0,
                    "human_time_sec": 3.0,
                    "action_taken": "realign",
                    "is_live_webcam": True,
                    "confirm_physical_prop": False,
                },
                pilot_dir=tmp_pilot,
            )
            self.assertEqual(unconfirmed_res["stored_target"], "webar_ui_demo_trials.jsonl")
            self.assertFalse((tmp_pilot / "pilot_trials.csv").exists())

            live_res = record_webar_ui_trial(
                {
                    "trial_id": "live_cam_oblique_01",
                    "true_height_mm": 105.0,
                    "system_est_height_mm": 104.1,
                    "human_time_sec": 4.2,
                    "action_taken": "realign",
                    "is_live_webcam": True,
                    "confirm_physical_prop": True,
                    "nasa_tlx": {"mental": 5, "physical": 4, "temporal": 6},
                },
                pilot_dir=tmp_pilot,
            )
            self.assertEqual(live_res["stored_target"], "pilot_trials")
            self.assertEqual(live_res["source_backend"], "camera_oblique")
            self.assertAlmostEqual(live_res["record"]["abs_error_mm"], 0.9, places=4)

            handler_cls = make_handler(tmp_pilot, ROOT / "web" / "webar_pilot")
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("WebAR Agentic BBO", html)
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/calibration_sheet_a4.svg", timeout=5
                ) as resp:
                    self.assertIn("image/svg+xml", resp.headers.get("Content-Type", ""))
                    self.assertIn("chessboard-8x6", resp.read().decode("utf-8"))
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                    api_status = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(api_status["frozen_counts"]["camera_oblique_count"], 1)
                    self.assertEqual(api_status["frozen_counts"]["demo_trials_count"], 2)
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/trial",
                    data=json.dumps(
                        {
                            "trial_id": "http_demo_03",
                            "true_height_mm": 100.0,
                            "system_est_height_mm": 108.5,
                            "human_time_sec": 1.8,
                            "action_taken": "initial",
                            "interface_mode": "separated_view",
                            "is_live_webcam": False,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    post_res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(post_res["stored_target"], "webar_ui_demo_trials.jsonl")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_draft_1130_audit_passes_with_zero_errors(self) -> None:
        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from audit_draft_1130 import run_audit  # noqa: E402

        report = run_audit(ROOT)
        self.assertEqual(report["errors"], [], f"11/30 audit errors: {report['errors']}")
        self.assertTrue(report["ok"])
        self.assertEqual(report["summary"]["total_mujoco_rollouts"], 1161)


class TestRoboCOINDemoReplay(unittest.TestCase):
    def test_robocoin_demo_manifest_and_media_integrity(self) -> None:
        demo_dir = ROOT / "experiments" / "offline_video" / "robocoin_demo"
        manifest_path = demo_dir / "manifest.json"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest.get("split_role"), "demo_pilot_5ep")
        self.assertEqual(manifest.get("demo_episode_count"), 5)
        episodes = manifest.get("episodes", [])
        self.assertEqual([ep["episode_index"] for ep in episodes], [0, 17, 34, 51, 68])

        panel_path = demo_dir / manifest["panel_image"]
        self.assertTrue(panel_path.is_file() and panel_path.stat().st_size > 10_000)

        mp4_count = 0
        jpg_count = 0
        for ep in episodes:
            for view in ("chest", "head"):
                sha = ep["sha256_raw"][view]
                self.assertRegex(sha, r"^[0-9a-f]{64}$")
                mp4 = demo_dir / ep["videos"][view]
                self.assertTrue(mp4.is_file() and mp4.stat().st_size > 50_000, f"Missing MP4 {mp4}")
                mp4_count += 1
            for moment in ("pre_grasp", "approach_grasp", "post_place"):
                kf = ep["keyframes"][moment]
                self.assertGreaterEqual(kf["frame"], 0)
                self.assertLess(kf["frame"], ep["nb_frames"])
                for view in ("chest", "head"):
                    jpg = demo_dir / kf[view]
                    self.assertTrue(jpg.is_file() and jpg.stat().st_size > 1_000, f"Missing JPG {jpg}")
                    jpg_count += 1
        self.assertEqual(mp4_count, 10)
        self.assertEqual(jpg_count, 30)

    def test_robocoin_http_range_traversal_and_annotation_isolation(self) -> None:
        from http.server import ThreadingHTTPServer
        import threading
        import urllib.error
        import urllib.request

        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from serve_webar_pilot import build_robocoin_manifest_payload, make_handler  # noqa: E402

        real_manifest = build_robocoin_manifest_payload(
            ROOT / "experiments" / "offline_video" / "robocoin_demo"
        )
        self.assertTrue(real_manifest["available"])
        self.assertEqual(len(real_manifest["episodes"]), 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            tmp_pilot = tmp_root / "pilot"
            tmp_robo = tmp_root / "robo_demo"
            tmp_pilot.mkdir()
            tmp_robo.mkdir()
            (tmp_robo / "sample.mp4").write_bytes(b"0123456789abcdefghij")
            (tmp_robo / "manifest.json").write_text(
                (ROOT / "experiments" / "offline_video" / "robocoin_demo" / "manifest.json").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )

            handler_cls = make_handler(
                tmp_pilot,
                ROOT / "web" / "webar_pilot",
                robocoin_dir=tmp_robo,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/video_demo.html", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    self.assertIn("RoboCOIN", html)

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/robocoin/manifest", timeout=5) as resp:
                    m = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(m["available"])
                    self.assertEqual(m["demo_episode_count"], 5)

                range_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/robocoin-media/sample.mp4",
                    headers={"Range": "bytes=0-9"},
                )
                with urllib.request.urlopen(range_req, timeout=5) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(resp.headers.get("Accept-Ranges"), "bytes")
                    self.assertEqual(resp.headers.get("Content-Range"), "bytes 0-9/20")
                    self.assertEqual(resp.read(), b"0123456789")

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/robocoin-media/..%2F..%2Fpaper%2Flatex%2Fmain.tex",
                        timeout=5,
                    )
                self.assertIn(ctx.exception.code, (403, 404))
                ctx.exception.close()

                post_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/robocoin/annotations",
                    data=json.dumps(
                        {
                            "annotation_id": "test_robo_ann_01",
                            "episode_id": "ep000000",
                            "view": "chest",
                            "moment": "approach_grasp",
                            "frame_index": 225,
                            "time_sec": 7.5,
                            "tube_id": "tube_left_15ml",
                            "source_slot_id": "rack_r0_c0",
                            "target_slot_id": "rack_r0_c1",
                            "barrel_top_px": [200, 120],
                            "barrel_bottom_px": [200, 320],
                            "grasp_point_px": [200, 170],
                            "target_slot_px": [340, 290],
                            "occlusion_flag": "partial_gripper",
                            "verifiability_status": "verifiable",
                            "head_view_verified": True,
                            "human_time_sec": 4.5,
                            "click_count": 4,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(post_req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(res["stored_target"], "annotations_demo.jsonl")
                    self.assertAlmostEqual(res["record"]["normalized_barrel_height"], 0.75, places=4)

                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/robocoin/annotations", timeout=5
                ) as resp:
                    listed = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(listed["count"], 1)

                self.assertTrue((tmp_robo / "annotations_demo.jsonl").is_file())
                self.assertFalse((tmp_pilot / "pilot_trials.csv").exists())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_formal10_split_and_summarizer_pipeline(self) -> None:
        from http.server import ThreadingHTTPServer
        import shutil
        import threading
        import urllib.request

        scripts_dir = ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from serve_webar_pilot import make_handler  # noqa: E402
        from summarize_robocoin_annotations import summarize_robocoin_split  # noqa: E402

        formal_dir = ROOT / "experiments" / "offline_video" / "robocoin_formal10"
        manifest_path = formal_dir / "manifest.json"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("split_role"), "formal_10ep_unseen")
        self.assertEqual(manifest.get("demo_episode_count"), 10)
        ep_indices = [ep["episode_index"] for ep in manifest.get("episodes", [])]
        self.assertEqual(ep_indices, [3, 9, 14, 21, 27, 33, 40, 46, 55, 62])
        self.assertEqual(set(ep_indices) & {0, 17, 34, 51, 68}, set())

        panel = formal_dir / manifest["panel_image"]
        self.assertTrue(panel.is_file() and panel.stat().st_size > 10_000)
        mp4_cnt, jpg_cnt = 0, 0
        for ep in manifest["episodes"]:
            for view in ("chest", "head"):
                self.assertRegex(ep["sha256_raw"][view], r"^[0-9a-f]{64}$")
                mp4 = formal_dir / ep["videos"][view]
                self.assertTrue(mp4.is_file() and mp4.stat().st_size > 50_000)
                mp4_cnt += 1
            for moment in ("pre_grasp", "approach_grasp", "post_place"):
                kf = ep["keyframes"][moment]
                for view in ("chest", "head"):
                    jpg = formal_dir / kf[view]
                    self.assertTrue(jpg.is_file() and jpg.stat().st_size > 1_000)
                    jpg_cnt += 1
        self.assertEqual(mp4_cnt, 20)
        self.assertEqual(jpg_cnt, 60)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            tmp_pilot = tmp_root / "pilot"
            tmp_demo5 = tmp_root / "demo5"
            tmp_f10 = tmp_root / "formal10"
            tmp_pilot.mkdir()
            tmp_demo5.mkdir()
            tmp_f10.mkdir()
            # Copy manifest + one episode keyframe pair for real summarizer test without mutating repo
            (tmp_demo5 / "manifest.json").write_text(
                (ROOT / "experiments" / "offline_video" / "robocoin_demo" / "manifest.json").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            (tmp_f10 / "manifest.json").write_text(
                manifest_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            ep0 = manifest["episodes"][0]
            for moment in ("pre_grasp", "post_place"):
                for view in ("chest", "head"):
                    src_img = formal_dir / ep0["keyframes"][moment][view]
                    dst_img = tmp_f10 / ep0["keyframes"][moment][view]
                    dst_img.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_img, dst_img)

            handler_cls = make_handler(
                tmp_pilot,
                ROOT / "web" / "webar_pilot",
                robocoin_dir=tmp_demo5,
                formal10_dir=tmp_f10,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/robocoin/manifest?split=formal10", timeout=5
                ) as resp:
                    fm = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(fm["split"], "formal10")
                    self.assertEqual(fm["demo_episode_count"], 10)

                kf_rel = ep0["keyframes"]["pre_grasp"]["chest"]
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/robocoin-media/formal10/{kf_rel}", timeout=5
                ) as resp:
                    self.assertEqual(resp.headers.get("Content-Type"), "image/jpeg")
                    self.assertGreater(len(resp.read()), 1000)

                post_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/robocoin/annotations?split=formal10",
                    data=json.dumps(
                        {
                            "annotation_id": "test_f10_01",
                            "episode_id": ep0["episode_id"],
                            "view": "chest",
                            "moment": "pre_grasp",
                            "frame_index": ep0["keyframes"]["pre_grasp"]["frame"],
                            "time_sec": ep0["keyframes"]["pre_grasp"]["time_sec"],
                            "tube_id": "tube_left_15ml",
                            "source_slot_id": "rack_r0_c0",
                            "target_slot_id": "rack_r0_c1",
                            "barrel_top_px": [250, 220],
                            "barrel_bottom_px": [265, 340],
                            "grasp_point_px": [255, 260],
                            "target_slot_px": [340, 290],
                            "occlusion_flag": "none",
                            "verifiability_status": "verifiable",
                            "head_view_verified": True,
                            "human_time_sec": 3.2,
                            "click_count": 4,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(post_req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(res["stored_target"], "annotations_formal10.jsonl")
                    self.assertEqual(res["record"]["split_role"], "formal_10ep_unseen")

                duplicate = dict(res["record"], barrel_top_px=None, click_count=0,
                                 normalized_barrel_height=None)
                with (tmp_f10 / "annotations_formal10.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(duplicate) + "\n")
                summary = summarize_robocoin_split(tmp_f10)
                self.assertEqual(summary["total_annotations"], 2)
                self.assertEqual(summary["analyzed_annotations"], 1)
                self.assertEqual(summary["incomplete_saved_rows"], 1)
                self.assertEqual(summary["annotated_episodes_count"], 1)
                self.assertTrue((tmp_f10 / "replay_annotated_figure.jpg").is_file())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


class TestRouteAValidation(unittest.TestCase):
    def test_js_aruco_pnp_oblique_synthetic_recovery(self) -> None:
        import shutil
        import subprocess

        node_bin = shutil.which("node") or "/usr/bin/node"
        self.assertTrue(Path(node_bin).exists(), f"Node binary not found at {node_bin}")
        aruco_js = ROOT / "web" / "webar_pilot" / "aruco_pnp.js"
        js_probe = r"""
const assert = require("assert");
const mod = require(process.argv[1]);

const W = 840, H = 540, FOVY = 50.0;
const K = mod.makeIntrinsics(W, H, FOVY);

// Camera placed obliquely: 310 mm back-right, ~34 deg elevation looking at (0, 0, 50 mm)
const Cw = [145.0, -295.0, 225.0];
const target = [0.0, 0.0, 45.0];
function norm(v) {
  const n = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / n, v[1] / n, v[2] / n];
}
function cross(a, b) {
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}
const zCam = norm([target[0] - Cw[0], target[1] - Cw[1], target[2] - Cw[2]]);
const upWorld = [0.0, 0.0, 1.0];
const xCam = norm(cross(zCam, upWorld));
const yCam = cross(zCam, xCam);
const R = [xCam, yCam, zCam];
const t = [
  -(R[0][0]*Cw[0] + R[0][1]*Cw[1] + R[0][2]*Cw[2]),
  -(R[1][0]*Cw[0] + R[1][1]*Cw[1] + R[1][2]*Cw[2]),
  -(R[2][0]*Cw[0] + R[2][1]*Cw[1] + R[2][2]*Cw[2]),
];
const gtPose = { R, t, K, camWorldMm: Cw };

function project(p) {
  return mod.projectWorldPoint(gtPose, p);
}
function bitGrid(id) {
  const [b0, b1] = mod.DICT_4X4_50_TOP4[id];
  const bits = [];
  for (let i = 0; i < 8; i++) bits.push((b0 >> (7 - i)) & 1);
  for (let i = 0; i < 8; i++) bits.push((b1 >> (7 - i)) & 1);
  return bits;
}

// Rasterize clean oblique view of the 4 planar A4 DICT_4X4_50 markers onto 840x540 RGBA
const rgba = new Uint8ClampedArray(W * H * 4);
for (let i = 0; i < W * H; i++) {
  rgba[i*4] = 242; rgba[i*4+1] = 242; rgba[i*4+2] = 242; rgba[i*4+3] = 255;
}

function homographyFromQuad(src, dst) {
  // Exact bilinear rasterizer uses inverse planar homography from world marker coords directly!
}

// Direct world-plane raycast rasterizer for each pixel: intersect camera ray with Z=0 table plane
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const dc = [(x - K.cx) / K.fx, (y - K.cy) / K.fy, 1.0];
    const dw = [
      R[0][0]*dc[0] + R[1][0]*dc[1] + R[2][0]*dc[2],
      R[0][1]*dc[0] + R[1][1]*dc[1] + R[2][1]*dc[2],
      R[0][2]*dc[0] + R[1][2]*dc[1] + R[2][2]*dc[2],
    ];
    if (dw[2] >= -1e-6) continue;
    const s = -Cw[2] / dw[2];
    if (s <= 0) continue;
    const Xw = Cw[0] + s * dw[0];
    const Yw = Cw[1] + s * dw[1];
    for (const id of [0, 1, 2, 3]) {
      const [mx, my] = mod.BOARD_MARKER_CENTERS[id];
      const half = mod.MARKER_HALF_MM;
      const lx = Xw - (mx - half);
      const ly = (my + half) - Yw;
      if (lx >= 0 && lx <= 2*half && ly >= 0 && ly <= 2*half) {
        const cellX = Math.min(5, Math.floor((lx / (2*half)) * 6));
        const cellY = Math.min(5, Math.floor((ly / (2*half)) * 6));
        let val = 0;
        if (cellX >= 1 && cellX <= 4 && cellY >= 1 && cellY <= 4) {
          const bits = bitGrid(id);
          val = bits[(cellY - 1) * 4 + (cellX - 1)] ? 245 : 15;
        } else {
          val = 15;
        }
        const off = (y * W + x) * 4;
        rgba[off] = val; rgba[off+1] = val; rgba[off+2] = val;
      }
    }
  }
}

const dets = mod.detectArucoMarkers(rgba, W, H);
assert.strictEqual(dets.length, 4, `Expected 4 detected markers, got ${dets.length}`);
assert.deepStrictEqual(dets.map((d) => d.id), [0, 1, 2, 3]);

const pose = mod.solvePlanarPnP(dets, W, H, FOVY);
assert(pose !== null, "solvePlanarPnP returned null");
assert(pose.reprojRmsPx < 1.5, `Expected PnP RMS < 1.5 px, got ${pose.reprojRmsPx}`);

const idealMarkers = [0, 1, 2, 3].map(id => ({ id, corners: mod.getMarkerWorldCorners(id).map(project) }));
assert.strictEqual(mod.holdoutMarkerResidual(idealMarkers.slice(0, 3), W, H, FOVY), null);
assert(mod.holdoutMarkerResidual(idealMarkers, W, H, FOVY).rms_px < 1e-6);
idealMarkers[3].corners = idealMarkers[3].corners.map(([u, v]) => [u + 4, v + 3]);
assert(Math.abs(mod.holdoutMarkerResidual(idealMarkers, W, H, FOVY).rms_px - 5) < 1e-6);

// Pick a true 3D point on the front cylinder wall facing the camera at height Z = 100.0 mm
const radialDir = norm([Cw[0], Cw[1], 0.0]);
const trueHeightMm = 100.0;
const frontWallPt = [14.0 * radialDir[0], 14.0 * radialDir[1], trueHeightMm];
const uv = project(frontWallPt);
assert(uv !== null, "Failed projecting front wall point");

const rec = mod.projectClickToTubeHeight(pose, uv[0], uv[1], 14.0);
assert(rec !== null && rec.hitCylinder, "Expected ray-cylinder intersection");
const errMm = Math.abs(rec.cylinderMm - trueHeightMm);
assert(errMm < 1.5, `Expected cylinder height recovery err < 1.5 mm, got ${errMm} mm (est=${rec.cylinderMm})`);
assert(rec.cylinderMm - rec.planarAxisMm > 3.0, "Expected downward-oblique planar axis to underestimate front wall by > 3.0 mm");
console.log(JSON.stringify({ detIds: dets.map((d) => d.id), reprojRmsPx: pose.reprojRmsPx, elevDeg: pose.elevDeg, estCylMm: rec.cylinderMm, estPlanarMm: rec.planarAxisMm, errMm }));
"""
        proc = subprocess.run(
            [node_bin, "-e", js_probe, str(aruco_js)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node ArUco PnP check failed: {proc.stderr}\n{proc.stdout}")
        summary = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(summary["detIds"], [0, 1, 2, 3])
        self.assertLess(summary["reprojRmsPx"], 1.5)
        self.assertLess(summary["errMm"], 1.5)

    def test_route_a_camera_oblique_endpoint_and_isolation(self) -> None:
        from http.server import ThreadingHTTPServer
        import threading
        import urllib.error
        import urllib.request

        sys.path.insert(0, str(ROOT / "scripts"))
        from serve_webar_pilot import make_handler  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pilot_dir = tmp_path / "pilot"
            cam_dir = tmp_path / "route_a_cam"
            init_pilot_log_files(pilot_dir / "pilot_trials.csv", pilot_dir / "pilot_trials.jsonl")

            handler_cls = make_handler(
                pilot_dir=pilot_dir,
                web_dir=ROOT / "web" / "webar_pilot",
                robocoin_dir=ROOT / "experiments" / "offline_video" / "robocoin_demo5",
                route_a_cam_dir=cam_dir,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{port}"
                # Reject non-live webcam submission
                bad_req = urllib.request.Request(
                    f"{base_url}/api/route-a/camera-oblique",
                    data=json.dumps(
                        {
                            "is_live_webcam": False,
                            "marker_id_count": 4,
                            "view_tag": "oblique_30deg",
                            "pnp_reproj_err_px": 0.9,
                            "h_true_mm": 100.0,
                            "h_sys_mm": 100.5,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx_err.exception.code, 400)

                # Accept live physical webcam capture
                good_req = urllib.request.Request(
                    f"{base_url}/api/route-a/camera-oblique",
                    data=json.dumps(
                        {
                            "is_live_webcam": True,
                            "marker_id_count": 4,
                            "view_tag": "oblique_45deg",
                            "pnp_reproj_err_px": 1.12,
                            "h_true_mm": 105.0,
                            "h_sys_mm": 103.8,
                            "elev_deg": 44.5,
                            "click_px": [420.5, 210.0],
                            "frame_size_px": [840, 472],
                            "fovy_deg": 50.0,
                            "cylinder_mm": 103.8,
                            "planar_mm": 111.2,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(good_req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(res["stored_target"], "camera_oblique_trials.jsonl")
                self.assertEqual(res["record"]["source_backend"], "camera_oblique")
                self.assertAlmostEqual(res["record"]["delta_click_mm"], -1.2, places=3)
                self.assertEqual(res["record"]["click_px"], [420.5, 210.0])
                self.assertEqual(res["record"]["frame_size_px"], [840, 472])

                def post_capture(payload):
                    request = urllib.request.Request(
                        f"{base_url}/api/route-a/camera-oblique",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"}, method="POST",
                    )
                    with urllib.request.urlopen(request, timeout=5) as response:
                        return json.load(response)

                failed = {
                    "is_live_webcam": True, "marker_id_count": 0, "failure_reason": "no_markers",
                    "timestamp": "2026-11-25T00:00:00Z", "view_tag": "oblique_45deg",
                    "capture_id": "42af6047-6040-4456-b931-c40056d855e0", "click_px": [20, 30],
                    "frame_size_px": [840, 472], "source_size_px": [1280, 720], "fovy_deg": 50,
                    "markers": [], "pose": None,
                }
                saved = post_capture(failed)
                self.assertEqual(saved["stored_target"], "camera_oblique_failed_attempts.jsonl")
                self.assertEqual(post_capture(failed), saved)
                self.assertNotIn("h_sys_mm", saved["record"])
                with self.assertRaises(urllib.error.HTTPError):
                    post_capture({**failed, "view_tag": "oblique_15deg"})
                with self.assertRaises(urllib.error.HTTPError):
                    post_capture({**failed, "is_live_webcam": "false"})

                with urllib.request.urlopen(f"{base_url}/api/route-a/camera-oblique", timeout=5) as gresp:
                    lst = json.loads(gresp.read().decode("utf-8"))
                self.assertEqual(lst["count"], 1)
                self.assertEqual(lst["failed_count"], 1)
                self.assertEqual(lst["failed_attempts"], [saved["record"]])
                self.assertEqual(len(read_pilot_trials_csv(pilot_dir / "pilot_trials.csv")), 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_analyze_camera_oblique_and_svg_and_smoke(self) -> None:
        import subprocess
        import xml.etree.ElementTree as ET

        svg_text = (ROOT / "web" / "webar_pilot" / "calibration_sheet_a4.svg").read_text(encoding="utf-8")
        ET.fromstring(svg_text)
        for req_id in ("aruco-board-4x4", "chessboard-8x6", "tube-ruler-strip", "tube-base-reticle", "scale-bar-100mm"):
            self.assertIn(req_id, svg_text)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            jsonl_path = tmp_path / "camera_oblique_trials.jsonl"
            rows = [
                {"view_tag": "oblique_30deg", "pnp_reproj_err_px": 0.85, "h_true_mm": 100.0, "h_sys_mm": 100.9, "delta_click_mm": 0.9, "marker_id_count": 4},
                {"view_tag": "oblique_30deg", "pnp_reproj_err_px": 1.15, "h_true_mm": 90.0, "h_sys_mm": 88.7, "delta_click_mm": -1.3, "marker_id_count": 4},
                {"view_tag": "oblique_45deg", "pnp_reproj_err_px": 0.92, "h_true_mm": 110.0, "h_sys_mm": 114.2, "delta_click_mm": 4.2, "marker_id_count": 3},
                {"view_tag": "oblique_45deg", "pnp_reproj_err_px": 2.85, "h_true_mm": 95.0, "h_sys_mm": 98.4, "delta_click_mm": 3.4, "marker_id_count": 2},
                {"view_tag": "oblique_30deg", "pnp_reproj_err_px": 1.40, "h_true_mm": 120.0, "h_sys_mm": 118.9, "delta_click_mm": -1.1, "marker_id_count": 4},
            ]
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            (tmp_path / "camera_oblique_failed_attempts.jsonl").write_text(
                json.dumps({"view_tag": "oblique_15deg", "failure_reason": "no_markers"}) + "\n",
                encoding="utf-8",
            )

            venv_py = ROOT / "third_party" / ".venv_autobio" / "bin" / "python"
            if venv_py.exists():
                out_dir = tmp_path / "analysis"
                proc = subprocess.run(
                    [str(venv_py), str(ROOT / "scripts" / "analyze_camera_oblique.py"), "--input", str(jsonl_path), "--out-dir", str(out_dir)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                report = json.loads((out_dir / "camera_oblique_analysis.json").read_text(encoding="utf-8"))
                self.assertEqual(report["overall"]["n"], 5)
                self.assertEqual(report["capture_counts"]["recorded_failures"], 1)
                self.assertEqual(report["capture_counts"]["by_view_tag"]["oblique_15deg"], {"measured": 0, "recorded_failures": 1})
                self.assertEqual(len(report["false_negatives"]), 1)
                self.assertTrue((out_dir / "pnp_reproj_vs_delta_click.png").is_file())

    def test_guardrailed_hybrid_policy_gating_and_fallback(self) -> None:
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        from run_qwen_guardrailed_hybrid import (  # noqa: E402
            GuardrailedQwenRecoveryPolicy,
            hybrid_run_metrics,
        )

        seen_states: list[dict] = []

        def fake_llm(gated_state: dict) -> dict:
            seen_states.append(gated_state)
            if "EXPLORE" in gated_state["allowed_actions"]:
                return {"action": "EXPLORE", "usage": {"prompt_tokens": 100, "completion_tokens": 4}}
            return {"action": "REPICK", "usage": {"prompt_tokens": 110, "completion_tokens": 5}}

        policy = GuardrailedQwenRecoveryPolicy(
            base_url="http://127.0.0.1:8001/v1",
            key_file=Path("/nonexistent"),
            expected_fingerprint="mock-fp",
            llm_callable=fake_llm,
        )

        # 1. Infeasible + >=2 recovery ops -> strips EXPLORE before calling LLM arbiter
        a1 = policy(
            {
                "trial_index": 4,
                "remaining_rollouts": 9,
                "remaining_queries": 2,
                "grounding_residual_mm": 1.8,
                "bottleneck_stage": "grasp",
                "has_feasible_candidate": False,
                "recent_rollouts": [],
                "allowed_actions": ["EXPLORE", "REALIGN", "REPICK"],
            }
        )
        self.assertEqual(a1, "REPICK")
        self.assertEqual(seen_states[-1]["allowed_actions"], ["REALIGN", "REPICK"])
        self.assertEqual(policy.decisions[-1]["decision_source"], "qwen_guardrailed_arbiter")

        # 2. Infeasible + only 1 recovery op -> deterministic complementary fallback (0 LLM calls)
        n_calls_before = len(seen_states)
        a2 = policy(
            {
                "trial_index": 7,
                "remaining_rollouts": 6,
                "remaining_queries": 1,
                "grounding_residual_mm": 1.8,
                "bottleneck_stage": "grasp",
                "has_feasible_candidate": False,
                "recent_rollouts": [],
                "allowed_actions": ["EXPLORE", "REALIGN"],
            }
        )
        self.assertEqual(a2, "REALIGN")
        self.assertEqual(len(seen_states), n_calls_before)
        self.assertEqual(policy.decisions[-1]["decision_source"], "guardrail_complementary_fallback")

        # 3. Feasible candidate already exists -> keeps EXPLORE for query vs objective tradeoff
        a3 = policy(
            {
                "trial_index": 9,
                "remaining_rollouts": 4,
                "remaining_queries": 1,
                "grounding_residual_mm": 1.4,
                "bottleneck_stage": "insert",
                "has_feasible_candidate": True,
                "recent_rollouts": [],
                "allowed_actions": ["EXPLORE", "REPICK"],
            }
        )
        self.assertEqual(a3, "EXPLORE")
        self.assertEqual(seen_states[-1]["allowed_actions"], ["EXPLORE", "REPICK"])
        self.assertEqual(policy.decisions[-1]["decision_source"], "qwen_feasible_tradeoff")

        metrics = hybrid_run_metrics(policy.decisions)
        self.assertEqual(metrics["decision_points"], 3)
        self.assertEqual(metrics["llm_calls"], 2)
        self.assertEqual(metrics["guardrail_fallbacks"], 1)
        self.assertEqual(metrics["guardrail_arbiter_calls"], 1)
        self.assertEqual(metrics["feasible_tradeoff_calls"], 1)
        self.assertEqual(metrics["model_prompt_tokens"], 210)
        self.assertEqual(metrics["model_completion_tokens"], 9)


class DiagnosticAgentTests(unittest.TestCase):
    def test_assert_no_oracle_leak_rejects_forbidden_keys(self) -> None:
        from webar_bbo.diagnostic_agent import assert_no_oracle_leak

        clean_state = {
            "trial_index": 4,
            "grounding_residual_mm": 2.1,
            "recent_rollouts": [{"t": 3, "op": "EXPLORE", "physical_cues": ["NOMINAL_TELEMETRY"]}],
        }
        assert_no_oracle_leak(clean_state)

        for key in ("is_drifted", "is_good_suggestion", "is_false_positive", "is_false_negative"):
            with self.assertRaises(AssertionError):
                assert_no_oracle_leak({key: True})
            with self.assertRaises(AssertionError):
                assert_no_oracle_leak({"recent_rollouts": [{"nested": {key: False}}]})

    def test_apply_bound_overrides_clamps_and_enforces_min_span(self) -> None:
        from webar_bbo.diagnostic_agent import apply_bound_overrides
        from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES

        base = {p: tuple(PARAM_BOUNDS[p]) for p in PARAM_NAMES}
        out = apply_bound_overrides(
            base,
            [
                # inverted & slightly out-of-range
                {"param": "grip_width", "low": 0.050, "high": 0.001},
                # collapsed point near upper limit -> must widen to >= 12% of global span
                {"param": "pre_place_height", "low": 0.249, "high": 0.250},
                # unknown param ignored cleanly
                {"param": "nonexistent_param", "low": 0.0, "high": 1.0},
            ],
        )
        for p in PARAM_NAMES:
            glo, ghi = PARAM_BOUNDS[p]
            lo, hi = out[p]
            self.assertGreaterEqual(lo, glo)
            self.assertLessEqual(hi, ghi)
            self.assertGreaterEqual(hi - lo + 1e-9, 0.12 * (ghi - glo))

    def test_select_farthest_anchor_respects_bounds_and_avoids_failures(self) -> None:
        import random
        from webar_bbo.diagnostic_agent import select_farthest_anchor
        from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES

        bounds = {p: tuple(PARAM_BOUNDS[p]) for p in PARAM_NAMES}
        bounds["grip_width"] = (0.010, 0.020)
        failed = [[0.1] * len(PARAM_NAMES), [0.15] * len(PARAM_NAMES)]
        rng = random.Random(42)
        anchor = select_farthest_anchor(failed, bounds, rng, n_probe=64)
        self.assertEqual(len(anchor), len(PARAM_NAMES))

        gw_idx = PARAM_NAMES.index("grip_width")
        glo, ghi = PARAM_BOUNDS["grip_width"]
        u_lo = (0.010 - glo) / (ghi - glo)
        u_hi = (0.020 - glo) / (ghi - glo)
        self.assertGreaterEqual(anchor[gw_idx], u_lo - 1e-9)
        self.assertLessEqual(anchor[gw_idx], u_hi + 1e-9)

        d_min = min(sum((anchor[i] - fp[i]) ** 2 for i in range(len(PARAM_NAMES))) for fp in failed)
        self.assertGreater(d_min, 0.5)

    def test_extract_physical_cues_from_50hz_telemetry(self) -> None:
        from webar_bbo.diagnostic_agent import extract_physical_cues

        air_grasp = {
            "scalars": {"lift_rise_mm": 0.3, "lift_in_hand_slip_mm": 90.0},
            "stage_peaks": {"lift": {"peak_gripper_normal_N": 0.2}},
        }
        cues_air = extract_physical_cues("grasp", air_grasp)
        self.assertTrue(any("NO_GRIP_CONTACT_AIR_GRASP" in c for c in cues_air))
        self.assertFalse(any("IN_HAND_LIFT_SLIP" in c for c in cues_air))

        low_lift = {
            "scalars": {"lift_rise_mm": 55.0},
            "stage_peaks": {"lift": {"peak_gripper_normal_N": 95.0}},
        }
        cues_low = extract_physical_cues("lift", low_lift)
        self.assertTrue(any("GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW" in c for c in cues_low))

        barrier_and_lift = {
            "scalars": {"lift_rise_mm": 84.0},
            "stage_peaks": {
                "lift": {"peak_gripper_normal_N": 76.5},
                "transport": {"peak_barrier_contact_N": 22.1},
            },
        }
        cues_b = extract_physical_cues("transport", barrier_and_lift)
        self.assertTrue(any("SOLID_GRASP_AND_LIFT" in c for c in cues_b))
        self.assertTrue(any("BARRIER_COLLISION" in c for c in cues_b))

        shear_ins = {
            "scalars": {
                "lift_rise_mm": 82.0,
                "trans_end_slip_mm": 9.4,
                "trans_horiz_err_mm": 6.2,
            },
            "stage_peaks": {
                "lift": {"peak_gripper_normal_N": 80.0},
                "transport": {"peak_gripper_tangent_N": 71.0, "peak_barrier_contact_N": 0.0},
            },
        }
        self.assertTrue(
            any("TRANSPORT_SHEAR_SLIP_BEFORE_INSERT" in c for c in extract_physical_cues("insert", shear_ins))
        )

    def test_diagnostic_policy_mocked_schema_downgrade_and_http_fallback(self) -> None:
        import json
        import urllib.error
        from webar_bbo.diagnostic_agent import DiagnosticAgenticPolicy
        from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES

        calls = {"n": 0}

        def mock_transport(url: str, body: dict, headers: dict, timeout: float) -> dict:
            del url, headers, timeout
            calls["n"] += 1
            if calls["n"] == 1:
                payload = {
                    "physical_diagnosis": "TRANSPORT_SHEAR_TO_INSERT_MISS",
                    "action": "REPICK",
                    "target_stage": "insert",  # not in allowed_repick_stages -> must downgrade stage
                    "bound_adjustments": [{"param": "lift_speed", "low": 0.06, "high": 0.25}],
                    "focus_params": ["lift_speed", "grip_width"],
                    "anchor_mode": "best_stage_progress",
                    "rationale": "transport slip caused insert fail",
                }
                return {
                    "usage": {"prompt_tokens": 310, "completion_tokens": 55},
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                }
            raise urllib.error.URLError("simulated outage")

        policy = DiagnosticAgenticPolicy(base_urls=("http://mock/v1",), transport=mock_transport)
        state = {
            "trial_index": 5,
            "remaining_rollouts": 8,
            "remaining_queries": 1,
            "grounding_residual_mm": 1.6,
            "bottleneck_stage": "insert",
            "has_feasible_candidate": False,
            "allowed_actions": ["EXPLORE", "REFINE_BO_REGION", "REPICK"],
            "allowed_repick_stages": ["transport"],
            "active_bounds": {p: list(PARAM_BOUNDS[p]) for p in PARAM_NAMES},
            "recent_rollouts": [
                {
                    "t": 4,
                    "op": "EXPLORE",
                    "physical_cues": ["BARRIER_COLLISION:18.0N"],
                }
            ],
        }
        d1 = policy.decide(state)
        self.assertFalse(d1["_used_fallback"])
        self.assertTrue(d1["_downgraded"])
        self.assertEqual(d1["action"], "REPICK")
        self.assertEqual(d1["target_stage"], "transport")

        d2 = policy.decide(state)
        self.assertTrue(d2["_used_fallback"])
        self.assertEqual(d2["action"], "REPICK")
        self.assertEqual(d2["target_stage"], "transport")

        st = policy.stats()
        self.assertEqual(st["calls"], 2)
        self.assertEqual(st["downgrade_count"], 1)
        self.assertEqual(st["fallback_count"], 1)
        self.assertEqual(st["api_error_count"], 1)
        self.assertEqual(st["prompt_tokens"], 310)
        self.assertEqual(st["completion_tokens"], 55)

    def test_build_action_schema_constrains_action_and_target_stage(self) -> None:
        from webar_bbo.diagnostic_agent import build_action_schema

        s_tier1 = build_action_schema(
            {
                "allowed_actions": ["REALIGN", "REPICK"],
                "allowed_repick_stages": ["grasp", "lift", "insert"],
            }
        )
        self.assertEqual(s_tier1["properties"]["action"]["enum"], ["REALIGN", "REPICK"])
        self.assertEqual(
            s_tier1["properties"]["target_stage"]["enum"],
            ["none", "grasp", "lift", "insert"],
        )

        s_tier2 = build_action_schema(
            {
                "allowed_actions": ["REFINE_BO_REGION", "EXPLORE"],
                "allowed_repick_stages": ["transport"],
            }
        )
        self.assertEqual(
            s_tier2["properties"]["action"]["enum"],
            ["REFINE_BO_REGION", "EXPLORE"],
        )
        self.assertEqual(s_tier2["properties"]["target_stage"]["enum"], ["none"])


if __name__ == "__main__":
    unittest.main()
