"""Unit and integration tests for the 6-module offline replay engine, B1-B4 baselines, and Full Method."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_ns.contracts import MethodId, RepairTier  # noqa: E402
from webar_ns.dependency_index import compute_four_tuple_dirty_map  # noqa: E402
from webar_ns.event_log import JsonlEventLogger, ReplayRunner, summarize_records  # noqa: E402
from webar_ns.protocol import (  # noqa: E402
    CapState,
    EventType,
    PredicateExpr,
    PredicateName,
    ReplayEvent,
    ReplayScenario,
    SelectionPolicy,
    StateSource,
)
from webar_ns.repair_engine import (  # noqa: E402
    AblationConfig,
    DeterministicMockLLMAdapter,
    create_backend,
)
from webar_ns.scene_registry import apply_event  # noqa: E402
from webar_ns.skill_executor import execute_skill_step  # noqa: E402
from webar_ns.task_dsl import build_canonical_program, find_fragment  # noqa: E402


def _load_sample_scenario() -> ReplayScenario:
    raw = json.loads(
        (ROOT / "examples" / "replay_scenario_sample.json").read_text(encoding="utf-8")
    )
    return ReplayScenario.from_dict(raw)


class TestReplayEngineEndToEnd(unittest.TestCase):
    def test_sample_scenario_all_five_methods_and_expected_tiers(self) -> None:
        scenario = _load_sample_scenario()
        backends = [
            create_backend(MethodId.B1_PARAM_BT),
            create_backend(MethodId.B2_EVENT_FULL_REPLAN, llm=DeterministicMockLLMAdapter()),
            create_backend(MethodId.B3_PLAIN_SEMANTIC_CACHE, llm=DeterministicMockLLMAdapter()),
            create_backend(MethodId.B4_INCREMENTAL_CAUSAL_REPAIR, llm=DeterministicMockLLMAdapter()),
            create_backend(MethodId.FULL_DEPENDENCY_AWARE_NS, llm=DeterministicMockLLMAdapter()),
        ]
        records = ReplayRunner.run_scenario(scenario, backends)
        self.assertEqual(len(records), 5 * len(scenario.events))

        by_method: dict[str, list] = {}
        for rec in records:
            by_method.setdefault(rec.method_id.value, []).append(rec)

        # Full method must match every expected tier in replay_scenario_sample.json
        full_recs = by_method[MethodId.FULL_DEPENDENCY_AWARE_NS.value]
        for ev, rec in zip(scenario.events, full_recs):
            expected_tier = scenario.expected_behaviors[ev.event_id]
            self.assertEqual(
                rec.tier_used.value,
                expected_tier,
                f"Event {ev.event_id} produced {rec.tier_used.value}, expected {expected_tier}",
            )
            self.assertTrue(rec.quality.task_completed)
            self.assertFalse(rec.quality.stale_constraint_used)

        # B1 must fail on structural revision while using 0 LLM tokens
        b1_recs = by_method[MethodId.B1_PARAM_BT.value]
        self.assertEqual(b1_recs[4].tier_used, RepairTier.UNSUPPORTED_FAIL)
        self.assertFalse(b1_recs[4].quality.task_completed)
        self.assertEqual(sum(r.cost.total_tokens for r in b1_recs), 0)

        # Full method uses strictly fewer LLM calls and tokens than B4, B3, and B2
        summary = summarize_records(records)
        full_sum = summary[MethodId.FULL_DEPENDENCY_AWARE_NS.value]
        b4_sum = summary[MethodId.B4_INCREMENTAL_CAUSAL_REPAIR.value]
        b3_sum = summary[MethodId.B3_PLAIN_SEMANTIC_CACHE.value]
        b2_sum = summary[MethodId.B2_EVENT_FULL_REPLAN.value]

        self.assertLess(full_sum["total_llm_calls"], b4_sum["total_llm_calls"])
        self.assertLess(full_sum["total_tokens"], b4_sum["total_tokens"])
        self.assertLess(full_sum["total_tokens"], b3_sum["total_tokens"])
        self.assertLess(full_sum["total_tokens"], b2_sum["total_tokens"])

    def test_satisficing_vs_optimal_order_slot_free(self) -> None:
        scenario = _load_sample_scenario()
        ev_slot_free = scenario.events[2]  # frees RackOut.B1 while RackOut.B2 is bound

        # 1. Satisficing: keeps RackOut.B2 at TIER1_PARAM_GEOM_UPDATE (0 rebind, 0 LLM)
        full_sat = create_backend(MethodId.FULL_DEPENDENCY_AWARE_NS)
        prog_sat = build_canonical_program(scenario.initial_world, scenario.initial_instructions)
        out_sat = full_sat.handle_event(
            scenario.initial_world, prog_sat, scenario.initial_instructions, ev_slot_free
        )
        self.assertEqual(out_sat.tier_used, RepairTier.TIER1_PARAM_GEOM_UPDATE)
        self.assertEqual(out_sat.rebound_roles, {})
        self.assertEqual(out_sat.cost.llm_calls, 0)

        # 2. Optimal order: rebinds from RackOut.B2 to newly freed RackOut.B1 at TIER2 (0 LLM)
        instrs_opt = copy.deepcopy(scenario.initial_instructions)
        instrs_opt[3].selector.selection_policy = SelectionPolicy.OPTIMAL_ORDER
        instrs_opt[3].allow_substitution = False
        prog_opt = build_canonical_program(scenario.initial_world, instrs_opt)
        out_opt = full_sat.handle_event(
            scenario.initial_world, prog_opt, instrs_opt, ev_slot_free
        )
        self.assertEqual(out_opt.tier_used, RepairTier.TIER2_SYMBOLIC_REBIND)
        self.assertEqual(out_opt.rebound_roles.get("$dest_slot"), "RackOut.B1")
        self.assertEqual(out_opt.cost.llm_calls, 0)

    def test_skill_executor_three_state_cap_and_real_immutability(self) -> None:
        scenario = _load_sample_scenario()
        world = copy.deepcopy(scenario.initial_world)
        prog = build_canonical_program(world, scenario.initial_instructions)
        roles = {"$source_tube": "T1", "$dest_slot": "RackOut.B2", "$fallback_slot": "BufferZone.BUF1"}

        # Execute approach -> grasp -> place_in_fixture -> clamp_tube -> partial decap (loose) -> full decap (detached)
        for fid in ("frag_approach_src", "frag_grasp_src", "frag_place_fixture", "frag_clamp_tube"):
            frag = find_fragment(prog, fid)
            assert frag is not None
            res = execute_skill_step(world, frag, roles)
            self.assertTrue(res.succeeded, f"{fid} failed: {res.failure_reason}")
            world = res.world

        # Partial rotation leaves cap in LOOSE state
        decap_frag = find_fragment(prog, "frag_decap_step")
        assert decap_frag is not None
        partial_decap = copy.deepcopy(decap_frag)
        partial_decap.params = {"target_role": "$source_tube", "delta_yaw_rad": 2.0, "lift_z_m": 0.01}
        res_loose = execute_skill_step(world, partial_decap, roles)
        self.assertTrue(res_loose.succeeded)
        self.assertEqual(res_loose.world.sim_state.tubes["T1"].cap_state, CapState.LOOSE)
        self.assertEqual(res_loose.world.sim_state.tubes["T1"].state_source, StateSource.SIMULATED)

        # Full rotation + lift retry (requiring only TUBE_CLAMPED) transitions cap from LOOSE to DETACHED
        retry_decap = copy.deepcopy(decap_frag)
        retry_decap.preconditions = [
            PredicateExpr(PredicateName.TUBE_CLAMPED, {"tube_id": "$source_tube"})
        ]
        res_det = execute_skill_step(res_loose.world, retry_decap, roles)
        self.assertTrue(res_det.succeeded, res_det.failure_reason)
        self.assertEqual(res_det.world.sim_state.tubes["T1"].cap_state, CapState.DETACHED)
        # Physical real_snapshot must remain untouched in RackIn.A1 with ATTACHED cap
        self.assertEqual(
            res_det.world.real_snapshot.tubes["T1"].cap_state, CapState.ATTACHED
        )
        self.assertEqual(
            res_det.world.real_snapshot.tubes["T1"].slot_id, "RackIn.A1"
        )

    def test_conservative_fallback_on_custom_unverified_predicate(self) -> None:
        scenario = _load_sample_scenario()
        prog = build_canonical_program(scenario.initial_world, scenario.initial_instructions)
        frag = find_fragment(prog, "frag_unclamp_step")
        assert frag is not None
        frag.preconditions.append(PredicateExpr(PredicateName.CUSTOM_UNVERIFIED, {"note": "opaque"}))
        frag.dependencies.footprint_complete = False

        # Even a minor rack shift on RackOut must force dirtying on incomplete footprint fragment
        ev = scenario.events[1]
        w2, i2, exp = apply_event(scenario.initial_world, scenario.initial_instructions, ev)
        dirty_map = compute_four_tuple_dirty_map(prog, w2, i2, exp, ev)
        self.assertIn("frag_unclamp_step", dirty_map)
        self.assertEqual(dirty_map["frag_unclamp_step"], {"intent", "binding", "geometry", "state"})

    def test_lazy_frontier_vs_eager_reverification_ablation(self) -> None:
        scenario = _load_sample_scenario()
        ev_swap = scenario.events[3]  # T1 <-> T3 swap dirties loop, approach, grasp (3 fragments)
        prog_lazy = build_canonical_program(scenario.initial_world, scenario.initial_instructions)
        prog_eager = copy.deepcopy(prog_lazy)

        lazy_backend = create_backend(
            MethodId.FULL_DEPENDENCY_AWARE_NS,
            ablation=AblationConfig(use_lazy_frontier=True),
        )
        eager_backend = create_backend(
            MethodId.FULL_DEPENDENCY_AWARE_NS,
            ablation=AblationConfig(use_lazy_frontier=False),
        )

        out_lazy = lazy_backend.handle_event(
            scenario.initial_world, prog_lazy, scenario.initial_instructions, ev_swap
        )
        out_eager = eager_backend.handle_event(
            scenario.initial_world, prog_eager, scenario.initial_instructions, ev_swap
        )

        self.assertLess(out_lazy.diagnostics.reverified_count, out_eager.diagnostics.reverified_count)
        self.assertGreater(
            out_lazy.diagnostics.reused_without_recheck_count,
            out_eager.diagnostics.reused_without_recheck_count,
        )

    def test_h2_global_revision_and_execution_constraints_2_and_3(self) -> None:
        scenario = _load_sample_scenario()
        prog = build_canonical_program(scenario.initial_world, scenario.initial_instructions)

        # 1. H2 blast-radius escalation: USER_GLOBAL_REVISION -> TIER6_LLM_FULL_REPLAN
        full_b = create_backend(MethodId.FULL_DEPENDENCY_AWARE_NS)
        ev_global = ReplayEvent(
            step_index=10,
            event_id="ev_global_rev",
            event_type=EventType.USER_GLOBAL_REVISION,
            timestamp_sec=15.0,
            payload={"utterance": "Reverse order across entire batch and add verification everywhere."},
            description="Global structural revision.",
        )
        out_global = full_b.handle_event(
            scenario.initial_world, prog, scenario.initial_instructions, ev_global
        )
        self.assertEqual(out_global.tier_used, RepairTier.TIER6_LLM_FULL_REPLAN)
        self.assertTrue(out_global.regenerated_full)

        # 2. Execution Constraint #2: invalid candidate patch rejected & falls back safely
        ev_struct = scenario.events[4]
        bad_patch_llm = DeterministicMockLLMAdapter(fail_first_patch_invalid=True)
        full_bad = create_backend(MethodId.FULL_DEPENDENCY_AWARE_NS, llm=bad_patch_llm)
        out_bad = full_bad.handle_event(
            scenario.initial_world, copy.deepcopy(prog), scenario.initial_instructions, ev_struct
        )
        self.assertEqual(out_bad.diagnostics.candidate_rejected_count, 1)
        self.assertEqual(out_bad.tier_used, RepairTier.TIER6_LLM_FULL_REPLAN)

        # 3. Execution Constraint #3: optimistic world version bump during LLM latency rejects direct commit
        shared_world = copy.deepcopy(scenario.initial_world)

        def bump_version_during_patch() -> None:
            # Simulates concurrent state mutation while LLM call is in flight
            # Note: Full backend passes deep-copied w into patch_subgraph, so we test via subclass hook
            pass

        class ConcurrentBumpBackend(type(full_b)):  # type: ignore[misc]
            pass

        # Verify via an LLMAdapter that mutates world.version on a shared world reference inside apply_event?
        # Wait: apply_event creates copy w, so let's verify optimistic version check using a scenario where
        # patch returns and world version is bumped via a small wrapper around apply_event or Direct Test:
        class DriftingLLM(DeterministicMockLLMAdapter):
            def __init__(self, target_backend_ref: dict) -> None:
                super().__init__()
                self.ref = target_backend_ref

            def patch_subgraph(self, subgraph_context: dict) -> object:
                res = super().patch_subgraph(subgraph_context)
                # Mutate the world object passed into check if captured, or test via monkeypatched apply_event
                if "world" in self.ref:
                    self.ref["world"].version += 1
                return res

        import webar_ns.repair_engine as re_mod

        ref_box: dict = {}
        orig_apply = re_mod.apply_event

        def tracked_apply(world_arg, instr_arg, ev_arg):
            w_out, i_out, exp_out = orig_apply(world_arg, instr_arg, ev_arg)
            ref_box["world"] = w_out
            return w_out, i_out, exp_out

        re_mod.apply_event = tracked_apply
        try:
            drift_backend = create_backend(
                MethodId.FULL_DEPENDENCY_AWARE_NS, llm=DriftingLLM(ref_box)
            )
            out_drift = drift_backend.handle_event(
                shared_world, copy.deepcopy(prog), scenario.initial_instructions, ev_struct
            )
        finally:
            re_mod.apply_event = orig_apply

        self.assertEqual(out_drift.diagnostics.candidate_rejected_count, 1)
        self.assertEqual(out_drift.tier_used, RepairTier.TIER6_LLM_FULL_REPLAN)

    def test_jsonl_logger_roundtrip_and_summary(self) -> None:
        scenario = _load_sample_scenario()
        backends = [
            create_backend(MethodId.B1_PARAM_BT),
            create_backend(MethodId.FULL_DEPENDENCY_AWARE_NS),
        ]
        records = ReplayRunner.run_scenario(scenario, backends)

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "pilot_eval.jsonl"
            JsonlEventLogger.write_records(log_path, records)
            loaded = JsonlEventLogger.read_records(log_path)
            self.assertEqual(
                [r.to_dict() for r in loaded],
                [r.to_dict() for r in records],
            )
            summary = summarize_records(loaded)
            self.assertIn(MethodId.B1_PARAM_BT.value, summary)
            self.assertIn(MethodId.FULL_DEPENDENCY_AWARE_NS.value, summary)
            self.assertAlmostEqual(
                summary[MethodId.FULL_DEPENDENCY_AWARE_NS.value]["completion_rate"], 1.0
            )


if __name__ == "__main__":
    unittest.main()
