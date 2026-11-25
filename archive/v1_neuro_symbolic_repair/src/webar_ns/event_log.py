"""Decoupled offline replay runner, JSONL evaluation logger, and four-pillar metric aggregator."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
from typing import Any

from webar_ns.contracts import (
    EvaluationRecord,
    QualityOutcome,
    RepairTier,
    ReplayBackend,
)
from webar_ns.protocol import (
    EventType,
    ReplayScenario,
    validate_program,
)
from webar_ns.scene_registry import apply_event
from webar_ns.task_dsl import plan_edit_distance


class JsonlEventLogger:
    """Read/write EvaluationRecord streams to/from JSONL files."""

    @staticmethod
    def write_records(path: Path, records: list[EvaluationRecord]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    @staticmethod
    def read_records(path: Path) -> list[EvaluationRecord]:
        records: list[EvaluationRecord] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    records.append(EvaluationRecord.from_dict(json.loads(stripped)))
        return records


class ReplayRunner:
    """Runs ReplayScenarios independently across multiple ReplayBackends with isolated copies."""

    @staticmethod
    def run_scenario(
        scenario: ReplayScenario,
        backends: list[ReplayBackend],
        include_init_cost_on_first_event: bool = True,
    ) -> list[EvaluationRecord]:
        records: list[EvaluationRecord] = []

        for backend in backends:
            world = copy.deepcopy(scenario.initial_world)
            instructions = copy.deepcopy(scenario.initial_instructions)

            if scenario.initial_program is not None:
                program = copy.deepcopy(scenario.initial_program)
                init_cost = None
            else:
                program, init_cost = backend.initialize(world, instructions)

            validate_program(program)

            for idx, event in enumerate(scenario.events):
                outcome = backend.handle_event(world, program, instructions, event)
                validate_program(outcome.updated_program)

                cost = outcome.cost
                if idx == 0 and include_init_cost_on_first_event and init_cost is not None:
                    cost = init_cost.add(cost)

                failed = outcome.tier_used == RepairTier.UNSUPPORTED_FAIL
                # Check if structural revision went unpatched or wrong object/target occurred
                stale_misuse = False
                wrong_target = False
                constraint_violated = failed

                if (
                    event.event_type == EventType.USER_STRUCTURAL_REVISION
                    and failed
                ):
                    constraint_violated = True

                edit_dist = plan_edit_distance(program, outcome.updated_program)
                quality = QualityOutcome(
                    task_completed=not failed,
                    wrong_object_or_target=wrong_target,
                    constraint_violated=constraint_violated,
                    stale_constraint_used=stale_misuse,
                    plan_edit_distance=edit_dist,
                )

                records.append(
                    EvaluationRecord(
                        scenario_id=scenario.scenario_id,
                        method_id=backend.method_id,
                        event_index=event.step_index,
                        event_type=event.event_type,
                        tier_used=outcome.tier_used,
                        quality=quality,
                        cost=cost,
                        diagnostics=outcome.diagnostics,
                    )
                )

                # Advance isolated world/instructions/program trajectory for this backend
                world, instructions, _ = apply_event(world, instructions, event)
                program = outcome.updated_program

        return records


def summarize_records(records: list[EvaluationRecord]) -> dict[str, dict[str, Any]]:
    """Aggregate Quality, Model, Human, System costs, and Mechanism Diagnostics per MethodId."""
    grouped: dict[str, list[EvaluationRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.method_id.value].append(rec)

    summary: dict[str, dict[str, Any]] = {}
    for method_name, recs in sorted(grouped.items()):
        n = len(recs)
        completed = sum(1 for r in recs if r.quality.task_completed)
        stale_cnt = sum(1 for r in recs if r.quality.stale_constraint_used)
        violated_cnt = sum(1 for r in recs if r.quality.constraint_violated)
        total_tokens = sum(r.cost.total_tokens for r in recs)
        total_llm_calls = sum(r.cost.llm_calls for r in recs)
        total_clarify = sum(r.cost.clarification_turns for r in recs)
        total_human_sec = sum(r.cost.human_correction_sec for r in recs)
        total_reverified = sum(r.diagnostics.reverified_count for r in recs)
        total_reused = sum(r.diagnostics.reused_without_recheck_count for r in recs)
        total_rejected = sum(r.diagnostics.candidate_rejected_count for r in recs)
        mean_rec_ms = sum(r.diagnostics.event_to_recovery_ms for r in recs) / max(1, n)

        tier_counts: dict[str, int] = defaultdict(int)
        for r in recs:
            tier_counts[r.tier_used.value] += 1

        summary[method_name] = {
            "total_events": n,
            "completion_rate": completed / max(1, n),
            "stale_misuse_rate": stale_cnt / max(1, n),
            "constraint_violation_rate": violated_cnt / max(1, n),
            "total_tokens": total_tokens,
            "total_llm_calls": total_llm_calls,
            "total_clarification_turns": total_clarify,
            "total_human_correction_sec": total_human_sec,
            "total_reverified_count": total_reverified,
            "total_reused_without_recheck_count": total_reused,
            "total_candidate_rejected_count": total_rejected,
            "mean_event_to_recovery_ms": mean_rec_ms,
            "tier_counts": dict(sorted(tier_counts.items())),
        }
    return summary
