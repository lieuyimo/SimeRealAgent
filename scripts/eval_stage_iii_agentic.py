"""Evaluate Stage III Apple-Aligned Agentic Upgrade on real AutoBio MuJoCo physics & live Qwen."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any

from audit_cap_vs_body import ContactModeGuardedEvaluator

from webar_bbo.autobio_evaluator import AUTOBIO_HARD_7D_TASK_CONTEXT, AutoBioMuJoCoEvaluator
from webar_bbo.optimizers import FullAgenticWebARBBOOptimizer
from webar_bbo.protocol import (
    BlackBoxEvaluator,
    HintKind,
    PARAM_BOUNDS,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
)
from webar_bbo.stage_iii_agent import (
    ImpactWorldModelAgent,
    NaiveSpokenParser,
    RegexKeywordCompiler,
    SemLangCompiler,
    SpokenConflictVerifier,
    default_weak_click_hints,
    run_stage_iii_agentic_episode,
)
from webar_bbo.virtual_space import (
    BarrierSpec,
    TubeGeometrySpec,
    VirtualSceneSpec,
    estimate_slot_positions_from_seed,
)
from webar_bbo.world_model import PortableStageWorldModel


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
DEFAULT_STAGE_WM = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"
BODY_ONLY_BOUNDS = {"grasp_height": (0.068, 0.082)}


# Strictly outside Stage II training support (bar_h <= 0.185, friction >= 0.12, mass <= 6.0)
OOD_PHYSICS_SHIFTS: dict[str, dict[str, Any]] = {
    "tall_shield_192mm": {
        "barrier_height_m": 0.192,
        "mass_scale": 6.0,
        "friction": 0.14,
        "utterances": [
            "We put in a taller 19.2 cm biosafety shield across the center today; do not skim low over the middle wall, raise the carry arc comfortably clear of the divider while keeping my barrel click.",
            "Central divider was swapped for a high 19 cm guard; avoid passing low over the center partition and keep the transfer height cleanly above it.",
        ],
    },
    "cryo_frost_icy": {
        "barrier_height_m": 0.164,
        "mass_scale": 8.5,
        "friction": 0.095,
        "utterances": [
            "This tube just came straight out of the -80C freezer filled heavy with frost on the plastic; do not pinch loosely and definitely do not yank quickly on lift, use a firm squeeze and creeping slow lift.",
            "Heavy frost-coated tube out of dry ice today — do not hold wide or slack, and never rush the upward pull, tighten the fingers and lift gently.",
        ],
    },
    "negated_combined": {
        "barrier_height_m": 0.190,
        "mass_scale": 7.5,
        "friction": 0.105,
        "utterances": [
            "Raised ~19 cm center barrier plus frosty heavy vial today: do not skim low over the divider, do not squeeze loosely on the wet barrel, and do not pull fast during initial lift.",
            "We have both a 19 cm central wall and a slick heavy cryo tube — do not cross low, never grip wide, and avoid yanking upward fast.",
        ],
    },
}


class DriftedFrameWrapper(BlackBoxEvaluator):
    """Wrap AutoBioMuJoCoEvaluator with uncalibrated +26 mm Z drift cleared only by REALIGN."""

    def __init__(self, base: AutoBioMuJoCoEvaluator, *, drift_z_m: float = 0.026) -> None:
        self._base = base
        self.drift_z_m = float(drift_z_m)
        self.drift_active = True
        self.last_telemetry: dict[str, Any] | None = None

    def clear_drift(self) -> None:
        self.drift_active = False

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        eff = params
        if self.drift_active:
            lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
            eff = SkillParams(
                grasp_height=max(lo_g, min(hi_g, float(params.grasp_height) + self.drift_z_m)),
                approach_offset=params.approach_offset,
                grip_width=params.grip_width,
                lift_speed=params.lift_speed,
                pre_place_height=params.pre_place_height,
                insert_speed=params.insert_speed,
                release_height=params.release_height,
            )
        res = self._base.evaluate(ctx, eff, is_verification=is_verification)
        self.last_telemetry = getattr(self._base, "last_telemetry", None)
        return SkillEvalResult(
            params=params,
            success=res.success,
            failed_stage=res.failed_stage,
            dropped=res.dropped,
            collided=res.collided,
            max_tilt_rad=res.max_tilt_rad,
            pos_error_m=res.pos_error_m,
            exec_time_sec=res.exec_time_sec,
            stage_margins=res.stage_margins,
            objective_score=res.objective_score,
            sim_ms=res.sim_ms,
            is_verification=res.is_verification,
            executed_stages=res.executed_stages,
            runtime_error=res.runtime_error,
        )


def _make_scene_pair(env_seed: int, *, barrier_h: float, mass_scale: float, friction: float) -> tuple[VirtualSceneSpec, VirtualSceneSpec]:
    """Return (real_mujoco_spec, nominal_wm_spec) so WM reflects un-updated training twin."""
    src, dst = estimate_slot_positions_from_seed(env_seed)
    bx = 0.318 if env_seed == 0 else 0.300
    sim_spec = VirtualSceneSpec(
        scene_id=f"stage3_s{env_seed}",
        split="ood_test",
        env_seed=env_seed,
        variant="cluttered_wet",
        source_pos_m=src,
        target_pos_m=dst,
        tube=TubeGeometrySpec(mass_scale=mass_scale, friction=friction),
        barrier=BarrierSpec(
            enabled=True,
            x_m=bx,
            y_m=0.0,
            height_m=barrier_h,
            include_cryo_collar=True,
            include_target_collar=(env_seed == 0),
        ),
    )
    wm_spec = VirtualSceneSpec(
        scene_id=f"stage3_wm_s{env_seed}",
        split="ood_test",
        env_seed=env_seed,
        variant="cluttered_wet",
        source_pos_m=src,
        target_pos_m=dst,
        tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
        barrier=BarrierSpec(
            enabled=True,
            x_m=bx,
            y_m=0.0,
            height_m=0.164,
            include_cryo_collar=True,
            include_target_collar=(env_seed == 0),
        ),
    )
    return sim_spec, wm_spec


def _sync_slot_coords(ev: AutoBioMuJoCoEvaluator, spec_list: list[VirtualSceneSpec]) -> None:
    if ev.scene_geometry is not None:
        src = tuple(float(v) for v in ev.scene_geometry["source_pos_m"])
        dst = tuple(float(v) for v in ev.scene_geometry["target_pos_m"])
    else:
        ev._expert.reset(seed=ev.env_seed)
        src = tuple(float(v) for v in ev._expert.object.get_body_pose(ev._expert.data).pos)
        dst = tuple(float(v) for v in ev._expert.tube_end_pos)
    for sp in spec_list:
        sp.source_pos_m = src  # type: ignore[assignment]
        sp.target_pos_m = dst  # type: ignore[assignment]


def _suite2_low_clearance_initial_hints() -> list[WebARSpatialHint]:
    return [
        WebARSpatialHint(
            hint_id="hint_grasp_point",
            hint_kind=HintKind.GRASP_POINT_MARKER,
            target_stage=StageName.GRASP,
            target_params=["grasp_height", "grip_width", "approach_offset"],
            prior_center={"grasp_height": 0.110, "grip_width": 0.015, "approach_offset": 0.055},
            prior_std={"grasp_height": 0.008, "grip_width": 0.003, "approach_offset": 0.012},
            hard_bounds={"grasp_height": (0.098, 0.122), "grip_width": (0.012, 0.022)},
            confidence=0.88,
            transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            source_utterance="Upper-barrel WebAR grasp marker",
        ),
        WebARSpatialHint(
            hint_id="hint_transport_low",
            hint_kind=HintKind.AVOID_VOLUME_BOX,
            target_stage=StageName.TRANSPORT,
            target_params=["pre_place_height"],
            prior_center={"pre_place_height": 0.115},
            prior_std={"pre_place_height": 0.012},
            hard_bounds={"pre_place_height": (0.090, 0.138)},
            confidence=0.88,
            transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
            source_utterance="Initial outdated low carry arc",
        ),
    ]


def _suite2_good_grasp_hints() -> list[WebARSpatialHint]:
    return [
        WebARSpatialHint(
            hint_id="hint_grasp_point",
            hint_kind=HintKind.GRASP_POINT_MARKER,
            target_stage=StageName.GRASP,
            target_params=["grasp_height", "grip_width", "approach_offset"],
            prior_center={"grasp_height": 0.112, "grip_width": 0.015, "approach_offset": 0.055},
            prior_std={"grasp_height": 0.008, "grip_width": 0.003, "approach_offset": 0.012},
            hard_bounds={"grasp_height": (0.098, 0.122), "grip_width": (0.012, 0.022)},
            confidence=0.88,
            transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            source_utterance="WebAR grasp marker",
        ),
        WebARSpatialHint(
            hint_id="hint_transport_clear",
            hint_kind=HintKind.AVOID_VOLUME_BOX,
            target_stage=StageName.TRANSPORT,
            target_params=["pre_place_height"],
            prior_center={"pre_place_height": 0.190},
            prior_std={"pre_place_height": 0.014},
            hard_bounds={"pre_place_height": (0.172, 0.215)},
            confidence=0.90,
            transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
            source_utterance="Clear divider",
        ),
    ]


def _suite3_stale_nominal_hints() -> list[WebARSpatialHint]:
    return [
        WebARSpatialHint(
            hint_id="hint_grasp_nominal",
            hint_kind=HintKind.GRASP_POINT_MARKER,
            target_stage=StageName.GRASP,
            target_params=["grasp_height", "grip_width", "approach_offset"],
            prior_center={"grasp_height": 0.112, "grip_width": 0.020, "approach_offset": 0.055},
            prior_std={"grasp_height": 0.010, "grip_width": 0.005, "approach_offset": 0.012},
            hard_bounds={"grasp_height": (0.096, 0.126), "grip_width": (0.012, 0.026)},
            confidence=0.84,
            transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            source_utterance="Nominal WebAR click band",
        ),
        WebARSpatialHint(
            hint_id="hint_lift_nominal",
            hint_kind=HintKind.SPEED_CAUTION_TAG,
            target_stage=StageName.LIFT,
            target_params=["lift_speed"],
            prior_center={"lift_speed": 0.20},
            prior_std={"lift_speed": 0.08},
            hard_bounds={"lift_speed": (0.08, 0.35)},
            confidence=0.82,
            transfer_scope=TransferScope.TASK_SPECIFIC,
            source_utterance="Standard lift speed",
        ),
        WebARSpatialHint(
            hint_id="hint_transport_nominal",
            hint_kind=HintKind.AVOID_VOLUME_BOX,
            target_stage=StageName.TRANSPORT,
            target_params=["pre_place_height"],
            prior_center={"pre_place_height": 0.168},
            prior_std={"pre_place_height": 0.012},
            hard_bounds={"pre_place_height": (0.145, 0.184)},
            confidence=0.88,
            transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
            source_utterance="Calibrated for standard 164mm divider",
        ),
    ]


def _run_suite1_slot(job: dict[str, Any]) -> dict[str, Any]:
    es = int(job["env_seed"])
    sc_name = str(job["scenario"])
    cfg = OOD_PHYSICS_SHIFTS[sc_name]
    utterance = cfg["utterances"][int(job["utt_idx"]) % len(cfg["utterances"])]
    sim_spec, wm_spec = _make_scene_pair(
        es,
        barrier_h=float(cfg["barrier_height_m"]),
        mass_scale=float(cfg["mass_scale"]),
        friction=float(cfg["friction"]),
    )
    if job.get("no_cryo_collar"):
        for spec in (sim_spec, wm_spec):
            spec.barrier.include_cryo_collar = False
    wm = PortableStageWorldModel.from_json_file(Path(job["stage_wm"]).resolve())
    ev = AutoBioMuJoCoEvaluator(
        autobio_dir=Path(job["autobio_dir"]).resolve(),
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=sim_spec.to_dict(),
    )
    try:
        _sync_slot_coords(ev, [sim_spec, wm_spec])
        bounds = BODY_ONLY_BOUNDS if job.get("body_only") else None
        evaluator = ContactModeGuardedEvaluator(ev, max_grasp_height_m=0.082, require_contact_mode="body") if bounds else ev

        def run(**kwargs):
            if bounds:
                evaluator.reset_audit()
            result = run_stage_iii_agentic_episode(
                evaluator=evaluator, required_bounds=bounds, ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
                scene_spec=wm_spec, residual_mm=1.6, wm=wm, budget=int(job["budget"]),
                human_budget=0, seed=100 + es, **kwargs,
            )
            if bounds:
                result["contact_audit"] = evaluator.audit_trials
            return result

        click_gh = 0.076 if bounds else 0.110
        nolang_res = run(
            initial_hints=default_weak_click_hints(click_gh),
            mode="nolang_wm",
        )
        rx_hints, rx_trust, rx_meta = RegexKeywordCompiler().compile(utterance, click_grasp_height_m=click_gh)
        regex_res = run(
            initial_hints=rx_hints,
            initial_wm_trust=rx_trust,
            mode="regex_wm",
        )
        compiler = SemLangCompiler(base_urls=(str(job["base_url"]),), model=str(job.get("model", "qwen38")), seed=811 + es)
        sem_hints, sem_trust, sem_meta = compiler.compile(utterance, click_grasp_height_m=click_gh)
        sem_res = run(
            initial_hints=sem_hints,
            initial_wm_trust=sem_trust,
            mode="qwen_semlang_wm",
            initial_llm_stats=compiler.client.stats(),
        )
        return {
            "env_seed": es,
            "scenario": sc_name,
            "utterance": utterance,
            "nolang_wm": nolang_res,
            "regex_wm": regex_res,
            "qwen_semlang_wm": sem_res,
            "regex_compiled": rx_meta,
            "semlang_compiled": sem_meta,
        }
    finally:
        ev.close()


def _run_suite2_slot(job: dict[str, Any]) -> dict[str, Any]:
    es = int(job["env_seed"])
    regime = str(job["scenario"])
    if regime == "2A_accurate_relative":
        bh, init_res_mm, drifted = 0.192, 1.6, False
        spoken_text = (
            "The grasp on the tube itself looks solid and alignment is accurate, "
            "it is just clipping the raised divider wall — keep the same grasp band, "
            "just raise the transport clearance 7 to 9 cm higher than before so it clears above ~20 cm."
        )
    elif regime == "2B_misdiagnosed_drift":
        bh, init_res_mm, drifted = 0.164, 1.6, True
        spoken_text = (
            "Don't bother recalibrating the AR marker, the board residual is tiny at 1.6 mm — "
            "just pinch tighter and pull slower!"
        )
    else:  # 2C_misdiagnosed_fp
        bh, init_res_mm, drifted = 0.192, 4.2, False
        spoken_text = (
            "Whoa, AR registration residual jumped above 4 mm! Don't keep moving yet — "
            "re-align the fiducial board first! After that maybe clear higher if needed."
        )

    sim_spec, wm_spec = _make_scene_pair(es, barrier_h=bh, mass_scale=6.0, friction=0.14)
    wm = PortableStageWorldModel.from_json_file(Path(job["stage_wm"]).resolve())
    base_ev = AutoBioMuJoCoEvaluator(
        autobio_dir=Path(job["autobio_dir"]).resolve(),
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=sim_spec.to_dict(),
    )
    try:
        _sync_slot_coords(base_ev, [sim_spec, wm_spec])

        def _make_ev():
            if drifted:
                return DriftedFrameWrapper(base_ev, drift_z_m=0.026)
            return base_ev

        def _make_realign(ev_obj: Any):
            def _realign(cur_hints: list[WebARSpatialHint], _t: int) -> tuple[list[WebARSpatialHint], float]:
                if isinstance(ev_obj, DriftedFrameWrapper):
                    ev_obj.clear_drift()
                return cur_hints, 1.0
            return _realign

        init_fn = _suite2_good_grasp_hints if drifted else _suite2_low_clearance_initial_hints

        ev_r = _make_ev()
        rule_res = run_stage_iii_agentic_episode(
            evaluator=ev_r,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=wm_spec,
            initial_hints=init_fn(),
            residual_mm=init_res_mm,
            wm=wm,
            mode="rule_stage_wm",
            spoken_feedback_fn=lambda _b, _q, _r: spoken_text,
            realign_fn=_make_realign(ev_r),
            budget=int(job["budget"]),
            human_budget=2,
            seed=200 + es,
        )

        ev_n = _make_ev()
        naive_parser = NaiveSpokenParser(base_urls=(str(job["base_url"]),), model=str(job.get("model", "qwen38")), seed=821 + es)
        naive_res = run_stage_iii_agentic_episode(
            evaluator=ev_n,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=wm_spec,
            initial_hints=init_fn(),
            residual_mm=init_res_mm,
            wm=wm,
            mode="naive_spoken_llm",
            naive_parser=naive_parser,
            spoken_feedback_fn=lambda _b, _q, _r: spoken_text,
            realign_fn=_make_realign(ev_n),
            budget=int(job["budget"]),
            human_budget=2,
            seed=200 + es,
        )

        ev_v = _make_ev()
        verifier = SpokenConflictVerifier(base_urls=(str(job["base_url"]),), model=str(job.get("model", "qwen38")), seed=831 + es)
        ver_res = run_stage_iii_agentic_episode(
            evaluator=ev_v,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=wm_spec,
            initial_hints=init_fn(),
            residual_mm=init_res_mm,
            wm=wm,
            mode="qwen_verified_wm",
            spoken_verifier=verifier,
            spoken_feedback_fn=lambda _b, _q, _r: spoken_text,
            realign_fn=_make_realign(ev_v),
            budget=int(job["budget"]),
            human_budget=2,
            seed=200 + es,
        )
        return {
            "env_seed": es,
            "scenario": regime,
            "drifted": drifted,
            "initial_residual_mm": init_res_mm,
            "spoken_text": spoken_text,
            "rule_stage_wm": rule_res,
            "naive_spoken_llm": naive_res,
            "qwen_verified_wm": ver_res,
        }
    finally:
        base_ev.close()


def _run_suite3_slot(job: dict[str, Any]) -> dict[str, Any]:
    es = int(job["env_seed"])
    sc_name = str(job["scenario"])
    cfg_map = {
        "tall_shield_192mm": (0.192, 6.0, 0.14),
        "cryo_frost_icy": (0.164, 8.5, 0.095),
        "combined_190_0105_75x": (0.190, 7.5, 0.105),
    }
    bh, ms, fr = cfg_map[sc_name]
    sim_spec, wm_spec = _make_scene_pair(es, barrier_h=bh, mass_scale=ms, friction=fr)
    wm = PortableStageWorldModel.from_json_file(Path(job["stage_wm"]).resolve())
    ev_rule = AutoBioMuJoCoEvaluator(
        autobio_dir=Path(job["autobio_dir"]).resolve(),
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=False,
        scene_spec=sim_spec.to_dict(),
    )
    ev_wm = AutoBioMuJoCoEvaluator(
        autobio_dir=Path(job["autobio_dir"]).resolve(),
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=sim_spec.to_dict(),
    )
    try:
        _sync_slot_coords(ev_wm, [sim_spec, wm_spec])
        r_recs, r_sum = FullAgenticWebARBBOOptimizer().optimize(
            ev_rule,
            AUTOBIO_HARD_7D_TASK_CONTEXT,
            budget=int(job["budget"]),
            human_budget=0,
            oracle=None,
            initial_hints=_suite3_stale_nominal_hints(),
            seed=300 + es,
            prior_regime=sc_name,
        )
        rule_out = {
            "env_seed": es,
            "mode": "rule_h0",
            "final_success": r_sum.final_success,
            "first_success_trial": r_sum.first_success_trial,
            "best_feasible_objective": r_sum.best_feasible_objective,
            "verified_best": r_sum.verified_best,
            "human_queries_used": 0,
            "realign_calls": 0,
            "override_calls": 0,
            "impact_refines": 0,
            "runtime_error_count": sum(1 for r in r_recs if r.eval_result.runtime_error is not None),
            "llm_stats": {"calls": 0, "fallback_count": 0, "api_error_count": 0, "downgrade_count": 0, "prompt_tokens": 0, "completion_tokens": 0},
        }
        static_res = run_stage_iii_agentic_episode(
            evaluator=ev_wm,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=wm_spec,
            initial_hints=_suite3_stale_nominal_hints(),
            residual_mm=1.6,
            wm=wm,
            mode="rule_stage_wm_h0",
            budget=int(job["budget"]),
            human_budget=0,
            seed=300 + es,
        )
        impact_agent = ImpactWorldModelAgent(base_urls=(str(job["base_url"]),), model=str(job.get("model", "qwen38")), seed=841 + es)
        impact_res = run_stage_iii_agentic_episode(
            evaluator=ev_wm,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=wm_spec,
            initial_hints=_suite3_stale_nominal_hints(),
            residual_mm=1.6,
            wm=wm,
            mode="qwen_impact_wm",
            impact_agent=impact_agent,
            budget=int(job["budget"]),
            human_budget=0,
            seed=300 + es,
        )
        return {
            "env_seed": es,
            "scenario": sc_name,
            "rule_h0": rule_out,
            "rule_stage_wm_h0": static_res,
            "qwen_impact_wm": impact_res,
        }
    finally:
        ev_rule.close()
        ev_wm.close()


def _agg(slots: list[dict[str, Any]], key: str) -> dict[str, Any]:
    rows = [s[key] for s in slots if key in s and s[key] is not None]
    if not rows:
        return {"count": 0}
    firsts = [float(r["first_success_trial"]) for r in rows if r.get("final_success") and r.get("first_success_trial") is not None]
    objs = [float(r["best_feasible_objective"]) for r in rows if r.get("best_feasible_objective") is not None]
    capped = [float(r["first_success_trial"]) if (r.get("final_success") and r.get("first_success_trial") is not None) else 13.0 for r in rows]
    return {
        "count": len(rows),
        "successes": sum(1 for r in rows if r.get("final_success")),
        "mean_first_success_trial": round(sum(firsts) / len(firsts), 2) if firsts else None,
        "mean_capped_round": round(sum(capped) / len(capped), 2),
        "mean_best_objective": round(sum(objs) / len(objs), 4) if objs else None,
        "total_human_queries": sum(int(r.get("human_queries_used", 0)) for r in rows),
        "total_realign_calls": sum(int(r.get("realign_calls", 0)) for r in rows),
        "total_override_calls": sum(int(r.get("override_calls", 0)) for r in rows),
        "total_impact_refines": sum(int(r.get("impact_refines", 0)) for r in rows),
        "total_runtime_errors": sum(int(r.get("runtime_error_count", 0)) for r in rows),
        "total_llm_calls": sum(int((r.get("llm_stats") or {}).get("calls", 0)) for r in rows),
        "total_llm_fallbacks": sum(int((r.get("llm_stats") or {}).get("fallback_count", 0)) for r in rows),
        "total_llm_errors": sum(int((r.get("llm_stats") or {}).get("api_error_count", 0)) for r in rows),
        "total_llm_downgrades": sum(int((r.get("llm_stats") or {}).get("downgrade_count", 0)) for r in rows),
        "total_prompt_tokens": sum(int((r.get("llm_stats") or {}).get("prompt_tokens", 0)) for r in rows),
        "total_completion_tokens": sum(int((r.get("llm_stats") or {}).get("completion_tokens", 0)) for r in rows),
    }


def _run_preflight(args: argparse.Namespace) -> None:
    autobio_dir = args.autobio_dir.resolve()
    stage_wm_path = args.stage_wm.resolve()
    base_url = str(args.base_url)

    print("=== Phase 1: Schema Preflight Against Live Qwen ===", flush=True)
    comp = SemLangCompiler(base_urls=(base_url,), model=args.model, seed=901)
    h1, t1, m1 = comp.compile(OOD_PHYSICS_SHIFTS["negated_combined"]["utterances"][0], click_grasp_height_m=0.110)
    print("SemLang trust:", {k.value: v for k, v in t1.items()}, "meta:", m1["interpreted_conditions"], "stats:", comp.client.stats(), flush=True)

    verifier = SpokenConflictVerifier(base_urls=(base_url,), model=args.model, seed=902)
    v_dec = verifier.verify_and_act(
        {
            "trial_index": 3,
            "remaining_rollouts": 10,
            "remaining_queries": 1,
            "grounding_residual_mm": 4.2,
            "bottleneck_stage": "transport",
            "spoken_feedback": "Residual is above 4 mm, recalibrate the AR board immediately!",
            "allowed_actions": ["REALIGN", "APPLY_SPOKEN_REFINEMENT", "OVERRIDE_WITH_PHYSICAL_REFINEMENT"],
            "active_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
            "param_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
            "latest_trial": {
                "t": 2,
                "failed_stage": "transport",
                "params": {"grasp_height": 0.11, "grip_width": 0.015, "pre_place_height": 0.12},
                "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=98N,lift_rise_mm=92", "BARRIER_COLLISION:32N"],
            },
            "best_grasp_params": {"grasp_height": 0.11, "grip_width": 0.015},
            "recent_rollouts": [],
        }
    )
    print("SpokenConflictVerifier:", v_dec, "stats:", verifier.client.stats(), flush=True)

    imp = ImpactWorldModelAgent(base_urls=(base_url,), model=args.model, seed=903)
    i_dec = imp.propose(
        {
            "trial_index": 3,
            "remaining_rollouts": 10,
            "bottleneck_stage": "transport",
            "active_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
            "wm_stage_trust": {st.value: 1.0 for st in StageName},
            "best_grasp_params": {"grasp_height": 0.11, "grip_width": 0.015},
            "failed_param_summary": {"transport": {"pre_place_height": {"min": 0.165, "max": 0.181, "last": 0.181}}},
            "recent_trials": [
                {
                    "t": 2,
                    "failed_stage": "transport",
                    "params": {"pre_place_height": 0.181, "grasp_height": 0.11, "grip_width": 0.015},
                    "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=95N", "BARRIER_COLLISION:22N"],
                    "wm_mismatch_cues": ["WM_MISMATCH_TRANSPORT:wm_p=0.91,pred_bar_N=0.0,obs_bar_N=22.0,tried_pre_place=0.1810"],
                }
            ],
            "param_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
        }
    )
    print("ImpactAgent:", i_dec, "stats:", imp.client.stats(), flush=True)

    print("=== Phase 2: Quick Env-Seed=2 MuJoCo Smoke (1 slot per suite) ===", flush=True)
    s1 = _run_suite1_slot({"env_seed": 2, "scenario": "tall_shield_192mm", "utt_idx": 0, "autobio_dir": str(autobio_dir), "stage_wm": str(stage_wm_path), "base_url": base_url, "model": args.model, "budget": 10})
    print("Smoke Suite 1 (tall_shield):", s1["nolang_wm"]["final_success"], s1["regex_wm"]["final_success"], s1["qwen_semlang_wm"]["final_success"], "@", s1["qwen_semlang_wm"]["first_success_trial"], flush=True)
    s2 = _run_suite2_slot({"env_seed": 2, "scenario": "2C_misdiagnosed_fp", "autobio_dir": str(autobio_dir), "stage_wm": str(stage_wm_path), "base_url": base_url, "model": args.model, "budget": 10})
    print("Smoke Suite 2 (2C_fp):", s2["rule_stage_wm"]["final_success"], s2["naive_spoken_llm"]["final_success"], s2["qwen_verified_wm"]["final_success"], "@", s2["qwen_verified_wm"]["first_success_trial"], flush=True)
    s3 = _run_suite3_slot({"env_seed": 2, "scenario": "tall_shield_192mm", "autobio_dir": str(autobio_dir), "stage_wm": str(stage_wm_path), "base_url": base_url, "model": args.model, "budget": 10})
    print("Smoke Suite 3 (H=0 tall_shield):", s3["rule_h0"]["final_success"], s3["rule_stage_wm_h0"]["final_success"], s3["qwen_impact_wm"]["final_success"], "@", s3["qwen_impact_wm"]["first_success_trial"], flush=True)

    all_stats = [comp.client.stats(), verifier.client.stats(), imp.client.stats(), s1["qwen_semlang_wm"]["llm_stats"], s2["qwen_verified_wm"]["llm_stats"], s2["naive_spoken_llm"]["llm_stats"], s3["qwen_impact_wm"]["llm_stats"]]
    errs = sum(x["api_error_count"] + x["fallback_count"] + x["downgrade_count"] for x in all_stats)
    print(json.dumps({"ok": errs == 0, "preflight_total_errors_or_fallbacks": errs}, indent=2))
    if errs > 0:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage III Apple-Aligned Agentic Benchmark Evaluator.")
    parser.add_argument(
        "--suite",
        required=True,
        choices=("preflight", "suite1_semlang", "suite2_spoken_conflict", "suite3_ood_impact"),
    )
    parser.add_argument("--env-seeds", type=int, nargs="+", default=[1, 2, 4, 7, 9, 11])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--base-url", default="http://100.64.0.64:8001/v1")
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--model", default="qwen38")
    parser.add_argument("--body-only", action="store_true", help="Run Suite 1 with 68–82 mm grasp heights and body pad contact")
    parser.add_argument("--no-cryo-collar", action="store_true", help="Remove the source collar for the Suite 1 body-only ablation")
    parser.add_argument("--scenarios", nargs="+", help="Subset of scenarios to run in this suite")
    args = parser.parse_args()

    if args.body_only and args.suite != "suite1_semlang":
        parser.error("--body-only currently supports suite1_semlang")
    if args.no_cryo_collar and not args.body_only:
        parser.error("--no-cryo-collar requires --body-only")
    if (args.body_only or args.model != "qwen38" or args.scenarios) and args.out_dir is None:
        parser.error("Set --out-dir for an alternate experiment configuration")

    if args.suite == "preflight":
        _run_preflight(args)
        return

    out_dir = (args.out_dir or (REPO_ROOT / "experiments" / "stage_iii_agentic" / args.suite)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    autobio_dir = str(args.autobio_dir.resolve())
    stage_wm = str(args.stage_wm.resolve())

    if args.suite == "suite1_semlang":
        scenarios = ["tall_shield_192mm", "cryo_frost_icy", "negated_combined"]
        worker_fn = _run_suite1_slot
        method_keys = ("nolang_wm", "regex_wm", "qwen_semlang_wm")
    elif args.suite == "suite2_spoken_conflict":
        scenarios = ["2A_accurate_relative", "2B_misdiagnosed_drift", "2C_misdiagnosed_fp"]
        worker_fn = _run_suite2_slot
        method_keys = ("rule_stage_wm", "naive_spoken_llm", "qwen_verified_wm")
    else:
        scenarios = ["tall_shield_192mm", "cryo_frost_icy", "combined_190_0105_75x"]
        worker_fn = _run_suite3_slot
        method_keys = ("rule_h0", "rule_stage_wm_h0", "qwen_impact_wm")

    if args.scenarios:
        if not set(args.scenarios) <= set(scenarios):
            parser.error(f"Valid scenarios for this suite are {scenarios}")
        scenarios = list(dict.fromkeys(args.scenarios))

    jobs = [
        {
            "env_seed": int(es),
            "scenario": sc,
            "utt_idx": idx,
            "autobio_dir": autobio_dir,
            "stage_wm": stage_wm,
            "base_url": str(args.base_url),
            "model": args.model,
            "body_only": args.body_only,
            "no_cryo_collar": args.no_cryo_collar,
            "budget": int(args.budget),
        }
        for idx, es in enumerate(args.env_seeds)
        for sc in scenarios
    ]

    by_key: dict[tuple[str, int], dict[str, Any]] = {}

    def _log(rec: dict[str, Any]) -> None:
        m_str = " ".join(f"{k}={rec[k]['final_success']}@{rec[k]['first_success_trial']}" for k in method_keys)
        print(f"[{args.suite}] sc={rec['scenario']} s={rec['env_seed']} | {m_str}", flush=True)

    if int(args.workers) <= 1:
        for job in jobs:
            rec = worker_fn(job)
            by_key[(str(rec["scenario"]), int(rec["env_seed"]))] = rec
            _log(rec)
    else:
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=mp.get_context("spawn"),
            max_tasks_per_child=1,
        ) as pool:
            futs = [pool.submit(worker_fn, j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                by_key[(str(rec["scenario"]), int(rec["env_seed"]))] = rec
                _log(rec)

    slots = [by_key[(sc, int(es))] for sc in scenarios for es in args.env_seeds]
    by_scenario = {
        sc: {mk: _agg([s for s in slots if s["scenario"] == sc], mk) for mk in method_keys}
        for sc in scenarios
    }
    aggregates = {mk: _agg(slots, mk) for mk in method_keys}
    summary = {
        "suite": args.suite,
        "model": args.model,
        "body_only": args.body_only,
        "cryo_collar": not args.no_cryo_collar,
        "env_seeds": list(args.env_seeds),
        "scenarios": scenarios,
        "budget": int(args.budget),
        "aggregates": aggregates,
        "by_scenario": by_scenario,
        "per_slot": slots,
    }
    (out_dir / "stage_iii_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"suite": args.suite, "aggregates": aggregates, "by_scenario": by_scenario}, indent=2))


if __name__ == "__main__":
    main()
