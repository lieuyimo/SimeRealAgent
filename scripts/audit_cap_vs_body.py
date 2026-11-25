"""Audit Cap-vs-Body grasp zones, passive MuJoCo finger-pad contacts, and constrained body-only pilots."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import multiprocessing as mp
from pathlib import Path
import random
import time
from typing import Any

from webar_bbo.autobio_evaluator import (
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AutoBioMuJoCoEvaluator,
    classify_grasp_contact_mode,
    classify_grasp_height_zone,
)
from webar_bbo.optimizers import FullAgenticWebARBBOOptimizer
from webar_bbo.protocol import (
    BlackBoxEvaluator,
    HintKind,
    HumanOracle,
    PARAM_BOUNDS,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
)
from webar_bbo.virtual_space import BarrierSpec, TubeGeometrySpec, VirtualSceneSpec
from webar_bbo.wm_optimizer import run_world_model_guided_episode
from webar_bbo.world_model import PortableStageWorldModel


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTOBIO_DIR = (REPO_ROOT / "third_party" / "AutoBio" / "autobio").resolve()
DEFAULT_STAGE_WM = (REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json").resolve()
DEFAULT_OUT_DIR = (REPO_ROOT / "experiments" / "cap_body_audit").resolve()
HELD_OUT_ENV_SEEDS: tuple[int, ...] = (1, 2, 4, 7, 9, 11)

ZONE_KEYS: tuple[str, ...] = ("body_zone", "cap_zone", "cap_top_envelope")
CONTACT_MODES: tuple[str, ...] = ("body", "mixed", "cap", "none")


def _empty_zone_counts() -> dict[str, int]:
    return {k: 0 for k in ZONE_KEYS}


def collect_historical_zone_audit(repo_root: Path) -> dict[str, Any]:
    """Read existing Stage I-III logs (read-only) and tabulate commanded grasp_height zones."""
    # Stage I 1D sweep
    s1_1d_ok = _empty_zone_counts()
    s1_1d_fail = _empty_zone_counts()
    p_pilot = repo_root / "experiments" / "pilot_1130" / "pilot_trials.jsonl"
    if p_pilot.is_file():
        for line in p_pilot.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source_backend") != "autobio_sim" or row.get("grasp_height_mm") is None:
                continue
            zone = classify_grasp_height_zone(float(row["grasp_height_mm"]) / 1000.0)
            target = s1_1d_ok if (row.get("failed_stage") == "none" and float(row.get("raw_score", 0.0)) > 0.0) else s1_1d_fail
            target[zone] += 1

    # Stage I v2 real-MuJoCo 7D benchmarks
    s1_v2_by_file: dict[str, Any] = {}
    s1_v2_tot_ok = _empty_zone_counts()
    s1_v2_tot_fail = _empty_zone_counts()
    for fname in (
        "autobio_7d_bbo_trials.jsonl",
        "autobio_hard_7d_bbo_trials.jsonl",
        "autobio_exp_a_trials.jsonl",
        "paired_recovery_3method_trials.jsonl",
    ):
        fpath = repo_root / "experiments" / "remote_webar4070_v2" / fname
        f_ok = _empty_zone_counts()
        f_fail = _empty_zone_counts()
        if fpath.is_file():
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                gh = (row.get("params") or {}).get("grasp_height")
                if gh is None:
                    continue
                ev_res = row.get("eval_result") if isinstance(row.get("eval_result"), dict) else row
                ok = bool(ev_res.get("success"))
                zone = classify_grasp_height_zone(float(gh))
                (f_ok if ok else f_fail)[zone] += 1
                (s1_v2_tot_ok if ok else s1_v2_tot_fail)[zone] += 1
        s1_v2_by_file[fname] = {
            "ok_total": sum(f_ok.values()),
            "ok_zones": f_ok,
            "fail_total": sum(f_fail.values()),
            "fail_zones": f_fail,
        }

    # Stage II closed-loop
    s2_trials_ok = _empty_zone_counts()
    s2_trials_fail = _empty_zone_counts()
    s2_first_succ = _empty_zone_counts()
    s2_episodes = 0
    for path_str in sorted(glob.glob(str(repo_root / "experiments/stage_ii_virtual_space/eval_*/stage_ii_eval_summary.json"))):
        doc = json.loads(Path(path_str).read_text(encoding="utf-8"))
        for row in doc.get("per_slot", []):
            for val in row.values():
                if not isinstance(val, dict) or "trials" not in val:
                    continue
                s2_episodes += 1
                got_first = False
                for tr in val["trials"]:
                    gh = (tr.get("params") or {}).get("grasp_height")
                    if gh is None:
                        continue
                    ok = bool(tr.get("success"))
                    zone = classify_grasp_height_zone(float(gh))
                    (s2_trials_ok if ok else s2_trials_fail)[zone] += 1
                    if ok and not got_first:
                        s2_first_succ[zone] += 1
                        got_first = True

    # Stage III n=54 matched episodes
    s3_suites: dict[str, Any] = {}
    s3_main_first_succ = _empty_zone_counts()
    s3_main_arms = {
        "suite1_semlang": "qwen_semlang_wm",
        "suite2_spoken_conflict": "qwen_verified_wm",
        "suite3_ood_impact": "qwen_impact_wm",
    }
    for suite in ("suite1_semlang", "suite2_spoken_conflict", "suite3_ood_impact"):
        fpath = repo_root / "experiments" / "stage_iii_agentic" / suite / "stage_iii_eval_summary.json"
        if not fpath.is_file():
            continue
        doc = json.loads(fpath.read_text(encoding="utf-8"))
        ps = doc.get("per_slot", [])
        arms = [k for k, v in ps[0].items() if isinstance(v, dict) and "trials" in v] if ps else []
        arm_breakdown: dict[str, Any] = {}
        for arm in arms:
            first_z = _empty_zone_counts()
            fails = 0
            ghs_mm: list[float] = []
            for row in ps:
                ar = row[arm]
                if not ar.get("final_success"):
                    fails += 1
                    continue
                for tr in ar.get("trials", []):
                    if tr.get("success") or tr.get("feasible") or tr.get("stable_insert"):
                        gh = (tr.get("params") or {}).get("grasp_height")
                        if gh is not None:
                            gh_f = float(gh)
                            ghs_mm.append(gh_f * 1000.0)
                            z = classify_grasp_height_zone(gh_f)
                            first_z[z] += 1
                            if arm == s3_main_arms.get(suite):
                                s3_main_first_succ[z] += 1
                        break
            arm_breakdown[arm] = {
                "successes": sum(first_z.values()),
                "failures": fails,
                "first_success_zones": first_z,
                "first_success_range_mm": [round(min(ghs_mm), 1), round(max(ghs_mm), 1)] if ghs_mm else None,
            }
        s3_suites[suite] = arm_breakdown

    return {
        "stage_i_1d_sweep": {
            "ok_total": sum(s1_1d_ok.values()),
            "ok_zones": s1_1d_ok,
            "fail_total": sum(s1_1d_fail.values()),
            "fail_zones": s1_1d_fail,
        },
        "stage_i_v2_7d": {
            "ok_total": sum(s1_v2_tot_ok.values()),
            "ok_zones": s1_v2_tot_ok,
            "fail_total": sum(s1_v2_tot_fail.values()),
            "fail_zones": s1_v2_tot_fail,
            "by_file": s1_v2_by_file,
        },
        "stage_ii_closed_loop": {
            "episodes": s2_episodes,
            "ok_trials_total": sum(s2_trials_ok.values()),
            "ok_trials_zones": s2_trials_ok,
            "fail_trials_total": sum(s2_trials_fail.values()),
            "fail_trials_zones": s2_trials_fail,
            "first_success_total": sum(s2_first_succ.values()),
            "first_success_zones": s2_first_succ,
        },
        "stage_iii_agentic": {
            "main_agent_pooled_successes": sum(s3_main_first_succ.values()),
            "main_agent_first_success_zones": s3_main_first_succ,
            "by_suite": s3_suites,
        },
    }


def _run_contact_sweep_job(job: dict[str, Any]) -> dict[str, Any]:
    autobio_dir = Path(job["autobio_dir"]).resolve()
    sweep_name = str(job["sweep_name"])
    variant = str(job["variant"])
    env_seed = int(job["env_seed"])
    heights_mm = [float(h) for h in job["heights_mm"]]
    fixed = dict(job["fixed_params"])
    scene_spec = job.get("scene_spec")
    ctx = AUTOBIO_7D_TASK_CONTEXT if variant == "nominal" else AUTOBIO_HARD_7D_TASK_CONTEXT

    ev = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir,
        env_seed=env_seed,
        variant=variant,
        collect_telemetry=True,
        scene_spec=scene_spec,
    )
    rows: list[dict[str, Any]] = []
    try:
        for gh_mm in heights_mm:
            params = SkillParams(
                grasp_height=gh_mm / 1000.0,
                approach_offset=float(fixed["approach_offset"]),
                grip_width=float(fixed["grip_width"]),
                lift_speed=float(fixed["lift_speed"]),
                pre_place_height=float(fixed["pre_place_height"]),
                insert_speed=float(fixed["insert_speed"]),
                release_height=float(fixed["release_height"]),
            )
            res = ev.evaluate(ctx, params)
            tele = ev.last_telemetry or {}
            cs = dict(tele.get("contact_summary") or {})
            mode = cs.get(
                "realized_contact_mode",
                classify_grasp_contact_mode(
                    int(cs.get("pad_body_hits", 0)),
                    int(cs.get("pad_cap_hits", 0)),
                    pad_body_peak_N=float(cs.get("pad_body_peak_N", 0.0)),
                    pad_cap_peak_N=float(cs.get("pad_cap_peak_N", 0.0)),
                ),
            )
            rows.append(
                {
                    "grasp_height_mm": gh_mm,
                    "grasp_height_zone": classify_grasp_height_zone(gh_mm / 1000.0),
                    "success": bool(res.success),
                    "failed_stage": res.failed_stage.value if res.failed_stage else None,
                    "objective_score": round(float(res.objective_score), 4),
                    "runtime_error": res.runtime_error,
                    "realized_contact_mode": mode,
                    "pad_body_hits": int(cs.get("pad_body_hits", 0)),
                    "pad_cap_hits": int(cs.get("pad_cap_hits", 0)),
                    "pad_body_peak_N": float(cs.get("pad_body_peak_N", 0.0)),
                    "pad_cap_peak_N": float(cs.get("pad_cap_peak_N", 0.0)),
                    "nonpad_cap_hits": int(cs.get("nonpad_cap_hits", 0)),
                }
            )
    finally:
        ev.close()

    pure_body_ok = [r["grasp_height_mm"] for r in rows if r["success"] and r["realized_contact_mode"] == "body" and r["pad_cap_hits"] == 0]
    strict_body_all = [r["grasp_height_mm"] for r in rows if r["realized_contact_mode"] == "body" and r["pad_cap_hits"] == 0]
    mixed_ok = [r["grasp_height_mm"] for r in rows if r["success"] and r["realized_contact_mode"] == "mixed"]
    cap_ok = [r["grasp_height_mm"] for r in rows if r["success"] and r["realized_contact_mode"] == "cap"]
    return {
        "sweep_name": sweep_name,
        "variant": variant,
        "env_seed": env_seed,
        "include_cryo_collar": bool((scene_spec or {}).get("barrier", {}).get("include_cryo_collar", variant == "cluttered_wet")),
        "rows": rows,
        "summary": {
            "pure_body_zero_cap_all_mm": strict_body_all,
            "pure_body_zero_cap_success_mm": pure_body_ok,
            "mixed_success_mm": mixed_ok,
            "cap_success_mm": cap_ok,
        },
    }


class ContactModeGuardedEvaluator(BlackBoxEvaluator):
    """Wrap AutoBioMuJoCoEvaluator with honest C_hard grasp-height / contact-mode enforcement."""

    def __init__(
        self,
        base: AutoBioMuJoCoEvaluator,
        *,
        max_grasp_height_m: float,
        require_contact_mode: str | None = None,
    ) -> None:
        self._base = base
        self.max_grasp_height_m = float(max_grasp_height_m)
        self.require_contact_mode = require_contact_mode
        self.audit_trials: list[dict[str, Any]] = []
        self.last_telemetry: dict[str, Any] | None = None

    @property
    def _expert(self) -> Any:
        return self._base._expert

    @property
    def scene_geometry(self) -> dict[str, Any] | None:
        return self._base.scene_geometry

    def reset_audit(self) -> None:
        self.audit_trials = []
        self.last_telemetry = None

    def close(self) -> None:
        self._base.close()

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        raw_res = self._base.evaluate(ctx, params, is_verification=is_verification)
        tele = dict(self._base.last_telemetry or {})
        self.last_telemetry = tele
        cs = dict(tele.get("contact_summary") or {})
        mode = str(cs.get("realized_contact_mode", "none"))
        gh_over = float(params.grasp_height) > self.max_grasp_height_m + 1e-6
        mode_mismatch = (
            self.require_contact_mode is not None
            and mode != self.require_contact_mode
        )
        violated = gh_over or mode_mismatch
        compliant_success = bool(raw_res.success and not violated and raw_res.runtime_error is None)

        self.audit_trials.append(
            {
                "trial_index": len(self.audit_trials) + 1,
                "params": {k: round(float(v), 5) for k, v in params.to_dict().items()},
                "grasp_height_mm": round(float(params.grasp_height) * 1000.0, 2),
                "grasp_height_zone": classify_grasp_height_zone(float(params.grasp_height)),
                "realized_contact_mode": mode,
                "pad_body_hits": int(cs.get("pad_body_hits", 0)),
                "pad_cap_hits": int(cs.get("pad_cap_hits", 0)),
                "pad_body_peak_N": float(cs.get("pad_body_peak_N", 0.0)),
                "pad_cap_peak_N": float(cs.get("pad_cap_peak_N", 0.0)),
                "nonpad_cap_hits": int(cs.get("nonpad_cap_hits", 0)),
                "raw_mujoco_success": bool(raw_res.success),
                "raw_failed_stage": raw_res.failed_stage.value if raw_res.failed_stage else None,
                "raw_objective_score": round(float(raw_res.objective_score), 4),
                "height_bound_violated": gh_over,
                "contact_mode_violated": mode_mismatch,
                "constraint_violated": violated,
                "compliant_success": compliant_success,
                "runtime_error": raw_res.runtime_error,
            }
        )

        if not violated:
            return raw_res

        # Mark hard constraint C_hard violation as GRASP failure so optimizers cannot latch onto cap grasps.
        return SkillEvalResult(
            params=params,
            success=False,
            failed_stage=StageName.GRASP,
            dropped=bool(raw_res.dropped),
            collided=True,
            max_tilt_rad=raw_res.max_tilt_rad,
            pos_error_m=raw_res.pos_error_m,
            exec_time_sec=raw_res.exec_time_sec,
            stage_margins={
                StageName.GRASP: -0.80,
                StageName.LIFT: 0.0,
                StageName.TRANSPORT: 0.0,
                StageName.INSERT: 0.0,
            },
            objective_score=-1.70,
            sim_ms=raw_res.sim_ms,
            is_verification=is_verification,
            executed_stages=[StageName.GRASP],
            runtime_error=raw_res.runtime_error,
        )


class ConstrainedGraspHumanOracle(HumanOracle):
    """WebAR oracle confined to a requested grasp-height corridor with misleading initial barrier cue."""

    def __init__(
        self,
        *,
        grasp_center_m: float,
        grasp_bounds_m: tuple[float, float],
        seed: int = 0,
    ) -> None:
        self.grasp_center_m = float(grasp_center_m)
        self.grasp_bounds_m = (float(grasp_bounds_m[0]), float(grasp_bounds_m[1]))
        self._rng = random.Random(seed)

    def _jitter(self, val: float, std: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val + self._rng.gauss(0.0, std)))

    def initial_hints(self, ctx: TaskContext) -> tuple[list[WebARSpatialHint], int, float]:
        del ctx
        g_lo, g_hi = self.grasp_bounds_m
        g_span = max(0.004, g_hi - g_lo)
        hints = [
            WebARSpatialHint(
                hint_id="hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width", "approach_offset"],
                prior_center={
                    "grasp_height": self.grasp_center_m,
                    "grip_width": 0.015,
                    "approach_offset": 0.055,
                },
                prior_std={
                    "grasp_height": round(0.45 * g_span, 4),
                    "grip_width": 0.004,
                    "approach_offset": 0.014,
                },
                hard_bounds={
                    "grasp_height": self.grasp_bounds_m,
                    "grip_width": (0.012, 0.022),
                },
                confidence=0.88,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance="Constrained barrel grasp band below screw cap",
            ),
            WebARSpatialHint(
                hint_id="hint_lift_caution",
                hint_kind=HintKind.SPEED_CAUTION_TAG,
                target_stage=StageName.LIFT,
                target_params=["lift_speed"],
                prior_center={"lift_speed": 0.14},
                prior_std={"lift_speed": 0.06},
                confidence=0.80,
                transfer_scope=TransferScope.TASK_SPECIFIC,
                source_utterance="Controlled lift speed to avoid wet slip",
            ),
            WebARSpatialHint(
                hint_id="hint_transport_clear",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": 0.115},
                prior_std={"pre_place_height": 0.012},
                hard_bounds={"pre_place_height": (0.090, 0.135)},
                confidence=0.85,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="Misjudged low barrier clearance below 164mm divider",
            ),
            WebARSpatialHint(
                hint_id="hint_insert_axis",
                hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                target_stage=StageName.INSERT,
                target_params=["insert_speed", "release_height"],
                prior_center={"insert_speed": 0.13, "release_height": 0.006},
                prior_std={"insert_speed": 0.05, "release_height": 0.004},
                hard_bounds={"release_height": (0.002, 0.016)},
                confidence=0.84,
                transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                source_utterance="Slow straight insertion and low release",
            ),
        ]
        return hints, 4, 8.5

    def answer_query(
        self,
        ctx: TaskContext,
        stage: StageName | None,
        last_result: SkillEvalResult | None,
    ) -> tuple[WebARSpatialHint, int, float]:
        del ctx, last_result
        g_lo, g_hi = self.grasp_bounds_m
        g_span = max(0.004, g_hi - g_lo)
        if stage == StageName.GRASP:
            gh = self._jitter(self.grasp_center_m, 0.2 * g_span, g_lo, g_hi)
            gw = self._jitter(0.014, 0.002, 0.012, 0.020)
            return (
                WebARSpatialHint(
                    hint_id="query_grasp_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width", "approach_offset"],
                    prior_center={"grasp_height": gh, "grip_width": gw, "approach_offset": 0.055},
                    prior_std={"grasp_height": round(0.40 * g_span, 4), "grip_width": 0.003, "approach_offset": 0.012},
                    hard_bounds={"grasp_height": self.grasp_bounds_m, "grip_width": (0.012, 0.020)},
                    confidence=0.92,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    source_utterance="Stage-targeted clarification inside constrained barrel corridor",
                ),
                2,
                6.0,
            )
        if stage == StageName.LIFT:
            lspd = self._jitter(0.12, 0.03, 0.06, 0.20)
            gw = self._jitter(0.014, 0.002, 0.012, 0.019)
            return (
                WebARSpatialHint(
                    hint_id="query_lift_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.LIFT,
                    target_params=["lift_speed", "grip_width"],
                    prior_center={"lift_speed": lspd, "grip_width": gw},
                    prior_std={"lift_speed": 0.04, "grip_width": 0.003},
                    hard_bounds={"lift_speed": (0.05, 0.22)},
                    confidence=0.90,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance="Slow lift and firm barrel pinch",
                ),
                2,
                6.0,
            )
        if stage == StageName.TRANSPORT:
            pre = self._jitter(0.194, 0.008, 0.176, 0.214)
            return (
                WebARSpatialHint(
                    hint_id="query_transport_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height", "approach_offset"],
                    prior_center={"pre_place_height": pre, "approach_offset": 0.055},
                    prior_std={"pre_place_height": 0.014, "approach_offset": 0.012},
                    hard_bounds={"pre_place_height": (0.174, 0.220)},
                    confidence=0.92,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance="Raise transport arc cleanly above 164mm divider wall",
                ),
                2,
                6.0,
            )
        rel = self._jitter(0.005, 0.002, 0.002, 0.010)
        ispd = self._jitter(0.12, 0.03, 0.05, 0.20)
        return (
            WebARSpatialHint(
                hint_id="query_insert_clarify",
                hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                target_stage=StageName.INSERT,
                target_params=["insert_speed", "release_height"],
                prior_center={"insert_speed": ispd, "release_height": rel},
                prior_std={"insert_speed": 0.04, "release_height": 0.004},
                hard_bounds={"release_height": (0.002, 0.012)},
                confidence=0.90,
                transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                source_utterance="Gentle axial insertion and low release",
            ),
            2,
            6.0,
        )


def _summarize_audit_run(audit_trials: list[dict[str, Any]], *, queries_used: int, wall_sec: float) -> dict[str, Any]:
    first_succ = next((int(tr["trial_index"]) for tr in audit_trials if tr["compliant_success"]), None)
    win_trial = next((tr for tr in audit_trials if tr["compliant_success"]), None)
    return {
        "compliant_success": first_succ is not None,
        "first_success_trial": first_succ,
        "winning_contact_mode": win_trial["realized_contact_mode"] if win_trial else None,
        "winning_grasp_height_mm": win_trial["grasp_height_mm"] if win_trial else None,
        "human_queries_used": int(queries_used),
        "total_trials": len(audit_trials),
        "constraint_violation_trials": sum(1 for tr in audit_trials if tr["constraint_violated"]),
        "cap_pad_contact_trials": sum(1 for tr in audit_trials if int(tr["pad_cap_hits"]) > 0),
        "raw_mujoco_success_trials": sum(1 for tr in audit_trials if tr["raw_mujoco_success"]),
        "runtime_errors": sum(1 for tr in audit_trials if tr["runtime_error"] is not None),
        "wall_sec": round(wall_sec, 2),
        "trials": audit_trials,
    }


def _run_pilot_episode_job(job: dict[str, Any]) -> dict[str, Any]:
    autobio_dir = Path(job["autobio_dir"]).resolve()
    stage_wm_path = Path(job["stage_wm"]).resolve()
    pilot_name = str(job["pilot_name"])
    es = int(job["env_seed"])
    opt_seed = int(job["opt_seed"])
    budget = int(job["budget"])
    human_budget = int(job["human_budget"])
    include_cryo_collar = bool(job["include_cryo_collar"])
    grasp_center_m = float(job["grasp_center_m"])
    grasp_bounds_m = (float(job["grasp_bounds_m"][0]), float(job["grasp_bounds_m"][1]))
    require_contact_mode = job.get("require_contact_mode")

    stage_wm = PortableStageWorldModel.from_json_file(stage_wm_path)

    spec = VirtualSceneSpec(
        scene_id=f"{pilot_name}_s{es}",
        split="ood_test",
        env_seed=es,
        variant="cluttered_wet",
        tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
        barrier=BarrierSpec(
            enabled=True,
            x_m=0.300,
            y_m=0.0,
            height_m=0.164,
            include_cryo_collar=include_cryo_collar,
            include_target_collar=False,
        ),
    )
    scene_spec_dict = None if include_cryo_collar else spec.to_dict()

    base_eval = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir,
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=scene_spec_dict,
    )
    try:
        if base_eval.scene_geometry is not None:
            spec.source_pos_m = tuple(float(v) for v in base_eval.scene_geometry["source_pos_m"])  # type: ignore[assignment]
            spec.target_pos_m = tuple(float(v) for v in base_eval.scene_geometry["target_pos_m"])  # type: ignore[assignment]
        else:
            base_eval._expert.reset(seed=es)
            spec.source_pos_m = tuple(float(v) for v in base_eval._expert.object.get_body_pose(base_eval._expert.data).pos)  # type: ignore[assignment]
            spec.target_pos_m = tuple(float(v) for v in base_eval._expert.tube_end_pos)  # type: ignore[assignment]

        guarded = ContactModeGuardedEvaluator(
            base_eval,
            max_grasp_height_m=grasp_bounds_m[1],
            require_contact_mode=require_contact_mode,
        )

        # Arm 1: Stage I Dual-Evidence Rule
        guarded.reset_audit()
        orc_rule = ConstrainedGraspHumanOracle(
            grasp_center_m=grasp_center_m,
            grasp_bounds_m=grasp_bounds_m,
            seed=opt_seed,
        )
        hints_rule, _, _ = orc_rule.initial_hints(AUTOBIO_HARD_7D_TASK_CONTEXT)
        t0 = time.perf_counter()
        _recs, rule_sum = FullAgenticWebARBBOOptimizer().optimize(
            guarded,
            AUTOBIO_HARD_7D_TASK_CONTEXT,
            budget=budget,
            human_budget=human_budget,
            oracle=orc_rule,
            initial_hints=hints_rule,
            seed=opt_seed,
            prior_regime=f"{pilot_name}_misleading",
        )
        rule_out = _summarize_audit_run(
            list(guarded.audit_trials),
            queries_used=rule_sum.human_queries_used,
            wall_sec=time.perf_counter() - t0,
        )

        # Arm 2: Stage II 4-Stage Structured WM (rule_wm)
        guarded.reset_audit()
        orc_wm = ConstrainedGraspHumanOracle(
            grasp_center_m=grasp_center_m,
            grasp_bounds_m=grasp_bounds_m,
            seed=opt_seed,
        )
        hints_wm, _, _ = orc_wm.initial_hints(AUTOBIO_HARD_7D_TASK_CONTEXT)
        t1 = time.perf_counter()
        wm_raw = run_world_model_guided_episode(
            evaluator=guarded,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=spec,
            oracle=orc_wm,
            initial_hints=hints_wm,
            residual_mm=1.6,
            wm=stage_wm,
            arbiter_mode="rule_wm",
            budget=budget,
            human_budget=human_budget,
            seed=opt_seed,
        )
        wm_out = _summarize_audit_run(
            list(guarded.audit_trials),
            queries_used=int(wm_raw.get("human_queries_used", 0)),
            wall_sec=time.perf_counter() - t1,
        )

        return {
            "pilot_name": pilot_name,
            "env_seed": es,
            "stage_i_rule": rule_out,
            "stage_ii_rule_wm": wm_out,
        }
    finally:
        base_eval.close()


def _aggregate_pilot(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    runs = [r[arm] for r in rows]
    n = len(runs)
    succ = sum(1 for x in runs if x["compliant_success"])
    firsts = [float(x["first_success_trial"]) for x in runs if x["compliant_success"] and x["first_success_trial"] is not None]
    mode_hist = dict(Counter(x["winning_contact_mode"] for x in runs if x["compliant_success"] and x["winning_contact_mode"]))
    total_trials = sum(int(x["total_trials"]) for x in runs)
    viol_trials = sum(int(x["constraint_violation_trials"]) for x in runs)
    cap_trials = sum(int(x["cap_pad_contact_trials"]) for x in runs)
    return {
        "count": n,
        "compliant_successes": succ,
        "compliant_success_rate": round(succ / n, 4) if n else 0.0,
        "mean_first_success_trial": round(sum(firsts) / len(firsts), 2) if firsts else None,
        "winning_contact_modes": {k: mode_hist.get(k, 0) for k in CONTACT_MODES if mode_hist.get(k, 0) > 0},
        "total_trials": total_trials,
        "constraint_violation_trials": viol_trials,
        "cap_pad_contact_trials": cap_trials,
        "cap_pad_violation_rate": round(cap_trials / total_trials, 4) if total_trials else 0.0,
        "raw_mujoco_success_trials": sum(int(x["raw_mujoco_success_trials"]) for x in runs),
        "mean_queries": round(sum(int(x["human_queries_used"]) for x in runs) / n, 2) if n else 0.0,
        "runtime_errors": sum(int(x["runtime_errors"]) for x in runs),
    }


def _format_markdown_report(summary: dict[str, Any]) -> str:
    hist = summary["historical_zone_audit"]
    sweeps = summary["mujoco_pad_contact_sweeps"]
    pilots = summary["constrained_pilots"]
    lines = [
        "# Cap vs. Body Grasp Contact Audit & Body-Only Verification",
        "",
        "Generated by `scripts/audit_cap_vs_body.py` using AutoBio MuJoCo 3.3.0 finger-pad telemetry (`pad_body_hits` vs `pad_cap_hits`).",
        "",
        "## 1. Historical Commanded `grasp_height` Zone Breakdown (Stage I-III)",
        "",
        f"- AutoBio 50 mL geometry (`centrifuge_50ml_screw.xml`): barrel `[0, 114.65] mm` (`r=13.0-14.0 mm`), rigid screw cap `[107.25, 119.65] mm` (`r=17.6-17.75 mm`).",
        f"- Stage I 1D sweep (`n=15`): OK `{hist['stage_i_1d_sweep']['ok_zones']}`, FAIL `{hist['stage_i_1d_sweep']['fail_zones']}`.",
        f"- Stage I v2 7D (`1,566` rollouts): OK `{hist['stage_i_v2_7d']['ok_zones']}`, FAIL `{hist['stage_i_v2_7d']['fail_zones']}`.",
        f"- Stage II closed-loop (`{hist['stage_ii_closed_loop']['episodes']}` eps): OK `{hist['stage_ii_closed_loop']['ok_trials_zones']}`, First-success `{hist['stage_ii_closed_loop']['first_success_zones']}`.",
        f"- Stage III main agent (`{hist['stage_iii_agentic']['main_agent_pooled_successes']}/54` wins): First-success zones `{hist['stage_iii_agentic']['main_agent_first_success_zones']}`.",
        "",
        "## 2. Live MuJoCo Finger-Pad Contact Sweeps",
        "",
    ]
    for sname, sdata in sweeps.items():
        s_sum = sdata["summary"]
        lines.append(
            f"- **{sname}** (`seed={sdata['env_seed']}`, `include_cryo_collar={sdata['include_cryo_collar']}`): "
            f"pure-body OK (0 cap-pad hits) = `{s_sum['pure_body_zero_cap_success_mm']}`, "
            f"mixed OK = `{s_sum['mixed_success_mm']}`, cap OK = `{s_sum['cap_success_mm']}`."
        )
    lines.extend(["", "## 3. Constrained 6-Layout Held-Out Pilots (`B=12, H=2`, Misleading Barrier Cue)", ""])
    lines.append("| Pilot | Arm | Compliant Succ | Mean 1st Succ | Winning Pad Modes | Cap-Pad Trials / Total | Violations |")
    lines.append("| :--- | :--- | :---: | :---: | :--- | :---: | :---: |")
    for pname, pdata in pilots.items():
        for arm in ("stage_i_rule", "stage_ii_rule_wm"):
            agg = pdata["aggregates"][arm]
            lines.append(
                f"| `{pname}` | `{arm}` | {agg['compliant_successes']}/{agg['count']} | "
                f"{agg['mean_first_success_trial']} | `{agg['winning_contact_modes']}` | "
                f"{agg['cap_pad_contact_trials']}/{agg['total_trials']} | {agg['constraint_violation_trials']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Cap vs. Body pad contacts and run constrained body-only pilots.")
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--opt-seed", type=int, default=0)
    args = parser.parse_args()

    autobio_dir = args.autobio_dir.resolve()
    stage_wm_path = args.stage_wm.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(8, int(args.workers)))

    t_start = time.perf_counter()
    print("[1/3] Collecting historical Stage I-III grasp-height zone audit...", flush=True)
    hist_audit = collect_historical_zone_audit(REPO_ROOT)

    sweep_jobs: list[dict[str, Any]] = [
        {
            "sweep_name": "nominal",
            "variant": "nominal",
            "env_seed": 0,
            "autobio_dir": str(autobio_dir),
            "heights_mm": [65.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 104.0, 107.0, 112.0, 115.0, 120.0, 125.0, 130.0, 132.5],
            "fixed_params": {
                "approach_offset": 0.055,
                "grip_width": 0.020,
                "lift_speed": 0.20,
                "pre_place_height": 0.110,
                "insert_speed": 0.18,
                "release_height": 0.006,
            },
            "scene_spec": None,
        },
        {
            "sweep_name": "wet_nocryo",
            "variant": "cluttered_wet",
            "env_seed": 1,
            "autobio_dir": str(autobio_dir),
            "heights_mm": [70.0, 75.0, 78.0, 80.0, 82.0, 85.0, 90.0, 95.0, 100.0, 104.0, 107.0, 112.0, 120.0],
            "fixed_params": {
                "approach_offset": 0.055,
                "grip_width": 0.014,
                "lift_speed": 0.12,
                "pre_place_height": 0.195,
                "insert_speed": 0.12,
                "release_height": 0.006,
            },
            "scene_spec": {
                "scene_id": "wet_nocryo_s1",
                "split": "ood_test",
                "env_seed": 1,
                "variant": "cluttered_wet",
                "tube": {"mass_scale": 6.0, "friction": 0.14},
                "barrier": {
                    "enabled": True,
                    "x_m": 0.300,
                    "y_m": 0.0,
                    "height_m": 0.164,
                    "include_cryo_collar": False,
                    "include_target_collar": False,
                },
            },
        },
        {
            "sweep_name": "cluttered_wet",
            "variant": "cluttered_wet",
            "env_seed": 1,
            "autobio_dir": str(autobio_dir),
            "heights_mm": [92.0, 96.0, 100.0, 102.0, 104.0, 105.0, 107.0, 112.0, 118.0, 124.0, 130.0],
            "fixed_params": {
                "approach_offset": 0.055,
                "grip_width": 0.014,
                "lift_speed": 0.12,
                "pre_place_height": 0.195,
                "insert_speed": 0.12,
                "release_height": 0.006,
            },
            "scene_spec": None,
        },
    ]

    print(f"[2/3] Running {len(sweep_jobs)} real MuJoCo finger-pad sweeps (workers={workers})...", flush=True)
    sweeps_by_name: dict[str, Any] = {}
    if workers <= 1:
        for job in sweep_jobs:
            res = _run_contact_sweep_job(job)
            sweeps_by_name[res["sweep_name"]] = res
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            max_tasks_per_child=1,
        ) as pool:
            for fut in as_completed([pool.submit(_run_contact_sweep_job, j) for j in sweep_jobs]):
                res = fut.result()
                sweeps_by_name[res["sweep_name"]] = res
                print(f"  sweep done: {res['sweep_name']} -> {res['summary']}", flush=True)

    # Empirical strict zero-cap pure-body ceiling from wet_nocryo sweep (keep <= 82.0 mm where pad_cap_hits == 0)
    wet_pure_ok = sweeps_by_name["wet_nocryo"]["summary"]["pure_body_zero_cap_success_mm"]
    body_ceiling_mm = max(wet_pure_ok) if wet_pure_ok else 80.0
    body_bounds_m = (0.068, round(body_ceiling_mm / 1000.0, 4))
    print(f"[3/3] Running 6-layout held-out Pilots A (strict body <= {body_ceiling_mm:.1f}mm) & B (sub-105mm)...", flush=True)

    pilot_specs = [
        {
            "pilot_name": "pilot_a_strict_body_only",
            "include_cryo_collar": False,
            "grasp_center_m": 0.076,
            "grasp_bounds_m": list(body_bounds_m),
            "require_contact_mode": "body",
        },
        {
            "pilot_name": "pilot_b_cluttered_wet_sub105",
            "include_cryo_collar": True,
            "grasp_center_m": 0.102,
            "grasp_bounds_m": [0.095, 0.105],
            "require_contact_mode": None,
        },
    ]
    pilot_jobs: list[dict[str, Any]] = [
        {
            **ps,
            "env_seed": int(es),
            "opt_seed": int(args.opt_seed),
            "budget": int(args.budget),
            "human_budget": int(args.human_budget),
            "autobio_dir": str(autobio_dir),
            "stage_wm": str(stage_wm_path),
        }
        for ps in pilot_specs
        for es in HELD_OUT_ENV_SEEDS
    ]

    pilot_rows_map: dict[tuple[str, int], dict[str, Any]] = {}
    if workers <= 1:
        for job in pilot_jobs:
            row = _run_pilot_episode_job(job)
            pilot_rows_map[(row["pilot_name"], int(row["env_seed"]))] = row
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            max_tasks_per_child=1,
        ) as pool:
            for fut in as_completed([pool.submit(_run_pilot_episode_job, j) for j in pilot_jobs]):
                row = fut.result()
                pilot_rows_map[(row["pilot_name"], int(row["env_seed"]))] = row
                r1 = row["stage_i_rule"]
                r2 = row["stage_ii_rule_wm"]
                print(
                    f"  [{row['pilot_name']} s={row['env_seed']}] "
                    f"rule={r1['compliant_success']}@{r1['first_success_trial']}(mode={r1['winning_contact_mode']},cap={r1['cap_pad_contact_trials']}) "
                    f"wm={r2['compliant_success']}@{r2['first_success_trial']}(mode={r2['winning_contact_mode']},cap={r2['cap_pad_contact_trials']},viol={r2['constraint_violation_trials']})",
                    flush=True,
                )

    pilots_out: dict[str, Any] = {}
    for ps in pilot_specs:
        pname = ps["pilot_name"]
        rows = [pilot_rows_map[(pname, int(es))] for es in HELD_OUT_ENV_SEEDS]
        pilots_out[pname] = {
            "config": {k: v for k, v in ps.items()},
            "env_seeds": list(HELD_OUT_ENV_SEEDS),
            "aggregates": {
                "stage_i_rule": _aggregate_pilot(rows, "stage_i_rule"),
                "stage_ii_rule_wm": _aggregate_pilot(rows, "stage_ii_rule_wm"),
            },
            "per_slot": rows,
        }

    summary = {
        "geometry_reference": {
            "source_xml": "third_party/AutoBio/autobio/model/object/centrifuge_50ml_screw.xml",
            "body_z_range_mm": [0.0, 114.65],
            "body_outer_radius_mm": 13.9,
            "cap_z_range_mm": [107.25, 119.65],
            "cap_outer_radius_mm": 17.75,
            "native_eef_grasp_z_mm": 114.65,
            "gripper_pad_span_mm": 37.5,
            "cryo_collar_top_mm": 92.0,
        },
        "historical_zone_audit": hist_audit,
        "mujoco_pad_contact_sweeps": {k: sweeps_by_name[k] for k in ("nominal", "wet_nocryo", "cluttered_wet")},
        "constrained_pilots": pilots_out,
        "wall_sec": round(time.perf_counter() - t_start, 2),
    }

    (out_dir / "cap_body_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "cap_body_audit_report.md").write_text(
        _format_markdown_report(summary), encoding="utf-8"
    )
    print(f"Audit complete in {summary['wall_sec']}s -> {out_dir / 'cap_body_audit_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
