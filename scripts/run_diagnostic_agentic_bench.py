"""Benchmark Telemetry-Grounded Diagnostic Agentic BBO on AutoBio MuJoCo 3.3.0.

Supports:
  --preflight-only : Verify live qwen38 strict JSON-schema endpoint compatibility.
  --smoke-slot11   : Fast live smoke test on held-out env_seed=11 (misleading, B=12, H=2)
                     plus 1 overlapping-residual FN case with t=1..3 warmup parity check.
  --suite multilayout6 : Matched Rule vs DiagnosticAgentic across 6 held-out layouts
                         (env_seed in {1, 4, 11, 2, 7, 9}, cluttered_wet, misleading, B=12, H=2).
  --suite overlap80    : Matched 80-condition overlapping-residual benchmark vs archived
                         Rule/Fixed/Static plus Hybrid & Unguarded Qwen38 baselines.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Callable

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_overlapping_residual_bench as overlap  # noqa: E402
import run_paired_recovery_3method as recovery  # noqa: E402
from run_qwen_matched_recovery import (  # noqa: E402
    FIXED,
    REGIMES,
    RULE,
    STATIC,
    case_key,
    compare,
    group_metrics,
    load_reference,
    read_json,
    read_rows,
    save_json,
)
from webar_bbo import (  # noqa: E402
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AgentActionType,
    AutoBioMuJoCoEvaluator,
    AutoBioWebARHumanOracle,
    FullAgenticWebARBBOOptimizer,
    GaussianProcessRBF,
    PARAM_BOUNDS,
    PARAM_NAMES,
    STAGE_PARAM_SUBSPACE,
    SkillParams,
    StageName,
    expected_improvement,
    norm_cdf,
    sample_candidates,
)
from webar_bbo.diagnostic_agent import (  # noqa: E402
    DiagnosticAgenticPolicy,
    apply_bound_overrides,
    extract_physical_cues,
    select_farthest_anchor,
    summarize_trial_for_agent,
)
from webar_bbo.spatial_guidance import (  # noqa: E402
    compile_webar_hints_to_prior,
    prior_weight_at_point,
    update_hint_reliabilities,
)


AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
MULTILAYOUT_ENV_SEEDS: tuple[int, ...] = (1, 4, 11, 2, 7, 9)
DEFAULT_REF_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "overlapping_residual"
DEFAULT_UNGUARDED_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "qwen38_matched_v1_20261123"
DEFAULT_HYBRID_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "qwen38_guardrailed_hybrid_v1_20261123"
DEFAULT_MULTI_OUT = REPO_ROOT / "experiments" / "route_a_validation" / "diagnostic_multilayout6_v1"
DEFAULT_OVERLAP_OUT = REPO_ROOT / "experiments" / "route_a_validation" / "diagnostic_overlap80_v1"

_TELE_EVALUATORS: dict[tuple[str, int], AutoBioMuJoCoEvaluator] = {}


def get_telemetry_evaluator(variant: str, env_seed: int) -> AutoBioMuJoCoEvaluator:
    key = (variant, int(env_seed))
    if key not in _TELE_EVALUATORS:
        _TELE_EVALUATORS[key] = AutoBioMuJoCoEvaluator(
            AUTOBIO_DIR,
            env_seed=int(env_seed),
            variant=variant,
            collect_telemetry=True,
        )
    return _TELE_EVALUATORS[key]


def _hints_without_params(hints: list[Any], excluded: set[str]) -> list[Any]:
    if not excluded:
        return hints
    cleaned = copy.deepcopy(hints)
    for h in cleaned:
        for pname in excluded:
            h.prior_center.pop(pname, None)
            h.prior_std.pop(pname, None)
            h.hard_bounds.pop(pname, None)
    return cleaned


def _extract_best_grasp_params(history: list[dict[str, Any]]) -> dict[str, float] | None:
    """Return grasp/lift parameters from the most recent trial achieving grip_N >= 30 N."""
    for row in reversed(history):
        lift_p = (row.get("tele_stage_peaks") or {}).get("lift") or {}
        if float(lift_p.get("gN", 0.0)) >= 30.0:
            p = row.get("params") or {}
            return {
                k: float(p[k])
                for k in ("grasp_height", "grip_width", "lift_speed")
                if k in p
            }
    return None


def _make_human_op_record(
    trial_index: int,
    op: str,
    res: Any,
    params: SkillParams,
    cues: list[str],
) -> dict[str, Any]:
    return {
        "t": int(trial_index),
        "op": op,
        "success": bool(res.success),
        "failed_stage": res.failed_stage.value if res.failed_stage is not None else None,
        "params": {k: round(float(v), 4) for k, v in params.to_dict().items()},
        "physical_cues": cues,
    }


def _is_same_stage_repick_failure(last_human_op: dict[str, Any] | None) -> bool:
    """Return True iff the last human intervention was repick:<stage> and failed at that exact <stage>."""
    if not last_human_op:
        return False
    op = str(last_human_op.get("op", ""))
    if not op.startswith("repick:") or bool(last_human_op.get("success")):
        return False
    target = op.split(":", 1)[1]
    return last_human_op.get("failed_stage") == target


def _patch_repick_hints_onto_base(
    base_u: list[float],
    repick_hints: list[Any],
) -> list[float]:
    patched = list(base_u)
    for hint in repick_hints:
        for pname, pval in hint.prior_center.items():
            pidx = PARAM_NAMES.index(pname)
            lo, hi = PARAM_BOUNDS[pname]
            patched[pidx] = max(0.0, min(1.0, (float(pval) - lo) / (hi - lo)))
    return patched


def _params_to_unit(params: SkillParams) -> list[float]:
    return [
        (float(getattr(params, p)) - PARAM_BOUNDS[p][0])
        / (PARAM_BOUNDS[p][1] - PARAM_BOUNDS[p][0])
        for p in PARAM_NAMES
    ]


def _best_stage_progress_u(
    trial_history: list[dict[str, Any]],
    fallback_u: list[float],
) -> list[float]:
    phys = [r for r in trial_history if not r.get("runtime_error")]
    if not phys:
        return list(fallback_u)
    best = max(
        phys,
        key=lambda r: (
            1 if r["success"] else 0,
            len(r["executed_stages"]),
            float(r["min_exec_margin"]),
            float(r["objective_score"]),
        ),
    )
    return list(best["u"])


def _seed_center_from_hints(hints: list[Any]) -> list[float] | None:
    if not hints:
        return None
    u_sum = [0.0] * len(PARAM_NAMES)
    w_sum = [0.0] * len(PARAM_NAMES)
    for h in hints:
        w = max(0.05, float(h.confidence))
        for p, val in h.prior_center.items():
            idx = PARAM_NAMES.index(p)
            lo, hi = PARAM_BOUNDS[p]
            u = max(0.0, min(1.0, (float(val) - lo) / (hi - lo)))
            u_sum[idx] += w * u
            w_sum[idx] += w
    if not any(w > 0.0 for w in w_sum):
        return None
    return [
        u_sum[i] / w_sum[i] if w_sum[i] > 0.0 else 0.5
        for i in range(len(PARAM_NAMES))
    ]


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k_lo = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k_lo + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def _rank_wilcoxon_signed_p(diffs: list[float]) -> float:
    """Two-sided asymptotic Wilcoxon signed-rank p-value (handles ties safely, stdlib-only)."""
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        t = j - i + 1
        if t > 1:
            tie_corr += t * (t * t - 1)
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    w_pos = sum(r for d, r in zip(nz, ranks) if d > 0.0)
    w_neg = sum(r for d, r in zip(nz, ranks) if d < 0.0)
    w_min = min(w_pos, w_neg)
    mean_w = 0.25 * n * (n + 1)
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0.0:
        return 1.0
    z = (abs(w_min - mean_w) - 0.5) / math.sqrt(var_w)
    if z <= 0.0:
        return 1.0
    p = math.erfc(z / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p)), 6)


def run_diagnostic_overlap_episode(
    *,
    evaluator: AutoBioMuJoCoEvaluator,
    ctx: Any,
    setting: dict[str, Any],
    condition_id: str,
    is_drifted: bool,
    is_good_suggestion: bool,
    regime_name: str,
    residual_spec: dict[str, Any],
    policy: DiagnosticAgenticPolicy,
    budget: int = 12,
    human_budget: int = 2,
) -> dict[str, Any]:
    """Run one 80-condition matched overlap episode with DiagnosticAgenticPolicy + 50 Hz telemetry."""
    opt_seed = int(setting["opt_seed"])
    variant = str(setting["variant"])
    rng = random.Random(opt_seed * 100 + recovery.CONDITIONS.index((condition_id, is_drifted, is_good_suggestion)))
    oracle = recovery.MappedWebARRecoveryOracle(
        variant=variant,
        is_drifted=is_drifted,
        is_good_suggestion=is_good_suggestion,
        seed=opt_seed * 1000 + (17 if is_drifted else 7),
    )
    oracle._grounding_residual_mm = float(residual_spec["initial_residual_mm"])
    active_hints, init_clicks, init_sec, obs_residual_mm = oracle.initial_observation()

    dim = len(PARAM_NAMES)
    X: list[list[float]] = []
    y_obj: list[float] = []
    X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
    y_stages: dict[StageName, list[float]] = {st: [] for st in StageName}
    y_agg_feas: list[float] = []

    trial_logs: list[dict[str, Any]] = []
    agent_history: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    best_feas_obj: float | None = None
    best_feas_u: list[float] | None = None
    verified_best = False
    first_succ: int | None = None
    queries_used = 0
    realign_calls = 0
    repick_calls = 0
    refine_calls = 0
    rollback_calls = 0
    realign_done = False
    repick_done_stages: set[StageName] = set()
    total_human_clicks = init_clicks
    total_human_sec = init_sec
    runtime_error_count = 0

    bounds_override: dict[str, tuple[float, float]] | None = None
    focus_override: list[str] | None = None
    anchor_override: list[float] | None = None
    overridden_params: set[str] = set()
    refine_stall_count = 0
    override_best_stages = 0
    override_best_agg = -999.0
    last_human_op: dict[str, Any] | None = None
    last_human_op_trial = 0
    repick_hints_accum: list[Any] = []

    for t in range(1, budget + 1):
        clicks = init_clicks if t == 1 else 0
        sec = init_sec if t == 1 else 0.0
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        is_verify = False

        compiled_bounds, valid_hints = compile_webar_hints_to_prior(
            active_hints,
            min_confidence_for_hard_bounds=0.35,
        )
        eff_bounds = bounds_override if bounds_override is not None else compiled_bounds
        center = recovery._seed_center(valid_hints)

        if t <= 3 or len(X) < 2:
            cands = sample_candidates(
                36,
                dim,
                rng,
                bounds_dict=compiled_bounds,
                local_centers=[center] if center else None,
            )
            u_next = max(
                cands,
                key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random(),
            )
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            stage_gps: dict[StageName, GaussianProcessRBF | None] = {}
            for st in StageName:
                if len(X_stages[st]) >= 2:
                    gp_s = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
                    gp_s.fit(X_stages[st], y_stages[st])
                    stage_gps[st] = gp_s
                else:
                    stage_gps[st] = None

            bottleneck = recovery._identify_bottleneck(trial_logs, stage_gps, best_feas_u)
            phys_logs = [r for r in trial_logs if r["runtime_error"] is None]
            recent_fails = sum(1 for r in phys_logs[-3:] if not r["success"])
            stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)
            last_failed = bool(phys_logs and not phys_logs[-1]["success"])

            if bounds_override is not None and refine_stall_count >= 2 and best_feas_obj is None:
                bounds_override = None
                focus_override = None
                anchor_override = None
                overridden_params = set()
                refine_stall_count = 0
                override_best_stages = 0
                override_best_agg = -999.0
                eff_bounds = compiled_bounds
                rollback_calls += 1

            chosen: dict[str, Any] | None = None
            do_verify = best_feas_u is not None and not verified_best and t == budget
            if not do_verify:
                avail_repick = [st.value for st in StageName if st not in repick_done_stages]
                if best_feas_u is None and stagnating and queries_used < human_budget:
                    tier1_allowed: list[str] = []
                    if not realign_done:
                        tier1_allowed.append("REALIGN")
                    if avail_repick:
                        tier1_allowed.append("REPICK")
                    allowed = tier1_allowed or ["REFINE_BO_REGION", "EXPLORE"]
                    repick_state = avail_repick if "REPICK" in allowed else []
                elif (best_feas_u is None and last_failed) or stagnating:
                    allowed = ["REFINE_BO_REGION", "EXPLORE"]
                    repick_state = []
                else:
                    allowed = []
                    repick_state = []

                if allowed:
                    since_op = (
                        [r for r in agent_history if r["t"] >= last_human_op_trial]
                        if last_human_op_trial > 0
                        else agent_history
                    )
                    state = {
                        "trial_index": t,
                        "remaining_rollouts": budget - t + 1,
                        "remaining_queries": human_budget - queries_used,
                        "grounding_residual_mm": obs_residual_mm,
                        "bottleneck_stage": (bottleneck or StageName.GRASP).value,
                        "has_feasible_candidate": best_feas_u is not None,
                        "allowed_actions": allowed,
                        "allowed_repick_stages": repick_state,
                        "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                        "latest_trial": agent_history[-1],
                        "last_human_op": last_human_op,
                        "same_stage_repick_failed": _is_same_stage_repick_failure(last_human_op),
                        "best_grasp_params": _extract_best_grasp_params(agent_history),
                        "recent_rollouts": since_op[-3:],
                    }
                    chosen = policy.decide(state)
                    decisions.append(
                        {
                            "trial_index": t,
                            "state": state,
                            "decision": chosen,
                        }
                    )

            if do_verify:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            elif chosen is not None and chosen["action"] == "REALIGN":
                active_hints, q_clicks, q_sec, obs_residual_mm = oracle.realign()
                realign_done = True
                repick_hints_accum = []
                realign_calls += 1
                queries_used += 1
                clicks += q_clicks
                sec += q_sec
                total_human_clicks += q_clicks
                total_human_sec += q_sec
                action = AgentActionType.ASK_HUMAN
                recovery_op = "realign"
                bounds_override = None
                focus_override = None
                anchor_override = None
                overridden_params = set()
                refine_stall_count = 0
                override_best_stages = 0
                override_best_agg = -999.0
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = compiled_bounds
                center = recovery._seed_center(valid_hints)
                u_next = center if center is not None else X[-1]
            elif chosen is not None and chosen["action"] == "REPICK":
                q_stage = StageName(chosen["target_stage"])
                new_hint, q_clicks, q_sec, obs_residual_mm = oracle.repick(q_stage)
                active_hints.append(new_hint)
                repick_hints_accum.append(new_hint)
                repick_done_stages.add(q_stage)
                repick_calls += 1
                queries_used += 1
                clicks += q_clicks
                sec += q_sec
                total_human_clicks += q_clicks
                total_human_sec += q_sec
                action = AgentActionType.ASK_HUMAN
                recovery_op = f"repick:{q_stage.value}"
                bounds_override = None
                focus_override = None
                anchor_override = None
                overridden_params = set()
                refine_stall_count = 0
                override_best_stages = 0
                override_best_agg = -999.0
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = compiled_bounds
                center = recovery._seed_center(valid_hints)
                base_u = (
                    list(best_feas_u)
                    if best_feas_u is not None
                    else _best_stage_progress_u(trial_logs, X[-1])
                )
                u_next = _patch_repick_hints_onto_base(base_u, repick_hints_accum)
            else:
                if chosen is not None and chosen["action"] == "REFINE_BO_REGION":
                    refine_calls += 1
                    recovery_op = f"refine:{chosen['physical_diagnosis']}"
                    was_override_active = bounds_override is not None
                    bounds_override = apply_bound_overrides(compiled_bounds, chosen["bound_adjustments"])
                    overridden_params = {
                        str(a["param"])
                        for a in chosen["bound_adjustments"]
                        if isinstance(a, dict) and str(a.get("param", "")) in PARAM_BOUNDS
                    }
                    focus_override = chosen["focus_params"] or None
                    eff_bounds = bounds_override
                    if not was_override_active:
                        refine_stall_count = 0
                        override_best_stages = max(
                            (len(r["executed_stages"]) for r in phys_logs), default=1
                        )
                        override_best_agg = max(y_agg_feas) if y_agg_feas else -999.0
                    mode = chosen["anchor_mode"]
                    if mode == "farthest_from_failure":
                        failed_pts = [r["u"] for r in phys_logs if not r["success"]]
                        anchor_override = select_farthest_anchor(failed_pts, eff_bounds, rng)
                    elif mode == "best_stage_progress":
                        anchor_override = _best_stage_progress_u(trial_logs, X[-1])
                    else:
                        anchor_override = None

                pw_hints = _hints_without_params(valid_hints, overridden_params) if overridden_params else valid_hints
                acq_center = recovery._seed_center(pw_hints)

                local_centers: list[list[float]] = []
                if anchor_override is not None:
                    local_centers.append(anchor_override)
                if best_feas_u is not None:
                    local_centers.append(best_feas_u)
                else:
                    local_centers.append(_best_stage_progress_u(trial_logs, X[-1]))
                if acq_center is not None:
                    local_centers.append(acq_center)

                if focus_override:
                    sub_indices = [PARAM_NAMES.index(p) for p in focus_override]
                elif bottleneck is not None:
                    sub_indices = [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]]
                else:
                    sub_indices = None

                cands = sample_candidates(
                    84,
                    dim,
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                beta_decay = 2.4 / max(1, t - 2)
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    joint_pof = 1.0
                    for gp_s in stage_gps.values():
                        if gp_s is None:
                            joint_pof *= 0.5
                        else:
                            ms, ss = gp_s.predict(u)
                            joint_pof *= norm_cdf(ms / max(1e-6, ss))
                    pw = prior_weight_at_point(u, pw_hints) ** beta_decay if pw_hints else 1.0
                    acq = (
                        joint_pof * (0.25 + 0.75 * pw)
                        if best_feas_obj is None
                        else (expected_improvement(m_y, s_y, best_y) + 1e-4) * joint_pof * pw
                    )
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

        params = SkillParams.from_unit(u_next)
        res = evaluator.evaluate(ctx, params, is_verification=is_verify)
        tele = evaluator.last_telemetry

        obs_stages = res.executed_stages if res.executed_stages else list(StageName)
        min_exec_margin = min(res.stage_margins[st] for st in obs_stages)

        if res.runtime_error is not None:
            runtime_error_count += 1
            if bounds_override is not None:
                refine_stall_count += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            for st in obs_stages:
                X_stages[st].append(u_next)
                y_stages[st].append(res.stage_margins[st])
            y_agg_feas.append(min_exec_margin)
            if active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)
            if bounds_override is not None:
                n_obs = len(obs_stages)
                if (
                    res.success
                    or n_obs > override_best_stages
                    or (n_obs == override_best_stages and min_exec_margin > override_best_agg + 1e-4)
                ):
                    refine_stall_count = 0
                    override_best_stages = max(override_best_stages, n_obs)
                    override_best_agg = max(override_best_agg, min_exec_margin)
                else:
                    refine_stall_count += 1

        if res.success:
            if first_succ is None:
                first_succ = t
            if best_feas_obj is None or res.objective_score > best_feas_obj:
                best_feas_obj = res.objective_score
                best_feas_u = list(u_next)
                verified_best = is_verify
            elif is_verify:
                verified_best = True

        trial_logs.append(
            {
                "overlap_regime": regime_name,
                "setting_id": setting["setting_id"],
                "variant": variant,
                "condition_id": condition_id,
                "is_drifted": is_drifted,
                "is_good_suggestion": is_good_suggestion,
                "opt_seed": opt_seed,
                "trial_index": t,
                "action_taken": action.value,
                "recovery_op": recovery_op,
                "observable_grounding_residual_mm": obs_residual_mm,
                "success": bool(res.success),
                "failed_stage": res.failed_stage.value if res.failed_stage else None,
                "executed_stages": [s.value for s in res.executed_stages],
                "runtime_error": res.runtime_error,
                "objective_score": round(float(res.objective_score), 4),
                "min_exec_margin": round(float(min_exec_margin), 4),
                "params": params.to_dict(),
                "u": list(u_next),
                "is_verification": is_verify,
                "human_queries_used": queries_used,
                "telemetry": tele,
            }
        )
        agent_history.append(
            summarize_trial_for_agent(
                trial_index=t,
                action_taken=action.value,
                recovery_op=recovery_op,
                params=params,
                res=res,
                telemetry=tele,
            )
        )
        if action == AgentActionType.ASK_HUMAN:
            last_human_op_trial = t
            last_human_op = _make_human_op_record(
                t,
                recovery_op,
                res,
                params,
                agent_history[-1]["physical_cues"],
            )

    pstats = policy.stats()
    run_row = {
        "overlap_regime": regime_name,
        "setting_id": setting["setting_id"],
        "variant": variant,
        "env_seed": setting["env_seed"],
        "opt_seed": opt_seed,
        "condition_id": condition_id,
        "is_drifted": is_drifted,
        "is_good_suggestion": is_good_suggestion,
        "initial_grounding_residual_mm": float(residual_spec["initial_residual_mm"]),
        "is_false_positive": bool(residual_spec["is_false_positive"]),
        "is_false_negative": bool(residual_spec["is_false_negative"]),
        "method": "diagnostic_agentic",
        "total_rollouts": len(trial_logs),
        "first_success_trial": first_succ,
        "final_success": best_feas_obj is not None,
        "best_feasible_objective": round(float(best_feas_obj), 4) if best_feas_obj is not None else None,
        "verified_best": verified_best,
        "human_queries_used": queries_used,
        "realign_calls": realign_calls,
        "repick_calls": repick_calls,
        "refine_calls": refine_calls,
        "rollback_calls": rollback_calls,
        "total_human_clicks": total_human_clicks,
        "total_human_sec": round(total_human_sec, 3),
        "runtime_error_count": runtime_error_count,
        **pstats,
    }
    return {
        "run": run_row,
        "rollouts": [{k: v for k, v in r.items() if k != "u"} for r in trial_logs],
        "decisions": decisions,
    }


def run_multilayout_slot_comparison(
    *,
    env_seed: int,
    base_url: str,
    key_file: Path,
    regime: str = "misleading",
    seed: int = 0,
    budget: int = 12,
    human_budget: int = 2,
    policy_factory: Callable[[], DiagnosticAgenticPolicy] | None = None,
) -> dict[str, Any]:
    """Run matched Rule (FullAgenticWebARBBOOptimizer) vs DiagnosticAgentic on one env_seed."""
    ev = get_telemetry_evaluator("cluttered_wet", env_seed)
    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT
    api_key = key_file.read_text(encoding="utf-8").strip() if key_file.is_file() else None

    # 1. Rule arm (FullAgenticWebARBBOOptimizer)
    oracle_rule = AutoBioWebARHumanOracle(regime=regime, seed=100 + seed, variant="cluttered_wet")
    init_hints_rule, _, _ = oracle_rule.initial_hints(ctx)
    rule_opt = FullAgenticWebARBBOOptimizer()
    t0 = time.perf_counter()
    rule_recs, rule_sum = rule_opt.optimize(
        ev,
        ctx,
        budget=budget,
        human_budget=human_budget,
        oracle=oracle_rule,
        initial_hints=init_hints_rule,
        seed=seed,
        prior_regime=regime,
    )
    rule_wall = round(time.perf_counter() - t0, 2)

    # 2. Telemetry-Grounded Diagnostic Agentic arm (identical initial RNG & t=1..3 warmup)
    oracle = AutoBioWebARHumanOracle(regime=regime, seed=100 + seed, variant="cluttered_wet")
    active_hints, init_clicks, init_sec = oracle.initial_hints(ctx)
    rng = random.Random(seed)
    dim = len(PARAM_NAMES)
    policy = (
        policy_factory()
        if policy_factory is not None
        else DiagnosticAgenticPolicy(base_urls=(base_url,), api_key=api_key)
    )

    X: list[list[float]] = []
    y_obj: list[float] = []
    X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
    y_stages: dict[StageName, list[float]] = {st: [] for st in StageName}
    y_agg_feas: list[float] = []
    diag_trials: list[dict[str, Any]] = []
    agent_history: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []

    best_feas_obj: float | None = None
    best_feas_u: list[float] | None = None
    verified_best = False
    first_succ: int | None = None
    queries_used = 0
    asked_stages: set[StageName] = set()
    refine_calls = 0
    rollback_calls = 0
    runtime_error_count = 0
    total_clicks = 0
    total_sec = 0.0

    bounds_override: dict[str, tuple[float, float]] | None = None
    focus_override: list[str] | None = None
    anchor_override: list[float] | None = None
    overridden_params: set[str] = set()
    refine_stall_count = 0
    override_best_stages = 0
    override_best_agg = -999.0
    last_human_op: dict[str, Any] | None = None
    last_human_op_trial = 0
    repick_hints_accum: list[Any] = []

    t_diag0 = time.perf_counter()
    for t in range(1, budget + 1):
        clicks = init_clicks if t == 1 else 0
        sec = init_sec if t == 1 else 0.0
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        is_verify = False

        compiled_bounds, valid_hints = compile_webar_hints_to_prior(
            active_hints, min_confidence_for_hard_bounds=0.35
        )
        eff_bounds = bounds_override if bounds_override is not None else compiled_bounds
        seed_center = _seed_center_from_hints(valid_hints)

        if t <= 3 or len(X) < 2:
            cands = sample_candidates(
                36,
                dim,
                rng,
                bounds_dict=compiled_bounds,
                local_centers=[seed_center] if seed_center else None,
            )
            u_next = (
                max(
                    cands,
                    key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random(),
                )
                if valid_hints
                else cands[0]
            )
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            stage_gps: dict[StageName, GaussianProcessRBF | None] = {}
            for st in StageName:
                if len(X_stages[st]) >= 2:
                    gp_s = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
                    gp_s.fit(X_stages[st], y_stages[st])
                    stage_gps[st] = gp_s
                else:
                    stage_gps[st] = None

            bottleneck = recovery._identify_bottleneck(diag_trials, stage_gps, best_feas_u)
            phys_logs = [r for r in diag_trials if r["runtime_error"] is None]
            recent_fails = sum(1 for r in phys_logs[-3:] if not r["success"])
            stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)
            last_failed = bool(phys_logs and not phys_logs[-1]["success"])

            if bounds_override is not None and refine_stall_count >= 2 and best_feas_obj is None:
                bounds_override = None
                focus_override = None
                anchor_override = None
                overridden_params = set()
                refine_stall_count = 0
                override_best_stages = 0
                override_best_agg = -999.0
                eff_bounds = compiled_bounds
                rollback_calls += 1

            do_verify = best_feas_u is not None and not verified_best and t == budget
            chosen: dict[str, Any] | None = None
            if not do_verify:
                avail_repick = [st.value for st in StageName if st not in asked_stages]
                if best_feas_u is None and stagnating and queries_used < human_budget:
                    tier1_allowed = ["REPICK"] if avail_repick else []
                    allowed = tier1_allowed or ["REFINE_BO_REGION", "EXPLORE"]
                    repick_state = avail_repick if "REPICK" in allowed else []
                elif (best_feas_u is None and last_failed) or stagnating:
                    allowed = ["REFINE_BO_REGION", "EXPLORE"]
                    repick_state = []
                else:
                    allowed = []
                    repick_state = []

                if allowed:
                    since_op = (
                        [r for r in agent_history if r["t"] >= last_human_op_trial]
                        if last_human_op_trial > 0
                        else agent_history
                    )
                    state = {
                        "trial_index": t,
                        "remaining_rollouts": budget - t + 1,
                        "remaining_queries": human_budget - queries_used,
                        "grounding_residual_mm": 1.4,
                        "bottleneck_stage": (bottleneck or StageName.GRASP).value,
                        "has_feasible_candidate": best_feas_u is not None,
                        "allowed_actions": allowed,
                        "allowed_repick_stages": repick_state,
                        "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                        "latest_trial": agent_history[-1],
                        "last_human_op": last_human_op,
                        "same_stage_repick_failed": _is_same_stage_repick_failure(last_human_op),
                        "best_grasp_params": _extract_best_grasp_params(agent_history),
                        "recent_rollouts": since_op[-3:],
                    }
                    chosen = policy.decide(state)
                    decisions.append({"trial_index": t, "state": state, "decision": chosen})

            if do_verify:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            elif chosen is not None and chosen["action"] == "REPICK":
                q_stage = StageName(chosen["target_stage"])
                new_hint, q_clicks, q_sec = oracle.answer_query(
                    ctx,
                    stage=q_stage,
                    last_result=None,
                )
                active_hints.append(new_hint)
                repick_hints_accum.append(new_hint)
                asked_stages.add(q_stage)
                queries_used += 1
                clicks += q_clicks
                sec += q_sec
                action = AgentActionType.ASK_HUMAN
                recovery_op = f"repick:{q_stage.value}"
                bounds_override = None
                focus_override = None
                anchor_override = None
                overridden_params = set()
                refine_stall_count = 0
                override_best_stages = 0
                override_best_agg = -999.0
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = compiled_bounds
                seed_center = _seed_center_from_hints(valid_hints)
                base_u = (
                    list(best_feas_u)
                    if best_feas_u is not None
                    else _best_stage_progress_u(diag_trials, X[-1])
                )
                u_next = _patch_repick_hints_onto_base(base_u, repick_hints_accum)
            else:
                if chosen is not None and chosen["action"] == "REFINE_BO_REGION":
                    refine_calls += 1
                    recovery_op = f"refine:{chosen['physical_diagnosis']}"
                    was_override_active = bounds_override is not None
                    bounds_override = apply_bound_overrides(compiled_bounds, chosen["bound_adjustments"])
                    overridden_params = {
                        str(a["param"])
                        for a in chosen["bound_adjustments"]
                        if isinstance(a, dict) and str(a.get("param", "")) in PARAM_BOUNDS
                    }
                    focus_override = chosen["focus_params"] or None
                    eff_bounds = bounds_override
                    if not was_override_active:
                        refine_stall_count = 0
                        override_best_stages = max(
                            (len(r["executed_stages"]) for r in phys_logs), default=1
                        )
                        override_best_agg = max(y_agg_feas) if y_agg_feas else -999.0
                    mode = chosen["anchor_mode"]
                    if mode == "farthest_from_failure":
                        failed_pts = [r["u"] for r in phys_logs if not r["success"]]
                        anchor_override = select_farthest_anchor(failed_pts, eff_bounds, rng)
                    elif mode == "best_stage_progress":
                        anchor_override = _best_stage_progress_u(diag_trials, X[-1])
                    else:
                        anchor_override = None

                pw_hints = _hints_without_params(valid_hints, overridden_params) if overridden_params else valid_hints
                acq_center = _seed_center_from_hints(pw_hints)

                local_centers: list[list[float]] = []
                if anchor_override is not None:
                    local_centers.append(anchor_override)
                if best_feas_u is not None:
                    local_centers.append(best_feas_u)
                else:
                    local_centers.append(_best_stage_progress_u(diag_trials, X[-1]))
                if acq_center is not None:
                    local_centers.append(acq_center)

                if focus_override:
                    sub_indices = [PARAM_NAMES.index(p) for p in focus_override]
                elif bottleneck is not None:
                    sub_indices = [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]]
                else:
                    sub_indices = None

                cands = sample_candidates(
                    84,
                    dim,
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                beta_decay = 2.4 / max(1, t - 2)
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    joint_pof = 1.0
                    for gp_s in stage_gps.values():
                        if gp_s is None:
                            joint_pof *= 0.5
                        else:
                            ms, ss = gp_s.predict(u)
                            joint_pof *= norm_cdf(ms / max(1e-6, ss))
                    pw = prior_weight_at_point(u, pw_hints) ** beta_decay if pw_hints else 1.0
                    acq = (
                        joint_pof * (0.25 + 0.75 * pw)
                        if best_feas_obj is None
                        else (expected_improvement(m_y, s_y, best_y) + 1e-4) * joint_pof * pw
                    )
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

        params = SkillParams.from_unit(u_next)
        res = ev.evaluate(ctx, params, is_verification=is_verify)
        tele = ev.last_telemetry
        obs_stages = res.executed_stages if res.executed_stages else list(StageName)
        min_exec_margin = min(res.stage_margins[st] for st in obs_stages)
        total_clicks += clicks
        total_sec += sec

        if res.runtime_error is not None:
            runtime_error_count += 1
            if bounds_override is not None:
                refine_stall_count += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            for st in obs_stages:
                X_stages[st].append(u_next)
                y_stages[st].append(res.stage_margins[st])
            y_agg_feas.append(min_exec_margin)
            if active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)
            if bounds_override is not None:
                n_obs = len(obs_stages)
                if (
                    res.success
                    or n_obs > override_best_stages
                    or (n_obs == override_best_stages and min_exec_margin > override_best_agg + 1e-4)
                ):
                    refine_stall_count = 0
                    override_best_stages = max(override_best_stages, n_obs)
                    override_best_agg = max(override_best_agg, min_exec_margin)
                else:
                    refine_stall_count += 1

        if res.success:
            if first_succ is None:
                first_succ = t
            if best_feas_obj is None or res.objective_score > best_feas_obj:
                best_feas_obj = res.objective_score
                best_feas_u = list(u_next)
                verified_best = is_verify
            elif is_verify:
                verified_best = True

        diag_trials.append(
            {
                "trial_index": t,
                "action_taken": action.value,
                "recovery_op": recovery_op,
                "success": bool(res.success),
                "failed_stage": res.failed_stage.value if res.failed_stage else None,
                "executed_stages": [s.value for s in res.executed_stages],
                "runtime_error": res.runtime_error,
                "objective_score": round(float(res.objective_score), 4),
                "min_exec_margin": round(float(min_exec_margin), 4),
                "params": params.to_dict(),
                "u": list(u_next),
                "human_queries_used": queries_used,
                "telemetry": tele,
            }
        )
        agent_history.append(
            summarize_trial_for_agent(
                trial_index=t,
                action_taken=action.value,
                recovery_op=recovery_op,
                params=params,
                res=res,
                telemetry=tele,
            )
        )
        if action == AgentActionType.ASK_HUMAN:
            last_human_op_trial = t
            last_human_op = _make_human_op_record(
                t,
                recovery_op,
                res,
                params,
                agent_history[-1]["physical_cues"],
            )

    # Verify strict t=1..3 warm-up parity between Rule and DiagnosticAgentic
    for r_rec, d_rec in zip(rule_recs[:3], diag_trials[:3], strict=True):
        if (
            abs(r_rec.eval_result.objective_score - d_rec["objective_score"]) > 2e-4
            or r_rec.eval_result.success != d_rec["success"]
            or (r_rec.eval_result.failed_stage.value if r_rec.eval_result.failed_stage else None) != d_rec["failed_stage"]
        ):
            raise RuntimeError(f"Warmup mismatch on env_seed={env_seed} trial={d_rec['trial_index']}")

    diag_wall = round(time.perf_counter() - t_diag0, 2)
    diag_summary = {
        "env_seed": env_seed,
        "regime": regime,
        "seed": seed,
        "method": "diagnostic_agentic",
        "final_success": best_feas_obj is not None,
        "first_success_trial": first_succ,
        "best_feasible_objective": round(float(best_feas_obj), 4) if best_feas_obj is not None else None,
        "verified_best": verified_best,
        "human_queries_used": queries_used,
        "asked_stages": sorted(s.value for s in asked_stages),
        "refine_calls": refine_calls,
        "rollback_calls": rollback_calls,
        "total_human_clicks": total_clicks,
        "total_human_sec": round(total_sec, 2),
        "runtime_error_count": runtime_error_count,
        "wall_sec": diag_wall,
        **policy.stats(),
    }
    rule_summary = {
        "env_seed": env_seed,
        "regime": regime,
        "seed": seed,
        "method": "rule",
        "final_success": bool(rule_sum.final_success),
        "first_success_trial": rule_sum.first_success_trial,
        "best_feasible_objective": round(float(rule_sum.best_feasible_objective), 4)
        if rule_sum.best_feasible_objective is not None
        else None,
        "verified_best": bool(rule_sum.verified_best),
        "human_queries_used": int(rule_sum.human_queries_used),
        "total_human_clicks": int(rule_sum.total_human_clicks),
        "total_human_sec": round(float(rule_sum.total_human_sec), 2),
        "runtime_error_count": sum(1 for r in rule_recs if r.eval_result.runtime_error is not None),
        "wall_sec": rule_wall,
    }
    return {
        "env_seed": env_seed,
        "warmup_parity_ok": True,
        "rule_summary": rule_summary,
        "rule_records": [r.to_dict() for r in rule_recs],
        "diagnostic_summary": diag_summary,
        "diagnostic_rollouts": [{k: v for k, v in r.items() if k != "u"} for r in diag_trials],
        "diagnostic_decisions": decisions,
    }


def _run_multilayout_worker(job: tuple[int, str, Path]) -> dict[str, Any]:
    es, url, key_file = job
    return run_multilayout_slot_comparison(env_seed=es, base_url=url, key_file=key_file)


def _run_overlap_worker(job: tuple[dict, dict, str, Path]) -> dict[str, Any]:
    prior, setting, url, key_file = job
    api_key = key_file.read_text(encoding="utf-8").strip() if key_file.is_file() else None
    policy = DiagnosticAgenticPolicy(base_urls=(url,), api_key=api_key)
    ev = get_telemetry_evaluator(prior["variant"], setting["env_seed"])
    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if prior["variant"] == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT
    return run_diagnostic_overlap_episode(
        evaluator=ev,
        ctx=ctx,
        setting=setting,
        condition_id=prior["condition_id"],
        is_drifted=bool(prior["is_drifted"]),
        is_good_suggestion=bool(prior["is_good_suggestion"]),
        regime_name=prior["overlap_regime"],
        residual_spec={
            "initial_residual_mm": float(prior["initial_grounding_residual_mm"]),
            "is_false_positive": bool(prior["is_false_positive"]),
            "is_false_negative": bool(prior["is_false_negative"]),
        },
        policy=policy,
    )


def _check_overlap_warmup(record: dict[str, Any], frozen_trials: list[dict[str, Any]]) -> None:
    obs_fields = ("params", "success", "failed_stage", "executed_stages", "objective_score", "runtime_error")
    for cur, ref in zip(record["rollouts"][:3], frozen_trials[:3], strict=True):
        for f in obs_fields:
            if cur[f] != ref[f]:
                raise RuntimeError(
                    f"Warm-up diverged on {case_key(record['run'])} trial={cur['trial_index']} field={f}: {cur[f]} vs {ref[f]}"
                )


def _write_multilayout_summary(out_dir: Path, results: list[dict[str, Any]]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "multilayout6_results.json", results)
    rule_runs = [r["rule_summary"] for r in results]
    diag_runs = [r["diagnostic_summary"] for r in results]
    rule_succ = sum(1 for r in rule_runs if r["final_success"])
    diag_succ = sum(1 for r in diag_runs if r["final_success"])
    paired = {
        "diagnostic_only": sum(d["final_success"] and not r["final_success"] for d, r in zip(diag_runs, rule_runs)),
        "rule_only": sum(r["final_success"] and not d["final_success"] for d, r in zip(diag_runs, rule_runs)),
        "both": sum(d["final_success"] and r["final_success"] for d, r in zip(diag_runs, rule_runs)),
        "neither": sum(not d["final_success"] and not r["final_success"] for d, r in zip(diag_runs, rule_runs)),
    }
    summary = {
        "suite": "multilayout6",
        "env_seeds": list(MULTILAYOUT_ENV_SEEDS),
        "rule_successes": rule_succ,
        "diagnostic_successes": diag_succ,
        "total_slots": len(results),
        "paired_vs_rule": paired,
        "rule_mean_queries": round(statistics.mean(r["human_queries_used"] for r in rule_runs), 2),
        "diagnostic_mean_queries": round(statistics.mean(r["human_queries_used"] for r in diag_runs), 2),
        "diagnostic_total_refines": sum(r["refine_calls"] for r in diag_runs),
        "diagnostic_total_rollbacks": sum(r["rollback_calls"] for r in diag_runs),
        "diagnostic_total_api_errors": sum(r["api_error_count"] for r in diag_runs),
        "diagnostic_total_fallbacks": sum(r["fallback_count"] for r in diag_runs),
        "per_slot": [
            {
                "env_seed": r["env_seed"],
                "rule_success": r["rule_summary"]["final_success"],
                "rule_first_succ": r["rule_summary"]["first_success_trial"],
                "rule_queries": r["rule_summary"]["human_queries_used"],
                "diag_success": r["diagnostic_summary"]["final_success"],
                "diag_first_succ": r["diagnostic_summary"]["first_success_trial"],
                "diag_queries": r["diagnostic_summary"]["human_queries_used"],
                "diag_refines": r["diagnostic_summary"]["refine_calls"],
                "diag_rollbacks": r["diagnostic_summary"]["rollback_calls"],
                "diag_fallbacks": r["diagnostic_summary"]["fallback_count"],
            }
            for r in results
        ],
    }
    save_json(out_dir / "multilayout6_summary.json", summary)
    return summary


def _write_overlap80_summary(
    out_dir: Path,
    diag_records: dict[tuple[str, str, str], dict[str, Any]],
    baselines: dict[tuple[str, str, str, str], dict[str, Any]],
    hybrid_dir: Path,
    unguarded_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(diag_records.keys())
    diag_rows = [diag_records[k]["run"] for k in keys]
    rule_rows = [baselines[RULE, *k] for k in keys]
    fixed_rows = [baselines[FIXED, "shared_baseline", k[1], k[2]] for k in keys]
    static_rows = [baselines[STATIC, "shared_baseline", k[1], k[2]] for k in keys]

    def _load_qwen_map(d: Path, arm_key: str) -> list[dict[str, Any]] | None:
        p = d / "matched_runs.jsonl"
        if not p.is_file():
            return None
        rows = read_rows(p)
        by_k: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in rows:
            item = r[arm_key] if arm_key in r and isinstance(r[arm_key], dict) else r
            if "final_success" not in item:
                return None
            by_k[case_key(r)] = item
        return [by_k[k] for k in keys] if set(by_k) >= set(keys) else None

    hybrid_rows = _load_qwen_map(hybrid_dir, "hybrid_qwen38")
    unguarded_rows = _load_qwen_map(unguarded_dir, "qwen38")

    arms: dict[str, list[dict[str, Any]]] = {
        "diagnostic_agentic": diag_rows,
        "rule": rule_rows,
        "fixed": fixed_rows,
        "static": static_rows,
    }
    if hybrid_rows is not None:
        arms["hybrid_qwen38"] = hybrid_rows
    if unguarded_rows is not None:
        arms["unguarded_qwen38"] = unguarded_rows

    overall = {name: group_metrics(rows) for name, rows in arms.items()}
    by_regime = {
        reg: {
            name: group_metrics([r for r, k in zip(rows, keys) if k[0] == reg])
            for name, rows in arms.items()
        }
        for reg in REGIMES
    }
    paired_stats: dict[str, Any] = {}
    diag_rounds = [r["first_success_trial"] or 13 for r in diag_rows]
    for name, rows in arms.items():
        if name == "diagnostic_agentic":
            continue
        cmp = compare(diag_rows, rows)
        b_only = cmp["qwen_only"]
        r_only = cmp["baseline_only"]
        other_rounds = [r["first_success_trial"] or 13 for r in rows]
        paired_stats[name] = {
            **cmp,
            "mcnemar_exact_p": _exact_mcnemar_p(b_only, r_only),
            "wilcoxon_round_p": _rank_wilcoxon_signed_p([d - o for d, o in zip(diag_rounds, other_rounds)]),
        }

    with (out_dir / "matched_runs.jsonl").open("w", encoding="utf-8") as fh:
        for k in keys:
            fh.write(json.dumps(diag_records[k]["run"], ensure_ascii=True) + "\n")

    summary = {
        "suite": "overlap80",
        "conditions": len(keys),
        "overall": overall,
        "by_regime": by_regime,
        "paired_vs_diagnostic": paired_stats,
        "diagnostic_ops": {
            "total_calls": sum(r["calls"] for r in diag_rows),
            "total_api_errors": sum(r["api_error_count"] for r in diag_rows),
            "total_fallbacks": sum(r["fallback_count"] for r in diag_rows),
            "total_downgrades": sum(r["downgrade_count"] for r in diag_rows),
            "total_realigns": sum(r["realign_calls"] for r in diag_rows),
            "total_repicks": sum(r["repick_calls"] for r in diag_rows),
            "total_refines": sum(r["refine_calls"] for r in diag_rows),
            "total_rollbacks": sum(r["rollback_calls"] for r in diag_rows),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in diag_rows),
            "total_completion_tokens": sum(r["completion_tokens"] for r in diag_rows),
        },
    }
    save_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic Agentic BBO MuJoCo benchmarks")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-slot11", action="store_true")
    parser.add_argument("--smoke-v2", action="store_true")
    parser.add_argument("--summarize-overlap", action="store_true")
    parser.add_argument("--suite", choices=["multilayout6", "overlap80"])
    parser.add_argument("--base-url", default="http://100.64.0.64:8001/v1")
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/webar-bbo/qwen38.key")
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REF_DIR)
    parser.add_argument("--hybrid-dir", type=Path, default=DEFAULT_HYBRID_DIR)
    parser.add_argument("--unguarded-dir", type=Path, default=DEFAULT_UNGUARDED_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.summarize_overlap:
        out_dir = (args.out_dir or DEFAULT_OVERLAP_OUT).resolve()
        ckpt_dir = out_dir / "cases"
        cases, baselines, archived = load_reference(args.reference_dir)
        records: dict[tuple[str, str, str], dict[str, Any]] = {}
        for key in sorted(cases.keys()):
            cpath = ckpt_dir / f"{key[0]}__{key[1]}__{key[2]}.json"
            if not cpath.is_file():
                raise FileNotFoundError(f"Missing cached overlap case checkpoint: {cpath}")
            rec = read_json(cpath)
            _check_overlap_warmup(rec, archived[RULE, *key])
            records[key] = rec
        summary = _write_overlap80_summary(
            out_dir, records, baselines, args.hybrid_dir, args.unguarded_dir
        )
        print(json.dumps(summary, ensure_ascii=True, indent=2))
        return

    api_key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file.is_file() else None
    probe = DiagnosticAgenticPolicy(base_urls=(args.base_url,), api_key=api_key)
    pre = probe.preflight()
    print(json.dumps({"preflight": pre}, ensure_ascii=True, indent=2))
    if not pre["ok"]:
        raise RuntimeError(f"Live endpoint preflight failed: {pre}")
    if args.preflight_only:
        return

    if args.smoke_v2:
        def _trace_v2(dec_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "t": d["trial_index"],
                    "action": d["decision"].get("action"),
                    "target_stage": d["decision"].get("target_stage"),
                    "physical_diagnosis": d["decision"].get("physical_diagnosis"),
                    "bound_adjustments": d["decision"].get("bound_adjustments"),
                    "_used_fallback": d["decision"].get("_used_fallback"),
                    "_downgraded": d["decision"].get("_downgraded"),
                }
                for d in dec_list
            ]

        cases, _, archived = load_reference(args.reference_dir)
        m_out: dict[str, Any] = {}
        for es in (1, 11):
            slot_res = run_multilayout_slot_comparison(
                env_seed=es,
                base_url=args.base_url,
                key_file=args.key_file,
            )
            m_out[f"env_{es}"] = {
                "warmup_parity_ok": slot_res["warmup_parity_ok"],
                "rule": slot_res["rule_summary"],
                "diagnostic": slot_res["diagnostic_summary"],
                "trace": _trace_v2(slot_res["diagnostic_decisions"]),
            }

        ov_keys = [
            ("overlap_0pct", "setting4_cluttered_wet_s1", "C2_acc_bad"),
            ("overlap_0pct", "setting5_cluttered_wet_s2", "C4_drift_bad"),
            ("overlap_10pct", "setting4_cluttered_wet_s1", "C3_drift_good"),
        ]
        ov_out: dict[str, Any] = {}
        for k in ov_keys:
            prior, setting = cases[k]
            rec = _run_overlap_worker((prior, setting, args.base_url, args.key_file))
            _check_overlap_warmup(rec, archived[RULE, *k])
            ov_out["__".join(k)] = {
                "run": rec["run"],
                "trace": _trace_v2(rec["decisions"]),
            }
        print(json.dumps({"multilayout": m_out, "overlap": ov_out}, ensure_ascii=True, indent=2))
        return

    if args.smoke_slot11:
        def _compact_trace(dec_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "t": d["trial_index"],
                    "action": d["decision"].get("action"),
                    "target_stage": d["decision"].get("target_stage"),
                    "physical_diagnosis": d["decision"].get("physical_diagnosis"),
                    "bound_adjustments": d["decision"].get("bound_adjustments"),
                    "_used_fallback": d["decision"].get("_used_fallback"),
                    "_fallback_reason": d["decision"].get("_fallback_reason"),
                    "_downgraded": d["decision"].get("_downgraded"),
                }
                for d in dec_list
            ]

        cases, _, archived = load_reference(args.reference_dir)
        slot11 = run_multilayout_slot_comparison(
            env_seed=11,
            base_url=args.base_url,
            key_file=args.key_file,
        )
        sample_key = ("overlap_0pct", "setting3_cluttered_wet_s0", "C4_drift_bad")
        prior, setting = cases[sample_key]
        ov_smoke = _run_overlap_worker((prior, setting, args.base_url, args.key_file))
        _check_overlap_warmup(ov_smoke, archived[RULE, *sample_key])
        print(
            json.dumps(
                {
                    "slot11": {
                        "rule": slot11["rule_summary"],
                        "diagnostic": slot11["diagnostic_summary"],
                        "slot11_trials": [
                            {
                                "t": r["trial_index"],
                                "op": r["recovery_op"],
                                "success": r["success"],
                                "failed_stage": r["failed_stage"],
                                "obj": r["objective_score"],
                                "cues": extract_physical_cues(r["failed_stage"], r["telemetry"]),
                            }
                            for r in slot11["diagnostic_rollouts"]
                        ],
                        "decision_trace": _compact_trace(slot11["diagnostic_decisions"]),
                    },
                    "overlap_smoke": ov_smoke["run"],
                    "overlap_decision_trace": _compact_trace(ov_smoke["decisions"]),
                },
                ensure_ascii=True,
                indent=2,
            )
        )
        return

    if args.suite == "multilayout6":
        out_dir = (args.out_dir or DEFAULT_MULTI_OUT).resolve()
        ckpt_dir = out_dir / "slots"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        by_seed: dict[int, dict[str, Any]] = {}
        todo_seeds: list[int] = []
        for es in MULTILAYOUT_ENV_SEEDS:
            slot_path = ckpt_dir / f"env_{es}.json"
            if slot_path.is_file():
                by_seed[es] = read_json(slot_path)
            else:
                todo_seeds.append(es)
        if todo_seeds:
            ctx = multiprocessing.get_context("spawn")
            max_w = min(max(1, args.workers), len(todo_seeds), len(MULTILAYOUT_ENV_SEEDS))
            with ProcessPoolExecutor(max_workers=max_w, mp_context=ctx) as pool:
                futs = {
                    pool.submit(_run_multilayout_worker, (es, args.base_url, args.key_file)): es
                    for es in todo_seeds
                }
                for fut in as_completed(futs):
                    es = futs[fut]
                    res = fut.result()
                    save_json(ckpt_dir / f"env_{es}.json", res)
                    by_seed[es] = res
        results = [by_seed[es] for es in MULTILAYOUT_ENV_SEEDS]
        summary = _write_multilayout_summary(out_dir, results)
        print(json.dumps(summary, ensure_ascii=True, indent=2))
        return

    if args.suite == "overlap80":
        out_dir = (args.out_dir or DEFAULT_OVERLAP_OUT).resolve()
        ckpt_dir = out_dir / "cases"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cases, baselines, archived = load_reference(args.reference_dir)
        manifest = {
            "reference_sha256": {
                name: hashlib.sha256((args.reference_dir / name).read_bytes()).hexdigest()
                for name in ("overlapping_residual_summary.json", "overlapping_residual_trials.jsonl")
            },
            "base_url": args.base_url,
            "model": "qwen38",
            "budget": 12,
            "human_budget": 2,
            "planned_conditions": len(cases),
        }
        save_json(out_dir / "manifest.json", manifest)

        records: dict[tuple[str, str, str], dict[str, Any]] = {}
        todo: list[tuple[dict, dict, str, Path]] = []
        for key, (prior, setting) in sorted(cases.items()):
            cpath = ckpt_dir / f"{key[0]}__{key[1]}__{key[2]}.json"
            if cpath.is_file():
                rec = read_json(cpath)
                _check_overlap_warmup(rec, archived[RULE, *key])
                records[key] = rec
            else:
                todo.append((prior, setting, args.base_url, args.key_file))

        if todo:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=ctx) as pool:
                futs = {pool.submit(_run_overlap_worker, j): case_key(j[0]) for j in todo}
                for fut in as_completed(futs):
                    key = futs[fut]
                    rec = fut.result()
                    _check_overlap_warmup(rec, archived[RULE, *key])
                    save_json(ckpt_dir / f"{key[0]}__{key[1]}__{key[2]}.json", rec)
                    records[key] = rec

        summary = _write_overlap80_summary(
            out_dir, records, baselines, args.hybrid_dir, args.unguarded_dir
        )
        print(json.dumps(summary, ensure_ascii=True, indent=2))
        return

    parser.error("Specify one of --preflight-only, --smoke-slot11, or --suite")


if __name__ == "__main__":
    main()
