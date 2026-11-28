"""Triple-integrated World-Model-guided BBO loop:
1. Cross-layout World Model Prior + Online Residual GP over stage margins
2. Millisecond Counterfactual Imagination Screening (1,000+ candidates -> top-64 GP scoring)
3. Physical Surprise Drift Detection feeding Dual-Track Arbitration (rule_wm & diagnostic_wm)
"""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

from webar_bbo.diagnostic_agent import (
    DiagnosticAgenticPolicy,
    apply_bound_overrides,
    assert_no_oracle_leak,
    summarize_trial_for_agent,
)
from webar_bbo.gp_bo import (
    GaussianProcessRBF,
    expected_improvement,
    norm_cdf,
    sample_candidates,
)
from webar_bbo.optimizers import _seed_center_from_hints
from webar_bbo.protocol import (
    AgentActionType,
    BlackBoxEvaluator,
    HumanOracle,
    MethodId,
    OptimizationTrialRecord,
    PARAM_BOUNDS,
    PARAM_NAMES,
    RunSummary,
    STAGE_PARAM_SUBSPACE,
    SkillParams,
    StageName,
    TaskContext,
    WebARSpatialHint,
)
from webar_bbo.spatial_guidance import (
    compile_webar_hints_to_prior,
    prior_weight_at_point,
    update_hint_reliabilities,
)
from webar_bbo.virtual_space import VirtualSceneSpec
from webar_bbo.world_model import (
    PortableStageWorldModel,
    WorldModelPrediction,
    compute_world_model_surprise,
)


def _rank_candidates_by_world_model(
    wm: PortableStageWorldModel | None,
    scene_feat: list[float],
    cands: list[list[float]],
    valid_hints: list[WebARSpatialHint],
    *,
    beta_decay: float,
    has_feasible: bool,
    top_k: int = 64,
) -> tuple[list[list[float]], list[WorldModelPrediction | None]]:
    """Screen candidate pool in milliseconds via World Model ensemble predictions."""
    if wm is None:
        return cands[:top_k], [None] * min(len(cands), top_k)
    preds = wm.predict_batch(scene_feat, cands)
    scored: list[tuple[float, list[float], WorldModelPrediction]] = []
    for u, pred in zip(cands, preds):
        pw = prior_weight_at_point(u, valid_hints) ** beta_decay if valid_hints else 1.0
        # Balance joint feasibility, expected quality, and epistemic risk aversion before first feasibility
        if not has_feasible:
            base = (
                pred.joint_pof * (0.35 + 0.65 * pw)
                + 0.08 * max(-1.0, min(1.0, pred.objective_mean))
                - 0.15 * pred.epistemic_std
            )
        else:
            base = max(0.05, 1.0 + pred.objective_mean) * pred.joint_pof * pw + 0.15 * pred.objective_std
        scored.append((base, u, pred))
    scored.sort(key=lambda item: item[0], reverse=True)
    kept = scored[:top_k]
    return [item[1] for item in kept], [item[2] for item in kept]


def _identify_bottleneck_from_logs(
    phys_logs: list[dict[str, Any]],
    stage_res_gps: dict[StageName, GaussianProcessRBF | None],
    incumbent_u: list[float] | None,
    scene_feat: list[float],
    wm: PortableStageWorldModel | None,
) -> StageName | None:
    """Identify the most likely bottleneck stage from recent dict logs and residual GPs."""
    fail_stats: dict[StageName, tuple[int, int]] = {}
    for pos, rec in enumerate(phys_logs[-4:]):
        fs = rec.get("failed_stage")
        if not rec.get("success") and fs:
            st = fs if isinstance(fs, StageName) else StageName(str(fs))
            prev_cnt, _ = fail_stats.get(st, (0, -1))
            fail_stats[st] = (prev_cnt + 1, pos)
    if fail_stats:
        return max(fail_stats.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]

    if incumbent_u is None:
        return None

    wmp = wm.predict(scene_feat, incumbent_u) if wm is not None else None
    worst_stage: StageName | None = None
    worst_pof = 2.0
    for st in StageName:
        wm_m = wmp.stage_margin_mean[st.value] if wmp is not None else 0.0
        wm_sd = wmp.stage_margin_std[st.value] if wmp is not None else 0.35
        gp_s = stage_res_gps.get(st)
        if gp_s is None:
            comb_m = wm_m
            comb_sd = max(1e-4, wm_sd)
        else:
            rm, rsd = gp_s.predict(incumbent_u)
            comb_m = wm_m + rm
            comb_sd = math.sqrt(max(1e-6, wm_sd * wm_sd + rsd * rsd))
        pof = norm_cdf(comb_m / comb_sd)
        if pof < worst_pof:
            worst_pof = pof
            worst_stage = st
    return worst_stage


def run_world_model_guided_episode(
    *,
    evaluator: BlackBoxEvaluator,
    ctx: TaskContext,
    scene_spec: VirtualSceneSpec,
    oracle: HumanOracle,
    initial_hints: list[WebARSpatialHint],
    residual_mm: float | None,
    wm: PortableStageWorldModel | None,
    arbiter_mode: str = "rule_wm",
    diagnostic_policy: DiagnosticAgenticPolicy | None = None,
    budget: int = 12,
    human_budget: int = 2,
    seed: int = 0,
    realign_fn: Any | None = None,
) -> dict[str, Any]:
    """Run one matched 7D episode combining Residual GP, WM Imagination, and Surprise diagnosis.

    Supports three modes for clean ablation:
      - "rule_wm": Dual-evidence rule augmented with WM Surprise drift detector + WM counterfactuals
      - "diagnostic_wm": Telemetry-grounded LLM coordinator receiving WM Surprise + counterfactuals
      - "scalar_wm": Uses ScalarSurrogateEnsemble portable weights without 4-stage factorization
    """
    if arbiter_mode not in ("rule_wm", "diagnostic_wm", "scalar_wm"):
        raise ValueError(f"Unsupported arbiter_mode: {arbiter_mode}")

    rng = random.Random(seed)
    scene_feat = scene_spec.feature_vector()

    active_hints = copy.deepcopy(initial_hints)
    compiled_bounds, valid_hints = compile_webar_hints_to_prior(active_hints, min_confidence_for_hard_bounds=0.35)
    eff_bounds = dict(compiled_bounds)
    seed_center = _seed_center_from_hints(valid_hints)

    X: list[list[float]] = []
    y_obj: list[float] = []
    X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
    res_stages: dict[StageName, list[float]] = {st: [] for st in StageName}

    best_feas_u: list[float] | None = None
    best_feas_obj: float | None = None
    first_succ: int | None = None
    verified_best = False
    queries_used = 0
    realign_calls = 0
    repick_calls = 0
    cur_residual_mm = None if residual_mm is None else float(residual_mm)
    asked_stages: set[StageName] = set()
    runtime_errors = 0
    wm_surprise_count = 0

    trials_out: list[dict[str, Any]] = []
    agent_history: list[dict[str, Any]] = []
    wm_traces: list[dict[str, Any]] = []
    last_human_op_rec: dict[str, Any] | None = None
    t0_wall = time.perf_counter()

    for t in range(1, budget + 1):
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        is_verify = False

        if t <= 2 or len(X) < 2:
            if wm is not None:
                local_cands = sample_candidates(
                    256,
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=[seed_center] if seed_center else None,
                )
                global_cands = sample_candidates(256, len(PARAM_NAMES), rng, bounds_dict=PARAM_BOUNDS)
                pool = local_cands + global_cands
                ranked, _ = _rank_candidates_by_world_model(
                    wm,
                    scene_feat,
                    pool,
                    valid_hints,
                    beta_decay=1.0 if t == 1 else 0.5,
                    has_feasible=False,
                    top_k=16,
                )
                if not X:
                    u_next = ranked[0]
                else:
                    def _novelty_score(cand: list[float]) -> float:
                        min_d2 = min(sum((cand[j] - px[j]) ** 2 for j in range(len(cand))) for px in X)
                        return math.sqrt(min_d2)

                    u_next = max(
                        enumerate(ranked),
                        key=lambda kv: (1.0 - 0.03 * kv[0]) + 0.6 * min(0.5, _novelty_score(kv[1])),
                    )[1]
            else:
                cands = sample_candidates(
                    48,
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=[seed_center] if seed_center else None,
                )
                u_next = (
                    max(cands, key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random())
                    if valid_hints
                    else cands[0]
                )
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            # Fit GPs on physics margin MINUS World Model predicted margin (Residual GP!)
            stage_res_gps: dict[StageName, GaussianProcessRBF | None] = {}
            for st in StageName:
                if len(X_stages[st]) >= 2:
                    gp_s = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
                    gp_s.fit(X_stages[st], res_stages[st])
                    stage_res_gps[st] = gp_s
                else:
                    stage_res_gps[st] = None

            phys_logs = [r for r in trials_out if r["runtime_error"] is None]
            bottleneck = _identify_bottleneck_from_logs(
                phys_logs,
                stage_res_gps,
                best_feas_u,
                scene_feat,
                wm,
            )
            recent_fails = sum(1 for r in phys_logs[-3:] if not r["success"])
            stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)
            last_failed = bool(phys_logs and not phys_logs[-1]["success"])
            last_surprise = wm_traces[-1] if wm_traces else {}
            high_res = cur_residual_mm is not None and cur_residual_mm > 2.5
            wm_drift = (realign_calls == 0) and any(
                bool(tr.get("drift_suspected_by_wm")) for tr in wm_traces[-2:]
            )
            wm_bad = bool(last_surprise.get("bad_suggestion_confirmed_by_wm"))
            avail_repick_stages = [st for st in StageName if st not in asked_stages]
            can_ask_human = (
                best_feas_u is None
                and stagnating
                and queries_used < human_budget
                and ((realign_calls == 0 and (high_res or wm_drift)) or bool(avail_repick_stages))
            )

            do_verify = best_feas_u is not None and not verified_best and t == budget
            if do_verify:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            elif can_ask_human:
                choose_realign = False
                target_repick = bottleneck or StageName.GRASP
                dec: dict[str, Any] | None = None
                if arbiter_mode == "diagnostic_wm" and diagnostic_policy is not None:
                    avail_repick = [st.value for st in avail_repick_stages]
                    allowed = (["REALIGN"] if realign_calls == 0 else []) + (["REPICK"] if avail_repick else [])
                    if not allowed:
                        allowed = ["REPICK"]
                    latest_copy = dict(agent_history[-1])
                    base_cues = list(latest_copy.get("physical_cues") or [])
                    for cue in (last_surprise.get("cues") or []):
                        if cue not in base_cues:
                            base_cues.append(cue)
                    latest_copy["physical_cues"] = base_cues
                    latest_copy["wm_surprise"] = last_surprise
                    same_stage_failed = bool(
                        last_human_op_rec is not None
                        and not last_human_op_rec.get("success")
                        and str(last_human_op_rec.get("op", "")) == f"repick:{last_human_op_rec.get('failed_stage')}"
                    )
                    state = {
                        "trial_index": t,
                        "remaining_rollouts": budget - t + 1,
                        "remaining_queries": human_budget - queries_used,
                        "grounding_residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                        "bottleneck_stage": (bottleneck or StageName.GRASP).value,
                        "has_feasible_candidate": False,
                        "allowed_actions": allowed,
                        "allowed_repick_stages": avail_repick,
                        "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                        "latest_trial": latest_copy,
                        "last_human_op": last_human_op_rec,
                        "same_stage_repick_failed": same_stage_failed,
                        "best_grasp_params": None,
                        "recent_rollouts": agent_history[-3:],
                    }
                    assert_no_oracle_leak(state)
                    dec = diagnostic_policy.decide(state)
                    choose_realign = (realign_calls == 0) and (dec["action"] == "REALIGN")
                    if not choose_realign and dec.get("target_stage") in avail_repick:
                        target_repick = StageName(dec["target_stage"])
                    elif not choose_realign and target_repick in asked_stages and avail_repick_stages:
                        target_repick = avail_repick_stages[0]
                else:
                    # Rule + WM: use WM Surprise to catch low-PnP false negatives AND avoid false positives!
                    choose_realign = (realign_calls == 0) and ((high_res and not wm_bad) or wm_drift)
                    if not choose_realign and target_repick in asked_stages:
                        picked = None
                        for rec in reversed(phys_logs):
                            fs = rec.get("failed_stage")
                            if not rec.get("success") and fs:
                                st_cand = fs if isinstance(fs, StageName) else StageName(str(fs))
                                if st_cand in avail_repick_stages:
                                    picked = st_cand
                                    break
                        target_repick = picked if picked is not None else avail_repick_stages[0]

                new_hint: WebARSpatialHint | None = None
                if choose_realign:
                    realign_calls += 1
                    queries_used += 1
                    recovery_op = "realign"
                    action = AgentActionType.ASK_HUMAN
                    if realign_fn is not None:
                        active_hints, cur_residual_mm = realign_fn(active_hints, t)
                    elif cur_residual_mm is not None:
                        cur_residual_mm = max(0.5, min(1.8, cur_residual_mm * 0.25))
                else:
                    repick_calls += 1
                    queries_used += 1
                    recovery_op = f"repick:{target_repick.value}"
                    action = AgentActionType.ASK_HUMAN
                    asked_stages.add(target_repick)
                    new_hint, _, _ = oracle.answer_query(ctx, stage=target_repick, last_result=None)
                    active_hints.append(new_hint)

                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = dict(compiled_bounds)
                # Relax barrier/lift clearance bounds on TRANSPORT/LIFT repick unless explicitly narrowed by new hint
                if (not choose_realign) and (target_repick in (StageName.TRANSPORT, StageName.LIFT)):
                    hint_hard = dict(new_hint.hard_bounds) if new_hint is not None else {}
                    for pname in ("pre_place_height", "lift_speed"):
                        if pname not in hint_hard:
                            eff_bounds[pname] = PARAM_BOUNDS[pname]
                if dec is not None and dec.get("bound_adjustments"):
                    eff_bounds = apply_bound_overrides(eff_bounds, dec["bound_adjustments"])
                seed_center = _seed_center_from_hints(valid_hints)
                if wm is not None:
                    ask_pool = sample_candidates(
                        256,
                        len(PARAM_NAMES),
                        rng,
                        bounds_dict=eff_bounds,
                        local_centers=[seed_center] if seed_center else None,
                    ) + sample_candidates(128, len(PARAM_NAMES), rng, bounds_dict=eff_bounds)
                    ranked_ask, _ = _rank_candidates_by_world_model(
                        wm,
                        scene_feat,
                        ask_pool,
                        valid_hints,
                        beta_decay=1.0 if choose_realign else 0.5,
                        has_feasible=False,
                        top_k=1,
                    )
                    u_next = ranked_ask[0]
                else:
                    u_next = seed_center if seed_center is not None else [0.5] * len(PARAM_NAMES)
            else:
                # Counterfactual Imagination Screening (512 candidates -> WM top-64 -> Residual GP + PoF * EI)
                local_centers = [c for c in (best_feas_u, seed_center) if c is not None]
                sub_indices = [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]] if bottleneck else None
                raw_pool = sample_candidates(
                    512 if wm is not None else 84,
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                beta_decay = 2.4 / max(1, t - 2)
                cands, wm_preds = _rank_candidates_by_world_model(
                    wm,
                    scene_feat,
                    raw_pool,
                    valid_hints,
                    beta_decay=beta_decay,
                    has_feasible=best_feas_obj is not None,
                    top_k=64,
                )
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                for u, wmp in zip(cands, wm_preds):
                    m_y, s_y = gp_y.predict(u)
                    if wmp is not None and len(X) < 5:
                        m_y = 0.5 * m_y + 0.5 * wmp.objective_mean
                    joint_pof = 1.0
                    for st in StageName:
                        wm_m = wmp.stage_margin_mean[st.value] if wmp is not None else 0.0
                        wm_sd = wmp.stage_margin_std[st.value] if wmp is not None else 0.35
                        gp_s = stage_res_gps[st]
                        if gp_s is None:
                            comb_m = wm_m
                            comb_sd = max(1e-4, wm_sd)
                        else:
                            rm, rsd = gp_s.predict(u)
                            comb_m = wm_m + rm
                            comb_sd = math.sqrt(max(1e-6, wm_sd * wm_sd + rsd * rsd))
                        joint_pof *= norm_cdf(comb_m / comb_sd)
                    pw = prior_weight_at_point(u, valid_hints) ** beta_decay if valid_hints else 1.0
                    acq = (
                        joint_pof * (0.25 + 0.75 * pw)
                        if best_feas_obj is None
                        else (expected_improvement(m_y, s_y, best_y) + 1e-4) * joint_pof * pw
                    )
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

        params = SkillParams.from_unit(u_next)
        pred_before = wm.predict(scene_feat, u_next) if wm is not None else None
        res = evaluator.evaluate(ctx, params, is_verification=is_verify)
        tele = getattr(evaluator, "last_telemetry", None)
        obs_stages = res.executed_stages if res.executed_stages else list(StageName)

        if res.runtime_error is not None:
            runtime_errors += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            for st in obs_stages:
                wm_prior = pred_before.stage_margin_mean[st.value] if pred_before is not None else 0.0
                X_stages[st].append(u_next)
                # Store margin residual: true_margin - wm_prior
                res_stages[st].append(res.stage_margins[st] - wm_prior)
            if active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = dict(compiled_bounds)
                seed_center = _seed_center_from_hints(valid_hints)

        if pred_before is not None:
            surp = compute_world_model_surprise(
                pred_before,
                success=res.success,
                failed_stage=res.failed_stage.value if res.failed_stage else None,
                telemetry=tele,
            )
            if surp["drift_suspected_by_wm"]:
                wm_surprise_count += 1
            wm_traces.append(surp)

        if res.success:
            if first_succ is None:
                first_succ = t
            if best_feas_obj is None or res.objective_score > best_feas_obj:
                best_feas_obj = res.objective_score
                best_feas_u = list(u_next)
                verified_best = is_verify
            elif is_verify:
                verified_best = True

        trials_out.append(
            {
                "trial_index": t,
                "action_taken": action.value,
                "recovery_op": recovery_op,
                "success": bool(res.success),
                "failed_stage": res.failed_stage.value if res.failed_stage else None,
                "executed_stages": [s.value for s in res.executed_stages],
                "runtime_error": res.runtime_error,
                "objective_score": round(float(res.objective_score), 4),
                "params": params.to_dict(),
                "residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                "wm_surprise": wm_traces[-1] if wm_traces else None,
            }
        )
        agent_rec = summarize_trial_for_agent(
            trial_index=t,
            action_taken=action.value,
            recovery_op=recovery_op,
            params=params,
            res=res,
            telemetry=tele,
        )
        agent_history.append(agent_rec)
        if action == AgentActionType.ASK_HUMAN:
            last_human_op_rec = agent_rec

    out_summary: dict[str, Any] = {
        "env_seed": scene_spec.env_seed,
        "scene_id": scene_spec.scene_id,
        "arbiter_mode": arbiter_mode,
        "final_success": best_feas_obj is not None,
        "first_success_trial": first_succ,
        "best_feasible_objective": round(float(best_feas_obj), 4) if best_feas_obj is not None else None,
        "verified_best": verified_best,
        "human_queries_used": queries_used,
        "realign_calls": realign_calls,
        "repick_calls": repick_calls,
        "wm_surprise_flags": wm_surprise_count,
        "runtime_error_count": runtime_errors,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "trials": trials_out,
    }
    if diagnostic_policy is not None:
        out_summary["diagnostic_stats"] = {
            "calls": int(diagnostic_policy.calls),
            "api_error_count": int(diagnostic_policy.api_error_count),
            "fallback_count": int(diagnostic_policy.fallback_count),
            "downgrade_count": int(diagnostic_policy.downgrade_count),
            "prompt_tokens": int(diagnostic_policy.prompt_tokens),
            "completion_tokens": int(diagnostic_policy.completion_tokens),
        }
    return out_summary
