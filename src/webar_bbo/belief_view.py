"""Human-Readable Belief View engine: stage PoF, epistemic uncertainty, OOD warnings & counterfactuals.

Pure-stdlib top-level imports only so minimal Python HTTP servers stay lightweight while still
reusing PortableStageWorldModel vectorized batch inference whenever available.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from webar_bbo.autobio_evaluator import classify_grasp_height_zone
from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES, SkillParams, StageName
from webar_bbo.virtual_space import VirtualSceneSpec
from webar_bbo.world_model import PortableStageWorldModel, WorldModelPrediction


HEIGHT_RIBBON_MM: tuple[float, ...] = (
    65.0,
    70.0,
    75.0,
    80.0,
    82.0,
    85.0,
    90.0,
    95.0,
    100.0,
    105.0,
    110.0,
    115.0,
    120.0,
    125.0,
    130.0,
)
BODY_ONLY_MAX_M = 0.082
_DEFAULT_TRUST: dict[str, float] = {st.value: 1.0 for st in StageName}


def _lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, float(t)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * u)),
        int(round(c0[1] + (c1[1] - c0[1]) * u)),
        int(round(c0[2] + (c1[2] - c0[2]) * u)),
    )


def belief_color_rgb(pof: float) -> tuple[int, int, int]:
    """Map scalar probability of feasibility [0, 1] to crimson -> amber -> emerald RGB."""
    p = max(0.0, min(1.0, float(pof)))
    crimson = (239, 68, 68)
    amber = (245, 158, 11)
    emerald = (16, 185, 129)
    if p < 0.45:
        return _lerp_rgb(crimson, amber, p / 0.45 * 0.65)
    if p < 0.75:
        return _lerp_rgb(amber, emerald, (p - 0.45) / 0.30 * 0.85)
    return _lerp_rgb(_lerp_rgb(amber, emerald, 0.85), emerald, (p - 0.75) / 0.25)


def detect_ood_support_warnings(
    spec: VirtualSceneSpec,
    *,
    grasp_height_m: float,
    contact_mode_pref: str = "any",
) -> list[str]:
    """Flag Stage II training-support exits and cryo-collar / cap-top geometric couplings."""
    warnings: list[str] = []
    if spec.barrier.enabled and float(spec.barrier.height_m) > 0.185:
        warnings.append(f"barrier_above_185mm_train_support ({spec.barrier.height_m * 1000.0:.0f}mm)")
    if float(spec.tube.friction) < 0.12:
        warnings.append(f"friction_below_0.12_train_support (mu={spec.tube.friction:.3f})")
    if float(spec.tube.mass_scale) > 6.0:
        warnings.append(f"mass_above_6x_train_support ({spec.tube.mass_scale:.1f}x)")
    if spec.barrier.include_cryo_collar and (
        contact_mode_pref == "body_only" or float(grasp_height_m) < 0.092
    ):
        warnings.append("cryo_collar_blocks_pure_body (92mm collar forces mixed/cap contact)")
    if float(grasp_height_m) > 0.126:
        warnings.append(f"cap_top_capture_cliff (h={grasp_height_m * 1000.0:.1f}mm near 130mm cliff)")
    if contact_mode_pref == "body_only" and float(grasp_height_m) > BODY_ONLY_MAX_M + 1e-6:
        warnings.append(f"exceeds_body_only_82mm (h={grasp_height_m * 1000.0:.1f}mm > 82mm)")
    return warnings


def _normalize_trust(raw_trust: Mapping[Any, Any] | None) -> dict[str, float]:
    out = dict(_DEFAULT_TRUST)
    if not raw_trust:
        return out
    for st in StageName:
        val = raw_trust.get(st) if st in raw_trust else raw_trust.get(st.value)
        if val is not None:
            out[st.value] = round(max(0.1, min(1.0, float(val))), 4)
    return out


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _heuristic_predict(spec: VirtualSceneSpec, params: SkillParams) -> WorldModelPrediction:
    """Smooth analytical fallback when portable WM weights are absent (e.g. minimal unit tests)."""
    gh = float(params.grasp_height)
    gw = float(params.grip_width)
    pre = float(params.pre_place_height)
    lspd = float(params.lift_speed)
    rel = float(params.release_height)

    bar_h = float(spec.barrier.height_m) if spec.barrier.enabled else 0.054
    lo_g = 0.098 if spec.barrier.include_cryo_collar else 0.068
    m_grasp = max(-0.9, min(0.9, 1.0 - max(0.0, lo_g - gh) * 28.0 - max(0.0, gh - 0.126) * 60.0 - max(0.0, gw - 0.025) * 45.0))
    slip_pen = max(0.0, lspd - (0.18 if spec.tube.friction < 0.2 else 0.35)) * 3.0
    m_lift = max(-0.9, min(0.9, m_grasp * 0.7 + 0.2 - slip_pen - max(0.0, 0.068 - pre) * 8.0))
    clear_margin = pre - (bar_h + 0.015)
    m_trans = max(-0.95, min(0.95, clear_margin * 14.0))
    m_ins = max(-0.9, min(0.9, 0.65 - max(0.0, rel - 0.018) * 30.0))

    margins = {"grasp": m_grasp, "lift": m_lift, "transport": m_trans, "insert": m_ins}
    stds = {st.value: 0.18 for st in StageName}
    pofs = {k: _sigmoid(v * 3.2) for k, v in margins.items()}
    joint = 1.0
    for p in pofs.values():
        joint *= p
    return WorldModelPrediction(
        stage_margin_mean=margins,
        stage_margin_std=stds,
        stage_pof=pofs,
        joint_pof=joint,
        epistemic_std=0.18,
        objective_mean=0.58 if joint > 0.5 else -1.1,
        objective_std=0.18,
        tele_pred={
            "pred_grip_N": 95.0 if m_grasp > 0 else 4.0,
            "pred_lift_rise_mm": 120.0 if m_lift > 0 else 2.0,
            "pred_lift_slip_mm": 0.8 if m_lift > 0 else 12.0,
            "pred_barrier_N": 0.0 if m_trans > 0 else 45.0,
            "pred_rack_N": 1.0,
            "pred_tilt_deg": 0.5 if joint > 0.5 else 18.0,
            "pred_horiz_err_mm": 1.2 if joint > 0.5 else 35.0,
            "pred_z_dev_mm": 0.4,
        },
    )


def _apply_trust_fusion(pred: WorldModelPrediction, trust: dict[str, float]) -> dict[str, Any]:
    raw_pof = {st.value: round(float(pred.stage_pof[st.value]), 4) for st in StageName}
    eff_pof: dict[str, float] = {}
    eff_std: dict[str, float] = {}
    stage_colors: dict[str, list[int]] = {}
    eff_joint = 1.0
    for st in StageName:
        s = st.value
        tau = trust[s]
        ep = tau * float(pred.stage_pof[s]) + (1.0 - tau) * 0.5
        eff_pof[s] = round(ep, 4)
        eff_joint *= ep
        eff_std[s] = round(float(pred.stage_margin_std[s]) / max(0.25, tau), 4)
        stage_colors[s] = list(belief_color_rgb(ep))
    bottleneck = min(StageName, key=lambda st: eff_pof[st.value]).value
    return {
        "raw_stage_pof": raw_pof,
        "eff_stage_pof": eff_pof,
        "raw_joint_pof": round(float(pred.joint_pof), 4),
        "eff_joint_pof": round(eff_joint, 4),
        "stage_margin_mean": {st.value: round(float(pred.stage_margin_mean[st.value]), 4) for st in StageName},
        "stage_margin_std": eff_std,
        "epistemic_std": round(sum(eff_std.values()) / 4.0, 4),
        "objective_mean": round(float(pred.objective_mean), 4),
        "bottleneck_stage": bottleneck,
        "stage_colors_rgb": stage_colors,
        "tele_pred": {k: round(float(v), 2) for k, v in pred.tele_pred.items()},
    }


def _with_params(base: SkillParams, **updates: float) -> SkillParams:
    data = base.to_dict()
    data.update(updates)
    return SkillParams(**data).clamp()


def _clamp_to_hard_bounds(
    cand: SkillParams,
    hard_bounds: Mapping[str, Any] | None,
    contact_mode_pref: str,
) -> SkillParams:
    d = cand.to_dict()
    if hard_bounds:
        for pn, b in hard_bounds.items():
            if pn in d and isinstance(b, (list, tuple)) and len(b) == 2:
                lo, hi = float(b[0]), float(b[1])
                if lo <= hi:
                    d[pn] = max(lo, min(hi, float(d[pn])))
    if contact_mode_pref == "body_only":
        d["grasp_height"] = max(0.068, min(BODY_ONLY_MAX_M, float(d["grasp_height"])))
    return SkillParams(**d).clamp()


def _changed_param_deltas(base: SkillParams, target: SkillParams) -> dict[str, dict[str, float]]:
    b = base.to_dict()
    t = target.to_dict()
    out: dict[str, dict[str, float]] = {}
    for pn in PARAM_NAMES:
        if abs(t[pn] - b[pn]) >= 1e-4:
            out[pn] = {"from": round(b[pn], 5), "to": round(t[pn], 5)}
    return out


def compute_belief_view(
    wm: PortableStageWorldModel | None,
    spec: VirtualSceneSpec,
    params: SkillParams,
    *,
    wm_stage_trust: Mapping[Any, Any] | None = None,
    contact_mode_pref: str = "any",
    vision_pred: Mapping[str, Any] | None = None,
    last_surprise: Mapping[str, Any] | None = None,
    hard_bounds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute human-readable belief overlay, height ribbon & REALIGN/REPICK counterfactuals."""
    pref = "body_only" if str(contact_mode_pref) == "body_only" else "any"
    trust = _normalize_trust(wm_stage_trust)
    cur_params = params.clamp()
    drift_mm = float(spec.grounding.drift_offset_mm)

    # Actual executed grasp_height when injected grounding drift shifts calibration
    lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
    exec_gh = max(lo_g, min(hi_g, float(cur_params.grasp_height) + drift_mm / 1000.0))
    executed_cur_params = _with_params(cur_params, grasp_height=exec_gh)

    # Realign target restores calibrated height (from Vision NN if active, else un-drifted cylinder click)
    vis_p_drift = float(vision_pred["p_drift"]) if (vision_pred and "p_drift" in vision_pred) else None
    if vision_pred and "h_pred_mm" in vision_pred and (vis_p_drift or 0.0) >= 0.5:
        realign_gh = float(vision_pred["h_pred_mm"]) / 1000.0
    elif abs(drift_mm) >= 1.0:
        realign_gh = float(cur_params.grasp_height)
    else:
        realign_gh = float(cur_params.grasp_height)
    if pref == "body_only":
        realign_gh = max(0.068, min(BODY_ONLY_MAX_M, realign_gh))
    elif realign_gh > 0.125:
        realign_gh = 0.112
    realign_params = _with_params(cur_params, grasp_height=realign_gh)

    # Ribbon heights along tube assembly
    ribbon_params = [_with_params(cur_params, grasp_height=h_mm / 1000.0) for h_mm in HEIGHT_RIBBON_MM]

    # Counterfactual REPICK candidate grid (48 candidates)
    gh_grid = (0.072, 0.076, 0.080) if pref == "body_only" else (0.076, 0.098, 0.112, 0.118)
    bar_h = float(spec.barrier.height_m) if spec.barrier.enabled else 0.054
    pre_grid = (
        max(0.06, min(0.22, bar_h + 0.024)),
        max(0.06, min(0.22, bar_h + 0.036)),
        0.195,
        0.214,
    )
    gw_grid = (0.014, 0.018, 0.024)
    ls_grid = (0.10, 0.18) if len(gh_grid) <= 3 else (0.12,)
    repick_cands: list[SkillParams] = []
    for gh_c in gh_grid:
        for pre_c in pre_grid:
            for gw_c in gw_grid:
                for ls_c in ls_grid:
                    cand = _with_params(
                        cur_params,
                        grasp_height=gh_c,
                        pre_place_height=pre_c,
                        grip_width=gw_c,
                        lift_speed=ls_c,
                        insert_speed=min(float(cur_params.insert_speed), 0.14),
                        release_height=min(float(cur_params.release_height), 0.008),
                    )
                    repick_cands.append(_clamp_to_hard_bounds(cand, hard_bounds, pref))

    all_params = [executed_cur_params, realign_params] + ribbon_params + repick_cands
    scene_feat = spec.feature_vector()
    if wm is not None:
        preds = wm.predict_batch(scene_feat, [p.to_unit() for p in all_params])
    else:
        preds = [_heuristic_predict(spec, p) for p in all_params]

    cur_fused = _apply_trust_fusion(preds[0], trust)
    realign_fused = _apply_trust_fusion(preds[1], trust)
    ribbon_preds = preds[2 : 2 + len(ribbon_params)]
    repick_preds = preds[2 + len(ribbon_params) :]

    # Ribbon payload for 3D overlay
    height_ribbon: list[dict[str, Any]] = []
    for h_mm, rpred in zip(HEIGHT_RIBBON_MM, ribbon_preds):
        rfused = _apply_trust_fusion(rpred, trust)
        height_ribbon.append(
            {
                "h_mm": h_mm,
                "zone": classify_grasp_height_zone(h_mm / 1000.0),
                "raw_joint_pof": rfused["raw_joint_pof"],
                "eff_joint_pof": rfused["eff_joint_pof"],
                "grasp_pof": rfused["eff_stage_pof"]["grasp"],
                "epistemic_std": rfused["epistemic_std"],
                "pure_body_feasible": bool(h_mm <= 82.0 and not spec.barrier.include_cryo_collar),
                "rgb": list(belief_color_rgb(rfused["eff_joint_pof"])),
            }
        )

    # Best REPICK counterfactual scored by trust-weighted PoF + objective - epistemic spread
    best_repick_idx = 0
    best_repick_score = -1e9
    repick_fused_list: list[dict[str, Any]] = []
    for idx, rpred in enumerate(repick_preds):
        rfused = _apply_trust_fusion(rpred, trust)
        repick_fused_list.append(rfused)
        score = rfused["eff_joint_pof"] + 0.08 * rfused["objective_mean"] - 0.15 * rfused["epistemic_std"]
        if score > best_repick_score:
            best_repick_score = score
            best_repick_idx = idx
    best_repick_params = repick_cands[best_repick_idx]
    best_repick_fused = repick_fused_list[best_repick_idx]

    # Grounding & OOD diagnosis
    pnp_px = float(spec.grounding.pnp_reproj_err_px)
    wm_drift_suspected = bool((last_surprise or {}).get("drift_suspected_by_wm", False))
    active_drift = abs(drift_mm) >= 5.0
    if wm_drift_suspected or (vis_p_drift is not None and vis_p_drift >= 0.5) or (active_drift and pnp_px > 2.5):
        grounding_risk = "high"
    elif active_drift or pnp_px > 2.5:
        grounding_risk = "medium"
    else:
        grounding_risk = "low"

    ood_warnings = detect_ood_support_warnings(
        spec,
        grasp_height_m=float(cur_params.grasp_height),
        contact_mode_pref=pref,
    )

    # Decision recommendation logic separating REALIGN vs REPICK vs PROCEED
    realign_delta = round(realign_fused["eff_joint_pof"] - cur_fused["eff_joint_pof"], 4)
    repick_delta = round(best_repick_fused["eff_joint_pof"] - cur_fused["eff_joint_pof"], 4)
    body_violated = pref == "body_only" and float(cur_params.grasp_height) > BODY_ONLY_MAX_M + 1e-6

    if vis_p_drift is not None and vis_p_drift >= 0.5:
        rec_action = "REALIGN"
        rec_reason = (
            f"Vision flags grounding drift (p={vis_p_drift:.2f}, PnP={pnp_px:.1f} px). "
            "Inspect alignment before executing the candidate."
        )
    elif wm_drift_suspected or (
        grounding_risk in ("high", "medium")
        and active_drift
        and realign_delta >= 0.10
        and cur_fused["bottleneck_stage"] == "grasp"
    ):
        rec_action = "REALIGN"
        rec_reason = (
            f"Grasp-stage PoF drops under {drift_mm:+.1f} mm grounding shift "
            f"(REALIGN recovers {realign_delta:+.2f} joint PoF)."
        )
    elif body_violated or cur_fused["eff_joint_pof"] < 0.60 or repick_delta >= 0.12:
        rec_action = "REPICK"
        if body_violated:
            rec_reason = (
                f"Current height {cur_params.grasp_height * 1000.0:.1f} mm exceeds pure-body 82 mm limit; "
                f"REPICK moves into {best_repick_params.grasp_height * 1000.0:.1f} mm pure-body band."
            )
        elif pnp_px > 2.5 and not active_drift:
            rec_reason = (
                f"PnP={pnp_px:.1f} px looks noisy yet grasp PoF={cur_fused['eff_stage_pof']['grasp']:.2f} is healthy; "
                f"bottleneck is {cur_fused['bottleneck_stage']} -> REPICK without false realign."
            )
        else:
            rec_reason = (
                f"Stage bottleneck {cur_fused['bottleneck_stage']} limits joint PoF to {cur_fused['eff_joint_pof']:.2f}. "
                f"The displayed REPICK candidate has joint PoF {best_repick_fused['eff_joint_pof']:.2f} "
                f"({repick_delta:+.2f} change)."
            )
    else:
        rec_action = "PROCEED"
        rec_reason = (
            f"All four stage beliefs are balanced (joint PoF={cur_fused['eff_joint_pof']:.2f}, "
            f"std={cur_fused['epistemic_std']:.2f})."
        )

    repick_changes = _changed_param_deltas(cur_params, best_repick_params)
    return {
        "status": "ok",
        "model_loaded": wm is not None,
        "scene_id": spec.scene_id,
        "contact_mode_pref": pref,
        "contact_zone": classify_grasp_height_zone(float(executed_cur_params.grasp_height)),
        "wm_stage_trust": trust,
        "grounding_summary": {
            "drift_offset_mm": round(drift_mm, 2),
            "pnp_reproj_err_px": round(pnp_px, 2),
            "vision_p_drift": round(vis_p_drift, 3) if vis_p_drift is not None else None,
            "vision_h_pred_mm": vision_pred.get("h_pred_mm") if vision_pred else None,
            "vision_sigma_h_mm": vision_pred.get("sigma_h_mm") if vision_pred else None,
            "wm_drift_suspected": wm_drift_suspected,
            "grounding_risk_level": grounding_risk,
        },
        "ood_warnings": ood_warnings,
        "recommended_action": rec_action,
        "recommendation_reason": rec_reason,
        "counterfactuals": {
            "current": {
                "params": {k: round(float(v), 5) for k, v in cur_params.to_dict().items()},
                "executed_params": {k: round(float(v), 5) for k, v in executed_cur_params.to_dict().items()},
                **cur_fused,
            },
            "realign": {
                "params": {k: round(float(v), 5) for k, v in realign_params.to_dict().items()},
                "delta_joint_pof": realign_delta,
                "eff_joint_pof": realign_fused["eff_joint_pof"],
                "epistemic_std": realign_fused["epistemic_std"],
                "objective_mean": realign_fused["objective_mean"],
                "bottleneck_stage": realign_fused["bottleneck_stage"],
                "eff_stage_pof": realign_fused["eff_stage_pof"],
                "summary": f"Clear drift -> h={realign_params.grasp_height * 1000.0:.1f}mm (PoF {realign_fused['eff_joint_pof']:.2f}, {realign_delta:+.2f})",
            },
            "repick": {
                "params": {k: round(float(v), 5) for k, v in best_repick_params.to_dict().items()},
                "delta_joint_pof": repick_delta,
                "eff_joint_pof": best_repick_fused["eff_joint_pof"],
                "epistemic_std": best_repick_fused["epistemic_std"],
                "objective_mean": best_repick_fused["objective_mean"],
                "bottleneck_stage": best_repick_fused["bottleneck_stage"],
                "eff_stage_pof": best_repick_fused["eff_stage_pof"],
                "changed_params": repick_changes,
                "summary": (
                    f"h={best_repick_params.grasp_height * 1000.0:.1f}mm, "
                    f"pre={best_repick_params.pre_place_height * 1000.0:.0f}mm "
                    f"(PoF {best_repick_fused['eff_joint_pof']:.2f}, {repick_delta:+.2f})"
                ),
            },
        },
        "height_ribbon": height_ribbon,
    }
