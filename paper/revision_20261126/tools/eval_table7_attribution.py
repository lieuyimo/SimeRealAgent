"""Table 7 Attribution Ablation & Body-Zone Compliance Audit for Reviewer #1 and Reviewer #4.

Runs two new matched attribution arms on the exact 24 unseen AutoBio layouts
(env_seeds 200..223, budget=12, human_budget=0, identical oblique cylinder click):
  1. stage_i_cylinder_no_wm:
       Cylinder-aware geometric click (0 mm parallax bias) + 512-candidate GP/BBO search,
       world model DISABLED (isolates pure geometric grounding vs planar_pool512, and
       isolates pure world model toggle vs stage_i_ii_cylinder_wm).
  2. stage_i_ii_cylinder_wm_handcrafted:
       Cylinder-aware geometric click + 4-stage World Model + deterministic hand-crafted
       constraint compiler (ZERO LLM calls, zero knowledge of hidden OOD shifts),
       receiving the exact same task utterance and nominal twin as SemLangCompiler
       (isolates structured constraint compilation vs unconstrained WM and vs LLM compilation).

Also provides complete 8-arm re-analysis and Reviewer #4 body-zone compliance auditing
(--analyze-only works in pure stdlib Python without MuJoCo or NumPy), outputting
summary_8arms.json and TABLE7_AUDIT.md with exact 2^k DP paired permutation tests
and exact two-sided McNemar tests across both Placement Success and Body-Zone
Compliant Placement Success.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import sys
import time
from typing import Any, Callable


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


BUDGET = 12
HUMAN_BUDGET = 0
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(200, 224))
ORIG12_SEEDS: frozenset[int] = frozenset(range(200, 212))
NEW12_SEEDS: frozenset[int] = frozenset(range(212, 224))

UTTERANCE = (
    "Keep the grasp near where I clicked on the barrel. Don't pass low over the divider, "
    "and don't jerk the tube upward if it slips."
)

ARM_CYLINDER_NO_WM = "stage_i_cylinder_no_wm"
ARM_HANDCRAFTED_WM = "stage_i_ii_cylinder_wm_handcrafted"
NEW_ARMS: tuple[str, ...] = (ARM_CYLINDER_NO_WM, ARM_HANDCRAFTED_WM)

DEFAULT_EXISTING_EPISODES = (
    REPO_ROOT
    / "experiments"
    / "cumulative_tube_recovery"
    / "revision_20261126"
    / "pool_24"
    / "episodes.jsonl"
)
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "cumulative_tube_recovery"
    / "revision_20261126"
    / "table7_attribution"
)
DEFAULT_AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
DEFAULT_STAGE_WM = (
    REPO_ROOT
    / "experiments"
    / "stage_ii_virtual_space"
    / "models"
    / "stage_wm_portable.json"
)
DEFAULT_DATASET_DIR = (
    REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "datasets" / "pilot_3k_2k"
)

ARM_ORDER: tuple[str, ...] = (
    "stage_i_gp",
    "stage_i_planar_pool512",
    ARM_CYLINDER_NO_WM,
    "stage_i_ii_cylinder_wm",
    "stage_i_ii_vision_wm",
    ARM_HANDCRAFTED_WM,
    "stage_i_ii_iii_compiled_no_impact",
    "stage_i_ii_iii_full",
)

ARM_META: dict[str, dict[str, str]] = {
    "stage_i_gp": {
        "label": "Planar click + search",
        "candidates": "48/84",
        "grounding": "Planar",
        "world_model": "Off",
        "constraints": "Click only",
        "impact": "Off",
    },
    "stage_i_planar_pool512": {
        "label": "Planar + 512 pool",
        "candidates": "512/512",
        "grounding": "Planar",
        "world_model": "Off",
        "constraints": "Click only",
        "impact": "Off",
    },
    ARM_CYLINDER_NO_WM: {
        "label": "Cylinder + 512 pool (no WM)",
        "candidates": "512/512",
        "grounding": "Cylinder",
        "world_model": "Off",
        "constraints": "Click only",
        "impact": "Off",
    },
    "stage_i_ii_cylinder_wm": {
        "label": "Cylinder + WM",
        "candidates": "512/512",
        "grounding": "Cylinder",
        "world_model": "On",
        "constraints": "Click only",
        "impact": "Off",
    },
    "stage_i_ii_vision_wm": {
        "label": "RGB + geometry + WM",
        "candidates": "512/512",
        "grounding": "RGB+Geom",
        "world_model": "On",
        "constraints": "Click only",
        "impact": "Off",
    },
    ARM_HANDCRAFTED_WM: {
        "label": "Cylinder + WM + Hand-crafted",
        "candidates": "512/512",
        "grounding": "Cylinder",
        "world_model": "On",
        "constraints": "Hand-crafted (no LLM)",
        "impact": "Off",
    },
    "stage_i_ii_iii_compiled_no_impact": {
        "label": "Compiled, no Impact",
        "candidates": "512/512",
        "grounding": "RGB+Geom",
        "world_model": "On",
        "constraints": "Qwen SemLang",
        "impact": "Off",
    },
    "stage_i_ii_iii_full": {
        "label": "Compiled + Impact",
        "candidates": "512/512",
        "grounding": "RGB+Geom",
        "world_model": "On",
        "constraints": "Qwen SemLang",
        "impact": "On",
    },
}

# (comparator, treatment, short_id, note)
CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "stage_i_gp",
        "stage_i_planar_pool512",
        "pool_control",
        "Candidate-pool control (Planar 48/84 vs 512/512, WM OFF)",
    ),
    (
        "stage_i_planar_pool512",
        ARM_CYLINDER_NO_WM,
        "pure_grounding_no_wm",
        "Pure geometric grounding gain (Planar vs Cylinder, 512 pool, WM OFF)",
    ),
    (
        ARM_CYLINDER_NO_WM,
        "stage_i_ii_cylinder_wm",
        "pure_wm_cylinder",
        "Pure world-model gain under identical cylinder grounding & 512 pool",
    ),
    (
        "stage_i_ii_cylinder_wm",
        "stage_i_ii_vision_wm",
        "grounding_under_wm",
        "Grounding comparator under WM (Cylinder vs RGB+geometry)",
    ),
    (
        "stage_i_ii_cylinder_wm",
        ARM_HANDCRAFTED_WM,
        "handcrafted_constraints_no_llm",
        "Hand-crafted structured constraints gain under Cylinder+WM (NO LLM)",
    ),
    (
        ARM_HANDCRAFTED_WM,
        "stage_i_ii_iii_compiled_no_impact",
        "llm_vs_handcrafted",
        "LLM semantic compilation vs Hand-crafted constraints (no Impact)",
    ),
    (
        "stage_i_ii_vision_wm",
        "stage_i_ii_iii_compiled_no_impact",
        "semlang_vs_rgb_wm",
        "Semantic compilation gain over RGB+WM (paper contrast)",
    ),
    (
        "stage_i_ii_iii_compiled_no_impact",
        "stage_i_ii_iii_full",
        "impact_increment",
        "Impact independent increment (same compiled hints)",
    ),
    (
        "stage_i_ii_vision_wm",
        "stage_i_ii_iii_full",
        "full_vs_rgb_wm",
        "Full Stage III package vs RGB+WM (paper contrast)",
    ),
    (
        "stage_i_planar_pool512",
        "stage_i_ii_vision_wm",
        "rgb_wm_vs_planar512",
        "RGB+WM vs Planar+512 (pool-matched package)",
    ),
    (
        "stage_i_gp",
        "stage_i_ii_vision_wm",
        "rgb_wm_vs_planar_legacy",
        "RGB+WM vs Planar legacy (paper contrast)",
    ),
    (
        ARM_HANDCRAFTED_WM,
        "stage_i_ii_iii_full",
        "full_vs_handcrafted",
        "Full Stage III (LLM+Impact) vs Cylinder+WM+Hand-crafted",
    ),
)

ATTRIBUTION_HOLM_FAMILY: frozenset[str] = frozenset(
    {
        "pure_grounding_no_wm",
        "pure_wm_cylinder",
        "handcrafted_constraints_no_llm",
        "llm_vs_handcrafted",
        "impact_increment",
    }
)

PAPER_PLANNED_HOLM_FAMILY: frozenset[str] = frozenset(
    {
        "semlang_vs_rgb_wm",
        "impact_increment",
        "full_vs_rgb_wm",
    }
)

ZONE_KEYS: tuple[str, ...] = ("body_zone", "cap_zone", "cap_top_envelope")
CONTACT_MODE_KEYS: tuple[str, ...] = ("body", "mixed", "cap", "none")


# ---------------------------------------------------------------------------
# Deterministic Hand-Crafted Constraint Compiler (ZERO LLM calls)
# ---------------------------------------------------------------------------

class HandCraftedConstraintCompiler:
    """Transparent deterministic task-constraint compiler matching SemLangCompiler's interface.

    Translates the operator's task specification and click height into the exact
    (list[WebARSpatialHint], dict[StageName, float], dict[str, Any]) tuple consumed by
    run_stage_iii_agentic_episode, using ONLY:
      - the clicked grasp height along the barrel (click_grasp_height_m),
      - the nominal twin's divider height (nominal_barrier_height_m, e.g. 0.164 m;
        never reads hidden physical OOD parameters), and
      - the global parameter specification in PARAM_PHYSICAL_DESCRIPTIONS.

    Unlike RegexKeywordCompiler (which intentionally fails on surface negation),
    this baseline faithfully encodes negation-aware task constraints to provide a
    strong, honest non-LLM attribution control.
    """

    def compile(
        self,
        utterance: str,
        *,
        click_grasp_height_m: float = 0.112,
        nominal_barrier_height_m: float = 0.164,
    ) -> tuple[list[Any], dict[Any, float], dict[str, Any]]:
        from webar_bbo.diagnostic_agent import apply_bound_overrides
        from webar_bbo.protocol import (
            HintKind,
            PARAM_BOUNDS,
            StageName,
            TransferScope,
            WebARSpatialHint,
        )

        text = str(utterance)
        low = text.lower()
        hints: list[WebARSpatialHint] = []
        norm_hints: list[dict[str, Any]] = []
        matched_clauses: list[str] = []

        # 1. Click-anchored grasp height constraint (+/-14 mm around cylinder click)
        lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
        gh = max(lo_g, min(hi_g, float(click_grasp_height_m)))
        grasp_b = apply_bound_overrides(
            None,
            [{"param": "grasp_height", "low": gh - 0.014, "high": gh + 0.014}],
            min_width_frac=0.12,
        )["grasp_height"]
        gh_center = round(max(grasp_b[0], min(grasp_b[1], gh)), 5)
        gh_std = round(max(0.002, 0.35 * (grasp_b[1] - grasp_b[0])), 5)
        matched_clauses.append("click_barrel_anchor")
        hints.append(
            WebARSpatialHint(
                hint_id="handcrafted_grasp_0",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height"],
                prior_center={"grasp_height": gh_center},
                prior_std={"grasp_height": gh_std},
                hard_bounds={"grasp_height": grasp_b},
                confidence=0.95,
                transfer_scope=TransferScope.TASK_SPECIFIC,
                source_utterance=text[:240],
            )
        )
        norm_hints.append(
            {
                "target_stage": StageName.GRASP.value,
                "prior_center": {"grasp_height": gh_center},
                "hard_bounds": {"grasp_height": [grasp_b[0], grasp_b[1]]},
                "confidence": 0.95,
                "transfer_scope": TransferScope.TASK_SPECIFIC.value,
            }
        )

        # 2. Lift caution constraint: negation-aware detection of anti-jerk / slow-lift / slip
        wants_slow_lift = bool(
            re.search(
                r"(don't|do not|never|avoid)\s+\w*\s*(jerk|yank|rush|fast|quick)"
                r"|\b(slow|slowly|gentle|gently|slip|slips|slippery)\b",
                low,
            )
        )
        if wants_slow_lift:
            matched_clauses.append("slow_lift_anti_slip")
            lift_b = apply_bound_overrides(
                None,
                [{"param": "lift_speed", "low": 0.05, "high": 0.14}],
                min_width_frac=0.12,
            )["lift_speed"]
            lift_center = 0.08
            lift_std = round(max(0.002, 0.35 * (lift_b[1] - lift_b[0])), 5)
            hints.append(
                WebARSpatialHint(
                    hint_id="handcrafted_lift_1",
                    hint_kind=HintKind.SPEED_CAUTION_TAG,
                    target_stage=StageName.LIFT,
                    target_params=["lift_speed"],
                    prior_center={"lift_speed": lift_center},
                    prior_std={"lift_speed": lift_std},
                    hard_bounds={"lift_speed": lift_b},
                    confidence=0.90,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance=text[:240],
                )
            )
            norm_hints.append(
                {
                    "target_stage": StageName.LIFT.value,
                    "prior_center": {"lift_speed": lift_center},
                    "hard_bounds": {"lift_speed": [lift_b[0], lift_b[1]]},
                    "confidence": 0.90,
                    "transfer_scope": TransferScope.TASK_SPECIFIC.value,
                }
            )

        # 3. Divider clearance constraint: nominal barrier + 16 mm margin (per PARAM_PHYSICAL_DESCRIPTIONS)
        wants_high_clearance = bool(
            re.search(
                r"(don't|do not|never|avoid)\s+\w*\s*(pass\s+low|skim\s+low|low|cross\s+low)"
                r"|\b(clear|high|tall|raise)\b.*\b(divider|wall|barrier|shield|partition)\b",
                low,
            )
        )
        if wants_high_clearance:
            matched_clauses.append("high_divider_clearance")
            # Nominal divider height (0.164 m) + 16 mm tip clearance -> 0.180 m lower bound
            clear_lo = round(float(nominal_barrier_height_m) + 0.016, 4)
            clear_hi = float(PARAM_BOUNDS["pre_place_height"][1])
            trans_b = apply_bound_overrides(
                None,
                [{"param": "pre_place_height", "low": clear_lo, "high": clear_hi}],
                min_width_frac=0.12,
            )["pre_place_height"]
            trans_center = round(0.5 * (trans_b[0] + trans_b[1]), 5)
            trans_std = round(max(0.002, 0.35 * (trans_b[1] - trans_b[0])), 5)
            hints.append(
                WebARSpatialHint(
                    hint_id="handcrafted_transport_2",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": trans_center},
                    prior_std={"pre_place_height": trans_std},
                    hard_bounds={"pre_place_height": trans_b},
                    confidence=0.90,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance=text[:240],
                )
            )
            norm_hints.append(
                {
                    "target_stage": StageName.TRANSPORT.value,
                    "prior_center": {"pre_place_height": trans_center},
                    "hard_bounds": {"pre_place_height": [trans_b[0], trans_b[1]]},
                    "confidence": 0.90,
                    "transfer_scope": TransferScope.TASK_SPECIFIC.value,
                }
            )

        # Modal initial stage trust matching the task specification (zero LLM calls)
        trust: dict[StageName, float] = {
            StageName.GRASP: 0.90,
            StageName.LIFT: 0.90,
            StageName.TRANSPORT: 0.85,
            StageName.INSERT: 0.95,
        }
        meta = {
            "compiler_type": "handcrafted_deterministic",
            "matched_clauses": matched_clauses,
            "nominal_barrier_height_m": round(float(nominal_barrier_height_m), 4),
            "interpreted_conditions": (
                "Deterministic task constraints: barrel click anchor (+/-14 mm), "
                "high divider clearance above nominal barrier (+16 mm), slow anti-slip lift."
            ),
            "normalized_hints": norm_hints,
            "wm_stage_trust": {st.value: trust[st] for st in StageName},
            "rationale": (
                "Hand-crafted negation-aware constraint mapping from task spec and "
                "nominal twin (zero LLM calls)."
            ),
            "_used_fallback": False,
            "_downgraded": False,
        }
        return hints, trust, meta


# ---------------------------------------------------------------------------
# Self-Contained Matched 512-Pool No-WM Episode Runner
# ---------------------------------------------------------------------------

def _run_no_wm_pool512_episode(
    *,
    evaluator: Any,
    ctx: Any,
    scene_spec: Any,
    initial_hints: list[Any],
    residual_mm: float | None = 0.0,
    budget: int = BUDGET,
    seed: int = 0,
    proposal_pool: int = 512,
    on_trial: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run wm=None GP/BBO search with a matched 512-candidate prior-ranked pool.

    Matches the exact algorithm of stage_i_planar_pool512 (apply_remote_patches.py on
    run_stage_iii_agentic_episode with wm=None, mode='rule_stage_wm_h0', proposal_pool=512,
    human_budget=0), without requiring local or remote edits to frozen stage_iii_agent.py.
    """
    from webar_bbo.diagnostic_agent import summarize_trial_for_agent
    from webar_bbo.gp_bo import (
        GaussianProcessRBF,
        expected_improvement,
        norm_cdf,
        sample_candidates,
    )
    from webar_bbo.optimizers import _seed_center_from_hints
    from webar_bbo.protocol import (
        AgentActionType,
        PARAM_BOUNDS,
        PARAM_NAMES,
        STAGE_PARAM_SUBSPACE,
        SkillParams,
        StageName,
    )
    from webar_bbo.spatial_guidance import (
        compile_webar_hints_to_prior,
        prior_weight_at_point,
        update_hint_reliabilities,
    )
    from webar_bbo.stage_iii_agent import (
        _compose_effective_bounds,
        _identify_bottleneck_trust_weighted,
        compute_wm_mismatch_report,
    )

    if not isinstance(proposal_pool, int) or proposal_pool < 1:
        raise ValueError("proposal_pool must be a positive integer")

    rng = random.Random(seed)
    scene_feat = scene_spec.feature_vector()
    global_bounds = dict(PARAM_BOUNDS)

    active_hints = copy.deepcopy(initial_hints)
    compiled_bounds, valid_hints = compile_webar_hints_to_prior(
        active_hints, min_confidence_for_hard_bounds=0.35
    )
    agent_bound_overrides: dict[str, tuple[float, float]] = {}
    eff_bounds = _compose_effective_bounds(compiled_bounds, agent_bound_overrides)
    seed_center = _seed_center_from_hints(valid_hints)
    wm_stage_trust: dict[StageName, float] = {st: 1.0 for st in StageName}

    X: list[list[float]] = []
    y_obj: list[float] = []
    X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
    stage_observations: dict[StageName, list[tuple[float, float]]] = {st: [] for st in StageName}

    def fit_stage_residual_gp(stage: StageName) -> GaussianProcessRBF | None:
        if len(X_stages[stage]) < 2:
            return None
        tau = wm_stage_trust.get(stage, 1.0)
        residuals = [margin - tau * wm_mean for margin, wm_mean in stage_observations[stage]]
        gp = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
        gp.fit(X_stages[stage], residuals)
        return gp

    best_feas_u: list[float] | None = None
    best_feas_obj: float | None = None
    first_succ: int | None = None
    verified_best = False
    cur_residual_mm = None if residual_mm is None else float(residual_mm)
    runtime_errors = 0

    trials_out: list[dict[str, Any]] = []
    agent_history: list[dict[str, Any]] = []
    t0_wall = time.perf_counter()

    for t in range(1, budget + 1):
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        is_verify = False
        anchor_u: list[float] | None = None

        if t <= 2 or len(X) < 2:
            # Exact warm-up pool composition matching WM arms (384 in-box + 128 global),
            # ranked purely by the spatial hint prior (NO world model).
            in_box = sample_candidates(
                384,
                len(PARAM_NAMES),
                rng,
                bounds_dict=eff_bounds,
                local_centers=[seed_center] if seed_center else None,
            )
            glo_box = sample_candidates(
                128,
                len(PARAM_NAMES),
                rng,
                bounds_dict=global_bounds,
            )
            cands = in_box + glo_box
            u_next = (
                max(cands, key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random())
                if valid_hints
                else cands[0]
            )
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            stage_res_gps = {st: fit_stage_residual_gp(st) for st in StageName}
            phys_logs = [r for r in trials_out if r["runtime_error"] is None]
            bottleneck = (
                _identify_bottleneck_trust_weighted(
                    phys_logs,
                    stage_res_gps,
                    best_feas_u,
                    scene_feat,
                    None,
                    wm_stage_trust,
                )
                or StageName.GRASP
            )
            do_verify = best_feas_u is not None and not verified_best and t == budget
            if do_verify:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            else:
                local_centers = [c for c in (best_feas_u, anchor_u, seed_center) if c is not None]
                sub_indices = (
                    [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]]
                    if bottleneck
                    else None
                )
                raw_pool = sample_candidates(
                    proposal_pool,
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                beta_decay = 2.4 / max(1, t - 2)
                cands = sorted(
                    raw_pool,
                    key=lambda u: prior_weight_at_point(u, valid_hints),
                    reverse=True,
                )[:64]
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    joint_pof = 1.0
                    for st in StageName:
                        tau = wm_stage_trust.get(st, 1.0)
                        wm_m = 0.0
                        wm_sd = 0.35 / max(0.25, tau)
                        gp_s = stage_res_gps[st]
                        if gp_s is None:
                            comb_m, comb_sd = wm_m, max(1e-4, wm_sd)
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
        res = evaluator.evaluate(ctx, params, is_verification=is_verify)
        tele = getattr(evaluator, "last_telemetry", None)
        obs_stages = res.executed_stages if res.executed_stages else list(StageName)

        if res.runtime_error is not None:
            runtime_errors += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            for st in obs_stages:
                X_stages[st].append(u_next)
                stage_observations[st].append((res.stage_margins[st], 0.0))
            if active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = _compose_effective_bounds(compiled_bounds, agent_bound_overrides)
                seed_center = _seed_center_from_hints(valid_hints)

        mm_rep = compute_wm_mismatch_report(None, params=params, res=res, telemetry=tele)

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
                "params": {k: round(float(v), 5) for k, v in params.to_dict().items()},
                "residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
                "wm_mismatch_cues": mm_rep.get("cues", []),
                "agent_decision": None,
            }
        )
        if on_trial is not None:
            on_trial(trials_out[-1])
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

    return {
        "env_seed": scene_spec.env_seed,
        "scene_id": scene_spec.scene_id,
        "mode": "rule_stage_wm_h0",
        "proposal_pool": proposal_pool,
        "final_success": best_feas_obj is not None,
        "first_success_trial": first_succ,
        "best_feasible_objective": round(float(best_feas_obj), 4) if best_feas_obj is not None else None,
        "verified_best": verified_best,
        "human_queries_used": 0,
        "realign_calls": 0,
        "repick_calls": 0,
        "override_calls": 0,
        "impact_refines": 0,
        "wm_surprise_flags": 0,
        "runtime_error_count": runtime_errors,
        "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
        "llm_stats": {
            "calls": 0,
            "fallback_count": 0,
            "api_error_count": 0,
            "downgrade_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "per_decision": [],
            "model": None,
        },
        "llm_decisions": [],
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "trials": trials_out,
    }


# ---------------------------------------------------------------------------
# Per-Layout MuJoCo Execution (2 New Attribution Arms)
# ---------------------------------------------------------------------------

def _run_layout(
    seed: int,
    autobio_dir: Path,
    *,
    verify_planar512_parity: bool = False,
) -> dict[str, Any]:
    from eval_stage_ii_closed_loop import _aim_oblique_camera
    from eval_stage_iii_agentic import _make_scene_pair, _sync_slot_coords
    from webar_bbo.autobio_evaluator import AUTOBIO_HARD_7D_TASK_CONTEXT, AutoBioMuJoCoEvaluator
    from webar_bbo.stage_iii_agent import default_weak_click_hints, run_stage_iii_agentic_episode
    from webar_bbo.virtual_space import GroundingSpec, compute_click_grounding_sample
    from webar_bbo.world_model import PortableStageWorldModel

    physical, nominal = _make_scene_pair(seed, barrier_h=0.192, mass_scale=7.5, friction=0.105)
    evaluator = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir,
        env_seed=seed,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=physical.to_dict(),
    )
    try:
        _sync_slot_coords(evaluator, [physical, nominal])
        _aim_oblique_camera(physical, seed)
        physical.grounding = GroundingSpec(pnp_reproj_err_px=1.6)
        click = compute_click_grounding_sample(
            physical,
            target_h_true_mm=112.0,
            azimuth_surface_offset_rad=0.10,
        )
        if click is None:
            raise RuntimeError(f"The oblique view missed the tube on layout {seed}")

        wm = PortableStageWorldModel.from_json_file(DEFAULT_STAGE_WM)
        cylinder_height = click["h_sys_mm"] / 1000.0
        planar_height = click["h_planar_mm"] / 1000.0

        compiler = HandCraftedConstraintCompiler()
        hc_hints, hc_trust, hc_meta = compiler.compile(
            UTTERANCE,
            click_grasp_height_m=cylinder_height,
            nominal_barrier_height_m=nominal.barrier.height_m,
        )
        hc_bounds = {
            hint.hint_id: {k: [v[0], v[1]] for k, v in hint.hard_bounds.items()}
            for hint in hc_hints
            if hint.hard_bounds
        }

        def capture_trial(trial: dict[str, Any]) -> None:
            trial["telemetry"] = evaluator.last_telemetry

        common = dict(
            evaluator=evaluator,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=nominal,
            residual_mm=0.0,
            budget=BUDGET,
            seed=10000 + seed,
            on_trial=capture_trial,
        )

        # Arm 1: Cylinder click + 512-candidate GP/BBO search, NO world model
        ep_cyl_no_wm = _run_no_wm_pool512_episode(
            **common,
            initial_hints=default_weak_click_hints(cylinder_height),
            proposal_pool=512,
        )

        # Arm 2: Cylinder click + 4-stage WM + deterministic hand-crafted constraints (NO LLM)
        ep_handcrafted = run_stage_iii_agentic_episode(
            **common,
            human_budget=HUMAN_BUDGET,
            initial_hints=hc_hints,
            initial_wm_trust=hc_trust,
            wm=wm,
            mode="rule_stage_wm_h0",
        )

        arms: dict[str, Any] = {
            ARM_CYLINDER_NO_WM: ep_cyl_no_wm,
            ARM_HANDCRAFTED_WM: ep_handcrafted,
        }
        parity_check: dict[str, Any] | None = None
        if verify_planar512_parity:
            ep_planar_parity = _run_no_wm_pool512_episode(
                **common,
                initial_hints=default_weak_click_hints(planar_height),
                proposal_pool=512,
            )
            parity_check = {
                "final_success": ep_planar_parity["final_success"],
                "trial_params": [t["params"] for t in ep_planar_parity["trials"]],
                "trial_successes": [t["success"] for t in ep_planar_parity["trials"]],
            }

        row: dict[str, Any] = {
            "env_seed": seed,
            "physical_scene": physical.to_dict(),
            "nominal_scene": nominal.to_dict(),
            "click": click,
            "utterance": UTTERANCE,
            "handcrafted_compilation": hc_meta,
            "handcrafted_bounds_by_hint": hc_bounds,
            "handcrafted_initial_trust": {st.value: val for st, val in hc_trust.items()},
            "arms": arms,
            "design": {
                "budget": BUDGET,
                "human_budget": HUMAN_BUDGET,
                "cylinder_no_wm_proposal_pool": 512,
                "handcrafted_compiler": "HandCraftedConstraintCompiler",
                "llm_calls_expected": 0,
            },
        }
        if parity_check is not None:
            row["planar512_parity_check"] = parity_check
        return row
    finally:
        evaluator.close()


# ---------------------------------------------------------------------------
# Exact Statistical Tests (Pure Stdlib + Optional SciPy Wilcoxon)
# ---------------------------------------------------------------------------

def exact_mcnemar_p(gains: int, losses: int) -> float:
    """Two-sided exact McNemar p-value via binomial tail on discordant pairs."""
    n = gains + losses
    if n == 0:
        return 1.0
    lo = min(gains, losses)
    tail = sum(math.comb(n, i) for i in range(lo + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def exact_dp_paired_signflip_p(int_diffs: list[int]) -> dict[str, Any]:
    """Exact two-sided 2^k dynamic-programming sign-flip test over non-zero integer cluster diffs.

    Because each layout's trial-count difference d_i = treat_i - comp_i is an exact integer in
    [-12, +12] (and first-success trial diff is also an integer in [-12, +12]), DP computes the
    EXACT null distribution across all 2^k sign assignments in O(k * sum(|d_i|)) with zero
    Monte Carlo error or floating-point rounding drift.
    """
    nonzeros = [abs(int(d)) for d in int_diffs if int(d) != 0]
    k = len(nonzeros)
    s_obs = abs(sum(int(d) for d in int_diffs))
    if k == 0:
        return {
            "p_value": 1.0,
            "method": "exact_2k_dp_degenerate",
            "n_nonzero_clusters": 0,
            "observed_abs_sum": 0,
            "extreme_assignments": 1,
            "total_assignments": 1,
        }
    dp: dict[int, int] = {0: 1}
    for a in nonzeros:
        ndp: dict[int, int] = defaultdict(int)
        for s, cnt in dp.items():
            ndp[s + a] += cnt
            ndp[s - a] += cnt
        dp = ndp
    total = 1 << k
    extreme = sum(cnt for s, cnt in dp.items() if abs(s) >= s_obs)
    return {
        "p_value": min(1.0, extreme / total),
        "method": "exact_2k_dp",
        "n_nonzero_clusters": k,
        "observed_abs_sum": s_obs,
        "extreme_assignments": extreme,
        "total_assignments": total,
    }


def cluster_bootstrap_ci95(
    diffs: list[float],
    *,
    n_boot: int = 20000,
    seed: int = 20261126,
) -> list[float]:
    """Deterministic percentile cluster bootstrap 95% CI in pure stdlib Python."""
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    if all(abs(d - diffs[0]) < 1e-15 for d in diffs):
        return [float(diffs[0]), float(diffs[0])]
    rng = random.Random(seed)
    means: list[float] = []
    inv_n = 1.0 / n
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s * inv_n)
    means.sort()
    lo_idx = int(0.025 * (n_boot - 1))
    hi_idx = int(0.975 * (n_boot - 1))
    return [float(means[lo_idx]), float(means[hi_idx])]


def optional_wilcoxon_p(treat_vals: list[int], comp_vals: list[int]) -> float | None:
    """Compute two-sided paired Wilcoxon p-value if SciPy is installed and diffs are non-zero."""
    diffs = [t - c for t, c in zip(treat_vals, comp_vals)]
    if not any(d != 0 for d in diffs):
        return None
    try:
        from scipy import stats  # type: ignore
    except ImportError:
        return None
    res = stats.wilcoxon(treat_vals, comp_vals, zero_method="wilcox", alternative="two-sided")
    pval = float(res.pvalue)
    return None if not math.isfinite(pval) else pval


def apply_holm_correction(items: list[tuple[dict[str, Any], float]], field_name: str) -> None:
    """In-place Holm-Bonferroni step-down adjustment."""
    if not items:
        return
    ordered = sorted(items, key=lambda pair: pair[1])
    m = len(ordered)
    prev = 0.0
    for rank, (rec, pval) in enumerate(ordered):
        adj = min(1.0, max(prev, (m - rank) * pval))
        rec[field_name] = adj
        prev = adj


# ---------------------------------------------------------------------------
# Body-Zone Compliance & 8-Arm Re-Analysis
# ---------------------------------------------------------------------------

def _trial_zone(trial: dict[str, Any]) -> str:
    tele = trial.get("telemetry") or {}
    scalars = tele.get("scalars") or {}
    z = scalars.get("grasp_height_zone")
    if z is not None:
        return str(z)
    # Fallback only if telemetry absent (should never happen when collect_telemetry=True)
    gh = float((trial.get("params") or {}).get("grasp_height", 0.0))
    if gh < 0.10725:
        return "body_zone"
    if gh <= 0.11965:
        return "cap_zone"
    return "cap_top_envelope"


def _trial_contact_mode(trial: dict[str, Any]) -> str:
    tele = trial.get("telemetry") or {}
    scalars = tele.get("scalars") or {}
    m = scalars.get("realized_contact_mode")
    return str(m) if m is not None else "missing"


def _extract_arm_layout_metrics(row: dict[str, Any], arm: str) -> dict[str, Any]:
    ep = row["arms"][arm]
    trials = ep.get("trials") or []
    n_t = len(trials)
    succ_flags = [bool(t.get("success")) for t in trials]
    body_succ_flags = [
        bool(t.get("success")) and (_trial_zone(t) == "body_zone")
        for t in trials
    ]
    body_contact_succ_flags = [
        bool(t.get("success")) and (_trial_contact_mode(t) == "body")
        for t in trials
    ]
    mixed_or_body_succ_flags = [
        bool(t.get("success")) and (_trial_contact_mode(t) in ("body", "mixed"))
        for t in trials
    ]

    first_succ = ep.get("first_success_trial")
    if first_succ is None:
        first_succ = next((int(t["trial_index"]) for t, ok in zip(trials, succ_flags) if ok), None)
    first_body_succ = next(
        (int(t["trial_index"]) for t, ok in zip(trials, body_succ_flags) if ok),
        None,
    )
    first_succ_in_body_zone = (
        first_succ is not None
        and any(
            int(t["trial_index"]) == int(first_succ) and _trial_zone(t) == "body_zone"
            for t in trials
        )
    )

    zones_all: Counter[str] = Counter()
    modes_all: Counter[str] = Counter()
    zones_succ: Counter[str] = Counter()
    modes_succ: Counter[str] = Counter()
    zone_x_mode_succ: Counter[str] = Counter()
    with_telemetry = 0

    for t, ok in zip(trials, succ_flags):
        if t.get("telemetry"):
            with_telemetry += 1
        z = _trial_zone(t)
        m = _trial_contact_mode(t)
        zones_all[z] += 1
        modes_all[m] += 1
        if ok:
            zones_succ[z] += 1
            modes_succ[m] += 1
            zone_x_mode_succ[f"{z}:{m}"] += 1

    llm_stats = ep.get("llm_stats") or {}
    return {
        "env_seed": int(row["env_seed"]),
        "n_trials": n_t,
        "with_telemetry": with_telemetry,
        "final_success": int(bool(ep.get("final_success")) or any(succ_flags)),
        "first_success_capped13": int(first_succ) if first_succ is not None else BUDGET + 1,
        "trial_success_count": sum(int(x) for x in succ_flags),
        "body_compliant_success": int(any(body_succ_flags)),
        "body_compliant_first_capped13": (
            int(first_body_succ) if first_body_succ is not None else BUDGET + 1
        ),
        "body_compliant_trial_count": sum(int(x) for x in body_succ_flags),
        "first_success_in_body_zone": int(first_succ_in_body_zone),
        "body_contact_mode_success": int(any(body_contact_succ_flags)),
        "mixed_or_body_contact_success": int(any(mixed_or_body_succ_flags)),
        "verified_best": int(bool(ep.get("verified_best"))),
        "runtime_error_count": int(ep.get("runtime_error_count", 0)),
        "human_queries_used": int(ep.get("human_queries_used", 0)),
        "llm_calls": int(llm_stats.get("calls", 0)),
        "llm_fallbacks": int(llm_stats.get("fallback_count", 0)),
        "llm_api_errors": int(llm_stats.get("api_error_count", 0)),
        "impact_refines": int(ep.get("impact_refines", 0)),
        "wall_sec": float(ep.get("wall_sec", 0.0)),
        "zones_all": zones_all,
        "modes_all": modes_all,
        "zones_succ": zones_succ,
        "modes_succ": modes_succ,
        "zone_x_mode_succ": zone_x_mode_succ,
    }


def _compute_endpoint_contrast(
    rows: list[dict[str, Any]],
    per_arm: dict[str, list[dict[str, Any]]],
    comp: str,
    treat: str,
    contrast_id: str,
    note: str,
    *,
    endpoint: str,
    n_boot: int = 20000,
    boot_seed: int = 20261126,
) -> dict[str, Any]:
    if endpoint == "placement":
        k_bin = "final_success"
        k_first = "first_success_capped13"
        k_cnt = "trial_success_count"
    elif endpoint == "body_zone_compliant":
        k_bin = "body_compliant_success"
        k_first = "body_compliant_first_capped13"
        k_cnt = "body_compliant_trial_count"
    else:
        raise ValueError(f"Unknown endpoint: {endpoint}")

    c_list = per_arm[comp]
    t_list = per_arm[treat]
    n = len(rows)

    gains = sum(int(t[k_bin] == 1 and c[k_bin] == 0) for c, t in zip(c_list, t_list))
    losses = sum(int(t[k_bin] == 0 and c[k_bin] == 1) for c, t in zip(c_list, t_list))
    both_pass = sum(int(t[k_bin] == 1 and c[k_bin] == 1) for c, t in zip(c_list, t_list))
    both_fail = sum(int(t[k_bin] == 0 and c[k_bin] == 0) for c, t in zip(c_list, t_list))

    first_c = [int(c[k_first]) for c in c_list]
    first_t = [int(t[k_first]) for t in t_list]
    first_diffs = [ft - fc for fc, ft in zip(first_c, first_t)]
    first_dp = exact_dp_paired_signflip_p(first_diffs)

    cnt_diffs = [int(t[k_cnt]) - int(c[k_cnt]) for c, t in zip(c_list, t_list)]
    rate_diffs = [
        (int(t[k_cnt]) / max(1, int(t["n_trials"]))) - (int(c[k_cnt]) / max(1, int(c["n_trials"])))
        for c, t in zip(c_list, t_list)
    ]
    trial_dp = exact_dp_paired_signflip_p(cnt_diffs)
    ci_lo, ci_hi = cluster_bootstrap_ci95(rate_diffs, n_boot=n_boot, seed=boot_seed)

    return {
        "contrast_id": contrast_id,
        "endpoint": endpoint,
        "comparator": comp,
        "treatment": treat,
        "comparator_label": ARM_META.get(comp, {}).get("label", comp),
        "treatment_label": ARM_META.get(treat, {}).get("label", treat),
        "note": note,
        "n_layouts": n,
        "comparator_solved": sum(int(c[k_bin]) for c in c_list),
        "treatment_solved": sum(int(t[k_bin]) for t in t_list),
        "layout_gains": gains,
        "layout_losses": losses,
        "layout_both_pass": both_pass,
        "layout_both_fail": both_fail,
        "exact_mcnemar_p": exact_mcnemar_p(gains, losses),
        "first_trial_mean_diff": mean(first_diffs) if first_diffs else 0.0,
        "first_trial_dp_exact_p": first_dp["p_value"],
        "first_trial_wilcoxon_p": optional_wilcoxon_p(first_t, first_c),
        "trial_count_comparator": sum(int(c[k_cnt]) for c in c_list),
        "trial_count_treatment": sum(int(t[k_cnt]) for t in t_list),
        "trial_count_total_diff": sum(cnt_diffs),
        "trial_count_diffs_by_layout": cnt_diffs,
        "trial_rate_mean_diff": mean(rate_diffs) if rate_diffs else 0.0,
        "trial_rate_mean_diff_pp": 100.0 * (mean(rate_diffs) if rate_diffs else 0.0),
        "trial_rate_bootstrap_ci95": [ci_lo, ci_hi],
        "trial_rate_bootstrap_ci95_pp": [100.0 * ci_lo, 100.0 * ci_hi],
        "trial_rate_dp_exact_p": trial_dp["p_value"],
        "trial_rate_dp_method": trial_dp["method"],
        "trial_rate_dp_nonzero_clusters": trial_dp["n_nonzero_clusters"],
    }


def _load_jsonl_by_seed(path: Path) -> dict[int, dict[str, Any]]:
    by_seed: dict[int, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_seed[int(row["env_seed"])] = row
    return by_seed


def analyze_table7(
    *,
    existing_episodes: Path | None,
    new_episodes: Path | None,
    out_dir: Path,
    n_boot: int = 20000,
    boot_seed: int = 20261126,
) -> dict[str, Any]:
    existing_map = (
        _load_jsonl_by_seed(existing_episodes)
        if existing_episodes is not None and existing_episodes.exists()
        else {}
    )
    new_map = (
        _load_jsonl_by_seed(new_episodes)
        if new_episodes is not None and new_episodes.exists()
        else {}
    )

    if existing_map and new_map:
        matched_seeds = sorted(set(existing_map) & set(new_map))
        if not matched_seeds:
            raise ValueError(
                f"No overlapping env_seeds between {existing_episodes} ({sorted(existing_map)}) "
                f"and {new_episodes} ({sorted(new_map)})"
            )
    elif existing_map:
        matched_seeds = sorted(existing_map)
    elif new_map:
        matched_seeds = sorted(new_map)
    else:
        raise FileNotFoundError(
            f"Neither existing episodes ({existing_episodes}) nor new episodes ({new_episodes}) found"
        )

    merged_rows: list[dict[str, Any]] = []
    for s in matched_seeds:
        arms: dict[str, Any] = {}
        if s in existing_map:
            arms.update(existing_map[s].get("arms") or {})
        if s in new_map:
            arms.update(new_map[s].get("arms") or {})
        merged_rows.append(
            {
                "env_seed": s,
                "click": (existing_map.get(s) or new_map.get(s) or {}).get("click"),
                "vision": (existing_map.get(s) or {}).get("vision"),
                "arms": arms,
            }
        )

    # Determine arms present across ALL matched layouts
    common_arms_set = set(merged_rows[0]["arms"].keys())
    for r in merged_rows[1:]:
        common_arms_set &= set(r["arms"].keys())
    present_arms = [a for a in ARM_ORDER if a in common_arms_set]
    for extra in sorted(common_arms_set - set(present_arms)):
        present_arms.append(extra)

    per_arm_rows: dict[str, list[dict[str, Any]]] = {
        arm: [_extract_arm_layout_metrics(row, arm) for row in merged_rows]
        for arm in present_arms
    }

    n_layouts = len(merged_rows)
    orig12_present = [s for s in matched_seeds if s in ORIG12_SEEDS]
    new12_present = [s for s in matched_seeds if s in NEW12_SEEDS]

    arms_summary: dict[str, Any] = {}
    for arm in present_arms:
        recs = per_arm_rows[arm]
        zones_all_tot: Counter[str] = Counter()
        modes_all_tot: Counter[str] = Counter()
        zones_succ_tot: Counter[str] = Counter()
        modes_succ_tot: Counter[str] = Counter()
        zxm_succ_tot: Counter[str] = Counter()
        for rec in recs:
            zones_all_tot.update(rec["zones_all"])
            modes_all_tot.update(rec["modes_all"])
            zones_succ_tot.update(rec["zones_succ"])
            modes_succ_tot.update(rec["modes_succ"])
            zxm_succ_tot.update(rec["zone_x_mode_succ"])

        trial_n = sum(r["n_trials"] for r in recs)
        trial_succ = sum(r["trial_success_count"] for r in recs)
        body_trial_succ = sum(r["body_compliant_trial_count"] for r in recs)
        layouts_solved = sum(r["final_success"] for r in recs)
        body_layouts_solved = sum(r["body_compliant_success"] for r in recs)
        first_trials = [r["first_success_capped13"] for r in recs]
        body_first_trials = [r["body_compliant_first_capped13"] for r in recs]

        arms_summary[arm] = {
            **ARM_META.get(arm, {"label": arm, "candidates": "unknown"}),
            "n_layouts": n_layouts,
            "layouts_solved": layouts_solved,
            "layout_success_rate": layouts_solved / n_layouts,
            "orig12_solved": sum(r["final_success"] for r in recs if r["env_seed"] in ORIG12_SEEDS),
            "orig12_n": len(orig12_present),
            "new12_solved": sum(r["final_success"] for r in recs if r["env_seed"] in NEW12_SEEDS),
            "new12_n": len(new12_present),
            "trial_successes": trial_succ,
            "trial_n": trial_n,
            "trial_success_rate": trial_succ / max(1, trial_n),
            "first_success_mean_capped13": mean(first_trials),
            "first_success_median_capped13": float(median(first_trials)),
            "body_compliant_layouts_solved": body_layouts_solved,
            "body_compliant_layout_rate": body_layouts_solved / n_layouts,
            "body_compliant_orig12_solved": sum(
                r["body_compliant_success"] for r in recs if r["env_seed"] in ORIG12_SEEDS
            ),
            "body_compliant_new12_solved": sum(
                r["body_compliant_success"] for r in recs if r["env_seed"] in NEW12_SEEDS
            ),
            "body_compliant_trial_successes": body_trial_succ,
            "body_compliant_trial_rate": body_trial_succ / max(1, trial_n),
            "body_compliant_share_of_success_trials": (
                body_trial_succ / trial_succ if trial_succ > 0 else None
            ),
            "body_compliant_first_trial_mean_capped13": mean(body_first_trials),
            "body_compliant_first_trial_median_capped13": float(median(body_first_trials)),
            "first_success_in_body_zone_layouts": sum(r["first_success_in_body_zone"] for r in recs),
            "body_contact_mode_layouts_solved": sum(r["body_contact_mode_success"] for r in recs),
            "mixed_or_body_contact_layouts_solved": sum(
                r["mixed_or_body_contact_success"] for r in recs
            ),
            "verified_incumbent": sum(r["verified_best"] for r in recs),
            "runtime_errors": sum(r["runtime_error_count"] for r in recs),
            "human_queries": sum(r["human_queries_used"] for r in recs),
            "llm_calls": sum(r["llm_calls"] for r in recs),
            "llm_fallbacks": sum(r["llm_fallbacks"] for r in recs),
            "llm_api_errors": sum(r["llm_api_errors"] for r in recs),
            "episodes_with_impact_refinement": sum(int(r["impact_refines"] > 0) for r in recs),
            "mean_episode_wall_sec": mean(r["wall_sec"] for r in recs),
            "trials_with_telemetry": sum(r["with_telemetry"] for r in recs),
            "all_trials_zone_counts": {k: int(zones_all_tot.get(k, 0)) for k in ZONE_KEYS},
            "all_trials_contact_mode_counts": {
                k: int(modes_all_tot.get(k, 0)) for k in CONTACT_MODE_KEYS
            },
            "success_trials_zone_counts": {k: int(zones_succ_tot.get(k, 0)) for k in ZONE_KEYS},
            "success_trials_contact_mode_counts": {
                k: int(modes_succ_tot.get(k, 0)) for k in CONTACT_MODE_KEYS
            },
            "success_trials_zone_x_mode": dict(sorted(zxm_succ_tot.items())),
        }

    placement_contrasts: list[dict[str, Any]] = []
    body_contrasts: list[dict[str, Any]] = []
    for idx, (comp, treat, cid, note) in enumerate(CONTRASTS):
        if comp not in present_arms or treat not in present_arms:
            continue
        placement_contrasts.append(
            _compute_endpoint_contrast(
                merged_rows,
                per_arm_rows,
                comp,
                treat,
                cid,
                note,
                endpoint="placement",
                n_boot=n_boot,
                boot_seed=boot_seed + idx,
            )
        )
        body_contrasts.append(
            _compute_endpoint_contrast(
                merged_rows,
                per_arm_rows,
                comp,
                treat,
                cid,
                note,
                endpoint="body_zone_compliant",
                n_boot=n_boot,
                boot_seed=boot_seed + 1000 + idx,
            )
        )

    for clist in (placement_contrasts, body_contrasts):
        apply_holm_correction(
            [(c, c["trial_rate_dp_exact_p"]) for c in clist if c["contrast_id"] in ATTRIBUTION_HOLM_FAMILY],
            "trial_rate_attribution_holm_p",
        )
        apply_holm_correction(
            [(c, c["trial_rate_dp_exact_p"]) for c in clist if c["contrast_id"] in PAPER_PLANNED_HOLM_FAMILY],
            "trial_rate_paper_planned_holm_p",
        )

    per_seed_matrix: list[dict[str, Any]] = []
    for row in merged_rows:
        s = int(row["env_seed"])
        entry: dict[str, Any] = {"env_seed": s, "split": "orig12" if s in ORIG12_SEEDS else "new12"}
        for arm in present_arms:
            rec = next(r for r in per_arm_rows[arm] if r["env_seed"] == s)
            entry[arm] = {
                "solved": rec["final_success"],
                "first_trial": rec["first_success_capped13"],
                "trial_succ": rec["trial_success_count"],
                "body_solved": rec["body_compliant_success"],
                "body_first_trial": rec["body_compliant_first_capped13"],
                "body_trial_succ": rec["body_compliant_trial_count"],
            }
        per_seed_matrix.append(entry)

    summary = {
        "n_layouts": n_layouts,
        "env_seeds": matched_seeds,
        "orig12_seeds": orig12_present,
        "new12_seeds": new12_present,
        "budget": BUDGET,
        "human_budget": HUMAN_BUDGET,
        "sources": {
            "existing_episodes": str(existing_episodes) if existing_episodes and existing_episodes.exists() else None,
            "new_episodes": str(new_episodes) if new_episodes and new_episodes.exists() else None,
        },
        "arms_present": present_arms,
        "arms": arms_summary,
        "contrasts_placement": placement_contrasts,
        "contrasts_body_zone_compliant": body_contrasts,
        "per_seed_matrix": per_seed_matrix,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "summary_8arms.json"
    md_path = out_dir / "TABLE7_AUDIT.md"
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_audit(summary), encoding="utf-8")
    return summary


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "—"
    if val < 1e-3:
        return f"{val:.3g}"
    return f"{val:.4f}"


def _render_markdown_audit(summary: dict[str, Any]) -> str:
    n = summary["n_layouts"]
    n_orig = len(summary["orig12_seeds"])
    n_new = len(summary["new12_seeds"])
    arms_present = summary["arms_present"]
    arms = summary["arms"]

    lines: list[str] = [
        "# Table 7 Attribution Ablation & Body-Zone Compliance Audit",
        "",
        f"- **Matched unseen layouts**: `{n}` (`env_seeds`: `{summary['env_seeds'][0]}..{summary['env_seeds'][-1]}`; "
        f"orig12={n_orig}, new12={n_new})",
        f"- **Arms analyzed**: `{len(arms_present)}` ({', '.join(f'`{a}`' for a in arms_present)})",
        f"- **Protocol**: `budget={summary['budget']}`, `human_budget={summary['human_budget']}`, "
        "body-zone compliance defined as `trial.success == True` and `telemetry.scalars.grasp_height_zone == \"body_zone\"` "
        "(`grasp_height < 107.25 mm`, below the AutoBio 50 mL screw-cap lower lip).",
        f"- **Sources**: existing=`{summary['sources']['existing_episodes']}`, "
        f"new=`{summary['sources']['new_episodes']}`",
        "",
        "## 1. Main Table — Placement Success & Body-Zone Compliant Placement Success",
        "",
        "| Arm | Candidates | Placement Solved | Orig12 / New12 | Trial Succ. | First Trial (mean / med) | "
        "**Body-Zone Solved** | **Body Orig12 / New12** | **Body Trial Succ.** | Body Share of Succ. | LLM Calls | Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms_present:
        a = arms[arm]
        share = (
            f"{100.0 * a['body_compliant_share_of_success_trials']:.1f}%"
            if a["body_compliant_share_of_success_trials"] is not None
            else "—"
        )
        lines.append(
            f"| {a['label']} (`{arm}`) | {a['candidates']} | "
            f"{a['layouts_solved']}/{n} ({100.0 * a['layout_success_rate']:.1f}%) | "
            f"{a['orig12_solved']}/{a['orig12_n']} / {a['new12_solved']}/{a['new12_n']} | "
            f"{a['trial_successes']}/{a['trial_n']} ({100.0 * a['trial_success_rate']:.1f}%) | "
            f"{a['first_success_mean_capped13']:.2f} / {a['first_success_median_capped13']:.1f} | "
            f"**{a['body_compliant_layouts_solved']}/{n}** ({100.0 * a['body_compliant_layout_rate']:.1f}%) | "
            f"{a['body_compliant_orig12_solved']}/{a['orig12_n']} / {a['body_compliant_new12_solved']}/{a['new12_n']} | "
            f"**{a['body_compliant_trial_successes']}/{a['trial_n']}** ({100.0 * a['body_compliant_trial_rate']:.1f}%) | "
            f"{share} | {a['llm_calls']} | {a['mean_episode_wall_sec']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Grasp Height Zone & Realized Contact Mode Audit (Reviewer #4)",
            "",
            "### 2a. Successful Trials Breakdown (`trial.success == True`)",
            "",
            "| Arm | Succ. Trials | `body_zone` | `cap_zone` | `cap_top_envelope` | "
            "Contact `body` | Contact `mixed` | Contact `cap` | Zone×Mode Detail |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for arm in arms_present:
        a = arms[arm]
        zs = a["success_trials_zone_counts"]
        ms = a["success_trials_contact_mode_counts"]
        zxm = ", ".join(f"{k}={v}" for k, v in a["success_trials_zone_x_mode"].items()) or "—"
        lines.append(
            f"| {a['label']} | {a['trial_successes']} | "
            f"{zs['body_zone']} | {zs['cap_zone']} | {zs['cap_top_envelope']} | "
            f"{ms['body']} | {ms['mixed']} | {ms['cap']} | {zxm} |"
        )

    lines.extend(
        [
            "",
            "### 2b. All Executed Trials Breakdown (`288` trials/arm at N=24)",
            "",
            "| Arm | Telemetry | `body_zone` | `cap_zone` | `cap_top_envelope` | "
            "Contact `body` | Contact `mixed` | Contact `cap` | Contact `none` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms_present:
        a = arms[arm]
        za = a["all_trials_zone_counts"]
        ma = a["all_trials_contact_mode_counts"]
        lines.append(
            f"| {a['label']} | {a['trials_with_telemetry']}/{a['trial_n']} | "
            f"{za['body_zone']} | {za['cap_zone']} | {za['cap_top_envelope']} | "
            f"{ma['body']} | {ma['mixed']} | {ma['cap']} | {ma['none']} |"
        )

    for title, key in (
        ("## 3. Paired Exact Attribution Contrasts — Standard Placement Success", "contrasts_placement"),
        ("## 4. Paired Exact Attribution Contrasts — Body-Zone Compliant Placement Success", "contrasts_body_zone_compliant"),
    ):
        lines.extend(
            [
                "",
                title,
                "",
                "| Contrast | Comparator -> Treatment | Solved (C -> T) | Gains/Losses | Exact McNemar p | "
                "Trial Rate Diff [95% CI] (pp) | Exact 2^k DP p | Attr. Holm p | First-Trial Diff (DP p) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for c in summary[key]:
            lo_pp, hi_pp = c["trial_rate_bootstrap_ci95_pp"]
            holm_str = _fmt_p(c.get("trial_rate_attribution_holm_p"))
            lines.append(
                f"| `{c['contrast_id']}` | {c['comparator_label']} → {c['treatment_label']} | "
                f"{c['comparator_solved']} → {c['treatment_solved']} | "
                f"{c['layout_gains']}/{c['layout_losses']} | {_fmt_p(c['exact_mcnemar_p'])} | "
                f"{c['trial_rate_mean_diff_pp']:+.1f} [{lo_pp:+.1f}, {hi_pp:+.1f}] | "
                f"{_fmt_p(c['trial_rate_dp_exact_p'])} (k={c['trial_rate_dp_nonzero_clusters']}) | "
                f"{holm_str} | {c['first_trial_mean_diff']:+.2f} ({_fmt_p(c['first_trial_dp_exact_p'])}) |"
            )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _parse_seeds(raw_seeds: list[str] | None) -> list[int]:
    if not raw_seeds:
        return list(DEFAULT_SEEDS)
    out: list[int] = []
    for token in raw_seeds:
        for part in token.split(","):
            part = part.strip()
            if not part:
                continue
            out.append(int(part))
    dedup = sorted(set(out))
    if len(dedup) != len(out):
        raise ValueError("Duplicate seeds provided; pass distinct integer env_seeds.")
    return dedup


def _check_dataset_overlap(seeds: list[int]) -> dict[str, list[int]]:
    overlap: dict[str, list[int]] = {}
    if not DEFAULT_DATASET_DIR.exists():
        return overlap
    seed_set = set(seeds)
    for name in ("physics_rollouts", "vision_samples"):
        p = DEFAULT_DATASET_DIR / f"{name}.jsonl"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as stream:
            overlap[name] = sorted(seed_set & {int(json.loads(line)["env_seed"]) for line in stream})
    return overlap


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        "--env-seeds",
        dest="seeds",
        nargs="+",
        default=None,
        help="Space- or comma-separated env_seeds (default: 200..223).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel MuJoCo worker processes.")
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--existing-episodes",
        type=Path,
        default=DEFAULT_EXISTING_EPISODES,
        help="Existing 6-arm episodes.jsonl ledger (pass 'none' to skip).",
    )
    parser.add_argument(
        "--new-episodes",
        type=Path,
        default=None,
        help="Optional path to episodes_new_arms.jsonl for --analyze-only.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Skip MuJoCo execution and run 8-arm / 6-arm audit & statistical analysis.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip seeds already written to <out-dir>/episodes_new_arms.jsonl.",
    )
    parser.add_argument(
        "--verify-planar512-parity",
        action="store_true",
        help="Also run planar+512 pool on each seed and assert bit-for-bit parity against existing episodes.",
    )
    parser.add_argument("--n-boot", type=int, default=20000, help="Bootstrap resamples for 95%% CI.")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    existing_path = (
        None
        if str(args.existing_episodes).lower() == "none"
        else args.existing_episodes.resolve()
    )
    new_ledger_path = (
        args.new_episodes.resolve()
        if args.new_episodes is not None
        else (out_dir / "episodes_new_arms.jsonl")
    )

    if args.analyze_only:
        summary = analyze_table7(
            existing_episodes=existing_path,
            new_episodes=new_ledger_path if new_ledger_path.exists() else None,
            out_dir=out_dir,
            n_boot=args.n_boot,
        )
        print(f"Wrote {out_dir / 'summary_8arms.json'} and {out_dir / 'TABLE7_AUDIT.md'}")
        print(json.dumps(
            {
                "n_layouts": summary["n_layouts"],
                "arms_present": summary["arms_present"],
                "placement_solved": {a: summary["arms"][a]["layouts_solved"] for a in summary["arms_present"]},
                "body_zone_solved": {
                    a: summary["arms"][a]["body_compliant_layouts_solved"]
                    for a in summary["arms_present"]
                },
            },
            indent=2,
        ))
        return

    seeds = _parse_seeds(args.seeds)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    overlap = _check_dataset_overlap(seeds)
    if any(overlap.values()):
        parser.error(f"Layout seeds overlap the Stage II dataset: {overlap}")

    out_dir.mkdir(parents=True, exist_ok=True)
    completed_seeds: set[int] = set()
    if new_ledger_path.exists():
        if not args.resume:
            parser.error(
                f"{new_ledger_path} already exists; pass --resume to continue or use a fresh --out-dir."
            )
        completed_seeds = set(_load_jsonl_by_seed(new_ledger_path).keys())

    pending_seeds = [s for s in seeds if s not in completed_seeds]
    print(
        f"Running {len(pending_seeds)} layout(s) (total requested={len(seeds)}, "
        f"already done={len(completed_seeds)}) with workers={args.workers}",
        flush=True,
    )

    if pending_seeds:
        mode = "a" if args.resume and new_ledger_path.exists() else "x"
        with new_ledger_path.open(mode, encoding="utf-8") as ledger:
            if args.workers == 1:
                for seed in pending_seeds:
                    row = _run_layout(
                        seed,
                        args.autobio_dir.resolve(),
                        verify_planar512_parity=args.verify_planar512_parity,
                    )
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
                    _print_layout_progress(row)
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = [
                        pool.submit(
                            _run_layout,
                            seed,
                            args.autobio_dir.resolve(),
                            verify_planar512_parity=args.verify_planar512_parity,
                        )
                        for seed in pending_seeds
                    ]
                    for future in as_completed(futures):
                        row = future.result()
                        ledger.write(json.dumps(row, allow_nan=False) + "\n")
                        ledger.flush()
                        _print_layout_progress(row)

    if args.verify_planar512_parity and existing_path and existing_path.exists():
        _verify_parity_against_existing(new_ledger_path, existing_path)

    # Record run provenance metadata
    from importlib.metadata import version as pkg_version

    run_meta = {
        "env_seeds": seeds,
        "dataset_seed_overlap": overlap,
        "budget": BUDGET,
        "human_budget": HUMAN_BUDGET,
        "mujoco": pkg_version("mujoco"),
        "stage_wm_sha256": _sha256(DEFAULT_STAGE_WM) if DEFAULT_STAGE_WM.exists() else None,
        "arms_executed": list(NEW_ARMS),
        "workers": args.workers,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    summary = analyze_table7(
        existing_episodes=existing_path,
        new_episodes=new_ledger_path,
        out_dir=out_dir,
        n_boot=args.n_boot,
    )
    print(f"Wrote {out_dir / 'summary_8arms.json'} and {out_dir / 'TABLE7_AUDIT.md'}", flush=True)
    print(
        json.dumps(
            {
                "n_layouts": summary["n_layouts"],
                "arms_present": summary["arms_present"],
                "placement_solved": {a: summary["arms"][a]["layouts_solved"] for a in summary["arms_present"]},
                "body_zone_solved": {
                    a: summary["arms"][a]["body_compliant_layouts_solved"]
                    for a in summary["arms_present"]
                },
            },
            indent=2,
        ),
        flush=True,
    )


def _print_layout_progress(row: dict[str, Any]) -> None:
    parts = []
    for arm in NEW_ARMS:
        ep = row["arms"][arm]
        body_ok = any(
            bool(t.get("success")) and _trial_zone(t) == "body_zone"
            for t in ep.get("trials") or []
        )
        parts.append(
            f"{arm}: solved={int(ep['final_success'])} "
            f"(first={ep['first_success_trial']}, body={int(body_ok)}, wall={ep['wall_sec']:.1f}s)"
        )
    print(f"Layout {row['env_seed']}: " + " | ".join(parts), flush=True)


def _verify_parity_against_existing(new_ledger_path: Path, existing_path: Path) -> None:
    new_rows = _load_jsonl_by_seed(new_ledger_path)
    old_rows = _load_jsonl_by_seed(existing_path)
    checked = 0
    for seed, nrow in sorted(new_rows.items()):
        pcheck = nrow.get("planar512_parity_check")
        if not pcheck or seed not in old_rows:
            continue
        ref_ep = old_rows[seed]["arms"].get("stage_i_planar_pool512")
        if ref_ep is None:
            continue
        ref_params = [t["params"] for t in ref_ep["trials"]]
        got_params = pcheck["trial_params"]
        if len(ref_params) != len(got_params):
            raise AssertionError(f"Seed {seed}: trial count mismatch {len(got_params)} != {len(ref_params)}")
        max_diff = 0.0
        for idx, (rp, gp) in enumerate(zip(ref_params, got_params), start=1):
            for k in rp:
                diff = abs(float(rp[k]) - float(gp[k]))
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-5:
                    raise AssertionError(
                        f"Seed {seed} trial {idx} param {k}: got {gp[k]} != ref {rp[k]} (diff={diff})"
                    )
        checked += 1
        print(
            f"[PARITY OK] Seed {seed}: _run_no_wm_pool512_episode reproduced stage_i_planar_pool512 "
            f"across all {len(ref_params)} trials (max_abs_param_diff={max_diff:.2e})",
            flush=True,
        )
    if checked == 0:
        print("[PARITY WARN] No seeds overlapped with stage_i_planar_pool512 reference.", flush=True)


if __name__ == "__main__":
    main()
