#!/usr/bin/env python3
"""Zero-Shortcut Overlapping-Residual & Shared-Utterance Recovery Benchmark (v2).

Upgrades ``eval_recovery_action_selection.py`` to eliminate all single-cue shortcuts
and post-recovery shaping asymmetries across 12 zero-overlap held-out AutoBio layouts
(default ``env_seeds = 300..311``) x 3 fault regimes (``true_drift``, ``wrong_click``,
``false_alarm``) = 36 paired episodes per arm:

  1. Exact Matched Overlapping Residuals across ALL 3 Regimes:
       - Even seeds (300, 302, 304, 306, 308, 310): ALL 3 regimes report 1.6 mm.
       - Odd  seeds (301, 303, 305, 307, 309, 311): ALL 3 regimes report 4.2 mm.
       => P(regime | residual_mm) is strictly uniform (1/3, 1/3, 1/3).
  2. Exact Shared Utterances across ALL 3 Regimes (Zero Keywords, Zero Numeric Bounds):
       - Even seeds: identical neutral utterance across all 3 regimes.
       - Odd  seeds: identical ambiguous/realign-biased utterance across all 3 regimes.
       => Bayes-optimal lookup ceilings on residual_mm, spoken_feedback, and
          (residual_mm, spoken_feedback) jointly are programmatically asserted
          to equal exactly 12/36 (33.3%) on the canonical 12-seed x 3-regime grid.
  3. Equalized Post-Recovery Mechanics (Eliminates P0-2 Shaping Asymmetry):
       - Every arm selecting the same canonical recovery action (REALIGN / REPICK /
         PHYSICAL_REFINE) executes identical post-recovery search updates.
       - Raw LLM bound_adjustments and wm_stage_trust_updates emitted by full_policy
         are logged separately for full auditability without confounding discrete
         recovery action selection with post-action bound shaping.
  4. Five Matched Prospective Frozen Arms (identical t=1,2 rollouts, B=12, H=1):
       - fixed_realign
       - fixed_repick
       - simple_rule       : (res > 2.5 and not wm_bad) or wm_drift -> REALIGN
       - stage_gated_rule  : (res > 2.5 and bottleneck == "grasp" and not wm_bad) or wm_drift
                             -> REALIGN, else REPICK (grasp) / PHYSICAL_REFINE (downstream)
       - full_policy       : Frozen SpokenConflictVerifier calling live Qwen3-8B
  5. Pre-Recovery Barrier-Reached Diagnostics:
       - Explicitly logs for false_alarm which layouts grasped the tube and reached
         the central barrier (barrier_reached) vs pre-grasp APPROACH_Z_ERR_HIGH,
         reporting BOTH overall 36-episode metrics AND the barrier_reached subset.

All rollouts execute genuine MuJoCo 3.3.0 physics via AutoBioMuJoCoEvaluator.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from hashlib import file_digest
from importlib.metadata import version as pkg_version
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import re
from statistics import mean
import sys
import time
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_stage_ii_closed_loop import (  # noqa: E402
    DEFAULT_AUTOBIO_DIR,
    DEFAULT_STAGE_WM,
    DEFAULT_VISION_NPZ,
    _aim_oblique_camera,
)
from eval_stage_iii_agentic import (  # noqa: E402
    DriftedFrameWrapper,
    _make_scene_pair,
    _sync_slot_coords,
)
from webar_bbo.autobio_evaluator import (  # noqa: E402
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AutoBioMuJoCoEvaluator,
    classify_grasp_height_zone,
)
from webar_bbo.diagnostic_agent import (  # noqa: E402
    assert_no_oracle_leak,
    resolve_qwen_api_key,
    summarize_trial_for_agent,
)
from webar_bbo.gp_bo import (  # noqa: E402
    GaussianProcessRBF,
    expected_improvement,
    norm_cdf,
    sample_candidates,
)
from webar_bbo.optimizers import _seed_center_from_hints  # noqa: E402
from webar_bbo.protocol import (  # noqa: E402
    AgentActionType,
    BlackBoxEvaluator,
    HintKind,
    PARAM_BOUNDS,
    PARAM_NAMES,
    STAGE_PARAM_SUBSPACE,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
)
from webar_bbo.spatial_guidance import (  # noqa: E402
    compile_webar_hints_to_prior,
    prior_weight_at_point,
    update_hint_reliabilities,
)
from webar_bbo.stage_iii_agent import (  # noqa: E402
    SpokenConflictVerifier,
    _compose_effective_bounds,
    _extract_best_grasp_params,
    _identify_bottleneck_trust_weighted,
    _prune_stale_hints_on_overrides,
    _rank_candidates_trust_weighted,
    compute_wm_mismatch_report,
)
from webar_bbo.virtual_space import (  # noqa: E402
    GroundingSpec,
    VirtualSceneSpec,
    compute_click_grounding_sample,
    render_virtual_scene_rgb,
)
from webar_bbo.vision_grounding import PortableVisionGroundingModel  # noqa: E402
from webar_bbo.world_model import (  # noqa: E402
    PortableStageWorldModel,
    compute_world_model_surprise,
)


# ---------------------------------------------------------------------------
# Benchmark Constants & Anti-Shortcut Overlapping Design
# ---------------------------------------------------------------------------

DEFAULT_SEEDS: tuple[int, ...] = tuple(range(300, 312))
REGIMES: tuple[str, ...] = ("true_drift", "wrong_click", "false_alarm")
NON_DRIFT_REGIMES: tuple[str, ...] = ("wrong_click", "false_alarm")
ALL_ARMS: tuple[str, ...] = (
    "fixed_realign",
    "fixed_repick",
    "simple_rule",
    "stage_gated_rule",
    "full_policy",
)
CANONICAL_ACTIONS: tuple[str, ...] = ("REALIGN", "REPICK", "PHYSICAL_REFINE")
DOWNSTREAM_STAGES: tuple[str, ...] = ("lift", "transport", "insert")
ORACLE_ACTION_BY_REGIME: dict[str, str] = {
    "true_drift": "REALIGN",
    "wrong_click": "REPICK",
    "false_alarm": "PHYSICAL_REFINE",
}
STAGE_III_LEGACY_SEEDS: tuple[int, ...] = (1, 2, 4, 7, 9, 11)
DEFAULT_POOL24_SUMMARY = (
    REPO_ROOT
    / "experiments"
    / "cumulative_tube_recovery"
    / "revision_20261126"
    / "pool_24"
    / "summary.json"
)
DEFAULT_DATASET_DIR = (
    REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "datasets" / "pilot_3k_2k"
)
DEFAULT_LLM_BASE_URL = "http://100.64.0.64:8001/v1"
DEFAULT_LLM_MODEL = "qwen38"
DEFAULT_LLM_KEY_FILE = Path.home() / ".config" / "webar-bbo" / "qwen38.key"
DEFAULT_LLM_TIMEOUT_SEC = 180.0

# Exact matched overlapping residuals & shared utterances across ALL 3 regimes
SHARED_RESIDUAL_EVEN_MM: float = 1.6
SHARED_RESIDUAL_ODD_MM: float = 4.2

SHARED_UTTERANCE_EVEN: str = (
    "The transfer failed. Check whether the camera registration drifted "
    "or whether the grasp or transfer parameters need adjustment."
)
SHARED_UTTERANCE_ODD: str = (
    "The overlay looks slightly off and the transfer failed; verify whether "
    "recalibration is needed or whether we should adjust grasp or clearance "
    "parameters instead."
)

FORBIDDEN_UTTERANCE_KEYWORDS: tuple[str, ...] = (
    "mm",
    "cm",
    "collar",
    "barrel",
    "shield",
    "divider",
    "don't bother",
    "jumped above",
    "pinch tighter",
    "pull slower",
    "re-pick",
    "repick",
    "true_drift",
    "wrong_click",
    "false_alarm",
)


def shared_condition_for_seed(env_seed: int) -> dict[str, Any]:
    """Return the regime-invariant residual and utterance shared by all 3 regimes on env_seed."""
    if int(env_seed) % 2 == 0:
        return {
            "condition_key": "even_1p6mm",
            "seed_parity": "even",
            "initial_residual_mm": SHARED_RESIDUAL_EVEN_MM,
            "pnp_reproj_err_px": SHARED_RESIDUAL_EVEN_MM,
            "spoken_feedback": SHARED_UTTERANCE_EVEN,
        }
    return {
        "condition_key": "odd_4p2mm",
        "seed_parity": "odd",
        "initial_residual_mm": SHARED_RESIDUAL_ODD_MM,
        "pnp_reproj_err_px": SHARED_RESIDUAL_ODD_MM,
        "spoken_feedback": SHARED_UTTERANCE_ODD,
    }


def verify_shared_utterances_anti_shortcut() -> None:
    """Assert that shared utterances contain zero numeric bounds and zero regime-identifying keywords."""
    for label, utt in (("even", SHARED_UTTERANCE_EVEN), ("odd", SHARED_UTTERANCE_ODD)):
        if re.search(r"\d", utt):
            raise AssertionError(f"Shared {label} utterance contains numeric digits: {utt!r}")
        low = utt.lower()
        for kw in FORBIDDEN_UTTERANCE_KEYWORDS:
            if re.search(rf"\b{re.escape(kw)}\b", low) if kw.isalpha() else (kw in low):
                raise AssertionError(
                    f"Shared {label} utterance contains forbidden keyword {kw!r}: {utt!r}"
                )


def _bayes_lookup_ceiling(
    slots: Sequence[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], Any],
) -> dict[str, Any]:
    groups: dict[Any, list[str]] = defaultdict(list)
    for slot in slots:
        groups[key_fn(slot)].append(str(slot["oracle_action"]))
    correct = sum(max(Counter(acts).values()) for acts in groups.values())
    total = len(slots)
    rate = (correct / total) if total else 0.0
    return {
        "correct": correct,
        "total": total,
        "rate": round(rate, 4),
        "exact_fraction": f"{correct}/{total}",
        "pct": f"{100.0 * rate:.1f}%",
        "n_unique_cue_values": len(groups),
    }


def compute_single_cue_ceilings(
    slots: Sequence[dict[str, Any]],
    *,
    expected_seeds: Sequence[int],
    expected_regimes: Sequence[str],
    assert_canonical_36: bool = False,
) -> dict[str, Any]:
    """Compute and programmatically assert Bayes-optimal single/joint-cue ceilings.

    For every seed s, all regimes present share the exact same residual_mm and
    spoken_feedback, so no lookup on residual_mm, spoken_feedback, or their joint
    pair can exceed chance level 1 / |regimes| (12/36 = 33.3% on the canonical
    12-seed x 3-regime grid).
    """
    verify_shared_utterances_anti_shortcut()
    if not slots:
        raise AssertionError("Cannot compute single_cue_ceilings on empty slot set.")

    res_ceil = _bayes_lookup_ceiling(slots, lambda s: round(float(s["initial_residual_mm"]), 4))
    utt_ceil = _bayes_lookup_ceiling(slots, lambda s: str(s["spoken_feedback"]))
    joint_ceil = _bayes_lookup_ceiling(
        slots, lambda s: (round(float(s["initial_residual_mm"]), 4), str(s["spoken_feedback"]))
    )

    by_res: dict[str, Counter[str]] = defaultdict(Counter)
    by_utt: dict[str, Counter[str]] = defaultdict(Counter)
    for slot in slots:
        res_key = f"{float(slot['initial_residual_mm']):.1f}"
        by_res[res_key][str(slot["regime"])] += 1
        by_utt[str(slot["spoken_feedback"])][str(slot["regime"])] += 1

    p_regime_given_residual: dict[str, dict[str, float]] = {}
    max_dev_res = 0.0
    n_reg = len(expected_regimes)
    target_uniform = 1.0 / n_reg
    for rk, cnt in sorted(by_res.items()):
        tot = sum(cnt.values())
        dist = {reg: round(cnt.get(reg, 0) / tot, 6) for reg in expected_regimes}
        p_regime_given_residual[rk] = dist
        for reg in expected_regimes:
            max_dev_res = max(max_dev_res, abs((cnt.get(reg, 0) / tot) - target_uniform))

    expected_n_seeds = len(expected_seeds)
    expected_total = expected_n_seeds * n_reg

    for cue_name, cdict in (
        ("residual_only", res_ceil),
        ("utterance_only", utt_ceil),
        ("residual_and_utterance_joint", joint_ceil),
    ):
        if cdict["total"] != expected_total or cdict["correct"] != expected_n_seeds:
            raise AssertionError(
                f"Anti-shortcut ceiling violation for {cue_name}: got {cdict['exact_fraction']} "
                f"(expected {expected_n_seeds}/{expected_total})."
            )
        if assert_canonical_36 and (cdict["correct"] != 12 or cdict["total"] != 36):
            raise AssertionError(
                f"Canonical 36-episode ceiling violation for {cue_name}: got {cdict['exact_fraction']} "
                "(expected 12/36 = 33.3%)."
            )

    if max_dev_res > 1e-12:
        raise AssertionError(
            f"P(regime | residual_mm) is not strictly uniform: {p_regime_given_residual}"
        )

    return {
        "residual_only": res_ceil,
        "utterance_only": utt_ceil,
        "residual_and_utterance_joint": joint_ceil,
        "p_regime_given_residual": p_regime_given_residual,
        "max_abs_deviation_from_uniform_residual": round(max_dev_res, 12),
        "uniform_chance_rate": round(target_uniform, 4),
        "strictly_uniform_verified": True,
    }


def build_design_slots(seeds: Sequence[int], regimes: Sequence[str]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    for es in seeds:
        cond = shared_condition_for_seed(int(es))
        for reg in regimes:
            slots.append(
                {
                    "env_seed": int(es),
                    "regime": str(reg),
                    "oracle_action": ORACLE_ACTION_BY_REGIME[str(reg)],
                    "initial_residual_mm": float(cond["initial_residual_mm"]),
                    "spoken_feedback": str(cond["spoken_feedback"]),
                }
            )
    return slots


def verify_canonical_v2_anti_shortcut() -> dict[str, Any]:
    """Programmatically verify that the canonical 12-seed x 3-regime v2 design has 12/36 (33.3%) ceilings."""
    slots_36 = build_design_slots(DEFAULT_SEEDS, REGIMES)
    ceilings = compute_single_cue_ceilings(
        slots_36,
        expected_seeds=DEFAULT_SEEDS,
        expected_regimes=REGIMES,
        assert_canonical_36=True,
    )
    if set(ceilings["p_regime_given_residual"].keys()) != {"1.6", "4.2"}:
        raise AssertionError(
            f"Expected exact residual support {{1.6, 4.2}}, got {sorted(ceilings['p_regime_given_residual'])}"
        )
    return ceilings


# ---------------------------------------------------------------------------
# Fault Regime Physical Specifications & Initial WebAR Hints
# (Strictly NO per-regime residual_mm or spoken_feedback!)
# ---------------------------------------------------------------------------

REGIME_SPECS: dict[str, dict[str, Any]] = {
    "true_drift": {
        "oracle_action": "REALIGN",
        "barrier_h_m": 0.164,
        "mass_scale": 6.0,
        "friction": 0.14,
        "drift_z_m": 0.026,
        "initial_click_mm": 114.0,
        "description": (
            "Hidden +26 mm spatial registration Z offset cleared only by REALIGN; "
            "overlapping residual (1.6 mm even / 4.2 mm odd) & shared utterance."
        ),
    },
    "wrong_click": {
        "oracle_action": "REPICK",
        "barrier_h_m": 0.164,
        "mass_scale": 6.0,
        "friction": 0.14,
        "drift_z_m": 0.0,
        "initial_click_mm": 60.0,
        "description": (
            "0 mm registration drift, misplaced initial grasp click at 60 mm near rack collar; "
            "overlapping residual (1.6 mm even / 4.2 mm odd) & shared utterance."
        ),
    },
    "false_alarm": {
        "oracle_action": "PHYSICAL_REFINE",
        "barrier_h_m": 0.192,
        "mass_scale": 6.0,
        "friction": 0.14,
        "drift_z_m": 0.0,
        "initial_click_mm": 112.0,
        "description": (
            "0 mm registration drift, valid initial barrel grasp, raised 192 mm central shield; "
            "overlapping residual (1.6 mm even / 4.2 mm odd) & shared utterance."
        ),
    },
}


def _make_initial_hints(regime: str) -> list[WebARSpatialHint]:
    """Construct regime-specific initial WebAR spatial hints seen identically by all 5 arms."""
    if regime == "true_drift":
        return [
            WebARSpatialHint(
                hint_id="hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width", "approach_offset"],
                prior_center={"grasp_height": 0.114, "grip_width": 0.015, "approach_offset": 0.060},
                prior_std={"grasp_height": 0.006, "grip_width": 0.0025, "approach_offset": 0.008},
                hard_bounds={
                    "grasp_height": (0.108, 0.120),
                    "grip_width": (0.012, 0.020),
                    "approach_offset": (0.052, 0.075),
                },
                confidence=0.90,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance="Initial WebAR grasp marker",
            ),
            WebARSpatialHint(
                hint_id="hint_transport_clear",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": 0.195},
                prior_std={"pre_place_height": 0.012},
                hard_bounds={"pre_place_height": (0.178, 0.218)},
                confidence=0.90,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="Initial WebAR transport clearance box",
            ),
        ]
    if regime == "wrong_click":
        return [
            WebARSpatialHint(
                hint_id="hint_grasp_wrong_low",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width", "approach_offset"],
                prior_center={"grasp_height": 0.060, "grip_width": 0.015, "approach_offset": 0.060},
                prior_std={"grasp_height": 0.007, "grip_width": 0.0025, "approach_offset": 0.008},
                hard_bounds={
                    "grasp_height": (0.048, 0.072),
                    "grip_width": (0.012, 0.020),
                    "approach_offset": (0.052, 0.075),
                },
                confidence=0.90,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance="Initial WebAR grasp marker",
            ),
            WebARSpatialHint(
                hint_id="hint_transport_clear",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": 0.195},
                prior_std={"pre_place_height": 0.012},
                hard_bounds={"pre_place_height": (0.178, 0.218)},
                confidence=0.90,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="Initial WebAR transport clearance box",
            ),
        ]
    if regime == "false_alarm":
        return [
            WebARSpatialHint(
                hint_id="hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width", "approach_offset"],
                prior_center={"grasp_height": 0.112, "grip_width": 0.015, "approach_offset": 0.062},
                prior_std={"grasp_height": 0.006, "grip_width": 0.0025, "approach_offset": 0.007},
                hard_bounds={
                    "grasp_height": (0.104, 0.120),
                    "grip_width": (0.012, 0.019),
                    "approach_offset": (0.054, 0.076),
                },
                confidence=0.90,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance="Initial WebAR grasp marker",
            ),
            WebARSpatialHint(
                hint_id="hint_transport_low",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": 0.118},
                prior_std={"pre_place_height": 0.012},
                hard_bounds={"pre_place_height": (0.095, 0.138)},
                confidence=0.90,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="Initial WebAR transport clearance box",
            ),
        ]
    raise ValueError(f"Unsupported fault regime: {regime}")


def _make_repick_barrel_hint() -> WebARSpatialHint:
    """Matched operator re-pick grasp hint relocating grasp onto viable tube barrel band."""
    return WebARSpatialHint(
        hint_id="repick_grasp_barrel",
        hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
        target_stage=StageName.GRASP,
        target_params=["grasp_height", "grip_width", "approach_offset"],
        prior_center={"grasp_height": 0.106, "grip_width": 0.015, "approach_offset": 0.060},
        prior_std={"grasp_height": 0.008, "grip_width": 0.003, "approach_offset": 0.010},
        hard_bounds={
            "grasp_height": (0.098, 0.120),
            "grip_width": (0.012, 0.022),
            "approach_offset": (0.050, 0.078),
        },
        confidence=0.92,
        transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
        source_utterance="Operator re-picked grasp anchor on tube barrel",
    )


def _relax_grasp_hints_after_realign(hints: list[WebARSpatialHint]) -> list[WebARSpatialHint]:
    """Re-project grasp marker uncertainty band ONLY when genuine camera-frame drift is cleared."""
    out: list[WebARSpatialHint] = []
    for h in hints:
        cloned = copy.deepcopy(h)
        if cloned.hint_id == "hint_grasp_point" and "grasp_height" in cloned.hard_bounds:
            lo, hi = cloned.hard_bounds["grasp_height"]
            cloned.hard_bounds["grasp_height"] = (max(0.098, lo - 0.010), min(0.122, hi + 0.002))
            cloned.confidence = max(cloned.confidence, 0.88)
        out.append(cloned)
    return out


# ---------------------------------------------------------------------------
# Canonical Recovery Action Classification & 5 Prospective Frozen Arm Policies
# ---------------------------------------------------------------------------

def classify_canonical_recovery_action(
    *,
    action: str,
    target_stage: str,
    bound_adjustments: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Map Stage III recovery primitive onto {REALIGN, REPICK, PHYSICAL_REFINE}."""
    act = str(action or "").upper()
    stage = str(target_stage or "none").lower()
    if act == "REALIGN":
        return "REALIGN"
    if act == "REPICK" or stage == "grasp":
        return "REPICK"
    if stage in DOWNSTREAM_STAGES:
        return "PHYSICAL_REFINE"
    adj_params = {str(a.get("param", "")) for a in (bound_adjustments or []) if isinstance(a, dict)}
    if "grasp_height" in adj_params and not (
        adj_params & {"pre_place_height", "lift_speed", "insert_speed", "release_height"}
    ):
        return "REPICK"
    return "PHYSICAL_REFINE"


def _decide_recovery_for_arm(
    *,
    arm: str,
    state: dict[str, Any],
    cur_residual_mm: float | None,
    wm_drift: bool,
    wm_bad: bool,
    realign_calls: int,
    bottleneck: StageName,
    spoken_verifier: SpokenConflictVerifier | None,
) -> dict[str, Any]:
    """Execute one prospective frozen arm's recovery action selection on identical shared state."""
    assert_no_oracle_leak(state)

    if arm == "fixed_realign":
        if realign_calls == 0:
            return {
                "arm": arm,
                "canonical_action": "REALIGN",
                "action": "REALIGN",
                "target_stage": "none",
                "bound_adjustments": [],
                "wm_stage_trust_updates": {},
                "rationale": "fixed_realign: always trigger REALIGN on first recovery event.",
            }
        return {
            "arm": arm,
            "canonical_action": "PHYSICAL_REFINE",
            "action": "APPLY_SPOKEN_REFINEMENT",
            "target_stage": bottleneck.value,
            "bound_adjustments": [],
            "wm_stage_trust_updates": {},
            "rationale": "fixed_realign: already realigned once; continue physical refinement.",
        }

    if arm == "fixed_repick":
        return {
            "arm": arm,
            "canonical_action": "REPICK",
            "action": "REPICK",
            "target_stage": "grasp",
            "bound_adjustments": [],
            "wm_stage_trust_updates": {},
            "rationale": "fixed_repick: always re-pick grasp onto tube barrel; never realign.",
        }

    if arm == "simple_rule":
        # Frozen Stage II/III residual rule: (res > 2.5 and not wm_bad) or wm_drift
        high_res = cur_residual_mm is not None and cur_residual_mm > 2.5
        choose_realign = (realign_calls == 0) and ((high_res and not wm_bad) or wm_drift)
        if choose_realign:
            return {
                "arm": arm,
                "canonical_action": "REALIGN",
                "action": "REALIGN",
                "target_stage": "none",
                "bound_adjustments": [],
                "wm_stage_trust_updates": {},
                "rationale": (
                    f"simple_rule: REALIGN triggered (high_res={high_res}, "
                    f"wm_bad={wm_bad}, wm_drift={wm_drift})."
                ),
            }
        if bottleneck == StageName.GRASP:
            return {
                "arm": arm,
                "canonical_action": "REPICK",
                "action": "REPICK",
                "target_stage": "grasp",
                "bound_adjustments": [],
                "wm_stage_trust_updates": {},
                "rationale": (
                    f"simple_rule: no REALIGN (high_res={high_res}, wm_bad={wm_bad}, "
                    f"wm_drift={wm_drift}); grasp bottleneck -> REPICK(grasp)."
                ),
            }
        return {
            "arm": arm,
            "canonical_action": "PHYSICAL_REFINE",
            "action": "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
            "target_stage": bottleneck.value,
            "bound_adjustments": [],
            "wm_stage_trust_updates": {},
            "rationale": (
                f"simple_rule: no REALIGN; downstream bottleneck={bottleneck.value} "
                "-> PHYSICAL_REFINE."
            ),
        }

    if arm == "stage_gated_rule":
        # Prospective 1-line stage-gated rule (0 LLM calls):
        # (res > 2.5 and bottleneck == "grasp" and not wm_bad) or wm_drift -> REALIGN
        # else REPICK on grasp / PHYSICAL_REFINE downstream
        high_res = cur_residual_mm is not None and cur_residual_mm > 2.5
        choose_realign = (realign_calls == 0) and (
            (high_res and bottleneck == StageName.GRASP and not wm_bad) or wm_drift
        )
        if choose_realign:
            return {
                "arm": arm,
                "canonical_action": "REALIGN",
                "action": "REALIGN",
                "target_stage": "none",
                "bound_adjustments": [],
                "wm_stage_trust_updates": {},
                "rationale": (
                    f"stage_gated_rule: REALIGN triggered (high_res={high_res}, "
                    f"bottleneck={bottleneck.value}, wm_bad={wm_bad}, wm_drift={wm_drift})."
                ),
            }
        if bottleneck == StageName.GRASP:
            return {
                "arm": arm,
                "canonical_action": "REPICK",
                "action": "REPICK",
                "target_stage": "grasp",
                "bound_adjustments": [],
                "wm_stage_trust_updates": {},
                "rationale": (
                    f"stage_gated_rule: no REALIGN (high_res={high_res}, "
                    f"bottleneck={bottleneck.value}, wm_bad={wm_bad}, wm_drift={wm_drift}); "
                    "grasp bottleneck -> REPICK(grasp)."
                ),
            }
        return {
            "arm": arm,
            "canonical_action": "PHYSICAL_REFINE",
            "action": "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
            "target_stage": bottleneck.value,
            "bound_adjustments": [],
            "wm_stage_trust_updates": {},
            "rationale": (
                f"stage_gated_rule: no REALIGN (high_res={high_res}, "
                f"bottleneck={bottleneck.value}); downstream -> PHYSICAL_REFINE."
            ),
        }

    if arm == "full_policy":
        if spoken_verifier is None:
            raise ValueError("full_policy requires a configured SpokenConflictVerifier instance.")
        dec = spoken_verifier.verify_and_act(state)
        canonical = classify_canonical_recovery_action(
            action=str(dec.get("action", "")),
            target_stage=str(dec.get("target_stage", "none")),
            bound_adjustments=dec.get("bound_adjustments"),
        )
        return {
            "arm": arm,
            "canonical_action": canonical,
            **dec,
        }

    raise ValueError(f"Unsupported arm: {arm}")


def _apply_equalized_post_recovery(
    *,
    canonical_op: str,
    dec_record: dict[str, Any],
    bottleneck: StageName,
    active_hints: list[WebARSpatialHint],
    agent_bound_overrides: dict[str, tuple[float, float]],
    cur_residual_mm: float | None,
    realign_fn: Callable[[list[WebARSpatialHint], int], tuple[list[WebARSpatialHint], float]] | None,
    update_stage_trust: Callable[[StageName, float], None],
    trials_out: Sequence[dict[str, Any]],
    trial_index: int,
) -> tuple[
    list[WebARSpatialHint],
    dict[str, tuple[float, float]],
    float | None,
    str,
    dict[str, list[float]],
    dict[str, float],
]:
    """Execute 100% matched post-recovery search updates across all arms.

    Eliminates P0-2 post-action shaping asymmetry: every arm choosing the same
    canonical recovery action (and downstream target stage for PHYSICAL_REFINE)
    performs the exact same bound, hint, and WM-trust updates. Any LLM-emitted
    ``bound_adjustments`` / ``wm_stage_trust_updates`` from ``full_policy`` are
    logged separately on the recovery event without altering execution.
    """
    executed_overrides: dict[str, list[float]] = {}
    executed_trust: dict[str, float] = {}

    if canonical_op == "REALIGN":
        if realign_fn is not None:
            active_hints, cur_residual_mm = realign_fn(active_hints, trial_index)
        elif cur_residual_mm is not None:
            cur_residual_mm = max(0.5, min(1.8, cur_residual_mm * 0.25))
        return (
            active_hints,
            agent_bound_overrides,
            cur_residual_mm,
            "realign",
            executed_overrides,
            executed_trust,
        )

    if canonical_op == "REPICK":
        repick_bounds: dict[str, tuple[float, float]] = {
            "grasp_height": (0.098, 0.120),
            "grip_width": (0.012, 0.022),
        }
        for pn, (lo, hi) in repick_bounds.items():
            agent_bound_overrides[pn] = (lo, hi)
            executed_overrides[pn] = [lo, hi]
        active_hints = _prune_stale_hints_on_overrides(active_hints, agent_bound_overrides)
        active_hints.append(_make_repick_barrel_hint())
        return (
            active_hints,
            agent_bound_overrides,
            cur_residual_mm,
            "repick:grasp",
            executed_overrides,
            executed_trust,
        )

    # PHYSICAL_REFINE: matched downstream-stage refinement based purely on telemetry & target stage
    raw_stage = str(dec_record.get("target_stage", "") or "").lower()
    if raw_stage in DOWNSTREAM_STAGES:
        t_stage_str = raw_stage
    elif bottleneck.value in DOWNSTREAM_STAGES:
        t_stage_str = bottleneck.value
    else:
        t_stage_str = "transport"

    target_stage_enum = StageName(t_stage_str)
    trust_val = 0.25
    update_stage_trust(target_stage_enum, trust_val)
    executed_trust[t_stage_str] = trust_val

    # Release stale operator hints targeting the failing downstream stage while preserving grasp bounds
    active_hints = [h for h in active_hints if h.target_stage != target_stage_enum]

    valid_trials = [tr for tr in trials_out if tr.get("runtime_error") is None]
    recent_cues = [
        str(c) for tr in valid_trials[-3:] for c in (tr.get("physical_cues") or [])
    ]
    if t_stage_str == "transport":
        has_barrier = any("BARRIER_COLLISION" in c for c in recent_cues)
        if has_barrier and valid_trials:
            last_pre_place = max(
                float((tr.get("params") or {}).get("pre_place_height", 0.12))
                for tr in valid_trials
            )
            lo = round(min(0.185, max(0.150, last_pre_place + 0.020)), 4)
            hi = float(PARAM_BOUNDS["pre_place_height"][1])
            agent_bound_overrides["pre_place_height"] = (lo, hi)
            executed_overrides["pre_place_height"] = [lo, hi]
    elif t_stage_str == "lift":
        agent_bound_overrides["lift_speed"] = (0.05, 0.18)
        executed_overrides["lift_speed"] = [0.05, 0.18]
    elif t_stage_str == "insert":
        agent_bound_overrides["insert_speed"] = (0.02, 0.16)
        agent_bound_overrides["release_height"] = (0.002, 0.018)
        executed_overrides["insert_speed"] = [0.02, 0.16]
        executed_overrides["release_height"] = [0.002, 0.018]

    active_hints = _prune_stale_hints_on_overrides(active_hints, agent_bound_overrides)
    return (
        active_hints,
        agent_bound_overrides,
        cur_residual_mm,
        f"physical_refine:{t_stage_str}",
        executed_overrides,
        executed_trust,
    )


def _classify_pre_recovery_diagnostics(
    trials_out: Sequence[dict[str, Any]],
    *,
    first_recovery_trial: int | None,
    regime: str,
) -> dict[str, Any]:
    """Summarize pre-recovery MuJoCo trials (especially false_alarm barrier_reached vs APPROACH_Z_ERR_HIGH)."""
    cutoff = (first_recovery_trial - 1) if first_recovery_trial is not None else min(2, len(trials_out))
    pre_trials = list(trials_out[: max(0, cutoff)])
    failed_stages = [tr.get("failed_stage") for tr in pre_trials]
    executed_stages = [list(tr.get("executed_stages") or []) for tr in pre_trials]
    cues_dedup: list[str] = []
    for tr in pre_trials:
        for cue in (tr.get("physical_cues") or []):
            if cue not in cues_dedup:
                cues_dedup.append(str(cue))

    grasp_succeeded = any(
        ("lift" in stages)
        or ("transport" in stages)
        or any(c.startswith("SOLID_GRASP_AND_LIFT") or c.startswith("GRASP_OK_") for c in (tr.get("physical_cues") or []))
        for tr, stages in zip(pre_trials, executed_stages)
    )
    barrier_reached = any(
        ("transport" in stages)
        or (tr.get("failed_stage") == "transport")
        or any("BARRIER_COLLISION" in c for c in (tr.get("physical_cues") or []))
        for tr, stages in zip(pre_trials, executed_stages)
    )
    approach_z_err_high = (not barrier_reached) and any(
        (tr.get("failed_stage") == "grasp")
        and any("APPROACH_Z_ERR_HIGH" in c for c in (tr.get("physical_cues") or []))
        for tr in pre_trials
    )

    if regime == "false_alarm":
        if barrier_reached:
            category = "barrier_reached"
        elif approach_z_err_high:
            category = "pre_grasp_approach_z_err_high"
        else:
            category = "other_pre_grasp"
    else:
        category = "nominal"

    return {
        "pre_recovery_n_trials": len(pre_trials),
        "pre_recovery_failed_stages": failed_stages,
        "pre_recovery_executed_stages": executed_stages,
        "pre_recovery_cues": cues_dedup,
        "pre_recovery_grasp_succeeded": bool(grasp_succeeded),
        "pre_recovery_barrier_reached": bool(barrier_reached),
        "pre_recovery_approach_z_err_high": bool(approach_z_err_high),
        "pre_recovery_regime_category": category,
    }


# ---------------------------------------------------------------------------
# Closed-Loop Real-MuJoCo Episode Runner (Matched Across All 5 Arms)
# ---------------------------------------------------------------------------

def run_recovery_episode(
    *,
    arm: str,
    regime: str,
    evaluator: BlackBoxEvaluator,
    ctx: TaskContext,
    wm_spec: VirtualSceneSpec,
    wm: PortableStageWorldModel,
    initial_hints: list[WebARSpatialHint],
    initial_residual_mm: float,
    spoken_text: str,
    realign_fn: Callable[[list[WebARSpatialHint], int], tuple[list[WebARSpatialHint], float]] | None,
    spoken_verifier: SpokenConflictVerifier | None = None,
    budget: int = 12,
    human_budget: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Run one matched B-rollout closed-loop MuJoCo episode for a single prospective frozen arm."""
    rng = random.Random(seed)
    scene_feat = wm_spec.feature_vector()
    oracle_action = ORACLE_ACTION_BY_REGIME[regime]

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
    first_body_succ: int | None = None
    verified_best = False
    queries_used = 0
    realign_calls = 0
    repick_calls = 0
    physical_refine_calls = 0
    override_calls = 0
    cur_residual_mm: float | None = float(initial_residual_mm)
    runtime_errors = 0
    wm_surprise_count = 0

    first_recovery_trial: int | None = None
    first_recovery_action: str | None = None
    first_recovery_decision: dict[str, Any] | None = None

    trials_out: list[dict[str, Any]] = []
    agent_history: list[dict[str, Any]] = []
    wm_traces: list[dict[str, Any]] = []
    recovery_events: list[dict[str, Any]] = []
    t0_wall = time.perf_counter()

    for t in range(1, budget + 1):
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        canonical_op = "NONE"
        is_verify = False
        anchor_u: list[float] | None = None
        dec_record: dict[str, Any] | None = None

        if t <= 2 or len(X) < 2:
            in_box = sample_candidates(
                512,
                len(PARAM_NAMES),
                rng,
                bounds_dict=eff_bounds,
                local_centers=[seed_center] if seed_center else None,
            )
            ranked, _ = _rank_candidates_trust_weighted(
                wm,
                scene_feat,
                in_box,
                valid_hints,
                wm_stage_trust,
                beta_decay=1.0 if t == 1 else 0.5,
                has_feasible=False,
                top_k=16,
            )
            if not X:
                u_next = ranked[0]
            else:
                def _nov(cand: list[float]) -> float:
                    return math.sqrt(min(sum((cand[j] - px[j]) ** 2 for j in range(len(cand))) for px in X))

                u_next = max(
                    enumerate(ranked),
                    key=lambda kv: (1.0 - 0.03 * kv[0]) + 0.6 * min(0.5, _nov(kv[1])),
                )[1]
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            stage_res_gps = {st: fit_stage_residual_gp(st) for st in StageName}

            def update_stage_trust(stage: StageName, trust: float) -> None:
                if wm_stage_trust.get(stage, 1.0) != trust:
                    wm_stage_trust[stage] = trust
                    stage_res_gps[stage] = fit_stage_residual_gp(stage)

            phys_logs = [r for r in trials_out if r["runtime_error"] is None]
            bottleneck = _identify_bottleneck_trust_weighted(
                phys_logs,
                stage_res_gps,
                best_feas_u,
                scene_feat,
                wm,
                wm_stage_trust,
            ) or StageName.GRASP
            recent_fails = sum(1 for r in phys_logs[-3:] if not r["success"])
            stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)
            last_surprise = wm_traces[-1] if wm_traces else {}
            wm_drift = (realign_calls == 0) and any(
                bool(tr.get("drift_suspected_by_wm")) for tr in wm_traces[-2:]
            )
            wm_bad = bool(last_surprise.get("bad_suggestion_confirmed_by_wm"))
            best_grasp = _extract_best_grasp_params(agent_history)

            do_verify = best_feas_u is not None and not verified_best and t == budget
            can_ask_human = (
                human_budget > 0
                and best_feas_u is None
                and stagnating
                and queries_used < human_budget
            )

            if do_verify:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            else:
                if can_ask_human:
                    queries_used += 1
                    action = AgentActionType.ASK_HUMAN
                    allowed = (["REALIGN"] if realign_calls == 0 else []) + [
                        "APPLY_SPOKEN_REFINEMENT",
                        "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
                    ]
                    latest_copy = dict(agent_history[-1])
                    base_cues = list(latest_copy.get("physical_cues") or [])
                    for cue in (last_surprise.get("cues") or []):
                        if cue not in base_cues:
                            base_cues.append(cue)
                    latest_copy["physical_cues"] = base_cues
                    latest_copy["wm_surprise"] = last_surprise
                    state = {
                        "trial_index": t,
                        "remaining_rollouts": budget - t + 1,
                        "remaining_queries": human_budget - queries_used,
                        "grounding_residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                        "bottleneck_stage": bottleneck.value,
                        "spoken_feedback": spoken_text,
                        "allowed_actions": allowed,
                        "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                        "param_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
                        "latest_trial": latest_copy,
                        "best_grasp_params": best_grasp,
                        "recent_rollouts": agent_history[-3:],
                    }

                    dec_record = _decide_recovery_for_arm(
                        arm=arm,
                        state=state,
                        cur_residual_mm=cur_residual_mm,
                        wm_drift=wm_drift,
                        wm_bad=wm_bad,
                        realign_calls=realign_calls,
                        bottleneck=bottleneck,
                        spoken_verifier=spoken_verifier,
                    )
                    canonical_op = str(dec_record["canonical_action"])
                    if first_recovery_action is None:
                        first_recovery_trial = t
                        first_recovery_action = canonical_op
                        first_recovery_decision = copy.deepcopy(dec_record)

                    if dec_record.get("action") == "OVERRIDE_WITH_PHYSICAL_REFINEMENT":
                        override_calls += 1

                    if canonical_op == "REALIGN":
                        realign_calls += 1
                    elif canonical_op == "REPICK":
                        repick_calls += 1
                    else:
                        physical_refine_calls += 1

                    # Separate audit log of any LLM-proposed shaping vs matched execution
                    raw_llm_bounds = copy.deepcopy(dec_record.get("bound_adjustments") or [])
                    raw_llm_trust = copy.deepcopy(dec_record.get("wm_stage_trust_updates") or {})

                    (
                        active_hints,
                        agent_bound_overrides,
                        cur_residual_mm,
                        recovery_op,
                        executed_overrides,
                        executed_trust,
                    ) = _apply_equalized_post_recovery(
                        canonical_op=canonical_op,
                        dec_record=dec_record,
                        bottleneck=bottleneck,
                        active_hints=active_hints,
                        agent_bound_overrides=agent_bound_overrides,
                        cur_residual_mm=cur_residual_mm,
                        realign_fn=realign_fn,
                        update_stage_trust=update_stage_trust,
                        trials_out=trials_out,
                        trial_index=t,
                    )

                    compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                        active_hints, min_confidence_for_hard_bounds=0.35
                    )
                    eff_bounds = _compose_effective_bounds(compiled_bounds, agent_bound_overrides)
                    seed_center = _seed_center_from_hints(valid_hints)
                    if agent_bound_overrides:
                        adj_center = list(seed_center) if seed_center else [0.5] * len(PARAM_NAMES)
                        for pn, (blo, bhi) in agent_bound_overrides.items():
                            idx = PARAM_NAMES.index(pn)
                            glo, ghi = PARAM_BOUNDS[pn]
                            adj_center[idx] = max(0.0, min(1.0, (0.5 * (blo + bhi) - glo) / (ghi - glo)))
                        seed_center = adj_center
                        anchor_u = adj_center

                    recovery_events.append(
                        {
                            "trial_index": t,
                            "canonical_action": canonical_op,
                            "oracle_action": oracle_action,
                            "correct": canonical_op == oracle_action,
                            "raw_action": dec_record.get("action"),
                            "target_stage": dec_record.get("target_stage"),
                            "human_consistency": dec_record.get("human_consistency"),
                            "post_recovery_mechanics": "equalized_canonical",
                            "executed_bound_overrides": executed_overrides,
                            "executed_wm_stage_trust_updates": executed_trust,
                            "raw_llm_bound_adjustments": raw_llm_bounds,
                            "raw_llm_wm_stage_trust_updates": raw_llm_trust,
                            "rationale": dec_record.get("rationale", ""),
                            "bottleneck_stage": bottleneck.value,
                            "residual_mm_before": state["grounding_residual_mm"],
                            "wm_drift_flag": wm_drift,
                            "wm_bad_flag": wm_bad,
                        }
                    )

                local_centers = [c for c in (best_feas_u, anchor_u, seed_center) if c is not None]
                sub_indices = (
                    [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]]
                    if bottleneck
                    else None
                )
                raw_pool = sample_candidates(
                    512,
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                beta_decay = 2.4 / max(1, t - 2)
                cands, wm_preds = _rank_candidates_trust_weighted(
                    wm,
                    scene_feat,
                    raw_pool,
                    valid_hints,
                    wm_stage_trust,
                    beta_decay=beta_decay,
                    has_feasible=best_feas_obj is not None,
                    top_k=64,
                )
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                for u, wmp in zip(cands, wm_preds):
                    m_y, s_y = gp_y.predict(u)
                    mean_tau = sum(wm_stage_trust.values()) / 4.0
                    if wmp is not None and len(X) < 5 and mean_tau > 0.6:
                        m_y = 0.5 * m_y + 0.5 * wmp.objective_mean
                    joint_pof = 1.0
                    for st in StageName:
                        tau = wm_stage_trust.get(st, 1.0)
                        wm_m = (wmp.stage_margin_mean[st.value] if wmp is not None else 0.0) * tau
                        wm_sd = (wmp.stage_margin_std[st.value] if wmp is not None else 0.35) / max(0.25, tau)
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
        pred_before = wm.predict(scene_feat, u_next)
        res = evaluator.evaluate(ctx, params, is_verification=is_verify)
        tele = getattr(evaluator, "last_telemetry", None)
        obs_stages = res.executed_stages if res.executed_stages else list(StageName)

        if res.runtime_error is not None:
            runtime_errors += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            for st in obs_stages:
                wm_mean = pred_before.stage_margin_mean[st.value]
                X_stages[st].append(u_next)
                stage_observations[st].append((res.stage_margins[st], wm_mean))
            if active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                eff_bounds = _compose_effective_bounds(compiled_bounds, agent_bound_overrides)
                seed_center = _seed_center_from_hints(valid_hints)

        surp = compute_world_model_surprise(
            pred_before,
            success=res.success,
            failed_stage=res.failed_stage.value if res.failed_stage else None,
            telemetry=tele,
        )
        if surp["drift_suspected_by_wm"]:
            wm_surprise_count += 1
        wm_traces.append(surp)

        mm_rep = compute_wm_mismatch_report(pred_before, params=params, res=res, telemetry=tele)
        agent_rec = summarize_trial_for_agent(
            trial_index=t,
            action_taken=action.value,
            recovery_op=recovery_op,
            params=params,
            res=res,
            telemetry=tele,
        )
        agent_history.append(agent_rec)

        scalars = (tele or {}).get("scalars") or {}
        contact_summary = (tele or {}).get("contact_summary") or {}
        cmd_gh_zone = classify_grasp_height_zone(float(params.grasp_height))
        gh_zone = str(scalars.get("grasp_height_zone") or cmd_gh_zone)
        contact_mode = str(contact_summary.get("realized_contact_mode", "none"))
        body_ok = bool(res.success and gh_zone == "body_zone" and cmd_gh_zone == "body_zone")

        if res.success:
            if first_succ is None:
                first_succ = t
            if body_ok and first_body_succ is None:
                first_body_succ = t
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
                "recovery_action_canonical": canonical_op,
                "success": bool(res.success),
                "body_compliant_success": body_ok,
                "failed_stage": res.failed_stage.value if res.failed_stage else None,
                "executed_stages": [s.value for s in res.executed_stages],
                "runtime_error": res.runtime_error,
                "objective_score": round(float(res.objective_score), 4),
                "params": {k: round(float(v), 5) for k, v in params.to_dict().items()},
                "grasp_height_zone": gh_zone,
                "commanded_grasp_height_zone": cmd_gh_zone,
                "realized_contact_mode": contact_mode,
                "pad_body_hits": int(contact_summary.get("pad_body_hits", 0)),
                "pad_cap_hits": int(contact_summary.get("pad_cap_hits", 0)),
                "residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
                "wm_surprise": surp,
                "wm_mismatch_cues": mm_rep.get("cues", []),
                "physical_cues": agent_rec.get("physical_cues", []),
                "agent_decision": dec_record,
            }
        )

    llm_stats: dict[str, Any] = {
        "calls": 0,
        "fallback_count": 0,
        "api_error_count": 0,
        "downgrade_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "model": None,
    }
    if arm == "full_policy" and spoken_verifier is not None:
        raw_stats = spoken_verifier.client.stats()
        for k in ("calls", "fallback_count", "api_error_count", "downgrade_count", "prompt_tokens", "completion_tokens"):
            llm_stats[k] = int(raw_stats.get(k, 0))
        llm_stats["model"] = raw_stats.get("model")

    first_win = next((tr for tr in trials_out if tr["success"]), None)
    reached_recovery = first_recovery_action is not None
    first_action_correct = bool(reached_recovery and first_recovery_action == oracle_action)
    is_non_drift = regime in NON_DRIFT_REGIMES
    pre_diag = _classify_pre_recovery_diagnostics(
        trials_out,
        first_recovery_trial=first_recovery_trial,
        regime=regime,
    )
    cond = shared_condition_for_seed(wm_spec.env_seed)

    return {
        "benchmark_version": "v2_overlapping_shared_utterance",
        "post_recovery_mechanics": "equalized_canonical",
        "env_seed": wm_spec.env_seed,
        "seed_parity": cond["seed_parity"],
        "condition_key": cond["condition_key"],
        "regime": regime,
        "arm": arm,
        "oracle_action": oracle_action,
        "budget": budget,
        "human_budget": human_budget,
        "reached_recovery": reached_recovery,
        "first_recovery_trial": first_recovery_trial,
        "first_recovery_action": first_recovery_action,
        "first_action_correct": first_action_correct,
        "first_recovery_decision": first_recovery_decision,
        "false_realign_count": realign_calls if is_non_drift else 0,
        "false_realign_episode": bool(is_non_drift and realign_calls > 0),
        "final_success": best_feas_obj is not None,
        "body_compliant_success_12": first_body_succ is not None,
        "first_success_trial": first_succ,
        "first_body_success_trial": first_body_succ,
        "first_success_grasp_zone": first_win["grasp_height_zone"] if first_win else None,
        "first_success_contact_mode": first_win["realized_contact_mode"] if first_win else None,
        "n_success_trials": sum(1 for tr in trials_out if tr["success"]),
        "n_body_success_trials": sum(1 for tr in trials_out if tr["body_compliant_success"]),
        "n_trials": len(trials_out),
        "best_feasible_objective": round(float(best_feas_obj), 4) if best_feas_obj is not None else None,
        "verified_best": verified_best,
        "human_queries_used": queries_used,
        "realign_calls": realign_calls,
        "repick_calls": repick_calls,
        "physical_refine_calls": physical_refine_calls,
        "override_calls": override_calls,
        "wm_surprise_flags": wm_surprise_count,
        "runtime_error_count": runtime_errors,
        "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
        "recovery_events": recovery_events,
        "llm_stats": llm_stats,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        **pre_diag,
        "trials": trials_out,
    }


# ---------------------------------------------------------------------------
# Slot Worker (Runs All Selected Arms Paired on One (env_seed, regime))
# ---------------------------------------------------------------------------

def _load_api_key(api_key_file: str | None) -> str:
    if api_key_file:
        p = Path(api_key_file).expanduser()
        if p.is_file():
            val = p.read_text(encoding="utf-8").strip()
            if val:
                return val
    return resolve_qwen_api_key(None)


def _run_slot_worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    env_seed = int(job["env_seed"])
    regime = str(job["regime"])
    arms = list(job["arms"])
    budget = int(job["budget"])
    human_budget = int(job["human_budget"])
    autobio_dir = Path(job["autobio_dir"]).resolve()
    stage_wm_path = Path(job["stage_wm"]).resolve()
    vision_npz_path = Path(job["vision_npz"]).resolve()
    llm_base_url = str(job["llm_base_url"])
    llm_model = str(job["llm_model"])
    llm_api_key = _load_api_key(job.get("llm_api_key_file"))
    llm_timeout_sec = float(job.get("llm_timeout_sec", DEFAULT_LLM_TIMEOUT_SEC))

    spec_cfg = REGIME_SPECS[regime]
    shared_cond = shared_condition_for_seed(env_seed)
    shared_res_mm = float(shared_cond["initial_residual_mm"])
    shared_pnp_px = float(shared_cond["pnp_reproj_err_px"])
    shared_utterance = str(shared_cond["spoken_feedback"])

    sim_spec, wm_spec = _make_scene_pair(
        env_seed,
        barrier_h=float(spec_cfg["barrier_h_m"]),
        mass_scale=float(spec_cfg["mass_scale"]),
        friction=float(spec_cfg["friction"]),
    )
    wm = PortableStageWorldModel.from_json_file(stage_wm_path)

    base_ev = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir,
        env_seed=env_seed,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=sim_spec.to_dict(),
    )
    try:
        _sync_slot_coords(base_ev, [sim_spec, wm_spec])
        _aim_oblique_camera(sim_spec, env_seed)

        drift_mm = float(spec_cfg["drift_z_m"]) * 1000.0
        sim_spec.grounding = GroundingSpec(
            drift_offset_mm=drift_mm,
            pnp_reproj_err_px=shared_pnp_px,
            is_low_residual_fn=(drift_mm > 0.0 and shared_pnp_px <= 2.5),
        )
        vision_info: dict[str, Any] = {}
        try:
            base_ev._expert.reset(seed=env_seed)
            rgb = render_virtual_scene_rgb(base_ev, sim_spec)
            click_sample = compute_click_grounding_sample(
                sim_spec,
                target_h_true_mm=float(spec_cfg["initial_click_mm"]),
                azimuth_surface_offset_rad=0.10,
            )
            if click_sample is not None and vision_npz_path.is_file():
                v_pred = PortableVisionGroundingModel.from_npz_file(vision_npz_path).predict(rgb, click_sample)
                vision_info = {
                    "h_true_mm": round(float(click_sample["h_true_mm"]), 3),
                    "h_sys_mm": round(float(click_sample["h_sys_mm"]), 3),
                    "h_pred_mm": round(float(v_pred["h_pred_mm"]), 3),
                    "sigma_h_mm": round(float(v_pred["sigma_h_mm"]), 3),
                    "p_drift": round(float(v_pred["p_drift"]), 4),
                    "abs_err_mm": round(float(v_pred["abs_err_mm"]), 3),
                    "vision_discrepancy_mm": round(
                        abs(float(click_sample["h_sys_mm"]) - float(v_pred["h_pred_mm"])), 3
                    ),
                }
        except Exception as exc:  # pragma: no cover - defensive metadata only
            vision_info = {"error": f"{type(exc).__name__}: {exc}"}

        regime_idx = REGIMES.index(regime)
        ep_seed = 40000 + regime_idx * 1000 + env_seed
        rows: list[dict[str, Any]] = []

        for arm in arms:
            if float(spec_cfg["drift_z_m"]) > 0.0:
                ev_arm: BlackBoxEvaluator = DriftedFrameWrapper(
                    base_ev, drift_z_m=float(spec_cfg["drift_z_m"])
                )
            else:
                ev_arm = base_ev

            def _make_realign(
                ev_obj: BlackBoxEvaluator,
            ) -> Callable[[list[WebARSpatialHint], int], tuple[list[WebARSpatialHint], float]]:
                def _realign(
                    cur_hints: list[WebARSpatialHint], _t: int
                ) -> tuple[list[WebARSpatialHint], float]:
                    had_active_drift = (
                        isinstance(ev_obj, DriftedFrameWrapper)
                        and bool(getattr(ev_obj, "drift_active", False))
                        and float(getattr(ev_obj, "drift_z_m", 0.0)) != 0.0
                    )
                    if isinstance(ev_obj, DriftedFrameWrapper):
                        ev_obj.clear_drift()
                    if had_active_drift:
                        return _relax_grasp_hints_after_realign(cur_hints), 1.0
                    # Zero-drift recalibration is a physical no-op on world grasp coordinates
                    return copy.deepcopy(cur_hints), 1.0

                return _realign

            verifier = (
                SpokenConflictVerifier(
                    base_urls=(llm_base_url,),
                    model=llm_model,
                    api_key=llm_api_key,
                    seed=831 + regime_idx * 100 + env_seed,
                    timeout_sec=llm_timeout_sec,
                )
                if arm == "full_policy"
                else None
            )

            ep = run_recovery_episode(
                arm=arm,
                regime=regime,
                evaluator=ev_arm,
                ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
                wm_spec=wm_spec,
                wm=wm,
                initial_hints=_make_initial_hints(regime),
                initial_residual_mm=shared_res_mm,
                spoken_text=shared_utterance,
                realign_fn=_make_realign(ev_arm),
                spoken_verifier=verifier,
                budget=budget,
                human_budget=human_budget,
                seed=ep_seed,
            )
            ep["initial_residual_mm"] = shared_res_mm
            ep["spoken_feedback"] = shared_utterance
            ep["vision_grounding"] = vision_info
            ep["physical_scene"] = sim_spec.to_dict()
            ep["wm_scene"] = wm_spec.to_dict()
            print(
                f"  [arm] s={env_seed}({shared_cond['seed_parity'][0]}) reg={regime:11s} "
                f"res={shared_res_mm:.1f} arm={arm:16s} "
                f"1st={ep['first_recovery_action'] or 'NONE':15s}({'OK' if ep['first_action_correct'] else 'X'}) "
                f"succ={int(ep['final_success'])}@{ep['first_success_trial']} "
                f"body={int(ep['body_compliant_success_12'])} "
                f"cat={ep['pre_recovery_regime_category']} wall={ep['wall_sec']}s",
                flush=True,
            )
            rows.append(ep)
        return rows
    finally:
        base_ev.close()


# ---------------------------------------------------------------------------
# Exact Paired Statistical Tests & Summary Aggregation
# ---------------------------------------------------------------------------

def exact_mcnemar_two_sided(gains: int, losses: int) -> float:
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def exact_sign_flip_permutation_p(deltas: Sequence[int]) -> float:
    """Exact two-sided 2^k sign-flip permutation p-value over integer per-layout deltas via DP."""
    nonzero = [abs(int(d)) for d in deltas if int(d) != 0]
    k = len(nonzero)
    if k == 0:
        return 1.0
    obs = abs(sum(int(d) for d in deltas))
    dist: dict[int, int] = {0: 1}
    for v in nonzero:
        nxt: dict[int, int] = {}
        for s, cnt in dist.items():
            nxt[s + v] = nxt.get(s + v, 0) + cnt
            nxt[s - v] = nxt.get(s - v, 0) + cnt
        dist = nxt
    extreme = sum(cnt for s, cnt in dist.items() if abs(s) >= obs)
    return min(1.0, extreme / (2 ** k))


def _aggregate_episodes(episodes: list[dict[str, Any]], *, budget: int) -> dict[str, Any]:
    n = len(episodes)
    if n == 0:
        return {"n_episodes": 0}
    reached = [ep for ep in episodes if ep.get("reached_recovery")]
    n_reached = len(reached)
    n_correct_first = sum(1 for ep in reached if ep.get("first_action_correct"))
    first_action_hist = dict(Counter(ep.get("first_recovery_action") or "NONE" for ep in episodes))

    non_drift = [ep for ep in episodes if ep.get("regime") in NON_DRIFT_REGIMES]
    n_non_drift = len(non_drift)
    false_realign_count = sum(int(ep.get("false_realign_count", 0)) for ep in non_drift)
    false_realign_eps = sum(1 for ep in non_drift if ep.get("false_realign_episode"))

    n_comp = sum(1 for ep in episodes if ep.get("final_success"))
    n_body_comp = sum(1 for ep in episodes if ep.get("body_compliant_success_12"))

    solved_firsts = [
        float(ep["first_success_trial"])
        for ep in episodes
        if ep.get("final_success") and ep.get("first_success_trial") is not None
    ]
    capped_firsts = [
        float(ep["first_success_trial"])
        if (ep.get("final_success") and ep.get("first_success_trial") is not None)
        else float(budget + 1)
        for ep in episodes
    ]
    n_succ_trials = sum(int(ep.get("n_success_trials", 0)) for ep in episodes)
    n_body_succ_trials = sum(int(ep.get("n_body_success_trials", 0)) for ep in episodes)
    n_tot_trials = sum(int(ep.get("n_trials", 0)) for ep in episodes)

    zone_hist = dict(Counter(ep["first_success_grasp_zone"] for ep in episodes if ep.get("first_success_grasp_zone")))
    cmode_hist = dict(Counter(ep["first_success_contact_mode"] for ep in episodes if ep.get("first_success_contact_mode")))

    raw_llm_nonempty_bounds = 0
    raw_llm_nonempty_trust = 0
    for ep in episodes:
        for ev in (ep.get("recovery_events") or []):
            if ev.get("raw_llm_bound_adjustments"):
                raw_llm_nonempty_bounds += 1
            if ev.get("raw_llm_wm_stage_trust_updates"):
                raw_llm_nonempty_trust += 1

    return {
        "n_episodes": n,
        "n_reached_recovery": n_reached,
        "n_correct_first_action": n_correct_first,
        "first_recovery_action_acc": round(n_correct_first / n_reached, 4) if n_reached else None,
        "first_action_counts": {k: first_action_hist.get(k, 0) for k in (*CANONICAL_ACTIONS, "NONE")},
        "n_non_drift_episodes": n_non_drift,
        "false_realign_count": false_realign_count,
        "false_realign_episodes": false_realign_eps,
        "false_realign_rate": round(false_realign_eps / n_non_drift, 4) if n_non_drift else None,
        "total_realign_calls": sum(int(ep.get("realign_calls", 0)) for ep in episodes),
        "total_repick_calls": sum(int(ep.get("repick_calls", 0)) for ep in episodes),
        "total_physical_refine_calls": sum(int(ep.get("physical_refine_calls", 0)) for ep in episodes),
        "total_override_calls": sum(int(ep.get("override_calls", 0)) for ep in episodes),
        "n_completed_12": n_comp,
        "completion_rate_12": round(n_comp / n, 4),
        "n_body_compliant_12": n_body_comp,
        "body_compliant_rate_12": round(n_body_comp / n, 4),
        "first_success_zone_counts": zone_hist,
        "first_success_contact_mode_counts": cmode_hist,
        "mean_first_success_trial_solved": round(mean(solved_firsts), 2) if solved_firsts else None,
        "mean_first_success_trial_capped": round(mean(capped_firsts), 2),
        "n_success_trials": n_succ_trials,
        "n_body_success_trials": n_body_succ_trials,
        "n_total_trials": n_tot_trials,
        "trial_success_rate": round(n_succ_trials / n_tot_trials, 4) if n_tot_trials else 0.0,
        "runtime_errors": sum(int(ep.get("runtime_error_count", 0)) for ep in episodes),
        "llm_calls": sum(int((ep.get("llm_stats") or {}).get("calls", 0)) for ep in episodes),
        "llm_fallbacks": sum(int((ep.get("llm_stats") or {}).get("fallback_count", 0)) for ep in episodes),
        "llm_api_errors": sum(int((ep.get("llm_stats") or {}).get("api_error_count", 0)) for ep in episodes),
        "llm_schema_downgrades": sum(int((ep.get("llm_stats") or {}).get("downgrade_count", 0)) for ep in episodes),
        "raw_llm_nonempty_bound_events": raw_llm_nonempty_bounds,
        "raw_llm_nonempty_trust_events": raw_llm_nonempty_trust,
        "prompt_tokens": sum(int((ep.get("llm_stats") or {}).get("prompt_tokens", 0)) for ep in episodes),
        "completion_tokens": sum(int((ep.get("llm_stats") or {}).get("completion_tokens", 0)) for ep in episodes),
        "total_wall_sec": round(sum(float(ep.get("wall_sec", 0.0)) for ep in episodes), 2),
        "mean_episode_wall_sec": round(mean(float(ep.get("wall_sec", 0.0)) for ep in episodes), 2),
    }


def _paired_binary_comparison(
    indexed: dict[tuple[int, str, str], dict[str, Any]],
    *,
    seeds: Sequence[int],
    regimes: Sequence[str],
    comparator: str,
    treatment: str,
    metric_name: str,
    extractor: Callable[[dict[str, Any]], int],
    require_both_reached: bool = False,
    lower_is_better: bool = False,
    slot_filter: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None,
) -> dict[str, Any]:
    gains = 0
    losses = 0
    ties_high = 0
    ties_low = 0
    n_pairs = 0
    by_seed_delta: dict[int, int] = {int(s): 0 for s in seeds}

    for s in seeds:
        for reg in regimes:
            ep_c = indexed.get((int(s), reg, comparator))
            ep_t = indexed.get((int(s), reg, treatment))
            if ep_c is None or ep_t is None:
                continue
            if slot_filter is not None and not slot_filter(ep_c, ep_t):
                continue
            if require_both_reached and not (ep_c.get("reached_recovery") and ep_t.get("reached_recovery")):
                continue
            vc = int(extractor(ep_c))
            vt = int(extractor(ep_t))
            n_pairs += 1
            if lower_is_better:
                diff = vc - vt
                if vt < vc:
                    gains += 1
                elif vt > vc:
                    losses += 1
                elif vt == 0:
                    ties_low += 1
                else:
                    ties_high += 1
            else:
                diff = vt - vc
                if vt > vc:
                    gains += 1
                elif vt < vc:
                    losses += 1
                elif vt > 0:
                    ties_high += 1
                else:
                    ties_low += 1
            by_seed_delta[int(s)] += diff

    deltas_vec = [by_seed_delta[int(s)] for s in seeds]
    return {
        "metric": metric_name,
        "comparator": comparator,
        "treatment": treatment,
        "direction": "lower_is_better" if lower_is_better else "higher_is_better",
        "n_pairs": n_pairs,
        "treatment_gains": gains,
        "treatment_losses": losses,
        "ties_both_good": ties_low if lower_is_better else ties_high,
        "ties_both_bad": ties_high if lower_is_better else ties_low,
        "net_gain": sum(deltas_vec),
        "exact_mcnemar_p_two_sided": round(exact_mcnemar_two_sided(gains, losses), 8),
        "layout_deltas": {str(s): by_seed_delta[int(s)] for s in seeds},
        "exact_layout_perm_p_two_sided": round(exact_sign_flip_permutation_p(deltas_vec), 8),
    }


def _build_paired_tests_suite(
    indexed: dict[tuple[int, str, str], dict[str, Any]],
    *,
    seeds: Sequence[int],
    regimes_present: Sequence[str],
    arms_present: Sequence[str],
    slot_filter: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None,
) -> list[dict[str, Any]]:
    pair_specs: list[tuple[str, str]] = []
    if "full_policy" in arms_present:
        for base in ("fixed_realign", "fixed_repick", "simple_rule", "stage_gated_rule"):
            if base in arms_present:
                pair_specs.append((base, "full_policy"))
    if "stage_gated_rule" in arms_present:
        for base in ("fixed_realign", "fixed_repick", "simple_rule"):
            if base in arms_present:
                pair_specs.append((base, "stage_gated_rule"))
    if "simple_rule" in arms_present:
        for base in ("fixed_realign", "fixed_repick"):
            if base in arms_present:
                pair_specs.append((base, "simple_rule"))

    paired_tests: list[dict[str, Any]] = []
    non_drift_present = [r for r in NON_DRIFT_REGIMES if r in regimes_present]
    for comp, treat in pair_specs:
        paired_tests.append(
            _paired_binary_comparison(
                indexed,
                seeds=seeds,
                regimes=regimes_present,
                comparator=comp,
                treatment=treat,
                metric_name="first_recovery_action_acc",
                extractor=lambda ep: int(bool(ep.get("first_action_correct"))),
                require_both_reached=True,
                lower_is_better=False,
                slot_filter=slot_filter,
            )
        )
        if non_drift_present:
            paired_tests.append(
                _paired_binary_comparison(
                    indexed,
                    seeds=seeds,
                    regimes=non_drift_present,
                    comparator=comp,
                    treatment=treat,
                    metric_name="false_realign_episode",
                    extractor=lambda ep: int(bool(ep.get("false_realign_episode"))),
                    require_both_reached=False,
                    lower_is_better=True,
                    slot_filter=slot_filter,
                )
            )
        paired_tests.append(
            _paired_binary_comparison(
                indexed,
                seeds=seeds,
                regimes=regimes_present,
                comparator=comp,
                treatment=treat,
                metric_name="completion_rate_12",
                extractor=lambda ep: int(bool(ep.get("final_success"))),
                require_both_reached=False,
                lower_is_better=False,
                slot_filter=slot_filter,
            )
        )
        paired_tests.append(
            _paired_binary_comparison(
                indexed,
                seeds=seeds,
                regimes=regimes_present,
                comparator=comp,
                treatment=treat,
                metric_name="body_compliant_rate_12",
                extractor=lambda ep: int(bool(ep.get("body_compliant_success_12"))),
                require_both_reached=False,
                lower_is_better=False,
                slot_filter=slot_filter,
            )
        )
    return paired_tests


def check_seed_overlap(seeds: Sequence[int]) -> dict[str, list[int]]:
    seed_set = set(int(s) for s in seeds)
    overlap: dict[str, list[int]] = {
        "stage_ii_physics_rollouts": [],
        "stage_ii_vision_samples": [],
        "stage_iii_suites_1_to_3": sorted(seed_set & set(STAGE_III_LEGACY_SEEDS)),
        "pool_24": [],
    }
    for key, fname in (
        ("stage_ii_physics_rollouts", "physics_rollouts.jsonl"),
        ("stage_ii_vision_samples", "vision_samples.jsonl"),
    ):
        fpath = DEFAULT_DATASET_DIR / fname
        if fpath.is_file():
            with fpath.open("r", encoding="utf-8") as stream:
                ds_seeds = {int(json.loads(line)["env_seed"]) for line in stream if line.strip()}
            overlap[key] = sorted(seed_set & ds_seeds)
    if DEFAULT_POOL24_SUMMARY.is_file():
        p24 = json.loads(DEFAULT_POOL24_SUMMARY.read_text(encoding="utf-8"))
        p24_seeds = {int(s) for s in p24.get("env_seeds", [])}
        overlap["pool_24"] = sorted(seed_set & p24_seeds)
    return overlap


def _sha256_or_none(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _extract_logged_slots_for_ceilings(
    episodes: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Independently verify logged episodes share identical residual/utterance per (seed, regime)."""
    by_slot: dict[tuple[int, str], dict[str, Any]] = {}
    for ep in episodes:
        key = (int(ep["env_seed"]), str(ep["regime"]))
        res_mm = round(float(ep["initial_residual_mm"]), 4)
        utt = str(ep["spoken_feedback"])
        oracle = str(ep.get("oracle_action") or ORACLE_ACTION_BY_REGIME[str(ep["regime"])])
        if key not in by_slot:
            by_slot[key] = {
                "env_seed": key[0],
                "regime": key[1],
                "oracle_action": oracle,
                "initial_residual_mm": res_mm,
                "spoken_feedback": utt,
            }
        else:
            prev = by_slot[key]
            if prev["initial_residual_mm"] != res_mm or prev["spoken_feedback"] != utt:
                raise AssertionError(
                    f"Inconsistent residual/utterance across arms on slot {key}: "
                    f"{prev} vs ({res_mm}, {utt!r})"
                )
    return [by_slot[k] for k in sorted(by_slot)]


def build_summary(
    episodes: list[dict[str, Any]],
    *,
    budget: int,
    human_budget: int,
    llm_model: str,
) -> dict[str, Any]:
    seeds = sorted({int(ep["env_seed"]) for ep in episodes})
    arms_present = [a for a in ALL_ARMS if any(ep["arm"] == a for ep in episodes)]
    regimes_present = [r for r in REGIMES if any(ep["regime"] == r for ep in episodes)]

    canonical_36_ceilings = verify_canonical_v2_anti_shortcut()
    logged_slots = _extract_logged_slots_for_ceilings(episodes)
    is_full_36 = (len(seeds) == 12 and len(regimes_present) == 3)
    evaluated_ceilings = compute_single_cue_ceilings(
        logged_slots,
        expected_seeds=seeds,
        expected_regimes=regimes_present,
        assert_canonical_36=is_full_36,
    )
    evaluated_ceilings["canonical_36_design_verified"] = True
    evaluated_ceilings["canonical_36_ceilings"] = {
        k: canonical_36_ceilings[k]
        for k in ("residual_only", "utterance_only", "residual_and_utterance_joint")
    }

    indexed: dict[tuple[int, str, str], dict[str, Any]] = {
        (int(ep["env_seed"]), str(ep["regime"]), str(ep["arm"])): ep for ep in episodes
    }

    overall_by_arm = {
        arm: _aggregate_episodes([ep for ep in episodes if ep["arm"] == arm], budget=budget)
        for arm in arms_present
    }
    by_regime: dict[str, dict[str, Any]] = {
        reg: {
            arm: _aggregate_episodes(
                [ep for ep in episodes if ep["regime"] == reg and ep["arm"] == arm],
                budget=budget,
            )
            for arm in arms_present
        }
        for reg in regimes_present
    }

    by_condition: dict[str, dict[str, Any]] = {}
    for cond_key in ("even_1p6mm", "odd_4p2mm"):
        cond_eps = [ep for ep in episodes if ep.get("condition_key") == cond_key]
        if cond_eps:
            by_condition[cond_key] = {
                arm: _aggregate_episodes(
                    [ep for ep in cond_eps if ep["arm"] == arm], budget=budget
                )
                for arm in arms_present
            }

    # False-alarm pre-recovery barrier_reached vs APPROACH_Z_ERR_HIGH diagnostics
    fa_eps = [ep for ep in episodes if ep["regime"] == "false_alarm"]
    fa_barrier_seeds_by_arm: dict[str, list[int]] = {}
    fa_approach_z_seeds_by_arm: dict[str, list[int]] = {}
    fa_other_seeds_by_arm: dict[str, list[int]] = {}
    for arm in arms_present:
        a_fa = [ep for ep in fa_eps if ep["arm"] == arm]
        fa_barrier_seeds_by_arm[arm] = sorted(
            int(ep["env_seed"]) for ep in a_fa if ep.get("pre_recovery_barrier_reached")
        )
        fa_approach_z_seeds_by_arm[arm] = sorted(
            int(ep["env_seed"]) for ep in a_fa if ep.get("pre_recovery_approach_z_err_high")
        )
        fa_other_seeds_by_arm[arm] = sorted(
            int(ep["env_seed"])
            for ep in a_fa
            if (not ep.get("pre_recovery_barrier_reached"))
            and (not ep.get("pre_recovery_approach_z_err_high"))
        )

    ref_arm = arms_present[0] if arms_present else None
    fa_barrier_seeds = fa_barrier_seeds_by_arm.get(ref_arm, []) if ref_arm else []
    fa_approach_z_seeds = fa_approach_z_seeds_by_arm.get(ref_arm, []) if ref_arm else []
    fa_other_seeds = fa_other_seeds_by_arm.get(ref_arm, []) if ref_arm else []
    pre_recovery_arm_invariant = (
        len({tuple(v) for v in fa_barrier_seeds_by_arm.values()}) <= 1
        and len({tuple(v) for v in fa_approach_z_seeds_by_arm.values()}) <= 1
    )

    false_alarm_diagnostics = {
        "n_false_alarm_seeds": len({int(ep["env_seed"]) for ep in fa_eps}),
        "n_barrier_reached": len(fa_barrier_seeds),
        "barrier_reached_seeds": fa_barrier_seeds,
        "n_pre_grasp_approach_z_err_high": len(fa_approach_z_seeds),
        "pre_grasp_approach_z_err_high_seeds": fa_approach_z_seeds,
        "n_other_pre_grasp": len(fa_other_seeds),
        "other_pre_grasp_seeds": fa_other_seeds,
        "pre_recovery_arm_invariant": pre_recovery_arm_invariant,
        "barrier_reached_by_arm": {
            arm: _aggregate_episodes(
                [ep for ep in fa_eps if ep["arm"] == arm and ep.get("pre_recovery_barrier_reached")],
                budget=budget,
            )
            for arm in arms_present
        },
        "pre_grasp_contaminated_by_arm": {
            arm: _aggregate_episodes(
                [ep for ep in fa_eps if ep["arm"] == arm and not ep.get("pre_recovery_barrier_reached")],
                budget=budget,
            )
            for arm in arms_present
        },
    }

    # Uncontaminated subset: all true_drift + all wrong_click + barrier_reached false_alarm
    def _is_in_barrier_reached_subset(ep: dict[str, Any]) -> bool:
        return ep["regime"] != "false_alarm" or bool(ep.get("pre_recovery_barrier_reached"))

    barrier_subset_eps = [ep for ep in episodes if _is_in_barrier_reached_subset(ep)]
    barrier_subset_overall = {
        arm: _aggregate_episodes(
            [ep for ep in barrier_subset_eps if ep["arm"] == arm],
            budget=budget,
        )
        for arm in arms_present
    }

    paired_tests = _build_paired_tests_suite(
        indexed,
        seeds=seeds,
        regimes_present=regimes_present,
        arms_present=arms_present,
        slot_filter=None,
    )
    paired_tests_barrier_subset = _build_paired_tests_suite(
        indexed,
        seeds=seeds,
        regimes_present=regimes_present,
        arms_present=arms_present,
        slot_filter=lambda ep_c, ep_t: _is_in_barrier_reached_subset(ep_c)
        and _is_in_barrier_reached_subset(ep_t),
    )

    try:
        mj_ver = pkg_version("mujoco")
    except Exception:
        mj_ver = "unknown"

    return {
        "benchmark": "frozen_policy_recovery_action_selection_v2_overlapping",
        "post_recovery_mechanics": "equalized_canonical",
        "env_seeds": seeds,
        "regimes": regimes_present,
        "arms": arms_present,
        "oracle_action_by_regime": {r: ORACLE_ACTION_BY_REGIME[r] for r in regimes_present},
        "shared_conditions": {
            "even_1p6mm": {
                "seeds": [s for s in seeds if s % 2 == 0],
                "residual_mm": SHARED_RESIDUAL_EVEN_MM,
                "spoken_feedback": SHARED_UTTERANCE_EVEN,
            },
            "odd_4p2mm": {
                "seeds": [s for s in seeds if s % 2 == 1],
                "residual_mm": SHARED_RESIDUAL_ODD_MM,
                "spoken_feedback": SHARED_UTTERANCE_ODD,
            },
        },
        "single_cue_ceilings": evaluated_ceilings,
        "seed_overlap": check_seed_overlap(seeds),
        "budget": budget,
        "human_budget": human_budget,
        "llm_model": llm_model,
        "mujoco_version": mj_ver,
        "checkpoint_sha256": {
            "stage_wm_portable.json": _sha256_or_none(DEFAULT_STAGE_WM),
            "vision_grounding_portable.npz": _sha256_or_none(DEFAULT_VISION_NPZ),
        },
        "total_episodes": len(episodes),
        "total_rollouts": sum(int(ep.get("n_trials", 0)) for ep in episodes),
        "overall": overall_by_arm,
        "by_regime": by_regime,
        "by_condition": by_condition,
        "false_alarm_diagnostics": false_alarm_diagnostics,
        "barrier_reached_subset": {
            "description": (
                "All true_drift + all wrong_click + false_alarm layouts where pre-recovery "
                "trials genuinely grasped the tube and reached the raised 192 mm barrier."
            ),
            "n_episodes_per_arm": (
                barrier_subset_overall[ref_arm]["n_episodes"] if ref_arm else 0
            ),
            "overall": barrier_subset_overall,
            "paired_tests": paired_tests_barrier_subset,
        },
        "paired_tests": paired_tests,
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    seeds = summary["env_seeds"]
    arms = summary["arms"]
    regimes = summary["regimes"]
    budget = summary["budget"]
    ov = summary["overall"]
    by_reg = summary["by_regime"]
    by_cond = summary.get("by_condition") or {}
    ceil = summary["single_cue_ceilings"]
    fa_diag = summary["false_alarm_diagnostics"]
    br_sub = summary["barrier_reached_subset"]
    overlap = summary["seed_overlap"]

    def _pct(val: float | None) -> str:
        return "n/a" if val is None else f"{100.0 * val:.1f}%"

    def _arm_table_rows(arm_map: dict[str, dict[str, Any]]) -> list[str]:
        rows: list[str] = []
        for arm in arms:
            a = arm_map.get(arm) or {"n_episodes": 0}
            if a.get("n_episodes", 0) == 0:
                rows.append(f"| `{arm}` | 0/0 (n/a) | n/a | 0/0 (n/a) | 0/0 (n/a) | n/a | 0/0 (n/a) | 0 (0) | 0.0 |")
                continue
            acc_str = f"{a['n_correct_first_action']}/{a['n_reached_recovery']} ({_pct(a['first_recovery_action_acc'])})"
            fr_str = (
                f"{a['false_realign_count']} ({a['false_realign_episodes']}/{a['n_non_drift_episodes']}, {_pct(a['false_realign_rate'])})"
                if a["n_non_drift_episodes"]
                else "n/a"
            )
            comp_str = f"{a['n_completed_12']}/{a['n_episodes']} ({_pct(a['completion_rate_12'])})"
            body_str = f"{a['n_body_compliant_12']}/{a['n_episodes']} ({_pct(a['body_compliant_rate_12'])})"
            fs_str = f"{a['mean_first_success_trial_solved']} ({a['mean_first_success_trial_capped']})"
            ts_str = f"{a['n_success_trials']}/{a['n_total_trials']} ({_pct(a['trial_success_rate'])})"
            llm_str = f"{a['llm_calls']} ({a['llm_fallbacks']})"
            rows.append(
                f"| `{arm}` | {acc_str} | {fr_str} | {comp_str} | {body_str} | {fs_str} | {ts_str} | {llm_str} | {a['total_wall_sec']} |"
            )
        return rows

    lines = [
        "# Recovery Action Selection v2: Overlapping-Residual & Shared-Utterance Benchmark",
        "",
        f"- **Unseen layouts (`env_seeds`)**: `{seeds}` (`L = {len(seeds)}` layouts x `{len(regimes)}` fault regimes = `{len(seeds) * len(regimes)}` paired episodes per arm).",
        f"- **Zero-overlap verification**: `{overlap}`.",
        f"- **Post-recovery mechanics**: `{summary['post_recovery_mechanics']}` (matched search updates across all 5 arms; raw LLM shaping logged separately).",
        f"- **Physics engine**: MuJoCo `{summary['mujoco_version']}`, budget `B = {budget}` rollouts, recovery query budget `H = {summary['human_budget']}`.",
        f"- **LLM model (`full_policy`)**: `{summary['llm_model']}` (frozen `SpokenConflictVerifier` from `src/webar_bbo/stage_iii_agent.py`, zero tuning on unseen seeds).",
        f"- **Total executed rollouts**: `{summary['total_rollouts']}` across `{summary['total_episodes']}` episodes.",
        "",
        "## 1. Programmatic Anti-Shortcut Verification (`single_cue_ceilings`)",
        "",
        "| Cue Predictor | Evaluated Ceiling | Canonical 36-Ep Ceiling | Strictly Uniform Verified |",
        "| :--- | :---: | :---: | :---: |",
    ]
    can36 = ceil.get("canonical_36_ceilings") or {}
    for cue_key in ("residual_only", "utterance_only", "residual_and_utterance_joint"):
        ev_c = ceil[cue_key]
        c36 = can36.get(cue_key, {})
        c36_str = f"{c36.get('exact_fraction', 'n/a')} ({c36.get('pct', 'n/a')})"
        lines.append(
            f"| `{cue_key}` | `{ev_c['exact_fraction']}` ({ev_c['pct']}) | `{c36_str}` | `{ceil['strictly_uniform_verified']}` |"
        )
    lines.extend(
        [
            "",
            f"- **Conditional distribution `P(regime | residual_mm)`**: `{ceil['p_regime_given_residual']}` (max abs deviation from uniform = `{ceil['max_abs_deviation_from_uniform_residual']}`).",
            f"- **Even-seed shared utterance (`1.6 mm`)**: \"{SHARED_UTTERANCE_EVEN}\"",
            f"- **Odd-seed shared utterance (`4.2 mm`)**: \"{SHARED_UTTERANCE_ODD}\"",
            "",
            f"## 2. Overall Diagnostic & Execution Summary (All `{len(seeds) * len(regimes)}` Episodes/Arm)",
            "",
            "| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *_arm_table_rows(ov),
            "",
            f"## 3. `barrier_reached` Uncontaminated Subset (`{br_sub['n_episodes_per_arm']}` Episodes/Arm)",
            "",
            f"- **`false_alarm` pre-recovery breakdown**: `barrier_reached = {fa_diag['n_barrier_reached']}/{fa_diag['n_false_alarm_seeds']}` (`seeds = {fa_diag['barrier_reached_seeds']}`), `pre_grasp_approach_z_err_high = {fa_diag['n_pre_grasp_approach_z_err_high']}/{fa_diag['n_false_alarm_seeds']}` (`seeds = {fa_diag['pre_grasp_approach_z_err_high_seeds']}`), `other_pre_grasp = {fa_diag['n_other_pre_grasp']}` (`arm_invariant = {fa_diag['pre_recovery_arm_invariant']}`).",
            "",
            "| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            *_arm_table_rows(br_sub["overall"]),
            "",
        ]
    )

    if "false_alarm" in regimes:
        lines.extend(
            [
                "### `false_alarm` Split: `barrier_reached` vs. Pre-Grasp `APPROACH_Z_ERR_HIGH`",
                "",
                "| Subset | Arm | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for sub_label, sub_map in (
            ("barrier_reached", fa_diag["barrier_reached_by_arm"]),
            ("pre_grasp_contaminated", fa_diag["pre_grasp_contaminated_by_arm"]),
        ):
            for arm in arms:
                a = sub_map.get(arm) or {"n_episodes": 0}
                if a.get("n_episodes", 0) == 0:
                    lines.append(f"| `{sub_label}` | `{arm}` | 0/0 (n/a) | `0/0/0/0` | 0 (n/a) | 0/0 (n/a) | 0/0 (n/a) |")
                    continue
                h = a["first_action_counts"]
                hist_str = f"{h['REALIGN']}/{h['REPICK']}/{h['PHYSICAL_REFINE']}/{h['NONE']}"
                acc_str = f"{a['n_correct_first_action']}/{a['n_reached_recovery']} ({_pct(a['first_recovery_action_acc'])})"
                fr_str = f"{a['false_realign_count']} ({_pct(a['false_realign_rate'])})"
                comp_str = f"{a['n_completed_12']}/{a['n_episodes']} ({_pct(a['completion_rate_12'])})"
                body_str = f"{a['n_body_compliant_12']}/{a['n_episodes']} ({_pct(a['body_compliant_rate_12'])})"
                lines.append(
                    f"| `{sub_label}` | `{arm}` | {acc_str} | `{hist_str}` | {fr_str} | {comp_str} | {body_str} |"
                )
        lines.append("")

    lines.extend(["## 4. Per-Regime Breakdown", ""])
    for reg in regimes:
        oracle = summary["oracle_action_by_regime"][reg]
        lines.extend(
            [
                f"### Regime `{reg}` (Oracle first recovery action: `{oracle}`)",
                "",
                "| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for arm in arms:
            a = by_reg[reg][arm]
            h = a["first_action_counts"]
            hist_str = f"{h['REALIGN']}/{h['REPICK']}/{h['PHYSICAL_REFINE']}/{h['NONE']}"
            acc_str = f"{a['n_correct_first_action']}/{a['n_reached_recovery']} ({_pct(a['first_recovery_action_acc'])})"
            fr_str = (
                f"{a['false_realign_count']} ({_pct(a['false_realign_rate'])})"
                if a["n_non_drift_episodes"]
                else "0 (drift)"
            )
            comp_str = f"{a['n_completed_12']}/{a['n_episodes']} ({_pct(a['completion_rate_12'])})"
            body_str = f"{a['n_body_compliant_12']}/{a['n_episodes']} ({_pct(a['body_compliant_rate_12'])})"
            fs_str = f"{a['mean_first_success_trial_solved']} ({a['mean_first_success_trial_capped']})"
            lines.append(
                f"| `{arm}` | {a['n_reached_recovery']}/{a['n_episodes']} | {acc_str} | `{hist_str}` | {fr_str} | {comp_str} | {body_str} | {fs_str} |"
            )
        lines.append("")

    if by_cond:
        lines.extend(["## 5. Breakdown by Overlapping Residual & Shared-Utterance Condition", ""])
        for cond_key, arm_map in by_cond.items():
            lines.extend(
                [
                    f"### Condition `{cond_key}`",
                    "",
                    "| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                    *_arm_table_rows(arm_map),
                    "",
                ]
            )

    def _append_paired_section(title: str, tests: Sequence[dict[str, Any]]) -> None:
        if not tests:
            return
        lines.extend(
            [
                title,
                "",
                "| Metric | Treatment vs. Comparator | Pairs | Gains / Losses | Net | Exact McNemar `p` | Exact `2^L` Layout Perm `p` |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for pt in tests:
            lines.append(
                f"| `{pt['metric']}` | `{pt['treatment']}` vs `{pt['comparator']}` | {pt['n_pairs']} | "
                f"+{pt['treatment_gains']} / -{pt['treatment_losses']} | {pt['net_gain']:+d} | "
                f"`{pt['exact_mcnemar_p_two_sided']:.6g}` | `{pt['exact_layout_perm_p_two_sided']:.6g}` |"
            )
        lines.append("")

    _append_paired_section("## 6. Exact Paired Statistical Tests (Overall)", summary["paired_tests"])
    _append_paired_section(
        "## 7. Exact Paired Statistical Tests (`barrier_reached` Subset)",
        br_sub["paired_tests"],
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _parse_int_list(raw_values: Sequence[str]) -> list[int]:
    out: list[int] = []
    for item in raw_values:
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            out.append(int(tok))
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate env_seeds provided: {out}")
    return out


def _parse_str_list(raw_values: Sequence[str], *, allowed: Sequence[str], flag_name: str) -> list[str]:
    out: list[str] = []
    for item in raw_values:
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok not in allowed:
                raise ValueError(f"Invalid value '{tok}' for {flag_name}; allowed: {list(allowed)}")
            if tok not in out:
                out.append(tok)
    if not out:
        raise ValueError(f"{flag_name} cannot be empty")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=[",".join(str(s) for s in DEFAULT_SEEDS)],
        help="Held-out env_seeds (comma- or space-separated; default 300..311).",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=[",".join(REGIMES)],
        help="Subset of fault regimes (default: true_drift,wrong_click,false_alarm).",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[",".join(ALL_ARMS)],
        help=(
            "Prospective frozen arms to evaluate "
            "(default: fixed_realign,fixed_repick,simple_rule,stage_gated_rule,full_policy)."
        ),
    )
    parser.add_argument("--budget", type=int, default=12, help="Rollouts per episode (default: 12).")
    parser.add_argument("--human-budget", type=int, default=1, help="Recovery interventions per episode (default: 1).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4).")
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)
    parser.add_argument("--vision-npz", type=Path, default=DEFAULT_VISION_NPZ)
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-api-key-file", type=Path, default=DEFAULT_LLM_KEY_FILE)
    parser.add_argument("--llm-timeout-sec", type=float, default=DEFAULT_LLM_TIMEOUT_SEC)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Recompute summary.json and RECOVERY_V2_SUMMARY.md from existing <out-dir>/episodes.jsonl.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (env_seed, regime, arm) episodes already present in <out-dir>/episodes.jsonl.",
    )
    parser.add_argument(
        "--allow-seed-overlap",
        action="store_true",
        help="Allow running even if seeds overlap historical datasets (not recommended for final eval).",
    )
    args = parser.parse_args()

    # Always verify canonical 12-seed x 3-regime anti-shortcut invariants before doing any work
    canonical_ceilings = verify_canonical_v2_anti_shortcut()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "episodes.jsonl"

    if args.analyze_only:
        if not ledger_path.is_file():
            raise SystemExit(f"--analyze-only requires existing ledger: {ledger_path}")
        episodes = [
            json.loads(line)
            for line in ledger_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not episodes:
            raise SystemExit(f"Ledger is empty: {ledger_path}")
        budget = int(episodes[0].get("budget", args.budget))
        human_budget = int(episodes[0].get("human_budget", args.human_budget))
        summary = build_summary(
            episodes,
            budget=budget,
            human_budget=human_budget,
            llm_model=str(args.llm_model),
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (out_dir / "RECOVERY_V2_SUMMARY.md").write_text(format_markdown_report(summary) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "analyzed_episodes": len(episodes),
                    "single_cue_ceilings": summary["single_cue_ceilings"],
                    "overall": summary["overall"],
                },
                indent=2,
            )
        )
        return

    seeds = _parse_int_list(args.seeds)
    regimes = _parse_str_list(args.regimes, allowed=REGIMES, flag_name="--regimes")
    arms = _parse_str_list(args.arms, allowed=ALL_ARMS, flag_name="--arms")
    overlap = check_seed_overlap(seeds)
    if any(overlap.values()) and not args.allow_seed_overlap:
        raise SystemExit(f"Unseen seed leakage guard failed: overlap={overlap}")

    eval_ceilings = compute_single_cue_ceilings(
        build_design_slots(seeds, regimes),
        expected_seeds=seeds,
        expected_regimes=regimes,
        assert_canonical_36=(len(seeds) == 12 and len(regimes) == 3),
    )
    print(
        "[anti-shortcut] canonical_36 single_cue_ceilings="
        + json.dumps(
            {
                k: canonical_ceilings[k]["exact_fraction"] + f" ({canonical_ceilings[k]['pct']})"
                for k in ("residual_only", "utterance_only", "residual_and_utterance_joint")
            }
        )
        + " | evaluated="
        + json.dumps(
            {
                k: eval_ceilings[k]["exact_fraction"] + f" ({eval_ceilings[k]['pct']})"
                for k in ("residual_only", "utterance_only", "residual_and_utterance_joint")
            }
        ),
        flush=True,
    )

    jobs = [
        {
            "env_seed": es,
            "regime": reg,
            "arms": arms,
            "budget": int(args.budget),
            "human_budget": int(args.human_budget),
            "autobio_dir": str(args.autobio_dir.resolve()),
            "stage_wm": str(args.stage_wm.resolve()),
            "vision_npz": str(args.vision_npz.resolve()),
            "llm_base_url": str(args.llm_base_url),
            "llm_model": str(args.llm_model),
            "llm_api_key_file": str(args.llm_api_key_file) if args.llm_api_key_file else None,
            "llm_timeout_sec": float(args.llm_timeout_sec),
        }
        for es in seeds
        for reg in regimes
    ]

    episodes: list[dict[str, Any]] = []
    done_keys: set[tuple[int, str, str]] = set()
    if args.resume and ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["env_seed"]), str(row["regime"]), str(row["arm"]))
            if key not in done_keys:
                done_keys.add(key)
                episodes.append(row)
        print(f"[resume] Loaded {len(episodes)} completed episodes from {ledger_path}", flush=True)

    pending_jobs: list[dict[str, Any]] = []
    for job in jobs:
        rem_arms = [a for a in job["arms"] if (int(job["env_seed"]), str(job["regime"]), a) not in done_keys]
        if rem_arms:
            j_copy = dict(job)
            j_copy["arms"] = rem_arms
            pending_jobs.append(j_copy)

    def _log_slot(slot_rows: list[dict[str, Any]]) -> None:
        if not slot_rows:
            return
        es = slot_rows[0]["env_seed"]
        reg = slot_rows[0]["regime"]
        res_mm = slot_rows[0]["initial_residual_mm"]
        parts = [
            f"{r['arm']}={r['first_recovery_action'] or 'NONE'}"
            f"({'OK' if r['first_action_correct'] else 'X'})"
            f"/succ={int(r['final_success'])}@{r['first_success_trial']}"
            f"/body={int(r['body_compliant_success_12'])}"
            for r in slot_rows
        ]
        print(f"[recovery-v2] s={es} res={res_mm:.1f} reg={reg:11s} | " + " | ".join(parts), flush=True)

    ledger_mode = "a" if (args.resume and ledger_path.is_file()) else "w"
    with ledger_path.open(ledger_mode, encoding="utf-8") as ledger:
        if int(args.workers) <= 1:
            for job in pending_jobs:
                slot_rows = _run_slot_worker(job)
                for row in slot_rows:
                    episodes.append(row)
                    ledger.write(json.dumps(row, allow_nan=False) + "\n")
                ledger.flush()
                _log_slot(slot_rows)
        else:
            with ProcessPoolExecutor(
                max_workers=int(args.workers),
                mp_context=mp.get_context("spawn"),
                max_tasks_per_child=1,
            ) as pool:
                futs = [pool.submit(_run_slot_worker, job) for job in pending_jobs]
                for fut in as_completed(futs):
                    slot_rows = fut.result()
                    for row in slot_rows:
                        episodes.append(row)
                        ledger.write(json.dumps(row, allow_nan=False) + "\n")
                    ledger.flush()
                    _log_slot(slot_rows)

    episodes.sort(key=lambda r: (REGIMES.index(r["regime"]), int(r["env_seed"]), ALL_ARMS.index(r["arm"])))
    summary = build_summary(
        episodes,
        budget=int(args.budget),
        human_budget=int(args.human_budget),
        llm_model=str(args.llm_model),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "RECOVERY_V2_SUMMARY.md").write_text(format_markdown_report(summary) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "single_cue_ceilings": summary["single_cue_ceilings"],
                "overall": summary["overall"],
                "by_regime": summary["by_regime"],
                "false_alarm_diagnostics": {
                    k: summary["false_alarm_diagnostics"][k]
                    for k in (
                        "n_false_alarm_seeds",
                        "n_barrier_reached",
                        "barrier_reached_seeds",
                        "n_pre_grasp_approach_z_err_high",
                        "pre_grasp_approach_z_err_high_seeds",
                        "pre_recovery_arm_invariant",
                    )
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
