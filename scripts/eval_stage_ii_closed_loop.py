"""Evaluate Stage II World Model-guided closed-loop BBO on strictly held-out OOD layouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
from typing import Any

from webar_bbo.autobio_evaluator import (
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AutoBioMuJoCoEvaluator,
    AutoBioWebARHumanOracle,
)
from webar_bbo.diagnostic_agent import DiagnosticAgenticPolicy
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
from webar_bbo.virtual_space import (
    BarrierSpec,
    GroundingSpec,
    TubeGeometrySpec,
    VirtualCameraSpec,
    VirtualSceneSpec,
    compute_click_grounding_sample,
    default_studio_presets,
    estimate_slot_positions_from_seed,
    render_virtual_scene_rgb,
    sample_virtual_scene_spec,
)
from webar_bbo.vision_grounding import PortableVisionGroundingModel
from webar_bbo.wm_optimizer import run_world_model_guided_episode
from webar_bbo.world_model import PortableStageWorldModel


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
DEFAULT_STAGE_WM = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"
DEFAULT_SCALAR_WM = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "scalar_wm_portable.json"
DEFAULT_VISION_NPZ = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "vision_grounding_portable.npz"
DEFAULT_OUT = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "eval_ood"


class DriftedFrameEvaluator(BlackBoxEvaluator):
    """Wrap AutoBioMuJoCoEvaluator with uncalibrated grasp Z-offset drift cleared only by REALIGN."""

    def __init__(self, base_evaluator: AutoBioMuJoCoEvaluator, *, grasp_z_offset_m: float = 0.026) -> None:
        self._base = base_evaluator
        self.grasp_z_offset_m = float(grasp_z_offset_m)
        self.drift_active = True
        self.last_telemetry: dict[str, Any] | None = None

    @property
    def scene_geometry(self) -> dict[str, Any] | None:
        return getattr(self._base, "scene_geometry", None)

    @property
    def _expert(self) -> Any:
        return self._base._expert

    def clear_drift(self) -> None:
        self.drift_active = False

    def close(self) -> None:
        self._base.close()

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        eff_params = params
        if self.drift_active:
            lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
            shifted_gh = max(lo_g, min(hi_g, float(params.grasp_height) + self.grasp_z_offset_m))
            eff_params = SkillParams(
                grasp_height=shifted_gh,
                approach_offset=params.approach_offset,
                grip_width=params.grip_width,
                lift_speed=params.lift_speed,
                pre_place_height=params.pre_place_height,
                insert_speed=params.insert_speed,
                release_height=params.release_height,
            )
        res = self._base.evaluate(ctx, eff_params, is_verification=is_verification)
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


def _good_cluttered_wet_initial_hints(
    *,
    grasp_h_m: float = 0.112,
    grasp_std_m: float = 0.008,
) -> list[WebARSpatialHint]:
    """Good/vision-grounded initial WebAR spatial hints for cluttered_wet."""
    lo_g = max(PARAM_BOUNDS["grasp_height"][0], min(0.118, grasp_h_m - 2.0 * grasp_std_m))
    hi_g = min(PARAM_BOUNDS["grasp_height"][1], max(0.110, grasp_h_m + 2.0 * grasp_std_m))
    return [
        WebARSpatialHint(
            hint_id="hint_grasp_point",
            hint_kind=HintKind.GRASP_POINT_MARKER,
            target_stage=StageName.GRASP,
            target_params=["grasp_height", "grip_width", "approach_offset"],
            prior_center={"grasp_height": grasp_h_m, "grip_width": 0.016, "approach_offset": 0.055},
            prior_std={"grasp_height": grasp_std_m, "grip_width": 0.004, "approach_offset": 0.012},
            hard_bounds={"grasp_height": (round(lo_g, 4), round(hi_g, 4)), "grip_width": (0.012, 0.024)},
            confidence=0.88,
            transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            source_utterance="Upper-barrel WebAR grasp marker above cryo-collar",
        ),
        WebARSpatialHint(
            hint_id="hint_transport_clear",
            hint_kind=HintKind.AVOID_VOLUME_BOX,
            target_stage=StageName.TRANSPORT,
            target_params=["pre_place_height"],
            prior_center={"pre_place_height": 0.190},
            prior_std={"pre_place_height": 0.014},
            hard_bounds={"pre_place_height": (0.170, 0.215)},
            confidence=0.90,
            transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
            source_utterance="Clear tall central divider above 162mm",
        ),
        WebARSpatialHint(
            hint_id="hint_insert_axis",
            hint_kind=HintKind.INSERTION_AXIS_GUIDE,
            target_stage=StageName.INSERT,
            target_params=["insert_speed", "release_height"],
            prior_center={"insert_speed": 0.12, "release_height": 0.006},
            prior_std={"insert_speed": 0.05, "release_height": 0.004},
            hard_bounds={"release_height": (0.002, 0.014)},
            confidence=0.86,
            transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
            source_utterance="Slow axial insertion into tight target collar",
        ),
    ]


def _spec_for_env_seed(
    env_seed: int,
    *,
    split: str = "ood_test",
    with_lab_props: bool = False,
) -> VirtualSceneSpec:
    if with_lab_props:
        spec = sample_virtual_scene_spec("ood_test", random.Random(9000 + int(env_seed)), scene_idx=int(env_seed), env_seed=int(env_seed))
        spec.scene_id = f"ood_biolab_s{env_seed}"
        spec.variant = "cluttered_wet"
        spec.tube = TubeGeometrySpec(mass_scale=6.0, friction=0.14)
        spec.barrier = BarrierSpec(
            enabled=True,
            x_m=0.318 if env_seed == 0 else 0.300,
            y_m=0.0,
            height_m=0.164,
            include_cryo_collar=True,
            include_target_collar=(env_seed == 0),
        )
        return spec

    presets = default_studio_presets()
    for pr in presets.values():
        if pr.env_seed == env_seed and pr.variant == "cluttered_wet":
            return pr
    src, dst = estimate_slot_positions_from_seed(env_seed)
    return VirtualSceneSpec(
        scene_id=f"ood_eval_s{env_seed}",
        split=split,
        env_seed=env_seed,
        variant="cluttered_wet",
        source_pos_m=src,
        target_pos_m=dst,
        tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
        barrier=BarrierSpec(
            enabled=True,
            x_m=0.318 if env_seed == 0 else 0.300,
            y_m=0.0,
            height_m=0.164,
            include_cryo_collar=True,
            include_target_collar=(env_seed == 0),
        ),
    )


def _aim_oblique_camera(spec: VirtualSceneSpec, env_seed: int) -> None:
    """Aim spec.camera cleanly at the real source tube for any layout seed."""
    sx, sy, sz = spec.source_pos_m
    az = math.radians(-42.0 + 18.0 * (int(env_seed) % 3))
    el = math.radians(32.0)
    dist = 1.05
    look = (sx, sy, sz + 0.065)
    pos = (
        look[0] + dist * math.cos(el) * math.cos(az),
        look[1] + dist * math.cos(el) * math.sin(az),
        look[2] + dist * math.sin(el),
    )
    spec.camera = VirtualCameraSpec(
        name="webar_studio_cam",
        pos_m=tuple(round(v, 5) for v in pos),  # type: ignore[arg-type]
        lookat_m=tuple(round(v, 5) for v in look),  # type: ignore[arg-type]
        fovy_deg=45.0,
        width_px=256,
        height_px=256,
    )


def _agg_method(results: list[dict[str, Any]], key: str) -> dict[str, Any]:
    rows = [r[key] for r in results if key in r and r[key] is not None]
    if not rows:
        return {"count": 0}
    firsts = [float(x["first_success_trial"]) for x in rows if x.get("final_success") and x.get("first_success_trial") is not None]
    objs = [float(x["best_feasible_objective"]) for x in rows if x.get("best_feasible_objective") is not None]
    out: dict[str, Any] = {
        "count": len(rows),
        "successes": sum(1 for x in rows if x.get("final_success")),
        "mean_first_success_trial": round(sum(firsts) / len(firsts), 2) if firsts else None,
        "mean_best_objective": round(sum(objs) / len(objs), 4) if objs else None,
        "total_human_queries": sum(int(x.get("human_queries_used", 0)) for x in rows),
        "total_realign_calls": sum(int(x.get("realign_calls", 0)) for x in rows),
        "total_repick_calls": sum(int(x.get("repick_calls", 0)) for x in rows),
        "total_wm_surprise_flags": sum(int(x.get("wm_surprise_flags", 0)) for x in rows),
        "total_runtime_errors": sum(int(x.get("runtime_error_count", 0)) for x in rows),
    }
    if any("diagnostic_stats" in x for x in rows):
        out["total_llm_calls"] = sum(int((x.get("diagnostic_stats") or {}).get("calls", 0)) for x in rows)
        out["total_llm_fallbacks"] = sum(int((x.get("diagnostic_stats") or {}).get("fallback_count", 0)) for x in rows)
        out["total_llm_errors"] = sum(int((x.get("diagnostic_stats") or {}).get("api_error_count", 0)) for x in rows)
    return out


def _eval_single_seed(job: dict[str, Any]) -> dict[str, Any]:
    es = int(job["env_seed"])
    seed_idx = int(job["seed_idx"])
    opt_seed = int(job["opt_seed"])
    regime = str(job["regime"])
    drift_z_mm = float(job["drift_z_mm"])
    with_lab_props = bool(job["with_lab_props"])
    budget = int(job["budget"])
    human_budget = int(job["human_budget"])
    autobio_dir = Path(job["autobio_dir"]).resolve()
    stage_wm_path = Path(job["stage_wm"]).resolve() if job.get("stage_wm") else None
    scalar_wm_path = Path(job["scalar_wm"]).resolve() if job.get("scalar_wm") else None
    vision_npz_path = Path(job["vision_npz"]).resolve() if job.get("vision_npz") else None

    stage_wm = PortableStageWorldModel.from_json_file(stage_wm_path) if (stage_wm_path and stage_wm_path.is_file()) else None
    scalar_wm = PortableStageWorldModel.from_json_file(scalar_wm_path) if (scalar_wm_path and scalar_wm_path.is_file()) else None
    diag_pol = (
        DiagnosticAgenticPolicy(base_urls=(str(job["base_url"]),), seed=701 + opt_seed)
        if job.get("with_diagnostic_wm")
        else None
    )

    spec = _spec_for_env_seed(es, with_lab_props=with_lab_props)
    need_scene_spec = with_lab_props or (regime == "e2e_vision_wm")
    spec_dict = spec.to_dict() if need_scene_spec else None

    base_rule = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir,
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=False,
        scene_spec=spec_dict if with_lab_props else None,
    )
    base_wm = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir,
        env_seed=es,
        variant="cluttered_wet",
        collect_telemetry=True,
        scene_spec=spec_dict,
    )
    try:
        if base_wm.scene_geometry is not None:
            spec.source_pos_m = tuple(float(v) for v in base_wm.scene_geometry["source_pos_m"])  # type: ignore[assignment]
            spec.target_pos_m = tuple(float(v) for v in base_wm.scene_geometry["target_pos_m"])  # type: ignore[assignment]
        else:
            base_wm._expert.reset(seed=es)
            spec.source_pos_m = tuple(float(v) for v in base_wm._expert.object.get_body_pose(base_wm._expert.data).pos)  # type: ignore[assignment]
            spec.target_pos_m = tuple(float(v) for v in base_wm._expert.tube_end_pos)  # type: ignore[assignment]

        vision_info: dict[str, Any] | None = None
        is_hidden_drift = regime == "hidden_drift_fn"
        e2e_has_drift = False
        e2e_hints: list[WebARSpatialHint] | None = None
        e2e_res_mm = 1.6

        if regime == "e2e_vision_wm":
            if vision_npz_path is None or not vision_npz_path.is_file():
                raise FileNotFoundError(f"Vision portable checkpoint not found: {vision_npz_path}")
            _aim_oblique_camera(spec, es)
            e2e_has_drift = (seed_idx % 2 == 1)
            inj_mm = drift_z_mm if e2e_has_drift else 0.0
            spec.grounding = GroundingSpec(
                drift_offset_mm=inj_mm,
                pnp_reproj_err_px=1.6,
                is_low_residual_fn=e2e_has_drift,
            )
            rgb = render_virtual_scene_rgb(base_wm, spec)
            click_sample = compute_click_grounding_sample(
                spec,
                target_h_true_mm=112.0,
                azimuth_surface_offset_rad=0.10,
            )
            if click_sample is None:
                raise RuntimeError(f"Aimed oblique camera missed tube on env_seed={es}")
            v_pred = PortableVisionGroundingModel.from_npz_file(vision_npz_path).predict(rgb, click_sample)
            e2e_hints = _good_cluttered_wet_initial_hints(
                grasp_h_m=float(v_pred["h_pred_mm"]) / 1000.0,
                grasp_std_m=max(0.008, float(v_pred["sigma_h_mm"]) / 1000.0),
            )
            e2e_res_mm = 4.0 if float(v_pred["p_drift"]) >= 0.5 else 1.6
            vision_info = {
                "h_true_mm": click_sample["h_true_mm"],
                "h_planar_mm": click_sample["h_planar_mm"],
                "nn_h_pred_mm": v_pred["h_pred_mm"],
                "nn_sigma_h_mm": v_pred["sigma_h_mm"],
                "nn_p_drift": v_pred["p_drift"],
                "injected_drift_mm": inj_mm,
                "initial_residual_mm": e2e_res_mm,
            }

        use_drift_wrapper = is_hidden_drift or (regime == "e2e_vision_wm" and e2e_has_drift)
        oracle_regime = "noisy_oblique" if (is_hidden_drift or regime == "e2e_vision_wm") else "misleading"

        if use_drift_wrapper:
            ev_rule: BlackBoxEvaluator = DriftedFrameEvaluator(base_rule, grasp_z_offset_m=drift_z_mm / 1000.0)
            ev_wm = DriftedFrameEvaluator(base_wm, grasp_z_offset_m=drift_z_mm / 1000.0)
        else:
            ev_rule = base_rule
            ev_wm = base_wm  # type: ignore[assignment]

        if e2e_hints is not None:
            hints_rule = _good_cluttered_wet_initial_hints(
                grasp_h_m=float(vision_info["nn_h_pred_mm"]) / 1000.0,  # type: ignore[index]
                grasp_std_m=max(0.008, float(vision_info["nn_sigma_h_mm"]) / 1000.0),  # type: ignore[index]
            )
        elif is_hidden_drift:
            hints_rule = _good_cluttered_wet_initial_hints()
        else:
            oracle_r = AutoBioWebARHumanOracle(regime="misleading", seed=opt_seed, variant="cluttered_wet")
            hints_rule, _, _ = oracle_r.initial_hints(AUTOBIO_HARD_7D_TASK_CONTEXT)

        rule_recs, rule_sum = FullAgenticWebARBBOOptimizer().optimize(
            ev_rule,
            AUTOBIO_HARD_7D_TASK_CONTEXT,
            budget=budget,
            human_budget=human_budget,
            oracle=AutoBioWebARHumanOracle(regime=oracle_regime, seed=opt_seed, variant="cluttered_wet"),
            initial_hints=hints_rule,
            seed=opt_seed,
            prior_regime=regime,
        )
        rule_errs = sum(1 for r in rule_recs if r.eval_result.runtime_error is not None)

        def _make_wm_setup() -> tuple[list[WebARSpatialHint], Any, float]:
            if e2e_hints is not None:
                h_init = _good_cluttered_wet_initial_hints(
                    grasp_h_m=float(vision_info["nn_h_pred_mm"]) / 1000.0,  # type: ignore[index]
                    grasp_std_m=max(0.008, float(vision_info["nn_sigma_h_mm"]) / 1000.0),  # type: ignore[index]
                )
                if use_drift_wrapper:
                    assert isinstance(ev_wm, DriftedFrameEvaluator)
                    ev_wm.drift_active = True

                    def _clear_e2e(cur_hints: list[WebARSpatialHint], _t: int) -> tuple[list[WebARSpatialHint], float]:
                        ev_wm.clear_drift()
                        return cur_hints, 1.1

                    return h_init, _clear_e2e, e2e_res_mm
                return h_init, None, e2e_res_mm

            if is_hidden_drift:
                assert isinstance(ev_wm, DriftedFrameEvaluator)
                ev_wm.drift_active = True

                def _clear_drift_realign(cur_hints: list[WebARSpatialHint], _t: int) -> tuple[list[WebARSpatialHint], float]:
                    ev_wm.clear_drift()
                    return cur_hints, 1.1

                return _good_cluttered_wet_initial_hints(), _clear_drift_realign, 1.6

            orc = AutoBioWebARHumanOracle(regime="misleading", seed=opt_seed, variant="cluttered_wet")
            h_init, _, _ = orc.initial_hints(AUTOBIO_HARD_7D_TASK_CONTEXT)
            return h_init, None, 1.6

        hints_sw, realign_sw, res_sw = _make_wm_setup()
        rule_wm_out = run_world_model_guided_episode(
            evaluator=ev_wm,
            ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
            scene_spec=spec,
            oracle=AutoBioWebARHumanOracle(regime=oracle_regime, seed=opt_seed, variant="cluttered_wet"),
            initial_hints=hints_sw,
            residual_mm=res_sw,
            wm=stage_wm,
            arbiter_mode="rule_wm",
            budget=budget,
            human_budget=human_budget,
            seed=opt_seed,
            realign_fn=realign_sw,
        )

        slot_rec: dict[str, Any] = {
            "env_seed": es,
            "opt_seed": opt_seed,
            "regime": regime,
            "with_lab_props": with_lab_props,
            "lab_props_count": len(spec.lab_props),
            "rule": {
                "final_success": rule_sum.final_success,
                "first_success_trial": rule_sum.first_success_trial,
                "best_feasible_objective": rule_sum.best_feasible_objective,
                "verified_best": rule_sum.verified_best,
                "human_queries_used": rule_sum.human_queries_used,
                "realign_calls": 0,
                "repick_calls": rule_sum.human_queries_used,
                "wm_surprise_flags": 0,
                "runtime_error_count": rule_errs,
            },
            "rule_stage_wm": rule_wm_out,
        }
        if vision_info is not None:
            slot_rec["vision_grounding"] = vision_info

        if scalar_wm is not None:
            hints_sc, realign_sc, res_sc = _make_wm_setup()
            slot_rec["rule_scalar_wm"] = run_world_model_guided_episode(
                evaluator=ev_wm,
                ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
                scene_spec=spec,
                oracle=AutoBioWebARHumanOracle(regime=oracle_regime, seed=opt_seed, variant="cluttered_wet"),
                initial_hints=hints_sc,
                residual_mm=res_sc,
                wm=scalar_wm,
                arbiter_mode="scalar_wm",
                budget=budget,
                human_budget=human_budget,
                seed=opt_seed,
                realign_fn=realign_sc,
            )
        if diag_pol is not None:
            hints_dw, realign_dw, res_dw = _make_wm_setup()
            slot_rec["diagnostic_stage_wm"] = run_world_model_guided_episode(
                evaluator=ev_wm,
                ctx=AUTOBIO_HARD_7D_TASK_CONTEXT,
                scene_spec=spec,
                oracle=AutoBioWebARHumanOracle(regime=oracle_regime, seed=opt_seed, variant="cluttered_wet"),
                initial_hints=hints_dw,
                residual_mm=res_dw,
                wm=stage_wm,
                arbiter_mode="diagnostic_wm",
                diagnostic_policy=diag_pol,
                budget=budget,
                human_budget=human_budget,
                seed=opt_seed,
                realign_fn=realign_dw,
            )
        return slot_rec
    finally:
        base_rule.close()
        base_wm.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Rule vs Scalar WM vs 4-Stage WM on held-out layouts.")
    parser.add_argument("--env-seeds", type=int, nargs="+", default=[1, 2, 4, 7, 9, 11])
    parser.add_argument("--opt-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)
    parser.add_argument("--scalar-wm", type=Path, default=DEFAULT_SCALAR_WM)
    parser.add_argument("--vision-npz", type=Path, default=DEFAULT_VISION_NPZ)
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--regime", choices=("misleading", "hidden_drift_fn", "e2e_vision_wm"), default="misleading")
    parser.add_argument("--drift-z-mm", type=float, default=26.0)
    parser.add_argument("--with-lab-props", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--with-diagnostic-wm", action="store_true")
    parser.add_argument("--base-url", default="http://100.64.0.64:8001/v1")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    autobio_dir = args.autobio_dir.resolve()
    stage_wm_path = args.stage_wm.resolve()
    scalar_wm_path = args.scalar_wm.resolve()
    vision_npz_path = args.vision_npz.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        {
            "env_seed": int(es),
            "seed_idx": int(s_idx),
            "opt_seed": int(os_val),
            "regime": args.regime,
            "drift_z_mm": float(args.drift_z_mm),
            "with_lab_props": bool(args.with_lab_props),
            "budget": int(args.budget),
            "human_budget": int(args.human_budget),
            "autobio_dir": str(autobio_dir),
            "stage_wm": str(stage_wm_path),
            "scalar_wm": str(scalar_wm_path),
            "vision_npz": str(vision_npz_path),
            "with_diagnostic_wm": bool(args.with_diagnostic_wm),
            "base_url": str(args.base_url),
        }
        for s_idx, es in enumerate(args.env_seeds)
        for os_val in args.opt_seeds
    ]

    results_by_pair: dict[tuple[int, int], dict[str, Any]] = {}

    def _log_slot(slot_rec: dict[str, Any]) -> None:
        es = int(slot_rec["env_seed"])
        os_val = int(slot_rec["opt_seed"])
        sw = slot_rec["rule_stage_wm"]
        sc = slot_rec.get("rule_scalar_wm") or {}
        dw = slot_rec.get("diagnostic_stage_wm") or {}
        r = slot_rec["rule"]
        diag_str = f" diag_wm={dw.get('final_success')}@{dw.get('first_success_trial')}" if dw else ""
        print(
            f"[eval:{args.regime}] s={es},opt={os_val} rule={r['final_success']}@{r['first_success_trial']} "
            f"stage_wm={sw['final_success']}@{sw['first_success_trial']}(realign={sw.get('realign_calls')}) "
            f"scalar_wm={sc.get('final_success')}@{sc.get('first_success_trial')}(realign={sc.get('realign_calls')}){diag_str}",
            flush=True,
        )

    if int(args.workers) <= 1:
        for job in jobs:
            slot_rec = _eval_single_seed(job)
            results_by_pair[(int(slot_rec["env_seed"]), int(slot_rec["opt_seed"]))] = slot_rec
            _log_slot(slot_rec)
    else:
        with ProcessPoolExecutor(
            max_workers=int(args.workers),
            mp_context=mp.get_context("spawn"),
            max_tasks_per_child=1,
        ) as pool:
            futs = [pool.submit(_eval_single_seed, job) for job in jobs]
            for fut in as_completed(futs):
                slot_rec = fut.result()
                results_by_pair[(int(slot_rec["env_seed"]), int(slot_rec["opt_seed"]))] = slot_rec
                _log_slot(slot_rec)

    results = [results_by_pair[(int(es), int(os_val))] for es in args.env_seeds for os_val in args.opt_seeds]
    has_scalar = scalar_wm_path.is_file()
    aggregates: dict[str, Any] = {
        "rule": _agg_method(results, "rule"),
        "rule_stage_wm": _agg_method(results, "rule_stage_wm"),
    }
    if has_scalar:
        aggregates["rule_scalar_wm"] = _agg_method(results, "rule_scalar_wm")
    if args.with_diagnostic_wm:
        aggregates["diagnostic_stage_wm"] = _agg_method(results, "diagnostic_stage_wm")

    summary = {
        "regime": args.regime,
        "drift_z_mm": float(args.drift_z_mm) if args.regime in ("hidden_drift_fn", "e2e_vision_wm") else 0.0,
        "with_lab_props": bool(args.with_lab_props),
        "env_seeds": list(args.env_seeds),
        "opt_seeds": list(args.opt_seeds),
        "rule_successes": sum(1 for r in results if r["rule"]["final_success"]),
        "rule_stage_wm_successes": sum(1 for r in results if r["rule_stage_wm"]["final_success"]),
        "rule_scalar_wm_successes": sum(1 for r in results if (r.get("rule_scalar_wm") or {}).get("final_success")),
        "diagnostic_stage_wm_successes": sum(1 for r in results if (r.get("diagnostic_stage_wm") or {}).get("final_success")),
        "aggregates": aggregates,
        "per_slot": results,
    }
    (out_dir / "stage_ii_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_slot"}, indent=2))


if __name__ == "__main__":
    main()
