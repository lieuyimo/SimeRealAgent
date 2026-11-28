"""Matched click-to-recovery ablation on held-out AutoBio tube-transfer layouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest
from importlib.metadata import version
import json
from math import comb
from pathlib import Path
from statistics import mean

from PIL import Image

from eval_stage_ii_closed_loop import (
    DEFAULT_AUTOBIO_DIR,
    DEFAULT_STAGE_WM,
    DEFAULT_VISION_NPZ,
    _aim_oblique_camera,
)
from eval_stage_iii_agentic import _make_scene_pair, _sync_slot_coords
from webar_bbo.autobio_evaluator import AUTOBIO_HARD_7D_TASK_CONTEXT, AutoBioMuJoCoEvaluator
from webar_bbo.stage_iii_agent import (
    ImpactWorldModelAgent,
    SemLangCompiler,
    default_weak_click_hints,
    run_stage_iii_agentic_episode,
)
from webar_bbo.virtual_space import GroundingSpec, compute_click_grounding_sample, render_virtual_scene_rgb
from webar_bbo.vision_grounding import PortableVisionGroundingModel
from webar_bbo.world_model import PortableStageWorldModel


BUDGET = 12
LAYOUTS = tuple(range(200, 212))
ARMS = ("stage_i_gp", "stage_i_ii_vision_wm", "stage_i_ii_iii_full")
CYLINDER_ARM = "stage_i_ii_cylinder_wm"
NO_IMPACT_ARM = "stage_i_ii_iii_compiled_no_impact"
PLANAR_512_ARM = "stage_i_planar_pool512"
UTTERANCE = (
    "Keep the grasp near where I clicked on the barrel. Don't pass low over the divider, "
    "and don't jerk the tube upward if it slips."
)
MODELS_DIR = DEFAULT_STAGE_WM.parent


def _run_layout(seed: int, autobio_dir: Path, frames_dir: Path, matched_controls: bool, pool_control: bool, impact_prompt: str) -> dict:
    # The physical changes are visible in the rendered scene or trial outcomes,
    # while the world model receives the same nominal twin as in the impact suite.
    physical, nominal = _make_scene_pair(seed, barrier_h=0.192, mass_scale=7.5, friction=0.105)
    evaluator = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir, env_seed=seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=physical.to_dict(),
    )
    try:
        _sync_slot_coords(evaluator, [physical, nominal])
        _aim_oblique_camera(physical, seed)
        physical.grounding = GroundingSpec(pnp_reproj_err_px=1.6)
        click = compute_click_grounding_sample(
            physical, target_h_true_mm=112.0, azimuth_surface_offset_rad=0.10,
        )
        if click is None:
            raise RuntimeError(f"The oblique view missed the tube on layout {seed}")
        evaluator._expert.reset(seed=seed)
        rgb = render_virtual_scene_rgb(evaluator, physical)
        frame_name = f"layout_{seed}.png"
        Image.fromarray(rgb).save(frames_dir / frame_name)
        vision = PortableVisionGroundingModel.from_npz_file(DEFAULT_VISION_NPZ).predict(rgb, click)
        wm = PortableStageWorldModel.from_json_file(DEFAULT_STAGE_WM)
        planar_height = click["h_planar_mm"] / 1000.0
        vision_height = vision["h_pred_mm"] / 1000.0
        compiler = SemLangCompiler(seed=811 + seed, timeout_sec=25.0)
        hints, trust, compilation = compiler.compile(UTTERANCE, click_grasp_height_m=vision_height)
        bounds = {hint.hint_id: hint.hard_bounds for hint in hints if hint.hard_bounds}

        def capture_trial(trial: dict) -> None:
            trial["telemetry"] = evaluator.last_telemetry

        common = dict(
            evaluator=evaluator, ctx=AUTOBIO_HARD_7D_TASK_CONTEXT, scene_spec=nominal,
            residual_mm=0.0, budget=BUDGET, human_budget=0,
            seed=10000 + seed, on_trial=capture_trial,
        )
        stage_i = run_stage_iii_agentic_episode(
            **common, initial_hints=default_weak_click_hints(planar_height),
            wm=None, mode="rule_stage_wm_h0",
        )
        stage_ii = run_stage_iii_agentic_episode(
            **common, initial_hints=default_weak_click_hints(vision_height),
            wm=wm, mode="rule_stage_wm_h0",
        )
        stage_iii = run_stage_iii_agentic_episode(
            **common, initial_hints=hints, initial_wm_trust=trust, wm=wm, mode="qwen_impact_wm",
            impact_agent=ImpactWorldModelAgent(seed=841 + seed, timeout_sec=25.0, prompt_variant=impact_prompt),
            initial_llm_stats=compiler.client.stats(),
        )
        arms = dict(zip(ARMS, (stage_i, stage_ii, stage_iii), strict=True))
        if matched_controls:
            arms[CYLINDER_ARM] = run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(click["h_sys_mm"] / 1000.0),
                wm=wm, mode="rule_stage_wm_h0",
            )
            # Both language arms receive the same compiler output and initial trust.
            arms[NO_IMPACT_ARM] = run_stage_iii_agentic_episode(
                **common, initial_hints=hints, initial_wm_trust=trust, wm=wm,
                mode="qwen_impact_wm", initial_llm_stats=compiler.client.stats(),
            )
        if pool_control:
            arms[PLANAR_512_ARM] = run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(planar_height),
                wm=None, mode="rule_stage_wm_h0", proposal_pool=512,
            )
        return {
            "env_seed": seed,
            "physical_scene": physical.to_dict(),
            "nominal_scene": nominal.to_dict(),
            "click": click,
            "frame": f"frames/{frame_name}",
            "vision": vision,
            "utterance": UTTERANCE,
            "compilation": compilation,
            "compiled_bounds_by_hint": bounds,
            "initial_trust": {stage.value: value for stage, value in trust.items()},
            "arms": arms,
            "design": {
                "matched_controls": matched_controls,
                "pool_control": pool_control,
                "impact_prompt": impact_prompt,
            },
        }
    finally:
        evaluator.close()


def _paired(rows: list[dict], comparator: str, treatment: str) -> dict:
    pairs = [(row["arms"][comparator]["final_success"], row["arms"][treatment]["final_success"]) for row in rows]
    gains = sum(b and not a for a, b in pairs)
    losses = sum(a and not b for a, b in pairs)
    discordant = gains + losses
    return {
        "comparator": comparator, "treatment": treatment, "gains": gains, "losses": losses,
        "exact_mcnemar_p_two_sided_unadjusted": min(
            1.0, 2 * sum(comb(discordant, i) for i in range(min(gains, losses) + 1)) / (2 ** discordant),
        ),
    }


def _summarize(rows: list[dict], overlap: dict, design: dict) -> dict:
    aggregates = {}
    for arm in rows[0]["arms"]:
        episodes = [row["arms"][arm] for row in rows]
        aggregates[arm] = {
            "success": sum(ep["final_success"] for ep in episodes),
            "mean_first_success_capped_at_b_plus_1": mean(ep["first_success_trial"] or BUDGET + 1 for ep in episodes),
            "verified_incumbent": sum(ep["verified_best"] for ep in episodes),
            "runtime_errors": sum(ep["runtime_error_count"] for ep in episodes),
            "human_queries": sum(ep["human_queries_used"] for ep in episodes),
            "llm_calls": sum(ep["llm_stats"]["calls"] for ep in episodes),
            "llm_fallbacks": sum(ep["llm_stats"]["fallback_count"] for ep in episodes),
            "llm_api_errors": sum(ep["llm_stats"]["api_error_count"] for ep in episodes),
            "llm_schema_downgrades": sum(ep["llm_stats"]["downgrade_count"] for ep in episodes),
            "episodes_with_impact_refinement": sum(ep["impact_refines"] > 0 for ep in episodes),
            "mean_episode_wall_sec": mean(ep["wall_sec"] for ep in episodes),
        }
    example_seed = next((
        row["env_seed"] for row in rows
        if not row["arms"][ARMS[1]]["final_success"]
        and (full := row["arms"][ARMS[2]])["final_success"]
        and any(t["recovery_op"].startswith("impact_refine:") for t in full["trials"][:full["first_success_trial"]])
    ), None)
    errors = [
        [abs(row["click"]["h_true_mm"] - row["click"]["h_planar_mm"]),
         abs(row["click"]["h_true_mm"] - row["vision"]["h_pred_mm"])] for row in rows
    ]
    comparisons = [(ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2])]
    if NO_IMPACT_ARM in aggregates:
        comparisons.extend(((CYLINDER_ARM, ARMS[1]), (ARMS[1], NO_IMPACT_ARM), (NO_IMPACT_ARM, ARMS[2])))
    if PLANAR_512_ARM in aggregates:
        comparisons.append((ARMS[0], PLANAR_512_ARM))
    return {
        "env_seeds": [row["env_seed"] for row in rows],
        "dataset_seed_overlap": overlap,
        "budget": BUDGET, "human_budget": 0,
        "rollouts": sum(len(ep["trials"]) for row in rows for ep in row["arms"].values()),
        "mujoco": version("mujoco"),
        "checkpoint_sha256": {
            path.name: _sha256(path) for path in (DEFAULT_STAGE_WM, DEFAULT_VISION_NPZ)
        },
        "design": design,
        "mean_abs_click_error_mm": dict(zip(("planar", "vision"), map(mean, zip(*errors)), strict=True)),
        "aggregates": aggregates,
        "paired": [_paired(rows, a, b) for a, b in comparisons],
        "illustrative_impact_recovery_seed": example_seed,
    }


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--env-seeds", type=int, nargs="+", default=LAYOUTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--matched-controls", action="store_true", help="Add cylinder input and shared-compile/no-Impact arms")
    parser.add_argument("--pool-control", action="store_true", help="Add planar arm with the same 512-candidate pool")
    parser.add_argument("--impact-prompt", choices=("specific", "generic"), default="specific")
    args = parser.parse_args()
    seeds = sorted(set(args.env_seeds))
    if len(seeds) != len(args.env_seeds) or args.workers < 1:
        parser.error("Use distinct seeds and at least one worker")

    dataset = MODELS_DIR.parent / "datasets" / "pilot_3k_2k"
    overlap = {}
    for name in ("physics_rollouts", "vision_samples"):
        with (dataset / f"{name}.jsonl").open() as stream:
            overlap[name] = sorted(set(seeds) & {json.loads(line)["env_seed"] for line in stream})
    if any(overlap.values()):
        parser.error(f"Layout seeds overlap the Stage II dataset: {overlap}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out_dir / "episodes.jsonl").open("x") as ledger:
        frames_dir = out_dir / "frames"
        frames_dir.mkdir()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [
                pool.submit(_run_layout, seed, args.autobio_dir.resolve(), frames_dir, args.matched_controls, args.pool_control, args.impact_prompt)
                for seed in seeds
            ]
            for future in as_completed(pending):
                row = future.result()
                rows.append(row)
                ledger.write(json.dumps(row, allow_nan=False) + "\n")
                ledger.flush()
                status = {arm: episode["first_success_trial"] for arm, episode in row["arms"].items()}
                print(f"Layout {row['env_seed']}: {status}", flush=True)

    rows.sort(key=lambda row: row["env_seed"])
    summary = _summarize(rows, overlap, {
        "matched_controls": args.matched_controls,
        "pool_control": args.pool_control,
        "impact_prompt": args.impact_prompt,
        "workers": args.workers,
        "env_seeds": seeds,
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
