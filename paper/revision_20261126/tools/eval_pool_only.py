"""Pool-size and grounding controls without any LLM calls.

Runs four arms on held-out AutoBio layouts:
  stage_i_gp            planar click, 84-candidate legacy pool
  stage_i_planar_pool512 planar click, 512-candidate pool ranked by prior
  stage_i_ii_cylinder_wm cylinder input + world model
  stage_i_ii_vision_wm   RGB+geometry input + world model

No SemLangCompiler / Impact agent is constructed, so this runs offline.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb
from pathlib import Path
from statistics import mean

from eval_stage_ii_closed_loop import (
    DEFAULT_AUTOBIO_DIR, DEFAULT_STAGE_WM, DEFAULT_VISION_NPZ, _aim_oblique_camera,
)
from eval_stage_iii_agentic import _make_scene_pair, _sync_slot_coords
from webar_bbo.autobio_evaluator import AUTOBIO_HARD_7D_TASK_CONTEXT, AutoBioMuJoCoEvaluator
from webar_bbo.stage_iii_agent import default_weak_click_hints, run_stage_iii_agentic_episode
from webar_bbo.virtual_space import GroundingSpec, compute_click_grounding_sample, render_virtual_scene_rgb
from webar_bbo.vision_grounding import PortableVisionGroundingModel
from webar_bbo.world_model import PortableStageWorldModel

BUDGET = 12
ARMS = ("stage_i_gp", "stage_i_planar_pool512", "stage_i_ii_cylinder_wm", "stage_i_ii_vision_wm")


def _run_layout(seed: int, autobio_dir: Path) -> dict:
    physical, nominal = _make_scene_pair(seed, barrier_h=0.192, mass_scale=7.5, friction=0.105)
    evaluator = AutoBioMuJoCoEvaluator(
        autobio_dir=autobio_dir, env_seed=seed, variant="cluttered_wet",
        collect_telemetry=False, scene_spec=physical.to_dict(),
    )
    try:
        _sync_slot_coords(evaluator, [physical, nominal])
        _aim_oblique_camera(physical, seed)
        physical.grounding = GroundingSpec(pnp_reproj_err_px=1.6)
        click = compute_click_grounding_sample(physical, target_h_true_mm=112.0, azimuth_surface_offset_rad=0.10)
        if click is None:
            raise RuntimeError(f"Oblique view missed the tube on layout {seed}")
        evaluator._expert.reset(seed=seed)
        rgb = render_virtual_scene_rgb(evaluator, physical)
        vision = PortableVisionGroundingModel.from_npz_file(DEFAULT_VISION_NPZ).predict(rgb, click)
        wm = PortableStageWorldModel.from_json_file(DEFAULT_STAGE_WM)
        planar_height = click["h_planar_mm"] / 1000.0
        cylinder_height = click["h_sys_mm"] / 1000.0
        vision_height = vision["h_pred_mm"] / 1000.0
        common = dict(
            evaluator=evaluator, ctx=AUTOBIO_HARD_7D_TASK_CONTEXT, scene_spec=nominal,
            residual_mm=0.0, budget=BUDGET, human_budget=0, seed=10000 + seed,
        )
        arms = {
            "stage_i_gp": run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(planar_height),
                wm=None, mode="rule_stage_wm_h0",
            ),
            "stage_i_planar_pool512": run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(planar_height),
                wm=None, mode="rule_stage_wm_h0", proposal_pool=512,
            ),
            "stage_i_ii_cylinder_wm": run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(cylinder_height),
                wm=wm, mode="rule_stage_wm_h0",
            ),
            "stage_i_ii_vision_wm": run_stage_iii_agentic_episode(
                **common, initial_hints=default_weak_click_hints(vision_height),
                wm=wm, mode="rule_stage_wm_h0",
            ),
        }
        return {
            "env_seed": seed,
            "click": click,
            "vision": vision,
            "arms": arms,
        }
    finally:
        evaluator.close()


def _paired(rows: list[dict], a: str, b: str) -> dict:
    pairs = [(row["arms"][a]["final_success"], row["arms"][b]["final_success"]) for row in rows]
    gains = sum((not x) and y for x, y in pairs)
    losses = sum(x and (not y) for x, y in pairs)
    n = gains + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(gains, losses) + 1)) / (2 ** n))
    return {"a": a, "b": b, "gains_b": gains, "losses_b": losses, "mcnemar_p": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--env-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    seeds = sorted(set(args.env_seeds))
    if len(seeds) != len(args.env_seeds):
        raise SystemExit("Use distinct seeds")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out / "episodes.jsonl").open("x") as ledger:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(_run_layout, seed, args.autobio_dir.resolve()) for seed in seeds]
            for future in as_completed(pending):
                row = future.result()
                rows.append(row)
                ledger.write(json.dumps(row, allow_nan=False) + "\n")
                ledger.flush()
                print(f"seed {row['env_seed']}: " + ", ".join(
                    f"{a}={int(row['arms'][a]['final_success'])}" for a in ARMS), flush=True)
    rows.sort(key=lambda r: r["env_seed"])
    aggregates = {}
    for arm in ARMS:
        eps = [row["arms"][arm] for row in rows]
        trials = [t for ep in eps for t in ep["trials"]]
        aggregates[arm] = {
            "success": sum(int(ep["final_success"]) for ep in eps),
            "n_layouts": len(eps),
            "trial_successes": sum(int(t["success"]) for t in trials),
            "trial_n": len(trials),
            "mean_first_success_capped13": mean((ep["first_success_trial"] or BUDGET + 1) for ep in eps),
            "mean_episode_wall_sec": mean(ep["wall_sec"] for ep in eps),
            "runtime_errors": sum(ep["runtime_error_count"] for ep in eps),
        }
    summary = {
        "env_seeds": [r["env_seed"] for r in rows],
        "budget": BUDGET,
        "rollouts": sum(len(ep["trials"]) for row in rows for ep in row["arms"].values()),
        "aggregates": aggregates,
        "paired": [
            _paired(rows, "stage_i_gp", "stage_i_planar_pool512"),
            _paired(rows, "stage_i_gp", "stage_i_ii_vision_wm"),
            _paired(rows, "stage_i_ii_cylinder_wm", "stage_i_ii_vision_wm"),
        ],
        "trial_rate_diffs_by_layout": {
            "planar512_minus_planar": [
                row["arms"]["stage_i_planar_pool512"]["final_success"] * 0 + (
                    mean(int(t["success"]) for t in row["arms"]["stage_i_planar_pool512"]["trials"]) -
                    mean(int(t["success"]) for t in row["arms"]["stage_i_gp"]["trials"])
                ) for row in rows
            ],
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
