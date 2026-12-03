#!/usr/bin/env python3
"""Execute one recovery action in live MuJoCo for the live-agent tool loop.

Reads the matched-observation pair from /tmp/webar_live12/physical_pairs.jsonl,
sets up the same AutoBio scene/evaluator, and runs the chosen action. Emits one
RESULT_JSON line with the live trace metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path.home() / "Proj" / "VR-webAR"
sys.path.insert(0, "/tmp/webar_live12/scripts")
sys.path.insert(0, str(REPO / "paper" / "revision_20261126" / "tools"))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import eval_observation_matched_recovery as m  # noqa: E402

DATA = Path("/tmp/webar_live_agent_full48/physical_pairs.jsonl")
OUTDIR = Path("/tmp/webar_live_action")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cause", choices=("true_drift", "wrong_click"), required=True)
    ap.add_argument("--action", choices=("REALIGN", "REPICK"), required=True)
    args = ap.parse_args()

    rows = {r["env_seed"]: r for r in map(json.loads, DATA.read_text().splitlines())}
    if args.seed not in rows:
        raise SystemExit(f"seed {args.seed} not in {DATA}")
    row = rows[args.seed]
    ep = row["episodes"][args.cause]
    pointing = m.Pointing(ep["pointing"]["click_mm"], ep["pointing"]["mapping_offset_mm"])
    height = float(ep["continuations"][args.action]["action_anchor_mm"])
    stratum = row["stratum"]
    config = {
        "autobio_dir": str(m.BENCHMARK.DEFAULT_AUTOBIO_DIR),
        "stage_wm": str(m.BENCHMARK.DEFAULT_STAGE_WM),
    }

    t0 = time.time()
    scene, wm_scene = m.BENCHMARK._make_scene_pair(args.seed, barrier_h=0.164, mass_scale=6.0, friction=0.14)
    wm = m.BENCHMARK.PortableStageWorldModel.from_json_file(config["stage_wm"])
    evaluator = m.BENCHMARK.AutoBioMuJoCoEvaluator(
        autobio_dir=config["autobio_dir"], env_seed=args.seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=scene.to_dict(),
    )
    try:
        m.BENCHMARK._sync_slot_coords(evaluator, [scene, wm_scene])
        m.BENCHMARK._aim_oblique_camera(scene, args.seed)
        payload, trace, frame_hash = m.run_action(
            evaluator, wm_scene, wm, args.seed, args.cause, args.action,
            pointing.mapped_mm, height,
        )
    finally:
        evaluator.close()

    result = {
        "seed": args.seed,
        "cause": args.cause,
        "action": args.action,
        "stratum": stratum,
        "action_anchor_mm": height,
        "pointing_mapped_mm": pointing.mapped_mm,
        "final_success": bool(trace.get("final_success")),
        "body_compliant": bool(trace.get("body_compliant_success_12")),
        "first_success_trial": trace.get("first_success_trial"),
        "n_success_trials": trace.get("n_success_trials"),
        "n_trials": trace.get("n_trials"),
        "runtime_error_count": trace.get("runtime_error_count"),
        "frame_hash": frame_hash,
        "latency_s": round(time.time() - t0, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTDIR / f"{args.seed}_{args.cause}_{args.action}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
