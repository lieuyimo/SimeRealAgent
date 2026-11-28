"""Evaluate temporal stage-feasibility models in fresh, reset AutoBio rollouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import file_digest
from importlib.metadata import version
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from prepare_temporal_scene_dataset import load_sequences
from webar_bbo.autobio_evaluator import AUTOBIO_HARD_7D_TASK_CONTEXT, AutoBioMuJoCoEvaluator
from webar_bbo.gp_bo import sample_candidates
from webar_bbo.protocol import PARAM_NAMES, SkillParams, StageName
from webar_bbo.temporal_scene_model import build_torch_temporal_scene_model
from webar_bbo.virtual_space import VirtualSceneSpec


ARM_MODELS = {
    "features_static": ("features_static", "none"),
    "features_gru": ("features_gru", "ordered"),
    "features_gru_empty": ("features_gru", "none"),
    "features_gru_shuffled": ("features_gru", "shuffled"),
    "fused_static": ("fused_static", "none"),
    "fused_gru": ("fused_gru", "ordered"),
}
STAGES = tuple(StageName)
_MODELS = {}


def _load_models(directory: Path, report: dict) -> None:
    torch.set_num_threads(1)
    for model_arm in {arm for arm, _ in ARM_MODELS.values()}:
        checkpoints = [row for row in report["runs"] if row["arm"] == model_arm]
        if sorted(row["seed"] for row in checkpoints) != sorted(report["training_seeds"]):
            raise ValueError(f"Incomplete checkpoint set for {model_arm}")
        _MODELS[model_arm] = []
        for row in sorted(checkpoints, key=lambda row: row["seed"]):
            ckpt = torch.load(directory / row["checkpoint"], map_location="cpu", weights_only=True)
            if ckpt["rgb_enabled"] != model_arm.startswith("fused_") or ckpt["recurrent"] != model_arm.endswith("_gru"):
                raise ValueError(f"Checkpoint flags disagree with {model_arm}")
            model = build_torch_temporal_scene_model(ckpt["latent_dim"])
            model.load_state_dict(ckpt["state_dict"])
            _MODELS[model_arm].append(model.eval())


def _policy_trials(evaluator, spec, rgb, features, pools, arm):
    model_arm, history_mode = ARM_MODELS[arm]
    rgb_input = rgb if model_arm.startswith("fused_") else torch.zeros_like(rgb)
    models = _MODELS[model_arm]
    encodings = [model.encode(rgb_input, features) for model in models]
    trial_evidence = []
    trials = []
    for t, pool in enumerate(pools):
        history = trial_evidence[:]
        if history_mode == "shuffled":
            random.Random(f"{spec.env_seed}/{t}/shuffle").shuffle(history)
        progress = t / max(1, len(pools) - 1)
        clock = torch.full_like(pool[:, :1], progress)
        conditional = []
        for model, encoded in zip(models, encodings):
            state = model.initial_state(encoded)
            if history_mode != "none":
                for observed in history:
                    state = model.observe(encoded, state, *observed)
            mu, logvar = model.predict_physics(encoded.expand(len(pool), -1), state.expand(len(pool), -1), pool, clock)
            conditional.append(torch.special.ndtr(mu * torch.exp(-0.5 * logvar)))
        stage_predictions = torch.stack(conditional)
        # Average each checkpoint's joint probability rather than multiplying ensemble means.
        joint = stage_predictions.prod(dim=-1).mean(dim=0)
        index = int(joint.argmax())
        u = pool[index:index + 1]
        params = SkillParams.from_unit(u[0].tolist())
        result = evaluator.evaluate(AUTOBIO_HARD_7D_TASK_CONTEXT, params)
        executed = torch.tensor([[stage in result.executed_stages for stage in STAGES]])
        margins = torch.tensor([[result.stage_margins[stage] for stage in STAGES]], dtype=torch.float32)
        if result.runtime_error is None:
            trial_evidence.append((u, margins, executed))
        trials.append({
            "trial": t + 1, "pool_choice": index,
            "p_success_before": float(joint[index]),
            "p_stage_before": dict(zip((stage.value for stage in STAGES), stage_predictions[:, index].mean(dim=0).tolist())),
            "result": result.to_dict(),
        })
    return trials


@torch.inference_mode()
def _eval_layout(spec_raw: dict, asset: Path, autobio_dir: Path, budget: int, candidate_count: int) -> dict:
    spec = VirtualSceneSpec.from_dict(spec_raw, check_split_guard=True)
    with np.load(asset, allow_pickle=False) as data:
        rgb = torch.from_numpy(data["rgb"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        features = torch.from_numpy(data["features"]).unsqueeze(0)
    if not np.allclose(features[0].numpy(), spec.feature_vector(), atol=1e-4, rtol=0):
        raise ValueError(f"Scene feature mismatch for {spec.scene_id}")
    rng = random.Random(spec.env_seed)
    pools = [torch.tensor(sample_candidates(candidate_count, len(PARAM_NAMES), rng), dtype=torch.float32) for _ in range(budget)]
    evaluator = AutoBioMuJoCoEvaluator(autobio_dir, env_seed=spec.env_seed, variant=spec.variant, scene_spec=spec_raw)
    try:
        for field in ("source_pos_m", "target_pos_m"):
            if not np.allclose(getattr(spec, field), evaluator.scene_geometry[field], atol=1e-4, rtol=0):
                raise ValueError(f"Simulation geometry mismatch for {spec.scene_id}: {field}")
        arms = {arm: _policy_trials(evaluator, spec, rgb, features, pools, arm) for arm in ARM_MODELS}
    finally:
        evaluator.close()
    return {"scene_id": spec.scene_id, "env_seed": spec.env_seed, "variant": spec.variant, "arms": arms}


def _aggregate(layouts: list[dict]) -> dict:
    rows = {}
    for arm in ARM_MODELS:
        runs = [layout["arms"][arm] for layout in layouts]
        successes = [[trial for trial in run if trial["result"]["success"]] for run in runs]
        valid = [trial for run in runs for trial in run if trial["result"]["runtime_error"] is None]
        rows[arm] = {
            "successful_layouts": sum(bool(run) for run in successes),
            "first_success_trials": [run[0]["trial"] if run else None for run in successes],
            "mean_first_success_trial_with_failures_at_budget_plus_one": mean(run[0]["trial"] if run else len(trials) + 1 for run, trials in zip(successes, runs)),
            "budgeted_rollouts": sum(map(len, runs)),
            "runtime_errors": sum(map(len, runs)) - len(valid),
            "selected_rollout_brier": mean((t["p_success_before"] - t["result"]["success"]) ** 2 for t in valid) if valid else None,
        }
    for recurrent, comparators in (
        ("features_gru", ("features_static", "features_gru_empty", "features_gru_shuffled")),
        ("fused_gru", ("fused_static",)),
    ):
        comparisons = {}
        for comparator in comparators:
            pairs = [
                (a is not None, b is not None)
                for a, b in zip(rows[recurrent]["first_success_trials"], rows[comparator]["first_success_trials"])
            ]
            gru_only, comparator_only = pairs.count((True, False)), pairs.count((False, True))
            discordant = gru_only + comparator_only
            tail = sum(math.comb(discordant, i) for i in range(min(gru_only, comparator_only) + 1))
            comparisons[comparator] = {
                "gru_only": gru_only, "comparator_only": comparator_only,
                "mcnemar_exact_two_sided": min(1.0, 2 * tail / 2**discordant),
            }
        rows[recurrent]["paired_comparisons"] = comparisons
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--autobio-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--candidates", type=int, default=512)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--env-seeds", type=int, nargs="+")
    args = parser.parse_args()
    if min(args.budget, args.candidates, args.workers) < 1:
        parser.error("Budget, candidates, and workers must be positive")
    dataset, checkpoints, autobio_dir, out_dir = (path.resolve() for path in (
        args.dataset, args.checkpoints, args.autobio_dir, args.out_dir,
    ))
    manifest = json.loads((dataset / "manifest.json").read_text())
    training = json.loads((checkpoints / "report.json").read_text())
    with args.archive.open("rb") as stream:
        archive_hash = file_digest(stream, "sha256").hexdigest()
    source = {key: value for key, value in manifest.items() if key != "scenes"}
    if training["source"] != source or archive_hash != source["archived_physics_sha256"] or source["smoke"]:
        raise ValueError("Dataset, archive, and checkpoint training provenance must match the full split")
    sequences = load_sequences(args.archive)
    # Pick one scene per placement seed, independent of archived successes and model outcomes.
    by_seed = {}
    for entry in sorted(manifest["scenes"], key=lambda item: item["scene_id"]):
        if entry["split"] == "ood_test":
            by_seed.setdefault(entry["env_seed"], entry)
    selected = sorted(by_seed if args.env_seeds is None else set(args.env_seeds))
    if set(selected) - by_seed.keys():
        parser.error("All selected layout seeds must occur in the held-out split")
    jobs = []
    for seed in selected:
        entry = by_seed[seed]
        spec = sequences[entry["scene_id"]][0]["scene_spec"]
        jobs.append((spec, dataset / entry["asset"], autobio_dir, args.budget, args.candidates))
    del sequences
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with (out_dir / "layouts.jsonl").open("x") as stream, ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_load_models, initargs=(checkpoints, training),
    ) as pool:
        futures = [pool.submit(_eval_layout, *job) for job in jobs]
        for future in as_completed(futures):
            layout = future.result()
            results.append(layout)
            stream.write(json.dumps(layout, allow_nan=False) + "\n")
            stream.flush()
            print(f"{len(results)}/{len(jobs)} layouts: {layout['scene_id']}", flush=True)
    results.sort(key=lambda layout: layout["env_seed"])
    report = {
        "engine_versions": {package: version(package) for package in ("mujoco", "numpy", "torch")},
        "archive_sha256": archive_hash, "training_seeds": training["training_seeds"],
        "layout_count": len(results), "env_seeds": selected, "budget": args.budget, "human_budget": 0,
        "protocol": "Fresh reset MuJoCo trials, matched stratified candidate pools, greedy stage-conditional ensemble PoF",
        "candidates_per_round": args.candidates, "rows": _aggregate(results),
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(any(row["runtime_errors"] for row in report["rows"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
