"""Pair archived Stage II physics sequences with RGB and projected click labels."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import file_digest
import json
import multiprocessing as mp
from pathlib import Path
import random
import re

import numpy as np

from webar_bbo.autobio_evaluator import AutoBioMuJoCoEvaluator
from webar_bbo.virtual_space import (
    VirtualSceneSpec,
    compute_click_grounding_sample,
    render_virtual_scene_rgb,
)
from webar_bbo.vision_grounding import metadata_vector_from_sample

SPLITS = ("train", "val", "ood_test")
DATASET_VERSION = 1


def load_sequences(source: Path) -> dict[str, list[dict]]:
    sequences = defaultdict(list)
    seen_rollouts = set()
    layout_splits = {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key, rollout = row["scene_id"], row["rollout_id"]
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", key) or not re.fullmatch(r"r_[0-9]+", rollout):
                raise ValueError("Invalid archived scene or rollout identifier")
            if rollout in seen_rollouts:
                raise ValueError(f"Duplicate rollout identifier {rollout}")
            seen_rollouts.add(rollout)
            split, seed = row["split"], row["env_seed"]
            if split not in SPLITS or layout_splits.setdefault(seed, split) != split:
                raise ValueError(f"Invalid or overlapping layout split for {seed}")
            sequences[key].append(row)
    for key, rows in sequences.items():
        rows.sort(key=lambda row: int(row["rollout_id"][2:]))
        first = rows[0]
        if any(row["scene_spec"] != first["scene_spec"] or row["scene_feat"] != first["scene_feat"] for row in rows):
            raise ValueError(f"Scene geometry changed within sequence {key}")
        spec = VirtualSceneSpec.from_dict(first["scene_spec"], check_split_guard=True)
        if (spec.scene_id, spec.split, spec.env_seed) != (key, first["split"], first["env_seed"]):
            raise ValueError(f"Scene identifiers disagree for {key}")
    return dict(sequences)


def _prepare(job: tuple) -> dict:
    rows, out_dir, autobio_dir, image_size, n_clicks = job
    first = rows[0]
    spec = VirtualSceneSpec.from_dict(first["scene_spec"], check_split_guard=True)
    scene_id = spec.scene_id
    relative = f"scenes/{scene_id}.npz"
    path = out_dir / relative
    if not path.is_file():
        scene = replace(spec, camera=replace(spec.camera, width_px=image_size, height_px=image_size))
        evaluator = AutoBioMuJoCoEvaluator(
            autobio_dir=autobio_dir,
            env_seed=scene.env_seed,
            variant=scene.variant,
            collect_telemetry=False,
            scene_spec=scene.to_dict(),
        )
        try:
            for field in ("source_pos_m", "target_pos_m"):
                recorded = getattr(scene, field)
                restored = evaluator.scene_geometry[field]
                if not np.allclose(recorded, restored, atol=1e-4, rtol=0):
                    raise ValueError(f"Archive and reconstructed {field} differ in {scene_id}")
            rgb = render_virtual_scene_rgb(evaluator, scene)
        finally:
            evaluator.close()

        clicks = []
        rng = random.Random(scene_id)
        for _ in range(n_clicks * 8):
            sample = compute_click_grounding_sample(
                scene, rng.uniform(45, scene.tube.height_m * 1000 - 2),
                azimuth_surface_offset_rad=rng.uniform(-0.35, 0.35),
            )
            if sample is not None:
                clicks.append(sample)
            if len(clicks) == n_clicks:
                break
        if not clicks:
            raise ValueError(f"No valid projected click in {scene_id}")

        valid = np.asarray([row["eval_result"]["runtime_error"] is None for row in rows], dtype=bool)
        masks = np.asarray([row["targets"]["stage_masks"] for row in rows], dtype=bool) & valid[:, None]
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(
                stream, rgb=rgb, features=np.asarray(first["scene_feat"], dtype=np.float32),
                params=np.asarray([row["u"] for row in rows], dtype=np.float32),
                stages=masks,
                margin=np.asarray([row["targets"]["stage_margins"] for row in rows], dtype=np.float32),
                stage_pass=np.asarray([row["targets"]["stage_pass"] for row in rows], dtype=np.float32),
                success=np.asarray([row["targets"]["success"] for row in rows], dtype=np.float32),
                valid=valid,
                click_meta=np.asarray([metadata_vector_from_sample(click) for click in clicks], dtype=np.float32),
                click_targets=np.asarray([
                    [click["h_true_mm"], click["is_drifted"], click["abs_delta_click_mm"]]
                    for click in clicks
                ], dtype=np.float32),
            )
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as data:
        rendered_clicks = len(data["click_targets"])
    return {
        "scene_id": scene_id, "split": spec.split, "env_seed": spec.env_seed, "asset": relative,
        "rollout_ids": [row["rollout_id"] for row in rows],
        "sample_modes": [row["sample_mode"] for row in rows], "clicks": rendered_clicks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--autobio-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--clicks", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.image_size < 64 or min(args.clicks, args.workers) < 1:
        parser.error("Use positive click/worker counts and images at least 64px square")
    out_dir, autobio_dir = args.out_dir.resolve(), args.autobio_dir.resolve()
    (out_dir / "scenes").mkdir(parents=True, exist_ok=True)
    with args.archive.open("rb") as stream:
        provenance = {
            "version": DATASET_VERSION, "archived_physics_sha256": file_digest(stream, "sha256").hexdigest(),
            "image_size": args.image_size, "requested_clicks_per_scene": args.clicks,
            "smoke": args.smoke, "history": "Archived execution order of reset, stratified parameter trials",
            "rgb": "MuJoCo rerender of archived scene geometry",
            "clicks": "Projected analytic tube surface labels on the rerendered scene",
        }
    cache = out_dir / "source.json"
    if cache.is_file() and json.loads(cache.read_text()) != provenance:
        parser.error("Output directory already contains assets for another dataset configuration")
    cache.write_text(json.dumps(provenance, indent=2) + "\n")
    sequences = load_sequences(args.archive)
    jobs = []
    for split in SPLITS:
        seqs = sorted(
            [rows for rows in sequences.values() if rows[0]["split"] == split], key=lambda rows: rows[0]["scene_id"],
        )
        for rows in seqs[:2] if args.smoke else seqs:
            jobs.append((rows, out_dir, autobio_dir, args.image_size, args.clicks))
    if args.workers == 1:
        records = [_prepare(job) for job in jobs]
    else:
        records = []
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=16) as pool:
            for row in pool.imap_unordered(_prepare, jobs):
                records.append(row)
                if len(records) % 25 == 0:
                    print(f"Prepared {len(records)}/{len(jobs)} scenes", flush=True)
    records.sort(key=lambda row: row["scene_id"])
    report = {**provenance, "scenes": records}
    (out_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Prepared {len(records)} paired scenes and {sum(len(row['rollout_ids']) for row in records)} rollouts")


if __name__ == "__main__":
    main()
