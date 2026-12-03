#!/usr/bin/env python3
"""Recompute geometry overlap and selected archived contrasts from trial ledgers."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from audit_observation_matched_recovery import sign_flip


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rack_pair(scene):
    return tuple(round(value, 6) for key in ("source_pos_m", "target_pos_m") for value in scene[key])


def clustered_contrast(records):
    """Aggregate the paired outcome differences by seed and rack pair."""
    seeds = Counter()
    racks = Counter()
    for seed, rack, current, reference in records:
        difference = int(current) - int(reference)
        seeds[seed] += difference
        racks[rack] += difference
    return {
        "seed_clusters": len(seeds), "rack_pair_clusters": len(racks),
        "seed_sign_flip_p": sign_flip(list(seeds.values())),
        "rack_pair_sign_flip_p": sign_flip(list(racks.values())),
    }


def audit(root):
    attribution = root / "experiments/cumulative_tube_recovery/revision_20261126"
    recovery = root / "experiments/recovery_action_selection"
    original = read_jsonl(attribution / "pool_24/episodes.jsonl")
    additional = {
        row["env_seed"]: row["arms"]
        for row in read_jsonl(attribution / "table7_attribution/episodes_new_arms.jsonl")
    }
    archived = read_jsonl(recovery / "revision_20261128_v2_overlapping/episodes.jsonl")
    formal = read_jsonl(recovery / "revision_20261130_observation_matched/heldout/physical_pairs.jsonl")
    training_path = root / "experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/training_geometry.jsonl"
    if training_path.exists():
        training = read_jsonl(training_path)
    else:
        training = [
            row for row in read_jsonl(training_path.with_name("physics_rollouts.jsonl"))
            if row["split"] == "train"
        ]

    sources = {
        "eight_arm": (original, "physical_scene"), "five_arm": (archived, "physical_scene"),
        "matched": (formal, "physical_scene"), "physics_training": (training, "scene_spec"),
    }
    seeds = {name: {row["env_seed"] for row in records} for name, (records, _) in sources.items()}
    racks = {
        name: {rack_pair(row[field]) for row in records}
        for name, (records, field) in sources.items()
    }
    overlap = {
        f"{a}_vs_{b}": {"seeds": len(seeds[a] & seeds[b]), "rack_pairs": len(racks[a] & racks[b])}
        for i, a in enumerate(sources)
        for b in list(sources)[i + 1:]
    }
    contrasts = {}
    for name, comparator, treatment in (
        ("world_model", "stage_i_cylinder_no_wm", "stage_i_ii_cylinder_wm"),
        ("handcrafted_constraints", "stage_i_ii_cylinder_wm", "stage_i_ii_cylinder_wm_handcrafted"),
    ):
        records = []
        for row in original:
            seed = row["env_seed"]
            arms = {**row["arms"], **additional[seed]}
            records.append((
                seed, rack_pair(row["physical_scene"]),
                arms[treatment]["final_success"], arms[comparator]["final_success"],
            ))
        contrasts[name] = clustered_contrast(records)
    old_rule = {
        (row["env_seed"], row["regime"]): row for row in archived if row["arm"] == "stage_gated_rule"
    }
    qwen = [row for row in archived if row["arm"] == "full_policy"]
    for metric in ("first_action_correct", "final_success"):
        contrasts[f"archived_rule_vs_qwen_{metric}"] = clustered_contrast([
            (row["env_seed"], rack_pair(row["physical_scene"]),
             old_rule[(row["env_seed"], row["regime"])][metric], row[metric])
            for row in qwen
        ])
    return {
        "cohorts": {name: {"seeds": len(seeds[name]), "rack_pairs": len(racks[name])} for name in sources},
        "overlap": overlap,
        "archived_contrasts": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(audit(parser.parse_args().root), indent=2))
