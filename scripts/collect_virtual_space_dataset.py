"""Collect synchronized 3D virtual-workspace physics rollouts and domain-randomized vision grounding data."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
from typing import Any

from webar_bbo.autobio_evaluator import (
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AutoBioMuJoCoEvaluator,
)
from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES, SkillParams
from webar_bbo.virtual_space import (
    HELD_OUT_MULTILAYOUT_SEEDS,
    OOD_TEST_MIN_SEED,
    VirtualSceneSpec,
    assert_split_seed_valid,
    compute_click_grounding_sample,
    render_virtual_scene_rgb,
    sample_virtual_scene_spec,
)
from webar_bbo.world_model import extract_stage_targets


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "datasets" / "pilot_3k_2k"


_SAMPLE_MODES_20: tuple[str, ...] = (
    ("feasible_core",) * 7
    + ("lift_transport_cliff",) * 5
    + ("grasp_cliff",) * 4
    + ("uniform",) * 4
)


def _phys_to_u(name: str, val: float) -> float:
    lo, hi = PARAM_BOUNDS[name]
    return max(0.0, min(1.0, (float(val) - lo) / max(1e-9, hi - lo)))


def _sample_skill_u(rng: random.Random, mode: str, spec: VirtualSceneSpec) -> list[float]:
    """Stratified 7D sampling covering all 4 stages (feasible core, lift/transport cliffs, grasp cliff, uniform)."""
    bar_h = float(spec.barrier.height_m) if spec.barrier.enabled else 0.05
    if mode == "feasible_core":
        pre_lo = min(0.214, max(0.145, bar_h + 0.022))
        phys = {
            "grasp_height": rng.uniform(0.098, 0.116),
            "approach_offset": rng.uniform(0.042, 0.078),
            "grip_width": rng.uniform(0.012, 0.019),
            "lift_speed": rng.uniform(0.08, 0.22),
            "pre_place_height": rng.uniform(pre_lo, 0.220),
            "insert_speed": rng.uniform(0.06, 0.19),
            "release_height": rng.uniform(0.002, 0.014),
        }
        return [_phys_to_u(p, phys[p]) for p in PARAM_NAMES]
    if mode == "lift_transport_cliff":
        pre_lo = max(0.050, bar_h - 0.045)
        pre_hi = min(0.220, bar_h + 0.050)
        if pre_hi <= pre_lo:
            pre_hi = min(0.220, pre_lo + 0.020)
        phys = {
            "grasp_height": rng.uniform(0.098, 0.116),
            "approach_offset": rng.uniform(0.042, 0.075),
            "grip_width": rng.uniform(0.012, 0.019),
            "lift_speed": rng.uniform(0.08, 0.56),
            "pre_place_height": rng.uniform(pre_lo, pre_hi),
            "insert_speed": rng.uniform(0.06, 0.35),
            "release_height": rng.uniform(0.002, 0.025),
        }
        return [_phys_to_u(p, phys[p]) for p in PARAM_NAMES]
    if mode == "grasp_cliff":
        pre_lo = min(0.214, max(0.145, bar_h + 0.022))
        phys = {
            "grasp_height": rng.uniform(0.055, 0.138),
            "approach_offset": rng.uniform(0.030, 0.095),
            "grip_width": rng.uniform(0.012, 0.042),
            "lift_speed": rng.uniform(0.08, 0.24),
            "pre_place_height": rng.uniform(pre_lo, 0.220),
            "insert_speed": rng.uniform(0.06, 0.22),
            "release_height": rng.uniform(0.002, 0.016),
        }
        return [_phys_to_u(p, phys[p]) for p in PARAM_NAMES]
    return [rng.random() for _ in PARAM_NAMES]


def _run_physics_chunk(job: tuple[int, list[dict[str, Any]], str, int]) -> list[dict[str, Any]]:
    chunk_id, specs_raw, autobio_dir_str, seed_base = job
    autobio_dir = Path(autobio_dir_str).resolve()
    rng = random.Random(seed_base + chunk_id * 1009)
    ev_cache: dict[str, AutoBioMuJoCoEvaluator] = {}
    records: list[dict[str, Any]] = []

    try:
        for item in specs_raw:
            spec = VirtualSceneSpec.from_dict(item["scene_spec"], check_split_guard=True)
            # Key cache cleanly per unique scene_spec geometry
            ck = spec.scene_id
            ev = ev_cache.get(ck)
            if ev is None:
                # Keep memory small by closing the previous scene evaluator before building the next
                for old_ev in ev_cache.values():
                    old_ev.close()
                ev_cache.clear()
                gc.collect()
                ev = AutoBioMuJoCoEvaluator(
                    autobio_dir=autobio_dir,
                    env_seed=spec.env_seed,
                    variant=spec.variant,
                    collect_telemetry=True,
                    scene_spec=spec.to_dict(),
                )
                ev_cache[ck] = ev

            # Sync exact probed slot positions back onto spec metadata
            if ev.scene_geometry is not None:
                spec.source_pos_m = tuple(float(v) for v in ev.scene_geometry["source_pos_m"])  # type: ignore[assignment]
                spec.target_pos_m = tuple(float(v) for v in ev.scene_geometry["target_pos_m"])  # type: ignore[assignment]

            ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if spec.variant == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT
            mode = item["sample_mode"]
            u = _sample_skill_u(rng, mode, spec)
            params = SkillParams.from_unit(u)
            res = ev.evaluate(ctx, params, is_verification=False)
            tele = ev.last_telemetry
            res_dict = res.to_dict()
            targets = extract_stage_targets(res_dict, tele)
            records.append(
                {
                    "rollout_id": item["rollout_id"],
                    "scene_id": spec.scene_id,
                    "split": spec.split,
                    "env_seed": spec.env_seed,
                    "variant": spec.variant,
                    "sample_mode": mode,
                    "scene_spec": spec.to_dict(),
                    "scene_feat": spec.feature_vector(),
                    "u": [round(float(v), 6) for v in u],
                    "params": params.to_dict(),
                    "eval_result": res_dict,
                    "telemetry": tele,
                    "targets": targets,
                }
            )
    finally:
        for old_ev in ev_cache.values():
            old_ev.close()
        ev_cache.clear()
        gc.collect()
    return records


def _save_rgb_image(rgb: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image  # type: ignore[import-not-found]

        jpg_path = out_path.with_suffix(".jpg")
        Image.fromarray(rgb).save(jpg_path, quality=92)
        return jpg_path.name
    except ImportError:
        import numpy as np  # type: ignore[import-not-found]

        npy_path = out_path.with_suffix(".npy")
        np.save(npy_path, rgb)
        return npy_path.name


def _run_vision_chunk(job: tuple[int, list[dict[str, Any]], str, str, int]) -> list[dict[str, Any]]:
    chunk_id, specs_raw, autobio_dir_str, images_dir_str, seed_base = job
    autobio_dir = Path(autobio_dir_str).resolve()
    images_dir = Path(images_dir_str).resolve()
    rng = random.Random(seed_base + chunk_id * 2027)
    samples: list[dict[str, Any]] = []

    for item in specs_raw:
        spec = VirtualSceneSpec.from_dict(item["scene_spec"], check_split_guard=True)
        ev = AutoBioMuJoCoEvaluator(
            autobio_dir=autobio_dir,
            env_seed=spec.env_seed,
            variant=spec.variant,
            collect_telemetry=False,
            scene_spec=spec.to_dict(),
        )
        try:
            if ev.scene_geometry is not None:
                spec.source_pos_m = tuple(float(v) for v in ev.scene_geometry["source_pos_m"])  # type: ignore[assignment]
                spec.target_pos_m = tuple(float(v) for v in ev.scene_geometry["target_pos_m"])  # type: ignore[assignment]

            rgb = render_virtual_scene_rgb(ev, spec)
        finally:
            ev.close()
            del ev
            gc.collect()
        fname = _save_rgb_image(rgb, images_dir / spec.scene_id)
        rel_img = f"images/{fname}"

        for k in range(int(item["clicks_per_image"])):
            h_true = rng.uniform(52.0, 134.0)
            az_off = rng.uniform(-0.35, 0.35)
            click_info = compute_click_grounding_sample(
                spec,
                target_h_true_mm=h_true,
                azimuth_surface_offset_rad=az_off,
            )
            if click_info is None:
                continue
            samples.append(
                {
                    "sample_id": f"{spec.scene_id}_c{k}",
                    "scene_id": spec.scene_id,
                    "split": spec.split,
                    "env_seed": spec.env_seed,
                    "image_relpath": rel_img,
                    "width_px": spec.camera.width_px,
                    "height_px": spec.camera.height_px,
                    "scene_feat": spec.feature_vector(),
                    **click_info,
                }
            )
    return samples


def _build_split_plan(total: int, rng: random.Random) -> list[str]:
    splits: list[str] = []
    for i in range(total):
        r = i / max(1, total)
        if r < 0.80:
            splits.append("train")
        elif r < 0.90:
            splits.append("val")
        else:
            splits.append("ood_test")
    rng.shuffle(splits)
    return splits


def _load_and_sanitize_jsonl(path: Path, id_key: str) -> tuple[list[dict[str, Any]], int]:
    """Load valid unique records from a JSONL file, rewriting cleanly if corrupt/duplicate lines are dropped."""
    if not path.is_file():
        return ([], 0)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    dropped = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1
                continue
            if not isinstance(rec, dict) or id_key not in rec or rec[id_key] is None:
                dropped += 1
                continue
            rid = str(rec[id_key])
            if rid in seen_ids:
                dropped += 1
                continue
            seen_ids.add(rid)
            records.append(rec)
    if dropped > 0:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as out_fh:
            for rec in records:
                out_fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            out_fh.flush()
        os.replace(tmp_path, path)
    return (records, dropped)


def _make_executor(max_workers: int, max_tasks_per_child: int) -> ProcessPoolExecutor:
    """Create a worker pool with spawn+recycling when max_tasks_per_child > 0 to bound MuJoCo RSS."""
    if max_tasks_per_child > 0:
        return ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
            max_tasks_per_child=int(max_tasks_per_child),
        )
    return ProcessPoolExecutor(max_workers=max_workers)


def _accumulate_physics_record(
    r: dict[str, Any],
    failed_counts: dict[str, int],
    exec_counts: dict[str, int],
    train_val_seeds: set[int],
    success_counter: list[int],
    err_counter: list[int],
) -> None:
    ev = r["eval_result"]
    if ev["success"]:
        success_counter[0] += 1
    if ev["runtime_error"] is not None:
        err_counter[0] += 1
    fs = ev.get("failed_stage")
    if fs:
        failed_counts[fs] = failed_counts.get(fs, 0) + 1
    for st in ev.get("executed_stages") or ():
        exec_counts[st] = exec_counts.get(st, 0) + 1
    if r["split"] in ("train", "val"):
        train_val_seeds.add(int(r["env_seed"]))


def _flush_physics_batch(
    fh: Any,
    records: list[dict[str, Any]],
    failed_counts: dict[str, int],
    exec_counts: dict[str, int],
    train_val_seeds: set[int],
    success_counter: list[int],
    err_counter: list[int],
) -> None:
    for r in records:
        fh.write(json.dumps(r, ensure_ascii=True) + "\n")
        _accumulate_physics_record(r, failed_counts, exec_counts, train_val_seeds, success_counter, err_counter)
    fh.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Stage II 3D virtual space datasets.")
    parser.add_argument("--physics-rollouts", type=int, default=3000)
    parser.add_argument("--vision-images", type=int, default=800, help="Unique 3D rendered views (~3 clicks/image -> ~2,400 samples)")
    parser.add_argument("--clicks-per-image", type=int, default=3)
    parser.add_argument("--rollouts-per-scene", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--vision-workers", type=int, default=2)
    parser.add_argument(
        "--max-tasks-per-child",
        type=int,
        default=2,
        help="Recycle worker processes after N tasks using spawn context to bound RSS (0 disables).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing JSONL outputs in --out-dir, skipping already-completed rollout_ids/scene_ids.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--smoke", action="store_true", help="Tiny quick smoke collection (8 rollouts, 4 images)")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    autobio_dir = args.autobio_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    n_rollouts = 8 if args.smoke else int(args.physics_rollouts)
    n_images = 4 if args.smoke else int(args.vision_images)
    clicks_per_img = 2 if args.smoke else int(args.clicks_per_image)
    rps = 2 if args.smoke else int(args.rollouts_per_scene)
    workers = 1 if args.smoke else max(1, int(args.workers))
    vis_workers = 1 if args.smoke else max(1, int(args.vision_workers))

    rng = random.Random(args.seed)
    n_phys_scenes = max(1, (n_rollouts + rps - 1) // rps)
    phys_splits = _build_split_plan(n_phys_scenes, rng)
    phys_scene_batches: list[list[dict[str, Any]]] = []
    rollout_idx = 0
    for s_idx, sp in enumerate(phys_splits):
        spec = sample_virtual_scene_spec(sp, rng, scene_idx=s_idx, width_px=args.image_size, height_px=args.image_size)
        assert_split_seed_valid(spec.split, spec.env_seed)
        scene_items: list[dict[str, Any]] = []
        for k in range(rps):
            if rollout_idx >= n_rollouts:
                break
            mode = _SAMPLE_MODES_20[(rollout_idx * 7 + k * 3) % len(_SAMPLE_MODES_20)]
            scene_items.append(
                {
                    "rollout_id": f"r_{rollout_idx:06d}",
                    "sample_mode": mode,
                    "scene_spec": spec.to_dict(),
                }
            )
            rollout_idx += 1
        if scene_items:
            phys_scene_batches.append(scene_items)

    # Group 2-3 scenes per future so worker memory stays small and progress streams steadily
    scenes_per_job = 1 if args.smoke else 2
    phys_jobs: list[tuple[int, list[dict[str, Any]], str, int]] = []
    for job_idx in range(0, len(phys_scene_batches), scenes_per_job):
        flat = [it for batch in phys_scene_batches[job_idx : job_idx + scenes_per_job] for it in batch]
        phys_jobs.append((len(phys_jobs), flat, str(autobio_dir), args.seed))

    failed_stage_counts: dict[str, int] = {"grasp": 0, "lift": 0, "transport": 0, "insert": 0}
    executed_stage_counts: dict[str, int] = {"grasp": 0, "lift": 0, "transport": 0, "insert": 0}
    train_val_seeds: set[int] = set()
    phys_total = 0
    phys_succ = [0]
    phys_err = [0]

    phys_path = out_dir / "physics_rollouts.jsonl"
    phys_mode = "w"
    if args.resume:
        existing_phys, phys_dropped = _load_and_sanitize_jsonl(phys_path, "rollout_id")
        done_rollout_ids: set[str] = set()
        for rec in existing_phys:
            phys_total += 1
            done_rollout_ids.add(str(rec["rollout_id"]))
            _accumulate_physics_record(
                rec, failed_stage_counts, executed_stage_counts, train_val_seeds, phys_succ, phys_err
            )
        filtered_phys_jobs: list[tuple[int, list[dict[str, Any]], str, int]] = []
        for chunk_id, flat, autobio_str, seed_base in phys_jobs:
            rem = [it for it in flat if str(it["rollout_id"]) not in done_rollout_ids]
            if rem:
                filtered_phys_jobs.append((chunk_id, rem, autobio_str, seed_base))
        phys_jobs = filtered_phys_jobs
        phys_mode = "a"
        rem_rollouts = sum(len(j[1]) for j in phys_jobs)
        print(
            f"[resume] physics loaded={phys_total} dropped={phys_dropped} remaining_jobs={len(phys_jobs)} remaining_rollouts={rem_rollouts}",
            flush=True,
        )

    with phys_path.open(phys_mode, encoding="utf-8") as fh:
        if n_rollouts > 0 and phys_jobs:
            if workers == 1:
                for job in phys_jobs:
                    res_list = _run_physics_chunk(job)
                    phys_total += len(res_list)
                    _flush_physics_batch(
                        fh, res_list, failed_stage_counts, executed_stage_counts, train_val_seeds, phys_succ, phys_err
                    )
                    print(
                        f"[physics] {phys_total}/{n_rollouts} | succ={phys_succ[0]} | errs={phys_err[0]} | fails={failed_stage_counts}",
                        flush=True,
                    )
            else:
                with _make_executor(workers, int(args.max_tasks_per_child)) as pool:
                    futures = [pool.submit(_run_physics_chunk, job) for job in phys_jobs]
                    for fut in as_completed(futures):
                        res_list = fut.result()
                        phys_total += len(res_list)
                        _flush_physics_batch(
                            fh,
                            res_list,
                            failed_stage_counts,
                            executed_stage_counts,
                            train_val_seeds,
                            phys_succ,
                            phys_err,
                        )
                        print(
                            f"[physics] {phys_total}/{n_rollouts} | succ={phys_succ[0]} | errs={phys_err[0]} | fails={failed_stage_counts}",
                            flush=True,
                        )

    vis_splits = _build_split_plan(n_images, rng)
    vis_items: list[dict[str, Any]] = []
    for i, sp in enumerate(vis_splits):
        spec = sample_virtual_scene_spec(sp, rng, scene_idx=10000 + i, width_px=args.image_size, height_px=args.image_size)
        vis_items.append({"scene_spec": spec.to_dict(), "clicks_per_image": clicks_per_img})

    vis_per_job = 1 if args.smoke else 8
    vis_jobs: list[tuple[int, list[dict[str, Any]], str, str, int]] = []
    for j in range(0, len(vis_items), vis_per_job):
        vis_jobs.append((len(vis_jobs), vis_items[j : j + vis_per_job], str(autobio_dir), str(images_dir), args.seed + 5000))

    vis_total = 0
    vis_drifted = 0
    vis_low_pnp_fn = 0
    vis_imgs_done = 0
    vis_path = out_dir / "vision_samples.jsonl"
    vis_mode = "w"

    def _record_vision_stats(s: dict[str, Any]) -> None:
        nonlocal vis_total, vis_drifted, vis_low_pnp_fn
        vis_total += 1
        if s["is_drifted"]:
            vis_drifted += 1
        if s["is_low_pnp_fn"] if "is_low_pnp_fn" in s else s["is_low_residual_fn"]:
            vis_low_pnp_fn += 1
        if s["split"] in ("train", "val"):
            train_val_seeds.add(int(s["env_seed"]))

    if args.resume:
        existing_vis, vis_dropped = _load_and_sanitize_jsonl(vis_path, "sample_id")
        done_vis_scenes: set[str] = set()
        for s in existing_vis:
            _record_vision_stats(s)
            done_vis_scenes.add(str(s["scene_id"]))
        vis_imgs_done = len(done_vis_scenes)
        filtered_vis_jobs: list[tuple[int, list[dict[str, Any]], str, str, int]] = []
        for chunk_id, batch, autobio_str, images_str, seed_base in vis_jobs:
            rem = [it for it in batch if str(it["scene_spec"]["scene_id"]) not in done_vis_scenes]
            if rem:
                filtered_vis_jobs.append((chunk_id, rem, autobio_str, images_str, seed_base))
        vis_jobs = filtered_vis_jobs
        vis_mode = "a"
        print(
            f"[resume] vision loaded_samples={vis_total} loaded_scenes={vis_imgs_done} dropped={vis_dropped} remaining_jobs={len(vis_jobs)}",
            flush=True,
        )

    with vis_path.open(vis_mode, encoding="utf-8") as fh:
        def _flush_vis(batch_samples: list[dict[str, Any]]) -> None:
            for s in batch_samples:
                fh.write(json.dumps(s, ensure_ascii=True) + "\n")
                _record_vision_stats(s)
            fh.flush()

        if n_images > 0 and vis_jobs:
            if vis_workers == 1:
                for job in vis_jobs:
                    res_list = _run_vision_chunk(job)
                    vis_imgs_done += len(job[1])
                    _flush_vis(res_list)
                    print(f"[vision] imgs={vis_imgs_done}/{n_images} | samples={vis_total}", flush=True)
            else:
                with _make_executor(vis_workers, int(args.max_tasks_per_child)) as pool:
                    fut_map = {pool.submit(_run_vision_chunk, job): len(job[1]) for job in vis_jobs}
                    for fut in as_completed(fut_map):
                        vis_imgs_done += fut_map[fut]
                        _flush_vis(fut.result())
                        print(f"[vision] imgs={vis_imgs_done}/{n_images} | samples={vis_total}", flush=True)

    # Manifest & strict leakage check summary
    leakage = sorted((train_val_seeds & HELD_OUT_MULTILAYOUT_SEEDS) | {s for s in train_val_seeds if s >= OOD_TEST_MIN_SEED})
    manifest = {
        "out_dir": str(out_dir),
        "physics_rollouts": phys_total,
        "physics_successes": phys_succ[0],
        "physics_runtime_errors": phys_err[0],
        "physics_failed_stages": failed_stage_counts,
        "physics_executed_stage_counts": executed_stage_counts,
        "vision_samples": vis_total,
        "vision_drifted": vis_drifted,
        "vision_low_pnp_fn": vis_low_pnp_fn,
        "ood_leakage_seeds": leakage,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
