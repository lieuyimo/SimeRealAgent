#!/usr/bin/env python3
"""Capture an AutoBio CPU rollout and replay its controls in batched MJWarp worlds."""

import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np


STATE_FIELDS = (
    "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "mocap_pos", "mocap_quat",
    "eq_active", "qfrc_applied", "xfrc_applied", "time",
)
MODEL_FIELDS = ("body_mass", "body_inertia", "geom_friction", "geom_priority")
TUBE_BODY = "2/centrifuge_50ml_screw_body"
TUBE_CAP = "1/centrifuge_50ml_screw_cap"
THREAD_GEOMS = {"1/nut", "2/bolt"}


def transfer_xml(expert, mujoco, start, rigid_tube):
    """Build a portable scene, optionally treating the threaded tube as rigid."""
    model = expert.model
    xml = ET.fromstring(expert.spec.to_xml())
    for parent in xml.iter("default"):
        empty_classes = set()
        for child in parent.findall("default"):
            if len(child) or set(child.attrib) != {"class"}:
                continue
            name = child.get("class")
            if name in empty_classes:
                parent.remove(child)
            empty_classes.add(name)
    extension = xml.find("extension")
    if extension is None:
        return ET.tostring(xml, encoding="unicode"), []
    if {element.get("plugin") for element in extension} != {"mjlab.sdf.thread"}:
        raise ValueError("Expected only the AutoBio thread plugin")
    if not rigid_tube:
        raise ValueError("Exact AutoBio uses active custom SDF contacts. Pass --rigid-tube to benchmark the explicit approximation.")
    removed = []
    for geom in xml.iter("geom"):
        plugin = geom.find("plugin")
        if plugin is None:
            continue
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom.get("name"))
        if (
            geom.get("type") != "sdf" or geom.get("name") not in THREAD_GEOMS or geom_id < 0
            or model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]
        ):
            raise ValueError(f"Unexpected AutoBio thread geometry: {geom.get('name')}")
        removed.append(geom.get("name"))
        geom.remove(plugin)
        geom.attrib.pop("mesh", None)
        geom.attrib.update(type="sphere", size="0.001", mass="0")
    for asset in xml.findall("asset"):
        for mesh in asset.findall("mesh"):
            if mesh.find("plugin") is not None:
                asset.remove(mesh)
    xml.remove(extension)
    contacts = xml.find("contact")
    pairs = [pair for pair in contacts.findall("pair") if THREAD_GEOMS.intersection((pair.get("geom1"), pair.get("geom2")))]
    if {frozenset((pair.get("geom1"), pair.get("geom2"))) for pair in pairs} != {
        frozenset(("1/nut", "2/bolt")), frozenset(("1/nut", "2/body_cyl"))
    }:
        raise ValueError("Unexpected thread contact pairs in AutoBio scene")
    for pair in pairs:
        contacts.remove(pair)

    data = restore_data(mujoco, model, {f"start_{key}": value for key, value in start.items()})
    inv_pos, pos = np.empty(3), np.empty(3)
    inv_quat, quat = np.empty(4), np.empty(4)
    cap, body = model.body(TUBE_CAP).id, model.body(TUBE_BODY).id
    mujoco.mju_negPose(inv_pos, inv_quat, data.xpos[cap], data.xquat[cap])
    mujoco.mju_mulPose(pos, quat, inv_pos, inv_quat, data.xpos[body], data.xquat[body])
    ET.SubElement(
        xml.find("equality"), "weld", name="webar_rigid_tube_proxy", body1=TUBE_CAP, body2=TUBE_BODY,
        relpose=" ".join(map(str, np.concatenate((pos, quat)))), solref="0.006 1",
    )
    if any(element.tag == "plugin" for element in xml.iter()):
        raise ValueError("Unrecognized plugin reference remains in the exported model")
    return ET.tostring(xml, encoding="unicode"), removed


def capture(args):
    from webar_bbo.autobio_evaluator import (
        AUTOBIO_7D_TASK_CONTEXT,
        AUTOBIO_HARD_7D_TASK_CONTEXT,
        AutoBioMuJoCoEvaluator,
    )
    from webar_bbo.protocol import SkillParams

    target = args.directory.resolve()
    target.mkdir(parents=True, exist_ok=False)
    directory = args.autobio_dir.resolve()
    hard = args.variant == "cluttered_wet"
    params = (
        SkillParams(0.112, 0.055, 0.015, 0.14, 0.205, 0.12, 0.002) if hard
        else SkillParams(0.105, 0.065, 0.020, 0.25, 0.110, 0.20, 0.004)
    )
    evaluator = AutoBioMuJoCoEvaluator(directory, args.seed, args.variant, collect_telemetry=True)
    expert = evaluator._expert
    model, data, mujoco = expert.model, expert.data, evaluator._mujoco
    start = {}
    controls, qpos, stages = [], [], []
    step = expert.manager.step

    def record_step():
        if args.phase != "all" and expert._tele_stage != args.phase:
            step()
            return
        if not controls:
            start.update((name, np.array(getattr(data, name))) for name in STATE_FIELDS)
        controls.append(data.ctrl.copy())
        stages.append(expert._tele_stage)
        step()
        qpos.append(data.qpos.copy())

    try:
        expert.manager.step = record_step
        context = AUTOBIO_HARD_7D_TASK_CONTEXT if hard else AUTOBIO_7D_TASK_CONTEXT
        result = evaluator.evaluate(context, params)
        if result.runtime_error or not qpos:
            raise RuntimeError(f"The CPU rollout did not record usable controls: {result.runtime_error}")
        xml, replaced = transfer_xml(expert, mujoco, start, args.rigid_tube)
        (target / "scene.xml").write_text(xml, encoding="utf-8")
        np.savez_compressed(
            target / "trace.npz", controls=controls, captured_qpos=qpos, stages=stages,
            **{f"start_{key}": value for key, value in start.items()},
            **{f"model_{key}": getattr(model, key) for key in MODEL_FIELDS},
        )
        tube_start = model.joint("centrifuge_50ml_screw_body").qposadr.item()
        manifest = {
            "mujoco": mujoco.__version__, "seed": args.seed, "variant": args.variant, "phase": args.phase,
            "cpu_rollout": result.to_dict(), "steps": len(controls), "tube_qpos_address": tube_start,
            "target_xyz_m": expert.tube_end_pos.tolist(), "rigid_tube_proxy": bool(replaced),
            "replaced_thread_geoms": replaced,
            "dimensions": {name: getattr(model, name) for name in ("nq", "nv", "nu", "ngeom")},
        }
        (target / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: manifest[key] for key in ("variant", "seed", "steps", "replaced_thread_geoms")}))
    finally:
        expert.manager.step = step
        evaluator.close()


def restore_data(mujoco, model, trace):
    data = mujoco.MjData(model)
    for name in STATE_FIELDS:
        value = trace[f"start_{name}"]
        if name == "time":
            data.time = float(value)
        elif name == "eq_active" and len(data.eq_active) >= len(value):
            data.eq_active[:len(value)] = value
        else:
            getattr(data, name)[:] = value
    mujoco.mj_forward(model, data)
    data.qacc_warmstart[:] = trace["start_qacc_warmstart"]
    return data


def run_cpu(mujoco, model, trace):
    data = restore_data(mujoco, model, trace)
    states = np.empty_like(trace["captured_qpos"])
    previous_time = float(data.time)
    time_resets = 0
    started = time.perf_counter()
    for i, control in enumerate(trace["controls"]):
        data.ctrl[:] = control
        mujoco.mj_step(model, data)
        states[i] = data.qpos
        time_resets += int(data.time <= previous_time)
        previous_time = float(data.time)
    return states, time.perf_counter() - started, time_resets


def run_gpu(mujoco, model, trace, worlds, device, checkpoints, nconmax, njmax):
    import mujoco_warp as mjw
    import warp as wp

    @wp.kernel
    def load_control(controls: wp.array2d(dtype=float), index: wp.array(dtype=int), target: wp.array2d(dtype=float)):
        world, actuator = wp.tid()
        target[world, actuator] = controls[index[0], actuator]

    @wp.kernel
    def advance(index: wp.array(dtype=int)):
        index[0] += 1

    @wp.kernel
    def record_overflow(current: wp.array(dtype=int), recorded: wp.array(dtype=int)):
        world = wp.tid()
        recorded[world] = recorded[world] | current[world]

    with wp.ScopedDevice(device):
        model_gpu = mjw.put_model(model)
        data_gpu = mjw.put_data(
            model, restore_data(mujoco, model, trace),
            nworld=worlds, nconmax=nconmax, njmax=njmax,
        )
        model_gpu.opt.warn_overflow = 0
        controls = wp.array(trace["controls"], dtype=wp.float32)
        index = wp.zeros(1, dtype=wp.int32)
        overflow_bits = wp.zeros(worlds, dtype=wp.int32)
        with wp.ScopedCapture() as capture_graph:
            wp.launch(load_control, (worlds, model.nu), [controls, index, data_gpu.ctrl])
            mjw.step(model_gpu, data_gpu)
            wp.launch(record_overflow, worlds, [data_gpu.overflow, overflow_bits])
            wp.launch(advance, 1, [index])
        wp.synchronize_device()

        snapshots = {}
        elapsed = 0.0
        previous_step = 0
        max_time_error = 0.0
        start_time = float(trace["start_time"])
        for step in checkpoints:
            started = time.perf_counter()
            for _ in range(previous_step, step):
                wp.capture_launch(capture_graph.graph)
            wp.synchronize_device()
            elapsed += time.perf_counter() - started
            snapshots[step] = data_gpu.qpos.numpy()
            expected_time = start_time + step * model.opt.timestep
            max_time_error = max(max_time_error, float(np.max(np.abs(data_gpu.time.numpy() - expected_time))))
            previous_step = step
        return snapshots, elapsed, max_time_error, overflow_bits.numpy()


def tube_end_state(qpos, address, manifest):
    tube_xyz = qpos[address:address + 3]
    _, qx, qy, _ = qpos[address + 3:address + 7]
    tilt = float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0))))
    horizontal = float(np.linalg.norm(tube_xyz[:2] - manifest["target_xyz_m"][:2]))
    horizontal_limit, tilt_limit = (0.004, 3.0) if manifest["variant"] == "cluttered_wet" else (0.015, 5.0)
    return {
        "xyz_m": tube_xyz.tolist(),
        "horizontal_error_mm": 1000 * horizontal,
        "tilt_deg": tilt,
        "in_target_pose": bool(horizontal < horizontal_limit and 0.829 < tube_xyz[2] < 0.831 and tilt < tilt_limit),
    }


def replay(args):
    import mujoco

    directory = args.directory.resolve()
    scene = (directory / "scene.xml").read_text(encoding="utf-8")
    manifest = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
    asset_root = args.autobio_dir.resolve() / "assets"
    asset_files = {element.get("file") for element in ET.fromstring(scene).iter() if element.get("file")}
    assets = {name: (asset_root / name).read_bytes() for name in sorted(asset_files)}
    with np.load(directory / "trace.npz") as archive:
        trace = dict(archive)
    model = mujoco.MjModel.from_xml_string(scene, assets=assets)
    if any(getattr(model, key) != size for key, size in manifest["dimensions"].items()):
        raise ValueError("Compiled model dimensions differ from the captured AutoBio model")
    if model.joint("centrifuge_50ml_screw_body").qposadr.item() != manifest["tube_qpos_address"]:
        raise ValueError("Tube joint address changed during model export")
    for name in MODEL_FIELDS:
        getattr(model, name)[:] = trace[f"model_{name}"]
    mujoco.mj_setConst(model, mujoco.MjData(model))

    cpu, cpu_seconds, cpu_time_resets = run_cpu(mujoco, model, trace)
    steps = len(cpu)
    address = manifest["tube_qpos_address"]
    tube = slice(address, address + 3)
    captured_tube = trace["captured_qpos"][:, tube]
    proxy_errors = 1000 * np.linalg.norm(cpu[:, tube] - captured_tube, axis=1)
    boundaries = np.flatnonzero(trace["stages"][1:] != trace["stages"][:-1]) + 1
    checkpoints = sorted({*boundaries.tolist(), *range(50, steps, 50), steps})
    report = {
        "variant": manifest["variant"], "seed": manifest["seed"], "steps": steps,
        "phase": manifest.get("phase", "all"), "rigid_tube_proxy": manifest["rigid_tube_proxy"],
        "source_mujoco": manifest["mujoco"], "replay_mujoco": mujoco.__version__,
        "replay_cpu_seconds": cpu_seconds, "portable_cpu_time_resets": cpu_time_resets,
        "warp_nconmax": args.nconmax, "warp_njmax": args.njmax,
        "source_rollout_success": manifest["cpu_rollout"]["success"],
        "source_rollout_failed_stage": manifest["cpu_rollout"]["failed_stage"],
        "source_final_tube": tube_end_state(trace["captured_qpos"][-1], address, manifest),
        "portable_cpu_final_tube": tube_end_state(cpu[-1], address, manifest),
        "portable_cpu_vs_source_max_tube_error_mm": float(proxy_errors.max()),
        "portable_cpu_vs_source_final_tube_error_mm": float(proxy_errors[-1]),
        "portable_cpu_vs_source_stage_max_mm": {
            stage: float(proxy_errors[trace["stages"] == stage].max())
            for stage in dict.fromkeys(trace["stages"])
        },
        "gpu": [],
    }
    for worlds in args.worlds:
        samples, seconds, max_time_error, overflow_bits = run_gpu(
            mujoco, model, trace, worlds, args.device, checkpoints, args.nconmax, args.njmax,
        )
        finite = bool(all(np.isfinite(values).all() for values in samples.values()))
        overflow_worlds = int(np.count_nonzero(overflow_bits))
        errors = [
            float(np.max(np.linalg.norm(values[:, tube] - cpu[step - 1, tube], axis=1)))
            for step, values in samples.items()
        ] if finite and not cpu_time_resets and not overflow_worlds else []
        report["gpu"].append({
            "worlds": worlds, "seconds": seconds, "physics_steps_per_second": steps * worlds / seconds,
            "all_sampled_states_finite": finite, "worlds_with_overflow": overflow_worlds,
            "combined_overflow_flags": int(np.bitwise_or.reduce(overflow_bits)),
            "max_simulation_clock_error_s": max_time_error,
            "max_sampled_tube_error_mm": 1000 * max(errors) if errors else None,
            "final_tube_error_mm": 1000 * errors[-1] if errors else None,
            "final_tube": tube_end_state(samples[steps][0], address, manifest) if finite else None,
            "max_final_world_spread_mm": 1000 * float(np.max(np.linalg.norm(samples[steps][:, tube] - samples[steps][0, tube], axis=1))) if finite else None,
        })
    (directory / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    capture_parser = modes.add_parser("capture")
    capture_parser.add_argument("--seed", type=int, default=0)
    capture_parser.add_argument("--variant", choices=("nominal", "cluttered_wet"), default="nominal")
    capture_parser.add_argument("--phase", choices=("all", "grasp", "lift", "transport", "insert"), default="all")
    capture_parser.add_argument("--rigid-tube", action="store_true", help="Replace the two internal thread contact pairs with a weld")
    replay_parser = modes.add_parser("replay")
    replay_parser.add_argument("--worlds", type=int, nargs="*", default=(1, 32))
    replay_parser.add_argument("--device", default="cuda:0")
    replay_parser.add_argument("--nconmax", type=int, default=256)
    replay_parser.add_argument("--njmax", type=int, default=1024)
    for mode in (capture_parser, replay_parser):
        mode.add_argument("--autobio-dir", required=True, type=Path)
        mode.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args)
    else:
        if min(args.nconmax, args.njmax, *args.worlds) < 1:
            parser.error("World counts and buffer capacities must be positive")
        replay(args)


if __name__ == "__main__":
    main()
