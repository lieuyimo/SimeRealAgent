"""One unassisted one-second trial at the swept seat on the stock Warp scene."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from audit_window_limits import audit_window
from collect_post_release import RslRlVecEnvWrapper, SubstepCapture, make_environment
from score_official import score_official
from score_post_release import Frame, StableWindow, read_reference


def contact_gap(pairs, distances, tube_ids):
    relevant = np.isin(pairs, tube_ids).any(axis=1)
    return float(distances[relevant].min()) if relevant.any() else None


def run(args):
    raw, seats, revision = make_environment(args, num_envs=1)
    try:
        RslRlVecEnvWrapper(raw).reset()
        hole = tuple(raw.xhand_tube_insert_target_indices[0].tolist())
        reference = read_reference(seats, hole)
        if hole != (2, 0) or reference is None:
            raise ValueError(f'Expected the verified original smoke hole (2, 0), got {hole}')
        capture = SubstepCapture(raw, seats)
        model = raw.sim.mj_model
        data = raw.sim.data
        wp_data = raw.sim.wp_data
        joint = model.body_jntadr[capture.tube]
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('Tube root is not a free joint')
        start = model.jnt_qposadr[joint]
        p_R = np.asarray((*reference.xy_m, reference.z_m))
        t_WR = data.xpos[0, capture.rack].cpu().numpy().astype(float)
        R_WR = data.xmat[0, capture.rack].cpu().numpy().astype(float)
        official = raw.xhand_tube_insert_target_tube_pose_w[0, :3].cpu().numpy().astype(float)
        if not np.allclose(R_WR[:, 2], (0, 0, 1), rtol=0, atol=np.finfo(np.float32).eps):
            raise ValueError('Rack local Z does not match the swept insertion direction')
        target_w = t_WR + R_WR @ p_R
        round_trip = R_WR.T @ (target_w - t_WR)
        official_r = R_WR.T @ (official - t_WR)
        official_round_trip = t_WR + R_WR @ official_r

        cpu = mujoco.MjData(model)
        for name in ('qpos', 'mocap_pos', 'mocap_quat', 'ctrl'):
            getattr(cpu, name)[:] = getattr(data, name)[0].cpu().numpy()
        candidate = target_w.astype(np.float32)
        candidate[2] = np.nextafter(candidate[2], np.float32(np.inf))
        data.qvel.zero_()
        for attempts in range(1, 65):
            qpos = np.r_[candidate, (1, 0, 0, 0)]
            cpu.qpos[start:start + 7] = qpos
            mujoco.mj_forward(model, cpu)
            cpu_gap = contact_gap(cpu.contact.geom, cpu.contact.dist, capture.tube_ids)
            data.qpos[0, start:start + 7] = torch.as_tensor(qpos, dtype=data.qpos.dtype, device=raw.device)
            wp.to_torch(wp_data.qacc_warmstart).zero_()
            raw.sim.forward()
            ncon = int(wp.to_torch(wp_data.nacon)[0])
            if ncon >= wp_data.naconmax:
                raise RuntimeError('Contact buffer saturated during oracle initialization')
            gpu_pairs = wp.to_torch(wp_data.contact.geom)[:ncon].cpu().numpy()
            gpu_gap = contact_gap(gpu_pairs, wp.to_torch(wp_data.contact.dist)[:ncon].cpu().numpy(),
                                  capture.tube_ids)
            if (cpu_gap is None or cpu_gap >= 0) and (gpu_gap is None or gpu_gap >= 0):
                if (np.isin(gpu_pairs, capture.tube_ids).any(axis=1)
                        & np.isin(gpu_pairs, capture.hand_ids).any(axis=1)).any():
                    raise RuntimeError('Tube is initially in contact with the hand')
                break
            candidate[2] = np.nextafter(candidate[2], np.float32(np.inf))
        else:
            raise RuntimeError('No nonpenetrating representation of the swept seat within 64 float32 Z ULPs')

        scorer = StableWindow(reference, raw.physics_dt)
        # Oracle installs the tube by definition, then starts the same release-window scorer at t0.
        scorer.grasp_seen = True
        if not math.isclose(scorer.required_ticks * raw.physics_dt, 1.0, rel_tol=0, abs_tol=1e-12):
            raise RuntimeError('Native physics timestep does not span the requested one second exactly')
        rows = []
        for _ in range(scorer.required_ticks):
            raw.sim.step()
            if capture.index == len(capture.buffer):
                rows.extend(capture.take_control_step()[:, 0])
        raw.sim.forward()
        capture.record()
        rows.append(capture.buffer[0, 0].cpu().numpy())
        frames = np.asarray(rows)
        if len(frames) != scorer.required_ticks + 1:
            raise RuntimeError('Incomplete oracle window')
        for tick, row in enumerate(frames):
            scorer.observe(Frame(tick, True, False, int(row[6]) if row[8] else None,
                                 reference.tube_id, tuple(row[:3]), tuple(row[3:6])))
        score = scorer.result(at_horizon=True)
        audit = audit_window(frames[:, :6].astype(float), reference, raw.physics_dt)
        np.savez_compressed(args.output / 'oracle_substeps.npz', frames=frames)
        return dict(
            revision=revision, seed=args.seed, hole=list(hole), nworld=1, gpu=args.gpu,
            gravity_m_s2=model.opt.gravity.tolist(), integration_steps=scorer.required_ticks,
            samples=len(frames), physics_dt_s=raw.physics_dt, initial_qvel_zero=True,
            initial_cpu_tube_gap_m=cpu_gap, initial_warp_tube_gap_m=gpu_gap,
            initial_pose_preflight_attempts=attempts, representable_initial_root_world_mm=(1000 * candidate.astype(float)).tolist(),
            official_target_world_mm=(1000 * official).tolist(), official_target_rack_mm=(1000 * official_r).tolist(),
            official_target_round_trip_world_mm=(1000 * official_round_trip).tolist(),
            official_target_world_z_in_open_interval=score_official(0, official_round_trip[2]),
            geometric_seat_rack_mm=(1000 * p_R).tolist(), geometric_seat_world_mm=(1000 * target_w).tolist(),
            geometric_seat_round_trip_rack_mm=(1000 * round_trip).tolist(),
            geometric_seat_world_z_in_open_interval=score_official(0, target_w[2]), score=score, window=audit,
        )
    finally:
        raw.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with torch.inference_mode():
        result = run(args)
    (args.output / 'oracle.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result), flush=True)
