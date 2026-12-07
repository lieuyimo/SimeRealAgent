"""Measure stock rack-to-tube impulses at the first verified hand detachment."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from collect_post_release import OfficialLatch, RslRlVecEnvWrapper, Stage, SubstepCapture, make_environment
from pin_replay_goals import pin_tube_insert_targets


def world_forces(model, data, indices):
    if not len(indices):
        return np.empty((0, 3))
    ids = wp.array(indices.astype(np.int32), dtype=wp.int32, device=data.nacon.device)
    forces = wp.zeros(len(indices), dtype=wp.spatial_vector, device=ids.device)
    with wp.ScopedDevice(ids.device):
        mjw.contact_force(model, data, ids, True, forces)
    return forces.numpy()[:, :3].astype(np.float64)


def calibrate(sim, seats, mass):
    """Check signed force decoding and an impulse-resolution bound on controls."""
    source = sim.mj_model
    support, tip = seats['support_geom_id'], seats['tip_geom_id']
    def material(geom):
        values = {key: ' '.join(map(str, getattr(source, f'geom_{key}')[geom]))
                  for key in ('friction', 'solref', 'solimp')}
        return ' '.join(f'{key}="{value}"' for key, value in values.items()) + f' condim="{source.geom_condim[geom]}"'
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><worldbody><geom type="plane" size="1 1 .02" {material(support)}/>
        <body><freejoint/><geom type="sphere" size=".0625" mass="{mass}" {material(tip)}/></body>
        </worldbody></mujoco>
    """)
    for name in ('timestep', 'solver', 'cone', 'integrator', 'impratio', 'tolerance', 'iterations',
                 'ls_iterations', 'ls_tolerance', 'noslip_iterations', 'noslip_tolerance',
                 'ccd_iterations', 'ccd_tolerance'):
        setattr(model.opt, name, getattr(source.opt, name))
    model.opt.gravity[:] = source.opt.gravity
    dt = model.opt.timestep
    with wp.ScopedDevice(sim.device):
        gpu_model = mjw.put_model(model)
        gpu_model.opt.ls_parallel = sim.wp_model.opt.ls_parallel
        controls = []
        for name, z, vz in (
            ('no_contact', .07000, 0), ('separating_1', .06249, .1), ('separating_2', .06240, .2),
            ('loaded_1', .06249, 0), ('loaded_2', .06240, -.01), ('loaded_3', .06200, -.03),
        ):
            cpu = mujoco.MjData(model)
            cpu.qpos[:] = (0, 0, float(np.float32(z)), 1, 0, 0, 0)
            cpu.qvel[2] = float(np.float32(vz))
            mujoco.mj_forward(model, cpu)
            data = mjw.put_data(model, cpu, nworld=1, nconmax=16, njmax=32)
            wp.to_torch(data.qacc_warmstart).zero_()
            mjw.forward(gpu_model, data)
            n = int(data.nacon.numpy()[0])
            pairs = data.contact.geom.numpy()[:n]
            gpu = world_forces(gpu_model, data, np.arange(n))
            gpu_ns = float(np.sum(np.where(pairs[:, 1] == 1, 1, -1) * gpu[:, 2]) * dt)
            cpu_ns = 0.0
            for i, c in enumerate(cpu.contact):
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, cpu, i, wrench)
                cpu_ns += float((wrench[:3] @ c.frame.reshape(3, 3))[2] *
                                (1 if c.geom[1] == 1 else -1) * dt)
            controls.append(dict(name=name, cpu_Ns=cpu_ns, warp_Ns=gpu_ns, warp_contacts=n,
                                 warp_active_constraints=int(data.nefc.numpy()[0])))
    zero = controls[:3]
    loaded = controls[3:]
    if not (zero[0]['warp_contacts'] == 0 and all(row['cpu_Ns'] == 0 for row in zero)
            and all(row['warp_active_constraints'] > 0 for row in zero[1:])
            and all(row['warp_Ns'] > 0 and row['cpu_Ns'] > 0 for row in loaded)):
        raise RuntimeError(f'Contact force controls failed: {controls}')
    zero_leakage = max(abs(row['warp_Ns']) for row in zero)
    loaded_error = max(abs(row['warp_Ns'] - row['cpu_Ns']) for row in loaded)
    ulp = float(np.spacing(np.float32(max(row['cpu_Ns'] for row in loaded) / dt)) * dt)
    floor = max(zero_leakage, loaded_error, ulp)
    if min(row['warp_Ns'] for row in loaded) <= floor:
        raise RuntimeError(f'Calibration cannot separate a known load from zero: {controls}')
    return dict(controls=controls, zero_leakage_Ns=zero_leakage, max_loaded_cpu_warp_difference_Ns=loaded_error,
                one_force_ulp_as_impulse_Ns=ulp, floor_Ns=floor)


class ImpulseCapture(SubstepCapture):
    def __init__(self, raw, seats, floor, targets, progress_path):
        super().__init__(raw, seats)
        self.sim = raw.sim
        self.model = raw.sim.mj_model
        self.seats = seats
        self.floor = floor
        self.up = -self.model.opt.gravity / np.linalg.norm(self.model.opt.gravity)
        self.dt = raw.physics_dt
        self.grasp_seen = np.zeros(self.nworld, dtype=bool)
        self.opened = self.grasp_seen.copy()
        self.rearm = self.grasp_seen.copy()
        self.was_open = self.grasp_seen.copy()
        self.records = [None] * self.nworld
        self.targets = targets
        self.progress_path = progress_path
        self.control_index = 0
        self.columns = wp.to_torch(self.wp_data.contact.frame)
        self.distance = wp.to_torch(self.wp_data.contact.dist)
        self.tube_size = self.model.geom_size[self.tube_ids]
        self.tube_box = self.model.geom_type[self.tube_ids] == mujoco.mjtGeom.mjGEOM_BOX
        if not np.isin(self.model.geom_type[self.tube_ids], (mujoco.mjtGeom.mjGEOM_BOX,
                                                            mujoco.mjtGeom.mjGEOM_CYLINDER)).all():
            raise ValueError('Tube footprint calculation requires the swept box and cylinder geometry')
        target_asset = seats['rack_frame_body'].split('/')[0]
        self.target_geoms = {i for i, body in enumerate(self.model.geom_bodyid)
                             if self.model.body(int(body)).name.startswith(target_asset + '/')
                             and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])}
        if len(self.target_geoms) != seats['rack_collision_count'] or seats['support_geom_id'] not in self.target_geoms:
            raise ValueError('Could not resolve the rack geometry used in the original sweep')

    def record(self):
        super().record()
        self.rearm |= self.opened & ~self.was_open
        self.was_open = self.opened.copy()
        watch = self.opened & self.grasp_seen & np.asarray([row is None for row in self.records])
        if not watch.any():
            return
        row = self.buffer[self.index - 1, :, 6:].cpu().numpy()
        valid = row[:, 2] == 1
        self.rearm[watch & ~valid] = False
        self.rearm[watch & valid & (row[:, 0] > 0)] = True
        for lane in np.flatnonzero(watch & valid & self.rearm & (row[:, 0] == 0)):
            self.records[lane] = self.measure(int(lane))
            with self.progress_path.open('a') as progress:
                progress.write(json.dumps(self.records[lane], allow_nan=False) + '\n')

    def measure(self, lane):
        n = int(self.nacon[0])
        pairs = self.geom[:n].cpu().numpy()
        address = self.address[:n].cpu().numpy()
        included = (self.world[:n].cpu().numpy() == lane) & np.isin(pairs, self.tube_ids).any(axis=1)
        ids = np.flatnonzero(included)
        active = (address[ids] >= 0) & (address[ids] < int(self.nefc[lane]))
        forces = np.zeros((len(ids), 3))
        forces[active] = world_forces(self.sim.wp_model, self.wp_data, ids[active])
        frames = self.columns[ids].cpu().numpy()
        distances = self.distance[ids].cpu().numpy()
        contacts = []
        net = dict(rim=0.0, design_seat=0.0, other=0.0)
        other_rack = 0.0
        for k, i in enumerate(ids):
            first, second = map(int, pairs[i])
            tube_second = second in self.tube_ids
            tube, other = (second, first) if tube_second else (first, second)
            if other in self.tube_ids:
                continue
            impulse = forces[k] * (self.dt if tube_second else -self.dt)
            other_body = self.model.body(int(self.model.geom_bodyid[other])).name
            rack = other_body.startswith('centrifuge_10slot_')
            if other == self.seats['support_geom_id']:
                part = 'design_seat'
            else:
                part = 'rim' if other in self.target_geoms else 'other'
            vertical = float(impulse @ self.up)
            net[part] += vertical
            if rack and part == 'other':
                other_rack += vertical
            contacts.append(dict(tube_geom_id=tube, rack_geom_id=other if rack else None,
                                 other_geom_id=other, other_body=other_body, pair_order=[first, second],
                                 part=part, active=bool(active[k]), constraint_address=int(address[i]),
                                 contact_frame_rows=frames[k].tolist(), dist_m=float(distances[k]),
                                 impulse_on_tube_world_Ns=impulse.tolist(), upwards_Ns=vertical))
        rack_z = self.data.xmat[lane, self.rack, :, 2].cpu().numpy().astype(float)
        geom_pos = self.data.geom_xpos[lane, self.tube_ids].cpu().numpy().astype(float)
        geom_rot = self.data.geom_xmat[lane, self.tube_ids].cpu().numpy().astype(float)
        rack_pos = self.data.xpos[lane, self.rack].cpu().numpy().astype(float)
        axes = rack_z @ geom_rot
        extents_box = (abs(axes) * self.tube_size).sum(axis=1)
        extents_cyl = np.linalg.norm(axes[:, :2], axis=1) * self.tube_size[:, 0] + abs(axes[:, 2]) * self.tube_size[:, 1]
        bottom = float(((geom_pos - rack_pos) @ rack_z - np.where(self.tube_box, extents_box, extents_cyl)).min())
        gap = bottom - self.seats['support_z_m']
        rack_total = net['rim'] + net['design_seat'] + other_rack
        # A zero net projection alone cannot establish an unloaded rack if contacts cancel.
        loaded_rack = any(x['rack_geom_id'] is not None and
                          np.linalg.norm(x['impulse_on_tube_world_Ns']) > self.floor for x in contacts)
        if net['rim'] > self.floor:
            classification = 'rim_bearing'
        elif net['design_seat'] > self.floor:
            classification = 'design_seat_bearing'
        elif not loaded_rack and abs(rack_total) <= self.floor and gap > 0:
            classification = 'free_at_release'
        else:
            classification = 'indeterminate'
        return dict(lane=lane, target_hole=self.targets[lane], control_step=self.control_index + 1,
                    release_tick=self.control_index * len(self.buffer) + self.index - 1,
                    contacts=contacts, upward_impulse_Ns=net, rack_upward_impulse_Ns=rack_total,
                    tube_bottom_above_seat_mm=gap * 1000, classification=classification)


def collect(args):
    metadata = json.loads(args.tape.with_name('run.json').read_text())
    raw, seats, revision = make_environment(args, num_envs=16)
    pin_tube_insert_targets(raw, metadata['targets'])
    env = RslRlVecEnvWrapper(raw)
    try:
        env.reset()
        targets = raw.xhand_tube_insert_target_indices.tolist()
        if targets != metadata['targets'] or raw.max_episode_length != 900 or revision != metadata['dexbiolab_revision']:
            raise ValueError('Restored targets, horizon or revision do not match smoke16')
        if metadata['seats_sha256'] != hashlib.sha256(args.seats.read_bytes()).hexdigest():
            raise ValueError('Seat references differ from the original smoke16')
        tube = raw.sim.mj_model.body(seats['tube_root_body']).id
        noise = calibrate(raw.sim, seats, float(raw.sim.mj_model.body_subtreemass[tube]))
        print(f"Impulse controls validated (floor_Ns={noise['floor_Ns']:.9g})", flush=True)
        (args.output / 'noise_floor.json').write_text(json.dumps(noise, indent=2, allow_nan=False) + '\n')
        with np.load(args.tape, allow_pickle=False) as archived:
            actions = torch.as_tensor(archived['actions'], device=raw.device)
            opened, stages = archived['open_commands'], archived['stages']
        latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                              torch.zeros(16, dtype=torch.bool, device=raw.device))
        capture = ImpulseCapture(raw, seats, noise['floor_Ns'], targets, args.output / 'lane_progress.jsonl')
        for index, action in enumerate(actions):
            capture.control_index = index
            capture.opened = opened[index]
            _, _, done, _ = env.step(action)
            rows = capture.take_control_step()
            eligible = (Stage.LIFT.value <= stages[index]) & (stages[index] < Stage.RELEASE.value)
            held = ((rows[:, :, 6] > 0) & (rows[:, :, 7] > seats['entry_z_m']) &
                    (rows[:, :, 8] == 1)).any(axis=0)
            capture.grasp_seen |= eligible & held
            if index % 100 == 99:
                print(f'control_step={index+1} measured={sum(row is not None for row in capture.records)}', flush=True)
            if int(done.sum()) != (16 if index == 899 else 0):
                raise ValueError(f'Unexpected environment termination at control step {index+1}')
            if all(row is not None for row in capture.records):
                break
        episodes = []
        for lane, record in enumerate(capture.records):
            episode = record if record is not None else dict(lane=lane, control_step=None, release_tick=None,
                contacts=None, upward_impulse_Ns=None, rack_upward_impulse_Ns=None,
                tube_bottom_above_seat_mm=None, classification='unknown_no_verified_release')
            episodes.append(dict(episode, target_hole=targets[lane]))
        return dict(status='measured', seed=args.seed, gpu=args.gpu, nworld=16, native_horizon=900,
                    integration_stopped_after_control_step=index+1, physics_dt_s=raw.physics_dt,
                    cases=episodes, classification_counts=Counter(row['classification'] for row in episodes),
                    noise_floor=noise, official_hit_count=int(latch.hit.sum()), revision=revision,
                    stored_quantity='solved post-constraint force on tube times physics dt, N*s',
                    force_frame='Warp contact_force to_world_frame=True; sign on geom_in_pair[1] is positive',
                    reset_sequence='archived holes pinned through DexBioLab goal provider before both resets; skipped native target draws consumed to preserve RNG stride',
                    tape_sha256=hashlib.sha256(args.tape.read_bytes()).hexdigest())
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--tape', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with torch.inference_mode():
        result = collect(args)
    (args.output / 'impulses.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
