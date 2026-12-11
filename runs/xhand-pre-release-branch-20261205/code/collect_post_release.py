"""Collect a single DexBioLab episode through release and the physical window."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from play import use_standard_cameras_instead_of_gaussian
from scripts.collect import _make_policy, disable_camera_observations
from src.policies.xhand_tube_insert import XHandTubeInsertStage as Stage

from score_post_release import DEFAULT_WINDOW_S, Frame, OfficialLatch, StableWindow, read_reference


TASK = 'XHand-Tube-Insert'
COLUMNS = ('root_x', 'root_y', 'root_z', 'axis_x', 'axis_y', 'axis_z',
           'hand_tube_pairs', 'source_tip_z', 'contact_valid')


class SubstepCapture:
    def __init__(self, raw, seats):
        self.tip = seats['tube_tip_root_z_m']
        self.nworld = raw.num_envs
        self.wp_data = raw.sim.wp_data
        self.data = raw.sim.data
        model = raw.sim.mj_model
        self.tube = model.body(seats['tube_root_body']).id
        self.rack = model.body(seats['rack_frame_body']).id
        self.source = model.body(seats['rack_frame_body'].replace('10slot_2/', '10slot_1/')).id
        hands, tubes = [], []
        for geom, body in enumerate(model.geom_bodyid):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            name = model.body(int(body)).name
            if name.startswith('robot/xhand:'):
                hands.append(geom)
            if name.startswith('centrifuge_50ml/'):
                tubes.append(geom)
        if not hands or len(tubes) != seats['tube_collision_count']:
            raise RuntimeError(f'Hand or tube collision geoms unresolved: {len(hands)}, {len(tubes)}')
        self.hand_ids = hands
        self.tube_ids = tubes
        self.hand_lookup = torch.full((model.ngeom,), -1, dtype=torch.long, device=raw.device)
        self.tube_lookup = torch.full_like(self.hand_lookup, -1)
        self.hand_lookup[hands] = torch.arange(len(hands), device=raw.device)
        self.tube_lookup[tubes] = torch.arange(len(tubes), device=raw.device)
        self.pairs_per_world = len(hands) * len(tubes)
        self.pair_counts = torch.zeros((self.nworld, self.pairs_per_world),
                                       dtype=torch.int32, device=raw.device)
        contacts = self.wp_data.contact
        self.geom = wp.to_torch(contacts.geom)
        self.world = wp.to_torch(contacts.worldid)
        self.address = wp.to_torch(contacts.efc_address)[:, 0]
        self.nacon = wp.to_torch(self.wp_data.nacon)
        self.nefc = wp.to_torch(self.wp_data.nefc)
        self.contact_indices = torch.arange(self.wp_data.naconmax, device=raw.device)
        self.buffer = torch.empty((raw.cfg.decimation, self.nworld, len(COLUMNS)), device=raw.device)
        self.index = 0
        self.original_step = raw.sim.step
        raw.sim.step = self.step

    def step(self):
        self.original_step()
        self.record()

    def record(self):
        # Contact constraints and xpose/xmat describe the same pre-integration
        # state. The next mj_step computes the next tick's pose and contacts.
        a, b = self.geom.long().clamp(0, len(self.hand_lookup) - 1).unbind(1)
        hand = torch.maximum(self.hand_lookup[a], self.hand_lookup[b])
        tube = torch.maximum(self.tube_lookup[a], self.tube_lookup[b])
        world = self.world.long().clamp(0, self.nworld - 1)
        valid = ((self.contact_indices < self.nacon) & (self.world == world)
                 & (self.address >= 0) & (self.address < self.nefc[world])
                 & (hand >= 0) & (tube >= 0)
                 & ((self.geom >= 0) & (self.geom < len(self.hand_lookup))).all(dim=1))
        pair_ids = world * self.pairs_per_world + (hand * len(self.tube_ids) + tube).clamp_min(0)
        self.pair_counts.zero_()
        self.pair_counts.view(-1).scatter_add_(0, pair_ids, valid.to(torch.int32))
        root = self.data.xpos[:, self.tube]
        axis = self.data.xmat[:, self.tube, :, 2]
        rack_inv = self.data.xmat[:, self.rack].transpose(-1, -2)
        source_z = self.data.xmat[:, self.source, :, 2]
        row = self.buffer[self.index]
        row[:, :3] = (rack_inv @ (root - self.data.xpos[:, self.rack]).unsqueeze(-1)).squeeze(-1)
        row[:, 3:6] = (rack_inv @ axis.unsqueeze(-1)).squeeze(-1)
        row[:, 6] = torch.count_nonzero(self.pair_counts, dim=1)
        row[:, 7] = (source_z * (root + axis * self.tip - self.data.xpos[:, self.source])).sum(dim=1)
        row[:, 8] = (self.nacon[0] < self.wp_data.naconmax) & (self.nefc < self.wp_data.njmax)
        self.index += 1

    def take_control_step(self):
        if self.index != len(self.buffer):
            raise RuntimeError(f'Expected {len(self.buffer)} substeps, captured {self.index}')
        self.index = 0
        return self.buffer.cpu().numpy()


def make_environment(args, num_envs):
    seats = json.loads(args.seats.read_text())
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if seats['source_revision'] != revision or seats['task'] != TASK:
        raise ValueError('Seat reference revision or task mismatch')
    cfg = load_env_cfg(TASK, play=True)
    cfg.seed = args.seed
    cfg.scene.num_envs = num_envs
    use_standard_cameras_instead_of_gaussian(cfg)
    disable_camera_observations(cfg)
    device = f'cuda:{args.gpu}'
    torch.cuda.set_device(args.gpu)
    raw = ManagerBasedRlEnv(cfg=cfg, device=device)
    return raw, seats, revision


def collect(args):
    raw, seats, revision = make_environment(args, num_envs=1)
    cfg = raw.cfg
    device = raw.device
    env = RslRlVecEnvWrapper(raw)
    try:
        obs, _ = env.reset()
        target = tuple(raw.xhand_tube_insert_target_indices[0].tolist())
        scorer = StableWindow(read_reference(seats, target), raw.physics_dt, args.window_s)
        provenance = dict(seed=args.seed, lane=0, gpu=args.gpu, target_hole=list(target),
                          task=TASK, dexbiolab_revision=revision, physics_dt_s=raw.physics_dt,
                          decimation=cfg.decimation, horizon_control_steps=raw.max_episode_length)
        if scorer.reference is None:
            return dict(**provenance, **scorer.result(at_horizon=False), official_hit=None)
        policy = _make_policy(TASK, 'auto', raw.action_space.shape, device, raw, None)
        latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                              torch.zeros(1, dtype=torch.bool, device=device))
        capture = SubstepCapture(raw, seats)
        frames, actions, stages, open_commands = [], [], [], []
        at_horizon = False
        release_done = False
        for step in range(1, raw.max_episode_length + 1):
            action = policy(obs)
            stage = Stage(int(policy.stage.item()))
            opened = stage.value >= Stage.RELEASE.value and bool((action[0, 7:] == 0).all())
            obs, _, done, _ = env.step(action)
            substeps = capture.take_control_step()[:, 0]
            for i, row in enumerate(substeps):
                active_pairs = int(row[6]) if row[8] else None
                grasp_evidence = (Stage.LIFT.value <= stage.value < Stage.RELEASE.value
                                  and active_pairs is not None and active_pairs > 0
                                  and row[7] > scorer.reference.entry_z_m)
                scorer.observe(Frame((step - 1) * cfg.decimation + i, opened, grasp_evidence,
                    active_pairs, seats['tube_root_body'], tuple(row[:3]), tuple(row[3:6])))
            frames.append(substeps)
            actions.append(action[0].cpu().numpy())
            stages.append(stage.value)
            open_commands.append(opened)
            release_done = release_done or stage.value >= Stage.DONE.value
            if bool(done.item()) and step < raw.max_episode_length:
                raise RuntimeError(f'Unexpected early reset at control step {step}')
            if step % 100 == 0:
                print(f'control_step={step} stage={stage.name} official_hit={latch.hit.item()}', flush=True)
            at_horizon = step == raw.max_episode_length
            if release_done and scorer.success_tick is not None:
                break
        np.savez_compressed(args.output / 'substeps.npz', frames=np.concatenate(frames),
                            columns=COLUMNS, actions=np.stack(actions), stages=stages,
                            open_commands=open_commands)
        return dict(**provenance, **scorer.result(at_horizon), official_hit=bool(latch.hit.item()),
                    release_motion_completed=release_done, control_steps=step,
                    sampled_physics_substeps=step * cfg.decimation,
                    hand_collision_geoms=len(capture.hand_ids), tube_collision_geoms=len(capture.tube_ids),
                    at_horizon=at_horizon, last_stage=stage.name)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--window-s', type=float, default=DEFAULT_WINDOW_S)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        result = collect(args)
    (args.output / 'rollout.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result, flush=True)


if __name__ == '__main__':
    main()
