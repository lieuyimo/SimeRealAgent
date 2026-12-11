"""Run the stock policy and capture the last grasped boundary for each lane."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from collect_post_release import OfficialLatch, RslRlVecEnvWrapper, Stage, SubstepCapture, _make_policy, make_environment
from parent_state import save_boundary
from pin_replay_goals import pin_tube_insert_targets


def collect(args):
    plan = json.loads(args.plan.read_text())
    archive = json.loads(args.targets.read_text())
    raw, seats, revision = make_environment(args, plan['nworld_per_gpu'])
    targets = archive['targets']
    if revision != archive['dexbiolab_revision'] or raw.max_episode_length != plan['native_horizon_control_steps']:
        raise ValueError('DexBioLab revision or horizon changed')
    pin_tube_insert_targets(raw, targets)
    env = RslRlVecEnvWrapper(raw)
    try:
        obs, _ = env.reset()
        if raw.xhand_tube_insert_target_indices.tolist() != targets:
            raise ValueError('Pinned targets differ from the stock smoke batch')
        policy = _make_policy(seats['task'], 'auto', raw.action_space.shape, raw.device, raw, None)
        latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                              torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device))
        capture = SubstepCapture(raw, seats)
        parents = [None] * raw.num_envs
        first_open = [None] * raw.num_envs
        grasp_seen = np.zeros(raw.num_envs, dtype=bool)
        last_grasp = [None] * raw.num_envs
        actions, stages, opened_flags = [], [], []
        for index in range(raw.max_episode_length):
            if index and any(row is None for row in first_open):
                prev_stage = stages[-1]
                pending = np.asarray([row is None for row in first_open])
                eligible = pending & grasp_seen & (prev_stage >= Stage.INSERT.value) & (prev_stage < Stage.RELEASE.value)
                if eligible.any():
                    capture.record()
                    boundary = capture.buffer[0, :, 6:].cpu().numpy()
                    capture.index = 0
                    eligible &= (boundary[:, 0] > 0) & (boundary[:, 2] == 1)
                    eligible &= (actions[-1][:, 7:] != 0).any(axis=1)
                    if eligible.any():
                        state = save_boundary(raw, obs, policy, boundary[:, 0])
                        for lane in np.flatnonzero(eligible):
                            last_grasp[lane] = (index, state)
            action = policy(obs)
            stage = policy.stage.cpu().numpy().copy()
            command = action.cpu().numpy().copy()
            opened = (stage >= Stage.RELEASE.value) & (command[:, 7:] == 0).all(axis=1)
            for lane in np.flatnonzero(opened):
                if first_open[lane] is not None:
                    continue
                first_open[lane] = index
                previous = last_grasp[lane]
                if previous is not None:
                    completed, state = previous
                    filename = f'parent-{lane:02d}.pt'
                    torch.save(state, args.output / filename)
                    parents[lane] = dict(lane=int(lane), target=targets[lane], completed_controls=completed,
                                         first_open_index=index, hand_tube_pairs=state['grasp_pairs'][lane],
                                         file=filename)
                    print(f'parent lane={lane} boundary={completed} first_open_control={index+1}', flush=True)
                last_grasp[lane] = None
            obs, _, done, _ = env.step(action)
            rows = capture.take_control_step()
            held = (rows[:, :, 6] > 0) & (rows[:, :, 7] > seats['entry_z_m']) & (rows[:, :, 8] == 1)
            grasp_seen |= (stage >= Stage.LIFT.value) & (stage < Stage.RELEASE.value) & held.any(axis=0)
            actions.append(command)
            stages.append(stage)
            opened_flags.append(opened)
            if (index + 1) % 100 == 0:
                print(f'control_step={index+1} parent_count={sum(x is not None for x in parents)}', flush=True)
            if index + 1 < raw.max_episode_length and done.any():
                raise RuntimeError('Native success must latch without auto-resetting mid-episode')
            if all(x is not None for x in first_open) and index + 1 >= max(first_open) + plan['post_open_control_steps']:
                break
        np.savez_compressed(args.output / 'nominal_tape.npz', actions=np.stack(actions),
                            stages=np.stack(stages), opened=np.stack(opened_flags))
        missing = [dict(lane=i, target=targets[i], first_open_index=first_open[i],
                        reason='first_open_not_observed' if first_open[i] is None else 'no_grasped_boundary')
                   for i, state in enumerate(parents) if state is None]
        return dict(parents=[p for p in parents if p is not None], missing=missing, targets=targets,
                    revision=revision, physics_dt_s=raw.physics_dt, decimation=raw.cfg.decimation,
                    native_horizon=raw.max_episode_length, steps=len(actions), nworld=raw.num_envs, gpu=args.gpu,
                    official_hits=latch.hit.cpu().tolist(), plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest())
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('seats', 'plan', 'targets', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with torch.inference_mode():
        result = collect(args)
    (args.output / 'parents.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
