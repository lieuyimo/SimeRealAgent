"""Capture a single batch of 16 first episodes through the native horizon."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from collect_post_release import (
    COLUMNS, TASK, RslRlVecEnvWrapper, Stage, SubstepCapture, _make_policy, make_environment,
)
from score_post_release import DEFAULT_WINDOW_S, OfficialLatch


LANES = 16
HORIZON = 900


def collect(args):
    raw, seats, revision = make_environment(args, LANES)
    if raw.num_envs != LANES or raw.max_episode_length != HORIZON:
        raw.close()
        raise ValueError(f'Unexpected batch shape or native horizon: {raw.num_envs}, {raw.max_episode_length}')
    env = RslRlVecEnvWrapper(raw)
    try:
        obs, _ = env.reset()
        targets = raw.xhand_tube_insert_target_indices.tolist()
        policy = _make_policy(TASK, 'auto', raw.action_space.shape, raw.device, raw, None)
        latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                              torch.zeros(LANES, dtype=torch.bool, device=raw.device))
        capture = SubstepCapture(raw, seats)
        decimation = raw.cfg.decimation
        frames = np.empty((HORIZON * decimation, LANES, len(COLUMNS)), dtype=np.float32)
        stages = np.empty((HORIZON, LANES), dtype=np.int8)
        official_hits = np.empty_like(stages, dtype=np.bool_)
        open_commands = np.empty_like(official_hits)
        actions = []
        for index in range(HORIZON):
            action = policy(obs)
            stage = policy.stage.cpu().numpy()
            command = action.cpu().numpy()
            obs, _, done, _ = env.step(action)
            step = index + 1
            frames[index * decimation:step * decimation] = capture.take_control_step()
            stages[index] = stage
            actions.append(command)
            open_commands[index] = (stage >= Stage.RELEASE.value) & (command[:, 7:] == 0).all(axis=1)
            official_hits[index] = latch.hit.cpu().numpy()
            terminated = done.cpu().numpy().astype(bool)
            if terminated.any() != (step == HORIZON) or (step == HORIZON and not terminated.all()):
                raise RuntimeError(f'Unexpected episode termination mask at control step {step}: {terminated}')
            if step % 100 == 0:
                print(f'control_step={step} official_hit={official_hits[index].sum()}/{LANES} '
                      f'release_stage_or_later={(stage >= Stage.RELEASE.value).sum()}/{LANES}', flush=True)
        np.savez_compressed(args.output / 'substeps.npz', frames=frames, columns=COLUMNS,
                            actions=np.stack(actions), stages=stages, open_commands=open_commands,
                            official_hits=official_hits)
        return dict(task=TASK, dexbiolab_revision=revision, seed=args.seed, gpu=args.gpu, lanes=LANES,
                    targets=targets, horizon_control_steps=HORIZON, physics_dt_s=raw.physics_dt,
                    decimation=decimation, window_s=DEFAULT_WINDOW_S,
                    seats_sha256=hashlib.sha256(args.seats.read_bytes()).hexdigest(),
                    hand_collision_geoms=len(capture.hand_ids), tube_collision_geoms=len(capture.tube_ids),
                    recorded_control_steps=HORIZON, recorded_physics_substeps_per_lane=len(frames),
                    finished_at=datetime.now().astimezone().isoformat())
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        result = collect(args)
    (args.output / 'run.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
