"""Replay the archived smoke16 action tape twice from one verified reset checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from collect_post_release import COLUMNS, RslRlVecEnvWrapper, SubstepCapture, make_environment
from pin_replay_goals import pin_tube_insert_targets
from score_post_release import OfficialLatch


# The formal scaling harness uses these MuJoCo integration fields.
STATE_FIELDS = ('time', 'qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'eq_active',
                'mocap_pos', 'mocap_quat')


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3])


def checkpoint_tensors(raw):
    sim = raw.sim.data
    return {**{name: getattr(sim, name) for name in STATE_FIELDS},
            'origins': raw.scene.env_origins,
            'mat_rgba': raw.sim.model.mat_rgba,
            'target_pose': raw.xhand_tube_insert_target_tube_pose_w,
            'target_indices': raw.xhand_tube_insert_target_indices,
            'episode_length_buf': raw.episode_length_buf}


def collect(args):
    meta = json.loads(args.tape.with_name('run.json').read_text())
    with np.load(args.tape, allow_pickle=False) as tape:
        actions, stages, opened = (tape[name] for name in ('actions', 'stages', 'open_commands'))
    horizon, lanes = stages.shape
    if meta['seed'] != args.seed or meta['gpu'] != args.gpu or (horizon, lanes) != (900, 16):
        raise ValueError('Expected the archived 16-lane seed 17 action tape')
    raw, seats, revision = make_environment(args, lanes)
    pin_tube_insert_targets(raw, meta['targets'])
    env = RslRlVecEnvWrapper(raw)
    try:
        before_reset = rng_state()
        obs, _ = env.reset()
        after_reset = rng_state()
        if set(raw.event_manager.available_modes) - {'startup', 'reset'}:
            raise ValueError('Step or interval events would require additional checkpoint state')
        if raw.max_episode_length != horizon or raw.num_envs != lanes or revision != meta['dexbiolab_revision']:
            raise ValueError('Checkpoint configuration differs from the tape')
        if raw.xhand_tube_insert_target_indices.tolist() != meta['targets']:
            raise ValueError('Checkpoint reset target holes differ from the tape')
        initial = {key: value.clone() for key, value in checkpoint_tensors(raw).items()}
        initial_observations = {key: value.clone() for key, value in obs.items()}
        counters = raw._sim_step_counter, raw.common_step_counter
        np.savez_compressed(args.output / 'checkpoint.npz', **{k: v.cpu().numpy() for k, v in initial.items()})
        torch.save(dict(before_reset=before_reset, after_reset=after_reset, counters=counters),
                   args.output / 'checkpoint_rng.pt')
        np.savez_compressed(args.output / 'action_tape.npz', actions=actions, stages=stages, open_commands=opened)
        action_tape = torch.as_tensor(actions, device=raw.device)
        latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                              torch.zeros(lanes, dtype=torch.bool, device=raw.device))
        capture = SubstepCapture(raw, seats)
        decimation = raw.cfg.decimation
        actual_targets = {}
        for label in ('A', 'A_prime'):
            restore_rng(before_reset)
            env.reset()
            for name, tensor in checkpoint_tensors(raw).items():
                tensor.copy_(initial[name])
            raw._sim_step_counter, raw.common_step_counter = counters
            raw.sim.forward()
            raw.sim.sense()
            raw.obs_buf = raw.observation_manager.compute(update_history=True)
            if any(not torch.equal(value, initial[name]) for name, value in checkpoint_tensors(raw).items()):
                raise RuntimeError(f'{label}: a restored checkpoint field changed during refresh')
            if any(not torch.equal(raw.obs_buf[name], old) for name, old in initial_observations.items()):
                raise RuntimeError(f'{label}: refreshed observations do not match the checkpoint')
            actual_targets[label] = raw.xhand_tube_insert_target_indices.tolist()
            if actual_targets[label] != meta['targets']:
                raise RuntimeError(f'{label}: restored target holes differ from the tape')
            (args.output / f'{label}_targets.json').write_text(json.dumps(actual_targets[label]) + '\n')
            restore_rng(after_reset)
            latch.hit.zero_()
            out = np.empty((horizon * decimation, lanes, len(COLUMNS)), dtype=np.float32)
            official_hits = np.empty_like(opened)
            for i in range(horizon):
                _, _, done, _ = env.step(action_tape[i])
                end = (i + 1) * decimation
                out[end - decimation:end] = capture.take_control_step()
                official_hits[i] = latch.hit.cpu().numpy()
                finished = i == horizon - 1
                if int(done.sum()) != (lanes if finished else 0):
                    raise RuntimeError(f'{label}: unexpected termination mask at step {i + 1}')
                if (i + 1) % 100 == 0:
                    print(f'{label} step={i+1} hits={int(official_hits[i].sum())}', flush=True)
            np.savez_compressed(args.output / f'{label}.npz', frames=out, columns=COLUMNS,
                                actions=actions, stages=stages, open_commands=opened, official_hits=official_hits)
        return dict(meta, checkpoint_control_step=0, restored_fields=list(initial), actual_targets=actual_targets,
                    refreshed_first_observations_equal=True, init_counters=list(counters),
                    action_tape_source_sha256=hashlib.sha256(args.tape.read_bytes()).hexdigest())
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--tape', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with torch.inference_mode():
        result = collect(args)
    (args.output / 'run.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
