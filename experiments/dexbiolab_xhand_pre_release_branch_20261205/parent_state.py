"""Checkpoint the real control boundary and verify a cloned-parent restore."""

import json

import torch

from review_replay_pair import checkpoint_tensors, restore_rng, rng_state


EXTRA_SIM = ('qfrc_applied', 'xfrc_applied', 'userdata', 'plugin_state')


def bindings(raw):
    tensors = checkpoint_tensors(raw)
    for name in EXTRA_SIM:
        value = getattr(raw.sim.data, name, None)
        if isinstance(value, torch.Tensor):
            tensors[f'sim_{name}'] = value
    value = getattr(raw.sim.model, 'cam_quat', None)
    if isinstance(value, torch.Tensor):
        tensors['model_cam_quat'] = value
    manager = raw.action_manager
    for name in ('action', 'prev_action', 'prev_prev_action'):
        tensors[f'manager_{name}'] = getattr(manager, name)
    for name in manager.active_terms:
        term = manager.get_term(name)
        for attr in ('_raw_actions', '_processed_actions', '_desired_pos', '_desired_quat'):
            value = getattr(term, attr, None)
            if isinstance(value, torch.Tensor):
                tensors[f'{name}{attr}'] = value
    robot = raw.scene['robot'].data
    for name in ('joint_pos_target', 'joint_vel_target', 'joint_effort_target', 'encoder_bias'):
        tensors[f'robot_{name}'] = getattr(robot, name)
    return tensors


def histories(raw):
    return {f'{group}/{term}': buf for group, terms in
            raw.observation_manager._group_obs_term_history_buffer.items() for term, buf in terms.items()}


def save_boundary(raw, obs, policy, grasp_pairs):
    return {
        'tensors': {key: value.detach().cpu().clone() for key, value in bindings(raw).items()},
        'obs': {key: value.detach().cpu().clone() for key, value in obs.items()},
        'history': {key: (buf._pointer, buf._num_pushes.cpu().clone(), buf._buffer.cpu().clone())
                    for key, buf in histories(raw).items()},
        'policy': {key: value.detach().cpu().clone() for key, value in vars(policy).items()
                   if isinstance(value, torch.Tensor)},
        'policy_scalars': {key: value for key, value in vars(policy).items()
                           if isinstance(value, (str, int, float, bool))},
        'rng': rng_state(),
        'counters': [raw._sim_step_counter, raw.common_step_counter],
        'grasp_pairs': grasp_pairs.tolist(),
        'omitted': [name for name in EXTRA_SIM if f'sim_{name}' not in bindings(raw)]
                   + ['camera history disabled for stock policy', 'derived collision and Jacobian scratch regenerated'],
    }


def broadcast_parent(source, target, lane, dim=0):
    if source.shape[dim] == 1:
        return source.to(target.device).expand_as(target)
    return source.select(dim, lane).unsqueeze(dim).to(target.device).expand_as(target)


def restore_boundary(raw, env, state, lane, expected_target):
    env.reset()
    active = bindings(raw)
    for name, destination in active.items():
        destination.copy_(broadcast_parent(state['tensors'][name], destination, lane))
    raw._sim_step_counter, raw.common_step_counter = state['counters']

    def restore_histories():
        for name, buffer in histories(raw).items():
            pointer, count, values = state['history'][name]
            buffer._pointer = pointer
            buffer._num_pushes.copy_(broadcast_parent(count, buffer._num_pushes, lane))
            buffer._buffer.copy_(broadcast_parent(values, buffer._buffer, lane, dim=1))

    restore_histories()
    raw.sim.forward()
    raw.sim.sense()
    observed = raw.observation_manager.compute(update_history=True)
    errors = {name: float((got - broadcast_parent(state['obs'][name], got, lane)).abs().max().item())
              for name, got in observed.items()}
    mismatched = [name for name, tensor in active.items()
                  if not torch.equal(tensor, broadcast_parent(state['tensors'][name], tensor, lane))]
    actual_targets = raw.xhand_tube_insert_target_indices.tolist()
    restore_histories()
    raw.obs_buf = raw.observation_manager.compute(update_history=False)
    restore_rng(state['rng'])
    if mismatched or max(errors.values()) > 5e-6 or any(x != expected_target for x in actual_targets):
        raise RuntimeError(json.dumps(dict(mismatched=mismatched, obs_errors=errors, targets=actual_targets)))
    return dict(observation_max_absolute_errors=errors, integration_restore_mismatch_fields=mismatched,
                targets=actual_targets, saved_fields=sorted(active), omitted=state['omitted'],
                saved_policy_fields=sorted(state['policy']), saved_observation_histories=sorted(state['history']))
