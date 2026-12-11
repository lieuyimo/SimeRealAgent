"""Pin archived per-lane DexBioLab goals while preserving the native RNG stride."""

import inspect

import torch
from src.tasks.task_goals import install_task_goal_provider


def pin_tube_insert_targets(raw, targets):
    expected = torch.tensor(targets, dtype=torch.long, device=raw.device)
    if tuple(expected.shape) != (raw.num_envs, 2):
        raise ValueError('The tape must supply a row and column for every replay lane')
    term = raw.event_manager.get_term_cfg('reset_xhand_tube_insert_tube_and_target')
    native = term.func
    defaults = inspect.signature(native).parameters

    def provider(task_id, env_ids):
        if task_id != 'XHand-Tube-Insert':
            raise ValueError(f'Unexpected replay goal request for {task_id}')
        return expected[env_ids]

    def reset_with_pinned_goals(env, env_ids, **params):
        native(env, env_ids, **params)
        count = env.num_envs if env_ids is None else int(env_ids.numel())
        if count == 0:
            return
        # Source draws still occur in the native reset. Consume only the two skipped
        # target draws, outside the native reset and before any later reset events.
        for extent, index in (('rows', 'target_row_idx'), ('cols', 'target_col_idx')):
            if params.get(index, defaults[index].default) is None:
                torch.randint(0, params.get(extent, defaults[extent].default), (count, 1), device=env.device)

    install_task_goal_provider(raw, provider)
    term.func = reset_with_pinned_goals
