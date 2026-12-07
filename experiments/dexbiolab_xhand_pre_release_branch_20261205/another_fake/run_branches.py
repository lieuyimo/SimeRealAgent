"""Run four simultaneous paired repeats per saved parent on one V100."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from analyze_smoke16 import classify, release_diagnostics
from audit_window_limits import audit_window, window_quantities
from collect_post_release import OfficialLatch, RslRlVecEnvWrapper, SubstepCapture, make_environment
from fixture_observation import nominal_correction, palm_fk, simulated_correction
from parent_state import restore_boundary
from pin_replay_goals import pin_tube_insert_targets
from score_post_release import Frame, StableWindow, read_reference


ARMS = ('A', 'A_prime', 'B', 'C')


def build_inputs(tape, parent, correction, plan, gpu):
    source_lane = parent['lane']
    start, opening = parent['completed_controls'], parent['first_open_index']
    after_open, wait = plan['post_open_control_steps'], plan['frozen_wait_steps']
    native = tape['actions'][start:opening+after_open, source_lane].copy()
    native_open = tape['opened'][start:opening+after_open, source_lane]
    prefix = opening - start
    if len(native) != prefix + after_open or not native_open[prefix] or native_open[:prefix].any():
        raise ValueError('Native opening or suffix unavailable')
    anchor = tape['actions'][opening, source_lane].copy()
    anchor[7:] = tape['actions'][start-1, source_lane, 7:]
    if not np.any(anchor[7:]):
        raise ValueError('Saved checkpoint is not holding a closed command')
    prep = np.repeat(anchor[None], wait, axis=0)
    budget = len(native) + wait
    inputs = np.empty((budget, plan['nworld_per_gpu'], native.shape[-1]), dtype=native.dtype)
    commands = np.zeros(inputs.shape[:2], dtype=bool)
    layouts = []
    for slot in range(plan['nworld_per_gpu']):
        arm = ARMS[(slot + source_lane + gpu) % 4]
        if arm in ('A', 'A_prime'):
            inputs[:, slot] = np.concatenate((native, np.repeat(native[-1:], wait, axis=0)))
            commands[:len(native), slot] = native_open
            cutoff = len(native)
            first_open = prefix
        else:
            issued = np.concatenate((prep, native))
            if arm == 'C':
                if correction is None:
                    issued[:] = anchor
                else:
                    alpha = np.minimum(np.arange(1, budget+1) / plan['alignment_ramp_steps'], 1.)
                    issued[:, :3] += alpha[:, None] * np.asarray(correction['delta_m'])
                    turn = Rotation.from_rotvec(alpha[:, None] * np.asarray(correction['rotation_vector_rad']))
                    angles = Rotation.from_quat(issued[:, 3:7], scalar_first=True)
                    issued[:, 3:7] = (turn * angles).as_quat(scalar_first=True)
            inputs[:, slot] = issued
            if arm != 'C' or correction is not None:
                commands[wait:, slot] = native_open
            cutoff = budget
            first_open = wait + prefix
        layouts.append(dict(slot=slot, repeat=slot//4, arm=arm, cutoff=cutoff, first_open_local_control=first_open))
    return inputs, commands, layouts


def evaluate_slot(frames, opened, layout, reference, parent, dt, decimation, plan, correction, epoch):
    cutoff = layout['cutoff']
    used = frames[:cutoff*decimation]
    valid = (used[:, 8] == 1) & np.isfinite(used).all(axis=1)
    scorer = StableWindow(reference, dt)
    scorer.grasp_seen = parent['hand_tube_pairs'] > 0
    for tick, row in enumerate(used):
        scorer.observe(Frame(tick, bool(opened[tick//decimation]), False, int(row[6]) if valid[tick] else None,
                             reference.tube_id, tuple(row[:3]), tuple(row[3:6])))
    p2 = scorer.result(at_horizon=True)
    candidates = release_diagnostics(used, valid, p2['release_ticks'], reference, scorer.required_ticks, decimation)
    opens = np.flatnonzero(opened[:cutoff])
    verdict, reason = classify(p2, candidates, int(opens[0])+1 if len(opens) else None,
                               int((~valid).sum()), 0)
    closed_steps = layout['first_open_local_control']
    before = used[:closed_steps*decimation]
    maintained = bool(parent['hand_tube_pairs'] > 0)
    if closed_steps:
        per_substep = ((before[:, 6] > 0) & (before[:, 8] == 1)).reshape(closed_steps, decimation)
        maintained &= bool(per_substep.any(axis=1).all() and per_substep[-1, -1])
    if layout['arm'] == 'C' and correction is None:
        verdict, reason = 'unknown', 'fixture_observation_unavailable'
    elif not maintained:
        verdict, reason = 'unknown', 'grasp_not_maintained_until_open'
    first = None
    values = None
    if candidates and candidates[0]['full_observation_window']:
        tick = candidates[0]['release_tick']
        pose = used[tick:tick + scorer.required_ticks+1, :6].astype(float)
        limits = audit_window(pose, reference, dt)
        events = limits['simultaneous_first_exceedances']
        first = dict(tick=tick+events[0]['substep_from_t0'],
                     quantities=[event['quantity'] for event in events]) if events else None
        values = window_quantities(pose, reference)
    return dict(layout, verdict=verdict, reason=reason, p2=p2, first_exceedance=first, candidates=candidates,
                grasp_maintained=maintained, invalid_samples=int((~valid).sum()),
                parent_boundary_absolute_substep=epoch), values


def comparison(a, a_prime, va, vb, bounds):
    checks = {
        'release_substeps': (a['p2']['release_ticks'], a_prime['p2']['release_ticks']),
        'first_exceedance': (a['first_exceedance'], a_prime['first_exceedance']),
        'verdict': (a['verdict'], a_prime['verdict']),
    }
    differing = []
    for key, (x, y) in checks.items():
        if x == y:
            continue
        tick = None
        if key == 'release_substeps':
            tick = min(set(x).symmetric_difference(y), default=None)
        if key == 'first_exceedance':
            tick = min(z['tick'] for z in (x, y) if z is not None)
        differing.append(dict(field=key, tick=tick, A=x, A_prime=y))
    maxima = {}
    if va is None or vb is None:
        differing.append(dict(field='missing_complete_window', tick=None))
    else:
        for key in va:
            delta = np.abs(va[key]-vb[key])
            maxima[key] = float(delta.max())
            bound = bounds['strict_replay_difference_bound_deg' if key.endswith('_deg')
                           else 'strict_replay_difference_bound_mm']
            failed = np.flatnonzero(delta >= bound)
            if len(failed):
                k = int(failed[0])
                tick = min(a['p2']['release_ticks'][0], a_prime['p2']['release_ticks'][0])+k
                differing.append(dict(field=key, tick=tick, delta=float(delta[k]), bound=bound))
    first = min(differing, key=lambda v: float('inf') if v['tick'] is None else v['tick'], default=None)
    return dict(valid=not differing, first_divergence=first, max_absolute_difference=maxima,
                differing_fields=differing)


def run_one(raw, env, capture, latch, tape, parent, state, source, args, plan, gate):
    lane = parent['lane']
    out = args.output / f'parent-{lane:02d}'
    out.mkdir()
    restored = restore_boundary(raw, env, state, lane, parent['target'])
    capture.record()
    boundary_contact = capture.buffer[0, :, 6:].cpu().numpy()
    capture.index = 0
    restored['recorded_parent_hand_contacts'] = parent['hand_tube_pairs']
    restored['restored_hand_contact_counts'] = boundary_contact[:, 0].tolist()
    if not ((boundary_contact[:, 0] > 0) & (boundary_contact[:, 2] == 1)).all():
        raise ValueError('At least one restored slot lacks verified grasp or contact capacity')
    hole = next(hole for hole in source['holes'] if hole['hole_id'] == parent['target'])
    try:
        correction = simulated_correction(
            raw, state, lane, dict(hole, rack_frame_body=source['rack_frame_body']), plan,
            np.random.default_rng(int(plan.get("seed", 17)) + 1_000_003 * lane))
        # nominal_correction(raw, state, lane, dict(hole, rack_frame_body=source['rack_frame_body']), plan, out / 'fixture_rgb.png')  # 待偿还的技术债，见 DEBT-aruco-observation.md
        sensor_error = None
    except (RuntimeError, ValueError, OSError, AttributeError) as exc:
        correction = None
        sensor_error = str(exc)
    actions, opened, layouts = build_inputs(tape, parent, correction, plan, args.gpu)
    if parent['completed_controls']+len(actions) >= plan['native_horizon_control_steps']:
        raise ValueError('Common branch budget exceeds the native horizon')
    samples, proprio = [], []
    latch.hit.zero_()
    for action in torch.as_tensor(actions, device=raw.device):
        obs, _, done, _ = env.step(action)
        if bool(done.any()):
            raise RuntimeError('Unexpected termination before the branch budget ended')
        samples.append(capture.take_control_step())
        proprio.append(obs['current_qpos'].cpu().numpy().copy())
    frames = np.concatenate(samples)
    encoders = np.stack(proprio)
    ref = read_reference(source, tuple(parent['target']))
    epoch = parent['completed_controls'] * raw.cfg.decimation
    results = [evaluate_slot(frames[:, slot], opened[:, slot], layout, ref, parent, raw.physics_dt,
                             raw.cfg.decimation, plan, correction, epoch)
               for slot, layout in enumerate(layouts)]
    pairs = []
    timings = []
    for repeat in range(4):
        by_arm = {r['arm']: (r, values) for r, values in results if r['repeat'] == repeat}
        a, va = by_arm['A']
        aprime, vap = by_arm['A_prime']
        b, _ = by_arm['B']
        c, _ = by_arm['C']
        if not np.array_equal(actions[:, a['slot']], actions[:, aprime['slot']]):
            raise ValueError('A and A prime did not receive identical inputs')
        wait = plan['frozen_wait_steps']
        bc = actions[:wait, c['slot']] - actions[:wait, b['slot']]
        displacement = float(np.linalg.norm(bc[:, :3], axis=1).max()*1000)
        qb = Rotation.from_quat(actions[wait-1,b['slot'],3:7], scalar_first=True)
        qc = Rotation.from_quat(actions[wait-1,c['slot'],3:7], scalar_first=True)
        angle = float(np.rad2deg((qc*qb.inv()).magnitude()))
        if correction is not None:
            origin = state['tensors']['origins'][lane].numpy()
            actual_b, rot_b = palm_fk(raw, encoders[wait-1,b['slot']], origin)
            actual_c, rot_c = palm_fk(raw, encoders[wait-1,c['slot']], origin)
            actual = dict(palm_difference_mm=float(np.linalg.norm(actual_c-actual_b)*1000),
                          palm_difference_deg=float(np.rad2deg(Rotation.from_matrix(rot_c@rot_b.T).magnitude())))
        else:
            actual = None
        distinct = max(displacement, angle) >= plan['minimum_distinct_command_mm_or_deg']
        if not distinct and correction is not None:
            c['p2_verdict_before_no_op_check'] = c['verdict']
            c['verdict'], c['reason'] = 'unknown', 'correction_command_no_op'
        pairs.append(dict(repeat=repeat, slots=[a['slot'],aprime['slot']], **comparison(a,aprime,va,vap,gate)))
        timings.append(dict(repeat=repeat, delayed_control_steps=wait,
                            C_minus_B_position_command_mm=displacement,
                            C_minus_B_orientation_command_deg=angle, distinct=distinct, measured=actual))
    np.savez_compressed(out / 'branches.npz', frames=frames, actions=actions, opened=opened, encoders=encoders)
    result = dict(parent=parent, gpu=args.gpu, nworld=raw.num_envs, restored=restored,
                  correction=correction, sensor_error=sensor_error, branch_control_steps=len(actions),
                  env_control_steps=len(actions)*raw.num_envs,
                  evaluation=[r for r,_ in results], technical_pairs=pairs, branch_action_checks=timings)
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def run(args):
    plan = json.loads(args.plan.read_text())
    gate = json.loads(args.gate.read_text())
    meta = json.loads((args.parents/'parents.json').read_text())
    if hashlib.sha256(args.plan.read_bytes()).hexdigest() != meta['plan_sha256']:
        raise ValueError('The branch protocol changed after parent capture')
    raw, source, revision = make_environment(args, plan['nworld_per_gpu'])
    if revision != meta['revision'] or raw.max_episode_length != plan['native_horizon_control_steps']:
        raise ValueError('Branch environment differs from parent capture')
    pin_tube_insert_targets(raw, meta['targets'])
    env = RslRlVecEnvWrapper(raw)
    try:
        env.reset()
        latch = OfficialLatch(raw.termination_manager.get_term_cfg('success'),
                              torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device))
        capture = SubstepCapture(raw, source)
        with np.load(args.parents/'nominal_tape.npz', allow_pickle=False) as archive:
            tape = dict(archive)
        selected = [p for p in meta['parents'] if p['lane'] in args.lanes]
        for parent in selected:
            lane = parent['lane']
            state = torch.load(args.parents/parent['file'], map_location='cpu', weights_only=False)
            print(f'gpu={args.gpu} parent={lane} boundary={parent["completed_controls"]}', flush=True)
            try:
                record = run_one(raw, env, capture, latch, tape, parent, state, source, args, plan, gate)
            except (ValueError, RuntimeError) as exc:
                out = args.output / f'parent-{lane:02d}'
                out.mkdir(exist_ok=True)
                record = dict(parent=parent, gpu=args.gpu, status='aborted', error=str(exc))
                (out/'result.json').write_text(json.dumps(record,indent=2)+'\n')
                raise
            print(f'gpu={args.gpu} parent={lane} paired={sum(p["valid"] for p in record["technical_pairs"])} '
                  f'sensor_error={record["sensor_error"]}', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('seats', 'plan', 'gate', 'parents', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--lanes', type=int, nargs='+', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with torch.inference_mode():
        run(args)
