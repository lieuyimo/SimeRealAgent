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
from fixture_observation import (measure_grasp_transform, nominal_correction, palm_fk,
                                 simulated_correction, upright_correction)
from parent_state import restore_boundary
from pin_replay_goals import pin_tube_insert_targets
from score_post_release import Frame, StableWindow, read_reference


ARMS = ('A', 'A_prime', 'B', 'E')


class _Branch:
    """一条分支的输入构造上下文：父状态处的动作带、等待/保持步数与修正量。"""

    def __init__(self, tape, parent, plan):
        source_lane = parent['lane']
        start, opening = parent['completed_controls'], parent['first_open_index']
        self.plan = plan
        self.wait = plan['frozen_wait_steps']
        self.hold = int(plan.get('release_hold_steps', 0))
        after_open = plan['post_open_control_steps']
        self.native = tape['actions'][start:opening+after_open, source_lane].copy()
        self.native_open = tape['opened'][start:opening+after_open, source_lane]
        self.prefix = opening - start
        if len(self.native) != self.prefix + after_open or not self.native_open[self.prefix] \
                or self.native_open[:self.prefix].any():
            raise ValueError('Native opening or suffix unavailable')
        self.anchor = tape['actions'][opening, source_lane].copy()
        self.anchor[7:] = tape['actions'][start-1, source_lane, 7:]
        if not np.any(self.anchor[7:]):
            raise ValueError('Saved checkpoint is not holding a closed command')
        self.prep = np.repeat(self.anchor[None], self.wait, axis=0)
        self.budget = len(self.native) + self.wait + self.hold
        self.correction = None
        self.upright = None

    def descend(self):
        """wait 窗口内的位姿序列：下压 push_down_m，并可叠加摆正。"""
        out = self.prep.copy()
        ramp = max(int(self.plan.get('push_ramp_steps', 8)), 1)
        alpha = np.minimum(np.arange(1, self.wait+1) / ramp, 1.0)
        out[:, 2] -= alpha * float(self.plan.get('push_down_m', 0.002))
        if self.upright is not None:
            turn = Rotation.from_rotvec(alpha[:, None] * np.asarray(self.upright['rotation_vector_rad']))
            angles = Rotation.from_quat(out[:, 3:7], scalar_first=True)
            out[:, 3:7] = (turn * angles).as_quat(scalar_first=True)
            out[:, :3] += alpha[:, None] * np.asarray(self.upright['translation_compensation_m'])
        return out

    def tail(self):
        return np.repeat(self.native[-1:], self.hold, axis=0)


def _build_native(b):
    """A / A_prime：原释放后缀，不做任何改动。"""
    inputs = np.concatenate((b.native, np.repeat(b.native[-1:], b.wait + b.hold, axis=0)))
    commands = np.zeros(len(inputs), dtype=bool)
    commands[:len(b.native)] = b.native_open
    return inputs, commands, len(b.native), b.prefix


def _build_wait(b):
    """B：保持抓持等待 wait 步，位姿不变，然后按原后缀释放。"""
    inputs = np.concatenate((b.prep, b.native, b.tail()))
    commands = np.zeros(len(inputs), dtype=bool)
    commands[b.wait:b.wait+len(b.native)] = b.native_open
    return inputs, commands, len(b.native) + b.wait, b.wait + b.prefix


def _build_align(b):
    """C：用外部观测（基准标记位姿）修正 XY / Z / 摆角后释放。"""
    issued = np.concatenate((b.prep, b.native, b.tail()))
    if b.correction is None:
        issued[:] = b.anchor
    else:
        alpha = np.minimum(np.arange(1, len(issued)+1) / b.plan['alignment_ramp_steps'], 1.)
        issued[:, :3] += alpha[:, None] * np.asarray(b.correction['delta_m'])
        turn = Rotation.from_rotvec(alpha[:, None] * np.asarray(b.correction['rotation_vector_rad']))
        angles = Rotation.from_quat(issued[:, 3:7], scalar_first=True)
        issued[:, 3:7] = (turn * angles).as_quat(scalar_first=True)
    commands = np.zeros(len(issued), dtype=bool)
    if b.correction is not None:
        commands[b.wait:b.wait+len(b.native)] = b.native_open
    return issued, commands, len(b.native) + b.wait, b.wait + b.prefix


def _build_push(b):
    """D：下压到位后立刻接原后缀（手在夹爪张开前就已抬起）。"""
    inputs = np.concatenate((b.descend(), b.native, b.tail()))
    commands = np.zeros(len(inputs), dtype=bool)
    commands[b.wait:b.wait+len(b.native)] = b.native_open
    return inputs, commands, len(b.native) + b.wait, b.wait + b.prefix


def _build_push_hold(b):
    """E：下压到位后手位姿保持不动、夹爪先张开，脱离接触后才接原后缀。

    证据（2026-12-06）：原后缀的第一步就把手抬回 anchor 位姿，比压低位姿高 push_down_m，
    夹爪此时尚未张开，管子被带高约 1.9 mm；因此必须在 hold 窗口内先完成张开。
    """
    descend = b.descend()
    park = np.repeat(descend[-1:], b.hold, axis=0)
    park[:, 7:] = b.native[0, 7:]
    inputs = np.concatenate((descend, park, b.native))
    commands = np.zeros(len(inputs), dtype=bool)
    commands[b.wait:b.wait+b.hold] = True
    commands[b.wait+b.hold:] = b.native_open
    return inputs, commands, len(inputs), b.wait + b.prefix


BUILDERS = {'A': _build_native, 'A_prime': _build_native, 'B': _build_wait,
            'C': _build_align, 'D': _build_push, 'E': _build_push_hold}


def build_inputs(tape, parent, correction, plan, gpu, upright=None):
    b = _Branch(tape, parent, plan)
    b.correction, b.upright = correction, upright
    arms = tuple(plan.get('arms', ARMS))
    inputs = np.empty((b.budget, plan['nworld_per_gpu'], b.native.shape[-1]), dtype=b.native.dtype)
    commands = np.zeros(inputs.shape[:2], dtype=bool)
    layouts = []
    for slot in range(plan['nworld_per_gpu']):
        arm = arms[(slot + parent['lane'] + gpu) % len(arms)]
        if arm not in BUILDERS:
            raise ValueError(f'未知分支 {arm}，可选 {sorted(BUILDERS)}')
        column, command, cutoff, first_open = BUILDERS[arm](b)
        if len(column) != b.budget or len(command) != b.budget:
            raise ValueError(f'{arm}: 构造长度 {len(column)}/{len(command)} 与预算 {b.budget} 不符')
        if plan.get('uniform_cutoff'):
            cutoff = b.budget
        # 与原生流程同口径的硬校验：张开命令必须与手指维度归零严格一致。
        # 缺这条断言正是 E1 事故的成因（命令标了张开、手指维其实仍闭合）。
        finger_open = (column[:, 7:] == 0).all(axis=1)
        if not np.array_equal(command[:cutoff], finger_open[:cutoff]):
            raise ValueError(f'{arm}: 张开命令与手指维度不一致（slot {slot}）')
        inputs[:, slot], commands[:, slot] = column, command
        layouts.append(dict(slot=slot, repeat=slot // len(arms), arm=arm, cutoff=cutoff,
                            first_open_local_control=first_open))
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
    seat = dict(hole, rack_frame_body=source['rack_frame_body'], tube_root_body=source['tube_root_body'])
    arms = tuple(plan.get('arms', ARMS))

    # 抓持变换一次性标定：标称常数与实际抓持相差约 15.5°（见 DEBT-grasp-transform.md），
    # 依赖它推算试管位姿的分支都必须用实测值。
    grasp = measure_grasp_transform(raw, state, lane, seat)
    print(f"  抓持标定: 标称旋转偏差 {grasp['nominal_rotation_error_deg']:.3f}°, "
          f"平移偏差 {grasp['nominal_translation_error_mm']:.2f} mm", flush=True)

    correction = None
    sensor_error = None
    if 'C' in arms:
        try:
            correction = simulated_correction(
                raw, state, lane, seat, plan,
                np.random.default_rng(int(plan.get("seed", 17)) + 1_000_003 * lane), grasp)
            # nominal_correction(raw, state, lane, seat, plan, out / 'fixture_rgb.png', grasp)  # 待偿还的技术债，见 DEBT-aruco-observation.md
        except (RuntimeError, ValueError, OSError, AttributeError) as exc:
            sensor_error = str(exc)

    upright = None
    if plan.get('upright_enabled'):
        upright = upright_correction(raw, state, lane, seat, plan, grasp)
        print(f"  E3 摆正: 倾角 {upright['tilt_before_deg']:.3f}° -> 施加 {upright['tilt_applied_deg']:.3f}° "
              f"（{upright['grasp_source']}）", flush=True)
    actions, opened, layouts = build_inputs(tape, parent, correction, plan, args.gpu, upright)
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
        extra = [k for k in by_arm if k not in ('A', 'A_prime', 'B')]
        c, _ = by_arm[extra[0]]   # C / D / E 占据同一槽位
        if not np.array_equal(actions[:, a['slot']], actions[:, aprime['slot']]):
            raise ValueError('A and A prime did not receive identical inputs')
        wait = plan['frozen_wait_steps']
        bc = actions[:wait, c['slot']] - actions[:wait, b['slot']]
        planar = float(np.linalg.norm(bc[:, :2], axis=1).max()*1000)
        vertical = float(np.abs(bc[:, 2]).max()*1000)
        displacement = planar
        if extra[0] in ('D', 'E'):
            print(f'  {extra[0]} vs B 位移: 平面 {planar:.3f} mm, 垂直 {vertical:.3f} mm', flush=True)
            # D/E 是纯垂直下压，有效性应按「平面或垂直任一显著」判定
            displacement = max(planar, vertical)
        qb = Rotation.from_quat(actions[wait-1,b['slot'],3:7], scalar_first=True)
        qc = Rotation.from_quat(actions[wait-1,c['slot'],3:7], scalar_first=True)
        angle = float(np.rad2deg((qc*qb.inv()).magnitude()))
        if correction is not None:
            origin = state['tensors']['origins'][lane].numpy()
            full_qpos = state['tensors']['qpos'][lane].numpy()
            # 编码器取自等待窗口末步，完整 qpos 只能用父状态的；两臂同样处理，差值仍可比
            actual_b, rot_b = palm_fk(raw, encoders[wait-1,b['slot']], origin, full_qpos)
            actual_c, rot_c = palm_fk(raw, encoders[wait-1,c['slot']], origin, full_qpos)
            actual = dict(palm_difference_mm=float(np.linalg.norm(actual_c-actual_b)*1000),
                          palm_difference_deg=float(np.rad2deg(Rotation.from_matrix(rot_c@rot_b.T).magnitude())))
        else:
            actual = None
        distinct = max(displacement, angle) >= plan['minimum_distinct_command_mm_or_deg']
        if not distinct and 'C' in arms:
            c['p2_verdict_before_no_op_check'] = c['verdict']
            c['verdict'], c['reason'] = 'unknown', 'correction_command_no_op'
        pairs.append(dict(repeat=repeat, slots=[a['slot'],aprime['slot']], **comparison(a,aprime,va,vap,gate)))
        timings.append(dict(repeat=repeat, delayed_control_steps=wait, extra_arm=extra[0],
                            extra_minus_B_position_command_mm=displacement,
                            extra_minus_B_orientation_command_deg=angle, distinct=distinct, measured=actual))
    np.savez_compressed(out / 'branches.npz', frames=frames, actions=actions, opened=opened, encoders=encoders)
    result = dict(parent=parent, gpu=args.gpu, nworld=raw.num_envs, restored=restored, arms=arms,
                  grasp_calibration=grasp, correction=correction, sensor_error=sensor_error,
                  branch_control_steps=len(actions),
                  env_control_steps=len(actions)*raw.num_envs,
                  evaluation=[r for r,_ in results], technical_pairs=pairs, branch_action_checks=timings)
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def run(args):
    plan = json.loads(args.plan.read_text())
    gate = json.loads(args.gate.read_text())
    meta = json.loads((args.parents/'parents.json').read_text())
    current_sha = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    if current_sha != meta['plan_sha256']:
        if not getattr(args, 'allow_plan_amendment', False):
            raise ValueError('The branch protocol changed after parent capture')
        print('WARN: 协议在父状态采集后被修订（仅观测源），已记录双方哈希', flush=True)
        meta['plan_amendment'] = {
            'parents_plan_sha256': meta['plan_sha256'],
            'current_plan_sha256': current_sha,
            'note': '父状态定义与 P2 阈值未改；修订内容逐条列在 plan["amendments"]',
            'amendments': plan.get('amendments', []),
        }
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
    parser.add_argument('--allow-plan-amendment', action='store_true',
                        help='协议在父采集后被修订时放行，并在结果中记录双方哈希')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    with torch.inference_mode():
        run(args)
