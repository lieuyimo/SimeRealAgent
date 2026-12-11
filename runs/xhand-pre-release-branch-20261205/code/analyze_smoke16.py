"""Score the 16-lane trace on CPU and report release diagnostics by lane."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from score_post_release import Frame, StableWindow, read_reference


# Stage values in the pinned DexBioLab XHandTubeInsertStage.
LIFT, RELEASE, DONE = 3, 8, 9
FAILURE_CATEGORIES = ('axial_offset', 'lateral', 'tilt', 'peak_drift',
                      'hand_recontact', 'horizon', 'other')
GEOMETRIC_METRICS = ('axial_offset_mm', 'lateral_offset_mm', 'tilt_deg',
                     'peak_lateral_drift_mm', 'peak_axial_drift_mm')


def first_step(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) + 1 if len(indices) else None


def release_diagnostics(frames, contact_valid, release_ticks, reference, window_steps, decimation):
    candidates = []
    for tick in release_ticks:
        rows = frames[tick:tick + window_steps + 1, :6]
        root, axis = rows[:, :3].astype(float), rows[:, 3:6].astype(float)
        pose_valid = np.isfinite(rows).all(axis=1) & (np.linalg.norm(axis, axis=1) > 0)
        xy_valid = pose_valid & (axis[:, 2] != 0)
        intersect = np.full((len(rows), 2), np.nan)
        scale = (reference.entry_z_m - root[xy_valid, 2]) / axis[xy_valid, 2]
        intersect[xy_valid] = root[xy_valid, :2] + scale[:, None] * axis[xy_valid, :2]
        full = len(rows) == window_steps + 1
        contacts = contact_valid[tick:tick + len(rows)]
        complete = full and bool(contacts.all() and pose_valid.all())
        candidates.append(dict(
            release_tick=tick, release_control_step=tick // decimation + 1,
            captured_substeps=len(rows), full_observation_window=complete,
            continuous_zero_hand_contact=(bool((frames[tick:tick + len(rows), 6] == 0).all())
                                          if full and contacts.all() else None),
            axial_offset_mm=float((root[0, 2] - reference.z_m) * 1000) if pose_valid[0] else None,
            lateral_offset_mm=(float(np.linalg.norm(intersect[0] - reference.xy_m) * 1000)
                               if xy_valid[0] else None),
            tilt_deg=(float(np.degrees(np.arctan2(np.linalg.norm(axis[0, :2]), axis[0, 2])))
                      if pose_valid[0] else None),
            peak_lateral_drift_mm=(float(np.linalg.norm(intersect - intersect[0], axis=1).max() * 1000)
                                   if full and xy_valid.all() else None),
            peak_axial_drift_mm=(float(np.abs(root[:, 2] - root[0, 2]).max() * 1000)
                                 if full and pose_valid.all() else None),
        ))
    return candidates


def classify(p2, candidates, first_open, bad_contact, bad_pose):
    if p2['status'] == 'success':
        return 'success', None
    if p2['status'] == 'invalid_seat_reference':
        return 'unknown', 'invalid_seat_reference'
    if bad_contact:
        return 'unknown', 'missing_contact_evidence'
    if bad_pose:
        return 'unknown', 'missing_pose_evidence'
    invalidated = p2['invalidated_windows']
    if candidates and not candidates[-1]['full_observation_window']:
        if not any(event['release_tick'] == candidates[-1]['release_tick'] for event in invalidated):
            return 'unknown', 'observation_window_incomplete'
    if invalidated:
        reason = invalidated[-1]['reason']
        return 'failure', {'lateral_offset': 'lateral'}.get(reason, reason if reason in FAILURE_CATEGORIES else 'other')
    if first_open is None or not candidates:
        return 'failure', 'horizon'
    raise ValueError('No evidence explaining an unsuccessful complete window')


def score_lane(meta, target, frames, stages, commands, hit_history, seat_document, lane):
    reference = read_reference(seat_document, tuple(target))
    scorer = StableWindow(reference, meta['physics_dt_s'], meta['window_s'])
    decimation = meta['decimation']
    contact_valid = (frames[:, 8] == 1) & np.isfinite(frames[:, 6]) & (frames[:, 6] >= 0)
    contact_valid &= frames[:, 6] == np.floor(frames[:, 6])
    pose_valid = np.isfinite(frames[:, :6]).all(axis=1) & (np.linalg.norm(frames[:, 3:6], axis=1) > 0)
    for index, (stage, opened) in enumerate(zip(stages, commands)):
        start, end = index * decimation, (index + 1) * decimation
        for tick in range(start, end):
            row = frames[tick]
            pairs = int(row[6]) if contact_valid[tick] else None
            grasp = (LIFT <= stage < RELEASE and pairs is not None and pairs > 0
                     and reference is not None and row[7] > reference.entry_z_m)
            root, axis = (tuple(row[:3]), tuple(row[3:6])) if pose_valid[tick] else (None, None)
            scorer.observe(Frame(tick, bool(opened), grasp, pairs, seat_document['tube_root_body'], root, axis))
        if stage >= DONE and scorer.success_tick is not None:
            break
    effective_steps = index + 1
    hit_horizon = effective_steps == meta['horizon_control_steps']
    p2 = scorer.result(at_horizon=hit_horizon)
    assert reference is not None or not p2['release_ticks']
    candidates = release_diagnostics(frames[:end], contact_valid[:end], p2['release_ticks'],
                                     reference, scorer.required_ticks, decimation)
    relevant_contact = np.repeat((stages[:effective_steps] >= LIFT) &
                                 ((stages[:effective_steps] < RELEASE) | commands[:effective_steps]), decimation)
    bad_contact = int((relevant_contact & ~contact_valid[:end]).sum())
    bad_pose = int((np.repeat(commands[:effective_steps], decimation) & ~pose_valid[:end]).sum())
    opened_at = first_step(commands[:effective_steps])
    verdict, reason = classify(p2, candidates, opened_at, bad_contact, bad_pose)
    first_hit = first_step(hit_history[:effective_steps])
    if candidates:
        first_release = candidates[0]['release_control_step']
    else:
        first_release = None
    invalidated = p2['invalidated_windows']
    detail = invalidated[-1]['reason'] if invalidated else None
    if reason == 'horizon':
        detail = 'no_release_open_command' if opened_at is None else 'no_verified_detachment'
    return dict(lane=lane, target_hole=target, official_hit=(first_hit is not None),
                first_official_hit_control_step=first_hit,
                release_stage_control_step=first_step(stages[:effective_steps] >= RELEASE),
                first_open_control_step=opened_at, first_release_control_step=first_release,
                release_completed_control_step=first_step(stages[:effective_steps] >= DONE),
                horizon_reached=hit_horizon, effective_control_steps=effective_steps,
                verdict=verdict, failure_reason=(reason if verdict == 'failure' else None),
                unknown_reason=(reason if verdict == 'unknown' else None),
                failure_detail=(detail if verdict == 'failure' else None),
                invalid_relevant_contact_substeps=bad_contact, invalid_open_pose_substeps=bad_pose,
                candidates=candidates, p2=p2,
                **{name: candidates[0][name] if candidates else None for name in GEOMETRIC_METRICS})


def distribution(values):
    available = [value for value in values if value is not None]
    out = {'n': len(available), 'missing': len(values) - len(available)}
    keys = ('min', 'p25', 'median', 'p75', 'max')
    percentiles = np.percentile(available, (0, 25, 50, 75, 100), method='linear') if available else [None] * 5
    out.update(zip(keys, percentiles))
    out['mean'] = float(np.mean(available)) if available else None
    out['sample_stddev'] = float(np.std(available, ddof=1)) if len(available) >= 2 else None
    return out


def analyze(run, seat_path):
    meta = json.loads((run / 'run.json').read_text())
    seat_document = json.loads(seat_path.read_text())
    if hashlib.sha256(seat_path.read_bytes()).hexdigest() != meta['seats_sha256']:
        raise ValueError('Trace and seat reference have different hashes')
    lanes = meta['lanes']
    horizon = meta['horizon_control_steps']
    decimation = meta['decimation']
    with np.load(run / 'substeps.npz', allow_pickle=False) as trace:
        frames, stages, commands, hit_history, actions = (
            trace[k] for k in ('frames', 'stages', 'open_commands', 'official_hits', 'actions')
        )
        columns = tuple(trace['columns'])
    if columns != ('root_x', 'root_y', 'root_z', 'axis_x', 'axis_y', 'axis_z',
                   'hand_tube_pairs', 'source_tip_z', 'contact_valid'):
        raise ValueError(f'Unexpected trace columns: {columns}')
    if not (frames.shape == (horizon * decimation, lanes, len(columns))
            and stages.shape == commands.shape == hit_history.shape == actions.shape[:2] == (horizon, lanes)
            and len(meta['targets']) == lanes):
        raise ValueError('Trace does not contain the announced first-episode substeps and controls')
    if (hit_history[:-1] & ~hit_history[1:]).any():
        raise ValueError('Official latch returned to false')
    np.testing.assert_array_equal(commands, (stages >= RELEASE) & (actions[:, :, 7:] == 0).all(axis=2))
    records = [score_lane(meta, target, frames[:, lane], stages[:, lane], commands[:, lane],
                          hit_history[:, lane], seat_document, lane)
               for lane, target in enumerate(meta['targets'])]
    verdicts = Counter(record['verdict'] for record in records)
    failures = Counter(record['failure_reason'] for record in records if record['verdict'] == 'failure')
    unknowns = Counter(record['unknown_reason'] for record in records if record['verdict'] == 'unknown')
    metrics = {metric: distribution([record[metric] for record in records]) for metric in GEOMETRIC_METRICS}
    offsets = [record['axial_offset_mm'] for record in records]
    signs = dict(positive=sum(x is not None and x > 0 for x in offsets),
                 negative=sum(x is not None and x < 0 for x in offsets),
                 zero=sum(x is not None and x == 0 for x in offsets),
                 missing=offsets.count(None))
    metrics['axial_offset_mm']['sign_counts'] = signs
    metrics['axial_offset_mm']['all_same_nonzero_sign'] = lanes in (signs['positive'], signs['negative'])
    metrics['first_official_hit_control_step'] = distribution([r['first_official_hit_control_step'] for r in records])
    metrics['open_with_contact_samples'] = distribution([r['p2']['open_with_contact_samples'] for r in records])
    return dict(
        run=meta, excluded_from_formal_statistics=True, episodes=lanes, lanes=records,
        conclusion_counts={key: verdicts[key] for key in ('success', 'failure', 'unknown')},
        failure_reason_distribution={key: failures[key] for key in FAILURE_CATEGORIES},
        unknown_reason_distribution=unknowns, distributions=metrics,
        official_hit_episodes=sum(r['official_hit'] for r in records),
        official_hit_without_p2_success_episodes=sum(
            r['official_hit'] and not r['p2']['success_events'] for r in records),
        official_hit_with_measured_failure_episodes=sum(
            r['official_hit'] and r['verdict'] == 'failure' for r in records),
        released_episodes=sum(r['first_release_control_step'] is not None for r in records),
        release_events=sum(r['p2']['release_events'] for r in records),
        release_completed_episodes=sum(r['release_completed_control_step'] is not None for r in records),
        horizon_reached_episodes=sum(r['horizon_reached'] for r in records),
        full_first_release_window_episodes=sum(
            bool(r['candidates'] and r['candidates'][0]['full_observation_window']) for r in records),
        target_holes=[list(hole) for hole in sorted({tuple(r['target_hole']) for r in records})],
        axial_failure_holes=[list(hole) for hole in sorted({
            tuple(r['target_hole']) for r in records if r['failure_reason'] == 'axial_offset'})],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run, args.seats)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
