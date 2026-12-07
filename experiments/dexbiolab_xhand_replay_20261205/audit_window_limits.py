"""Measure each P2 limit independently over a complete post-release window."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from score_post_release import (
    AXIAL_TOLERANCE_M, DRIFT_TOLERANCE_M, LATERAL_TOLERANCE_M, TILT_TOLERANCE_DEG,
    read_reference,
)


def window_quantities(poses, reference):
    root, axis = poses[:, :3], poses[:, 3:6]
    if not np.isfinite(poses).all() or (axis[:, 2] == 0).any():
        raise ValueError('Window contains missing poses or undefined axis-plane intersections')
    xy = root[:, :2] + axis[:, :2] * ((reference.entry_z_m - root[:, 2]) / axis[:, 2])[:, None]
    z = root[:, 2]
    return {
        'lateral_mm': np.linalg.norm(xy - reference.xy_m, axis=1) * 1000,
        'axial_mm': (z - reference.z_m) * 1000,
        'tilt_deg': np.degrees(np.arctan2(np.linalg.norm(axis[:, :2], axis=1), axis[:, 2])),
        'lateral_drift_mm': np.linalg.norm(xy - xy[0], axis=1) * 1000,
        'axial_drift_mm': abs(z - z[0]) * 1000,
    }


def audit_window(poses, reference, dt):
    quantities = window_quantities(poses, reference)
    xy_drift = quantities['lateral_drift_mm']
    z_drift = quantities['axial_drift_mm']
    # Match the scorer's order for ties only. Retain all simultaneous violations.
    series = {
        'tilt': (quantities['tilt_deg'], TILT_TOLERANCE_DEG),
        'lateral': (quantities['lateral_mm'], LATERAL_TOLERANCE_M * 1000),
        'axial': (abs(quantities['axial_mm']), AXIAL_TOLERANCE_M * 1000),
        'drift': (np.maximum(xy_drift, z_drift), DRIFT_TOLERANCE_M * 1000),
    }
    first = {}
    for key, (values, limit) in series.items():
        exceeded = np.flatnonzero(values > limit)
        if len(exceeded):
            i = int(exceeded[0])
            first[key] = dict(substep_from_t0=i, seconds_from_t0=i * dt,
                              value=float(values[i]), limit=limit, unit='deg' if key == 'tilt' else 'mm')
        else:
            first[key] = None
    earliest = min((v['substep_from_t0'] for v in first.values() if v is not None), default=None)
    events = [dict(quantity=key, **item) for key, item in first.items()
              if item is not None and item['substep_from_t0'] == earliest]
    return dict(flags={key: item is not None for key, item in first.items()}, first_per_limit=first,
                first_exceedance=events[0] if events else None, simultaneous_first_exceedances=events,
                window_peak_lateral_drift_mm=float(xy_drift.max()), window_peak_axial_drift_mm=float(z_drift.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original = json.loads(args.results.read_text())['p1_smoke16']
    if hashlib.sha256(args.trace.read_bytes()).hexdigest() != original['artifacts']['substeps.npz']['sha256']:
        raise ValueError('Trace does not match the archived smoke16 trace')
    if hashlib.sha256(args.seats.read_bytes()).hexdigest() != original['run']['seats_sha256']:
        raise ValueError('Seat references do not match the archived smoke16 references')
    seats = json.loads(args.seats.read_text())
    dt = original['run']['physics_dt_s']
    with np.load(args.trace, allow_pickle=False) as data:
        frames = data['frames']
        columns = data['columns'].tolist()
    if columns[:6] != ['root_x', 'root_y', 'root_z', 'axis_x', 'axis_y', 'axis_z']:
        raise ValueError(f'Unexpected frame columns: {columns}')
    records = []
    for entry in original['lanes']:
        lane = entry['lane']
        t0, = entry['p2']['release_ticks']
        count = entry['p2']['window_steps'] + 1
        selected = frames[t0:t0 + count, lane]
        if len(selected) != count or not (selected[:, 8] == 1).all() or (selected[:, 6] != 0).any():
            raise ValueError(f'Lane {lane} does not contain the verified first release window')
        reference = read_reference(seats, tuple(entry['target_hole']))
        records.append(dict(lane=lane, t0=t0, original_first_failure=entry['failure_detail'],
                            **audit_window(selected[:, :6].astype(float), reference, dt)))
    result = dict(episodes=records, window_s=original['run']['window_s'], trace_columns=columns,
                  counts={key: sum(row['flags'][key] for row in records) for key in records[0]['flags']})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
