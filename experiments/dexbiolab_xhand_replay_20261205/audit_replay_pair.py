"""Compare both replay branches using the frozen review gate."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_smoke16 import score_lane
from audit_window_limits import audit_window, window_quantities
from score_post_release import read_reference


def describe(meta, target, trace, seats, lane):
    frames = trace['frames'][:, lane]
    rec = score_lane(meta, target, frames, trace['stages'][:, lane], trace['open_commands'][:, lane],
                     trace['official_hits'][:, lane], seats, lane)
    window = rec['candidates'][0] if rec['candidates'] else None
    first = None
    series = None
    if window and window['full_observation_window']:
        tick = window['release_tick']
        poses = frames[tick:tick + rec['p2']['window_steps'] + 1, :6].astype(float)
        ref = read_reference(seats, tuple(target))
        limits = audit_window(poses, ref, meta['physics_dt_s'])
        events = limits['simultaneous_first_exceedances']
        if events:
            first = dict(physics_substep=tick + events[0]['substep_from_t0'],
                         quantities=[v['quantity'] for v in events])
        series = window_quantities(poses, ref)
    return dict(release_substeps=rec['p2']['release_ticks'], first_exceedance=first,
                verdict=rec['verdict'], failure_reason=rec['failure_reason'],
                official_hit_step=rec['first_official_hit_control_step'],
                horizon_reached=rec['horizon_reached']), series


def compare_lane(meta, target, traces, seats, plan, lane):
    (a, series_a), (b, series_b) = [describe(meta, target, trace, seats, lane) for trace in traces]
    events_differ = [key for key in a if a[key] != b[key]]
    first_differences = []
    for field in events_differ:
        values = [a[field], b[field]]
        at = None
        if field == 'release_substeps':
            unmatched = set(values[0]).symmetric_difference(values[1])
            at = min(unmatched, default=None)
        elif field == 'first_exceedance':
            at = min((v['physics_substep'] for v in values if v is not None), default=None)
        elif field == 'official_hit_step':
            at = (min(v for v in values if v is not None) - 1) * meta['decimation']
        first_differences.append(dict(field=field, physics_substep=at, A=values[0], A_prime=values[1]))
    maxima = {}
    if series_a is not None and series_b is not None:
        release_tick = min(a['release_substeps'][0], b['release_substeps'][0])
        for key in series_a:
            delta = abs(series_a[key] - series_b[key])
            bound = plan['strict_replay_difference_bound_deg' if key.endswith('_deg')
                         else 'strict_replay_difference_bound_mm']
            maxima[key] = float(delta.max())
            exceeded = np.flatnonzero(delta >= bound)
            if len(exceeded):
                i = int(exceeded[0])
                first_differences.append(dict(field=key, physics_substep=release_tick + i,
                                              substep_from_release=i, A=float(series_a[key][i]),
                                              A_prime=float(series_b[key][i]),
                                              absolute_difference=float(delta[i]), bound=bound,
                                              max_absolute_difference=maxima[key]))
    else:
        first_differences.append(dict(field='incomplete_paired_release_window', physics_substep=None))
    first = min(first_differences, key=lambda v: float('inf') if v['physics_substep'] is None
                else v['physics_substep'], default=None)
    # Record the earliest raw mismatch even when the acceptance criteria pass.
    block_a, block_b = [trace['frames'][:, lane] for trace in traces]
    raw_indices = np.argwhere(block_a != block_b)
    raw_first = None
    if len(raw_indices):
        tick, column = map(int, raw_indices[0])
        raw_first = dict(physics_substep=tick, field=str(traces[0]['columns'][column]),
                         A=float(block_a[tick, column]), A_prime=float(block_b[tick, column]))
    return dict(lane=lane, target_hole=target, A=a, A_prime=b, paired_valid=first is None,
                continuous_values_exactly_equal=(bool(maxima) and all(value == 0 for value in maxima.values())),
                first_acceptance_divergence=first, first_raw_divergence=raw_first,
                max_absolute_difference=maxima, disagreements=first_differences)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--seats', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.run / 'run.json').read_text())
    plan = json.loads(args.plan.read_text())
    seats = json.loads(args.seats.read_text())
    actual_targets = meta['actual_targets']
    if actual_targets['A'] != meta['targets'] or actual_targets['A_prime'] != meta['targets']:
        raise ValueError('The two branches did not start with the same fixed target holes')
    with np.load(args.run / 'A.npz', allow_pickle=False) as a, np.load(args.run / 'A_prime.npz', allow_pickle=False) as b:
        traces = [dict(trace) for trace in (a, b)]
    for key in ('actions', 'stages', 'open_commands', 'columns'):
        np.testing.assert_array_equal(traces[0][key], traces[1][key])
    records = [compare_lane(meta, target, traces, seats, plan, lane)
               for lane, target in enumerate(meta['targets'])]
    keys = sorted({key for row in records for key in row['max_absolute_difference']})
    maxima = {key: max(row['max_absolute_difference'][key] for row in records if key in row['max_absolute_difference'])
              for key in keys}
    passed = sum(row['paired_valid'] for row in records)
    result = dict(plan=plan, checkpoint_control_step=meta['checkpoint_control_step'],
                  refreshed_first_observations_equal=meta['refreshed_first_observations_equal'],
                  action_tape_source_sha256=meta['action_tape_source_sha256'],
                  actual_targets=actual_targets,
                  exact_continuous_quantity_pairs=sum(row['continuous_values_exactly_equal'] for row in records),
                  valid_pairs=passed, total_pairs=len(records), max_absolute_difference=maxima,
                  checkpoint_usable_for_tested_branching=passed == len(records), records=records)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
