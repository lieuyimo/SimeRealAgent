"""Assert the release-window cases at the official physical sampling rate."""

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

from score_official import PREVIOUS, audit
from score_post_release import Frame, OfficialLatch, StableWindow, read_reference


DIRECTORY = Path(__file__).resolve().parent
PHYSICS_DT = 1 / 750
TICKS = 750


def check_termination_latch(seats):
    term = SimpleNamespace(func=lambda env, **params: env["native_hit"])
    latch = OfficialLatch(term, False)
    cases = []
    for native_hit, expected_latch in ((False, False), (True, True), (False, True)):
        terminate = term.func({"native_hit": native_hit})
        assert terminate is False and latch.hit is expected_latch
        cases.append(dict(native_hit=native_hit, official_hit=latch.hit, terminate=terminate))
    missing_fields = []
    for key in ('seat_xy_m', 'seat_z_m'):
        incomplete = copy.deepcopy(seats)
        del incomplete['holes'][0][key]
        scorer = StableWindow(read_reference(incomplete, tuple(incomplete['holes'][0]['hole_id'])), PHYSICS_DT)
        status = scorer.result(at_horizon=False)['status']
        assert status == 'invalid_seat_reference'
        missing_fields.append(dict(missing=key, status=status))
    return dict(synthetic_official_latch=cases, missing_seat_reference=missing_fields)


def check_cases(seats):
    reference = read_reference(seats, (2, 0))
    if reference is None:
        raise AssertionError('Synthetic case site has no validated reference')
    x, y = reference.xy_m
    z = reference.z_m
    body = reference.tube_id
    upright = (0.0, 0.0, 1.0)
    score = []
    cases = (
        ('open_but_palm_supports', 0, 0, [], 'failed'),
        ('recontact_at_0p4_s', 1, 0, ['hand_recontact'], 'failed'),
        ('stable_continuous_1_s', 1, 1, [], 'success'),
        ('detaches_again_after_recontact', 2, 1, ['hand_recontact'], 'success'),
        ('slides_and_returns', 1, 0, ['peak_drift'], 'failed'),
        ('topples_and_finishes_upright', 1, 0, ['tilt'], 'failed'),
        ('wrong_tube', 1, 0, ['wrong_tube'], 'failed'),
        ('wrong_hole', 1, 0, ['wrong_hole'], 'failed'),
        ('held_at_cutoff', 0, 0, [], 'insufficient_evidence'),
        ('release_substep_missing', 0, 0, [], 'insufficient_evidence'),
        ('missing_contact_at_t0', 0, 0, [], 'insufficient_evidence'),
        ('missing_pose_in_window', 1, 0, ['missing_pose'], 'insufficient_evidence'),
        ('window_one_substep_short', 1, 0, [], 'insufficient_evidence'),
        ('no_grasp_evidence', 0, 0, [], 'failed'),
        ('invalid_seat_reference', 0, 0, [], 'invalid_seat_reference'),
    )
    for name, releases, successes, reasons, status in cases:
        scorer_ref = None if name == 'invalid_seat_reference' else reference
        scorer = StableWindow(scorer_ref, PHYSICS_DT)
        scorer.observe(Frame(0, False, name != 'no_grasp_evidence', 1, body, (x, y, z), upright))
        last = {'detaches_again_after_recontact': 1062, 'held_at_cutoff': 0,
                'window_one_substep_short': TICKS}.get(name, TICKS + 10)
        for tick in range(1, last + 1):
            if name == 'release_substep_missing' and tick == 1:
                continue
            contacts = 0
            if name == 'open_but_palm_supports' or (name == 'recontact_at_0p4_s' and tick >= 301):
                contacts = 1
            if name == 'detaches_again_after_recontact' and 301 <= tick <= 310:
                contacts = 1
            if name == 'missing_contact_at_t0' and tick == 1:
                contacts = None
            root = (x, y, z)
            axis = upright
            tube_id = body
            if name == 'slides_and_returns' and tick == 150:
                root = (x + 0.0015, y, z)
            if name == 'topples_and_finishes_upright' and tick == 150:
                axis = (1.0, 0.0, 0.0)
            if name == 'wrong_hole':
                root = (*reference.hole_centers[(2, 1)], z)
            if name == 'wrong_tube':
                tube_id = 'different_tube'
            if name == 'missing_pose_in_window' and tick == 200:
                root = None
            scorer.observe(Frame(tick, True, False, contacts, tube_id, root, axis))
        result = scorer.result(at_horizon=(status == 'failed'))
        expected = dict(release_events=releases, success_events=successes,
                        invalidation_reasons=reasons, status=status)
        actual = {key: result[key] for key in ('release_events', 'success_events', 'status')}
        actual['invalidation_reasons'] = [event['reason'] for event in result['invalidated_windows']]
        assert actual == expected, (name, expected, actual)
        if name == 'recontact_at_0p4_s':
            assert result['invalidated_windows'][0] == {'release_tick': 1, 'tick': 301, 'reason': 'hand_recontact'}
        if name == 'stable_continuous_1_s':
            assert result['success_tick'] == 1 + TICKS
        if name == 'detaches_again_after_recontact':
            assert result['release_ticks'] == [1, 311] and result['success_tick'] == 311 + TICKS
        score.append(dict(id=name, expected=expected, actual=result))
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', type=Path)
    parser.add_argument('--raw-run')
    parser.add_argument('--output', type=Path, default=DIRECTORY / 'results.json')
    args = parser.parse_args()
    seats = json.loads((DIRECTORY / 'seats.json').read_text())
    cases = check_cases(seats)
    result = audit(PREVIOUS)['step_1_cpu']
    result.update(post_release_scoring_spec='v1_simulation_thresholds', post_release_assertions_passed=len(cases))
    smoke = json.loads(args.smoke.read_text()) if args.smoke else None
    report = {'step_1_cpu': result, 'p0': {
                  'reference_file': 'seats.json', 'holes': len(seats['holes']),
                  'feasible_holes': sum(h['status'] == 'feasible' for h in seats['holes']),
                  'geometrically_infeasible_holes': [h['hole_id'] for h in seats['holes']
                                                     if h['status'] == 'geometrically_infeasible'],
                  'minimum_axis_clearance_m': min(h['min_axis_to_rack_m'] for h in seats['holes']),
                  'minimum_non_support_footprint_gap_m': min(h['min_non_support_footprint_gap_m'] for h in seats['holes'])},
              'p1': check_termination_latch(seats), 'p1_smoke': smoke, 'raw_run_directory': args.raw_run,
              'p2': {'synthetic_cases': cases, 'passed': len(cases)},
              'archived_baseline_post_release_success_rate': None}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Passed {len(cases)}/{len(cases)} release-window cases')


if __name__ == '__main__':
    main()
