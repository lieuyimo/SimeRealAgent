"""Summarize paired parent and technical-repeat results without dropping unknowns."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


BASE_ARMS = ('A', 'A_prime')
VERDICTS = ('success', 'failure', 'unknown')
RESULT_GLOBS = ('parent-*/result.json', 'gpu-*/parent-*/result.json')


def discover_arms(rows):
    """臂名从实测数据与协议里自动发现；硬编码会在换臂后静默丢数据。"""
    seen = {x['arm'] for row in rows if 'evaluation' in row for x in row['evaluation']}
    return tuple(sorted(seen)) if seen else BASE_ARMS


def summarize(plan_path, parents_path, runs):
    plan = json.loads(plan_path.read_text())
    meta = json.loads(parents_path.read_text()) if parents_path.is_file() else None
    found, discovered = {}, 0
    for run in runs:
        paths = sorted({path for pattern in RESULT_GLOBS for path in run.glob(pattern)})
        discovered += len(paths)
        for path in paths:
            row = json.loads(path.read_text())
            key = row['parent']['lane']
            if key in found:
                raise ValueError(f'Duplicate branch execution for parent {key}')
            found[key] = dict(row, raw_record=str(path))
    rows, pairs = [], []
    arms = discover_arms(found.values())
    extra = tuple(arm for arm in arms if arm not in BASE_ARMS and arm != 'B')
    effects = {'B_minus_A': []}
    for arm in extra:
        effects[f'{arm}_minus_B'] = []
    for lane in range(plan['nworld_per_gpu']):
        got = found.get(lane)
        executed = bool(got and 'evaluation' in got)
        entry = dict(parent_lane=lane, target_hole=meta['targets'][lane] if meta else None,
                     measured=executed, record=got)
        entry['arm_counts'] = {}
        for arm in arms:
            counts = Counter(x['verdict'] for x in got['evaluation'] if x['arm']==arm) if executed else Counter(unknown=4)
            if sum(counts.values()) != 4:
                raise ValueError(f'Invalid technical repeat count for {lane}/{arm}')
            entry['arm_counts'][arm] = {key: counts[key] for key in VERDICTS}
        rows.append(entry)
        if not executed:
            continue
        pairs.extend((lane, pair) for pair in got['technical_pairs'])
        for key, after, before in ([('B_minus_A','B','A')]
                                   + [(f'{arm}_minus_B', arm, 'B') for arm in extra]):
            effects[key].append(dict(lane=lane, difference=(entry['arm_counts'][after]['success']-
                                                          entry['arm_counts'][before]['success'])/4))
    measured = sum(row['measured'] for row in rows)
    if discovered and not measured:
        raise ValueError(f'找到了 {discovered} 个 result.json，但一个都没解析成功；'
                         f'检查输出布局（当前支持 {RESULT_GLOBS}）')
    summaries = {}
    rng = np.random.default_rng(17)
    for key, equal_weight in effects.items():
        values = np.asarray([x['difference'] for x in equal_weight])
        descriptive = (np.percentile(rng.choice(values, size=(10000,len(values)),replace=True).mean(axis=1), [2.5,97.5])
                       if len(values)>1 else None)
        summaries[key] = dict(measured_parent_count=len(values),
                              measured_parent_mean=float(values.mean()) if len(values) else None,
                              all_planned_parent_mean=float(values.sum()/len(rows)) if len(values) else None,
                              observed_parent_bootstrap_95=descriptive.tolist() if descriptive is not None else None,
                              per_measured_parent=equal_weight)
    disagreements = [(lane,pair) for lane,pair in pairs if pair['first_divergence'] is not None]
    first = min(disagreements, key=lambda x: (x[1]['first_divergence']['tick']
                                             if x[1]['first_divergence']['tick'] is not None else float('inf')),
                default=None)
    keys = {k for _,pair in pairs for k in pair['max_absolute_difference']}
    maxima = {k:max(pair['max_absolute_difference'][k] for _,pair in pairs if k in pair['max_absolute_difference'])
              for k in sorted(keys)}
    return dict(protocol=plan, parent_capture=meta, n_planned_parents=len(rows), n_evaluated_parents=measured,
                technical_repeats_per_parent=4,
                arms_discovered=list(arms),
                arms={arm:{key:sum(row['arm_counts'][arm][key] for row in rows) for key in VERDICTS} for arm in arms},
                comparisons=summaries, parents=rows,
                valid_A_A_prime_pairs=sum(v['valid'] for _,v in pairs) if pairs else None,
                measured_A_A_prime_pairs=len(pairs),
                first_A_A_prime_divergence=dict(lane=first[0], repeat=first[1]['repeat'], **first[1]['first_divergence'])
                if first else None, max_A_A_prime_absolute_differences=maxima or None,
                executed_env_control_steps=sum(x.get('env_control_steps',0) for x in found.values()) if found else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--parents', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('runs', type=Path, nargs='*')
    args = parser.parse_args()
    result = summarize(args.plan, args.parents, args.runs)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
