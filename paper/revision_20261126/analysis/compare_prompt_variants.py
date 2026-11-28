"""Compare the full arm between two runs that differ only in the Impact prompt.

Inputs are two episodes.jsonl ledgers with the same env_seeds (e.g. specific vs
generic prompt).  Pairs by layout and reports layout-level exact McNemar,
first-success paired sign-flip, and trial-level exact sign-flip.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

ARM = "stage_i_ii_iii_full"


def load(path: Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[int(row["env_seed"])] = row["arms"][ARM]
    return rows


def exact_signflip(diffs: np.ndarray) -> float:
    obs = float(diffs.mean())
    if np.allclose(diffs, 0):
        return 1.0
    if len(diffs) <= 20:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(diffs))), dtype=float)
        perm = (signs * diffs).mean(axis=1)
        return float((np.abs(perm) >= abs(obs) - 1e-15).mean())
    rng = np.random.default_rng(20261126)
    signs = rng.choice([-1.0, 1.0], size=(20000, len(diffs)))
    return float((np.abs((signs * diffs).mean(axis=1)) >= abs(obs) - 1e-15).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specific", type=Path, required=True)
    ap.add_argument("--generic", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    a = load(args.specific)
    b = load(args.generic)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        raise SystemExit("No shared layouts.")
    succ_a = np.array([int(a[s]["final_success"]) for s in seeds])
    succ_b = np.array([int(b[s]["final_success"]) for s in seeds])
    gains = int(np.sum((succ_b == 1) & (succ_a == 0)))
    losses = int(np.sum((succ_b == 0) & (succ_a == 1)))
    n = gains + losses
    mcnemar = 1.0 if n == 0 else min(1.0, 2 * sum(__import__("math").comb(n, i) for i in range(min(gains, losses) + 1)) / 2 ** n)
    first_a = np.array([int(a[s]["first_success_trial"] or 13) for s in seeds], dtype=float)
    first_b = np.array([int(b[s]["first_success_trial"] or 13) for s in seeds], dtype=float)
    trial_a = np.array([np.mean([int(t["success"]) for t in a[s]["trials"]]) for s in seeds])
    trial_b = np.array([np.mean([int(t["success"]) for t in b[s]["trials"]]) for s in seeds])
    wil = stats.wilcoxon(first_b, first_a, zero_method="wilcox")
    result = {
        "n_layouts": len(seeds),
        "seeds": seeds,
        "specific": {"success": int(succ_a.sum()), "first_mean": float(first_a.mean()), "trial_rate": float(trial_a.mean())},
        "generic": {"success": int(succ_b.sum()), "first_mean": float(first_b.mean()), "trial_rate": float(trial_b.mean())},
        "layout_gains_generic": gains,
        "layout_losses_generic": losses,
        "mcnemar_p": float(mcnemar),
        "first_trial_mean_diff_generic_minus_specific": float((first_b - first_a).mean()),
        "first_trial_wilcoxon_p": float(wil.pvalue),
        "trial_rate_mean_diff_generic_minus_specific": float((trial_b - trial_a).mean()),
        "trial_rate_exact_signflip_p": exact_signflip(trial_b - trial_a),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
