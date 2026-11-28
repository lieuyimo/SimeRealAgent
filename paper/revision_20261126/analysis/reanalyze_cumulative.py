"""Reanalyze the archived five-arm tube-transfer ledger.

Unit of analysis:
  * layout-level binary success (exact McNemar),
  * paired first-success trial (Wilcoxon signed-rank, unsolved = 13),
  * trial-level success with the layout as the cluster (paired permutation
    and cluster bootstrap).  The trial-level analysis is the pre-specified
    primary endpoint for the 24--30 layout rerun; this script applies it to
    the archived 12-layout ledger so the reader can see whether the
    conclusion depends on the underpowered binary endpoint.

Usage:
  third_party/.venv_autobio/bin/python analysis/reanalyze_cumulative.py \
      --episodes experiments/cumulative_tube_recovery/editor_matched/episodes.jsonl \
      --out analysis/cumulative_reanalysis.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

ARMS = (
    "stage_i_gp",
    "stage_i_ii_cylinder_wm",
    "stage_i_ii_vision_wm",
    "stage_i_ii_iii_compiled_no_impact",
    "stage_i_ii_iii_full",
    "stage_i_planar_pool512",
)
LABELS = {
    "stage_i_gp": "Planar click + search",
    "stage_i_ii_cylinder_wm": "Cylinder + WM",
    "stage_i_ii_vision_wm": "RGB + geometry + WM",
    "stage_i_ii_iii_compiled_no_impact": "Compiled, no Impact",
    "stage_i_ii_iii_full": "Compiled + Impact",
    "stage_i_planar_pool512": "Planar + 512 pool",
}
# Matched contrasts: (comparator, treatment, note)
CONTRASTS = (
    ("stage_i_ii_vision_wm", "stage_i_ii_cylinder_wm", "pool/grounding matched pair"),
    ("stage_i_ii_vision_wm", "stage_i_ii_iii_compiled_no_impact", "compilation"),
    ("stage_i_ii_iii_compiled_no_impact", "stage_i_ii_iii_full", "Impact, same compiled hints"),
    ("stage_i_ii_vision_wm", "stage_i_ii_iii_full", "full package vs RGB+WM"),
    ("stage_i_gp", "stage_i_ii_vision_wm", "package confounded by candidate pool"),
    ("stage_i_gp", "stage_i_planar_pool512", "candidate-pool control"),
)


def exact_mcnemar(b: int, c: int) -> float | None:
    n = b + c
    if n == 0:
        return None
    p = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
    return float(min(1.0, p))


def paired_signflip(diffs: np.ndarray, rng: np.random.Generator, n_perm: int = 20000) -> tuple[float, str]:
    """Two-sided paired sign-flip test; exact enumeration for n <= 20."""
    obs = float(np.mean(diffs))
    if np.allclose(diffs, 0):
        return 1.0, "degenerate"
    n = len(diffs)
    if n <= 20:
        import itertools
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
        perm = (signs * diffs).mean(axis=1)
        return float((np.abs(perm) >= abs(obs) - 1e-15).mean()), "exact"
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm = (signs * diffs).mean(axis=1)
    return float((np.abs(perm) >= abs(obs) - 1e-15).mean()), "monte_carlo"


def cluster_bootstrap(diffs: np.ndarray, rng: np.random.Generator, n_boot: int = 20000) -> tuple[float, float]:
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def arm_vectors(row: dict, arm: str) -> tuple[int, int, np.ndarray]:
    ep = row["arms"][arm]
    trials = ep.get("trials", [])
    succ = np.array([bool(t.get("success")) for t in trials], dtype=float)
    first = int(ep.get("first_success_trial") or 13)
    return int(bool(ep.get("final_success"))), first, succ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.episodes.read_text().splitlines() if line.strip()]
    available = set(rows[0]["arms"]) & set(ARMS)
    rng = np.random.default_rng(args.seed)
    result = {"n_layouts": len(rows), "arms": {}, "contrasts": []}

    for arm in ARMS:
        if arm not in available:
            continue
        layout_success, first_trials, trial_success = [], [], []
        for row in rows:
            s, f, tr = arm_vectors(row, arm)
            layout_success.append(s)
            first_trials.append(f)
            trial_success.append(tr)
        flat = np.concatenate(trial_success)
        result["arms"][arm] = {
            "label": LABELS[arm],
            "layouts_solved": int(sum(layout_success)),
            "n_layouts": len(rows),
            "first_success_mean_capped13": float(np.mean(first_trials)),
            "first_success_median_capped13": float(np.median(first_trials)),
            "trial_successes": int(flat.sum()),
            "trial_n": int(flat.size),
            "trial_success_rate": float(flat.mean()),
        }

    for comp, treat, note in CONTRASTS:
        if comp not in available or treat not in available:
            continue
        comp_s, comp_f, comp_tr = [], [], []
        treat_s, treat_f, treat_tr = [], [], []
        for row in rows:
            s, f, tr = arm_vectors(row, comp)
            comp_s.append(s); comp_f.append(f); comp_tr.append(tr)
            s, f, tr = arm_vectors(row, treat)
            treat_s.append(s); treat_f.append(f); treat_tr.append(tr)
        comp_s = np.array(comp_s); treat_s = np.array(treat_s)
        b = int(np.sum((treat_s == 1) & (comp_s == 0)))
        c = int(np.sum((treat_s == 0) & (comp_s == 1)))
        first_diffs = np.array(treat_f, dtype=float) - np.array(comp_f, dtype=float)
        wil = stats.wilcoxon(treat_f, comp_f, zero_method="wilcox", alternative="two-sided")
        trial_diffs = np.array([float(tr.mean()) - float(cr.mean()) for tr, cr in zip(treat_tr, comp_tr)])
        lo, hi = cluster_bootstrap(trial_diffs, rng, args.n_perm)
        result["contrasts"].append({
            "comparator": comp,
            "treatment": treat,
            "note": note,
            "layout_gains": b,
            "layout_losses": c,
            "mcnemar_p": exact_mcnemar(b, c),
            "first_trial_mean_diff": float(first_diffs.mean()),
            "first_trial_wilcoxon_stat": float(wil.statistic),
            "first_trial_wilcoxon_p": float(wil.pvalue),
            "trial_rate_diffs_by_layout": [float(x) for x in trial_diffs],
            "trial_rate_mean_diff": float(trial_diffs.mean()),
            "trial_rate_bootstrap_ci95": [lo, hi],
            "trial_rate_signflip_p": (pval := paired_signflip(trial_diffs, rng, args.n_perm))[0],
            "trial_rate_signflip_method": pval[1],
        })

    planned = {
        ("stage_i_ii_vision_wm", "stage_i_ii_iii_compiled_no_impact"),
        ("stage_i_ii_iii_compiled_no_impact", "stage_i_ii_iii_full"),
        ("stage_i_ii_vision_wm", "stage_i_ii_iii_full"),
    }
    family = [(c, c["trial_rate_signflip_p"]) for c in result["contrasts"]
              if (c["comparator"], c["treatment"]) in planned and c.get("trial_rate_signflip_p") is not None]
    family.sort(key=lambda item: item[1])
    prev = 0.0
    for rank, (c, pval) in enumerate(family):
        adj = min(1.0, max(prev, (len(family) - rank) * pval))
        c["trial_rate_holm_p"] = adj
        prev = adj

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
