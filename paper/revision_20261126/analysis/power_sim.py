"""Monte Carlo power for the 2 x 3 within-subject operator study.

Matches the compact 12-scored-round protocol (2 disjoint visual variants per
condition x scenario cell drawn from a 6-variant pool per scenario) as well as
general n_vignettes/cell configurations.

Primary analysis: participant-level paired C2-C1 accuracy, sign-flip
permutation. Secondary: per-scenario contrasts, Holm-corrected across the three
scenarios. Reports both unadjusted and Holm-adjusted per-scenario power.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def holm_reject(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out = [False] * len(pvals)
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev, (len(pvals) - rank) * pvals[idx]))
        prev = adj
        out[idx] = adj < alpha
    return out


def _draw_disjoint_vignette_effects(
    n_participants: int,
    n_vignettes: int,
    rng: np.random.Generator,
    n_pool: int = 6,
    sd: float = 0.4,
) -> np.ndarray:
    """Draw condition-disjoint vignette random intercepts matching hri_study.py.

    Each scenario has a pool of n_pool=6 visual variants (SD=0.4). Each
    participant receives disjoint subsets of n_vignettes variants for C1 and C2,
    balanced across participants by parity so variants appear evenly across
    conditions while remaining strictly disjoint within each participant.
    """
    half = n_pool // 2
    if n_vignettes > half:
        raise ValueError(f"n_vignettes={n_vignettes} exceeds half of n_pool={n_pool}.")
    pool = rng.normal(0.0, sd, size=(3, n_pool))
    v = np.empty((n_participants, 2, 3, n_vignettes), dtype=float)
    for p in range(n_participants):
        for s in range(3):
            perm = rng.permutation(n_pool)
            first = perm[:n_vignettes]
            second = perm[half : half + n_vignettes]
            if p % 2 == 0:
                v[p, 0, s, :] = pool[s, first]
                v[p, 1, s, :] = pool[s, second]
            else:
                v[p, 0, s, :] = pool[s, second]
                v[p, 1, s, :] = pool[s, first]
    return v


def simulate_power(
    n_participants: int,
    effect: float,
    n_rep: int,
    rng: np.random.Generator,
    n_perm: int = 2000,
    n_vignettes: int = 2,
) -> dict:
    base = -0.15
    scenario = np.array([0.0, -0.15, -0.30])
    interaction = np.array([0.0, 0.0, 0.15])
    cond = np.array([0.0, 1.0]).reshape(1, 2, 1, 1)
    scen = scenario.reshape(1, 1, 3, 1)
    inter = interaction.reshape(1, 1, 3, 1)

    pvals = []
    pvals_scenario = {s: [] for s in range(3)}
    holm_rejections = {s: 0 for s in range(3)}
    for _ in range(n_rep):
        u = rng.normal(0.0, 0.6, size=(n_participants, 1, 1, 1))
        v = _draw_disjoint_vignette_effects(n_participants, n_vignettes, rng)
        logits = base + u + v + scen + cond * (effect + inter)
        y = rng.random(logits.shape) < sigmoid(logits)
        acc = y.mean(axis=(2, 3))
        diff = acc[:, 1] - acc[:, 0]
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n_participants))
        perm = (signs * diff).mean(axis=1)
        obs = diff.mean()
        pvals.append(float((np.abs(perm) >= abs(obs) - 1e-15).mean()))
        ps = []
        for s in range(3):
            acc_s = y[:, :, s, :].mean(axis=2)
            d = acc_s[:, 1] - acc_s[:, 0]
            perm_s = (rng.choice([-1.0, 1.0], size=(n_perm, n_participants)) * d).mean(axis=1)
            p = float((np.abs(perm_s) >= abs(d.mean()) - 1e-15).mean())
            ps.append(p)
            pvals_scenario[s].append(p)
        for s, rejected in enumerate(holm_reject(ps)):
            holm_rejections[s] += int(rejected)
    p = np.array(pvals)
    power = float((p < 0.05).mean())
    se = float(np.sqrt(power * (1 - power) / n_rep))
    return {
        "n": n_participants,
        "n_vignettes_per_cell": n_vignettes,
        "n_scored_rounds": 6 * n_vignettes,
        "disjoint_variants": True,
        "effect_logit": effect,
        "n_rep": n_rep,
        "power_pooled": power,
        "power_pooled_mc_se": se,
        "power_pooled_ci95": [max(0.0, power - 1.96 * se), min(1.0, power + 1.96 * se)],
        "power_by_scenario_unadjusted": {
            f"S{s + 1}": float(np.mean(np.array(pvals_scenario[s]) < 0.05)) for s in range(3)
        },
        "power_by_scenario_holm": {
            f"S{s + 1}": holm_rejections[s] / n_rep for s in range(3)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "power_results_12round.json",
    )
    ap.add_argument("--n-rep", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--n-vignettes", type=int, default=2)
    ap.add_argument("--ns", default="12,16,24", help="Comma-separated sample sizes.")
    ap.add_argument("--effects", default="0.5,0.8,1.0,1.3", help="Comma-separated log-odds effects.")
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()

    ns = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    effects = [float(x.strip()) for x in args.effects.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)
    results = []
    for n in ns:
        for effect in effects:
            results.append(
                simulate_power(
                    n,
                    effect,
                    args.n_rep,
                    rng,
                    n_perm=args.n_perm,
                    n_vignettes=args.n_vignettes,
                )
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
