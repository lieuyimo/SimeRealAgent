"""Recompute Stage III paired success comparisons from archived episodes."""

from collections import Counter, defaultdict
from itertools import product
import json
from math import comb
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "experiments" / "stage_iii_agentic"
TRACKS = {
    "suite1_semlang": ("qwen_semlang_wm", "nolang_wm", "regex_wm"),
    "suite2_spoken_conflict": ("qwen_verified_wm", "rule_stage_wm", "naive_spoken_llm"),
    "suite3_ood_impact": ("qwen_impact_wm", "rule_stage_wm_h0", "rule_h0"),
}


def compare(pairs: list[tuple[int, bool, bool]]) -> dict:
    counts = Counter((qwen, baseline) for _, qwen, baseline in pairs)
    wins, losses = counts[True, False], counts[False, True]
    discordant = wins + losses
    tail = sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / (2 ** discordant)

    by_layout = defaultdict(int)
    for seed, qwen, baseline in pairs:
        by_layout[seed] += int(qwen) - int(baseline)
    observed = abs(sum(by_layout.values()))
    flips = product((-1, 1), repeat=len(by_layout))
    extreme = sum(
        abs(sum(sign * delta for sign, delta in zip(signs, by_layout.values()))) >= observed
        for signs in flips
    )
    return {
        "matched_conditions": len(pairs),
        "both_succeeded": counts[True, True],
        "qwen_only": wins,
        "baseline_only": losses,
        "neither_succeeded": counts[False, False],
        "mcnemar_exact_two_sided": min(1.0, 2 * tail),
        "net_successes_by_layout": dict(sorted(by_layout.items())),
        "layout_sign_flip_two_sided": extreme / (2 ** len(by_layout)),
    }


def main() -> None:
    results = {}
    pooled = {"matched_wm": [], "secondary": []}
    for suite, (qwen, primary, secondary) in TRACKS.items():
        source = ROOT / suite / "stage_iii_eval_summary.json"
        rows = json.loads(source.read_text(encoding="utf-8"))["per_slot"]
        keys = {(row["env_seed"], row["scenario"]) for row in rows}
        if len(rows) != 18 or len(keys) != len(rows):
            raise ValueError(f"Expected 18 unique matched conditions in {suite}")
        results[suite] = {}
        for track, baseline in (("matched_wm", primary), ("secondary", secondary)):
            pairs = [
                (row["env_seed"], row[qwen]["final_success"], row[baseline]["final_success"])
                for row in rows
            ]
            results[suite][baseline] = compare(pairs)
            pooled[track].extend(pairs)
    results["pooled"] = {track: compare(pairs) for track, pairs in pooled.items()}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
