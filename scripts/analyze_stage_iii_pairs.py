"""Recompute Stage III paired success comparisons from archived episodes."""

from collections import Counter, defaultdict
import argparse
from itertools import product
import json
from math import comb
from pathlib import Path
from statistics import median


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


def compare_extension(extension_path: Path, scenario: str, suite: str) -> dict:
    """Compare a full-budget extension with the original scenario cohort."""
    original_path = ROOT / suite / "stage_iii_eval_summary.json"
    reports = {
        "original": json.loads(original_path.read_text(encoding="utf-8")),
        "new_held_out": json.loads(extension_path.read_text(encoding="utf-8")),
    }
    budget = reports["original"]["budget"]
    cohorts = {}
    for name, report in reports.items():
        if (report["suite"] != suite or report["budget"] != budget or report.get("body_only")
                or not report.get("cryo_collar", True) or report.get("model", "qwen38") != "qwen38"):
            raise ValueError(f"{name} must use the original suite, model, budget and contact protocol")
        rows = [row for row in report["per_slot"] if row["scenario"] == scenario]
        if not rows or len({row["env_seed"] for row in rows}) != len(rows):
            raise ValueError(f"{name} must have unique layouts for {scenario}")
        cohorts[name] = rows
    original = cohorts["original"]
    added = cohorts["new_held_out"]
    if {row["env_seed"] for row in original} & {row["env_seed"] for row in added}:
        raise ValueError("The original and added cohorts share layout seeds")
    if suite == "suite1_semlang" and {row["utterance"] for row in original} != {row["utterance"] for row in added}:
        raise ValueError("The cohorts must use the same set of scripted utterances")

    cohorts["combined"] = original + added
    qwen, *baselines = TRACKS[suite]
    summaries = {}
    for name, rows in cohorts.items():
        summaries[name] = {
            "env_seeds": [row["env_seed"] for row in rows],
            "method_results": {
                method: {
                    "successes": sum(bool(row[method]["final_success"]) for row in rows),
                    "mean_capped_round": sum(
                        row[method]["first_success_trial"] or budget + 1 for row in rows
                    ) / len(rows),
                    "runtime_errors": sum(row[method]["runtime_error_count"] for row in rows),
                    "llm_calls": sum(row[method]["llm_stats"]["calls"] for row in rows),
                    "llm_fallbacks": sum(row[method]["llm_stats"]["fallback_count"] for row in rows),
                }
                for method in (qwen, *baselines)
            },
            "paired_vs_qwen": {
                baseline: compare([
                    (row["env_seed"], row[qwen]["final_success"], row[baseline]["final_success"])
                    for row in rows
                ])
                for baseline in baselines
            },
        }
    return {"suite": suite, "scenario": scenario, "budget": budget, "cohorts": summaries}


def compare_models(reference_path: Path, alternate_path: Path) -> dict:
    """Pair two SemLang model/runtime configurations on identical tasks and budgets."""
    reference, alternate = [
        json.loads(path.read_text(encoding="utf-8")) for path in (reference_path, alternate_path)
    ]
    if (any(report["suite"] != "suite1_semlang" for report in (reference, alternate))
            or any(reference.get(key, default) != alternate.get(key, default) for key, default in (
                ("budget", None), ("body_only", False), ("cryo_collar", True),
            ))
            or reference.get("model") != "qwen38" or alternate.get("model") in (None, "qwen38")):
        raise ValueError("Use two different models with the same SemLang budget and contact protocol")
    qwen, *baselines = TRACKS["suite1_semlang"]

    def index(report: dict) -> dict:
        rows = {(row["env_seed"], row["scenario"]): row for row in report["per_slot"]}
        if not rows or len(rows) != len(report["per_slot"]):
            raise ValueError("Model reports must contain one row per matched condition")
        return rows

    original, added = index(reference), index(alternate)
    if original.keys() != added.keys() or any(
        original[key]["utterance"] != added[key]["utterance"] for key in original
    ):
        raise ValueError("Model reports must have the same conditions and scripted utterances")
    if any(original[key][method]["final_success"] != added[key][method]["final_success"]
           for key in original for method in baselines):
        raise ValueError("Replicated baseline outcomes differ between model runs")

    models = {}
    for report, indexed in ((reference, original), (alternate, added)):
        results = [indexed[key][qwen] for key in sorted(indexed)]
        calls = [call for result in results for call in result["llm_stats"]["per_decision"]]
        if len(calls) != sum(result["llm_stats"]["calls"] for result in results) or not calls:
            raise ValueError("Both models must have complete per-decision telemetry")
        models[report["model"]] = {
            "successes": sum(result["final_success"] for result in results),
            "mean_capped_round": sum(
                result["first_success_trial"] or report["budget"] + 1 for result in results
            ) / len(results),
            "calls": len(calls),
            "fallbacks": sum(result["llm_stats"]["fallback_count"] for result in results),
            "api_errors": sum(result["llm_stats"]["api_error_count"] for result in results),
            "downgrades": sum(result["llm_stats"]["downgrade_count"] for result in results),
            "median_response_ms": median(call["elapsed_ms"] for call in calls),
            "prompt_tokens_total": sum(call["prompt_tokens"] for call in calls),
            "completion_tokens_total": sum(call["completion_tokens"] for call in calls),
        }
    return {
        "suite": "suite1_semlang",
        "budget": reference["budget"],
        "models": models,
        "matched_success": compare([
            (seed, original[seed, sc][qwen]["final_success"], added[seed, sc][qwen]["final_success"])
            for seed, sc in sorted(original)
        ]),
        "conditions": [
            {
                "env_seed": seed,
                "scenario": sc,
                "success": {
                    reference["model"]: original[seed, sc][qwen]["final_success"],
                    alternate["model"]: added[seed, sc][qwen]["final_success"],
                },
            }
            for seed, sc in sorted(original)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    extensions = parser.add_mutually_exclusive_group()
    extensions.add_argument("--semlang-extension", type=Path, help="Compare a matched SemLang extension")
    extensions.add_argument("--impact-extension", type=Path, help="Compare a matched Impact extension")
    extensions.add_argument("--model-comparison", nargs=2, type=Path, metavar=("QWEN_RUN", "ALT_RUN"),
                            help="Compare SemLang models on the same conditions and budget")
    parser.add_argument("--scenario", help="Scenario shared by both cohorts")
    args = parser.parse_args()
    if args.model_comparison is not None:
        print(json.dumps(compare_models(*args.model_comparison), indent=2))
        return
    if args.semlang_extension is not None:
        result = compare_extension(args.semlang_extension, args.scenario or "negated_combined", "suite1_semlang")
        print(json.dumps(result, indent=2))
        return
    if args.impact_extension is not None:
        result = compare_extension(args.impact_extension, args.scenario or "combined_190_0105_75x", "suite3_ood_impact")
        print(json.dumps(result, indent=2))
        return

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
