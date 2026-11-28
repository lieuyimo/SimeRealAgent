"""Recompute the v3 editorial-review checks from the archived observations."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean

from analyze_stage_iii_pairs import compare


ROOT = Path(__file__).resolve().parents[1]
STAGE_II = Path("experiments/stage_ii_virtual_space")
CUMULATIVE = Path("experiments/cumulative_tube_recovery")
STAGE_WM = "rule_stage_wm"
RULE = "rule"
SCALAR_WM = "rule_scalar_wm"
DIAGNOSTIC_WM = "diagnostic_stage_wm"


def load_stage_ii(root, folders):
    return [
        row
        for folder in folders
        for row in json.loads(
            (root / STAGE_II / folder / "stage_ii_eval_summary.json").read_text()
        )["per_slot"]
    ]


def match_by_layout(rows, treatment, baseline):
    return compare([
        (row["env_seed"], row[treatment]["final_success"], row[baseline]["final_success"])
        for row in rows
    ])


def stage_ii_comparisons(root):
    subsets = {
        "calibrated_misleading": load_stage_ii(root, ("eval_ood_v2", "eval_ood_100plus_v2")),
        "hidden_drift": load_stage_ii(root, ("eval_hidden_drift_ml6", "eval_hidden_drift_100plus")),
    }
    if {row["env_seed"] for row in subsets["calibrated_misleading"]} != {
        row["env_seed"] for row in subsets["hidden_drift"]
    }:
        raise ValueError("The two Stage II regimes must use the same layout seeds")
    subsets["pooled"] = subsets["calibrated_misleading"] + subsets["hidden_drift"]
    result = {}
    for name, rows in subsets.items():
        result[name] = {
            "unique_layouts": len({row["env_seed"] for row in rows}),
            "conditions": len(rows),
            "successes": {
                key: sum(row[key]["final_success"] for row in rows)
                for key in (RULE, SCALAR_WM, STAGE_WM)
            },
            "stage_wm_vs_rule": match_by_layout(rows, STAGE_WM, RULE),
            "stage_wm_vs_scalar_wm": match_by_layout(rows, STAGE_WM, SCALAR_WM),
        }
    multi = load_stage_ii(root, ("eval_diag_ml6_hidden_drift", "eval_diag_ml6_hidden_drift_opt12"))
    if len({(row["env_seed"], row.get("opt_seed", 0)) for row in multi}) != len(multi):
        raise ValueError("Duplicate matched Stage II multi-seed condition")
    result["multi_seed_hidden_drift"] = {
        "unique_layouts": len({row["env_seed"] for row in multi}),
        "conditions": len(multi),
        "methods": {
            key: {
                "successes": sum(row[key]["final_success"] for row in multi),
                "mean_capped_first_success": mean(row[key]["first_success_trial"] or 13 for row in multi),
            }
            for key in (RULE, SCALAR_WM, STAGE_WM, DIAGNOSTIC_WM)
        },
        "diagnostic_vs_stage_wm": match_by_layout(multi, DIAGNOSTIC_WM, STAGE_WM),
        "diagnostic_vs_rule": match_by_layout(multi, DIAGNOSTIC_WM, RULE),
    }
    return result


def load_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def geometry_baselines(root, cumulative):
    vision_source = root / STAGE_II / "datasets/pilot_3k_2k/vision_samples.jsonl"
    ood = [row for row in load_jsonl(vision_source) if row["split"] == "ood_test"]
    cohorts = {
        "stage_ii_ood": [(row["env_seed"], row) for row in ood],
        "cumulative": [(episode["env_seed"], episode["click"]) for episode in cumulative],
    }
    return {
        name: {
            "observations": len(rows),
            "unique_layouts": len({seed for seed, _ in rows}),
            "planar_mae_mm": mean(abs(row["h_planar_mm"] - row["h_true_mm"]) for _, row in rows),
            "cylinder_input_mae_mm": mean(abs(row["h_sys_mm"] - row["h_true_mm"]) for _, row in rows),
        }
        for name, rows in cohorts.items()
    }


def cumulative_costs(episodes):
    result = {}
    for arm in episodes[0]["arms"]:
        runs = [episode["arms"][arm] for episode in episodes]
        first_successes = [next((trial for trial in run["trials"] if trial["success"]), None) for run in runs]
        contact_modes = Counter(
            trial["telemetry"]["contact_summary"]["realized_contact_mode"]
            for trial in first_successes if trial is not None
        )
        # The episode clock starts after SemLang compilation in the archived runner.
        calls = [call for run in runs for call in run["llm_stats"]["per_decision"]]
        compile_times_sec = [call["elapsed_ms"] / 1000 for call in calls if call["schema"] == "semlang_compile"]
        result[arm] = {
            "episode_count": len(runs),
            "mean_episode_wall_sec": mean(run["wall_sec"] for run in runs),
            "mean_wall_sec_including_logged_compile": (
                mean(run["wall_sec"] for run in runs) + sum(compile_times_sec) / len(runs)
            ),
            "verified_incumbents": sum(bool(run["verified_best"]) for run in runs),
            "model_calls": len(calls),
            "fallbacks": sum(call["_used_fallback"] for call in calls),
            "first_success_contact_modes": dict(sorted(contact_modes.items())),
        }
    full_only = {}
    for episode in episodes:
        arms = episode["arms"]
        full = arms["stage_i_ii_iii_full"]
        if full["final_success"] and not arms["stage_i_ii_vision_wm"]["final_success"]:
            first = full["first_success_trial"]
            full_only[episode["env_seed"]] = {
                "first_success_trial": first,
                "impact_before_first_success": any(
                    decision["trial"] <= first for decision in full["llm_decisions"]
                ),
            }
    return {"arms": result, "full_only_recoveries": full_only}


def analyze_matched_rerun(root):
    rerun = root / CUMULATIVE / "editor_matched"
    episodes = load_jsonl(rerun / "episodes.jsonl")
    summary = json.loads((rerun / "summary.json").read_text())
    arms = tuple(summary["aggregates"])
    if sorted(ep["env_seed"] for ep in episodes) != summary["env_seeds"]:
        raise ValueError("The matched ledger and summary must list the same unique layouts")
    if any(ep["arms"].keys() != set(arms) for ep in episodes):
        raise ValueError("Each layout must include all arms")
    if any(
        len(run["trials"]) != summary["budget"] or run["human_queries_used"] != summary["human_budget"]
        for episode in episodes for run in episode["arms"].values()
    ):
        raise ValueError("The observed budgets differ from the matched protocol")

    controls = cumulative_costs(episodes)
    for comparator in summary["paired"]:
        baseline, treatment = comparator["comparator"], comparator["treatment"]
        pairs = [
            (ep["env_seed"], ep["arms"][treatment]["final_success"], ep["arms"][baseline]["final_success"])
            for ep in episodes
        ]
        paired = compare(pairs)
        reference = (comparator["gains"], comparator["losses"], comparator["exact_mcnemar_p_two_sided_unadjusted"])
        if (paired["qwen_only"], paired["baseline_only"], paired["mcnemar_exact_two_sided"]) != reference:
            raise ValueError(f"Paired outcome mismatch for {baseline} vs. {treatment}")

    num_pre_impact_trials = 0
    for episode in episodes:
        full = episode["arms"]["stage_i_ii_iii_full"]
        frozen = episode["arms"]["stage_i_ii_iii_compiled_no_impact"]
        compiler = [call for call in full["llm_stats"]["per_decision"] if call["schema"] == "semlang_compile"]
        if compiler != frozen["llm_stats"]["per_decision"] or frozen["impact_refines"] != 0:
            raise ValueError(f"Compiler/no-Impact mismatch for layout {episode['env_seed']}")
        for active, control in zip(full["trials"], frozen["trials"], strict=True):
            if active["recovery_op"].startswith("impact_refine:"):
                break
            fields = ("params", "success", "failed_stage", "wm_stage_trust")
            if any(active[field] != control[field] for field in fields):
                raise ValueError(f"Arms differ before Impact on layout {episode['env_seed']}")
            num_pre_impact_trials += 1
    controls["pre_impact_matched_trials"] = num_pre_impact_trials
    return controls


def spoken_conflict_actions(suite):
    """Count actions by layout, keeping feedback opportunities separate from successes."""
    results = {}
    for scenario in ("2B_misdiagnosed_drift", "2C_misdiagnosed_fp"):
        runs = [slot["qwen_verified_wm"] for slot in suite["per_slot"] if slot["scenario"] == scenario]
        decisions = [sorted(run["llm_decisions"], key=lambda decision: decision["trial"]) for run in runs]
        results[scenario] = {
            "layouts": len(runs),
            "feedback_layouts": sum(bool(history) for history in decisions),
            "realigned_layouts": sum(any(d["action"] == "REALIGN" for d in history) for history in decisions),
            "first_feedback_override_layouts": sum(
                history[0]["action"] == "OVERRIDE_WITH_PHYSICAL_REFINEMENT" for history in decisions if history
            ),
            "override_events": sum(
                d["action"] == "OVERRIDE_WITH_PHYSICAL_REFINEMENT" for history in decisions for d in history
            ),
            "successful_layouts": sum(run["final_success"] for run in runs),
        }
    return results


def viser_conflict_session(root):
    events = load_jsonl(root / "output/stage-iii-4070/viser_conflict_unit_check.jsonl")
    if [event["event_type"] for event in events] != ["preset_loaded", "tube_click", "stage_iii_episode"]:
        raise ValueError("Expected the preset, click and episode in that order")
    if len({event["session_id"] for event in events}) != 1:
        raise ValueError("Viser evidence must come from one session")
    click = events[1]["payload"]
    episode = events[2]["payload"]
    if click != episode["click_annotation"]:
        raise ValueError("The episode is missing its original click")
    grounding = episode["grounding_inputs"]
    trials = episode["trials"]
    if grounding["grounding_residual_mm"] is not None or any(t["residual_mm"] is not None for t in trials):
        raise ValueError("The Studio had no measured metric residual")
    proposals = []
    for decision in episode["llm_decisions"]:
        trial = trials[decision["trial"] - 1]
        if trial["agent_decision"] != {k: v for k, v in decision.items() if k != "trial"}:
            raise ValueError("A Viser decision is missing from its rollout")
        proposals.append({
            "trial": decision["trial"],
            "action": decision["action"],
            "target_stage": decision["target_stage"],
            "executed_parameters": {bound["param"]: trial["params"][bound["param"]] for bound in decision["bound_adjustments"]},
            "failed_stage": trial["failed_stage"],
        })
    return {
        "grounding": grounding,
        "grasp_anchor_mm": round(episode["click_grasp_height_m"] * 1000, 3),
        "decisions": proposals,
        "first_success_trial": next(t["trial_index"] for t in trials if t["success"]),
        "replay_frames": episode["replay_frames"],
    }


def analyze(root=ROOT):
    cumulative = load_jsonl(root / CUMULATIVE / "episodes.jsonl")
    result = {
        "stage_ii": stage_ii_comparisons(root),
        "geometry": geometry_baselines(root, cumulative),
        "cumulative": cumulative_costs(cumulative),
        "spoken_conflict_actions": spoken_conflict_actions(json.loads(
            (root / "experiments/stage_iii_agentic/suite2_spoken_conflict/stage_iii_eval_summary.json").read_text()
        )),
        "viser_conflict_session": viser_conflict_session(root),
    }
    if (root / CUMULATIVE / "editor_matched/summary.json").is_file():
        result["matched_rerun"] = analyze_matched_rerun(root)
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
