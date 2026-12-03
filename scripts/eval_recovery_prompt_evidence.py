#!/usr/bin/env python3
"""Capture Stage B decision states and replay a matched prompt-by-evidence comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "revision_20261126" / "tools"))
import eval_recovery_v2_overlapping as benchmark  # noqa: E402
from webar_bbo import stage_iii_agent  # noqa: E402


VARIANTS = {
    "revised_latest": (False, False),
    "revised_matched": (False, True),
    "evidence_latest": (True, False),
    "evidence_matched": (True, True),
}
COMPARISONS = (
    ("revised_matched", "revised_latest"),
    ("evidence_latest", "revised_latest"),
    ("evidence_matched", "evidence_latest"),
    ("evidence_matched", "revised_matched"),
    ("evidence_matched", "stage_gated_rule"),
)

EVIDENCE_PROMPT = """Choose the first recovery action for a failed robot tube transfer.
Use the physical evidence and the actual operator text. A question about possible
drift or an ambiguous utterance does not establish drift. Never infer a fault
from the wording alone. You have one action before the next rollout.

Consider the failure stage, measured contact and motion, the registration
residual, and the world-model checks together. A missed grasp can result from
either bad registration or a wrong grasp target. Residual magnitude alone or
repeated grasp misses alone do not establish drift.

When `decision_evidence` is present, inspect both recent world-model drift
checks. A positive earlier check still counts when the latest check is
negative. The latest bad-suggestion check is separate evidence that the grasp
or motion advice may be flawed. When history is unavailable, treat earlier
checks as unknown. Use the latest available check and measured outcomes.

Choose REALIGN for supported registration drift, with target_stage="none".
Choose APPLY_SPOKEN_REFINEMENT for a revised grasp target, with
target_stage="grasp". Choose OVERRIDE_WITH_PHYSICAL_REFINEMENT for a supported
downstream motion problem, with the affected lift, transport, or insert stage.
For example, observed contact with the barrier after lifting supports
transport refinement. Use a stage reached in the observations unless other
measured evidence specifically supports a downstream correction.

Use only allowed_actions. Use null-free strict JSON matching the response
schema. Return empty bound_adjustments and wm_stage_trust_updates; the
experiment uses shared execution settings for each action. State the
decision-relevant evidence briefly in rationale. Do not invent measurements.
"""


class DecisionCaptured(Exception):
    """Stop the unchanged simulator after recording its first decision input."""

    def __init__(self, record):
        super().__init__("first decision captured")
        self.record = record


def capture_slot(job):
    decide = benchmark._decide_recovery_for_arm
    wm_surprise = benchmark.compute_world_model_surprise
    traces = []

    def collect_surprise(*args, **kwargs):
        trace = wm_surprise(*args, **kwargs)
        traces.append(trace)
        return trace

    def capture_decision(**kwargs):
        state = kwargs["state"]
        flags = [bool(trace["drift_suspected_by_wm"]) for trace in traces[-2:]]
        if len(traces) != 2 or kwargs["realign_calls"] or flags[-1] != bool(
            state["latest_trial"]["wm_surprise"]["drift_suspected_by_wm"]
        ) or any(flags) != kwargs["wm_drift"]:
            raise ValueError(f"Unexpected input at first recovery: {job['env_seed']}, {job['regime']}")
        benchmark.assert_no_oracle_leak(state)
        gate = decide(**kwargs)
        raise DecisionCaptured({
            "env_seed": job["env_seed"],
            "regime": job["regime"],
            "oracle_action": benchmark.ORACLE_ACTION_BY_REGIME[job["regime"]],
            "original_input": state,
            "decision_evidence": {
                "recent_world_model_drift_flags": flags,
                "world_model_drift_in_last_two": kwargs["wm_drift"],
                "latest_world_model_bad_suggestion": kwargs["wm_bad"],
            },
            "stage_gated_rule": gate,
        })

    benchmark._decide_recovery_for_arm = capture_decision
    benchmark.compute_world_model_surprise = collect_surprise
    try:
        benchmark._run_slot_worker(job)
    except DecisionCaptured as exc:
        return exc.record
    finally:
        benchmark._decide_recovery_for_arm = decide
        benchmark.compute_world_model_surprise = wm_surprise
    raise ValueError(f"No first recovery decision: {job['env_seed']}, {job['regime']}")


def replay_slot(job):
    record, config, variants = job
    base_prompt = stage_iii_agent.SPOKEN_VERIFY_SYSTEM_PROMPT
    out = []
    seed = 831 + benchmark.REGIMES.index(record["regime"]) * 100 + record["env_seed"]
    try:
        for name in variants:
            aware, matched = VARIANTS[name]
            state = dict(record["original_input"])
            if matched:
                state["decision_evidence"] = record["decision_evidence"]
            benchmark.assert_no_oracle_leak(state)
            stage_iii_agent.SPOKEN_VERIFY_SYSTEM_PROMPT = (
                EVIDENCE_PROMPT if aware else config["revised_prompt"]
            )
            verifier = stage_iii_agent.SpokenConflictVerifier(
                base_urls=(config["llm_base_url"],),
                model=config["llm_model"],
                api_key=benchmark._load_api_key(config["llm_api_key_file"]),
                seed=seed,
                timeout_sec=config["llm_timeout_sec"],
            )
            decision = verifier.verify_and_act(state)
            canonical = benchmark.classify_canonical_recovery_action(
                action=decision["action"],
                target_stage=decision["target_stage"],
                bound_adjustments=decision["bound_adjustments"],
            )
            out.append({
                "env_seed": record["env_seed"],
                "regime": record["regime"],
                "variant": name,
                "oracle_action": record["oracle_action"],
                "canonical_action": canonical,
                "model_decision": decision,
                "llm": verifier.client.stats(),
            })
    finally:
        stage_iii_agent.SPOKEN_VERIFY_SYSTEM_PROMPT = base_prompt
    return out


def force_transport_refinement(job):
    """Intervene on the requested action under the benchmark's shared mechanics."""
    decide = benchmark._decide_recovery_for_arm

    def refine(**kwargs):
        benchmark.assert_no_oracle_leak(kwargs["state"])
        return {
            "arm": kwargs["arm"],
            "canonical_action": "PHYSICAL_REFINE",
            "action": "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
            "target_stage": "transport",
            "bound_adjustments": [],
            "wm_stage_trust_updates": {},
            "rationale": "Experimental intervention: force a transport refinement.",
        }

    benchmark._decide_recovery_for_arm = refine
    try:
        row, = benchmark._run_slot_worker(job)
    finally:
        benchmark._decide_recovery_for_arm = decide
    if row["first_recovery_action"] != "PHYSICAL_REFINE" or row["runtime_error_count"]:
        raise ValueError(f"Counterfactual intervention failed: {job['env_seed']}")
    row["arm"] = "forced_transport_refine"
    return row


def slot_key(row):
    return row["env_seed"], row["regime"]


def check_archive(states, path):
    archive = {
        slot_key(row): row
        for line in path.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))["arm"] == "stage_gated_rule"
    }
    for row in states:
        archived = archive[slot_key(row)]
        state = row["original_input"]
        recent = state["recent_rollouts"]
        evidence = row["decision_evidence"]
        if (
            state["trial_index"] != archived["first_recovery_trial"]
            or state["grounding_residual_mm"] != archived["initial_residual_mm"]
            or state["spoken_feedback"] != archived["spoken_feedback"]
            or row["oracle_action"] != archived["oracle_action"]
            or row["stage_gated_rule"]["canonical_action"] != archived["first_recovery_action"]
            or evidence["recent_world_model_drift_flags"] != [
                step["wm_surprise"]["drift_suspected_by_wm"] for step in archived["trials"][:2]
            ]
            or state["latest_trial"]["wm_surprise"] != archived["trials"][1]["wm_surprise"]
            or any(
                trial["failed_stage"] != step["failed_stage"]
                or trial["physical_cues"] != step["physical_cues"]
                or any(
                    abs(value - step["params"][param]) > 0.000051
                    for param, value in trial["params"].items()
                )
                for trial, step in zip(recent, archived["trials"][:2], strict=True)
            )
        ):
            raise ValueError(f"Captured state differs from archived warm-up: {slot_key(row)}")


def compare_counterfactuals(rows, archive_path):
    available = {"fixed_realign", "fixed_repick", "stage_gated_rule"}
    archive = read_ledger(archive_path, lambda row: (slot_key(row), row["arm"]))
    result = {}
    for key, row in sorted(rows.items()):
        arms = {name: archive[key, name] for name in sorted(available)}
        for name, old in arms.items():
            if row["trials"][:2] != old["trials"][:2]:
                raise ValueError(f"Counterfactual warm-up differs from {name}: {key}")
        arms[row["arm"]] = row
        result[key[0]] = {
            name: {
                "first_action": ep["first_recovery_action"],
                "completed": ep["final_success"],
                "first_success_trial": ep["first_success_trial"],
                "body_zone": ep["body_compliant_success_12"],
                "first_post_recovery_failure_stage": ep["trials"][2]["failed_stage"],
            }
            for name, ep in arms.items()
        }
    return result


def write_jobs(worker, jobs, workers, path):
    """Append each completed independent job so an interruption can resume."""
    if not jobs:
        return
    with path.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        tasks = [pool.submit(worker, job) for job in jobs]
        for index, task in enumerate(as_completed(tasks), 1):
            result = task.result()
            for row in result if isinstance(result, list) else [result]:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(f"{path.name}: {index}/{len(tasks)} jobs", flush=True)


def read_ledger(path, key):
    rows = {}
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                index = key(row)
                if index in rows:
                    raise ValueError(f"Duplicate row in {path}: {index}")
                rows[index] = row
    return rows


def summarize(states, decisions, variants):
    choices = {
        name: {key: decisions[key, name]["canonical_action"] for key in states}
        for name in variants
    }
    choices["stage_gated_rule"] = {
        key: v["stage_gated_rule"]["canonical_action"] for key, v in states.items()
    }
    overall = {}
    for name, actions in choices.items():
        rows = [decisions[key, name] for key in states] if name in variants else []
        overall[name] = {
            "first_correct": sum(actions[key] == v["oracle_action"] for key, v in states.items()),
            "non_drift_false_realign": sum(
                action == "REALIGN" for key, action in actions.items() if key[1] != "true_drift"
            ),
            "by_regime": {
                regime: {
                    "n": sum(key[1] == regime for key in states),
                    "correct": sum(
                        actions[key] == v["oracle_action"] for key, v in states.items()
                        if key[1] == regime
                    ),
                    "actions": dict(Counter(action for key, action in actions.items() if key[1] == regime)),
                }
                for regime in benchmark.REGIMES
            },
            "llm_calls": sum(r["llm"]["calls"] for r in rows),
            "fallbacks": sum(r["llm"]["fallback_count"] for r in rows),
            "api_errors": sum(r["llm"]["api_error_count"] for r in rows),
            "schema_downgrades": sum(r["llm"]["downgrade_count"] for r in rows),
        }

    contrasts = {}
    for arm, ref in COMPARISONS:
        if arm not in choices or ref not in choices:
            continue
        delta_by_layout = Counter()
        gained, lost = [], []
        for key, record in sorted(states.items()):
            oracle = record["oracle_action"]
            delta = int(choices[arm][key] == oracle) - int(choices[ref][key] == oracle)
            delta_by_layout[key[0]] += delta
            if delta > 0:
                gained.append(key)
            if delta < 0:
                lost.append(key)
        contrasts[f"{arm}_vs_{ref}"] = {
            "gained_cases": gained,
            "lost_cases": lost,
            "exact_mcnemar_p": benchmark.exact_mcnemar_two_sided(len(gained), len(lost)),
            "layout_sign_flip_p": benchmark.exact_sign_flip_permutation_p(list(delta_by_layout.values())),
        }
    return {"n_decision_states": len(states), "results": overall, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "replay", "counterfactual"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(benchmark.DEFAULT_SEEDS))
    parser.add_argument("--verify-against", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--revised-prompt-file", type=Path)
    parser.add_argument("--autobio-dir", type=Path, default=benchmark.DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--stage-wm", type=Path, default=benchmark.DEFAULT_STAGE_WM)
    parser.add_argument("--vision-npz", type=Path, default=benchmark.DEFAULT_VISION_NPZ)
    parser.add_argument("--llm-base-url", default=benchmark.DEFAULT_LLM_BASE_URL)
    parser.add_argument("--llm-model", default=benchmark.DEFAULT_LLM_MODEL)
    parser.add_argument("--llm-api-key-file", default=str(benchmark.DEFAULT_LLM_KEY_FILE))
    parser.add_argument("--llm-timeout-sec", type=float, default=benchmark.DEFAULT_LLM_TIMEOUT_SEC)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("use positive worker count and unique seeds and variants")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    states_path = args.out_dir / "states.jsonl"
    results_path = args.out_dir / "decisions.jsonl"
    regimes = ("false_alarm",) if args.mode == "counterfactual" else benchmark.REGIMES
    expected = {(seed, regime) for seed in args.seeds for regime in regimes}
    states = read_ledger(states_path, slot_key)
    if set(states) - expected:
        parser.error("existing states include a different seed set")

    if args.mode in {"capture", "counterfactual"}:
        stage_sources = {
            "autobio_dir": str(args.autobio_dir),
            "stage_wm": str(args.stage_wm),
            "vision_npz": str(args.vision_npz),
        }
        if not all(Path(path).exists() for path in stage_sources.values()):
            parser.error(f"missing simulation assets: {stage_sources}")
        overlap = benchmark.check_seed_overlap(args.seeds)
        if any(overlap.values()):
            parser.error(f"seeds overlap historical corpora: {overlap}")
        benchmark.compute_single_cue_ceilings(
            benchmark.build_design_slots(args.seeds, benchmark.REGIMES),
            expected_seeds=args.seeds,
            expected_regimes=benchmark.REGIMES,
            assert_canonical_36=len(args.seeds) == 12,
        )
        if args.mode == "counterfactual":
            if args.verify_against is None:
                parser.error("counterfactual requires --verify-against")
            target = args.out_dir / "counterfactual_episodes.jsonl"
            worker = force_transport_refinement
        else:
            target = states_path
            worker = capture_slot
        done = read_ledger(target, slot_key)
        if set(done) - expected:
            parser.error(f"existing records in {target} include a different seed set")
        jobs = [
            {
                **stage_sources,
                "env_seed": seed,
                "regime": regime,
                "arms": ["stage_gated_rule"],
                "budget": 12,
                "human_budget": 1,
                "llm_base_url": args.llm_base_url,
                "llm_model": args.llm_model,
                "llm_timeout_sec": args.llm_timeout_sec,
            }
            for seed, regime in sorted(expected - done.keys())
        ]
        write_jobs(worker, jobs, args.workers, target)
        done = read_ledger(target, slot_key)
        if set(done) != expected:
            raise ValueError("run is incomplete")
        if args.mode == "counterfactual":
            summary = compare_counterfactuals(done, args.verify_against)
            result = json.dumps(summary, indent=2) + "\n"
            (args.out_dir / "counterfactual_comparison.json").write_text(result, encoding="utf-8")
            print(result, end="", flush=True)
        elif args.verify_against is not None:
            check_archive(done.values(), args.verify_against)
            print(f"Validated {len(done)} captured states against archived warm-up ledgers.", flush=True)
        return

    if set(states) != expected or args.revised_prompt_file is None:
        parser.error("replay requires all captured states and the archived revised prompt")
    if args.verify_against is not None:
        check_archive(states.values(), args.verify_against)
    prompt = args.revised_prompt_file.read_text(encoding="utf-8").split("----- system prompt -----\n", 1)[1]
    prompt = prompt.removesuffix("\n")
    run = {
        "layout_seeds": args.seeds,
        "variants": args.variants,
        "model": args.llm_model,
        "states_sha256": sha256(states_path.read_bytes()).hexdigest(),
        "revised_prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "evidence_prompt_sha256": sha256(EVIDENCE_PROMPT.encode()).hexdigest(),
    }
    manifest = args.out_dir / "replay_manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != run:
        raise ValueError("existing replay was configured differently; use a separate output directory")
    manifest.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    config = {
        "revised_prompt": prompt,
        "llm_base_url": args.llm_base_url,
        "llm_model": args.llm_model,
        "llm_api_key_file": args.llm_api_key_file,
        "llm_timeout_sec": args.llm_timeout_sec,
    }
    decision_key = lambda row: (slot_key(row), row["variant"])
    decisions = read_ledger(results_path, decision_key)
    jobs = []
    for key, state in sorted(states.items()):
        missing = [name for name in args.variants if (key, name) not in decisions]
        if (key[0] + benchmark.REGIMES.index(key[1])) % 2:
            missing.reverse()
        if missing:
            jobs.append((state, config, missing))
    write_jobs(replay_slot, jobs, args.workers, results_path)
    decisions = read_ledger(results_path, decision_key)
    summary = summarize(states, decisions, args.variants)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
