"""Run Qwen on every condition in the archived MuJoCo residual benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import statistics
import time
from pathlib import Path
from typing import Any

import run_overlapping_residual_bench as overlap
import run_paired_recovery_3method as recovery
from run_qwen_recovery_pilot import (
    BASE_URLS, DEFAULT_KEY_FILE, MODEL, MODEL_SEED, PROMPT,
    QwenRecoveryPolicy, model_run_metrics,
)

RULE = recovery.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER.value
FIXED = recovery.RecoveryMethodId.FIXED_ORDER_RECOVERY.value
STATIC = recovery.RecoveryMethodId.STATIC_PRIOR_BO.value
REGIMES = tuple(name for name, _ in overlap.OVERLAP_REGIMES)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def case_key(row: dict) -> tuple[str, str, str]:
    return row["overlap_regime"], row["setting_id"], row["condition_id"]


def load_reference(directory: Path) -> tuple[dict, dict, dict]:
    reference = read_json(directory / "overlapping_residual_summary.json")
    if (reference["backend"], reference["budget"], reference["human_budget"]) != (
        "autobio_mujoco_3_3_0", 12, 2
    ):
        raise ValueError("Expected the archived AutoBio MuJoCo benchmark with B=12 and H=2.")
    rows = reference["per_run_summaries"]
    by_method = {(r["method"], *case_key(r)): r for r in rows}
    settings = {s["setting_id"]: s for s in overlap.OVERLAP_SETTINGS}
    conditions = {condition: (drift, suggestion) for condition, drift, suggestion in recovery.CONDITIONS}
    rule_keys = {(regime, setting, condition) for regime in REGIMES for setting in settings for condition in conditions}
    shared_keys = {("shared_baseline", setting, condition) for setting in settings for condition in conditions}
    expected = {(RULE, *k) for k in rule_keys} | {
        (method, *k) for method in (STATIC, FIXED) for k in shared_keys
    }
    if len(rows) != len(expected) or set(by_method) != expected:
        raise ValueError("Archived condition grid is incomplete or has duplicates.")
    for r in rows:
        s = settings[r["setting_id"]]
        if (r["variant"], r["opt_seed"], r["is_drifted"], r["is_good_suggestion"]) != (
            s["variant"], s["opt_seed"], *conditions[r["condition_id"]]
        ):
            raise ValueError(f"Archived setting or condition mismatch: {case_key(r)}")

    archived = defaultdict(list)
    for trial in read_rows(directory / "overlapping_residual_trials.jsonl"):
        archived[trial["method"], *case_key(trial)].append(trial)
    if set(archived) != expected or any(
        sorted(t["trial_index"] for t in log) != list(range(1, 13)) for log in archived.values()
    ):
        raise ValueError("Archived rollout grid does not contain 12 trials for each search.")
    for log in archived.values():
        log.sort(key=lambda t: t["trial_index"])
    return {
        k: (by_method[RULE, *k], settings[k[1]]) for k in sorted(rule_keys)
    }, by_method, archived


def validate_record(record: dict, reference_row: dict, reference_trials: list[dict], fingerprint: str):
    row, trials, decisions = record["run"], record["rollouts"], record["decisions"]
    fields = (
        "overlap_regime", "setting_id", "condition_id", "variant", "opt_seed", "is_drifted",
        "is_good_suggestion", "initial_grounding_residual_mm", "is_false_positive", "is_false_negative",
    )
    if any(row[field] != reference_row[field] for field in fields):
        raise ValueError(f"Unmatched case: {case_key(row)}")
    if [t["trial_index"] for t in trials] != list(range(1, 13)) or row["total_rollouts"] != 12:
        raise ValueError(f"Incomplete rollout log: {case_key(row)}")
    observed = ("params", "success", "failed_stage", "executed_stages", "objective_score", "runtime_error")
    for current, frozen in zip(trials[:3], reference_trials[:3], strict=True):
        if any(current[field] != frozen[field] for field in observed):
            raise ValueError(f"Warm-up diverged before either scheduler was active: {case_key(row)}")
    if model_run_metrics(decisions) != {k: row[k] for k in model_run_metrics(decisions)}:
        raise ValueError(f"Decision metrics do not match the trace: {case_key(row)}")
    for d in decisions:
        if d["valid"] and (d["model"], d["fingerprint"]) != (MODEL, fingerprint):
            raise ValueError(f"Server model identity changed during case: {case_key(row)}")
        if d["state"].keys() & {"is_drifted", "is_good_suggestion", "is_false_positive", "is_false_negative"}:
            raise ValueError(f"Injected labels entered the policy state: {case_key(row)}")
    first = next((t["trial_index"] for t in trials if t["success"]), None)
    if (row["first_success_trial"], row["final_success"], row["human_queries_used"]) != (
        first, first is not None, trials[-1]["human_queries_used"]
    ) or row["human_queries_used"] > 2:
        raise ValueError(f"Run summary disagrees with its rollouts: {case_key(row)}")


def load_pilot(directory: Path, fingerprint: str) -> dict:
    manifest = read_json(directory / "manifest.json")
    expected = {
        "budget": 12, "human_budget": 2, "model": MODEL, "model_seed": MODEL_SEED, "temperature": 0,
        "max_tokens": 1024, "disable_thinking_requested": True, "prompt": PROMPT,
    }
    if any(manifest.get(k) != val for k, val in expected.items()) or manifest["preflight"]["fingerprint"] != fingerprint:
        raise ValueError("The earlier pilot uses a different protocol or model identity.")
    records = {
        case_key(r): {"run": r, "rollouts": [], "decisions": [], "source": "reused_pilot"}
        for r in read_rows(directory / "runs.jsonl") if r["scheduler"] == MODEL
    }
    for row in read_rows(directory / "rollouts.jsonl"):
        if row["scheduler"] == MODEL:
            records[case_key(row)]["rollouts"].append(row)
    for row in read_rows(directory / "model_decisions.jsonl"):
        key = ("overlap_20pct", row["setting_id"], row["condition_id"])
        records[key]["decisions"].append(row)
    return records


def run_case(job: tuple[dict, dict, str, Path]) -> dict:
    prior, setting, url, key_file = job
    policy = QwenRecoveryPolicy(url, key_file)
    variant = prior["variant"]
    start = time.perf_counter()
    ev = recovery._get_autobio_evaluator(variant, setting["env_seed"])
    ctx = overlap.AUTOBIO_HARD_7D_TASK_CONTEXT if variant == "cluttered_wet" else overlap.AUTOBIO_7D_TASK_CONTEXT
    traces, row = overlap._patched_run_episode(
        evaluator=ev, ctx=ctx, setting=setting, condition_id=prior["condition_id"],
        is_drifted=prior["is_drifted"], is_good_suggestion=prior["is_good_suggestion"],
        method=recovery.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER, regime_name=prior["overlap_regime"],
        residual_spec={
            "initial_residual_mm": prior["initial_grounding_residual_mm"],
            "is_false_positive": prior["is_false_positive"], "is_false_negative": prior["is_false_negative"],
        },
        budget=12, human_budget=2, recovery_policy=policy,
    )
    row.update(scheduler=MODEL, wall_sec=round(time.perf_counter() - start, 4), **model_run_metrics(policy.decisions))
    return {"run": row, "rollouts": traces, "decisions": policy.decisions, "source": "matched_run"}


def group_metrics(runs: list[dict]) -> dict:
    successes = [r for r in runs if r["final_success"]]
    return {
        "searches": len(runs),
        "successes": len(successes),
        "mean_queries": statistics.mean(r["human_queries_used"] for r in runs),
        "mean_first_success_among_successes": statistics.mean(r["first_success_trial"] for r in successes) if successes else None,
        "mean_round_capped_at_13": statistics.mean(r["first_success_trial"] or 13 for r in runs),
        "verified_best": sum(r["verified_best"] for r in runs),
        "runtime_errors": sum(r["runtime_error_count"] for r in runs),
    }


def compare(qwen_rows: list[dict], baseline: list[dict]) -> dict:
    pairs = list(zip(qwen_rows, baseline, strict=True))
    return {
        "qwen_only": sum(q["final_success"] and not b["final_success"] for q, b in pairs),
        "baseline_only": sum(b["final_success"] and not q["final_success"] for q, b in pairs),
        "both": sum(q["final_success"] and b["final_success"] for q, b in pairs),
        "neither": sum(not q["final_success"] and not b["final_success"] for q, b in pairs),
    }


def write_results(directory: Path, records: dict, baselines: dict) -> dict:
    arms = ("qwen38", "rule", "fixed", "static")
    aligned = []
    all_decisions = []
    for key in sorted(records):
        regime, setting, condition = key
        record = records[key]
        aligned.append({
            "overlap_regime": regime, "setting_id": setting, "condition_id": condition,
            "qwen38": record["run"],
            "rule": baselines[RULE, *key],
            "fixed": baselines[FIXED, "shared_baseline", setting, condition],
            "static": baselines[STATIC, "shared_baseline", setting, condition],
        })
        all_decisions.extend(record["decisions"])
    with (directory / "matched_runs.jsonl").open("w", encoding="utf-8") as f:
        for row in aligned:
            f.write(json.dumps(row) + "\n")
    summary = {
        "conditions": len(aligned),
        "source_counts": {source: sum(r["source"] == source for r in records.values()) for source in ("reused_pilot", "matched_run")},
        "qwen_rollouts": sum(r["qwen38"]["total_rollouts"] for r in aligned),
        "api": model_run_metrics(all_decisions),
        "per_regime": {},
        "total": {},
        "baseline_note": "Fixed-order and static-prior actions ignore the injected residual. Their 20 archived outcomes are reused across the four regimes. Regimes reuse layouts and seeds, so pooled totals are descriptive.",
    }
    for regime in (*REGIMES, "total"):
        rows = [r for r in aligned if r["overlap_regime"] == regime] if regime != "total" else aligned
        if not rows:
            continue
        by_arm = {arm: [r[arm] for r in rows] for arm in arms}
        report = {
            "metrics": {arm: group_metrics(group) for arm, group in by_arm.items()},
            "paired_success": {arm: compare(by_arm["qwen38"], by_arm[arm]) for arm in arms[1:]},
        }
        if regime == "total":
            summary["total"] = report
        else:
            summary["per_regime"][regime] = report
    save_json(directory / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--base-url", choices=BASE_URLS, default=BASE_URLS[0])
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    cases, baselines, archived = load_reference(args.reference_dir)
    if args.validate_only:
        if args.pilot_dir:
            fingerprint = read_json(args.pilot_dir / "manifest.json")["preflight"]["fingerprint"]
            for key, record in load_pilot(args.pilot_dir, fingerprint).items():
                validate_record(record, cases[key][0], archived[RULE, *key], fingerprint)
        print(f"Validated {len(cases)} input conditions, {len(baselines)} archived runs, and pilot compatibility.")
        return
    if args.out_dir is None:
        parser.error("--out-dir is required for a remote run")
    preflight = QwenRecoveryPolicy(args.base_url, args.key_file).preflight()
    fingerprint = preflight["fingerprint"]
    if not fingerprint or preflight["model"] != MODEL:
        raise RuntimeError("The API failed to provide the expected model identity.")
    output = args.out_dir.resolve()
    pilots = load_pilot(args.pilot_dir, fingerprint) if args.pilot_dir else {}
    manifest = {
        "reference_sha256": {
            name: hashlib.sha256((args.reference_dir / name).read_bytes()).hexdigest()
            for name in ("overlapping_residual_summary.json", "overlapping_residual_trials.jsonl")
        },
        "model": MODEL, "fingerprint": fingerprint, "base_url": args.base_url, "model_seed": MODEL_SEED,
        "prompt": PROMPT, "temperature": 0, "max_tokens": 1024, "disable_thinking_requested": True,
        "budget": 12, "human_budget": 2, "planned_conditions": len(cases),
        "reuse_pilot_conditions": len(pilots), "regimes": list(REGIMES),
    }
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "cases"
    checkpoint.mkdir(exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("An existing run has a different manifest.")
    save_json(manifest_path, manifest)
    records = dict(pilots)
    for file in checkpoint.glob("*.json"):
        row = read_json(file)
        records[case_key(row["run"])] = row
    for key, record in records.items():
        validate_record(record, cases[key][0], archived[RULE, *key], fingerprint)
    pending = {key: val for key, val in cases.items() if key not in records}
    print(f"model={MODEL} fingerprint={fingerprint}; {len(cases)} conditions, {len(records)} verified, {len(pending)} pending", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {
                pool.submit(run_case, (prior, setting, args.base_url, args.key_file)): key
                for key, (prior, setting) in pending.items()
            }
            for future in as_completed(futures):
                key = futures[future]
                record = future.result()
                validate_record(record, cases[key][0], archived[RULE, *key], fingerprint)
                save_json(checkpoint / ("__".join(key) + ".json"), record)
                records[key] = record
                row = record["run"]
                print(
                    f"{len(records)}/{len(cases)} {'/'.join(key)}: success={row['final_success']} "
                    f"queries={row['human_queries_used']} calls={row['model_calls']} "
                    f"api_errors={row['model_errors']} sim_errors={row['runtime_error_count']}",
                    flush=True,
                )
    print(json.dumps(write_results(output, records, baselines), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
