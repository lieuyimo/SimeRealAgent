"""Evaluate an LLINBO-style guardrailed hybrid Qwen scheduler on the 80-condition MuJoCo residual benchmark.

Single-factor controlled ablation preserving the identical system prompt, model, seed,
archived MuJoCo environment settings, and Stage-GP optimizer as `run_qwen_matched_recovery.py`,
wrapping `QwenRecoveryPolicy` with a strict infeasibility guardrail:
  1. When `has_feasible_candidate == False` and untried recovery actions exist, `"EXPLORE"` is
     removed so the scheduler cannot procrastinate while failing.
  2. If only 1 untried recovery action remains, that complementary action executes directly as
     `guardrail_complementary_fallback` without a 1-choice LLM call.
  3. If >= 2 recovery actions remain (`["REALIGN", "REPICK"]`), live Qwen arbitrates under the
     constrained action set (`qwen_guardrailed_arbiter`).
  4. When `has_feasible_candidate == True`, `"EXPLORE"` remains allowed (`qwen_feasible_tradeoff`)
     so Qwen can still trade off follow-up queries vs. incumbent improvement.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_overlapping_residual_bench as overlap  # noqa: E402
import run_paired_recovery_3method as recovery  # noqa: E402
from run_qwen_matched_recovery import (  # noqa: E402
    FIXED,
    REGIMES,
    RULE,
    STATIC,
    case_key,
    compare,
    group_metrics,
    load_reference,
    read_json,
    read_rows,
    save_json,
)
from run_qwen_recovery_pilot import (
    BASE_URLS,
    BUDGET,
    DEFAULT_KEY_FILE,
    HUMAN_BUDGET,
    MODEL,
    MODEL_SEED,
    PROMPT,
    QwenRecoveryPolicy,
)


class GuardrailedQwenRecoveryPolicy:
    """LLINBO-style feasibility guardrail wrapping QwenRecoveryPolicy."""

    def __init__(
        self,
        base_url: str,
        key_file: Path,
        expected_fingerprint: str | None = None,
        llm_callable: Callable[[dict[str, Any]], dict[str, Any] | str] | None = None,
    ) -> None:
        self.base_url = base_url
        self.expected_fingerprint = expected_fingerprint
        self._llm_callable = llm_callable
        self._inner = None if llm_callable is not None else QwenRecoveryPolicy(base_url, key_file)
        self.decisions: list[dict[str, Any]] = []

    def preflight(self) -> dict[str, Any]:
        if self._inner is None:
            return {"valid": True, "model": MODEL, "fingerprint": self.expected_fingerprint or "mock"}
        res = self._inner.preflight()
        self.expected_fingerprint = res.get("fingerprint")
        return res

    def _invoke_llm(
        self,
        raw_state: dict[str, Any],
        effective_allowed: list[str],
        decision_source: str,
    ) -> str:
        gated_state = dict(raw_state, allowed_actions=list(effective_allowed))
        if self._inner is not None:
            action = self._inner(gated_state)
            audit = dict(self._inner.decisions.pop())
            audit["state"] = raw_state
            audit["effective_allowed_actions"] = list(effective_allowed)
            audit["decision_source"] = decision_source
            if not audit.get("valid", False) and audit["action"] not in effective_allowed:
                audit["action"] = effective_allowed[0]
            self.decisions.append(audit)
            return audit["action"]

        assert self._llm_callable is not None
        t0 = time.perf_counter()
        resp = self._llm_callable(gated_state)
        if isinstance(resp, dict):
            action = str(resp["action"])
            usage = resp.get("usage")
            fp = resp.get("fingerprint", self.expected_fingerprint)
        else:
            action = str(resp)
            usage = None
            fp = self.expected_fingerprint
        if action not in effective_allowed:
            raise ValueError(f"Injected LLM returned invalid action {action!r} not in {effective_allowed}")
        self.decisions.append(
            {
                "state": raw_state,
                "effective_allowed_actions": list(effective_allowed),
                "decision_source": decision_source,
                "action": action,
                "valid": True,
                "model": MODEL,
                "fingerprint": fp,
                "finish_reason": "stop",
                "usage": usage,
                "has_reasoning": False,
                "wall_sec": round(time.perf_counter() - t0, 4),
            }
        )
        return action

    def __call__(self, state: dict[str, Any]) -> str:
        raw_allowed = list(state["allowed_actions"])
        has_feasible = bool(state.get("has_feasible_candidate", False))
        recovery_ops = [a for a in raw_allowed if a != "EXPLORE"]

        if not has_feasible and recovery_ops:
            effective_allowed = recovery_ops
            if len(recovery_ops) == 1:
                chosen = recovery_ops[0]
                self.decisions.append(
                    {
                        "state": state,
                        "effective_allowed_actions": list(effective_allowed),
                        "decision_source": "guardrail_complementary_fallback",
                        "action": chosen,
                        "valid": True,
                        "model": MODEL,
                        "fingerprint": self.expected_fingerprint,
                        "finish_reason": "guardrail_fallback",
                        "usage": None,
                        "has_reasoning": False,
                        "wall_sec": 0.0,
                    }
                )
                return chosen
            return self._invoke_llm(state, effective_allowed, "qwen_guardrailed_arbiter")

        return self._invoke_llm(state, raw_allowed, "qwen_feasible_tradeoff")


def hybrid_run_metrics(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    llm_decs = [d for d in decisions if d.get("decision_source") != "guardrail_complementary_fallback"]
    return {
        "decision_points": len(decisions),
        "llm_calls": len(llm_decs),
        "guardrail_fallbacks": sum(
            1 for d in decisions if d.get("decision_source") == "guardrail_complementary_fallback"
        ),
        "guardrail_arbiter_calls": sum(
            1 for d in decisions if d.get("decision_source") == "qwen_guardrailed_arbiter"
        ),
        "feasible_tradeoff_calls": sum(
            1 for d in decisions if d.get("decision_source") == "qwen_feasible_tradeoff"
        ),
        "model_errors": sum(not d["valid"] for d in llm_decs),
        "model_wall_sec": round(sum(d["wall_sec"] for d in llm_decs), 4),
        "model_prompt_tokens": sum(((d.get("usage") or {}).get("prompt_tokens") or 0) for d in llm_decs),
        "model_completion_tokens": sum(((d.get("usage") or {}).get("completion_tokens") or 0) for d in llm_decs),
        "model_calls_without_usage": sum(not d.get("usage") for d in llm_decs),
    }


def validate_hybrid_record(
    record: dict[str, Any],
    reference_row: dict[str, Any],
    reference_trials: list[dict[str, Any]],
    fingerprint: str,
) -> None:
    row, trials, decisions = record["run"], record["rollouts"], record["decisions"]
    fields = (
        "overlap_regime",
        "setting_id",
        "condition_id",
        "variant",
        "opt_seed",
        "is_drifted",
        "is_good_suggestion",
        "initial_grounding_residual_mm",
        "is_false_positive",
        "is_false_negative",
    )
    if any(row[field] != reference_row[field] for field in fields):
        raise ValueError(f"Unmatched case: {case_key(row)}")
    if [t["trial_index"] for t in trials] != list(range(1, BUDGET + 1)) or row["total_rollouts"] != BUDGET:
        raise ValueError(f"Incomplete rollout log: {case_key(row)}")
    observed = ("params", "success", "failed_stage", "executed_stages", "objective_score", "runtime_error")
    for current, frozen in zip(trials[:3], reference_trials[:3], strict=True):
        if any(current[field] != frozen[field] for field in observed):
            raise ValueError(f"Warm-up diverged before scheduler activation: {case_key(row)}")

    metrics = hybrid_run_metrics(decisions)
    if metrics != {k: row[k] for k in metrics}:
        raise ValueError(f"Decision metrics mismatch for {case_key(row)}")

    for d in decisions:
        src = d.get("decision_source")
        if d["action"] not in d["effective_allowed_actions"]:
            raise ValueError(f"Action outside effective allowed set: {case_key(row)}")
        has_feas = bool(d["state"].get("has_feasible_candidate", False))
        has_rec = any(a != "EXPLORE" for a in d["state"]["allowed_actions"])
        if not has_feas and has_rec and "EXPLORE" in d["effective_allowed_actions"]:
            raise ValueError(f"Guardrail invariant violated (EXPLORE leaked while infeasible): {case_key(row)}")
        if src != "guardrail_complementary_fallback" and d["valid"]:
            if (d["model"], d["fingerprint"]) != (MODEL, fingerprint):
                raise ValueError(f"Model identity mismatch during {case_key(row)}: {d['model']} / {d['fingerprint']}")
        if d["state"].keys() & {"is_drifted", "is_good_suggestion", "is_false_positive", "is_false_negative"}:
            raise ValueError(f"Leaked oracle condition labels into policy state: {case_key(row)}")

    first = next((t["trial_index"] for t in trials if t["success"]), None)
    if (row["first_success_trial"], row["final_success"], row["human_queries_used"]) != (
        first,
        first is not None,
        trials[-1]["human_queries_used"],
    ) or row["human_queries_used"] > HUMAN_BUDGET:
        raise ValueError(f"Run summary disagrees with rollouts: {case_key(row)}")


def run_case(job: tuple[dict[str, Any], dict[str, Any], str, Path, str]) -> dict[str, Any]:
    prior, setting, url, key_file, fingerprint = job
    policy = GuardrailedQwenRecoveryPolicy(url, key_file, expected_fingerprint=fingerprint)
    variant = prior["variant"]
    start = time.perf_counter()
    ev = recovery._get_autobio_evaluator(variant, setting["env_seed"])
    ctx = overlap.AUTOBIO_HARD_7D_TASK_CONTEXT if variant == "cluttered_wet" else overlap.AUTOBIO_7D_TASK_CONTEXT
    traces, row = overlap._patched_run_episode(
        evaluator=ev,
        ctx=ctx,
        setting=setting,
        condition_id=prior["condition_id"],
        is_drifted=prior["is_drifted"],
        is_good_suggestion=prior["is_good_suggestion"],
        method=recovery.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER,
        regime_name=prior["overlap_regime"],
        residual_spec={
            "initial_residual_mm": prior["initial_grounding_residual_mm"],
            "is_false_positive": prior["is_false_positive"],
            "is_false_negative": prior["is_false_negative"],
        },
        budget=BUDGET,
        human_budget=HUMAN_BUDGET,
        recovery_policy=policy,
    )
    row.update(
        scheduler="hybrid_qwen38",
        wall_sec=round(time.perf_counter() - start, 4),
        **hybrid_run_metrics(policy.decisions),
    )
    return {"run": row, "rollouts": traces, "decisions": policy.decisions, "source": "guardrailed_hybrid_run"}


def load_unguarded_map(unguarded_dir: Path | None) -> dict[tuple[str, str, str], dict[str, Any]]:
    if unguarded_dir is None:
        return {}
    path = unguarded_dir / "matched_runs.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing unguarded matched_runs.jsonl: {path}")
    out = {case_key(r): r["qwen38"] for r in read_rows(path)}
    if len(out) != 80:
        raise ValueError(f"Expected 80 unguarded conditions in {path}, got {len(out)}")
    return out


def write_results(
    directory: Path,
    records: dict[tuple[str, str, str], dict[str, Any]],
    baselines: dict[Any, dict[str, Any]],
    unguarded_map: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    arms = ["hybrid_qwen38", "rule"]
    if unguarded_map:
        arms.append("unguarded_qwen38")
    arms.extend(["fixed", "static"])

    aligned: list[dict[str, Any]] = []
    all_decisions: list[dict[str, Any]] = []
    for key in sorted(records):
        regime, setting, condition = key
        record = records[key]
        entry: dict[str, Any] = {
            "overlap_regime": regime,
            "setting_id": setting,
            "condition_id": condition,
            "hybrid_qwen38": record["run"],
            "rule": baselines[RULE, *key],
            "fixed": baselines[FIXED, "shared_baseline", setting, condition],
            "static": baselines[STATIC, "shared_baseline", setting, condition],
        }
        if unguarded_map:
            entry["unguarded_qwen38"] = unguarded_map[key]
        aligned.append(entry)
        all_decisions.extend(record["decisions"])

    with (directory / "matched_runs.jsonl").open("w", encoding="utf-8") as fh:
        for row in aligned:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "conditions": len(aligned),
        "hybrid_rollouts": sum(r["hybrid_qwen38"]["total_rollouts"] for r in aligned),
        "api_and_guardrail": hybrid_run_metrics(all_decisions),
        "per_regime": {},
        "total": {},
        "baseline_note": "Single-factor controlled ablation matching archived baselines and unguarded qwen38 across all 80 conditions (4 regimes x 5 settings x 4 conditions).",
    }
    for regime in (*REGIMES, "total"):
        rows = [r for r in aligned if r["overlap_regime"] == regime] if regime != "total" else aligned
        if not rows:
            continue
        by_arm = {arm: [r[arm] for r in rows] for arm in arms}
        report = {
            "metrics": {arm: group_metrics(group) for arm, group in by_arm.items()},
            "paired_vs_hybrid": {
                arm: {
                    "hybrid_only": sum(
                        h["final_success"] and not b["final_success"]
                        for h, b in zip(by_arm["hybrid_qwen38"], by_arm[arm], strict=True)
                    ),
                    "baseline_only": sum(
                        b["final_success"] and not h["final_success"]
                        for h, b in zip(by_arm["hybrid_qwen38"], by_arm[arm], strict=True)
                    ),
                    "both": compare(by_arm["hybrid_qwen38"], by_arm[arm])["both"],
                    "neither": compare(by_arm["hybrid_qwen38"], by_arm[arm])["neither"],
                }
                for arm in arms[1:]
            },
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
    parser.add_argument("--unguarded-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-url", choices=BASE_URLS, default=BASE_URLS[0])
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    cases, baselines, archived = load_reference(args.reference_dir)
    unguarded_map = load_unguarded_map(args.unguarded_dir)

    preflight = GuardrailedQwenRecoveryPolicy(args.base_url, args.key_file).preflight()
    fingerprint = preflight["fingerprint"]
    if not fingerprint or preflight["model"] != MODEL:
        raise RuntimeError(f"Unexpected preflight identity: {preflight}")

    output = args.out_dir.resolve()
    manifest = {
        "reference_sha256": {
            name: hashlib.sha256((args.reference_dir / name).read_bytes()).hexdigest()
            for name in ("overlapping_residual_summary.json", "overlapping_residual_trials.jsonl")
        },
        "model": MODEL,
        "fingerprint": fingerprint,
        "base_url": args.base_url,
        "model_seed": MODEL_SEED,
        "prompt": PROMPT,
        "temperature": 0,
        "max_tokens": 1024,
        "disable_thinking_requested": True,
        "guardrail_rule": "Strip EXPLORE from allowed_actions while has_feasible_candidate is False; directly execute single remaining recovery op as guardrail_complementary_fallback.",
        "budget": BUDGET,
        "human_budget": HUMAN_BUDGET,
        "planned_conditions": len(cases),
        "regimes": list(REGIMES),
    }
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "cases"
    checkpoint.mkdir(exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Existing output directory has a conflicting manifest.json.")
    save_json(manifest_path, manifest)

    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    for file in checkpoint.glob("*.json"):
        rec = read_json(file)
        records[case_key(rec["run"])] = rec
    for key, rec in records.items():
        validate_hybrid_record(rec, cases[key][0], archived[RULE, *key], fingerprint)

    pending = {k: v for k, v in cases.items() if k not in records}
    print(
        f"Hybrid guardrailed model={MODEL} fp={fingerprint}; {len(cases)} total, "
        f"{len(records)} resumed, {len(pending)} pending",
        flush=True,
    )
    if pending:
        ctx_mp = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx_mp) as pool:
            futures = {
                pool.submit(run_case, (prior, setting, args.base_url, args.key_file, fingerprint)): key
                for key, (prior, setting) in pending.items()
            }
            for fut in as_completed(futures):
                key = futures[fut]
                rec = fut.result()
                validate_hybrid_record(rec, cases[key][0], archived[RULE, *key], fingerprint)
                save_json(checkpoint / ("__".join(key) + ".json"), rec)
                records[key] = rec
                row = rec["run"]
                print(
                    f"{len(records)}/{len(cases)} {'/'.join(key)}: succ={row['final_success']} "
                    f"q={row['human_queries_used']} llm={row['llm_calls']} "
                    f"fb={row['guardrail_fallbacks']} err={row['model_errors']} sim_err={row['runtime_error_count']}",
                    flush=True,
                )

    summary = write_results(output, records, baselines, unguarded_map)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
