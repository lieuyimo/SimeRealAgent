"""Compare a live Qwen policy with the original rule at the same recovery decision points."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import run_overlapping_residual_bench as overlap
import run_paired_recovery_3method as recovery

BASE_URLS = ("http://100.64.0.64:8001/v1", "http://100.64.0.6:8001/v1")
MODEL = "qwen38"
DEFAULT_KEY_FILE = Path.home() / ".config/webar-bbo/qwen38.key"
BUDGET, HUMAN_BUDGET = 12, 2
RESIDUAL_SEED = 2026
MODEL_SEED = 701
PROMPT = (
    "Choose one available action for a stalled robotic test-tube transfer in a physics simulation. "
    "EXPLORE runs the next candidate from the same Bayesian optimizer. "
    "REALIGN checks and corrects the spatial mapping without changing the original intent. "
    "REPICK asks the human for a new suggestion targeting the reported bottleneck stage, "
    "using the current mapping. Either request costs one human query and uses one rollout. "
    "A synthetic grounding residual above 2.5 mm usually indicates drift, but this signal can "
    "produce false positives and false negatives. Separate mapping uncertainty from a suggestion "
    "that is physically unsuitable. Use the observed evidence and the remaining budgets to "
    "maximize the probability of finding a feasible candidate. Return only the schema response."
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class QwenRecoveryPolicy:
    def __init__(self, base_url: str, key_file: Path):
        if key_file.stat().st_mode & 0o077:
            raise ValueError("Credential file must be readable only by its owner.")
        key = key_file.read_text().strip()
        if len(key) != 64 or not key.isascii() or any(ch.isspace() for ch in key):
            raise ValueError("Credential file did not contain a 64-character key.")
        self.base_url = base_url
        self._headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        self._opener = build_opener(ProxyHandler({}), NoRedirect())
        self.decisions: list[dict[str, Any]] = []

    def __call__(self, state: dict[str, Any]) -> str:
        choices = state["allowed_actions"]
        schema = {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": choices}},
            "required": ["action"],
            "additionalProperties": False,
        }
        request = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(
                {
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": PROMPT},
                        {"role": "user", "content": json.dumps(state)},
                    ],
                    "seed": MODEL_SEED,
                    "temperature": 0,
                    "max_tokens": 1024,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "recovery_decision",
                            "strict": True,
                            "schema": schema,
                        },
                    },
                }
            ).encode(),
            headers=self._headers,
        )
        starting = time.perf_counter()
        audit = {"state": state, "action": "EXPLORE", "valid": False}
        try:
            with self._opener.open(request, timeout=45) as response:
                result = json.load(response)
            choice = result["choices"][0]
            message = choice["message"]
            audit.update(
                model=result.get("model"),
                fingerprint=result.get("system_fingerprint"),
                finish_reason=choice.get("finish_reason"),
                usage=result.get("usage"),
                has_reasoning=bool(message.get("reasoning_content")),
            )
            answer = json.loads(message.get("content") or "")
            if not isinstance(answer, dict) or set(answer) != {"action"} or answer["action"] not in choices:
                raise ValueError("Invalid action.")
            audit.update(action=answer["action"], valid=True)
        except HTTPError as exc:
            audit["error"] = f"HTTP {exc.code}"
        except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            audit["error"] = type(exc).__name__
        audit["wall_sec"] = round(time.perf_counter() - starting, 4)
        self.decisions.append(audit)
        return audit["action"]

    def preflight(self) -> dict[str, Any]:
        self(
            {
                "trial_index": 5,
                "remaining_rollouts": 8,
                "remaining_queries": 2,
                "grounding_residual_mm": 3.1,
                "bottleneck_stage": "grasp",
                "has_feasible_candidate": False,
                "recent_rollouts": [],
                "allowed_actions": ["EXPLORE", "REALIGN", "REPICK"],
            }
        )
        result = self.decisions.pop()
        if not result["valid"]:
            raise RuntimeError(f"Qwen preflight did not return a valid action: {result}")
        return result


def run(args: argparse.Namespace):
    policy = QwenRecoveryPolicy(args.base_url, args.key_file)
    preflight = policy.preflight()
    print("Qwen API preflight:", json.dumps(preflight), flush=True)
    if args.preflight_only:
        return
    if args.out_dir is None:
        raise ValueError("Specify a new --out-dir for the pilot.")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)

    rate = 0.20
    residuals = overlap.build_stratified_residuals(rate, seed=RESIDUAL_SEED)
    settings = overlap.OVERLAP_SETTINGS if args.all_settings else (
        overlap.OVERLAP_SETTINGS[0],
        overlap.OVERLAP_SETTINGS[3],
    )
    scenarios = list(itertools.product(settings, recovery.CONDITIONS))
    manifest = {
        "budget": BUDGET,
        "human_budget": HUMAN_BUDGET,
        "overlap_rate_in_full_matrix": rate,
        "planned_pairs": len(scenarios),
        "settings": settings,
        "conditions": recovery.CONDITIONS,
        "model": MODEL,
        "model_seed": MODEL_SEED,
        "residual_seed": RESIDUAL_SEED,
        "temperature": 0,
        "max_tokens": 1024,
        "disable_thinking_requested": True,
        "prompt": PROMPT,
        "preflight": preflight,
        "scope": "exploratory recovery-action comparison; shared BO, stagnation gate and final verification",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    runs = []
    with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as run_file, (
        out_dir / "rollouts.jsonl"
    ).open("w", encoding="utf-8") as trial_file, (
        out_dir / "model_decisions.jsonl"
    ).open("w", encoding="utf-8") as decision_file:
        for setting, (condition, drift, good_suggestion) in scenarios:
            variant = setting["variant"]
            ev = recovery._get_autobio_evaluator(variant, setting["env_seed"])
            ctx = (
                overlap.AUTOBIO_HARD_7D_TASK_CONTEXT
                if variant == "cluttered_wet" else overlap.AUTOBIO_7D_TASK_CONTEXT
            )
            pair = setting["setting_id"], condition
            for arm in ("rule", "qwen38"):
                policy.decisions.clear()
                start = time.perf_counter()
                logs, row = overlap._patched_run_episode(
                    evaluator=ev, ctx=ctx, setting=setting, condition_id=condition,
                    is_drifted=drift, is_good_suggestion=good_suggestion,
                    method=recovery.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER,
                    regime_name="overlap_20pct", residual_spec=residuals[pair],
                    budget=BUDGET, human_budget=HUMAN_BUDGET,
                    recovery_policy=policy if arm == "qwen38" else None,
                )
                row.update(scheduler=arm, wall_sec=round(time.perf_counter() - start, 4))
                row.update(model_run_metrics(policy.decisions))
                runs.append(row)
                for item in logs:
                    trial_file.write(json.dumps(dict(item, scheduler=arm)) + "\n")
                for item in policy.decisions:
                    decision_file.write(json.dumps(dict(item, setting_id=pair[0], condition_id=pair[1])) + "\n")
                run_file.write(json.dumps(row) + "\n")
                for stream in (trial_file, decision_file, run_file):
                    stream.flush()
                print(
                    f"{len(runs)}/{2 * len(scenarios)} {pair[0]}/{condition} {arm}: "
                    f"success={row['final_success']} queries={row['human_queries_used']} "
                    f"calls={row['model_calls']} errors={row['model_errors']}",
                    flush=True,
                )

    summary = summarize_runs(runs)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def model_run_metrics(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model_calls": len(decisions),
        "model_errors": sum(not item["valid"] for item in decisions),
        "model_wall_sec": round(sum(item["wall_sec"] for item in decisions), 4),
        "model_prompt_tokens": sum((item.get("usage") or {}).get("prompt_tokens") or 0 for item in decisions),
        "model_completion_tokens": sum((item.get("usage") or {}).get("completion_tokens") or 0 for item in decisions),
        "model_calls_without_usage": sum(not item.get("usage") for item in decisions),
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for arm in ("rule", "qwen38"):
        group = [r for r in runs if r["scheduler"] == arm]
        summary[arm] = {
            "runs": len(group),
            "successful": sum(r["final_success"] for r in group),
            "mean_queries": statistics.mean(r["human_queries_used"] for r in group),
            "model_calls": sum(r["model_calls"] for r in group),
            "model_errors": sum(r["model_errors"] for r in group),
            "model_prompt_tokens": sum(r["model_prompt_tokens"] for r in group),
            "model_completion_tokens": sum(r["model_completion_tokens"] for r in group),
            "model_calls_without_usage": sum(r["model_calls_without_usage"] for r in group),
            "mean_wall_sec": statistics.mean(r["wall_sec"] for r in group),
            "total_rollouts": sum(r["total_rollouts"] for r in group),
            "runtime_errors": sum(r["runtime_error_count"] for r in group),
        }
    matched = list(zip(runs[::2], runs[1::2], strict=True))
    summary["matched_success"] = {
        "both": sum(rule["final_success"] and model["final_success"] for rule, model in matched),
        "rule_only": sum(rule["final_success"] and not model["final_success"] for rule, model in matched),
        "qwen38_only": sum(model["final_success"] and not rule["final_success"] for rule, model in matched),
        "neither": sum(not rule["final_success"] and not model["final_success"] for rule, model in matched),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", choices=BASE_URLS, default=BASE_URLS[0])
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--all-settings", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
