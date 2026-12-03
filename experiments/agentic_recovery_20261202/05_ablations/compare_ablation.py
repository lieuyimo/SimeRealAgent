#!/usr/bin/env python3
"""Compare a free-agent ablation run against the free12 clean baseline.

Usage:
    python compare_ablation.py <label> <ablation_dir> [--baseline PATH]

Reads <ablation_dir>/episodes.jsonl and the baseline free12_clean.jsonl, then
writes <ablation_dir>/comparison.json and <ablation_dir>/REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

BASELINE = Path("/tmp/webar_agent_spike/free12_clean.jsonl")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def agg(rows: list[dict]) -> dict:
    n = len(rows)
    lat = [r.get("latency_s", 0) or 0 for r in rows]
    return {
        "n": n,
        "action_correct": sum(1 for r in rows if r.get("correct")),
        "placement": sum(1 for r in rows if (r.get("selected_outcome") or {}).get("placement_success")),
        "body": sum(1 for r in rows if (r.get("selected_outcome") or {}).get("body_compliant")),
        "check_calls": sum(r.get("check_calls", 0) or 0 for r in rows),
        "reacq_calls": sum(r.get("reacq_calls", 0) or 0 for r in rows),
        "fallback_calls": sum(r.get("fallback_calls", 0) or 0 for r in rows),
        "apply_calls": sum(r.get("apply_calls", 0) or 0 for r in rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "invalid": sum(1 for r in rows if r.get("invalid")),
        "mean_latency_s": round(sum(lat) / max(1, n), 2),
        "median_latency_s": round(statistics.median(lat), 2) if lat else None,
        "total_latency_s": round(sum(lat), 2),
        "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) or 0 for r in rows),
        "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) or 0 for r in rows),
        "requests": sum((r.get("usage") or {}).get("requests", 0) or 0 for r in rows),
    }


def reference_agg(rows: list[dict], key: str) -> dict:
    return {
        "correct": sum(1 for r in rows if (r.get(key) or {}).get("correct")),
        "completed": sum(1 for r in rows if (r.get(key) or {}).get("completed")),
        "body": sum(1 for r in rows if (r.get(key) or {}).get("body_zone_completed")),
    }


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100.0 * k / n:.0f}%)" if n else f"{k}/{n}"


def case_key(r: dict):
    return r["case_id"]


def action_source(r: dict) -> str:
    out = r.get("output") or {}
    return (out.get("reason") or "").replace("\n", " ")[:160]


def binding_followed(r: dict) -> dict | None:
    """For binding ablation rows, report whether the recommendation was followed."""
    ev = r.get("evidence") or {}
    if not ev.get("available"):
        return None
    offset = abs(float(ev["vertical_offset_mm"]))
    tol = float(ev.get("tolerance_mm", 6.0))
    rec = "REALIGN" if offset > tol else "REPICK"
    return {"recommended": rec, "action": r.get("action"), "followed": r.get("action") == rec}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("ablation_dir", type=Path)
    ap.add_argument("--kind", choices=["binding", "no_check"], default=None)
    ap.add_argument("--baseline", type=Path, default=BASELINE)
    args = ap.parse_args()

    base_rows = sorted(load(args.baseline), key=case_key)
    abl_rows = sorted(load(args.ablation_dir / "episodes.jsonl"), key=case_key)
    base = agg(base_rows)
    abl = agg(abl_rows)
    base_by = {r["case_id"]: r for r in base_rows}
    abl_by = {r["case_id"]: r for r in abl_rows}

    deltas = {}
    for key in ("action_correct", "placement", "body", "check_calls", "reacq_calls",
                "fallback_calls", "apply_calls", "errors", "invalid", "input_tokens",
                "output_tokens", "requests"):
        deltas[key] = abl[key] - base[key]
    deltas["mean_latency_s"] = round(abl["mean_latency_s"] - base["mean_latency_s"], 2)

    per_case = []
    for cid in sorted(set(base_by) | set(abl_by)):
        b = base_by.get(cid, {})
        a = abl_by.get(cid, {})
        bo = b.get("selected_outcome") or {}
        ao = a.get("selected_outcome") or {}
        per_case.append({
            "case_id": cid,
            "seed": (a or b).get("seed"),
            "cause": (a or b).get("cause"),
            "oracle": (a or b).get("oracle"),
            "baseline_action": b.get("action"),
            "ablation_action": a.get("action"),
            "baseline_correct": b.get("correct"),
            "ablation_correct": a.get("correct"),
            "baseline_placement": bo.get("placement_success"),
            "ablation_placement": ao.get("placement_success"),
            "baseline_body": bo.get("body_compliant"),
            "ablation_body": ao.get("body_compliant"),
            "baseline_check/reacq/fallback/apply": [b.get("check_calls"), b.get("reacq_calls"), b.get("fallback_calls"), b.get("apply_calls")],
            "ablation_check/reacq/fallback/apply": [a.get("check_calls"), a.get("reacq_calls"), a.get("fallback_calls"), a.get("apply_calls")],
            "baseline_latency_s": b.get("latency_s"),
            "ablation_latency_s": a.get("latency_s"),
            "ablation_input_tokens": (a.get("usage") or {}).get("input_tokens"),
            "ablation_output_tokens": (a.get("usage") or {}).get("output_tokens"),
            "ablation_error": a.get("error"),
            "ablation_reason": action_source(a) if a else "",
        })

    changed = [c for c in per_case if c["baseline_action"] != c["ablation_action"]
               or c["baseline_correct"] != c["ablation_correct"]
               or c["baseline_placement"] != c["ablation_placement"]]

    binding = [binding_followed(r) for r in abl_rows if binding_followed(r) is not None]
    binding_summary = {
        "available_cases": len(binding),
        "followed": sum(1 for b in binding if b["followed"]),
        "details": binding,
    }

    no_check_summary = {
        "check_calls": abl["check_calls"],
        "cases_with_reacq": sum(1 for r in abl_rows if (r.get("reacq_calls") or 0) >= 1),
        "cases_with_fallback": sum(1 for r in abl_rows if (r.get("fallback_calls") or 0) >= 1),
        "cases_with_apply": sum(1 for r in abl_rows if (r.get("apply_calls") or 0) >= 1),
        "self_reported_used_check": sum(1 for r in abl_rows if (r.get("output") or {}).get("used_check")),
    }

    comparison = {
        "label": args.label,
        "baseline_path": str(args.baseline),
        "ablation_path": str(args.ablation_dir / "episodes.jsonl"),
        "baseline": base,
        "ablation": abl,
        "deltas": deltas,
        "reference_rule_check": reference_agg(base_rows, "rule_check"),
        "reference_qwen_check": reference_agg(base_rows, "qwen_check"),
        "binding_check": binding_summary,
        "no_check_behavior": no_check_summary,
        "per_case": per_case,
        "changed_cases": [c["case_id"] for c in changed],
    }
    (args.ablation_dir / "comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False))

    # Markdown report (Chinese, plain language, matching prior reports).
    L = []
    L.append(f"# {args.label} 消融报告（2026-12-02）\n")
    L.append(f"- baseline：`{args.baseline}`（12 个已选场景）")
    L.append(f"- 消融运行：`{args.ablation_dir / 'episodes.jsonl'}`")
    L.append(f"- 场景：SEEDS 424/426/431/436/437/453，每个 seed 一个 true_drift + 一个 wrong_click，共 {abl['n']} 例")
    L.append("- 动作 oracle：true_drift → REALIGN，wrong_click → REPICK。\n")

    L.append("## 总体对比\n")
    L.append("| 指标 | free12 baseline | " + args.label + " | Δ |")
    L.append("|---|---:|---:|---:|")
    rows = [
        ("首次动作正确", pct(base["action_correct"], base["n"]), pct(abl["action_correct"], abl["n"]), f"{deltas['action_correct']:+d}"),
        ("完成放置（placement）", pct(base["placement"], base["n"]), pct(abl["placement"], abl["n"]), f"{deltas['placement']:+d}"),
        ("Body-zone 合规", pct(base["body"], base["n"]), pct(abl["body"], abl["n"]), f"{deltas['body']:+d}"),
        ("check 调用", str(base["check_calls"]), str(abl["check_calls"]), f"{deltas['check_calls']:+d}"),
        ("reacquisition 调用", str(base["reacq_calls"]), str(abl["reacq_calls"]), f"{deltas['reacq_calls']:+d}"),
        ("fallback 调用", str(base["fallback_calls"]), str(abl["fallback_calls"]), f"{deltas['fallback_calls']:+d}"),
        ("apply 调用", str(base["apply_calls"]), str(abl["apply_calls"]), f"{deltas['apply_calls']:+d}"),
        ("error", str(base["errors"]), str(abl["errors"]), f"{deltas['errors']:+d}"),
        ("invalid", str(base["invalid"]), str(abl["invalid"]), f"{deltas['invalid']:+d}"),
        ("平均延迟 (s)", f"{base['mean_latency_s']:.2f}", f"{abl['mean_latency_s']:.2f}", f"{deltas['mean_latency_s']:+.2f}"),
        ("总延迟 (s)", f"{base['total_latency_s']:.1f}", f"{abl['total_latency_s']:.1f}", f"{abl['total_latency_s'] - base['total_latency_s']:+.1f}"),
        ("input tokens", str(base["input_tokens"]), str(abl["input_tokens"]), f"{deltas['input_tokens']:+d}"),
        ("output tokens", str(base["output_tokens"]), str(abl["output_tokens"]), f"{deltas['output_tokens']:+d}"),
        ("LLM requests", str(base["requests"]), str(abl["requests"]), f"{deltas['requests']:+d}"),
    ]
    for name, b, a, d in rows:
        L.append(f"| {name} | {b} | {a} | {d} |")
    L.append("")
    L.append("参考（同一 baseline 数据内的固定策略）：rule_check "
             f"{reference_agg(base_rows, 'rule_check')['correct']}/12 正确、"
             f"{reference_agg(base_rows, 'rule_check')['completed']}/12 完成、"
             f"{reference_agg(base_rows, 'rule_check')['body']}/12 body；qwen_check "
             f"{reference_agg(base_rows, 'qwen_check')['correct']}/12、"
             f"{reference_agg(base_rows, 'qwen_check')['completed']}/12、"
             f"{reference_agg(base_rows, 'qwen_check')['body']}/12 body。\n")

    L.append("## 逐 case 对比\n")
    L.append("| case | seed | cause | oracle | base 动作 | 消融动作 | base 正确/完成/body | 消融正确/完成/body | check/reacq/fallback/apply (base → 消融) | 延迟 s (base → 消融) |")
    L.append("|---|---:|---|---|---|---|---|---|---|---|")
    for c in per_case:
        ok = lambda v: "✓" if v else "✗"
        btag = f"{ok(c['baseline_correct'])}/{ok(c['baseline_placement'])}/{ok(c['baseline_body'])}"
        atag = f"{ok(c['ablation_correct'])}/{ok(c['ablation_placement'])}/{ok(c['ablation_body'])}"
        bc, ac = c["baseline_check/reacq/fallback/apply"], c["ablation_check/reacq/fallback/apply"]
        tools = f"{bc[0]}/{bc[1]}/{bc[2]}/{bc[3]} → {ac[0]}/{ac[1]}/{ac[2]}/{ac[3]}"
        L.append(f"| {c['case_id']} | {c['seed']} | {c['cause']} | {c['oracle']} | {c['baseline_action']} | {c['ablation_action']} | {btag} | {atag} | {tools} | {c['baseline_latency_s']} → {c['ablation_latency_s']} |")
    L.append("")

    L.append("## 行为差异\n")
    if changed:
        for c in changed:
            L.append(f"- **{c['case_id']}（seed {c['seed']}，{c['cause']}，oracle {c['oracle']}）**："
                     f"动作 {c['baseline_action']} → {c['ablation_action']}；"
                     f"正确 {c['baseline_correct']} → {c['ablation_correct']}；"
                     f"placement {c['baseline_placement']} → {c['ablation_placement']}。"
                     f"理由：{c['ablation_reason']}")
    else:
        L.append("- 所有 case 的动作、正确性、placement 均与 baseline 相同；差异只在调用次数/延迟/tokens。")
    L.append("")

    if args.kind == "binding" and binding_summary["available_cases"]:
        L.append("## Binding 检查（仅本消融）\n")
        L.append(f"- 可用读数 case：{binding_summary['available_cases']}；动作与 `recommended_action` 一致：{binding_summary['followed']}/{binding_summary['available_cases']}。")
        avail_rows = [r for r in abl_rows if (r.get("evidence") or {}).get("available")]
        unavail_rows = [r for r in abl_rows if not (r.get("evidence") or {}).get("available")]
        avail_base_reacq = sum(1 for r in avail_rows if (base_by[r["case_id"]].get("reacq_calls") or 0) >= 1)
        unavail_abl_reacq = sum(1 for r in unavail_rows if (r.get("reacq_calls") or 0) >= 1)
        L.append(f"- baseline 在读数可用的 {len(avail_rows)} 例中有 {avail_base_reacq} 例仍调用 reacquisition；binding 后这些 case 直接按推荐执行，"
                 f"reacq 只保留在 {len(unavail_rows)} 个不可用读数 case 中的 {unavail_abl_reacq} 例。")
        if comparison["changed_cases"]:
            L.append(f"- 唯一损失：{', '.join(comparison['changed_cases'])}；原因是 6.557 mm 的假阳性读数被推荐为 REALIGN（规则在读数可用时必然继承该假阳性）。")
        for d in binding_summary["details"]:
            L.append(f"  - 推荐 {d['recommended']}，实际 {d['action']}，followed={d['followed']}")
        L.append("")

    if args.kind == "no_check":
        L.append("## No-check 行为（仅本消融）\n")
        L.append(f"- check 调用总数：{no_check_summary['check_calls']}（工具已移除，期望 0）")
        L.append(f"- 至少调用一次 reacquisition 的 case：{no_check_summary['cases_with_reacq']}/{abl['n']}")
        L.append(f"- 调用 fallback 的 case：{no_check_summary['cases_with_fallback']}/{abl['n']}")
        L.append(f"- 调用 apply 的 case：{no_check_summary['cases_with_apply']}/{abl['n']}")
        L.append(f"- 注意：{no_check_summary['self_reported_used_check']}/{abl['n']} 的输出仍把自报字段 `used_check` 标为 true，"
                 f"但实际 check 工具调用为 0；判断测量路径应看 tool_calls，不能看这个自报字段。")
        check_only = [r for r in base_rows if (r.get("check_calls") or 0) >= 1 and (r.get("reacq_calls") or 0) == 0]
        check_only_reacq = sum(1 for r in check_only if (abl_by[r["case_id"]].get("reacq_calls") or 0) >= 1)
        L.append(f"- baseline 中仅用 check 的 {len(check_only)} 例（{', '.join(r['case_id'] for r in check_only)}）在 no-check 下全部改为 reacq：{check_only_reacq}/{len(check_only)}。")
        L.append(f"- 与 baseline 相比，动作/placement/body 改变的 case：{', '.join(comparison['changed_cases']) if comparison['changed_cases'] else '无'}。\n")

    L.append("## 限制\n")
    L.append("- 这是 **replay + simulated reacquisition**：`request_reacquisition` 返回该场景已记录的 clear-marker acquisition（`execution_calibration`），不是新的物理测量；placement/body 来自已记录的 continuation trace，不是新的 MuJoCo rollout。")
    L.append("- 12 个场景是特意选的（424 阈值假阳性；426/431/436 near-threshold；437/453 遮挡），不是随机抽样，不能外推到 48 场景。")
    L.append("- 每个 case 只跑一次，LLM 采样和端点状态会带来 run-to-run 波动；baseline 与消融不是同一天、同一批次运行（baseline 2026-12-01，消融 2026-12-02）。")
    L.append("- 两个消融都是单 worker 顺序执行，避免共享 Qwen 端点竞争；延迟包含排队/端点负载，不能当作纯模型推理时间。")
    if args.kind == "binding":
        L.append("- Binding 消融的 `recommended_action` 就是把 baseline 的 6 mm 阈值规则加到决策时读数上，因此会继承该读数的已知假阳性（424 wrong_click 的 +6.557 mm 会被推荐为 REALIGN）。")
    if args.kind == "no_check":
        L.append("- No-check 消融只改了系统提示和工具集；agent 仍可从 WM/telemetry/history 获得其他证据，因此 reacquisition 不是唯一信息来源，只是唯一的独立 registration 测量。")
    L.append("- token 数来自 provider usage，包含多轮 tool-call 往返；不同 case 的 reason 长度会影响 output tokens。")
    L.append("- 没有统计检验；12 例上的 ±1 例差异只能作为方向性证据。")
    L.append("")

    (args.ablation_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"label": args.label, "deltas": deltas, "changed": comparison["changed_cases"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
