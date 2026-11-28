"""Analyze the operator-study JSONL produced by study/hri_study.py.

The loader joins start/choice/timeout events per (participant, round) and joins
block-level NASA-TLX + Trust ratings (`block_rating` events) by
`(participant, block_index, condition)` (with graceful fallback to legacy
per-round `ratings` events).

Primary analysis: participant-level paired C2-C1 accuracy with a sign-flip
permutation (matching power_sim.py).  Secondary: per-scenario contrasts with
Holm correction, latency, block-level NASA-TLX, block-level trust, timeout
sensitivity, completion audit (12 scored rounds & 4 block ratings per
participant), and ui_lang distribution if present.

Usage:
  python analysis/analyze_study.py --input study.jsonl --out study_analysis.json
  python analysis/analyze_study.py --self-test --out study_selftest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCENARIOS = ("S1", "S2", "S3")
CONDITIONS = ("C1", "C2")
TLX_ITEMS = ("mental", "physical", "temporal", "performance", "effort", "frustration")
EXPECTED_SCORED_ROUNDS = 12
EXPECTED_BLOCK_RATINGS = 4


def load_study_log(
    path: Path,
) -> tuple[
    dict[tuple[str, int], list[dict[str, Any]]],
    dict[tuple[str, int, str], dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] = {}
    post_events: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        event = row.get("event")
        if event == "post":
            post_events[row["participant"]] = row
            continue
        if event == "block_rating":
            bidx = row.get("block_index", row.get("block"))
            cond = row.get("condition")
            if bidx is not None and cond is not None:
                block_ratings[(row["participant"], int(bidx), str(cond))] = row
            continue
        groups[(row["participant"], int(row["round"]))].append(row)
    return groups, block_ratings, post_events


def load_events(path: Path) -> dict[tuple[str, int], list[dict[str, Any]]]:
    groups, _, _ = load_study_log(path)
    return groups


def build_records(
    groups: dict[tuple[str, int], list[dict[str, Any]]],
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    block_ratings = block_ratings or {}
    records: list[dict[str, Any]] = []
    for (participant, rnd), rows in sorted(groups.items()):
        base = next((r for r in rows if "condition" in r), None)
        if base is None:
            continue
        choice = next((r for r in rows if r.get("event") == "choice"), None)
        timeout = next((r for r in rows if r.get("event") == "timeout"), None)
        legacy_ratings = next((r for r in rows if r.get("event") == "ratings"), None)
        started = next((r for r in rows if r.get("event") == "start"), None)

        cond = base.get("condition")
        raw_block = base.get("block_index", base.get("block"))
        block_index = int(raw_block) if raw_block is not None else None

        blk_rating = (
            block_ratings.get((participant, block_index, str(cond)))
            if block_index is not None and cond is not None
            else None
        )
        rating_row = blk_rating if blk_rating is not None else legacy_ratings
        tlx = rating_row.get("tlx") if rating_row else None
        trust_val = rating_row.get("trust") if rating_row else None

        ui_lang = None
        for ev in (choice, timeout, legacy_ratings, started, blk_rating):
            if ev and ev.get("ui_lang") is not None:
                ui_lang = str(ev["ui_lang"])
                break

        records.append({
            "participant": participant,
            "round": rnd,
            "condition": cond,
            "scenario": base.get("scenario"),
            "vignette_id": base.get("vignette_id"),
            "block_index": block_index,
            "practice": bool(base.get("practice")),
            "scored": bool(base.get("scored")),
            "correct_action": base.get("correct_action"),
            "choice": choice.get("first_choice") if choice else None,
            "correct": bool(choice.get("choice_correct")) if choice else False,
            "final_success": bool(choice.get("final_success")) if choice else False,
            "timeout": timeout is not None,
            "latency_sec": (
                float(choice.get("latency_sec"))
                if choice
                else (float(timeout.get("latency_sec")) if timeout else None)
            ),
            "confidence": int(choice.get("confidence")) if choice else None,
            "started": started is not None,
            "tlx": tlx,
            "tlx_raw": float(np.mean(list(tlx.values()))) if tlx else None,
            "trust": int(trust_val) if trust_val is not None else None,
            "rating_level": (
                "block" if blk_rating is not None else ("round" if legacy_ratings is not None else None)
            ),
            "ui_lang": ui_lang,
        })
    return records


def scored(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r["scored"] and not r["practice"]]


def participant_accuracy(
    records: list[dict[str, Any]], scenario: str | None = None
) -> dict[tuple[str, str], float]:
    bucket: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in records:
        if scenario and r["scenario"] != scenario:
            continue
        bucket[(r["participant"], r["condition"])].append(r["correct"])
    return {k: float(np.mean(v)) for k, v in bucket.items()}


def sign_flip_p(diffs: np.ndarray, rng: np.random.Generator, n_perm: int = 20000) -> float | None:
    if len(diffs) == 0:
        return None
    obs = float(diffs.mean())
    if np.allclose(diffs, 0):
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm = (signs * diffs).mean(axis=1)
    return float((np.abs(perm) >= abs(obs) - 1e-15).mean())


def boot_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 20000) -> list[float] | None:
    if len(values) == 0:
        return None
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[key] = adj
        prev = adj
    return out


def contrast(
    records: list[dict[str, Any]],
    scenario: str | None,
    rng: np.random.Generator,
    exclude_timeout: bool = False,
) -> dict[str, Any]:
    subset = [r for r in records if scenario is None or r["scenario"] == scenario]
    if exclude_timeout:
        subset = [r for r in subset if not r["timeout"]]
    per = participant_accuracy(subset, scenario=None)
    parts = sorted({p for p, c in per if c == "C2"} & {p for p, c in per if c == "C1"})
    diffs = np.array([per[(p, "C2")] - per[(p, "C1")] for p in parts], dtype=float)
    return {
        "n_participants": len(parts),
        "mean_acc_C1": float(np.mean([per[(p, "C1")] for p in parts])) if parts else None,
        "mean_acc_C2": float(np.mean([per[(p, "C2")] for p in parts])) if parts else None,
        "mean_diff": float(diffs.mean()) if len(diffs) else None,
        "bootstrap_ci95": boot_ci(diffs, rng),
        "sign_flip_p": sign_flip_p(diffs, rng),
    }


def _paired_summary(vals: dict[tuple[str, str], list[float]], rng: np.random.Generator) -> dict[str, Any]:
    per = {k: float(np.mean(v)) for k, v in vals.items()}
    parts = sorted({p for p, c in per if c == "C2"} & {p for p, c in per if c == "C1"})
    diffs = np.array([per[(p, "C2")] - per[(p, "C1")] for p in parts], dtype=float)
    return {
        "n_participants": len(parts),
        "C1_mean": float(np.mean([per[(p, "C1")] for p in parts])) if parts else None,
        "C2_mean": float(np.mean([per[(p, "C2")] for p in parts])) if parts else None,
        "mean_diff": float(diffs.mean()) if len(diffs) else None,
        "bootstrap_ci95": boot_ci(diffs, rng),
        "sign_flip_p": sign_flip_p(diffs, rng),
    }


def secondary(
    records: list[dict[str, Any]],
    rng: np.random.Generator,
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    latency_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        if r.get("latency_sec") is not None:
            latency_vals[(r["participant"], r["condition"])].append(float(r["latency_sec"]))
    out["latency_sec"] = _paired_summary(latency_vals, rng)

    if block_ratings:
        tlx_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        trust_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        for (participant, _, cond), row in sorted(block_ratings.items()):
            tlx = row.get("tlx")
            if isinstance(tlx, dict) and tlx:
                tlx_vals[(participant, cond)].append(float(np.mean(list(tlx.values()))))
            if row.get("trust") is not None:
                trust_vals[(participant, cond)].append(float(row["trust"]))
        out["tlx_raw"] = _paired_summary(tlx_vals, rng)
        out["trust"] = _paired_summary(trust_vals, rng)
    else:
        for metric in ("tlx_raw", "trust"):
            vals: dict[tuple[str, str], list[float]] = defaultdict(list)
            for r in records:
                if r.get(metric) is not None:
                    vals[(r["participant"], r["condition"])].append(float(r[metric]))
            out[metric] = _paired_summary(vals, rng)
    return out


def _ui_lang_distribution(
    recs: list[dict[str, Any]],
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    round_counts: dict[str, int] = defaultdict(int)
    part_langs: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        lang = r.get("ui_lang")
        if lang is not None:
            round_counts[str(lang)] += 1
            part_langs[r["participant"]].add(str(lang))

    block_counts: dict[str, int] = defaultdict(int)
    if block_ratings:
        for row in block_ratings.values():
            lang = row.get("ui_lang")
            if lang is not None:
                block_counts[str(lang)] += 1
                part_langs[row["participant"]].add(str(lang))

    if not round_counts and not block_counts:
        return None

    return {
        "by_scored_round": dict(sorted(round_counts.items())),
        "by_block_rating": dict(sorted(block_counts.items())) if block_counts else None,
        "by_participant": {
            "zh_only": sum(1 for ls in part_langs.values() if ls == {"zh"}),
            "en_only": sum(1 for ls in part_langs.values() if ls == {"en"}),
            "mixed": sum(1 for ls in part_langs.values() if len(ls) > 1),
        },
    }


def analyze(
    records: list[dict[str, Any]],
    rng: np.random.Generator,
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    recs = scored(records)
    participants = sorted({r["participant"] for r in recs})
    completion = {p: sum(r["participant"] == p for r in recs) for p in participants}
    incomplete = [p for p, cnt in completion.items() if cnt != EXPECTED_SCORED_ROUNDS]

    block_rating_completion = None
    if block_ratings is not None:
        block_rating_completion = {
            p: sum(1 for (bp, _, _) in block_ratings if bp == p) for p in participants
        }

    pooled = contrast(recs, None, rng)
    by_scenario = {s: contrast(recs, s, rng) for s in SCENARIOS}
    raw_p = {s: by_scenario[s]["sign_flip_p"] for s in SCENARIOS if by_scenario[s]["sign_flip_p"] is not None}
    adjusted = holm(raw_p) if raw_p else {}
    for s in SCENARIOS:
        by_scenario[s]["holm_p"] = adjusted.get(s)

    return {
        "expected_scored_rounds_per_participant": EXPECTED_SCORED_ROUNDS,
        "expected_block_ratings_per_participant": EXPECTED_BLOCK_RATINGS,
        "n_records": len(recs),
        "n_participants": len(participants),
        "n_timeouts": sum(r["timeout"] for r in recs),
        "completion": completion,
        "incomplete_participants": incomplete,
        "all_complete_12_scored": bool(completion) and len(incomplete) == 0,
        "n_block_ratings": len(block_ratings) if block_ratings is not None else 0,
        "block_rating_completion": block_rating_completion,
        "ui_lang_distribution": _ui_lang_distribution(recs, block_ratings),
        "pooled": pooled,
        "by_scenario": by_scenario,
        "timeout_sensitivity_pooled": contrast(recs, None, rng, exclude_timeout=True),
        "secondary": secondary(recs, rng, block_ratings=block_ratings),
        "reliance": None,
        "reliance_note": "No recommendation is shown in either condition; H3 is descriptive only.",
    }


def self_test(out_json: Path, n_participants: int = 24, seed: int = 7) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study"))
    from hri_study import ACTIONS, StudySession, assignment  # noqa: E402

    rng = np.random.default_rng(seed)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_json.parent / "selftest_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "hri_study.jsonl"
    if log_path.exists():
        log_path.unlink()
    sess = StudySession(log_dir)
    for i in range(n_participants):
        pid = f"P{i:03d}"
        base_lang = "zh" if i < int(0.75 * n_participants) else "en"
        for spec in assignment(pid):
            # Simulate two bilingual participants switching mid-session.
            lang = "en" if (i in (0, 1) and spec["round"] > 7) else base_lang
            sess.advance({
                "participant": pid,
                "action": "start",
                "round": spec["round"],
                "ui_lang": lang,
                "request_id": f"{pid}-{spec['round']}-s",
            })
            correct = spec["correct_action"]
            p_correct = 0.85 if spec["condition"] == "C2" else 0.55
            choice = (
                correct
                if rng.random() < p_correct
                else str(rng.choice([a for a in ACTIONS if a != correct]))
            )
            sess.advance({
                "participant": pid,
                "action": "choose",
                "round": spec["round"],
                "choice": choice,
                "confidence": int(rng.integers(40, 96)),
                "ui_lang": lang,
                "request_id": f"{pid}-{spec['round']}-c",
            })
            if spec["block_end"]:
                sess.advance({
                    "participant": pid,
                    "action": "rate",
                    "block_index": spec["block"],
                    "condition": spec["condition"],
                    "tlx": {k: int(rng.integers(10, 80)) for k in TLX_ITEMS},
                    "trust": int(rng.integers(40, 90)),
                    "ui_lang": lang,
                    "request_id": f"{pid}-b{spec['block']}-r",
                })
        sess.advance({
            "participant": pid,
            "action": "post",
            "jian": [int(rng.integers(1, 8)) for _ in range(12)],
            "manipulation": "noticed belief view",
            "debrief_ack": True,
            "ui_lang": base_lang,
            "request_id": f"{pid}-post",
        })

    groups, block_ratings, _ = load_study_log(log_path)
    records = build_records(groups, block_ratings=block_ratings)
    result = analyze(records, rng, block_ratings=block_ratings)
    assert result["all_complete_12_scored"] is True, result["incomplete_participants"]
    assert result["n_records"] == n_participants * EXPECTED_SCORED_ROUNDS
    assert result["n_block_ratings"] == n_participants * EXPECTED_BLOCK_RATINGS
    assert result["secondary"]["tlx_raw"]["C1_mean"] is not None
    assert result["secondary"]["trust"]["C2_mean"] is not None
    assert result["ui_lang_distribution"] is not None

    result["self_test"] = True
    result["self_test_note"] = "SYNTHETIC DATA, not a real study result."
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False)[:2400])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--out", type=Path, default=Path("study_analysis.json"))
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.self_test:
        self_test(args.out, seed=args.seed)
        return
    if not args.input:
        raise SystemExit("Provide --input or --self-test.")
    groups, block_ratings, _ = load_study_log(args.input)
    records = build_records(groups, block_ratings=block_ratings)
    result = analyze(records, rng, block_ratings=block_ratings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False)[:2400])


if __name__ == "__main__":
    main()
