"""Analyze the operator-study JSONL produced by study/hri_study.py.

The loader joins start/choice/timeout events per (participant, round) and joins
block-level NASA-TLX + Trust ratings (`block_rating` events) by
`(participant, block_index, condition)` (with graceful fallback to legacy
per-round `ratings` events and legacy logs lacking separated initial/final
telemetry or `delta_concordance`).

Primary analysis: participant-level paired C2-C1 first-choice accuracy
(`initial_correct` from an on-time submission) with a sign-flip permutation
(matching power_sim.py), plus Scheme A stratification by `delta_concordance`
(`concordant` vs `conflicting`). A recorded timeout is incorrect. A round
with neither a submission nor a timeout is missing. The paired accuracy
analyses require six resolved scored rounds in each interface.
Secondary: final-choice accuracy (`final_correct`), per-scenario contrasts with
Holm correction, observed decision time (`initial_decision_time_s`) vs submit
time (`submit_time_s`) & server elapsed audit (`server_elapsed_s`),
`choice_changes` revision rate, block-level NASA-TLX, block-level trust,
timeout sensitivity, completion audit (12 scored rounds & 4 block ratings per
participant), and ui_lang distribution if present. Trial confidence is
summarized on submitted rounds. The end-of-study questionnaire is descriptive
for the session as a whole.

Usage:
  python analysis/analyze_study.py --input study.jsonl --out study_analysis.json
  python analysis/analyze_study.py --self-test --out study_selftest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCENARIOS = ("S1", "S2", "S3")
CONDITIONS = ("C1", "C2")
DELTA_CONCORDANCE_VALUES = ("concordant", "conflicting")
TLX_ITEMS = ("mental", "physical", "temporal", "performance", "effort", "frustration")
EXPECTED_SCORED_ROUNDS = 12
EXPECTED_ROUNDS_PER_CONDITION = EXPECTED_SCORED_ROUNDS // len(CONDITIONS)
EXPECTED_BLOCK_RATINGS = 4
BLOCK_RATINGS_PER_CONDITION = EXPECTED_BLOCK_RATINGS // len(CONDITIONS)
POST_ITEM_COUNT = 12
# These positions are negatively phrased in the deployed questionnaire.
REVERSE_POST_ITEMS = frozenset(range(5, 12))


def _infer_delta_concordance(vignette_id: Any, practice: bool) -> str | None:
    if practice or (isinstance(vignette_id, str) and vignette_id.startswith("P")):
        return "concordant"
    if isinstance(vignette_id, str) and "v" in vignette_id:
        try:
            idx = int(vignette_id.rsplit("v", 1)[1])
            return "concordant" if idx % 2 == 0 else "conflicting"
        except ValueError:
            return None
    return None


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
    versions = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        versions.add(row.get("study_version", "legacy"))
        if len(versions) > 1:
            raise ValueError("Analyze each study protocol version in a separate log.")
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
        is_practice = bool(base.get("practice"))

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

        delta_concordance = None
        for ev in (choice, timeout, started, base):
            if ev and ev.get("delta_concordance") in DELTA_CONCORDANCE_VALUES:
                delta_concordance = str(ev["delta_concordance"])
                break
        if delta_concordance is None:
            delta_concordance = _infer_delta_concordance(base.get("vignette_id"), is_practice)

        initial_choice = None
        final_choice = None
        round_outcome = "unresolved"
        initial_correct = None
        final_correct = None
        choice_changes = 0
        choice_history: list[dict[str, Any]] = []

        if choice:
            round_outcome = "submitted"
            initial_choice = choice.get("initial_choice", choice.get("first_choice"))
            final_choice = choice.get("final_choice", choice.get("first_choice"))
            if "initial_correct" in choice:
                initial_correct = bool(choice["initial_correct"])
            elif "correct" in choice:
                initial_correct = bool(choice["correct"])
            else:
                initial_correct = bool(choice.get("choice_correct"))
            if "final_correct" in choice:
                final_correct = bool(choice["final_correct"])
            elif "final_success" in choice:
                final_correct = bool(choice["final_success"])
            else:
                final_correct = initial_correct
            if choice.get("choice_changes") is not None:
                choice_changes = int(choice["choice_changes"])
            elif initial_choice != final_choice:
                choice_changes = 1
            if isinstance(choice.get("choice_history"), list):
                choice_history = list(choice["choice_history"])
        elif timeout:
            round_outcome = "timeout"
            initial_correct = False
            final_correct = False

        ev_time = choice if choice else timeout
        server_elapsed_s = None
        initial_decision_time_s = None
        submit_time_s = None
        latency_sec = None
        if ev_time:
            raw_srv = ev_time.get("server_elapsed_s", ev_time.get("latency_sec"))
            if raw_srv is not None:
                server_elapsed_s = float(raw_srv)
            raw_lat = ev_time.get("latency_sec", raw_srv)
            if raw_lat is not None:
                latency_sec = float(raw_lat)
            raw_submit = ev_time.get("submit_time_s", server_elapsed_s)
            if raw_submit is not None:
                submit_time_s = float(raw_submit)
            raw_init_t = ev_time.get("initial_decision_time_s", ev_time.get("decision_time_s", submit_time_s))
            if raw_init_t is not None:
                initial_decision_time_s = float(raw_init_t)

        records.append({
            "participant": participant,
            "round": rnd,
            "condition": cond,
            "scenario": base.get("scenario"),
            "vignette_id": base.get("vignette_id"),
            "delta_concordance": delta_concordance,
            "block_index": block_index,
            "practice": is_practice,
            "scored": bool(base.get("scored")),
            "correct_action": base.get("correct_action"),
            "initial_choice": initial_choice,
            "final_choice": final_choice,
            "choice": initial_choice,
            "initial_correct": initial_correct,
            "final_correct": final_correct,
            "correct": initial_correct,
            "final_success": final_correct,
            "choice_changes": choice_changes,
            "changed_choice": choice_changes > 0,
            "choice_history": choice_history,
            "round_outcome": round_outcome,
            "timeout": round_outcome == "timeout",
            "initial_decision_time_s": initial_decision_time_s,
            "submit_time_s": submit_time_s,
            "server_elapsed_s": server_elapsed_s,
            "latency_sec": latency_sec,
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
    records: list[dict[str, Any]],
    scenario: str | None = None,
    outcome_key: str = "initial_correct",
    delta_concordance: str | None = None,
) -> dict[tuple[str, str], float]:
    bucket: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in records:
        if scenario and r["scenario"] != scenario:
            continue
        if delta_concordance and r.get("delta_concordance") != delta_concordance:
            continue
        bucket[(r["participant"], r["condition"])].append(bool(r[outcome_key]))
    return {k: float(np.mean(v)) for k, v in bucket.items()}


def sign_flip_p(diffs: np.ndarray, rng: np.random.Generator, n_perm: int = 20000) -> float | None:
    if len(diffs) == 0:
        return None
    obs = float(diffs.mean())
    if np.allclose(diffs, 0):
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm = (signs * diffs).mean(axis=1)
    exceedances = np.count_nonzero(np.abs(perm) >= abs(obs) - 1e-15)
    return float((exceedances + 1) / (n_perm + 1))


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
    outcome_key: str = "initial_correct",
    delta_concordance: str | None = None,
) -> dict[str, Any]:
    subset = [
        r for r in records
        if r[outcome_key] is not None
        and (scenario is None or r["scenario"] == scenario)
        and (delta_concordance is None or r.get("delta_concordance") == delta_concordance)
    ]
    if exclude_timeout:
        subset = [r for r in subset if not r["timeout"]]
    per = participant_accuracy(subset, scenario=None, outcome_key=outcome_key)
    paired = {p for p, c in per if c == "C2"} & {p for p, c in per if c == "C1"}
    parts = sorted(paired)
    diffs = np.array([per[(p, "C2")] - per[(p, "C1")] for p in parts], dtype=float)
    return {
        "n_participants": len(parts),
        "n_trials": sum(r["participant"] in paired for r in subset),
        "mean_acc_C1": float(np.mean([per[(p, "C1")] for p in parts])) if parts else None,
        "mean_acc_C2": float(np.mean([per[(p, "C2")] for p in parts])) if parts else None,
        "mean_diff": float(diffs.mean()) if len(diffs) else None,
        "bootstrap_ci95": boot_ci(diffs, rng),
        "sign_flip_p": sign_flip_p(diffs, rng),
    }


def _paired_summary(
    vals: dict[tuple[str, str], list[float]],
    rng: np.random.Generator,
    *,
    min_per_condition: int = 1,
) -> dict[str, Any]:
    per = {k: float(np.mean(v)) for k, v in vals.items() if len(v) >= min_per_condition}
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


def _revision_bucket(subset: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(subset)
    n_changed = sum(1 for r in subset if r.get("choice_changes", 0) > 0)
    n_diff_final = sum(1 for r in subset if not r["timeout"] and r["initial_choice"] != r["final_choice"])
    total_changes = sum(int(r.get("choice_changes", 0)) for r in subset)
    return {
        "n_trials": n,
        "n_trials_with_change": n_changed,
        "change_trial_rate": float(n_changed / n) if n else None,
        "mean_choice_changes": float(total_changes / n) if n else None,
        "n_initial_ne_final": n_diff_final,
        "initial_ne_final_rate": float(n_diff_final / n) if n else None,
    }


def choice_revision_summary(records: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    non_timeout = [r for r in records if not r["timeout"]]
    wrong_to_right = sum(
        1 for r in non_timeout
        if r["initial_choice"] != r["final_choice"] and not r["initial_correct"] and r["final_correct"]
    )
    right_to_wrong = sum(
        1 for r in non_timeout
        if r["initial_choice"] != r["final_choice"] and r["initial_correct"] and not r["final_correct"]
    )
    wrong_to_wrong = sum(
        1 for r in non_timeout
        if r["initial_choice"] != r["final_choice"] and not r["initial_correct"] and not r["final_correct"]
    )
    returned_to_initial = sum(
        1 for r in non_timeout
        if r.get("choice_changes", 0) > 0 and r["initial_choice"] == r["final_choice"]
    )
    change_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        change_vals[(r["participant"], r["condition"])].append(1.0 if r.get("choice_changes", 0) > 0 else 0.0)
    return {
        **_revision_bucket(records),
        "transitions": {
            "wrong_to_right": wrong_to_right,
            "right_to_wrong": right_to_wrong,
            "wrong_to_wrong": wrong_to_wrong,
            "returned_to_initial": returned_to_initial,
        },
        "by_condition": {
            cond: _revision_bucket([r for r in records if r["condition"] == cond])
            for cond in CONDITIONS
        },
        "by_concordance": {
            conc: {
                "all": _revision_bucket([r for r in records if r.get("delta_concordance") == conc]),
                "C1": _revision_bucket([r for r in records if r.get("delta_concordance") == conc and r["condition"] == "C1"]),
                "C2": _revision_bucket([r for r in records if r.get("delta_concordance") == conc and r["condition"] == "C2"]),
            }
            for conc in DELTA_CONCORDANCE_VALUES
        },
        "paired_C2_vs_C1_change_rate": _paired_summary(change_vals, rng),
    }


def secondary(
    records: list[dict[str, Any]],
    rng: np.random.Generator,
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    submitted = [r for r in records if r["round_outcome"] == "submitted"]
    for metric in ("initial_decision_time_s", "submit_time_s", "server_elapsed_s", "latency_sec", "confidence"):
        vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in submitted:
            if r.get(metric) is not None:
                vals[(r["participant"], r["condition"])].append(float(r[metric]))
        out[metric] = _paired_summary(vals, rng)

    change_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in submitted:
        change_vals[(r["participant"], r["condition"])].append(1.0 if r.get("choice_changes", 0) > 0 else 0.0)
    out["choice_change_rate"] = _paired_summary(change_vals, rng)

    if block_ratings:
        tlx_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        trust_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        for (participant, _, cond), row in sorted(block_ratings.items()):
            tlx = row.get("tlx")
            if isinstance(tlx, dict) and all(tlx.get(item) is not None for item in TLX_ITEMS):
                tlx_vals[(participant, cond)].append(float(np.mean([tlx[item] for item in TLX_ITEMS])))
            if row.get("trust") is not None:
                trust_vals[(participant, cond)].append(float(row["trust"]))
        for metric, values in (("tlx_raw", tlx_vals), ("trust", trust_vals)):
            out[metric] = _paired_summary(values, rng, min_per_condition=BLOCK_RATINGS_PER_CONDITION)
            out[metric]["required_blocks_per_condition"] = BLOCK_RATINGS_PER_CONDITION
    else:
        for metric in ("tlx_raw", "trust"):
            vals = defaultdict(list)
            for r in records:
                if r.get(metric) is not None:
                    vals[(r["participant"], r["condition"])].append(float(r[metric]))
            out[metric] = _paired_summary(vals, rng)
    return out


def summarize_post_questionnaire(
    events: dict[str, dict[str, Any]], eligible: set[str],
) -> dict[str, Any]:
    valid_responses = []
    for event in events.values():
        ratings = event.get("jian")
        if (isinstance(ratings, list) and len(ratings) == POST_ITEM_COUNT
                and all(type(value) is int and 1 <= value <= 7 for value in ratings)):
            valid_responses.append(ratings)
    n_valid = len(valid_responses)
    result = {
        "n_submitted": len(events),
        "n_valid": n_valid,
        "n_invalid": len(events) - n_valid,
        "n_missing_among_primary_participants": len(eligible.difference(events)),
        "reverse_scored_items": sorted(REVERSE_POST_ITEMS),
        "mean_trust_score_1_to_7": None,
        "sd_trust_score": None,
        "items": [],
    }
    if not n_valid:
        return result

    ratings = np.asarray(valid_responses)
    scored_ratings = ratings.copy()
    for item in REVERSE_POST_ITEMS:
        scored_ratings[:, item - 1] = 8 - ratings[:, item - 1]
    scores = scored_ratings.mean(axis=1)
    result["mean_trust_score_1_to_7"] = float(scores.mean())
    result["sd_trust_score"] = float(scores.std(ddof=1)) if n_valid > 1 else None
    result["items"] = [
        {"item": item, "mean_raw": float(ratings[:, item - 1].mean()),
         "mean_scored": float(scored_ratings[:, item - 1].mean())}
        for item in range(1, POST_ITEM_COUNT + 1)
    ]
    return result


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


def _by_scenario_with_holm(
    recs: list[dict[str, Any]],
    rng: np.random.Generator,
    outcome_key: str = "initial_correct",
    delta_concordance: str | None = None,
) -> dict[str, dict[str, Any]]:
    by_scen = {
        s: contrast(recs, s, rng, outcome_key=outcome_key, delta_concordance=delta_concordance)
        for s in SCENARIOS
    }
    raw_p = {s: by_scen[s]["sign_flip_p"] for s in SCENARIOS if by_scen[s]["sign_flip_p"] is not None}
    adjusted = holm(raw_p) if raw_p else {}
    for s in SCENARIOS:
        by_scen[s]["holm_p"] = adjusted.get(s)
    return by_scen


def analyze(
    records: list[dict[str, Any]],
    rng: np.random.Generator,
    block_ratings: dict[tuple[str, int, str], dict[str, Any]] | None = None,
    *,
    post_events: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scored_records = scored(records)
    resolved = [r for r in scored_records if r["round_outcome"] != "unresolved"]
    participants = sorted({r["participant"] for r in records})
    resolved_counts = Counter((r["participant"], r["condition"]) for r in resolved)
    completion_by_condition = {
        p: {cond: resolved_counts[p, cond] for cond in CONDITIONS}
        for p in participants
    }
    completion = {p: sum(counts.values()) for p, counts in completion_by_condition.items()}
    eligible = {
        p for p, counts in completion_by_condition.items()
        if all(count == EXPECTED_ROUNDS_PER_CONDITION for count in counts.values())
    }
    incomplete = [p for p in participants if p not in eligible]
    recs = [r for r in resolved if r["participant"] in eligible]
    submitted = [r for r in recs if r["round_outcome"] == "submitted"]

    outcome_counts = Counter((r["condition"], r["round_outcome"]) for r in scored_records)
    by_condition = {}
    for cond in CONDITIONS:
        n_submitted = outcome_counts[cond, "submitted"]
        n_timeouts = outcome_counts[cond, "timeout"]
        n_resolved = n_submitted + n_timeouts
        by_condition[cond] = {
            "n_submitted": n_submitted,
            "n_timeouts": n_timeouts,
            "n_unresolved": outcome_counts[cond, "unresolved"],
            "n_resolved": n_resolved,
            "timeout_rate_among_resolved": n_timeouts / n_resolved if n_resolved else None,
        }

    block_rating_completion = None
    block_ratings_by_condition = None
    if block_ratings is not None:
        rating_counts = Counter((p, cond) for p, _, cond in block_ratings)
        block_ratings_by_condition = {
            p: {cond: rating_counts[p, cond] for cond in CONDITIONS}
            for p in participants
        }
        block_rating_completion = {
            p: sum(counts.values()) for p, counts in block_ratings_by_condition.items()
        }

    # Timeouts count as incorrect in the paired accuracy analysis.
    pooled = contrast(recs, None, rng, outcome_key="initial_correct")
    by_scenario = _by_scenario_with_holm(recs, rng, outcome_key="initial_correct")

    # Scheme A stratification: C2 vs C1 on concordant vs conflicting Delta items
    by_concordance: dict[str, dict[str, Any]] = {}
    conc_raw_p: dict[str, float] = {}
    for conc in DELTA_CONCORDANCE_VALUES:
        conc_pooled = contrast(recs, None, rng, outcome_key="initial_correct", delta_concordance=conc)
        if conc_pooled["sign_flip_p"] is not None:
            conc_raw_p[conc] = conc_pooled["sign_flip_p"]
        by_concordance[conc] = {
            "pooled": conc_pooled,
            "by_scenario": _by_scenario_with_holm(recs, rng, outcome_key="initial_correct", delta_concordance=conc),
            "final_choice_pooled": contrast(recs, None, rng, outcome_key="final_correct", delta_concordance=conc),
        }
    conc_holm = holm(conc_raw_p) if conc_raw_p else {}
    for conc in DELTA_CONCORDANCE_VALUES:
        by_concordance[conc]["pooled"]["holm_p"] = conc_holm.get(conc)

    # Secondary choice outcome: final_correct (committed action at Submit)
    final_choice = {
        "pooled": contrast(recs, None, rng, outcome_key="final_correct"),
        "by_scenario": _by_scenario_with_holm(recs, rng, outcome_key="final_correct"),
        "timeout_sensitivity_pooled": contrast(recs, None, rng, exclude_timeout=True, outcome_key="final_correct"),
    }

    return {
        "primary_outcome": "initial_correct",
        "primary_scoring": "On-time submission whose first recorded choice matches the scripted key.",
        "primary_timing_outcome": "initial_decision_time_s",
        "expected_scored_rounds_per_participant": EXPECTED_SCORED_ROUNDS,
        "expected_scored_rounds_per_condition": EXPECTED_ROUNDS_PER_CONDITION,
        "expected_block_ratings_per_participant": EXPECTED_BLOCK_RATINGS,
        "n_records": len(resolved),
        "n_participants": len(participants),
        "n_timeouts": sum(r["timeout"] for r in resolved),
        "n_unresolved_scored_rounds": len(scored_records) - len(resolved),
        "completion": completion,
        "completion_by_condition": completion_by_condition,
        "round_outcomes_by_condition": by_condition,
        "incomplete_participants": incomplete,
        "all_complete_12_scored": bool(completion) and len(incomplete) == 0,
        "n_block_ratings": len(block_ratings) if block_ratings is not None else 0,
        "block_rating_completion": block_rating_completion,
        "block_ratings_by_condition": block_ratings_by_condition,
        "missing_blocks_by_condition_among_primary_participants": {
            cond: sum(max(0, BLOCK_RATINGS_PER_CONDITION - block_ratings_by_condition[p][cond])
                      for p in eligible)
            for cond in CONDITIONS
        } if block_ratings_by_condition is not None else None,
        "ui_lang_distribution": _ui_lang_distribution(scored_records, block_ratings),
        "pooled": pooled,
        "by_scenario": by_scenario,
        "by_concordance": by_concordance,
        "final_choice": final_choice,
        "choice_revision": choice_revision_summary(submitted, rng),
        "timeout_sensitivity_pooled": contrast(recs, None, rng, exclude_timeout=True, outcome_key="initial_correct"),
        "secondary": secondary(recs, rng, block_ratings=block_ratings),
        "post_questionnaire": (
            summarize_post_questionnaire(post_events, eligible) if post_events is not None else None
        ),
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
            if spec["condition"] == "C2":
                p_correct = 0.88 if spec["delta_concordance"] == "concordant" else 0.78
            else:
                p_correct = 0.52
            initial_choice = (
                correct
                if rng.random() < p_correct
                else str(rng.choice([a for a in ACTIONS if a != correct]))
            )
            init_t = float(rng.uniform(4.0, 22.0))
            if rng.random() < 0.18:
                final_choice = (
                    correct
                    if initial_choice != correct and rng.random() < 0.65
                    else str(rng.choice([a for a in ACTIONS if a != initial_choice]))
                )
                second_t = float(init_t + rng.uniform(1.5, 6.0))
                submit_t = float(second_t + rng.uniform(0.8, 3.0))
                history = [
                    {"action": initial_choice, "elapsed_s": round(init_t, 4)},
                    {"action": final_choice, "elapsed_s": round(second_t, 4)},
                ]
                changes = 1
            else:
                final_choice = initial_choice
                submit_t = float(init_t + rng.uniform(0.8, 3.0))
                history = [{"action": initial_choice, "elapsed_s": round(init_t, 4)}]
                changes = 0

            sess.advance({
                "participant": pid,
                "action": "choose",
                "round": spec["round"],
                "choice": final_choice,
                "final_choice": final_choice,
                "initial_choice": initial_choice,
                "first_choice": initial_choice,
                "initial_decision_time_s": round(init_t, 4),
                "submit_time_s": round(submit_t, 4),
                "choice_changes": changes,
                "choice_history": history,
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

    groups, block_ratings, post_events = load_study_log(log_path)
    records = build_records(groups, block_ratings=block_ratings)
    result = analyze(records, rng, block_ratings=block_ratings, post_events=post_events)
    assert result["all_complete_12_scored"] is True, result["incomplete_participants"]
    assert result["n_records"] == n_participants * EXPECTED_SCORED_ROUNDS
    assert result["n_block_ratings"] == n_participants * EXPECTED_BLOCK_RATINGS
    assert result["secondary"]["tlx_raw"]["C1_mean"] is not None
    assert result["secondary"]["trust"]["C2_mean"] is not None
    assert result["secondary"]["confidence"]["n_participants"] == n_participants
    assert result["post_questionnaire"]["n_valid"] == n_participants
    assert result["secondary"]["initial_decision_time_s"]["C2_mean"] is not None
    assert result["secondary"]["submit_time_s"]["C2_mean"] is not None
    assert result["secondary"]["initial_decision_time_s"]["C2_mean"] <= result["secondary"]["submit_time_s"]["C2_mean"]
    assert result["final_choice"]["pooled"]["n_participants"] == n_participants
    assert result["by_concordance"]["concordant"]["pooled"]["n_participants"] == n_participants
    assert result["by_concordance"]["conflicting"]["pooled"]["n_participants"] == n_participants
    assert result["choice_revision"]["n_trials_with_change"] > 0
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
    groups, block_ratings, post_events = load_study_log(args.input)
    records = build_records(groups, block_ratings=block_ratings)
    result = analyze(records, rng, block_ratings=block_ratings, post_events=post_events)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False)[:2400])


if __name__ == "__main__":
    main()
