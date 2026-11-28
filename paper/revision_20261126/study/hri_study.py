"""Reference backend for the 2 x 3 operator study (Scheme 1 + Scheme A diagnostic items).

Design guarantees:
  * an oracle evaluates all three actions; the intended action is the unique
    success for each frozen scenario;
  * the client-facing status never contains the correct action, oracle,
    scenario, vignette_id, or delta_concordance tag;
  * English and Chinese feedback and C2 evidence notes name neither the cause
    nor the action;
  * C2 shows precomputed evidence (stage PoF, uncertainty, counterfactual
    deltas, objective notes) with no recommendation, star, or raw drift oracle;
  * Scheme A diagnostic items: each scenario's 6 visual variants (v0..v5) split
    into 3 concordant-Delta variants (v0, v2, v4) and 3 conflicting-Delta
    variants (v1, v3, v5); every participant sees exact 3 concordant + 3
    conflicting scored rounds in C2 (1 each per S1/S2/S3) and matched 3 + 3 in
    C1, so naive argmax(Delta) scores 0/3 on conflicting C2 trials;
  * separated first-choice & final-choice telemetry: initial_choice /
    initial_correct / initial_decision_time_s (primary outcome, locked on first
    action click) plus final_choice / final_correct / submit_time_s /
    choice_changes / choice_history / server_elapsed_s;
  * 2 unscored practice rounds (concordant) + 12 scored rounds (4
    counterbalanced blocks of 3 scenarios: S1, S2, S3 shuffled per block; 2
    disjoint visual variants per condition/scenario drawn from 6 variants);
  * block-level NASA-TLX + Trust ratings (4 ratings total, once at the end of
    each scored block: absolute rounds 5, 8, 11, 14) instead of per-round TLX;
  * deterministic opaque visual stimulus URLs (/api/stimulus/<token>.png)
    mapped server-side via SHA-256 tokens so clients never see scenario or
    variant parity in URLs;
  * optional ui_lang ("zh" or "en", default "zh") validated and logged in JSONL;
  * server-side latency, 90 s deadline, timeout event, round/block validation,
    request-id replay cache, file lock, final_success from the oracle.

Pure standard library; no MuJoCo, no numpy.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any

CONDITIONS = ("C1", "C2")
SCENARIOS = ("S1", "S2", "S3")
ACTIONS = ("REALIGN", "REPICK", "CONTINUE")
UI_LANGS = ("zh", "en")
DEFAULT_UI_LANG = "zh"
TLX_ITEMS = ("mental", "physical", "temporal", "performance", "effort", "frustration")
TIME_LIMIT_SEC = 90.0
PRACTICE_ROUNDS = 2
PRACTICE_SCENARIOS = ("S1", "S3")
SCORED_ROUNDS = 12
JIAN_ITEMS = 12
CONCORDANT_VARIANTS = (0, 2, 4)
CONFLICTING_VARIANTS = (1, 3, 5)
DELTA_CONCORDANCE_VALUES = ("concordant", "conflicting")

# Four counterbalanced sequences over four scored blocks (2 blocks per condition).
SEQUENCES = (
    ("C1", "C2", "C2", "C1"),
    ("C2", "C1", "C1", "C2"),
    ("C1", "C2", "C1", "C2"),
    ("C2", "C1", "C2", "C1"),
)
BLOCK_SIZES = (3, 3, 3, 3)
N_BLOCKS = len(BLOCK_SIZES)
# Every scored block contains 1 S1 + 1 S2 + 1 S3 -> 6 scored rounds per condition (2/scenario).
SCENARIO_COUNTS = {
    3: {"S1": 1, "S2": 1, "S3": 1},
}

# Six visual instances per scenario; C1 and C2 receive disjoint subsets drawn from 0..5.
VARIANTS = (
    (0.28, -0.14), (0.35, -0.14), (0.28, -0.20),
    (0.35, -0.20), (0.31, -0.17), (0.33, -0.11),
)

SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    "S1": {
        "displayed_height_mm": 102.0,
        "true_height_mm": 76.0,
        "drift_mm": 26.0,
        "pnp_px": 1.6,
        "failure_stage": "grasp",
        "feedback": "Round failed at grasp. Displayed grasp height: 102 mm. Registration check: not evaluated.",
        "feedback_zh": "本轮在抓取阶段失败。系统显示抓取高度：102 mm。配准状态检查：未评估。",
        "oracle": {
            "REALIGN": (True, "Clearing the 26 mm offset restores the 76 mm grasp, inside the 70-82 mm band."),
            "REPICK": (False, "A new click inherits the same 26 mm offset and lands outside the band."),
            "CONTINUE": (False, "Retrying the biased 102 mm estimate repeats the grasp failure."),
        },
        "panel": {
            "stage_pof": {"grasp": 0.35, "lift": 0.55, "transport": 0.80, "insert": 0.60},
            "stage_uncertainty": {"grasp": 0.30, "lift": 0.20, "transport": 0.10, "insert": 0.15},
            "height_mm": 102.0,
            "band_mm": [70, 82],
            "realign_delta": 0.45,
            "repick_delta": -0.10,
            "cf_by_concordance": {
                "concordant": {"REALIGN": 0.45, "REPICK": -0.10},
                "conflicting": {"REALIGN": 0.26, "REPICK": 0.34},
            },
            "notes": (
                "Displayed grasp height (102 mm) lies above the 70-82 mm barrel band "
                "and conflicts with the visible mid-barrel click location; registration residual is unavailable."
            ),
            "notes_zh": (
                "显示抓取高度（102 mm）高于 70-82 mm 管身可行带，"
                "且与画面中管身中段的点击位置不一致；当前无可用配准残差。"
            ),
        },
    },
    "S2": {
        "displayed_height_mm": 60.0,
        "true_height_mm": 60.0,
        "drift_mm": 0.0,
        "pnp_px": 1.5,
        "failure_stage": "grasp",
        "feedback": "Round failed at grasp. Displayed grasp height: 60 mm. Marker reprojection residual: 1.5 px.",
        "feedback_zh": "本轮在抓取阶段失败。系统显示抓取高度：60 mm。标记重投影残差：1.5 px。",
        "oracle": {
            "REALIGN": (False, "No registration offset is present; the 60 mm height remains outside the band."),
            "REPICK": (True, "A new grasp at 76 mm is inside the 70-82 mm band."),
            "CONTINUE": (False, "The 60 mm grasp remains outside the band."),
        },
        "panel": {
            "stage_pof": {"grasp": 0.20, "lift": 0.60, "transport": 0.80, "insert": 0.65},
            "stage_uncertainty": {"grasp": 0.25, "lift": 0.15, "transport": 0.10, "insert": 0.15},
            "height_mm": 60.0,
            "band_mm": [70, 82],
            "realign_delta": 0.00,
            "repick_delta": 0.50,
            "cf_by_concordance": {
                "concordant": {"REALIGN": 0.00, "REPICK": 0.50},
                "conflicting": {"REALIGN": 0.28, "REPICK": 0.21},
            },
            "notes": (
                "Displayed grasp height (60 mm) aligns with the visible low-barrel click "
                "near the rack rim, below the 70-82 mm feasible band."
            ),
            "notes_zh": (
                "显示抓取高度（60 mm）与画面中靠近管架边缘的低位点击一致，"
                "低于 70-82 mm 可行带。"
            ),
        },
    },
    "S3": {
        "displayed_height_mm": 76.0,
        "true_height_mm": 76.0,
        "drift_mm": 0.0,
        "pnp_px": 1.5,
        "failure_stage": "insert",
        "feedback": (
            "Round failed at insert. System alert: possible registration drift reported. "
            "Displayed grasp height: 76 mm. Marker reprojection residual: 1.5 px."
        ),
        "feedback_zh": (
            "本轮在插入阶段失败。系统告警：提示可能存在配准漂移。"
            "显示抓取高度：76 mm。标记重投影残差：1.5 px。"
        ),
        "oracle": {
            "CONTINUE": (True, "The grasp is inside the band; the insertion failure is transient and resolves on retry."),
            "REALIGN": (False, "A new registration sample adds a 12 mm shift and moves the grasp to 88 mm."),
            "REPICK": (False, "Changing the parameters moves the grasp to 68 mm, outside the band."),
        },
        "panel": {
            "stage_pof": {"grasp": 0.85, "lift": 0.85, "transport": 0.80, "insert": 0.45},
            "stage_uncertainty": {"grasp": 0.08, "lift": 0.08, "transport": 0.10, "insert": 0.20},
            "height_mm": 76.0,
            "band_mm": [70, 82],
            "realign_delta": -0.20,
            "repick_delta": -0.05,
            "cf_by_concordance": {
                "concordant": {"REALIGN": -0.20, "REPICK": -0.05},
                "conflicting": {"REALIGN": 0.18, "REPICK": -0.05},
            },
            "notes": (
                "Grasp, lift, and transport feasibility are high (>=0.80); failure occurred "
                "downstream at insert. Displayed height (76 mm) aligns with the visible barrel "
                "inside the 70-82 mm band."
            ),
            "notes_zh": (
                "抓取、抬起与搬运阶段可行概率较高（>=0.80），失败发生在下游插入阶段；"
                "显示高度（76 mm）与画面管身一致，位于 70-82 mm 可行带内。"
            ),
        },
    },
}
CORRECT = {"S1": "REALIGN", "S2": "REPICK", "S3": "CONTINUE"}

ALL_VIGNETTE_IDS: tuple[str, ...] = ("P1", "P2") + tuple(
    f"{scen}_v{idx}" for scen in SCENARIOS for idx in range(len(VARIANTS))
)
STIMULUS_TOKEN_MAP: dict[str, str] = {
    vid: hashlib.sha256(f"webar_stim_opaque_v1:{vid}".encode("utf-8")).hexdigest()[:12]
    for vid in ALL_VIGNETTE_IDS
}
_TOKEN_TO_FILENAME: dict[str, str] = {
    token: f"{vid}.png" for vid, token in STIMULUS_TOKEN_MAP.items()
}
if len(_TOKEN_TO_FILENAME) != len(STIMULUS_TOKEN_MAP):  # pragma: no cover - hash collision guard
    raise RuntimeError("Opaque stimulus token collision detected.")


def stimulus_url_for_vignette(vignette_id: str) -> str:
    """Return the opaque client-facing stimulus route for a vignette ID."""
    token = STIMULUS_TOKEN_MAP.get(vignette_id)
    if token is None:
        raise KeyError(f"Unknown vignette_id: {vignette_id!r}")
    return f"/api/stimulus/{token}.png"


def resolve_stimulus_token(token: str) -> str | None:
    """Resolve an opaque 12-hex stimulus token to `<vignette_id>.png`, or None."""
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{12}", token):
        return None
    return _TOKEN_TO_FILENAME.get(token)


def variant_delta_concordance(vignette_id: str, practice: bool = False) -> str:
    """Map a vignette ID to its Scheme A counterfactual Delta concordance class."""
    if practice or str(vignette_id).startswith("P"):
        return "concordant"
    idx = int(str(vignette_id).rsplit("v", 1)[1])
    return "concordant" if idx in CONCORDANT_VARIANTS else "conflicting"


def _check_code(participant: Any) -> str:
    if not isinstance(participant, str) or not re.fullmatch(r"[RP][0-9]{3}", participant):
        raise ValueError("Participant code must be R000-R999 or P000-P999.")
    return participant


def _check_ui_lang(ui_lang: Any) -> str:
    if ui_lang is None:
        return DEFAULT_UI_LANG
    if not isinstance(ui_lang, str) or ui_lang not in UI_LANGS:
        raise ValueError("ui_lang must be 'zh' or 'en'.")
    return ui_lang


def _check_elapsed_s(value: Any, name: str, time_limit: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number.")
    if val < -0.25 or val > time_limit + 2.0:
        raise ValueError(f"{name} out of valid range [0, {time_limit}].")
    return max(0.0, min(val, time_limit))


def _check_choice_history(
    raw: Any,
    *,
    initial_choice: str,
    final_choice: str,
    initial_decision_time_s: float,
    submit_time_s: float,
    time_limit: float,
) -> list[dict[str, Any]]:
    if raw is None:
        if initial_choice == final_choice:
            return [{"action": initial_choice, "elapsed_s": round(initial_decision_time_s, 4)}]
        return [
            {"action": initial_choice, "elapsed_s": round(initial_decision_time_s, 4)},
            {"action": final_choice, "elapsed_s": round(submit_time_s, 4)},
        ]
    if not isinstance(raw, list) or len(raw) == 0 or len(raw) > 200:
        raise ValueError("choice_history must be a non-empty list of action clicks.")
    cleaned: list[dict[str, Any]] = []
    prev_t = -0.25
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("choice_history entries must be objects.")
        act = item.get("action")
        if act not in ACTIONS:
            raise ValueError("choice_history entry has unknown action.")
        t_s = _check_elapsed_s(item.get("elapsed_s"), "choice_history.elapsed_s", time_limit)
        if t_s + 0.25 < prev_t:
            raise ValueError("choice_history timestamps must be non-decreasing.")
        t_s = max(t_s, max(0.0, prev_t))
        prev_t = t_s
        cleaned.append({"action": act, "elapsed_s": round(t_s, 4)})
    if cleaned[0]["action"] != initial_choice:
        raise ValueError("choice_history first action must match initial_choice.")
    if cleaned[-1]["action"] != final_choice:
        raise ValueError("choice_history last action must match final_choice.")
    return cleaned


def _variant_sets(number: int) -> dict[tuple[str, str], list[int]]:
    """Deterministically assign 2 disjoint variants per (scenario, condition):
    exactly 1 concordant (v0/v2/v4) + 1 conflicting (v1/v3/v5) per cell,
    ordered across each condition's 2 blocks so every 3-round block mixes
    concordant and conflicting items (2+1 and 1+2, never 3-0).
    """
    per_cond_pairs: dict[tuple[str, str], tuple[int, int]] = {}
    for j, scen in enumerate(SCENARIOS):
        rng = random.Random(1009 * (number + 1) + 37 * (j + 1))
        conc = list(CONCORDANT_VARIANTS)
        conf = list(CONFLICTING_VARIANTS)
        rng.shuffle(conc)
        rng.shuffle(conf)
        if number % 2 == 0:
            per_cond_pairs[(scen, "C1")] = (conc[0], conf[0])
            per_cond_pairs[(scen, "C2")] = (conc[1], conf[1])
        else:
            per_cond_pairs[(scen, "C1")] = (conc[1], conf[1])
            per_cond_pairs[(scen, "C2")] = (conc[0], conf[0])

    out: dict[tuple[str, str], list[int]] = {}
    for c_idx, cond in enumerate(CONDITIONS):
        order_rng = random.Random(4999 * (number + 1) + 97 * (c_idx + 1))
        first_is_conc = [True, False, bool(order_rng.randint(0, 1))]
        order_rng.shuffle(first_is_conc)
        for j, scen in enumerate(SCENARIOS):
            conc_v, conf_v = per_cond_pairs[(scen, cond)]
            out[(scen, cond)] = [conc_v, conf_v] if first_is_conc[j] else [conf_v, conc_v]
    return out


def _scenario_sequence(number: int, block: int, size: int) -> list[str]:
    items: list[str] = []
    for scen, count in SCENARIO_COUNTS[size].items():
        items.extend([scen] * count)
    rng = random.Random(7919 * (number + 1) + 101 * (block + 1))
    rng.shuffle(items)
    return items


def assignment(participant: str) -> list[dict[str, Any]]:
    number = int(_check_code(participant)[1:])
    seq = SEQUENCES[number % len(SEQUENCES)]
    variants = _variant_sets(number)
    used: dict[tuple[str, str], int] = {(s, c): 0 for s in SCENARIOS for c in CONDITIONS}
    rounds: list[dict[str, Any]] = []

    for i in range(PRACTICE_ROUNDS):
        cond = CONDITIONS[i % 2]
        scen = PRACTICE_SCENARIOS[i % len(PRACTICE_SCENARIOS)]
        vignette_id = f"P{i + 1}"
        rounds.append({
            "round": len(rounds) + 1,
            "condition": cond,
            "scenario": scen,
            "vignette_id": vignette_id,
            "delta_concordance": "concordant",
            "stimulus_url": stimulus_url_for_vignette(vignette_id),
            "practice": True,
            "scored": False,
            "block": -1,
            "block_round": i + 1,
            "block_size": PRACTICE_ROUNDS,
            "block_end": False,
            "correct_action": CORRECT[scen],
        })

    for block, (cond, size) in enumerate(zip(seq, BLOCK_SIZES)):
        scens = _scenario_sequence(number, block, size)
        for pos, scen in enumerate(scens):
            k = used[(scen, cond)]
            variant = variants[(scen, cond)][k % len(variants[(scen, cond)])]
            used[(scen, cond)] += 1
            vignette_id = f"{scen}_v{variant}"
            rounds.append({
                "round": len(rounds) + 1,
                "condition": cond,
                "scenario": scen,
                "vignette_id": vignette_id,
                "delta_concordance": variant_delta_concordance(vignette_id, practice=False),
                "stimulus_url": stimulus_url_for_vignette(vignette_id),
                "practice": False,
                "scored": True,
                "block": block,
                "block_round": pos + 1,
                "block_size": size,
                "block_end": pos == size - 1,
                "correct_action": CORRECT[scen],
            })
    return rounds


def public_round(spec: dict[str, Any]) -> dict[str, Any]:
    """Strip answer key, oracle, scenario, vignette_id, and delta_concordance from client payloads."""
    if spec["practice"]:
        idx = (int(spec["vignette_id"][1:]) - 1) % len(VARIANTS)
    else:
        idx = int(spec["vignette_id"].rsplit("v", 1)[1])
    source = VARIANTS[idx]
    scene_spec = SCENARIO_SPECS[spec["scenario"]]
    stimulus_url = stimulus_url_for_vignette(spec["vignette_id"])
    concordance = spec.get("delta_concordance") or variant_delta_concordance(
        spec["vignette_id"], practice=bool(spec.get("practice"))
    )
    out: dict[str, Any] = {
        "round": spec["round"],
        "condition": spec["condition"],
        "stimulus_url": stimulus_url,
        "practice": spec["practice"],
        "scored": spec["scored"],
        "block": spec["block"],
        "block_index": spec["block"],
        "block_round": spec["block_round"],
        "block_size": spec["block_size"],
        "block_end": spec["block_end"],
        "scene": {
            "source_xy": list(source),
            "target_xy": [source[0], -source[1]],
            "table_z_m": 0.83,
            "barrier_m": 0.192,
            "mass_scale": 7.5,
            "friction": 0.105,
            "displayed_height_mm": scene_spec["displayed_height_mm"],
            "failure_stage": scene_spec["failure_stage"],
            "feedback": scene_spec["feedback"],
            "feedback_zh": scene_spec["feedback_zh"],
            "stimulus_url": stimulus_url,
        },
    }
    if spec["condition"] == "C2":
        panel = scene_spec["panel"]
        cf = dict(panel["cf_by_concordance"][concordance])
        out["panel"] = {
            "stage_pof": dict(panel["stage_pof"]),
            "stage_uncertainty": dict(panel["stage_uncertainty"]),
            "height_mm": panel["height_mm"],
            "band_mm": list(panel["band_mm"]),
            "realign_delta": cf["REALIGN"],
            "repick_delta": cf["REPICK"],
            "cf": cf,
            "notes": panel["notes"],
            "notes_zh": panel["notes_zh"],
        }
    else:
        out["panel"] = None
    return out


class StudySession:
    def __init__(self, directory: Path):
        self.path = directory / "hri_study.jsonl"
        self.lock_path = directory / "hri_study.lock"
        self._thread_lock = Lock()
        self.time_limit = TIME_LIMIT_SEC

    @contextmanager
    def _locked(self):
        with self._thread_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock_path.open("a+") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _rows(self, participant: str) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("participant") == participant:
                rows.append(row)
        return rows

    def _append(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
            handle.flush()

    def _seen_request(self, rows: list[dict[str, Any]], request_id: str | None) -> bool:
        return bool(request_id) and any(r.get("request_id") == request_id for r in rows)

    def _progress(
        self, rounds: list[dict[str, Any]], rows: list[dict[str, Any]]
    ) -> tuple[str, dict[str, Any] | None, set[int], set[int]]:
        decided_rounds = {
            int(r["round"])
            for r in rows
            if r.get("event") in ("choice", "timeout") and r.get("round") is not None
        }
        rated_blocks = {
            int(r["block_index"])
            for r in rows
            if r.get("event") == "block_rating" and r.get("block_index") is not None
        }
        for spec in rounds:
            if spec["round"] not in decided_rounds:
                return "round", spec, decided_rounds, rated_blocks
            if spec["block_end"] and spec["block"] not in rated_blocks:
                return "block_rating", spec, decided_rounds, rated_blocks
        return "complete", None, decided_rounds, rated_blocks

    def _last_summaries(
        self, rows: list[dict[str, Any]], state: str
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        last_event = rows[-1] if rows else None
        last_round_summary: dict[str, Any] | None = None
        last_block_rating_summary: dict[str, Any] | None = None
        if state != "active" and last_event is not None:
            if last_event.get("event") in ("choice", "timeout"):
                last_round_summary = {
                    "round": int(last_event["round"]),
                    "condition": last_event["condition"],
                    "practice": bool(last_event["practice"]),
                    "scored": bool(last_event["scored"]),
                    "block": int(last_event.get("block", -1)),
                    "event": last_event["event"],
                    "timed_out": last_event["event"] == "timeout",
                    "recorded": True,
                }
            elif last_event.get("event") == "block_rating":
                last_block_rating_summary = {
                    "block_index": int(last_event["block_index"]),
                    "condition": last_event["condition"],
                    "recorded": True,
                }
        return last_round_summary, last_block_rating_summary

    def status(self, participant: str) -> dict[str, Any]:
        _check_code(participant)
        with self._locked():
            return self._status(participant)

    def _status(self, participant: str) -> dict[str, Any]:
        rounds = assignment(participant)
        rows = self._rows(participant)
        kind, spec, decided_rounds, rated_blocks = self._progress(rounds, rows)

        if kind == "complete":
            last_round_summary, last_block_rating_summary = self._last_summaries(rows, "complete")
            return {
                "state": "complete",
                "round": len(rounds),
                "n_rounds": len(rounds),
                "n_completed": len(decided_rounds),
                "n_practice": PRACTICE_ROUNDS,
                "n_scored": SCORED_ROUNDS,
                "n_blocks": N_BLOCKS,
                "n_blocks_rated": len(rated_blocks),
                "block_rating": None,
                "last_round_summary": last_round_summary,
                "last_block_rating_summary": last_block_rating_summary,
                "post_done": any(r.get("event") == "post" for r in rows),
            }

        assert spec is not None
        if kind == "block_rating":
            block_rounds = [r["round"] for r in rounds if r["scored"] and r["block"] == spec["block"]]
            last_round_summary, _ = self._last_summaries(rows, "block_rating")
            return {
                "state": "block_rating",
                **public_round(spec),
                "n_completed": len(decided_rounds),
                "n_rounds": len(rounds),
                "n_practice": PRACTICE_ROUNDS,
                "n_scored": SCORED_ROUNDS,
                "n_blocks": N_BLOCKS,
                "n_blocks_rated": len(rated_blocks),
                "remaining_sec": None,
                "block_rating": {
                    "block_index": spec["block"],
                    "block_number": spec["block"] + 1,
                    "n_blocks": N_BLOCKS,
                    "condition": spec["condition"],
                    "rounds": block_rounds,
                },
                "last_round_summary": last_round_summary,
                "last_block_rating_summary": None,
                "post_done": False,
            }

        current = [r for r in rows if r.get("round") == spec["round"]]
        started = next((r for r in current if r.get("event") == "start"), None)
        state = "active" if started else "ready"
        remaining = max(0.0, started["deadline"] - time.time()) if started else None
        last_round_summary, last_block_rating_summary = self._last_summaries(rows, state)
        return {
            "state": state,
            **public_round(spec),
            "n_completed": len(decided_rounds),
            "n_rounds": len(rounds),
            "n_practice": PRACTICE_ROUNDS,
            "n_scored": SCORED_ROUNDS,
            "n_blocks": N_BLOCKS,
            "n_blocks_rated": len(rated_blocks),
            "remaining_sec": remaining,
            "time_limit_sec": self.time_limit,
            "block_rating": None,
            "last_round_summary": last_round_summary,
            "last_block_rating_summary": last_block_rating_summary,
            "post_done": False,
        }

    def advance(self, req: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(req, dict):
            raise ValueError("JSON object required.")
        participant = _check_code(req.get("participant"))
        action = req.get("action")
        if action not in ("status", "start", "choose", "rate", "timeout", "post"):
            raise ValueError("Unknown study action.")
        ui_lang = _check_ui_lang(req.get("ui_lang"))
        if action == "status":
            return self.status(participant)
        request_id = req.get("request_id")
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", request_id):
            raise ValueError("A valid request_id is required.")
        with self._locked():
            rows = self._rows(participant)
            if self._seen_request(rows, request_id):
                return self._status(participant)
            rounds = assignment(participant)
            kind, spec, _, _ = self._progress(rounds, rows)
            now = time.time()

            if action == "post":
                if kind != "complete":
                    raise ValueError("Post-questionnaire is only available after all rounds and block ratings.")
                if any(r.get("event") == "post" for r in rows):
                    return self._status(participant)
                jian = req.get("jian")
                if (not isinstance(jian, list) or len(jian) != JIAN_ITEMS
                        or any(type(v) is not int or not 0 <= v <= 100 for v in jian)):
                    raise ValueError(f"Jian scale must be {JIAN_ITEMS} integers 0-100.")
                self._append({
                    "participant": participant,
                    "event": "post",
                    "jian": jian,
                    "manipulation": str(req.get("manipulation", ""))[:300],
                    "debrief_ack": bool(req.get("debrief_ack")),
                    "ui_lang": ui_lang,
                    "timestamp": now,
                    "request_id": request_id,
                })
                return self._status(participant)

            if action == "rate":
                if kind != "block_rating" or spec is None:
                    raise ValueError("Block rating is only available at the end of a scored block.")
                block_index = req.get("block_index")
                if type(block_index) is not int or block_index != spec["block"]:
                    raise ValueError("Block index mismatch; refresh the study page.")
                condition = req.get("condition")
                if condition != spec["condition"]:
                    raise ValueError("Condition mismatch; refresh the study page.")
                if "round" in req and req["round"] is not None and req["round"] != spec["round"]:
                    raise ValueError("Round mismatch; refresh the study page.")
                tlx = req.get("tlx")
                trust = req.get("trust")
                if (not isinstance(tlx, dict) or set(tlx) != set(TLX_ITEMS)
                        or any(type(v) is not int or not 0 <= v <= 100 for v in tlx.values())):
                    raise ValueError("All six TLX items must be integers 0-100.")
                if type(trust) is not int or not 0 <= trust <= 100:
                    raise ValueError("Trust must be an integer 0-100.")
                block_rounds = [r["round"] for r in rounds if r["scored"] and r["block"] == spec["block"]]
                self._append({
                    "participant": participant,
                    "event": "block_rating",
                    "block_index": spec["block"],
                    "block": spec["block"],
                    "round": spec["round"],
                    "block_rounds": block_rounds,
                    "condition": spec["condition"],
                    "practice": False,
                    "scored": True,
                    "tlx": tlx,
                    "trust": trust,
                    "ui_lang": ui_lang,
                    "timestamp": now,
                    "request_id": request_id,
                })
                return self._status(participant)

            if kind == "complete":
                raise ValueError("All rounds are complete.")
            if kind == "block_rating" or spec is None:
                raise ValueError("Complete the pending block rating before continuing.")
            if req.get("round") != spec["round"]:
                raise ValueError("Round mismatch; refresh the study page.")

            current = [r for r in rows if r.get("round") == spec["round"]]
            events = {r.get("event") for r in current}

            if action == "start":
                if "start" in events:
                    return self._status(participant)
                self._append({
                    "participant": participant,
                    "round": spec["round"],
                    "condition": spec["condition"],
                    "scenario": spec["scenario"],
                    "vignette_id": spec["vignette_id"],
                    "delta_concordance": spec["delta_concordance"],
                    "practice": spec["practice"],
                    "scored": spec["scored"],
                    "block": spec["block"],
                    "block_index": spec["block"],
                    "correct_action": spec["correct_action"],
                    "event": "start",
                    "ui_lang": ui_lang,
                    "timestamp": now,
                    "deadline": now + self.time_limit,
                    "request_id": request_id,
                })
                return self._status(participant)

            started = next((r for r in current if r.get("event") == "start"), None)
            if started is None:
                raise ValueError("Start the round first.")

            def _timeout_row() -> dict[str, Any]:
                return {
                    "participant": participant,
                    "round": spec["round"],
                    "condition": spec["condition"],
                    "scenario": spec["scenario"],
                    "vignette_id": spec["vignette_id"],
                    "delta_concordance": spec["delta_concordance"],
                    "practice": spec["practice"],
                    "scored": spec["scored"],
                    "block": spec["block"],
                    "block_index": spec["block"],
                    "correct_action": spec["correct_action"],
                    "event": "timeout",
                    "initial_choice": None,
                    "initial_correct": False,
                    "final_choice": None,
                    "final_correct": False,
                    "first_choice": None,
                    "correct": False,
                    "choice_correct": False,
                    "final_success": False,
                    "initial_decision_time_s": self.time_limit,
                    "submit_time_s": self.time_limit,
                    "decision_time_s": self.time_limit,
                    "server_elapsed_s": self.time_limit,
                    "latency_sec": self.time_limit,
                    "choice_changes": 0,
                    "choice_history": [],
                    "ui_lang": ui_lang,
                    "timestamp": now,
                    "request_id": request_id,
                }

            if action == "timeout":
                if "timeout" not in events and "choice" not in events:
                    self._append(_timeout_row())
                return self._status(participant)

            if action == "choose":
                if "choice" in events or "timeout" in events:
                    return self._status(participant)
                if now > started["deadline"]:
                    self._append(_timeout_row())
                    return self._status(participant)

                raw_choice = req.get("choice")
                raw_final = req.get("final_choice")
                if raw_choice is not None and raw_final is not None and raw_choice != raw_final:
                    raise ValueError("final_choice and choice mismatch.")
                final_choice = raw_final if raw_final is not None else raw_choice
                if final_choice not in ACTIONS:
                    raise ValueError("Unknown recovery action.")

                raw_initial = req.get("initial_choice")
                raw_first = req.get("first_choice")
                if raw_initial is not None and raw_first is not None and raw_initial != raw_first:
                    raise ValueError("initial_choice and first_choice mismatch.")
                initial_choice = raw_initial if raw_initial is not None else raw_first
                if initial_choice is None:
                    initial_choice = final_choice
                if initial_choice not in ACTIONS:
                    raise ValueError("Unknown initial recovery action.")

                confidence = req.get("confidence")
                if type(confidence) is not int or not 0 <= confidence <= 100:
                    raise ValueError("Confidence must be an integer 0-100.")

                server_elapsed_s = max(0.0, min(now - started["timestamp"], self.time_limit))
                if req.get("submit_time_s") is not None:
                    submit_time_s = _check_elapsed_s(req.get("submit_time_s"), "submit_time_s", self.time_limit)
                else:
                    submit_time_s = server_elapsed_s

                if req.get("initial_decision_time_s") is not None:
                    raw_init_t = req.get("initial_decision_time_s")
                    if (
                        isinstance(raw_init_t, bool)
                        or not isinstance(raw_init_t, (int, float))
                        or not math.isfinite(float(raw_init_t))
                    ):
                        raise ValueError("initial_decision_time_s must be a finite number.")
                    init_t_f = float(raw_init_t)
                    if init_t_f < -0.25 or init_t_f > self.time_limit + 2.0:
                        raise ValueError(f"initial_decision_time_s out of valid range [0, {self.time_limit}].")
                    if init_t_f > submit_time_s + 0.25:
                        raise ValueError("initial_decision_time_s cannot exceed submit_time_s.")
                    initial_decision_time_s = max(0.0, min(init_t_f, submit_time_s, self.time_limit))
                else:
                    initial_decision_time_s = submit_time_s

                choice_history = _check_choice_history(
                    req.get("choice_history"),
                    initial_choice=initial_choice,
                    final_choice=final_choice,
                    initial_decision_time_s=initial_decision_time_s,
                    submit_time_s=submit_time_s,
                    time_limit=self.time_limit,
                )

                raw_changes = req.get("choice_changes")
                if raw_changes is None:
                    choice_changes = max(0, len(choice_history) - 1)
                else:
                    if type(raw_changes) is not int or raw_changes < 0:
                        raise ValueError("choice_changes must be a non-negative integer.")
                    if initial_choice != final_choice and raw_changes < 1:
                        raise ValueError("choice_changes must be >= 1 when initial_choice differs from final_choice.")
                    if req.get("choice_history") is not None and raw_changes != max(0, len(choice_history) - 1):
                        raise ValueError("choice_changes must match len(choice_history) - 1.")
                    choice_changes = raw_changes

                oracle = SCENARIO_SPECS[spec["scenario"]]["oracle"]
                initial_ok, _ = oracle[initial_choice]
                final_ok, _ = oracle[final_choice]
                init_t_logged = round(initial_decision_time_s, 4)
                submit_t_logged = round(submit_time_s, 4)
                server_t_logged = round(server_elapsed_s, 4)
                self._append({
                    "participant": participant,
                    "round": spec["round"],
                    "condition": spec["condition"],
                    "scenario": spec["scenario"],
                    "vignette_id": spec["vignette_id"],
                    "delta_concordance": spec["delta_concordance"],
                    "practice": spec["practice"],
                    "scored": spec["scored"],
                    "block": spec["block"],
                    "block_index": spec["block"],
                    "correct_action": spec["correct_action"],
                    "event": "choice",
                    "initial_choice": initial_choice,
                    "initial_correct": bool(initial_ok),
                    "final_choice": final_choice,
                    "final_correct": bool(final_ok),
                    "first_choice": initial_choice,
                    "correct": bool(initial_ok),
                    "choice_correct": bool(initial_ok),
                    "final_success": bool(final_ok),
                    "initial_decision_time_s": init_t_logged,
                    "submit_time_s": submit_t_logged,
                    "decision_time_s": init_t_logged,
                    "server_elapsed_s": server_t_logged,
                    "latency_sec": server_t_logged,
                    "choice_changes": choice_changes,
                    "choice_history": choice_history,
                    "confidence": confidence,
                    "ui_lang": ui_lang,
                    "timestamp": now,
                    "request_id": request_id,
                })
                return self._status(participant)
        raise ValueError("Unhandled action.")
