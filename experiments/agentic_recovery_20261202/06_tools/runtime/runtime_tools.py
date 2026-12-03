#!/usr/bin/env python3
"""Typed agent-control tools plus a single-candidate AutoBio MuJoCo rollout.

This module is a local, read-only extension for the WebAR BBO agent. It does not
modify the repository. All state, logs, and traces live under
/tmp/webar_full_tools/runtime/ by default.

Tools
-----
run_rollout(params, ...)      Execute one 7D candidate, one seed. Live execution
                              spawns rollout_worker.py under the repository's
                              third_party/.venv_autobio interpreter (MuJoCo 3.3.0).
                              A clearly labeled mock/replay fallback is available
                              with source="mock_replay".
set_stage_bounds(bounds)      Statefully narrow the effective per-parameter bounds,
                              validated against webar_bbo.protocol.PARAM_BOUNDS.
set_trust(stage, value)       Statefully set stage trust in [0.1, 1.0].
ask_human(question)           Scripted human simulator. SIMULATED, not a human study.
stop(reason)                  Set the loop-termination flag and write stopped.json.

Live reset semantics
--------------------
AutoBioMuJoCoEvaluator.__init__ compiles the scene once. Every evaluate() call
calls self._expert.reset(seed=self.env_seed) before execute_7d(), so each rollout
is an independent replay of the same seeded scene. This module performs exactly
one evaluate() per run_rollout call.

Run the smoke test with:
    /tmp/webar_full_tools/runtime/.venv/bin/python \
        /tmp/webar_full_tools/runtime/runtime_tools.py --smoke --source local
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


# ---------------------------------------------------------------------------
# Repository / protocol binding (loaded directly; package __init__ pulls in NumPy)
# ---------------------------------------------------------------------------

RUNTIME_DIR = Path(__file__).resolve().parent
JOBS_DIR = RUNTIME_DIR / "jobs"
DEFAULT_EVENT_LOG = RUNTIME_DIR / "runtime_events.jsonl"
DEFAULT_HUMAN_LOG = RUNTIME_DIR / "human_simulations.jsonl"
DEFAULT_TRACE_PATH = RUNTIME_DIR / "run_rollout_trace.json"
DEFAULT_STOP_PATH = RUNTIME_DIR / "stopped.json"

STAGE_NAMES: tuple[str, ...] = ("grasp", "lift", "transport", "insert")


def _detect_repo_root() -> Path:
    candidates = [
        os.environ.get("WEBAR_REPO"),
        "/home/yimo/Proj/My/VR-webAR",
        str(Path.home() / "Proj" / "VR-webAR"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if (path / "src" / "webar_bbo" / "protocol.py").is_file():
            return path.resolve()
    raise RuntimeError(
        "Could not locate the WebAR repository. Set WEBAR_REPO to a checkout containing "
        "src/webar_bbo/protocol.py."
    )


REPO_ROOT = _detect_repo_root()
_PROTOCOL_PATH = REPO_ROOT / "src" / "webar_bbo" / "protocol.py"
_spec = importlib.util.spec_from_file_location("webar_runtime_protocol", _PROTOCOL_PATH)
if _spec is None or _spec.loader is None:  # pragma: no cover - defensive
    raise RuntimeError(f"Could not load protocol module from {_PROTOCOL_PATH}")
_protocol = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_protocol)

PARAM_NAMES: tuple[str, ...] = tuple(str(n) for n in _protocol.PARAM_NAMES)
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    str(name): (float(pair[0]), float(pair[1]))
    for name, pair in _protocol.PARAM_BOUNDS.items()
}
if set(PARAM_NAMES) != set(PARAM_BOUNDS):  # pragma: no cover - defensive
    raise RuntimeError("PARAM_NAMES and PARAM_BOUNDS disagree in protocol.py")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


class RuntimeToolError(RuntimeError):
    """Base class for runtime tool state errors."""


class RuntimeStoppedError(RuntimeToolError):
    """Raised when a tool is asked to advance a loop that was explicitly stopped."""


class EffectiveBoundsError(RuntimeToolError):
    """Raised when a candidate violates the stateful effective stage bounds."""


# ---------------------------------------------------------------------------
# Pydantic inputs
# ---------------------------------------------------------------------------

def _validate_numeric(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number, not a bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return number


class CandidateParams(BaseModel):
    """One 7D AutoBio skill candidate, validated against PARAM_BOUNDS."""

    model_config = ConfigDict(extra="forbid")

    grasp_height: float
    approach_offset: float
    grip_width: float
    lift_speed: float
    pre_place_height: float
    insert_speed: float
    release_height: float

    @field_validator(*PARAM_NAMES, mode="before")
    @classmethod
    def _numeric(cls, value: Any, info: Any) -> float:
        return _validate_numeric(value, str(info.field_name))

    @model_validator(mode="after")
    def _within_global_bounds(self) -> "CandidateParams":
        for name in PARAM_NAMES:
            value = float(getattr(self, name))
            lo, hi = PARAM_BOUNDS[name]
            if value < lo - 1e-12 or value > hi + 1e-12:
                raise ValueError(
                    f"{name}={value} is outside PARAM_BOUNDS [{lo}, {hi}]"
                )
        return self

    def to_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in PARAM_NAMES}


class StageBoundsInput(BaseModel):
    """Input for set_stage_bounds. Partial updates are the default."""

    model_config = ConfigDict(extra="forbid")

    bounds: dict[str, tuple[float, float]]
    replace: bool = False

    @field_validator("bounds", mode="before")
    @classmethod
    def _parse_bounds(cls, value: Any) -> dict[str, tuple[float, float]]:
        if not isinstance(value, dict) or not value:
            raise ValueError("bounds must be a non-empty object of {param: [lo, hi]}")
        unknown = sorted(set(value) - set(PARAM_BOUNDS))
        if unknown:
            raise ValueError(
                f"unknown parameter(s) {unknown}; expected subset of {list(PARAM_NAMES)}"
            )
        parsed: dict[str, tuple[float, float]] = {}
        for name, pair in value.items():
            if isinstance(pair, (str, bytes)) or not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"{name} must be a two-element [lo, hi] pair")
            lo = _validate_numeric(pair[0], f"{name}.lo")
            hi = _validate_numeric(pair[1], f"{name}.hi")
            if not lo < hi:
                raise ValueError(f"{name}: lower bound {lo} must be strictly below upper bound {hi}")
            g_lo, g_hi = PARAM_BOUNDS[name]
            if lo < g_lo - 1e-12 or hi > g_hi + 1e-12:
                raise ValueError(
                    f"{name} bounds [{lo}, {hi}] must lie inside PARAM_BOUNDS [{g_lo}, {g_hi}]"
                )
            parsed[name] = (lo, hi)
        return parsed


class TrustInput(BaseModel):
    """Input for set_trust."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["grasp", "lift", "transport", "insert"]
    value: float = Field(ge=0.1, le=1.0)

    @field_validator("value", mode="before")
    @classmethod
    def _numeric(cls, value: Any) -> float:
        return _validate_numeric(value, "value")


class HumanQuestionInput(BaseModel):
    """Input for ask_human. The response is simulated, never a real human."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    context: dict[str, Any] = Field(default_factory=dict)

    @field_validator("question")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class RolloutInput(BaseModel):
    """Input for run_rollout."""

    model_config = ConfigDict(extra="forbid")

    params: CandidateParams
    seed: int = 0
    variant: Literal["nominal", "cluttered_wet"] = "nominal"
    source: Literal["auto", "local", "webar4070", "mock_replay"] = "auto"
    timeout_s: float = Field(default=600.0, gt=0.0, le=3600.0)
    collect_telemetry: bool = False
    enforce_stage_bounds: bool = True

    @field_validator("seed", mode="before")
    @classmethod
    def _seed(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("seed must be an integer, not a bool")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"seed must be an integer, got {value!r}") from exc
        if number < 0:
            raise ValueError("seed must be non-negative")
        return number

    @field_validator("timeout_s", mode="before")
    @classmethod
    def _timeout(cls, value: Any) -> float:
        return _validate_numeric(value, "timeout_s")


class StopInput(BaseModel):
    """Input for stop."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1, max_length=2000)

    @field_validator("reason")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be blank")
        return value


# ---------------------------------------------------------------------------
# Pydantic outputs
# ---------------------------------------------------------------------------


class BoundsResult(BaseModel):
    ok: Literal[True] = True
    updated: dict[str, list[float]]
    effective_bounds: dict[str, list[float]]
    replaced: bool
    timestamp_utc: str


class TrustResult(BaseModel):
    ok: Literal[True] = True
    stage: str
    previous_value: float
    value: float
    trust: dict[str, float]
    timestamp_utc: str


class HumanAnswer(BaseModel):
    ok: Literal[True] = True
    simulated: Literal[True] = True
    human_study: Literal[False] = False
    question: str
    answer: str
    policy_rule: str
    confidence: float
    recorded_to: str
    timestamp_utc: str
    disclaimer: str


class StopResult(BaseModel):
    ok: Literal[True] = True
    stopped: bool
    reason: str
    timestamp_utc: str
    event_count: int
    effective_bounds: dict[str, list[float]]
    trust: dict[str, float]
    stopped_path: str
    note: str


class RolloutResult(BaseModel):
    ok: bool
    source: Literal["live_mujoco", "mock_replay", "replay_live_trace"]
    requested_source: str
    simulated: bool
    live: bool
    replayed: bool = False
    params: dict[str, float]
    seed: int
    variant: str
    success: bool
    failed_stage: str | None
    dropped: bool
    collided: bool
    max_tilt_rad: float
    pos_error_m: float
    exec_time_sec: float
    stage_margins: dict[str, float]
    objective_score: float
    sim_ms: float
    executed_stages: list[str]
    runtime_error: str | None
    wall_ms: float
    target: str
    command: str
    trace_path: str
    notes: list[str]
    timestamp_utc: str
    effective_bounds: dict[str, list[float]]


class RuntimeSnapshot(BaseModel):
    stopped: bool
    stop_reason: str | None
    effective_bounds: dict[str, list[float]]
    trust: dict[str, float]
    event_count: int
    trace_path: str


# ---------------------------------------------------------------------------
# Scripted human simulator (explicitly NOT a human study)
# ---------------------------------------------------------------------------

_HUMAN_POLICY_VERSION = "scripted_human_sim_v1"
_HUMAN_DISCLAIMER = (
    "SIMULATED RESPONSE from a deterministic scripted policy. This is not a human "
    "participant, not HRI data, and must not be reported as a human study."
)
_HUMAN_RULES: tuple[tuple[tuple[str, ...], str, str, float], ...] = (
    (
        ("grip", "tight", "slip", "width"),
        "grip_tightness",
        "Use a tighter grip near 0.015-0.018 m; the 50 mL tube can be slick and cap contact is unreliable.",
        0.82,
    ),
    (
        ("speed", "fast", "slow", "velocity", "yank"),
        "speed_caution",
        "Slow down: keep lift_speed at or below 0.15 m/s and insert_speed at or below 0.12 m/s.",
        0.77,
    ),
    (
        ("height", "clearance", "barrier", "rack", "partition"),
        "clearance_margin",
        "Keep pre_place_height at least 15-30 mm above the barrier/rack top before translating across.",
        0.74,
    ),
    (
        ("grasp", "cap", "body", "where"),
        "grasp_location",
        "Grasp the body/cap transition around 0.105-0.112 m above the tube base, not the very top cap.",
        0.80,
    ),
    (
        ("release", "drop", "insert", "slot"),
        "release_height",
        "Release near the slot lip at 0.004-0.006 m once the tube tip has cleared the collar.",
        0.71,
    ),
)


def _scripted_human_response(question: str) -> tuple[str, str, float]:
    text = question.lower()
    for keywords, rule, answer, confidence in _HUMAN_RULES:
        if any(keyword in text for keyword in keywords):
            return rule, answer, confidence
    return (
        "default_cautious",
        "Simulated operator: use a cautious mid-range candidate, then verify it with one live rollout.",
        0.50,
    )


# ---------------------------------------------------------------------------
# Runtime toolbox
# ---------------------------------------------------------------------------


class RuntimeToolbox:
    """Stateful, read-only agent tools. One instance per agent loop."""

    def __init__(
        self,
        runtime_dir: Path | None = None,
        repo_root: Path | None = None,
        remote_host: str | None = None,
        remote_repo: str | None = None,
    ) -> None:
        self.runtime_dir = Path(runtime_dir or os.environ.get("WEBAR_RUNTIME_DIR") or RUNTIME_DIR)
        self.jobs_dir = self.runtime_dir / "jobs"
        self.event_log_path = self.runtime_dir / "runtime_events.jsonl"
        self.human_log_path = self.runtime_dir / "human_simulations.jsonl"
        self.trace_path = self.runtime_dir / "run_rollout_trace.json"
        self.stop_path = self.runtime_dir / "stopped.json"
        self.repo_root = Path(repo_root or REPO_ROOT).resolve()
        self.remote_host = remote_host or os.environ.get("WEBAR_REMOTE_HOST", "webar4070")
        self.remote_repo = remote_repo or os.environ.get(
            "WEBAR_REMOTE_REPO", "/home/yimo/Proj/VR-webAR"
        )
        self.worker_path = Path(__file__).resolve().with_name("rollout_worker.py")

        self._lock = threading.RLock()
        self._event_seq = 0
        self._stopped = False
        self._stop_reason: str | None = None
        self._stage_bounds: dict[str, tuple[float, float]] = dict(PARAM_BOUNDS)
        self._trust: dict[str, float] = {stage: 0.5 for stage in STAGE_NAMES}

        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    # -- state helpers ------------------------------------------------------

    def _effective_bounds_lists(self) -> dict[str, list[float]]:
        return {name: [float(lo), float(hi)] for name, (lo, hi) in self._stage_bounds.items()}

    def _log_event(self, event: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._event_seq += 1
            entry = {
                "seq": self._event_seq,
                "timestamp_utc": _utc_now(),
                "event": event,
                "simulated": False,
                **payload,
            }
            _append_jsonl(self.event_log_path, entry)

    def _ensure_running(self) -> None:
        if self._stopped:
            raise RuntimeStoppedError(
                f"loop was stopped with reason {self._stop_reason!r}; no further tool actions are accepted"
            )

    def _check_effective_bounds(self, params: CandidateParams) -> None:
        violations: list[str] = []
        for name in PARAM_NAMES:
            value = float(getattr(params, name))
            lo, hi = self._stage_bounds[name]
            if value < lo - 1e-12 or value > hi + 1e-12:
                violations.append(f"{name}={value} outside effective bounds [{lo}, {hi}]")
        if violations:
            raise EffectiveBoundsError("; ".join(violations))

    def snapshot(self) -> RuntimeSnapshot:
        with self._lock:
            return RuntimeSnapshot(
                stopped=self._stopped,
                stop_reason=self._stop_reason,
                effective_bounds=self._effective_bounds_lists(),
                trust=dict(self._trust),
                event_count=self._event_seq,
                trace_path=str(self.trace_path),
            )

    # -- set_stage_bounds ---------------------------------------------------

    def set_stage_bounds(
        self,
        bounds: dict[str, Any],
        replace: bool = False,
    ) -> BoundsResult:
        """Update effective parameter bounds, validated against PARAM_BOUNDS."""
        request = StageBoundsInput(bounds=bounds, replace=replace)
        with self._lock:
            self._ensure_running()
            if request.replace:
                self._stage_bounds = dict(PARAM_BOUNDS)
            updated: dict[str, list[float]] = {}
            for name, (lo, hi) in request.bounds.items():
                self._stage_bounds[name] = (float(lo), float(hi))
                updated[name] = [float(lo), float(hi)]
            result = BoundsResult(
                updated=updated,
                effective_bounds=self._effective_bounds_lists(),
                replaced=request.replace,
                timestamp_utc=_utc_now(),
            )
            self._log_event(
                "set_stage_bounds",
                {
                    "updated": updated,
                    "replace": request.replace,
                    "effective_bounds": result.effective_bounds,
                },
            )
            return result

    # -- set_trust ----------------------------------------------------------

    def set_trust(self, stage: str, value: float) -> TrustResult:
        """Set trust for a stage, validated to [0.1, 1.0]."""
        request = TrustInput(stage=stage, value=value)
        with self._lock:
            self._ensure_running()
            previous = float(self._trust[request.stage])
            self._trust[request.stage] = float(request.value)
            result = TrustResult(
                stage=request.stage,
                previous_value=previous,
                value=float(request.value),
                trust=dict(self._trust),
                timestamp_utc=_utc_now(),
            )
            self._log_event(
                "set_trust",
                {
                    "stage": request.stage,
                    "previous_value": previous,
                    "value": float(request.value),
                    "trust": result.trust,
                },
            )
            return result

    # -- ask_human ----------------------------------------------------------

    def ask_human(
        self,
        question: str,
        context: dict[str, Any] | None = None,
    ) -> HumanAnswer:
        """Return a scripted, explicitly simulated operator response."""
        request = HumanQuestionInput(question=question, context=context or {})
        with self._lock:
            self._ensure_running()
            rule, answer, confidence = _scripted_human_response(request.question)
            timestamp = _utc_now()
            record = {
                "timestamp_utc": timestamp,
                "simulated": True,
                "human_study": False,
                "policy_version": _HUMAN_POLICY_VERSION,
                "policy_rule": rule,
                "question": request.question,
                "context": request.context,
                "answer": answer,
                "confidence": confidence,
                "disclaimer": _HUMAN_DISCLAIMER,
                "state_snapshot": {
                    "effective_bounds": self._effective_bounds_lists(),
                    "trust": dict(self._trust),
                },
            }
            _append_jsonl(self.human_log_path, record)
            self._log_event(
                "ask_human_simulated",
                {
                    "policy_rule": rule,
                    "question": request.question,
                    "confidence": confidence,
                },
            )
            return HumanAnswer(
                question=request.question,
                answer=answer,
                policy_rule=rule,
                confidence=confidence,
                recorded_to=str(self.human_log_path),
                timestamp_utc=timestamp,
                disclaimer=_HUMAN_DISCLAIMER,
            )

    # -- stop ---------------------------------------------------------------

    def stop(self, reason: str) -> StopResult:
        """Set the loop-termination flag and persist stopped.json."""
        request = StopInput(reason=reason)
        with self._lock:
            if self._stopped:
                note = "already_stopped"
            else:
                self._stopped = True
                self._stop_reason = request.reason
                note = "loop_terminated"
            timestamp = _utc_now()
            result = StopResult(
                stopped=True,
                reason=str(self._stop_reason),
                timestamp_utc=timestamp,
                event_count=self._event_seq,
                effective_bounds=self._effective_bounds_lists(),
                trust=dict(self._trust),
                stopped_path=str(self.stop_path),
                note=note,
            )
            _write_json(
                self.stop_path,
                {
                    "stopped": True,
                    "reason": self._stop_reason,
                    "timestamp_utc": timestamp,
                    "event_count": self._event_seq,
                    "note": note,
                    "simulated": False,
                },
            )
            self._log_event("stop", {"reason": self._stop_reason, "note": note})
            return result

    # -- run_rollout --------------------------------------------------------

    def run_rollout(
        self,
        params: CandidateParams | dict[str, Any],
        seed: int = 0,
        variant: str = "nominal",
        source: str = "auto",
        timeout_s: float = 600.0,
        collect_telemetry: bool = False,
        enforce_stage_bounds: bool = True,
    ) -> RolloutResult:
        """Execute one 7D candidate and one seed, or an explicitly labeled fallback."""
        request = RolloutInput(
            params=params,
            seed=seed,
            variant=variant,
            source=source,
            timeout_s=timeout_s,
            collect_telemetry=collect_telemetry,
            enforce_stage_bounds=enforce_stage_bounds,
        )
        with self._lock:
            self._ensure_running()
            if request.enforce_stage_bounds:
                self._check_effective_bounds(request.params)
            effective_bounds = self._effective_bounds_lists()

        resolved = request.source
        if resolved == "auto":
            resolved = "local" if self._live_available() else "mock_replay"

        if resolved == "mock_replay":
            result = self._mock_rollout(request, effective_bounds)
        elif resolved == "local":
            result = self._run_live_local(request, effective_bounds)
        elif resolved == "webar4070":
            result = self._run_live_remote(request, effective_bounds)
        else:  # pragma: no cover - Literal already constrains this
            raise RuntimeToolError(f"unsupported rollout source: {resolved}")

        self._log_event(
            "run_rollout",
            {
                "ok": result.ok,
                "source": result.source,
                "simulated": result.simulated,
                "seed": result.seed,
                "variant": result.variant,
                "success": result.success,
                "failed_stage": result.failed_stage,
                "objective_score": result.objective_score,
                "runtime_error": result.runtime_error,
                "trace_path": result.trace_path,
            },
        )
        return result

    def _live_available(self) -> bool:
        python_path = self.repo_root / "third_party" / ".venv_autobio" / "bin" / "python"
        autobio_dir = self.repo_root / "third_party" / "AutoBio" / "autobio"
        return python_path.is_file() and autobio_dir.is_dir() and self.worker_path.is_file()

    def _new_job_dir(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        job_dir = self.jobs_dir / f"{stamp}_{uuid.uuid4().hex[:8]}"
        job_dir.mkdir(parents=True, exist_ok=False)
        return job_dir

    def _base_result_kwargs(
        self,
        request: RolloutInput,
        effective_bounds: dict[str, list[float]],
    ) -> dict[str, Any]:
        return {
            "requested_source": request.source,
            "params": request.params.to_dict(),
            "seed": request.seed,
            "variant": request.variant,
            "effective_bounds": effective_bounds,
        }

    def _failure_result(
        self,
        request: RolloutInput,
        effective_bounds: dict[str, list[float]],
        *,
        source: Literal["live_mujoco", "mock_replay", "replay_live_trace"],
        error: str,
        trace_path: Path,
        command: str,
        target: str,
        wall_ms: float,
        notes: list[str],
    ) -> RolloutResult:
        return RolloutResult(
            ok=False,
            source=source,
            simulated=source != "live_mujoco",
            live=False,
            replayed=source == "replay_live_trace",
            **self._base_result_kwargs(request, effective_bounds),
            success=False,
            failed_stage=None,
            dropped=False,
            collided=False,
            max_tilt_rad=0.0,
            pos_error_m=0.0,
            exec_time_sec=0.0,
            stage_margins={stage: 0.0 for stage in STAGE_NAMES},
            objective_score=-2.0,
            sim_ms=0.0,
            executed_stages=[],
            runtime_error=error,
            wall_ms=round(wall_ms, 3),
            target=target,
            command=command,
            trace_path=str(trace_path),
            notes=notes,
            timestamp_utc=_utc_now(),
        )

    def _result_from_worker(
        self,
        request: RolloutInput,
        effective_bounds: dict[str, list[float]],
        payload: dict[str, Any],
        *,
        trace_path: Path,
        command: str,
        target: str,
        wall_ms: float,
    ) -> RolloutResult:
        if not payload.get("ok"):
            error = str(payload.get("error") or "worker reported failure")
            notes = ["Live AutoBio MuJoCo worker failed before a result was produced."]
            if payload.get("traceback"):
                notes.append(str(payload["traceback"])[-4000:])
            return self._failure_result(
                request,
                effective_bounds,
                source="live_mujoco",
                error=error,
                trace_path=trace_path,
                command=command,
                target=target,
                wall_ms=wall_ms,
                notes=notes,
            )

        raw = dict(payload["result"])
        return RolloutResult(
            ok=True,
            source="live_mujoco",
            simulated=False,
            live=True,
            replayed=False,
            **self._base_result_kwargs(request, effective_bounds),
            success=bool(raw.get("success", False)),
            failed_stage=raw.get("failed_stage"),
            dropped=bool(raw.get("dropped", False)),
            collided=bool(raw.get("collided", False)),
            max_tilt_rad=float(raw.get("max_tilt_rad", 0.0)),
            pos_error_m=float(raw.get("pos_error_m", 0.0)),
            exec_time_sec=float(raw.get("exec_time_sec", 0.0)),
            stage_margins={
                str(k): float(v) for k, v in dict(raw.get("stage_margins", {})).items()
            },
            objective_score=float(raw.get("objective_score", -2.0)),
            sim_ms=float(raw.get("sim_ms", 0.0)),
            executed_stages=[str(s) for s in raw.get("executed_stages", [])],
            runtime_error=raw.get("runtime_error"),
            wall_ms=round(float(wall_ms), 3),
            target=target,
            command=command,
            trace_path=str(trace_path),
            notes=[
                "Live AutoBio MuJoCo 3.3.0 rollout via AutoBioMuJoCoEvaluator.evaluate().",
                f"Fresh reset(seed={request.seed}) before the single execute_7d() call.",
                f"Worker wall time {float(payload.get('wall_ms', wall_ms)):.1f} ms.",
            ],
            timestamp_utc=_utc_now(),
        )

    def _run_live_local(
        self,
        request: RolloutInput,
        effective_bounds: dict[str, list[float]],
    ) -> RolloutResult:
        python_path = self.repo_root / "third_party" / ".venv_autobio" / "bin" / "python"
        if not python_path.is_file():
            return self._failure_result(
                request,
                effective_bounds,
                source="live_mujoco",
                error=f"AutoBio interpreter not found: {python_path}",
                trace_path=self.trace_path,
                command="",
                target=platform.node(),
                wall_ms=0.0,
                notes=["Set WEBAR_REPO or install the repository AutoBio venv."],
            )

        job_dir = self._new_job_dir()
        request_path = job_dir / "request.json"
        out_path = job_dir / "worker_result.json"
        stdout_path = job_dir / "stdout.log"
        stderr_path = job_dir / "stderr.log"
        trace_path = self.trace_path

        worker_request = {
            "repo": str(self.repo_root),
            "params": request.params.to_dict(),
            "seed": request.seed,
            "variant": request.variant,
            "collect_telemetry": request.collect_telemetry,
            "autobio_dir": str(self.repo_root / "third_party" / "AutoBio" / "autobio"),
        }
        _write_json(request_path, worker_request)
        command = [
            str(python_path),
            str(self.worker_path),
            "--request",
            str(request_path),
            "--out",
            str(out_path),
        ]
        env = os.environ.copy()
        env.update(
            {
                "MUJOCO_GL": "egl",
                "PYTHONPATH": str(self.repo_root / "src"),
                "JAX_PLATFORMS": "cpu",
                "MPLCONFIGDIR": "/tmp/matplotlib_cfg",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
        )

        started = time.perf_counter()
        timed_out = False
        returncode: int | None = None
        stdout = ""
        stderr = ""
        try:
            completed = subprocess.run(
                command,
                cwd=str(self.repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=float(request.timeout_s),
                check=False,
            )
            returncode = int(completed.returncode)
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            # subprocess.run kills the child on timeout.
        wall_ms = (time.perf_counter() - started) * 1000.0
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text(stderr, encoding="utf-8")

        payload = _read_json(out_path)
        if timed_out:
            result = self._failure_result(
                request,
                effective_bounds,
                source="live_mujoco",
                error=f"rollout timed out after {request.timeout_s} s",
                trace_path=trace_path,
                command=shlex.join(command),
                target=platform.node(),
                wall_ms=wall_ms,
                notes=[f"job_dir={job_dir}", "Subprocess was killed on timeout."],
            )
        elif not isinstance(payload, dict):
            result = self._failure_result(
                request,
                effective_bounds,
                source="live_mujoco",
                error=f"worker produced no parseable result (returncode={returncode})",
                trace_path=trace_path,
                command=shlex.join(command),
                target=platform.node(),
                wall_ms=wall_ms,
                notes=[
                    f"job_dir={job_dir}",
                    f"stderr_tail={stderr[-2000:]}",
                ],
            )
        else:
            result = self._result_from_worker(
                request,
                effective_bounds,
                payload,
                trace_path=trace_path,
                command=shlex.join(command),
                target=platform.node(),
                wall_ms=wall_ms,
            )

        trace = {
            "schema_version": 1,
            "timestamp_utc": _utc_now(),
            "requested_source": request.source,
            "resolved_source": "local",
            "source": result.source,
            "live": result.live,
            "simulated": result.simulated,
            "host": platform.node(),
            "repo_root": str(self.repo_root),
            "job_dir": str(job_dir),
            "command": shlex.join(command),
            "env": {
                "MUJOCO_GL": env.get("MUJOCO_GL"),
                "PYTHONPATH": env.get("PYTHONPATH"),
                "interpreter": str(python_path),
            },
            "timeout_s": request.timeout_s,
            "timed_out": timed_out,
            "returncode": returncode,
            "wall_ms": round(wall_ms, 3),
            "effective_bounds": effective_bounds,
            "worker_request": worker_request,
            "worker_result": payload,
            "stdout_tail": stdout[-8000:],
            "stderr_tail": stderr[-8000:],
            "result": _dump(result),
        }
        _write_json(trace_path, trace)
        _write_json(job_dir / "trace.json", trace)
        return result

    def _run_live_remote(
        self,
        request: RolloutInput,
        effective_bounds: dict[str, list[float]],
    ) -> RolloutResult:
        """Run the same worker on WEBAR_REMOTE_HOST (implemented; not smoke-tested)."""
        job_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        remote_dir = f"/tmp/webar_runtime_rollout/{job_id}"
        job_dir = self._new_job_dir()
        request_path = job_dir / "request.json"
        out_path = job_dir / "worker_result.json"
        remote_log_path = job_dir / "worker.log"
        trace_path = self.trace_path
        remote_python = f"{self.remote_repo}/third_party/.venv_autobio/bin/python"

        worker_request = {
            "repo": self.remote_repo,
            "params": request.params.to_dict(),
            "seed": request.seed,
            "variant": request.variant,
            "collect_telemetry": request.collect_telemetry,
            "autobio_dir": f"{self.remote_repo}/third_party/AutoBio/autobio",
        }
        _write_json(request_path, worker_request)
        ssh_base = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.remote_host]
        command_str = " ".join(shlex.quote(part) for part in ssh_base) + " <remote rollout>"
        started = time.perf_counter()
        error: str | None = None
        remote_log = ""
        try:
            subprocess.run(
                ssh_base + ["mkdir", "-p", remote_dir],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=True,
            )
            subprocess.run(
                [
                    "scp",
                    "-q",
                    str(self.worker_path),
                    str(request_path),
                    f"{self.remote_host}:{remote_dir}/",
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
                check=True,
            )
            remote_command = (
                f"cd {shlex.quote(self.remote_repo)} && "
                f"MUJOCO_GL=egl PYTHONPATH=src JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/matplotlib_cfg "
                f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
                f"{shlex.quote(remote_python)} {remote_dir}/rollout_worker.py "
                f"--request {remote_dir}/request.json --out {remote_dir}/worker_result.json "
                f"> {remote_dir}/worker.log 2>&1"
            )
            subprocess.run(
                ssh_base + [remote_command],
                capture_output=True,
                text=True,
                timeout=float(request.timeout_s),
                check=False,
            )
            copy_errors: list[str] = []
            for remote_name, local_path in (
                ("worker.log", remote_log_path),
                ("worker_result.json", out_path),
            ):
                try:
                    subprocess.run(
                        [
                            "scp",
                            "-q",
                            f"{self.remote_host}:{remote_dir}/{remote_name}",
                            str(local_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60.0,
                        check=True,
                    )
                except (subprocess.SubprocessError, OSError) as copy_exc:
                    if remote_name == "worker.log":
                        copy_errors.append(f"worker.log copy failed: {copy_exc}")
            if copy_errors and error is None:
                error = "; ".join(copy_errors)
        except (subprocess.SubprocessError, OSError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        wall_ms = (time.perf_counter() - started) * 1000.0
        if remote_log_path.is_file():
            remote_log = remote_log_path.read_text(encoding="utf-8", errors="replace")

        payload = _read_json(out_path)
        if error is not None or not isinstance(payload, dict):
            result = self._failure_result(
                request,
                effective_bounds,
                source="live_mujoco",
                error=error or "remote worker produced no parseable result",
                trace_path=trace_path,
                command=command_str,
                target=self.remote_host,
                wall_ms=wall_ms,
                notes=[
                    f"remote_dir={remote_dir}",
                    f"job_dir={job_dir}",
                    f"remote_log_tail={remote_log[-2000:]}",
                ],
            )
        else:
            result = self._result_from_worker(
                request,
                effective_bounds,
                payload,
                trace_path=trace_path,
                command=command_str,
                target=self.remote_host,
                wall_ms=wall_ms,
            )

        trace = {
            "schema_version": 1,
            "timestamp_utc": _utc_now(),
            "requested_source": request.source,
            "resolved_source": "webar4070",
            "source": result.source,
            "live": result.live,
            "simulated": result.simulated,
            "remote_host": self.remote_host,
            "remote_repo": self.remote_repo,
            "remote_dir": remote_dir,
            "job_dir": str(job_dir),
            "command": command_str,
            "timeout_s": request.timeout_s,
            "wall_ms": round(wall_ms, 3),
            "effective_bounds": effective_bounds,
            "worker_request": worker_request,
            "worker_result": payload,
            "remote_log_tail": remote_log[-8000:],
            "result": _dump(result),
        }
        _write_json(trace_path, trace)
        _write_json(job_dir / "trace.json", trace)
        return result

    def _mock_rollout(
        self,
        request: RolloutInput,
        effective_bounds: dict[str, list[float]],
    ) -> RolloutResult:
        """Explicitly labeled fallback: replay a recorded live trace or synthesize."""
        started = time.perf_counter()
        trace = _read_json(self.trace_path)
        if isinstance(trace, dict):
            recorded = trace.get("result")
            if (
                isinstance(recorded, dict)
                and trace.get("source") == "live_mujoco"
                and recorded.get("ok")
                and recorded.get("source") == "live_mujoco"
                and dict(recorded.get("params", {})) == request.params.to_dict()
                and int(recorded.get("seed", -1)) == request.seed
                and str(recorded.get("variant")) == request.variant
            ):
                result = RolloutResult.model_validate(recorded).model_copy(
                    update={
                        "source": "replay_live_trace",
                        "requested_source": request.source,
                        "simulated": True,
                        "live": False,
                        "replayed": True,
                        "wall_ms": round((time.perf_counter() - started) * 1000.0, 3),
                        "trace_path": str(self.trace_path),
                        "notes": [
                            "Replayed a previously recorded LIVE MuJoCo trace; no new physics execution.",
                            f"Original live trace: {self.trace_path}",
                            "The underlying numbers came from a genuine AutoBio MuJoCo run, but this call is a replay.",
                        ],
                        "timestamp_utc": _utc_now(),
                        "effective_bounds": effective_bounds,
                    }
                )
                return result

        target = {
            "grasp_height": 0.105,
            "approach_offset": 0.065,
            "grip_width": 0.020,
            "lift_speed": 0.25,
            "pre_place_height": 0.110,
            "insert_speed": 0.20,
            "release_height": 0.004,
        }
        params = request.params.to_dict()
        deltas = {
            name: abs(params[name] - target[name]) / (PARAM_BOUNDS[name][1] - PARAM_BOUNDS[name][0])
            for name in PARAM_NAMES
        }
        group_dev = {
            "grasp": max(deltas[n] for n in ("grasp_height", "approach_offset", "grip_width")),
            "lift": max(deltas[n] for n in ("grip_width", "lift_speed")),
            "transport": max(deltas[n] for n in ("approach_offset", "pre_place_height")),
            "insert": max(deltas[n] for n in ("pre_place_height", "insert_speed", "release_height")),
        }
        score = math.sqrt(sum(d * d for d in deltas.values()) / len(deltas))
        success = score < 0.15
        failed_stage = None
        if not success:
            failed_stage = next(
                (stage for stage in STAGE_NAMES if group_dev[stage] > 0.25),
                max(group_dev, key=group_dev.get),
            )
        margins = {
            stage: round(max(-1.0, min(1.0, 0.5 - group_dev[stage])), 4) for stage in STAGE_NAMES
        }
        objective = (1.0 - 0.5 * score) if success else (-1.0 - score)
        wall_ms = (time.perf_counter() - started) * 1000.0
        result = RolloutResult(
            ok=True,
            source="mock_replay",
            simulated=True,
            live=False,
            replayed=False,
            **self._base_result_kwargs(request, effective_bounds),
            success=bool(success),
            failed_stage=failed_stage,
            dropped=False,
            collided=False,
            max_tilt_rad=0.0,
            pos_error_m=round(0.0005 + 0.01 * score, 6),
            exec_time_sec=round(10.0 + 2.0 * score, 3),
            stage_margins=margins,
            objective_score=round(float(objective), 4),
            sim_ms=round(42000.0 * (0.8 + 0.4 * score), 1),
            executed_stages=(
                list(STAGE_NAMES) if success else list(STAGE_NAMES[: STAGE_NAMES.index(failed_stage) + 1])
            ),
            runtime_error=None,
            wall_ms=round(wall_ms, 3),
            target="mock://synthetic",
            command="mock_replay(synthetic_v1)",
            trace_path=str(self.trace_path),
            notes=[
                "MOCK FALLBACK: deterministic synthetic heuristic, NOT MuJoCo physics.",
                "Do not cite these values as simulation or experiment results.",
                f"score={score:.4f}; success threshold score<0.15; seed/variant do not affect this mock.",
            ],
            timestamp_utc=_utc_now(),
        )
        trace = {
            "schema_version": 1,
            "timestamp_utc": _utc_now(),
            "requested_source": request.source,
            "resolved_source": "mock_replay",
            "source": "mock_replay",
            "live": False,
            "simulated": True,
            "note": "Synthetic deterministic fallback; NOT live MuJoCo.",
            "effective_bounds": effective_bounds,
            "worker_request": {
                "params": params,
                "seed": request.seed,
                "variant": request.variant,
            },
            "result": _dump(result),
        }
        _write_json(self.runtime_dir / "run_rollout_mock_trace.json", trace)
        return result


# ---------------------------------------------------------------------------
# Module-level tool functions (default toolbox)
# ---------------------------------------------------------------------------

_DEFAULT_TOOLBOX = RuntimeToolbox()


def run_rollout(
    params: CandidateParams | dict[str, Any],
    seed: int = 0,
    variant: str = "nominal",
    source: str = "auto",
    timeout_s: float = 600.0,
    collect_telemetry: bool = False,
    enforce_stage_bounds: bool = True,
) -> RolloutResult:
    return _DEFAULT_TOOLBOX.run_rollout(
        params,
        seed=seed,
        variant=variant,
        source=source,
        timeout_s=timeout_s,
        collect_telemetry=collect_telemetry,
        enforce_stage_bounds=enforce_stage_bounds,
    )


def set_stage_bounds(bounds: dict[str, Any], replace: bool = False) -> BoundsResult:
    return _DEFAULT_TOOLBOX.set_stage_bounds(bounds, replace=replace)


def set_trust(stage: str, value: float) -> TrustResult:
    return _DEFAULT_TOOLBOX.set_trust(stage, value)


def ask_human(question: str, context: dict[str, Any] | None = None) -> HumanAnswer:
    return _DEFAULT_TOOLBOX.ask_human(question, context=context)


def stop(reason: str) -> StopResult:
    return _DEFAULT_TOOLBOX.stop(reason)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

_GOOD_CANDIDATE = {
    "grasp_height": 0.105,
    "approach_offset": 0.065,
    "grip_width": 0.020,
    "lift_speed": 0.25,
    "pre_place_height": 0.110,
    "insert_speed": 0.20,
    "release_height": 0.004,
}
_BAD_GRASP_CANDIDATE = {
    # Deliberately bad grasp but still inside the narrowed [0.03, 0.13] smoke bounds.
    "grasp_height": 0.128,
    "approach_offset": 0.040,
    "grip_width": 0.044,
    "lift_speed": 0.25,
    "pre_place_height": 0.110,
    "insert_speed": 0.20,
    "release_height": 0.004,
}


def _expect_validation(label: str, fn: Any) -> dict[str, Any]:
    try:
        fn()
    except ValidationError as exc:
        return {
            "check": label,
            "passed": True,
            "error_type": "ValidationError",
            "message": str(exc).splitlines()[0][:300],
        }
    except Exception as exc:  # noqa: BLE001 - smoke records unexpected error types
        return {
            "check": label,
            "passed": False,
            "error_type": type(exc).__name__,
            "message": str(exc)[:300],
        }
    return {"check": label, "passed": False, "error_type": None, "message": "no exception raised"}


def run_smoke(source: str = "auto", timeout_s: float = 900.0) -> dict[str, Any]:
    """Exercise every tool once and persist a machine-readable smoke report."""
    toolbox = RuntimeToolbox()
    started = _utc_now()
    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": started,
        "environment": {
            "host": platform.node(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "repo_root": str(toolbox.repo_root),
            "runtime_dir": str(toolbox.runtime_dir),
            "live_worker": str(toolbox.worker_path),
            "live_available": toolbox._live_available(),
            "effective_bounds_source": str(_PROTOCOL_PATH),
        },
        "tools": {},
        "validation_checks": [],
        "limitations": [
            "ask_human is a deterministic scripted simulator, not a human participant or HRI study.",
            "The mock_replay fallback is synthetic and is not MuJoCo physics.",
            "One candidate and one seed were executed; this is a smoke test, not an experiment.",
            "The remote webar4070 path is implemented but was not smoke-tested; local live MuJoCo was used.",
        ],
    }

    # -- set_stage_bounds ---------------------------------------------------
    initial = toolbox.snapshot()
    bounds_result = toolbox.set_stage_bounds(
        {
            "grasp_height": [0.03, 0.13],
            "grip_width": [0.013, 0.05],
            "pre_place_height": [0.04, 0.21],
        }
    )
    report["validation_checks"].extend(
        [
            _expect_validation(
                "set_stage_bounds rejects unknown parameter",
                lambda: toolbox.set_stage_bounds({"tube_mass_kg": [0.01, 0.02]}),
            ),
            _expect_validation(
                "set_stage_bounds rejects inverted bounds",
                lambda: toolbox.set_stage_bounds({"insert_speed": [0.30, 0.10]}),
            ),
            _expect_validation(
                "set_stage_bounds rejects bounds outside PARAM_BOUNDS",
                lambda: toolbox.set_stage_bounds({"lift_speed": [0.01, 0.50]}),
            ),
            _expect_validation(
                "set_stage_bounds rejects malformed pair",
                lambda: toolbox.set_stage_bounds({"release_height": [0.002]}),
            ),
            _expect_validation(
                "set_stage_bounds rejects num_bool",
                lambda: toolbox.set_stage_bounds({"release_height": [True, 0.04]}),
            ),
        ]
    )
    bounds_rejections = [
        c for c in report["validation_checks"] if "set_stage_bounds" in c["check"]
    ]
    report["tools"]["set_stage_bounds"] = {
        "status": "PASS" if all(c["passed"] for c in bounds_rejections) else "FAIL",
        "initial_bounds": initial.effective_bounds,
        "valid_update": _dump(bounds_result),
        "rejections": bounds_rejections,
    }

    # -- set_trust ----------------------------------------------------------
    trust_grasp = toolbox.set_trust("grasp", 0.80)
    trust_insert = toolbox.set_trust("insert", 0.65)
    trust_checks = [
        _expect_validation(
            "set_trust rejects value above 1.0",
            lambda: toolbox.set_trust("lift", 1.01),
        ),
        _expect_validation(
            "set_trust rejects value below 0.1",
            lambda: toolbox.set_trust("lift", 0.05),
        ),
        _expect_validation(
            "set_trust rejects unknown stage",
            lambda: toolbox.set_trust("teleport", 0.5),
        ),
    ]
    report["validation_checks"].extend(trust_checks)
    report["tools"]["set_trust"] = {
        "status": "PASS" if all(c["passed"] for c in trust_checks) else "FAIL",
        "grasp": _dump(trust_grasp),
        "insert": _dump(trust_insert),
        "rejections": trust_checks,
    }

    # -- ask_human ----------------------------------------------------------
    questions = [
        "The tube feels slick. Should I make the grip tighter?",
        "Is my lift speed too fast for this tube?",
        "How much clearance do I need over the barrier?",
        "Where should I grasp the tube?",
        "When should I release the tube into the slot?",
    ]
    answers = [toolbox.ask_human(q) for q in questions]
    report["tools"]["ask_human"] = {
        "status": "PASS",
        "simulated": True,
        "human_study": False,
        "policy_version": _HUMAN_POLICY_VERSION,
        "responses": [_dump(a) for a in answers],
        "distinct_policy_rules": sorted({a.policy_rule for a in answers}),
    }

    # -- run_rollout --------------------------------------------------------
    live_result: RolloutResult | None = None
    live_error: str | None = None
    if source != "mock_replay":
        try:
            live_result = toolbox.run_rollout(
                _GOOD_CANDIDATE,
                seed=0,
                variant="nominal",
                source=source,
                timeout_s=timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - smoke must still complete
            live_error = f"{type(exc).__name__}: {exc}"
    report["tools"]["run_rollout"] = {
        "status": (
            "PASS (live)" if live_result is not None and live_result.ok and live_result.live
            else "FALLBACK (mock)" if live_result is not None and live_result.ok
            else "FAIL"
        ),
        "requested_source": source,
        "live_error": live_error,
        "live": _dump(live_result) if live_result is not None else None,
    }

    # Exercise the replay/synthetic mock fallback even when live succeeds. Each
    # mock call is wrapped so a fallback failure cannot abort the smoke report.
    def _mock_call(candidate: dict[str, float]) -> dict[str, Any]:
        try:
            return {
                "ok": True,
                "error": None,
                "result": _dump(
                    toolbox.run_rollout(
                        candidate, seed=0, variant="nominal", source="mock_replay"
                    )
                ),
            }
        except Exception as exc:  # noqa: BLE001 - recorded in the smoke report
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "result": None}

    report["tools"]["run_rollout"]["mock_replay_same_candidate"] = _mock_call(_GOOD_CANDIDATE)
    report["tools"]["run_rollout"]["mock_replay_synthetic_candidate"] = _mock_call(
        _BAD_GRASP_CANDIDATE
    )

    # -- stop ---------------------------------------------------------------
    stop_result = toolbox.stop("smoke test complete")
    post_stop: dict[str, Any]
    try:
        toolbox.run_rollout(_GOOD_CANDIDATE, source="mock_replay")
    except RuntimeStoppedError as exc:
        post_stop = {"rejected": True, "error_type": "RuntimeStoppedError", "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        post_stop = {"rejected": False, "error_type": type(exc).__name__, "message": str(exc)}
    else:
        post_stop = {"rejected": False, "error_type": None, "message": "rollout unexpectedly ran"}
    report["tools"]["stop"] = {
        "status": "PASS" if post_stop["rejected"] else "FAIL",
        "result": _dump(stop_result),
        "stopped_path": str(toolbox.stop_path),
        "post_stop_rollout": post_stop,
        "stop_file": _read_json(toolbox.stop_path),
    }

    report["final_state"] = _dump(toolbox.snapshot())
    report["artifacts"] = {
        "event_log": str(toolbox.event_log_path),
        "human_log": str(toolbox.human_log_path),
        "live_trace": str(toolbox.trace_path),
        "mock_trace": str(toolbox.runtime_dir / "run_rollout_mock_trace.json"),
        "stop_file": str(toolbox.stop_path),
        "smoke_results": str(toolbox.runtime_dir / "smoke_results.json"),
    }
    report["completed_at_utc"] = _utc_now()
    _write_json(toolbox.runtime_dir / "smoke_results.json", report)
    return report


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run the full tool smoke test and write smoke_results.json",
    )
    parser.add_argument(
        "--source",
        default="auto",
        choices=["auto", "local", "webar4070", "mock_replay"],
        help="rollout backend for the live smoke (default: auto)",
    )
    parser.add_argument("--timeout", type=float, default=900.0, help="live rollout timeout seconds")
    parser.add_argument(
        "--call",
        choices=["run_rollout", "set_stage_bounds", "set_trust", "ask_human", "stop"],
        help="call one tool with --args JSON instead of the smoke test",
    )
    parser.add_argument("--args", default="{}", help="JSON arguments for --call")
    args = parser.parse_args(argv)

    if args.call:
        kwargs = json.loads(args.args)
        if args.call == "run_rollout":
            result: Any = run_rollout(**kwargs)
        elif args.call == "set_stage_bounds":
            result = set_stage_bounds(**kwargs)
        elif args.call == "set_trust":
            result = set_trust(**kwargs)
        elif args.call == "ask_human":
            result = ask_human(**kwargs)
        else:
            result = stop(**kwargs)
        print(json.dumps(_dump(result), indent=2, sort_keys=True))
        return 0

    if args.smoke:
        report = run_smoke(source=args.source, timeout_s=args.timeout)
        summary = {
            tool: info.get("status") for tool, info in report["tools"].items()
        }
        print(json.dumps({"tools": summary, "report": report["artifacts"]["smoke_results"]}, indent=2))
        return 0 if all(value.startswith("PASS") for value in summary.values()) else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
