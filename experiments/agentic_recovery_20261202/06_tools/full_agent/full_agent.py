#!/usr/bin/env python3
"""One-scene full-tool PydanticAI agent smoke for the WebAR BBO Stage III stack.

The agent is a single PydanticAI ``Agent`` with the full tool surface requested
by the integration brief:

observation    get_belief_state, get_telemetry, query_world_model, get_history,
               check_registration
evidence       request_reacquisition, fallback_recovery
language       compile_instruction              (AutoBio-venv subprocess bridge)
WM proposal    propose_candidates, rank_candidates (AutoBio-venv bridge)
execution      run_rollout                      (in-process RuntimeToolbox ->
                                                  AutoBio MuJoCo worker)
state          set_stage_bounds, set_trust
human          ask_human                        (SIMULATED scripted policy)
termination    stop
recovery       apply_recovery

Design notes
------------
* PydanticAI venv (Python 3.15) has no NumPy, so compile/rank are invoked as a
  JSON-file subprocess bridge under third_party/.venv_autobio.
* ``runtime_tools.py`` only needs Pydantic + the standard library, so it is
  imported in-process.  That keeps set_stage_bounds/set_trust/stop state alive
  for the whole episode; one CLI invocation per tool would reset it.
* Observation/reacquisition/recovery values are replays of a recorded
  matched-observation case, not new physical measurements.
* This is a smoke, not a sweep: one candidate, one live rollout, one episode.

Run:
    cd /tmp/webar_full_tools/full_agent
    /tmp/webar_agent_spike/.venv/bin/python full_agent.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart, ToolReturnPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

BASE = Path(__file__).resolve().parent
REPO_ROOT = Path(os.environ.get("WEBAR_REPO") or "/home/yimo/Proj/My/VR-webAR")
AUTOBIO_PYTHON = REPO_ROOT / "third_party" / ".venv_autobio" / "bin" / "python"
BRIDGE = BASE / "compile_rank_bridge.py"
COMPILE_RANK_TOOLS = Path("/tmp/webar_full_tools/compile_rank/compile_rank_tools.py")
RUNTIME_MODULE_DIR = Path("/tmp/webar_full_tools/runtime")
RUNTIME_TOOLS = RUNTIME_MODULE_DIR / "runtime_tools.py"
ROLLOUT_WORKER = RUNTIME_MODULE_DIR / "rollout_worker.py"
STAGE_WM = REPO_ROOT / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"
QWEN_KEY_FILE = Path(os.environ.get("QWEN_KEY_FILE") or "/tmp/webar_agent_spike/qwen38.key")
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "http://100.64.0.64:8001/v1")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen38")

TRACE_PATH = BASE / "trace.jsonl"
EPISODES_PATH = BASE / "episodes.jsonl"
SUMMARY_PATH = BASE / "summary.json"
REPORT_PATH = BASE / "REPORT_full_tool_smoke.md"
SHA_PATH = BASE / "SHA256SUMS"
REQUESTS_DIR = BASE / "requests"

RUNTIME_SEED = 0
RUNTIME_VARIANT = "nominal"
WM_SCENE_SEED = 300
OBS_SEED = 453
OBS_CAUSE = "wrong_click"
OPERATOR_UTTERANCE = (
    "The tube is wet and slippery and the first two grasps failed. Grip the barrel "
    "firmly near 0.11 m, lift slowly, and keep clear of the divider while carrying it across."
)

# Import the runtime toolbox in-process.  It deliberately avoids NumPy and
# loads protocol.py directly, so this works in the PydanticAI venv.
if str(RUNTIME_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_MODULE_DIR))
import runtime_tools as rt  # noqa: E402  (path setup must precede import)

from observation_tools import ObservationCase  # noqa: E402


# ---------------------------------------------------------------------------
# Utilities and recording
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class Recorder:
    """Append-only JSONL trace recorder."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self._lock = threading.Lock()
        self._seq = 0
        self.rows: list[dict[str, Any]] = []

    def emit(self, event: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            row = {"seq": self._seq, "timestamp_utc": utc_now(), "event": event, **payload}
            row = _jsonable(row)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            self.rows.append(row)
            return row


class CompileRankClient:
    """Subprocess bridge to compile_rank_tools.py under the AutoBio venv."""

    def __init__(self, python_path: Path, bridge: Path, requests_dir: Path) -> None:
        self.python_path = python_path
        self.bridge = bridge
        self.requests_dir = requests_dir
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.calls: list[dict[str, Any]] = []

    def call(self, mode: str, request: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        request_id = f"{mode}_{uuid.uuid4().hex[:12]}"
        request_path = self.requests_dir / f"{request_id}.json"
        result_path = self.requests_dir / f"{request_id}.result.json"
        payload = {"mode": mode, **request}
        request_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "JAX_PLATFORMS": "cpu",
                "MPLCONFIGDIR": "/tmp/matplotlib_cfg",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
        )
        command = [
            str(self.python_path),
            str(self.bridge),
            "--request",
            str(request_path),
            "--out",
            str(result_path),
        ]
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
            returncode: int | None = int(completed.returncode)
            stdout = completed.stdout or ""
            stderr = completed.stderr or ""
        except subprocess.TimeoutExpired as exc:
            returncode = None
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            stdout += f"\n[bridge timed out after {timeout_s} s]"
        wall_ms = round(1000.0 * (time.perf_counter() - started), 2)
        if result_path.is_file():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                result = {"ok": False, "error": f"bridge result was not JSON: {exc}"}
        else:
            result = {
                "ok": False,
                "error": "bridge produced no result file",
                "returncode": returncode,
                "stdout_tail": stdout[-2000:],
                "stderr_tail": stderr[-4000:],
            }
        result["subprocess"] = {
            "request_id": request_id,
            "mode": mode,
            "command": " ".join(command),
            "returncode": returncode,
            "wall_ms": wall_ms,
            "stdout_tail": stdout[-2000:],
            "stderr_tail": stderr[-4000:],
            "request_path": str(request_path),
            "result_path": str(result_path),
        }
        self.calls.append(result)
        return result


# ---------------------------------------------------------------------------
# Pydantic tool-argument models
# ---------------------------------------------------------------------------


class AgentCandidateParams(BaseModel):
    """One 7D AutoBio skill candidate; values are meters or m/s."""

    grasp_height: float = Field(description="Grasp height above the tube base, m; global bounds [0.02, 0.14].")
    approach_offset: float = Field(description="Approach offset, m; global bounds [0.02, 0.16].")
    grip_width: float = Field(description="Grip opening width, m; global bounds [0.012, 0.055].")
    lift_speed: float = Field(description="Lift speed, m/s; global bounds [0.05, 0.60].")
    pre_place_height: float = Field(description="Pre-place clearance height, m; global bounds [0.03, 0.22].")
    insert_speed: float = Field(description="Insert speed, m/s; global bounds [0.02, 0.45].")
    release_height: float = Field(description="Release height, m; global bounds [0.002, 0.050].")


class StageBoundsPatch(BaseModel):
    """Optional per-parameter [lo, hi] bounds patch. Omit parameters you do not change."""

    grasp_height: list[float] | None = None
    approach_offset: list[float] | None = None
    grip_width: list[float] | None = None
    lift_speed: list[float] | None = None
    pre_place_height: list[float] | None = None
    insert_speed: list[float] | None = None
    release_height: list[float] | None = None


class FinalReport(BaseModel):
    """Final structured report from the operator agent."""

    scene: str = Field(description="One sentence naming the runtime scene, WM proposal scene, and observation case.")
    candidate_rank: int | None = Field(description="Rank of the candidate you executed, 1 is best.")
    candidate_params: dict[str, float] | None = Field(description="The exact 7D params you executed.")
    rollout_success: bool | None = Field(description="Whether the live rollout tool reported success.")
    failed_stage: str | None = Field(description="Failed stage, if any.")
    recovery_action: Literal["REALIGN", "REPICK", "NONE"]
    used_check: bool
    used_reacquisition: bool
    used_fallback: bool
    simulated_human_used: bool
    stopped: bool
    summary: str = Field(description="Three to five sentences on what happened, including tool errors or fallbacks.")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


SYSTEM_PROMPT = f"""You are the Stage III operator agent for a WebAR tube-transfer system. This is a one-scene integration smoke, not a sweep or a statistical experiment.

Evidence sources (do not conflate them):
- Live physics rollout: runtime scene seed {RUNTIME_SEED}, variant "{RUNTIME_VARIANT}".
- World-model proposal: logged held-out benchmark scene seed {WM_SCENE_SEED}.
- Observation/recovery: recorded matched-observation case seed {OBS_SEED}, cause {OBS_CAUSE}. check_registration, request_reacquisition and apply_recovery return REPLAYS of recorded measurements and recorded counterfactual continuations, not new physical runs.
- ask_human is a deterministic SCRIPTED simulator. It is not a human participant, not HRI data, and must be reported as simulated.

Mission, in order unless a tool error forces adaptation:
1. Observe: call get_belief_state, get_telemetry, query_world_model and get_history.
2. Registration: call check_registration. If available=false or the reading is unusable, call request_reacquisition once and use the reacquired offset. Call fallback_recovery only if reacquisition is also unusable.
3. Language: call compile_instruction exactly once with the operator utterance and click_grasp_height_m=0.110.
4. Propose: call propose_candidates with scene_seed={WM_SCENE_SEED}, top_k=3; it reuses the compile bundle. You may also call rank_candidates.
5. Choose one candidate, normally rank 1. You may call set_trust for the stage with the lowest compiled trust. If you call set_stage_bounds, the bounds must contain every parameter of your chosen candidate; if unsure, skip set_stage_bounds.
6. Human simulation: call ask_human once about the main risk (for example grip tightness on a wet tube). Treat the reply as SIMULATED.
7. Execute: call run_rollout exactly once with the chosen 7D params, seed={RUNTIME_SEED}, variant="{RUNTIME_VARIANT}", source="local", timeout_s=900, collect_telemetry=true. Never use mock_replay. This call can take several minutes.
8. Recover: using the registration evidence, call apply_recovery exactly once with REALIGN if the absolute vertical offset exceeds tolerance (a registration/mapping error) or REPICK if registration is within tolerance but the click target/grasp is unsuitable. Do not invent an offset you did not observe.
9. Terminate: call stop last with a reason. Then return the FinalReport.

Rules:
- Tool outputs are JSON strings. If a result has ok=false, read the error and adapt; do not repeat a live rollout.
- Do not call run_rollout, apply_recovery or stop more than once.
- Do not call stop before the other mission steps are complete.
- Report what the tools actually returned. Never fabricate measurements.
"""


# ---------------------------------------------------------------------------
# Agent construction
# ---------------------------------------------------------------------------


def build_agent(
    model: Any,
    recorder: Recorder,
    obs: ObservationCase,
    client: CompileRankClient,
    toolbox: rt.RuntimeToolbox,
) -> tuple[Agent[Any, FinalReport], dict[str, Any]]:
    agent: Agent[Any, FinalReport] = Agent(
        model,
        system_prompt=SYSTEM_PROMPT,
        output_type=FinalReport,
        retries=3,
    )

    state: dict[str, Any] = {
        "compile_bundle": None,
        "compile_utterance": None,
        "compile_calls": 0,
        "proposal_calls": 0,
        "proposal": None,
        "rank_calls": 0,
        "rank": None,
        "check_calls": 0,
        "reacq_calls": 0,
        "fallback_calls": 0,
        "applied": None,
        "apply_calls": 0,
        "human_calls": 0,
        "rollout_calls": 0,
        "live_rollouts": 0,
        "trust_calls": 0,
        "bounds_calls": 0,
        "stop_calls": 0,
    }

    # -- result sizing / token extraction ---------------------------------

    def tool_tokens(tool: str, result: dict[str, Any]) -> dict[str, Any] | None:
        if tool == "compile_instruction":
            tokens = result.get("tokens")
            return tokens if isinstance(tokens, dict) else None
        if tool == "propose_candidates":
            compile_info = result.get("compile") or {}
            tokens = compile_info.get("tokens")
            return tokens if isinstance(tokens, dict) else None
        return None

    def compact_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
        keep = (
            "rank",
            "params_m",
            "score",
            "joint_pass_prob",
            "joint_fail_prob",
            "stage_pass_prob",
            "predicted_objective_mean",
            "predicted_objective_std",
            "epistemic_std",
        )
        return {key: candidate.get(key) for key in keep if key in candidate}

    def compact_result(tool: str, result: dict[str, Any]) -> dict[str, Any]:
        if tool == "compile_instruction":
            latency = result.get("latency") or {}
            return {
                "ok": result.get("ok", True),
                "tool": result.get("tool", tool),
                "input": result.get("input"),
                "parsed_hints": result.get("parsed_hints"),
                "trust_map": result.get("trust_map"),
                "fallback_status": result.get("fallback_status"),
                "tokens": result.get("tokens"),
                "latency_wall_ms": latency.get("wall_ms") if isinstance(latency, dict) else None,
                "normalized_result": result.get("normalized_result"),
            }
        if tool in ("propose_candidates", "rank_candidates"):
            scene = result.get("scene") or {}
            provenance = scene.get("provenance") or {}
            return {
                "ok": result.get("ok", True),
                "tool": result.get("tool", tool),
                "input": result.get("input"),
                "scene": {
                    "scene_seed": scene.get("scene_seed"),
                    "held_out_benchmark_seed": scene.get("held_out_benchmark_seed"),
                    "provenance_kind": provenance.get("kind"),
                    "feature_dim": scene.get("feature_dim"),
                },
                "search": result.get("search"),
                "top_k": [compact_candidate(candidate) for candidate in (result.get("top_k") or [])],
                "ranker_consistency": result.get("ranker_consistency"),
                "probability_semantics": result.get("probability_semantics"),
                "latency": result.get("latency"),
                "compile": result.get("compile"),
                "hint_merge": result.get("hint_merge"),
            }
        return result

    def logged(tool: str, args: dict[str, Any], fn: Any) -> str:
        call_id = f"call_{uuid.uuid4().hex[:10]}"
        started = time.perf_counter()
        recorder.emit("tool_call", call_id=call_id, tool=tool, args=_jsonable(args))
        try:
            result = fn()
            if isinstance(result, BaseModel):
                result = result.model_dump(mode="json")
            if not isinstance(result, dict):
                result = {"ok": True, "result": result}
            result.setdefault("ok", True)
            latency_ms = round(1000.0 * (time.perf_counter() - started), 2)
            tokens = tool_tokens(tool, result)
            recorder.emit(
                "tool_result",
                call_id=call_id,
                tool=tool,
                ok=bool(result.get("ok", True)),
                latency_ms=latency_ms,
                tokens=tokens,
                result=result,
            )
            return json.dumps(compact_result(tool, result), ensure_ascii=False, default=str)
        except Exception as exc:  # noqa: BLE001 - return the error to the model
            latency_ms = round(1000.0 * (time.perf_counter() - started), 2)
            error = f"{type(exc).__name__}: {exc}"
            recorder.emit(
                "tool_error",
                call_id=call_id,
                tool=tool,
                ok=False,
                latency_ms=latency_ms,
                error=error,
                traceback=traceback.format_exc(),
            )
            return json.dumps({"ok": False, "tool": tool, "error": error}, ensure_ascii=False)

    # -- observation -------------------------------------------------------

    @agent.tool_plain
    def get_belief_state() -> str:
        """Return the current bottleneck, grounding residual, WM flags and allowed actions."""
        return logged("get_belief_state", {}, obs.belief_state)

    @agent.tool_plain
    def get_telemetry() -> str:
        """Return the latest failed trial's physical cues and telemetry scalars."""
        return logged("get_telemetry", {}, obs.telemetry)

    @agent.tool_plain
    def query_world_model() -> str:
        """Return world-model surprise, drift suspicion, bad-suggestion flags and recent cues."""
        return logged("query_world_model", {}, obs.world_model)

    @agent.tool_plain
    def get_history() -> str:
        """Return the last two failed trials' stages and physical cues."""
        return logged("get_history", {}, obs.history)

    @agent.tool_plain
    def check_registration() -> str:
        """Return the recorded decision-time independent vertical registration reading. It is a replay, not a new measurement."""
        state["check_calls"] += 1
        return logged("check_registration", {"call_index": state["check_calls"]}, obs.check_registration)

    @agent.tool_plain
    def request_reacquisition() -> str:
        """Request the single allowed clear-marker reacquisition; returns the recorded clear-marker offset (a replay)."""

        def fn() -> dict[str, Any]:
            state["reacq_calls"] += 1
            if state["reacq_calls"] > 1:
                return {
                    "ok": False,
                    "tool": "request_reacquisition",
                    "error": "reacquisition budget is one",
                }
            return obs.request_reacquisition()

        return logged(
            "request_reacquisition",
            {"call_index": state["reacq_calls"] + 1},
            fn,
        )

    @agent.tool_plain
    def fallback_recovery() -> str:
        """Deterministic fallback when no usable reference reading can be obtained."""
        state["fallback_calls"] += 1
        return logged("fallback_recovery", {"call_index": state["fallback_calls"]}, obs.fallback_recovery)

    # -- language and WM proposal -----------------------------------------

    @agent.tool_plain
    def compile_instruction(utterance: str, click_grasp_height_m: float = 0.110) -> str:
        """Compile the operator utterance into 7D hints, trust map and bounds via live Qwen. Call exactly once."""

        def fn() -> dict[str, Any]:
            if state["compile_calls"] >= 1:
                return {
                    "ok": False,
                    "tool": "compile_instruction",
                    "error": "compile_instruction budget is one; reuse the cached bundle in propose_candidates",
                }
            state["compile_calls"] += 1
            response = client.call(
                "compile",
                {
                    "utterance": utterance,
                    "click_grasp_height_m": float(click_grasp_height_m),
                    "seed": 811,
                    "timeout_sec": 120.0,
                    "repo_root": str(REPO_ROOT),
                },
                timeout_s=180.0,
            )
            if not response.get("ok"):
                return {
                    "ok": False,
                    "tool": "compile_instruction",
                    "error": response.get("error"),
                    "bridge": response.get("subprocess"),
                }
            result = dict(response["result"])
            state["compile_bundle"] = result
            state["compile_utterance"] = utterance
            result["bridge_subprocess"] = response.get("subprocess")
            return result

        return logged(
            "compile_instruction",
            {"utterance": utterance, "click_grasp_height_m": float(click_grasp_height_m)},
            fn,
        )

    @agent.tool_plain
    def propose_candidates(
        scene_seed: int = WM_SCENE_SEED,
        top_k: int = 3,
        utterance: str | None = None,
        regime: str = "true_drift",
        n_samples: int = 512,
    ) -> str:
        """Rank WM candidates for a scene, reusing the cached compile hints and trust when available."""

        def fn() -> dict[str, Any]:
            if state["proposal_calls"] >= 1:
                return {
                    "ok": False,
                    "tool": "propose_candidates",
                    "error": "propose_candidates budget is one",
                }
            state["proposal_calls"] += 1
            request: dict[str, Any] = {
                "scene_seed": int(scene_seed),
                "top_k": int(top_k),
                "regime": str(regime),
                "n_samples": int(n_samples),
                "scene_source": "auto",
                "repo_root": str(REPO_ROOT),
                "seed": 811,
                "timeout_sec": 120.0,
            }
            cached_bundle = state["compile_bundle"]
            cached_utterance = state["compile_utterance"]
            if cached_bundle is not None and (utterance is None or utterance == cached_utterance):
                request["compiled_bundle"] = cached_bundle
                request["utterance"] = cached_utterance or ""
            elif utterance:
                request["utterance"] = utterance
            else:
                return {
                    "ok": False,
                    "tool": "propose_candidates",
                    "error": "no compiled bundle; call compile_instruction first or pass utterance",
                }
            response = client.call("propose", request, timeout_s=300.0)
            if not response.get("ok"):
                return {
                    "ok": False,
                    "tool": "propose_candidates",
                    "error": response.get("error"),
                    "bridge": response.get("subprocess"),
                }
            result = dict(response["result"])
            state["proposal"] = result
            result["bridge_subprocess"] = response.get("subprocess")
            return result

        return logged(
            "propose_candidates",
            {
                "scene_seed": int(scene_seed),
                "top_k": int(top_k),
                "regime": str(regime),
                "n_samples": int(n_samples),
                "uses_cached_compile": state["compile_bundle"] is not None,
            },
            fn,
        )

    @agent.tool_plain
    def rank_candidates(
        scene_seed: int = WM_SCENE_SEED,
        top_k: int = 3,
        regime: str = "true_drift",
        n_samples: int = 512,
        use_compiled_hints: bool = True,
    ) -> str:
        """Rank WM candidates without language; reuse compiled hints/trust if available."""

        def fn() -> dict[str, Any]:
            if state["rank_calls"] >= 1:
                return {
                    "ok": False,
                    "tool": "rank_candidates",
                    "error": "rank_candidates budget is one",
                }
            state["rank_calls"] += 1
            request: dict[str, Any] = {
                "scene_seed": int(scene_seed),
                "top_k": int(top_k),
                "regime": str(regime),
                "n_samples": int(n_samples),
                "scene_source": "auto",
                "repo_root": str(REPO_ROOT),
            }
            bundle = state["compile_bundle"]
            if use_compiled_hints and bundle:
                request["extra_hints"] = bundle.get("parsed_hints") or []
                request["trust_override"] = bundle.get("trust_map")
            response = client.call("rank", request, timeout_s=180.0)
            if not response.get("ok"):
                return {
                    "ok": False,
                    "tool": "rank_candidates",
                    "error": response.get("error"),
                    "bridge": response.get("subprocess"),
                }
            result = dict(response["result"])
            state["rank"] = result
            result["bridge_subprocess"] = response.get("subprocess")
            return result

        return logged(
            "rank_candidates",
            {
                "scene_seed": int(scene_seed),
                "top_k": int(top_k),
                "regime": str(regime),
                "n_samples": int(n_samples),
                "use_compiled_hints": bool(use_compiled_hints),
            },
            fn,
        )

    # -- runtime control and execution ------------------------------------

    @agent.tool_plain
    def set_stage_bounds(bounds: StageBoundsPatch, replace: bool = False) -> str:
        """Update effective per-parameter [lo, hi] bounds. The chosen candidate must remain feasible."""

        def fn() -> dict[str, Any]:
            state["bounds_calls"] += 1
            patch = {
                name: [float(value[0]), float(value[1])]
                for name, value in bounds.model_dump(exclude_none=True).items()
                if value is not None
            }
            if not patch:
                return {"ok": False, "tool": "set_stage_bounds", "error": "no bounds supplied"}
            result = toolbox.set_stage_bounds(patch, replace=bool(replace))
            return result.model_dump(mode="json")

        return logged(
            "set_stage_bounds",
            {"bounds": bounds.model_dump(exclude_none=True), "replace": bool(replace)},
            fn,
        )

    @agent.tool_plain
    def set_trust(stage: Literal["grasp", "lift", "transport", "insert"], value: float) -> str:
        """Set per-stage world-model trust in [0.1, 1.0]."""

        def fn() -> dict[str, Any]:
            state["trust_calls"] += 1
            result = toolbox.set_trust(stage, float(value))
            return result.model_dump(mode="json")

        return logged("set_trust", {"stage": stage, "value": float(value)}, fn)

    @agent.tool_plain
    def ask_human(question: str, context: dict[str, Any] | None = None) -> str:
        """Ask the SIMULATED scripted operator one question. Not a human participant or HRI data."""

        def fn() -> dict[str, Any]:
            state["human_calls"] += 1
            result = toolbox.ask_human(question, context=context or {})
            return result.model_dump(mode="json")

        return logged("ask_human", {"question": question, "context": context or {}}, fn)

    @agent.tool_plain
    def run_rollout(
        params: AgentCandidateParams,
        seed: int = RUNTIME_SEED,
        variant: Literal["nominal", "cluttered_wet"] = RUNTIME_VARIANT,
        source: Literal["auto", "local", "webar4070", "mock_replay"] = "local",
        timeout_s: float = 900.0,
        collect_telemetry: bool = True,
        enforce_stage_bounds: bool = True,
    ) -> str:
        """Execute one 7D candidate in live AutoBio MuJoCo. Use source='local'; call at most once."""

        def fn() -> dict[str, Any]:
            if state["live_rollouts"] >= 1:
                return {
                    "ok": False,
                    "tool": "run_rollout",
                    "error": "a live rollout was already executed; budget is one",
                }
            if state["rollout_calls"] >= 2:
                return {
                    "ok": False,
                    "tool": "run_rollout",
                    "error": "run_rollout call budget exhausted",
                }
            state["rollout_calls"] += 1
            result = toolbox.run_rollout(
                params.model_dump(),
                seed=int(seed),
                variant=variant,
                source=source,
                timeout_s=float(timeout_s),
                collect_telemetry=bool(collect_telemetry),
                enforce_stage_bounds=bool(enforce_stage_bounds),
            )
            payload = result.model_dump(mode="json")
            if payload.get("live"):
                state["live_rollouts"] += 1
            return payload

        return logged(
            "run_rollout",
            {
                "params": params.model_dump(),
                "seed": int(seed),
                "variant": variant,
                "source": source,
                "timeout_s": float(timeout_s),
                "collect_telemetry": bool(collect_telemetry),
                "enforce_stage_bounds": bool(enforce_stage_bounds),
            },
            fn,
        )

    # -- recovery and termination -----------------------------------------

    @agent.tool_plain
    def apply_recovery(action: Literal["REALIGN", "REPICK"]) -> str:
        """Execute exactly one recorded recovery counterfactual (REALIGN or REPICK); returns the recorded outcome."""

        def fn() -> dict[str, Any]:
            if state["applied"] is not None:
                return {
                    "ok": False,
                    "tool": "apply_recovery",
                    "error": f"apply_recovery already executed with {state['applied']}",
                }
            result = obs.apply_recovery(action)
            if result.get("ok"):
                state["applied"] = action
                state["apply_calls"] += 1
            return result

        return logged("apply_recovery", {"action": action}, fn)

    @agent.tool_plain
    def stop(reason: str) -> str:
        """Set the loop-termination flag last; no further state-changing tools are accepted afterwards."""

        def fn() -> dict[str, Any]:
            state["stop_calls"] += 1
            result = toolbox.stop(reason)
            return result.model_dump(mode="json")

        return logged("stop", {"reason": reason}, fn)

    return agent, state


# ---------------------------------------------------------------------------
# Summary / report
# ---------------------------------------------------------------------------


def _usage_dict(result: Any) -> dict[str, Any]:
    usage = getattr(result, "usage", None)
    if callable(usage):
        try:
            usage = usage()
        except Exception:  # noqa: BLE001
            usage = None
    if usage is None:
        return {}
    return {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "requests": getattr(usage, "requests", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def _message_summary(result: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for message in result.all_messages():
        for part in getattr(message, "parts", []):
            if isinstance(part, ToolCallPart):
                rows.append(
                    {
                        "kind": "tool_call",
                        "tool": part.tool_name,
                        "tool_call_id": getattr(part, "tool_call_id", None),
                        "args": _jsonable(part.args),
                    }
                )
            elif isinstance(part, ToolReturnPart):
                content = getattr(part, "content", None)
                if isinstance(content, (dict, list)):
                    content_summary: Any = content
                else:
                    content_summary = str(content)[:500] if content is not None else None
                rows.append(
                    {
                        "kind": "tool_return",
                        "tool": part.tool_name,
                        "tool_call_id": getattr(part, "tool_call_id", None),
                        "content": content_summary,
                    }
                )
    return rows


def _tool_table(recorder: Recorder, expected_tools: list[str]) -> dict[str, Any]:
    calls: dict[str, list[dict[str, Any]]] = {tool: [] for tool in expected_tools}
    for row in recorder.rows:
        if row.get("event") in ("tool_result", "tool_error"):
            tool = str(row.get("tool"))
            calls.setdefault(tool, []).append(row)
    table: dict[str, Any] = {}
    for tool in expected_tools:
        rows = calls.get(tool) or []
        if not rows:
            table[tool] = {"called": False, "calls": 0, "pass": "NOT_CALLED"}
            continue
        ok = all(bool(row.get("ok")) for row in rows)
        latency = round(sum(float(row.get("latency_ms") or 0.0) for row in rows), 2)
        tokens = [row.get("tokens") for row in rows if row.get("tokens")]
        table[tool] = {
            "called": True,
            "calls": len(rows),
            "pass": "PASS" if ok else "FAIL",
            "latency_ms": latency,
            "tokens": tokens,
            "last_error": next((row.get("error") for row in rows if row.get("error")), None),
        }
    return table


def _find_last_tool_result(recorder: Recorder, tool: str) -> dict[str, Any] | None:
    for row in reversed(recorder.rows):
        if row.get("event") == "tool_result" and row.get("tool") == tool:
            result = row.get("result")
            return result if isinstance(result, dict) else None
    return None


def _build_summary(
    *,
    started_utc: str,
    started: float,
    result: Any | None,
    final_output: dict[str, Any] | None,
    error: str | None,
    recorder: Recorder,
    obs: ObservationCase,
    state: dict[str, Any],
    toolbox: rt.RuntimeToolbox,
    client: CompileRankClient,
    expected_tools: list[str],
) -> dict[str, Any]:
    tool_table = _tool_table(recorder, expected_tools)
    live = _find_last_tool_result(recorder, "run_rollout")
    compile_result = _find_last_tool_result(recorder, "compile_instruction")
    proposal = _find_last_tool_result(recorder, "propose_candidates") or _find_last_tool_result(
        recorder, "rank_candidates"
    )
    recovery = _find_last_tool_result(recorder, "apply_recovery")
    human = _find_last_tool_result(recorder, "ask_human")

    if live is not None:
        if live.get("live") and live.get("source") == "live_mujoco":
            tool_table["run_rollout"]["pass"] = "PASS (live_mujoco)"
        elif live.get("source") in ("mock_replay", "replay_live_trace"):
            tool_table["run_rollout"]["pass"] = "FAIL (not live)"
        elif live.get("ok") is False:
            tool_table["run_rollout"]["pass"] = "FAIL (live execution error)"
        else:
            tool_table["run_rollout"]["pass"] = "FAIL (not live)"
    if compile_result is not None:
        fallback = (compile_result.get("fallback_status") or {}).get("used_fallback")
        if fallback:
            tool_table["compile_instruction"]["pass"] = "PASS (fallback used)"
    if human is not None:
        tool_table["ask_human"]["simulated"] = bool(human.get("simulated"))
        tool_table["ask_human"]["human_study"] = bool(human.get("human_study"))
        if not (human.get("simulated") is True and human.get("human_study") is False):
            tool_table["ask_human"]["pass"] = "FAIL (not labeled simulated)"
    if recovery is not None:
        tool_table["apply_recovery"]["correct_action"] = recovery.get("correct_action")
        tool_table["apply_recovery"]["oracle_action"] = recovery.get("oracle_action")

    external_tokens: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for row in recorder.rows:
        if row.get("event") != "tool_result":
            continue
        tokens = row.get("tokens")
        if isinstance(tokens, dict):
            for key in external_tokens:
                external_tokens[key] += int(tokens.get(key) or 0)

    agent_usage = _usage_dict(result) if result is not None else {}
    called = [tool for tool in expected_tools if tool_table[tool]["called"]]
    not_called = [tool for tool in expected_tools if not tool_table[tool]["called"]]
    tool_order = [row.get("tool") for row in recorder.rows if row.get("event") == "tool_call"]
    tool_errors = [row for row in recorder.rows if row.get("event") == "tool_error"]
    failed_results = [
        {
            "tool": row.get("tool"),
            "error": (row.get("result") or {}).get("error") if isinstance(row.get("result"), dict) else None,
        }
        for row in recorder.rows
        if row.get("event") == "tool_result" and row.get("ok") is False
    ]

    scene = None
    if proposal is not None:
        scene_info = proposal.get("scene") or {}
        scene = {
            "scene_seed": scene_info.get("scene_seed"),
            "held_out_benchmark_seed": scene_info.get("held_out_benchmark_seed"),
            "provenance_kind": (scene_info.get("provenance") or {}).get("kind"),
            "feature_dim": scene_info.get("feature_dim"),
        }

    compile_summary = None
    if compile_result is not None:
        latency = compile_result.get("latency") or {}
        compile_summary = {
            "utterance": (compile_result.get("input") or {}).get("utterance"),
            "fallback_status": compile_result.get("fallback_status"),
            "trust_map": compile_result.get("trust_map"),
            "n_parsed_hints": len(compile_result.get("parsed_hints") or []),
            "tokens": compile_result.get("tokens"),
            "latency_wall_ms": latency.get("wall_ms") if isinstance(latency, dict) else None,
        }

    proposal_summary = None
    if proposal is not None:
        proposal_summary = {
            "tool": proposal.get("tool"),
            "input": proposal.get("input"),
            "scene": scene,
            "top_k": [
                {
                    "rank": candidate.get("rank"),
                    "params_m": candidate.get("params_m"),
                    "score": candidate.get("score"),
                    "joint_pass_prob": candidate.get("joint_pass_prob"),
                }
                for candidate in (proposal.get("top_k") or [])
            ],
            "ranker_consistency": proposal.get("ranker_consistency"),
            "latency": proposal.get("latency"),
        }

    recovery_summary = None
    if recovery is not None:
        recovery_summary = {
            "executed_action": recovery.get("executed_action"),
            "oracle_action": recovery.get("oracle_action"),
            "correct_action": recovery.get("correct_action"),
            "placement_success": recovery.get("placement_success"),
            "body_compliant": recovery.get("body_compliant"),
            "recorded_counterfactual": recovery.get("recorded_counterfactual"),
            "new_physical_execution": recovery.get("new_physical_execution"),
        }

    live_summary = None
    if live is not None:
        live_summary = {
            key: live.get(key)
            for key in (
                "ok",
                "source",
                "requested_source",
                "simulated",
                "live",
                "success",
                "failed_stage",
                "dropped",
                "collided",
                "objective_score",
                "exec_time_sec",
                "max_tilt_rad",
                "pos_error_m",
                "executed_stages",
                "sim_ms",
                "wall_ms",
                "runtime_error",
                "params",
                "seed",
                "variant",
                "trace_path",
                "effective_bounds",
            )
            if key in live
        }

    snapshot = toolbox.snapshot().model_dump(mode="json")

    integration_gaps = [
        (
            f"Observation case {obs.case_id} (seed {obs.seed}, {obs.cause}) is a recorded "
            f"matched-observation case, not runtime scene seed {RUNTIME_SEED}. "
            "get_belief_state/check_registration/request_reacquisition/apply_recovery replay "
            "recorded measurements and recorded counterfactual outcomes; they are not new "
            "physical measurements at the runtime scene."
        ),
        (
            f"The WM proposal scene seed is {WM_SCENE_SEED} (logged held-out benchmark scene), "
            f"while run_rollout uses runtime seed {RUNTIME_SEED}. The executed candidate is a "
            "world-model proposal, not a physics-validated optimum for the runtime scene."
        ),
        (
            "ask_human is a deterministic scripted simulator. Its answer is labeled SIMULATED "
            "and must not be reported as human-participant or HRI data."
        ),
        (
            "One scene, one candidate and one live rollout: this is an integration smoke, not "
            "a sweep and not a statistical result."
        ),
        (
            "compile_instruction/propose_candidates/rank_candidates run in the AutoBio venv "
            "through a JSON-file subprocess bridge. Their tokens/latency are per external call; "
            "agent token usage is the PydanticAI episode total."
        ),
        (
            "Runtime state (effective bounds, trust, stopped flag) is in-process for this "
            "episode only; invoking runtime_tools.py separately would start fresh state."
        ),
    ]
    if compile_summary and (compile_summary.get("fallback_status") or {}).get("used_fallback"):
        integration_gaps.append("The language compile used its deterministic fallback hints, not a successful Qwen structured output.")
    if scene and scene.get("provenance_kind") == "proxy_make_scene_pair":
        integration_gaps.append("The WM proposal scene feature came from the pure-Python proxy, not a logged benchmark wm_scene.")
    if live_summary is not None and not live_summary.get("live"):
        integration_gaps.append("The run_rollout call did not execute live MuJoCo physics.")
    if human is not None:
        integration_gaps.append(
            f"ask_human policy rule={human.get('policy_rule')!r}, confidence={human.get('confidence')}; simulated=True, human_study=False."
        )
    if final_output is not None:
        if recovery is not None and final_output.get("recovery_action") != recovery.get("executed_action"):
            integration_gaps.append(
                "FinalReport.recovery_action "
                f"{final_output.get('recovery_action')!r} does not match the executed "
                f"apply_recovery action {recovery.get('executed_action')!r}."
            )
        if live is not None and final_output.get("rollout_success") is not None:
            if bool(final_output.get("rollout_success")) != bool(live.get("success")):
                integration_gaps.append(
                    "FinalReport.rollout_success does not match the run_rollout result."
                )
        if bool(final_output.get("stopped")) != bool(snapshot.get("stopped")):
            integration_gaps.append(
                "FinalReport.stopped does not match the RuntimeToolbox stopped state."
            )

    hash_paths = {
        "full_agent.py": BASE / "full_agent.py",
        "observation_tools.py": BASE / "observation_tools.py",
        "compile_rank_bridge.py": BASE / "compile_rank_bridge.py",
        "runtime_tools.py": RUNTIME_TOOLS,
        "rollout_worker.py": ROLLOUT_WORKER,
        "compile_rank_tools.py": COMPILE_RANK_TOOLS,
        "stage_wm_portable.json": STAGE_WM,
        "protocol.py": REPO_ROOT / "src" / "webar_bbo" / "protocol.py",
    }
    hashes = {label: sha256_file(path) for label, path in hash_paths.items()}
    hash_path_strings = {label: str(path) for label, path in hash_paths.items()}

    return {
        "episode_id": f"full_tool_smoke_{uuid.uuid4().hex[:8]}",
        "started_utc": started_utc,
        "ended_utc": utc_now(),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "status": "PASS" if error is None and final_output is not None else "FAIL",
        "error": error,
        "scene": {
            "runtime_seed": RUNTIME_SEED,
            "runtime_variant": RUNTIME_VARIANT,
            "wm_scene_seed": WM_SCENE_SEED,
            "observation_case": obs.metadata(),
        },
        "agent": {
            "framework": "pydantic_ai",
            "model": QWEN_MODEL,
            "base_url": QWEN_BASE_URL,
            "usage": agent_usage,
            "final_output": final_output,
        },
        "tools": {
            "expected": expected_tools,
            "called": called,
            "not_called": not_called,
            "order": tool_order,
            "table": tool_table,
        },
        "compile": compile_summary,
        "proposal": proposal_summary,
        "live_rollout": live_summary,
        "recovery": recovery_summary,
        "human_simulation": (
            {
                "question": human.get("question"),
                "answer": human.get("answer"),
                "policy_rule": human.get("policy_rule"),
                "confidence": human.get("confidence"),
                "simulated": human.get("simulated"),
                "human_study": human.get("human_study"),
                "disclaimer": human.get("disclaimer"),
            }
            if human is not None
            else None
        ),
        "external_tokens": external_tokens,
        "state": {
            "budgets": state,
            "runtime_snapshot": snapshot,
            "compile_rank_bridge_calls": [
                {
                    "mode": call.get("subprocess", {}).get("mode"),
                    "ok": call.get("ok"),
                    "wall_ms": call.get("subprocess", {}).get("wall_ms"),
                    "returncode": call.get("subprocess", {}).get("returncode"),
                }
                for call in client.calls
            ],
        },
        "errors": {
            "tool_exceptions": [
                {"tool": row.get("tool"), "error": row.get("error"), "traceback": row.get("traceback")}
                for row in tool_errors
            ],
            "ok_false_results": failed_results,
        },
        "integration_gaps": integration_gaps,
        "sha256": hashes,
        "sha256_paths": hash_path_strings,
    }


def _render_report(summary: dict[str, Any]) -> str:
    tools = summary["tools"]
    lines: list[str] = []
    lines.append("# Full-tool PydanticAI agent smoke")
    lines.append("")
    lines.append(f"Date: {summary['ended_utc']}. Scope: one scene / one candidate / one live rollout.")
    lines.append("")
    lines.append(f"**Overall status:** {summary['status']}")
    if summary.get("error"):
        lines.append("")
        lines.append(f"**Error:** `{summary['error']}`")
    lines.append("")
    lines.append("## What was called")
    lines.append("")
    lines.append(f"Called ({len(tools['called'])}): " + ", ".join(f"`{tool}`" for tool in tools["called"]))
    lines.append("")
    lines.append(f"Not called ({len(tools['not_called'])}): " + (", ".join(f"`{tool}`" for tool in tools["not_called"]) or "none"))
    lines.append("")
    lines.append("Call order: " + " -> ".join(f"`{tool}`" for tool in tools["order"]))
    lines.append("")
    lines.append("## Pass/fail per tool")
    lines.append("")
    lines.append("| Tool | Called | Calls | Pass | Latency (ms) | Tokens | Note |")
    lines.append("|---|---:|---:|---|---:|---|---|")
    for tool in tools["expected"]:
        row = tools["table"][tool]
        tokens = row.get("tokens")
        token_text = ""
        if isinstance(tokens, list) and tokens:
            first = tokens[0] if isinstance(tokens[0], dict) else {}
            token_text = f"{first.get('prompt_tokens', '?')}/{first.get('completion_tokens', '?')}"
        note = row.get("last_error") or ""
        if tool == "run_rollout" and row.get("called"):
            note = note or row.get("pass", "")
        if tool == "ask_human" and row.get("called"):
            note = f"simulated={row.get('simulated')}, human_study={row.get('human_study')}"
        if tool == "apply_recovery" and row.get("called"):
            note = f"correct={row.get('correct_action')} (oracle={row.get('oracle_action')})"
        lines.append(
            f"| `{tool}` | {row.get('called')} | {row.get('calls', 0)} | {row.get('pass')} | "
            f"{row.get('latency_ms', '')} | {token_text} | {note} |"
        )
    lines.append("")
    lines.append("## Language compile")
    lines.append("")
    compile_info = summary.get("compile")
    if compile_info:
        lines.append(f"- Utterance: {compile_info.get('utterance')!r}")
        lines.append(f"- Parsed hints: {compile_info.get('n_parsed_hints')}")
        lines.append(f"- Trust map: `{json.dumps(compile_info.get('trust_map'), sort_keys=True)}`")
        lines.append(f"- Fallback status: `{json.dumps(compile_info.get('fallback_status'), sort_keys=True)}`")
        lines.append(f"- Tokens: `{json.dumps(compile_info.get('tokens'), sort_keys=True)}`")
        lines.append(f"- Wall time: {compile_info.get('latency_wall_ms')} ms")
    else:
        lines.append("Not called.")
    lines.append("")
    lines.append("## World-model proposal")
    lines.append("")
    proposal = summary.get("proposal")
    if proposal:
        lines.append(f"- Tool: `{proposal.get('tool')}`")
        lines.append(f"- Scene: `{json.dumps(proposal.get('scene'), sort_keys=True)}`")
        lines.append(f"- Ranker consistency: `{json.dumps(proposal.get('ranker_consistency'), sort_keys=True)}`")
        lines.append("")
        lines.append("| Rank | Params | Score | Joint pass prob |")
        lines.append("|---:|---|---:|---:|")
        for candidate in proposal.get("top_k") or []:
            lines.append(
                f"| {candidate.get('rank')} | `{json.dumps(candidate.get('params_m'), sort_keys=True)}` | "
                f"{candidate.get('score')} | {candidate.get('joint_pass_prob')} |"
            )
    else:
        lines.append("Not called.")
    lines.append("")
    lines.append("## Live rollout")
    lines.append("")
    live = summary.get("live_rollout")
    if live:
        lines.append("```json")
        lines.append(json.dumps(live, indent=2, sort_keys=True))
        lines.append("```")
    else:
        lines.append("Not called.")
    lines.append("")
    lines.append("## Observation, recovery and simulated human")
    lines.append("")
    obs = summary["scene"]["observation_case"]
    lines.append(f"- Observation case: `{obs['case_id']}` (seed {obs['seed']}, {obs['cause']}, stratum {obs.get('stratum')}).")
    lines.append(f"- Recorded oracle: `{obs['oracle_action']}`; deterministic rule: `{obs['rule_action']}`.")
    if summary.get("recovery"):
        lines.append(f"- apply_recovery: `{json.dumps(summary['recovery'], sort_keys=True)}`")
    else:
        lines.append("- apply_recovery: not called.")
    if summary.get("human_simulation"):
        human = summary["human_simulation"]
        lines.append(f"- ask_human (SIMULATED): question={human.get('question')!r}; answer={human.get('answer')!r}; rule={human.get('policy_rule')!r}; confidence={human.get('confidence')}.")
    else:
        lines.append("- ask_human: not called.")
    lines.append("")
    lines.append("## Token and latency accounting")
    lines.append("")
    lines.append(f"- Agent usage: `{json.dumps(summary['agent'].get('usage'), sort_keys=True)}`")
    lines.append(f"- External compile/propose tokens: `{json.dumps(summary.get('external_tokens'), sort_keys=True)}`")
    lines.append(f"- Episode wall time: {summary.get('wall_seconds')} s")
    lines.append("")
    lines.append("## Final structured output")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(summary["agent"].get("final_output"), indent=2, sort_keys=True))
    lines.append("```")
    lines.append("")
    lines.append("## Integration gaps and limitations")
    lines.append("")
    for gap in summary.get("integration_gaps", []):
        lines.append(f"- {gap}")
    if summary.get("errors", {}).get("tool_exceptions"):
        lines.append("")
        lines.append("Tool exceptions:")
        for row in summary["errors"]["tool_exceptions"]:
            lines.append(f"- `{row.get('tool')}`: {row.get('error')}")
    if summary.get("errors", {}).get("ok_false_results"):
        lines.append("")
        lines.append("Tool results with ok=false:")
        for row in summary["errors"]["ok_false_results"]:
            lines.append(f"- `{row.get('tool')}`: {row.get('error')}")
    lines.append("")
    lines.append("## Artifacts and SHA-256")
    lines.append("")
    for name, digest in summary.get("sha256", {}).items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.append("")
    lines.append(f"- Trace: `{TRACE_PATH}`")
    lines.append(f"- Episodes: `{EPISODES_PATH}`")
    lines.append(f"- Summary: `{SUMMARY_PATH}`")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    started_utc = utc_now()
    REQUESTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    runtime_dir = BASE / "runtime_state" / f"run_{stamp}_{uuid.uuid4().hex[:6]}"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    recorder = Recorder(TRACE_PATH)
    obs = ObservationCase.load(seed=args.obs_seed, cause=args.obs_cause)
    client = CompileRankClient(AUTOBIO_PYTHON, BRIDGE, REQUESTS_DIR)
    toolbox = rt.RuntimeToolbox(runtime_dir=runtime_dir, repo_root=REPO_ROOT)

    key = QWEN_KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"Qwen key file is empty: {QWEN_KEY_FILE}")
    model = OpenAIChatModel(
        QWEN_MODEL,
        provider=OpenAIProvider(base_url=QWEN_BASE_URL, api_key=key),
    )
    agent, state = build_agent(model, recorder, obs, client, toolbox)

    expected_tools = [
        "get_belief_state",
        "get_telemetry",
        "query_world_model",
        "get_history",
        "check_registration",
        "request_reacquisition",
        "fallback_recovery",
        "compile_instruction",
        "propose_candidates",
        "rank_candidates",
        "set_stage_bounds",
        "set_trust",
        "ask_human",
        "run_rollout",
        "apply_recovery",
        "stop",
    ]

    recorder.emit(
        "episode_start",
        episode="full_tool_smoke",
        model=QWEN_MODEL,
        base_url=QWEN_BASE_URL,
        runtime_seed=args.runtime_seed,
        runtime_variant=args.runtime_variant,
        wm_scene_seed=args.wm_scene_seed,
        observation_case=obs.metadata(),
        utterance=args.utterance,
        runtime_dir=str(runtime_dir),
        tool_surface=expected_tools,
    )

    user_prompt = (
        f"Run the one-scene full-tool smoke now. Runtime scene seed {args.runtime_seed} "
        f"({args.runtime_variant}); WM proposal scene seed {args.wm_scene_seed}; "
        f"observation case {obs.case_id}. Operator utterance: {args.utterance!r}. "
        "Follow the mission, finish by calling stop, then return the FinalReport."
    )

    result = None
    final_output: dict[str, Any] | None = None
    error: str | None = None
    messages: list[dict[str, Any]] = []
    try:
        result = agent.run_sync(user_prompt)
        output = result.output
        final_output = output.model_dump(mode="json") if isinstance(output, BaseModel) else {"output": str(output)}
        messages = _message_summary(result)
        recorder.emit("agent_output", output=final_output)
    except Exception as exc:  # noqa: BLE001 - smoke must persist a failure report
        error = f"{type(exc).__name__}: {exc}"
        recorder.emit("agent_error", error=error, traceback=traceback.format_exc())

    summary = _build_summary(
        started_utc=started_utc,
        started=started,
        result=result,
        final_output=final_output,
        error=error,
        recorder=recorder,
        obs=obs,
        state=state,
        toolbox=toolbox,
        client=client,
        expected_tools=expected_tools,
    )
    summary["messages"] = messages
    summary["runtime_dir"] = str(runtime_dir)
    summary["user_prompt"] = user_prompt

    episode = {
        "episode_id": summary["episode_id"],
        "status": summary["status"],
        "started_utc": summary["started_utc"],
        "ended_utc": summary["ended_utc"],
        "wall_seconds": summary["wall_seconds"],
        "scene": summary["scene"],
        "agent_usage": summary["agent"]["usage"],
        "final_output": final_output,
        "tools": summary["tools"],
        "live_rollout": summary["live_rollout"],
        "recovery": summary["recovery"],
        "errors": summary["errors"],
        "integration_gaps": summary["integration_gaps"],
        "messages": messages,
    }
    EPISODES_PATH.write_text(json.dumps(episode, ensure_ascii=False) + "\n", encoding="utf-8")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    REPORT_PATH.write_text(_render_report(summary), encoding="utf-8")
    SHA_PATH.write_text(
        "\n".join(
            f"{digest}  {summary['sha256_paths'][name]}"
            for name, digest in summary["sha256"].items()
        )
        + "\n",
        encoding="utf-8",
    )
    recorder.emit("episode_end", status=summary["status"], error=error, summary_path=str(SUMMARY_PATH))
    print(json.dumps(
        {
            "status": summary["status"],
            "error": error,
            "called": summary["tools"]["called"],
            "not_called": summary["tools"]["not_called"],
            "live": (summary.get("live_rollout") or {}).get("live"),
            "rollout_success": (summary.get("live_rollout") or {}).get("success"),
            "wall_seconds": summary["wall_seconds"],
            "summary": str(SUMMARY_PATH),
            "report": str(REPORT_PATH),
        },
        indent=2,
    ))
    return 0 if summary["status"] == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-seed", type=int, default=RUNTIME_SEED)
    parser.add_argument("--runtime-variant", choices=("nominal", "cluttered_wet"), default=RUNTIME_VARIANT)
    parser.add_argument("--wm-scene-seed", type=int, default=WM_SCENE_SEED)
    parser.add_argument("--obs-seed", type=int, default=OBS_SEED)
    parser.add_argument("--obs-cause", choices=("true_drift", "wrong_click"), default=OBS_CAUSE)
    parser.add_argument("--utterance", default=OPERATOR_UTTERANCE)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
