#!/usr/bin/env python3
"""Two smoke-tested agent tools for the WebAR BBO Stage III stack.

1. ``compile_instruction(utterance, click_grasp_height_m)``
   Wraps ``webar_bbo.stage_iii_agent.SemLangCompiler`` against the live
   OpenAI-compatible Qwen endpoint and returns the raw structured output,
   normalized hints, stage trust map, fallback telemetry, tokens and latency.

2. ``rank_candidates(scene_seed, top_k)`` / ``propose_candidates(...)``
   Loads the portable 4-stage world-model checkpoint used by
   ``paper/revision_20261126/tools/eval_recovery_v2_overlapping.py``, builds a
   held-out scene feature (logged benchmark scene by default, pure-Python
   proxy fallback), samples the same candidate pool as the benchmark's t=1
   explore step with ``sample_candidates``, ranks it with
   ``_rank_candidates_trust_weighted``, and returns the top-k 7D candidates
   with predicted pass/fail probabilities and the exact ranking score.

No MuJoCo simulation is started.  The repo is treated as read-only; all
outputs go under the ``--out-dir`` passed on the command line (default
``/tmp/webar_full_tools/compile_rank``).

Typical usage::

    PYTHONPATH=src:scripts third_party/.venv_autobio/bin/python \
        /tmp/webar_full_tools/compile_rank/compile_rank_tools.py smoke

    PYTHONPATH=src:scripts third_party/.venv_autobio/bin/python \
        /tmp/webar_full_tools/compile_rank/compile_rank_tools.py compile \
        --utterance "do not skim low over the divider" --click-grasp-height-m 0.110

    PYTHONPATH=src:scripts third_party/.venv_autobio/bin/python \
        /tmp/webar_full_tools/compile_rank/compile_rank_tools.py rank \
        --scene-seed 300 --top-k 8
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Sequence

DEFAULT_REPO_ROOT = Path("/home/yimo/Proj/My/VR-webAR")
DEFAULT_BASE_URL = "http://100.64.0.64:8001/v1"
DEFAULT_MODEL = "qwen38"
DEFAULT_API_KEY_FILE = Path("/tmp/webar_agent_spike/qwen38.key")
DEFAULT_OUT_DIR = Path("/tmp/webar_full_tools/compile_rank")
DEFAULT_STAGE_WM = (
    DEFAULT_REPO_ROOT
    / "experiments"
    / "stage_ii_virtual_space"
    / "models"
    / "stage_wm_portable.json"
)
DEFAULT_BENCHMARK_EPISODES = (
    DEFAULT_REPO_ROOT
    / "experiments"
    / "recovery_action_selection"
    / "revision_20261128_v2_overlapping"
    / "episodes.jsonl"
)

_TOOL_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_repo_paths(repo_root: str | Path) -> Path:
    root = Path(repo_root).resolve()
    for relative in ("src", "scripts", "paper/revision_20261126/tools"):
        candidate = str(root / relative)
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    return root


def _require_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def _jsonable(value: Any) -> Any:
    """Best-effort conversion for enums / tuples / numpy scalars in tool output."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value") and isinstance(getattr(value, "value"), str):
        return value.value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


class RecordingTransport:
    """Drop-in ``_QwenJsonClient`` transport that records raw HTTP exchanges."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def __call__(
        self,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        attempt: dict[str, Any] = {
            "url": url,
            "model": body.get("model"),
            "seed": body.get("seed"),
            "temperature": body.get("temperature"),
            "max_tokens": body.get("max_tokens"),
        }
        try:
            request = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=True).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw_text = response.read().decode("utf-8", errors="replace")
                attempt["http_status"] = int(getattr(response, "status", 200))
            attempt["elapsed_ms"] = round(1000.0 * (time.perf_counter() - started), 2)
            attempt["response_text"] = raw_text
            parsed = json.loads(raw_text)
            attempt["response"] = parsed
            choice = (parsed.get("choices") or [{}])[0]
            attempt["finish_reason"] = choice.get("finish_reason")
            attempt["usage"] = parsed.get("usage")
            attempt["assistant_content_raw"] = (choice.get("message") or {}).get("content")
            self.records.append(attempt)
            return parsed
        except Exception as exc:  # noqa: BLE001 - recorded then re-raised for client retry
            attempt["elapsed_ms"] = round(1000.0 * (time.perf_counter() - started), 2)
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            self.records.append(attempt)
            raise


# ---------------------------------------------------------------------------
# Tool 1: compile_instruction
# ---------------------------------------------------------------------------

def compile_instruction(
    utterance: str,
    click_grasp_height_m: float = 0.110,
    *,
    repo_root: str | Path = DEFAULT_REPO_ROOT,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key_file: str | Path = DEFAULT_API_KEY_FILE,
    seed: int = 811,
    timeout_sec: float = 120.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Compile one free-form operator utterance into 7D hints, bounds and WM trust.

    Returns a JSON-safe bundle.  A transport-level failure is *not* raised:
    ``SemLangCompiler`` falls back to default weak-click hints, and the bundle
    reports ``fallback_status.used_fallback`` plus the attempted HTTP errors.
    """
    utterance = str(utterance).strip()
    if not utterance:
        raise ValueError("utterance must be a non-empty string")
    if not math.isfinite(float(click_grasp_height_m)):
        raise ValueError("click_grasp_height_m must be finite")

    _ensure_repo_paths(repo_root)
    from webar_bbo.stage_iii_agent import SemLangCompiler

    key = (api_key or "").strip()
    key_source: str
    if key:
        key_source = "argument"
    else:
        key_path = _require_file(api_key_file, "Qwen API key file")
        key = key_path.read_text(encoding="utf-8").strip()
        key_source = str(key_path)
    if not key:
        raise ValueError(f"Qwen API key file is empty: {api_key_file}")

    recorder = RecordingTransport()
    compiler = SemLangCompiler(
        base_urls=(base_url,),
        model=model,
        api_key=key,
        seed=int(seed),
        timeout_sec=float(timeout_sec),
        transport=recorder,
    )
    started = time.perf_counter()
    hints, trust_map, meta = compiler.compile(
        utterance,
        click_grasp_height_m=float(click_grasp_height_m),
    )
    wall_ms = round(1000.0 * (time.perf_counter() - started), 2)
    stats = compiler.client.stats()

    successful = [rec for rec in recorder.records if "assistant_content_raw" in rec]
    last = successful[-1] if successful else (recorder.records[-1] if recorder.records else {})
    content_raw = last.get("assistant_content_raw")
    raw_structured: Any = None
    if isinstance(content_raw, str) and content_raw.strip():
        try:
            raw_structured = json.loads(content_raw)
        except json.JSONDecodeError:
            raw_structured = None

    fallback_reason = ""
    if meta.get("_used_fallback"):
        fallback_reason = str(meta.get("rationale") or meta.get("interpreted_conditions") or "")

    return {
        "tool": "compile_instruction",
        "schema_version": _TOOL_SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "input": {
            "utterance": utterance,
            "click_grasp_height_m": round(float(click_grasp_height_m), 6),
        },
        "backend": {
            "base_url": base_url,
            "model": model,
            "seed": int(seed),
            "timeout_sec": float(timeout_sec),
            "api_key_source": key_source,
            "api_key_included": False,
        },
        "raw_structured_output": _jsonable(raw_structured),
        "assistant_content_raw": content_raw,
        "request": {
            "url": last.get("url"),
            "model": last.get("model"),
            "seed": last.get("seed"),
            "temperature": last.get("temperature"),
            "max_tokens": last.get("max_tokens"),
            "finish_reason": last.get("finish_reason"),
        },
        "http_attempts": [
            {
                key_name: rec.get(key_name)
                for key_name in (
                    "url",
                    "model",
                    "seed",
                    "http_status",
                    "elapsed_ms",
                    "finish_reason",
                    "usage",
                    "error",
                )
                if key_name in rec
            }
            for rec in recorder.records
        ],
        "parsed_hints": [hint.to_dict() for hint in hints],
        "trust_map": {stage.value: float(value) for stage, value in trust_map.items()},
        "fallback_status": {
            "used_fallback": bool(meta.get("_used_fallback")),
            "downgraded": bool(meta.get("_downgraded")),
            "fallback_reason": fallback_reason,
            "api_error_count": int(stats.get("api_error_count", 0)),
            "fallback_count": int(stats.get("fallback_count", 0)),
            "call_succeeded": bool(successful) and not bool(meta.get("_used_fallback")),
        },
        "tokens": {
            "prompt_tokens": int(stats.get("prompt_tokens", 0)),
            "completion_tokens": int(stats.get("completion_tokens", 0)),
            "total_tokens": int(stats.get("prompt_tokens", 0)) + int(stats.get("completion_tokens", 0)),
        },
        "latency": {
            "wall_ms": wall_ms,
            "client_per_call": stats.get("per_decision", []),
        },
        "client_stats": stats,
        "normalized_result": _jsonable(meta),
    }


# ---------------------------------------------------------------------------
# Tool 2: scene feature + rank_candidates / propose_candidates
# ---------------------------------------------------------------------------

def _load_benchmark_module(repo_root: str | Path) -> Any:
    _ensure_repo_paths(repo_root)
    import eval_recovery_v2_overlapping as benchmark  # noqa: PLC0415

    return benchmark


def _find_logged_benchmark_episode(
    episodes_path: str | Path | None,
    scene_seed: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return the first logged episode with a ``wm_scene`` for ``scene_seed``."""
    meta: dict[str, Any] = {
        "requested_path": str(episodes_path) if episodes_path else None,
        "status": "not_requested",
    }
    if episodes_path is None:
        return None, meta
    path = Path(episodes_path).expanduser()
    if not path.is_file():
        meta["status"] = "not_found"
        return None, meta
    meta.update({"status": "searched", "path": str(path.resolve()), "sha256": _sha256_file(path)})
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(record.get("env_seed", -1)) != int(scene_seed):
                continue
            if not isinstance(record.get("wm_scene"), dict):
                continue
            meta.update(
                {
                    "status": "found",
                    "record_regime": record.get("regime"),
                    "record_arm": record.get("arm"),
                    "record_condition_key": record.get("condition_key"),
                }
            )
            return record, meta
    meta["status"] = "seed_not_found"
    return None, meta


def _build_scene(
    scene_seed: int,
    *,
    repo_root: str | Path,
    scene_source: str,
    benchmark_episodes: str | Path | None,
) -> tuple[Any, dict[str, Any]]:
    """Build a ``VirtualSceneSpec`` for the world model and provenance metadata."""
    _ensure_repo_paths(repo_root)
    from webar_bbo.virtual_space import VirtualSceneSpec

    source = str(scene_source).lower()
    if source not in ("auto", "logged", "proxy"):
        raise ValueError("scene_source must be one of: auto, logged, proxy")

    logged_record: dict[str, Any] | None = None
    logged_meta: dict[str, Any] = {"status": "not_requested"}
    spec: Any = None
    kind = ""

    if source in ("auto", "logged"):
        logged_record, logged_meta = _find_logged_benchmark_episode(benchmark_episodes, scene_seed)
        if logged_record is not None:
            spec = VirtualSceneSpec.from_dict(logged_record["wm_scene"])
            kind = "logged_benchmark_episode"
        elif source == "logged":
            raise FileNotFoundError(
                "No logged benchmark episode with wm_scene for env_seed="
                f"{scene_seed} in {benchmark_episodes}"
            )

    proxy_note = None
    if spec is None:
        from eval_stage_iii_agentic import _make_scene_pair

        _, proxy_spec = _make_scene_pair(
            int(scene_seed),
            barrier_h=0.164,
            mass_scale=6.0,
            friction=0.14,
        )
        spec = proxy_spec
        kind = "proxy_make_scene_pair"

    # Always compute the pure-Python proxy for comparison when a log was used.
    if kind == "logged_benchmark_episode":
        from eval_stage_iii_agentic import _make_scene_pair

        _, proxy_spec = _make_scene_pair(
            int(scene_seed),
            barrier_h=0.164,
            mass_scale=6.0,
            friction=0.14,
        )
        proxy_feature = proxy_spec.feature_vector()
        current_feature = spec.feature_vector()
        proxy_note = {
            "proxy_source_pos_m": list(proxy_spec.source_pos_m),
            "proxy_target_pos_m": list(proxy_spec.target_pos_m),
            "proxy_feature": proxy_feature,
            "feature_l2_delta_vs_proxy": round(
                math.sqrt(sum((a - b) ** 2 for a, b in zip(current_feature, proxy_feature))),
                6,
            ),
            "note": (
                "Logged wm_scene contains the MuJoCo-synced slot coordinates used by the "
                "benchmark; the proxy uses estimate_slot_positions_from_seed and is less faithful."
            ),
        }

    provenance = {
        "kind": kind,
        "scene_source_requested": source,
        "logged_episode": logged_meta,
        "proxy_comparison": proxy_note,
    }
    return spec, provenance


def _resolve_trust_map(trust_override: dict[str, Any] | None, StageName: Any) -> dict[Any, float]:
    trust: dict[Any, float] = {}
    for stage in StageName:
        value = 1.0
        if trust_override:
            try:
                value = float(trust_override.get(stage.value, trust_override.get(stage, 1.0)))
            except (TypeError, ValueError):
                value = 1.0
        if not math.isfinite(value):
            value = 1.0
        trust[stage] = round(max(0.1, min(1.0, value)), 4)
    return trust


def _score_candidate(
    unit_vector: Sequence[float],
    prediction: Any,
    *,
    valid_hints: Sequence[Any],
    trust: dict[Any, float],
    StageName: Any,
    prior_weight_at_point: Any,
    beta_decay: float,
    has_feasible: bool,
) -> float:
    """Exact copy of the scoring branch in ``_rank_candidates_trust_weighted``."""
    mean_trust = sum(trust.get(stage, 1.0) for stage in StageName) / 4.0
    if valid_hints:
        prior_weight = prior_weight_at_point(list(unit_vector), list(valid_hints)) ** beta_decay
    else:
        prior_weight = 1.0
    effective_joint = 1.0
    for stage in StageName:
        tau = trust.get(stage, 1.0)
        effective_p = tau * prediction.stage_pof[stage.value] + (1.0 - tau) * 0.5
        effective_joint *= effective_p
    if not has_feasible:
        return (
            effective_joint * (0.35 + 0.65 * prior_weight)
            + 0.08 * mean_trust * max(-1.0, min(1.0, prediction.objective_mean))
            - 0.15 * prediction.epistemic_std
            + (1.0 - mean_trust) * 0.12 * prior_weight
        )
    return (
        max(0.05, 1.0 + prediction.objective_mean) * effective_joint * prior_weight
        + 0.15 * prediction.objective_std
    )


def rank_candidates(
    scene_seed: int,
    top_k: int = 8,
    *,
    repo_root: str | Path = DEFAULT_REPO_ROOT,
    stage_wm_path: str | Path = DEFAULT_STAGE_WM,
    regime: str = "true_drift",
    n_samples: int = 512,
    sample_seed: int | None = None,
    scene_source: str = "auto",
    benchmark_episodes: str | Path | None = DEFAULT_BENCHMARK_EPISODES,
    extra_hints: Sequence[Any] | None = None,
    trust_override: dict[str, Any] | None = None,
    beta_decay: float = 1.0,
    has_feasible: bool = False,
) -> dict[str, Any]:
    """Rank 7D candidates with the portable Stage WM only (no MuJoCo rollouts).

    The default search mirrors the benchmark's t=1 explore step: benchmark
    initial hints for ``regime``, ``sample_candidates(512, ...)`` with the
    episode seed ``40000 + regime_index * 1000 + scene_seed`` and
    ``_rank_candidates_trust_weighted(beta_decay=1.0, has_feasible=False)``.
    """
    if int(scene_seed) < 0:
        raise ValueError("scene_seed must be >= 0")
    if int(top_k) < 1:
        raise ValueError("top_k must be >= 1")
    if int(n_samples) < 1:
        raise ValueError("n_samples must be >= 1")

    started = time.perf_counter()
    _ensure_repo_paths(repo_root)
    from webar_bbo.gp_bo import sample_candidates
    from webar_bbo.optimizers import _seed_center_from_hints
    from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES, StageName
    from webar_bbo.spatial_guidance import (
        compile_webar_hints_to_prior,
        prior_weight_at_point,
    )
    from webar_bbo.stage_iii_agent import _rank_candidates_trust_weighted
    from webar_bbo.world_model import PortableStageWorldModel

    benchmark = _load_benchmark_module(repo_root)
    if regime not in benchmark.REGIMES:
        raise ValueError(f"regime must be one of {list(benchmark.REGIMES)}, got {regime!r}")

    stage_wm_file = _require_file(stage_wm_path, "portable Stage WM checkpoint")
    world_model = PortableStageWorldModel.from_json_file(stage_wm_file)

    scene_spec, scene_provenance = _build_scene(
        int(scene_seed),
        repo_root=repo_root,
        scene_source=scene_source,
        benchmark_episodes=benchmark_episodes,
    )
    scene_feature = scene_spec.feature_vector()

    base_hints = list(benchmark._make_initial_hints(regime))
    all_hints = base_hints + list(extra_hints or [])
    compiled_bounds, valid_hints = compile_webar_hints_to_prior(
        all_hints,
        min_confidence_for_hard_bounds=0.35,
    )
    seed_center = _seed_center_from_hints(valid_hints)
    trust = _resolve_trust_map(trust_override, StageName)

    if sample_seed is None:
        regime_index = benchmark.REGIMES.index(regime)
        sample_seed = 40000 + regime_index * 1000 + int(scene_seed)
    rng = random.Random(int(sample_seed))
    pool = sample_candidates(
        int(n_samples),
        len(PARAM_NAMES),
        rng,
        bounds_dict=compiled_bounds,
        local_centers=[seed_center] if seed_center is not None else None,
    )

    ranked_vectors, ranked_predictions = _rank_candidates_trust_weighted(
        world_model,
        scene_feature,
        pool,
        valid_hints,
        trust,
        beta_decay=float(beta_decay),
        has_feasible=bool(has_feasible),
        top_k=int(top_k),
    )

    # Recompute scores over the full pool and verify the ranker's top-k is exact.
    all_predictions = world_model.predict_batch(scene_feature, pool)
    all_scores = [
        _score_candidate(
            unit_vector,
            prediction,
            valid_hints=valid_hints,
            trust=trust,
            StageName=StageName,
            prior_weight_at_point=prior_weight_at_point,
            beta_decay=float(beta_decay),
            has_feasible=bool(has_feasible),
        )
        for unit_vector, prediction in zip(pool, all_predictions)
    ]
    order = sorted(range(len(pool)), key=lambda index: all_scores[index], reverse=True)[: len(ranked_vectors)]
    recomputed_vectors = [pool[index] for index in order]
    top_k_vectors_match = len(recomputed_vectors) == len(ranked_vectors) and all(
        list(a) == list(b) for a, b in zip(recomputed_vectors, ranked_vectors)
    )
    returned_scores = [
        _score_candidate(
            unit_vector,
            prediction,
            valid_hints=valid_hints,
            trust=trust,
            StageName=StageName,
            prior_weight_at_point=prior_weight_at_point,
            beta_decay=float(beta_decay),
            has_feasible=bool(has_feasible),
        )
        for unit_vector, prediction in zip(ranked_vectors, ranked_predictions)
    ]
    max_score_delta = 0.0
    predictions_match = len(ranked_predictions) == len(order)
    for rank_index, (ranked_prediction, pool_index) in enumerate(zip(ranked_predictions, order)):
        this_delta = abs(returned_scores[rank_index] - all_scores[pool_index])
        max_score_delta = max(max_score_delta, this_delta)
        if abs(ranked_prediction.joint_pof - all_predictions[pool_index].joint_pof) > 1e-9:
            predictions_match = False
    scores_non_increasing = all(
        returned_scores[i] >= returned_scores[i + 1] - 1e-12
        for i in range(len(returned_scores) - 1)
    )

    candidates: list[dict[str, Any]] = []
    for rank_index, (unit_vector, prediction) in enumerate(zip(ranked_vectors, ranked_predictions), start=1):
        params = {}
        for param_name, unit_value in zip(PARAM_NAMES, unit_vector):
            low, high = PARAM_BOUNDS[param_name]
            params[param_name] = round(low + float(unit_value) * (high - low), 6)
        stage_pass = {stage.value: round(float(prediction.stage_pof[stage.value]), 6) for stage in StageName}
        candidates.append(
            {
                "rank": rank_index,
                "unit_vector_7d": [round(float(value), 6) for value in unit_vector],
                "params_m": params,
                "score": round(float(returned_scores[rank_index - 1]), 8),
                "joint_pass_prob": round(float(prediction.joint_pof), 6),
                "joint_fail_prob": round(1.0 - float(prediction.joint_pof), 6),
                "stage_pass_prob": stage_pass,
                "stage_fail_prob": {key: round(1.0 - value, 6) for key, value in stage_pass.items()},
                "predicted_objective_mean": round(float(prediction.objective_mean), 6),
                "predicted_objective_std": round(float(prediction.objective_std), 6),
                "epistemic_std": round(float(prediction.epistemic_std), 6),
                "stage_margin_mean": {
                    key: round(float(value), 6) for key, value in prediction.stage_margin_mean.items()
                },
                "stage_margin_std": {
                    key: round(float(value), 6) for key, value in prediction.stage_margin_std.items()
                },
                "telemetry_prediction": {
                    key: round(float(value), 4) for key, value in prediction.tele_pred.items()
                },
            }
        )

    wall_ms = round(1000.0 * (time.perf_counter() - started), 2)
    return {
        "tool": "rank_candidates",
        "schema_version": _TOOL_SCHEMA_VERSION,
        "created_utc": _utc_now(),
        "input": {
            "scene_seed": int(scene_seed),
            "top_k": int(top_k),
            "regime": regime,
            "n_samples": int(n_samples),
            "sample_seed": int(sample_seed),
            "scene_source": scene_source,
            "beta_decay": float(beta_decay),
            "has_feasible": bool(has_feasible),
        },
        "world_model": {
            "path": str(stage_wm_file),
            "sha256": _sha256_file(stage_wm_file),
            "model_type": world_model.model_type,
            "n_ensemble_members": len(world_model.members),
            "meta": _jsonable(world_model.meta),
        },
        "scene": {
            "scene_seed": int(scene_seed),
            "held_out_benchmark_seed": int(scene_seed) in set(benchmark.DEFAULT_SEEDS),
            "feature_20d": scene_feature,
            "feature_dim": len(scene_feature),
            "source_pos_m": list(scene_spec.source_pos_m),
            "target_pos_m": list(scene_spec.target_pos_m),
            "barrier_height_m": float(scene_spec.barrier.height_m),
            "tube_mass_scale": float(scene_spec.tube.mass_scale),
            "tube_friction": float(scene_spec.tube.friction),
            "spec": scene_spec.to_dict(),
            "provenance": scene_provenance,
        },
        "search": {
            "hint_source": f"benchmark._make_initial_hints({regime!r})"
            + (f" + {len(extra_hints)} extra hint(s)" if extra_hints else ""),
            "hints": [hint.to_dict() for hint in all_hints],
            "effective_bounds": {
                key: [round(float(value[0]), 6), round(float(value[1]), 6)]
                for key, value in compiled_bounds.items()
            },
            "seed_center_unit_7d": (
                [round(float(value), 6) for value in seed_center] if seed_center is not None else None
            ),
            "trust_map": {stage.value: float(value) for stage, value in trust.items()},
        },
        "top_k": candidates,
        "ranker_consistency": {
            "top_k_unit_vectors_match_recomputed_top_k": bool(top_k_vectors_match),
            "returned_predictions_match_full_pool_batch": bool(predictions_match),
            "recomputed_scores_non_increasing": bool(scores_non_increasing),
            "max_abs_score_delta": round(float(max_score_delta), 12),
            "score_formula": (
                "_rank_candidates_trust_weighted branch "
                f"has_feasible={bool(has_feasible)} recomputed verbatim"
            ),
        },
        "probability_semantics": {
            "joint_pass_prob": (
                "WorldModelPrediction.joint_pof = product of per-stage stage_pof. "
                "The benchmark ranker treats this field as probability-of-pass "
                "(larger score is better); we label it joint_pass_prob."
            ),
            "joint_fail_prob": "1 - joint_pass_prob",
            "note": "PoP = probability of pass; PoF = probability of failure.",
        },
        "latency": {"wall_ms": wall_ms},
    }


def propose_candidates(
    scene_seed: int,
    top_k: int = 8,
    *,
    utterance: str | None = None,
    click_grasp_height_m: float = 0.110,
    compiled_bundle: dict[str, Any] | None = None,
    repo_root: str | Path = DEFAULT_REPO_ROOT,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key_file: str | Path = DEFAULT_API_KEY_FILE,
    seed: int = 811,
    timeout_sec: float = 120.0,
    stage_wm_path: str | Path = DEFAULT_STAGE_WM,
    regime: str = "true_drift",
    n_samples: int = 512,
    sample_seed: int | None = None,
    scene_source: str = "auto",
    benchmark_episodes: str | Path | None = DEFAULT_BENCHMARK_EPISODES,
    beta_decay: float = 1.0,
    has_feasible: bool = False,
) -> dict[str, Any]:
    """Compile an optional utterance, then rank WM candidates with its hints/trust.

    Pass ``compiled_bundle`` (an earlier ``compile_instruction`` result) to
    reuse the language call and avoid a second Qwen request.
    """
    if compiled_bundle is None:
        if not utterance:
            raise ValueError("propose_candidates requires utterance or compiled_bundle")
        compiled_bundle = compile_instruction(
            utterance,
            click_grasp_height_m,
            repo_root=repo_root,
            base_url=base_url,
            model=model,
            api_key_file=api_key_file,
            seed=seed,
            timeout_sec=timeout_sec,
        )

    _ensure_repo_paths(repo_root)
    from webar_bbo.protocol import WebARSpatialHint

    compiled_hints = [
        WebARSpatialHint.from_dict(hint)
        for hint in (compiled_bundle.get("parsed_hints") or [])
    ]
    result = rank_candidates(
        scene_seed,
        top_k,
        repo_root=repo_root,
        stage_wm_path=stage_wm_path,
        regime=regime,
        n_samples=n_samples,
        sample_seed=sample_seed,
        scene_source=scene_source,
        benchmark_episodes=benchmark_episodes,
        extra_hints=compiled_hints,
        trust_override=compiled_bundle.get("trust_map"),
        beta_decay=beta_decay,
        has_feasible=has_feasible,
    )
    result["tool"] = "propose_candidates"
    result["compile"] = {
        "utterance": (compiled_bundle.get("input") or {}).get("utterance"),
        "click_grasp_height_m": (compiled_bundle.get("input") or {}).get("click_grasp_height_m"),
        "used_fallback": (compiled_bundle.get("fallback_status") or {}).get("used_fallback"),
        "trust_map": compiled_bundle.get("trust_map"),
        "n_compiled_hints": len(compiled_hints),
        "tokens": compiled_bundle.get("tokens"),
        "latency_wall_ms": (compiled_bundle.get("latency") or {}).get("wall_ms"),
    }
    result["hint_merge"] = {
        "policy": "benchmark initial hints + compiled hints",
        "note": (
            "Hard bounds are intersected by compile_webar_hints_to_prior; compiled "
            "wm_stage_trust overrides the benchmark default of 1.0. This is a proposal "
            "tool, not a closed-loop recovery policy."
        ),
    }
    return result


# ---------------------------------------------------------------------------
# Smoke runner
# ---------------------------------------------------------------------------

NORMAL_TRANSFER_UTTERANCE = (
    "The tube is seated normally in the source rack. Please grasp the barrel where I "
    "clicked, lift it smoothly, carry it across to the target slot, and insert it gently."
)


def _smoke_utterances(repo_root: str | Path) -> list[dict[str, Any]]:
    _ensure_repo_paths(repo_root)
    from eval_stage_iii_agentic import OOD_PHYSICS_SHIFTS

    tall = OOD_PHYSICS_SHIFTS["tall_shield_192mm"]["utterances"][0]
    icy = OOD_PHYSICS_SHIFTS["cryo_frost_icy"]["utterances"][0]
    return [
        {
            "case": "negated_barrier_tall_shield_192mm",
            "utterance": tall,
            "click_grasp_height_m": 0.110,
            "verbatim_repo_text": True,
            "source": (
                "scripts/eval_stage_iii_agentic.py "
                "OOD_PHYSICS_SHIFTS['tall_shield_192mm']['utterances'][0]"
            ),
        },
        {
            "case": "icy_tight_grip_cryo_frost_icy",
            "utterance": icy,
            "click_grasp_height_m": 0.110,
            "verbatim_repo_text": True,
            "source": (
                "scripts/eval_stage_iii_agentic.py "
                "OOD_PHYSICS_SHIFTS['cryo_frost_icy']['utterances'][0]"
            ),
        },
        {
            "case": "normal_transfer",
            "utterance": NORMAL_TRANSFER_UTTERANCE,
            "click_grasp_height_m": 0.114,
            "verbatim_repo_text": False,
            "source": (
                "Constructed from the manuscript task description (source rack to target "
                "slot; grasp/lift/transport/insert) and the 114 mm barrel click reported "
                "for the seed-300 drift case. Not a verbatim repo string."
            ),
        },
    ]


def run_smoke(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    repo_root: str | Path = DEFAULT_REPO_ROOT,
    scene_seed: int = 300,
    top_k: int = 8,
    sleep_sec: float = 3.0,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    api_key_file: str | Path = DEFAULT_API_KEY_FILE,
    timeout_sec: float = 120.0,
    stage_wm_path: str | Path = DEFAULT_STAGE_WM,
    scene_source: str = "auto",
    benchmark_episodes: str | Path | None = DEFAULT_BENCHMARK_EPISODES,
    skip_compile: bool = False,
) -> dict[str, Any]:
    """Run 3 sequential Qwen compiles and one WM ranking; write JSON artifacts."""
    output = Path(out_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    compile_path = output / "compile_smoke.jsonl"
    rank_path = output / "rank_smoke.json"
    code_sha = _sha256_file(__file__)

    compile_records: list[dict[str, Any]] = []
    if not skip_compile:
        specs = _smoke_utterances(repo_root)
        # Truncate the ledger before the run so partial progress is always readable.
        compile_path.write_text("", encoding="utf-8")
        for index, spec in enumerate(specs):
            record = compile_instruction(
                spec["utterance"],
                spec["click_grasp_height_m"],
                repo_root=repo_root,
                base_url=base_url,
                model=model,
                api_key_file=api_key_file,
                seed=811 + index,
                timeout_sec=timeout_sec,
            )
            record["smoke_case"] = spec["case"]
            record["utterance_provenance"] = {
                "source": spec["source"],
                "verbatim_repo_text": spec["verbatim_repo_text"],
            }
            record["code_sha256"] = code_sha
            compile_records.append(record)
            with compile_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            print(
                f"[compile {index + 1}/{len(specs)}] case={spec['case']} "
                f"fallback={record['fallback_status']['used_fallback']} "
                f"hints={len(record['parsed_hints'])} "
                f"tokens={record['tokens']['total_tokens']} "
                f"wall_ms={record['latency']['wall_ms']}",
                flush=True,
            )
            if index < len(specs) - 1 and sleep_sec > 0:
                time.sleep(float(sleep_sec))
    elif compile_path.is_file():
        compile_records = [
            json.loads(line)
            for line in compile_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    rank_result = rank_candidates(
        scene_seed,
        top_k,
        repo_root=repo_root,
        stage_wm_path=stage_wm_path,
        regime="true_drift",
        scene_source=scene_source,
        benchmark_episodes=benchmark_episodes,
    )
    rank_result["code_sha256"] = code_sha
    rank_result["smoke"] = {
        "out_dir": str(output),
        "compile_smoke_path": str(compile_path),
        "compile_records": len(compile_records),
        "qwen_calls": sum(
            1
            for record in compile_records
            for attempt in (record.get("http_attempts") or [])
            if "error" not in attempt
        ),
    }

    # Demonstrate propose_candidates without another Qwen call by reusing the
    # first cached compile bundle.
    if compile_records:
        cached = compile_records[0]
        propose_smoke = propose_candidates(
            scene_seed,
            3,
            compiled_bundle=cached,
            repo_root=repo_root,
            stage_wm_path=stage_wm_path,
            regime="true_drift",
            scene_source=scene_source,
            benchmark_episodes=benchmark_episodes,
        )
        rank_result["propose_candidates_with_cached_compile"] = {
            "cached_case": cached.get("smoke_case"),
            "cached_utterance": (cached.get("input") or {}).get("utterance"),
            "compile_fallback": (cached.get("fallback_status") or {}).get("used_fallback"),
            "trust_map": propose_smoke.get("search", {}).get("trust_map"),
            "effective_bounds": propose_smoke.get("search", {}).get("effective_bounds"),
            "top_3": propose_smoke.get("top_k"),
            "ranker_consistency": propose_smoke.get("ranker_consistency"),
        }

    rank_path.write_text(json.dumps(rank_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[rank] seed={scene_seed} top_k={top_k} "
        f"scene={rank_result['scene']['provenance']['kind']} "
        f"top1_score={rank_result['top_k'][0]['score']} "
        f"consistency={rank_result['ranker_consistency']}",
        flush=True,
    )
    print(f"[done] {compile_path} ; {rank_path}", flush=True)
    return {"compile_records": compile_records, "rank_result": rank_result}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_compile_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--utterance", required=True)
    parser.add_argument("--click-grasp-height-m", type=float, default=0.110)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-file", type=Path, default=DEFAULT_API_KEY_FILE)
    parser.add_argument("--seed", type=int, default=811)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output", type=Path, default=None)


def _add_rank_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scene-seed", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--regime", default="true_drift")
    parser.add_argument("--n-samples", type=int, default=512)
    parser.add_argument("--sample-seed", type=int, default=None)
    parser.add_argument("--scene-source", choices=("auto", "logged", "proxy"), default="auto")
    parser.add_argument("--benchmark-episodes", type=Path, default=DEFAULT_BENCHMARK_EPISODES)
    parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--output", type=Path, default=None)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser("compile", help="Compile one utterance via SemLangCompiler.")
    _add_compile_args(compile_parser)

    rank_parser = subparsers.add_parser("rank", help="Rank WM candidates for one held-out scene.")
    _add_rank_args(rank_parser)

    propose_parser = subparsers.add_parser(
        "propose",
        help="Compile an utterance and rank WM candidates with its hints/trust.",
    )
    _add_compile_args(propose_parser)
    propose_parser.add_argument("--scene-seed", type=int, default=300)
    propose_parser.add_argument("--top-k", type=int, default=8)
    propose_parser.add_argument("--regime", default="true_drift")
    propose_parser.add_argument("--n-samples", type=int, default=512)
    propose_parser.add_argument("--sample-seed", type=int, default=None)
    propose_parser.add_argument("--scene-source", choices=("auto", "logged", "proxy"), default="auto")
    propose_parser.add_argument("--benchmark-episodes", type=Path, default=DEFAULT_BENCHMARK_EPISODES)
    propose_parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)

    smoke_parser = subparsers.add_parser("smoke", help="Run the 3-compile + 1-rank smoke suite.")
    smoke_parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    smoke_parser.add_argument("--scene-seed", type=int, default=300)
    smoke_parser.add_argument("--top-k", type=int, default=8)
    smoke_parser.add_argument("--sleep-sec", type=float, default=3.0)
    smoke_parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    smoke_parser.add_argument("--model", default=DEFAULT_MODEL)
    smoke_parser.add_argument("--api-key-file", type=Path, default=DEFAULT_API_KEY_FILE)
    smoke_parser.add_argument("--timeout-sec", type=float, default=120.0)
    smoke_parser.add_argument("--stage-wm", type=Path, default=DEFAULT_STAGE_WM)
    smoke_parser.add_argument("--scene-source", choices=("auto", "logged", "proxy"), default="auto")
    smoke_parser.add_argument("--benchmark-episodes", type=Path, default=DEFAULT_BENCHMARK_EPISODES)
    smoke_parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    smoke_parser.add_argument("--skip-compile", action="store_true")
    smoke_parser.add_argument("--json", action="store_true", help="Print the smoke result JSON.")

    args = parser.parse_args(argv)

    if args.command == "compile":
        result = compile_instruction(
            args.utterance,
            args.click_grasp_height_m,
            repo_root=args.repo_root,
            base_url=args.base_url,
            model=args.model,
            api_key_file=args.api_key_file,
            seed=args.seed,
            timeout_sec=args.timeout_sec,
        )
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    if args.command == "rank":
        result = rank_candidates(
            args.scene_seed,
            args.top_k,
            repo_root=args.repo_root,
            stage_wm_path=args.stage_wm,
            regime=args.regime,
            n_samples=args.n_samples,
            sample_seed=args.sample_seed,
            scene_source=args.scene_source,
            benchmark_episodes=args.benchmark_episodes,
        )
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    if args.command == "propose":
        result = propose_candidates(
            args.scene_seed,
            args.top_k,
            utterance=args.utterance,
            click_grasp_height_m=args.click_grasp_height_m,
            repo_root=args.repo_root,
            base_url=args.base_url,
            model=args.model,
            api_key_file=args.api_key_file,
            seed=args.seed,
            timeout_sec=args.timeout_sec,
            stage_wm_path=args.stage_wm,
            regime=args.regime,
            n_samples=args.n_samples,
            sample_seed=args.sample_seed,
            scene_source=args.scene_source,
            benchmark_episodes=args.benchmark_episodes,
        )
        text = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    result = run_smoke(
        args.out_dir,
        repo_root=args.repo_root,
        scene_seed=args.scene_seed,
        top_k=args.top_k,
        sleep_sec=args.sleep_sec,
        base_url=args.base_url,
        model=args.model,
        api_key_file=args.api_key_file,
        timeout_sec=args.timeout_sec,
        stage_wm_path=args.stage_wm,
        scene_source=args.scene_source,
        benchmark_episodes=args.benchmark_episodes,
        skip_compile=args.skip_compile,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
