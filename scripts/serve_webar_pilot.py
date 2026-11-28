"""Local pure-stdlib WebAR Pilot server & isolated logging API for Stage I/II."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import webbrowser

from webar_bbo.hri_backdrop import load_backdrop
from webar_bbo.hri_rehearsal import HriRehearsal
from webar_bbo.pilot_log import (
    PilotActionType,
    PilotFailedStage,
    PilotSourceBackend,
    PilotTrialRecord,
    append_pilot_trial,
    read_pilot_trials_csv,
    summarize_pilot_trials,
)
from webar_bbo.protocol import SchemaValidationError


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOT_DIR = REPO_ROOT / "experiments" / "pilot_1130"
DEFAULT_WEB_DIR = REPO_ROOT / "web" / "webar_pilot"
DEFAULT_ROBOCOIN_DEMO_DIR = REPO_ROOT / "experiments" / "offline_video" / "robocoin_demo"
DEFAULT_ROBOCOIN_FORMAL10_DIR = REPO_ROOT / "experiments" / "offline_video" / "robocoin_formal10"
DEFAULT_ROUTE_A_CAM_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "camera_oblique"
DEFAULT_STUDIO3D_DIR = REPO_ROOT / "experiments" / "stage_ii_virtual_space"
DEFAULT_STAGE_III_DIR = REPO_ROOT / "experiments" / "stage_iii_agentic"
DEFAULT_WM_CHECKPOINT = DEFAULT_STUDIO3D_DIR / "models" / "stage_wm_portable.json"
DEMO_JSONL_NAME = "webar_ui_demo_trials.jsonl"
ROBOCOIN_ANNOTATIONS_NAME = "annotations_demo.jsonl"
FORMAL10_ANNOTATIONS_NAME = "annotations_formal10.jsonl"
ROUTE_A_CAM_JSONL = "camera_oblique_trials.jsonl"
ROUTE_A_CAM_FAILURES_JSONL = "camera_oblique_failed_attempts.jsonl"
ROUTE_A_CAM_FAILURE_REASONS = {"no_markers", "pose_unavailable", "no_tube_intersection"}
_ROUTE_A_CAM_WRITE_LOCK = threading.Lock()
STUDIO3D_SCENES_JSONL = "studio_scenes.jsonl"
STUDIO3D_ANNOTATIONS_JSONL = "studio_annotations.jsonl"
STUDIO3D_INTERACTIONS_JSONL = "web_studio_sessions.jsonl"

VALID_ROBOCOIN_VIEWS = {"chest", "head"}
VALID_ROBOCOIN_MOMENTS = {"pre_grasp", "approach_grasp", "post_place", "custom"}
VALID_OCCLUSION_FLAGS = {"none", "partial_gripper", "partial_tube", "heavy_unverifiable"}
VALID_VERIFIABILITY = {"verifiable", "uncertain", "unverifiable"}

PHYSICAL_ANCHORS: dict[str, Any] = {
    "tube_id": "centrifuge_50ml_screw",
    "target_slot": "rack2_r0_c4",
    "tube_radius_mm": 14.0,
    "tube_diameter_mm": 28.0,
    "vanilla_grasp_height_mm": 114.65,
    "cap_height_mm": 119.65,
    "rack_divider_mm": 54.0,
    "feasible_min_mm": 65.0,
    "feasible_max_mm": 130.0,
    "delta_h_sens_mm": 65.0,
    "robust_core_min_mm": 85.0,
    "robust_core_max_mm": 130.0,
    "edge_cliff_mm": 2.5,
    "cam_front_elev_deg": 29.87,
    "cam_left_elev_deg": 26.95,
    "cam_fovy_deg": 45.0,
}


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def build_status_payload(pilot_dir: Path = DEFAULT_PILOT_DIR) -> dict[str, Any]:
    """Return non-mutating status of frozen Stage I counts, anchors, and demo trial counts."""
    csv_path = pilot_dir / "pilot_trials.csv"
    records = read_pilot_trials_csv(csv_path) if csv_path.is_file() else []
    summary = summarize_pilot_trials(records)

    sweep_1d = _read_json_if_exists(pilot_dir / "sweep_1d_summary.json") or {}
    paired_2x2 = _read_json_if_exists(pilot_dir / "paired_recovery_2x2.json") or {}
    open_cam = _read_json_if_exists(pilot_dir / "oblique_camera_open_source.json") or {}
    bbo_7d = _read_json_if_exists(pilot_dir / "autobio_7d_bbo_summary.json") or {}
    hard_7d = _read_json_if_exists(pilot_dir / "autobio_hard_7d_bbo_summary.json") or {}
    exp_a = _read_json_if_exists(pilot_dir / "autobio_exp_a_summary.json") or {}
    demo_rows = _read_jsonl_lines(pilot_dir / DEMO_JSONL_NAME)

    nominal_7d_rollouts = int(bbo_7d.get("total_mujoco_rollouts", 0))
    hard_7d_rollouts = int(hard_7d.get("total_mujoco_rollouts", 0))
    exp_a_rollouts = int(exp_a.get("total_mujoco_rollouts", 0))
    pilot_sim_rollouts = int(summary.sim_trial_count)
    paired_rollouts = int(paired_2x2.get("trial_count", 0))

    return {
        "pilot_dir": str(pilot_dir),
        "frozen_counts": {
            "pilot_trials_total": int(summary.total_records),
            "autobio_sim_count": int(summary.sim_trial_count),
            "autobio_camera_bench_count": int(summary.open_source_camera_trial_count),
            "camera_oblique_count": int(summary.camera_trial_count),
            "python_surrogate_count": int(summary.surrogate_trial_count),
            "demo_trials_count": len(demo_rows),
            "open_source_projections_n": int((open_cam.get("overall_initial") or {}).get("n", 0)),
            "sweep_1d_trials": int(sweep_1d.get("trial_count", 0)),
            "paired_2x2_rollouts": paired_rollouts,
            "nominal_7d_rollouts": nominal_7d_rollouts,
            "hard_7d_rollouts": hard_7d_rollouts,
            "exp_a_rollouts": exp_a_rollouts,
            "total_mujoco_rollouts": (
                pilot_sim_rollouts + paired_rollouts + nominal_7d_rollouts + hard_7d_rollouts + exp_a_rollouts
            ),
        },
        "physical_anchors": dict(PHYSICAL_ANCHORS),
        "open_source_camera_summary": {
            "overall_initial": open_cam.get("overall_initial"),
            "overall_realign": open_cam.get("overall_realign"),
            "overall_repick": open_cam.get("overall_repick"),
        },
        "pilot_summary": summary.to_dict(),
    }


def _require_finite_float(value: Any, field: str, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field '{field}' must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Field '{field}' must be finite, got {out!r}")
    if minimum is not None and out < minimum:
        raise ValueError(f"Field '{field}' must be >= {minimum}, got {out!r}")
    if maximum is not None and out > maximum:
        raise ValueError(f"Field '{field}' must be <= {maximum}, got {out!r}")
    return out


def _normalize_nasa_tlx(raw: Any) -> dict[str, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("nasa_tlx must be an object mapping subscale -> 1..21 rating")
    keys = ("mental", "physical", "temporal", "performance", "effort", "frustration")
    parsed: dict[str, int] = {}
    for k in keys:
        if k in raw and raw[k] is not None:
            val = raw[k]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"nasa_tlx.{k} must be numeric")
            iv = int(round(float(val)))
            if iv < 1 or iv > 21:
                raise ValueError(f"nasa_tlx.{k} must be in [1, 21], got {iv}")
            parsed[k] = iv
    return parsed or None


def record_webar_ui_trial(
    payload: dict[str, Any],
    pilot_dir: Path = DEFAULT_PILOT_DIR,
) -> dict[str, Any]:
    """Validate and record a WebAR UI trial with strict isolation between demo and live camera_oblique.

    Non-live or unconfirmed physical-prop trials MUST be written only to ``webar_ui_demo_trials.jsonl``
    so frozen ``pilot_trials.{csv,jsonl}`` remain unpolluted by synthetic browser tests.
    """
    if not isinstance(payload, dict):
        raise ValueError("Request payload must be a JSON object")

    is_live_webcam = bool(payload.get("is_live_webcam", False))
    confirm_physical_prop = bool(payload.get("confirm_physical_prop", False))

    true_h = _require_finite_float(payload.get("true_height_mm"), "true_height_mm", minimum=0.0)
    est_h = _require_finite_float(payload.get("system_est_height_mm"), "system_est_height_mm", minimum=0.0)
    grasp_raw = payload.get("grasp_height_mm", est_h)
    grasp_h = _require_finite_float(grasp_raw, "grasp_height_mm", minimum=0.0)
    human_sec = _require_finite_float(payload.get("human_time_sec", 0.0), "human_time_sec", minimum=0.0)

    action_str = str(payload.get("action_taken", "initial")).strip().lower()
    action = PilotActionType(action_str)
    interface_mode = str(payload.get("interface_mode", "embedded_webar")).strip() or "embedded_webar"
    projection_mode = str(payload.get("projection_mode", "cylinder_aware")).strip() or "cylinder_aware"
    tube_id = str(payload.get("tube_id", PHYSICAL_ANCHORS["tube_id"])).strip()
    target_slot = str(payload.get("target_slot", PHYSICAL_ANCHORS["target_slot"])).strip()
    click_count_raw = payload.get("click_count", 1)
    if isinstance(click_count_raw, bool) or not isinstance(click_count_raw, int) or click_count_raw < 0:
        raise ValueError("click_count must be an integer >= 0")

    nasa_tlx = _normalize_nasa_tlx(payload.get("nasa_tlx"))
    notes = str(payload.get("notes") or "").strip()

    now_utc = datetime.now(timezone.utc)
    default_prefix = "cam" if (is_live_webcam and confirm_physical_prop) else "demo"
    trial_id = str(payload.get("trial_id") or "").strip()
    if not trial_id:
        trial_id = f"{default_prefix}_{now_utc.strftime('%Y%m%dT%H%M%S_%f')}"
    date_str = str(payload.get("date") or now_utc.strftime("%Y-%m-%d")).strip()

    pointing_err = round(est_h - true_h, 4)
    abs_err = round(abs(pointing_err), 4)
    near_edge_cliff = (
        abs(est_h - PHYSICAL_ANCHORS["feasible_max_mm"]) <= 2.5
        or abs(est_h - PHYSICAL_ANCHORS["feasible_min_mm"]) <= 5.0
        or est_h > PHYSICAL_ANCHORS["feasible_max_mm"]
        or est_h < PHYSICAL_ANCHORS["feasible_min_mm"]
    )

    if is_live_webcam and confirm_physical_prop:
        rec_notes = (
            f"interface={interface_mode}; proj={projection_mode}; clicks={click_count_raw}; "
            f"live_webcam=true"
        )
        if nasa_tlx:
            rec_notes += f"; tlx={json.dumps(nasa_tlx, sort_keys=True)}"
        if notes:
            rec_notes += f"; {notes}"

        record = PilotTrialRecord(
            trial_id=trial_id,
            date=date_str,
            source_backend=PilotSourceBackend.CAMERA_OBLIQUE,
            tube_id=tube_id,
            target_slot=target_slot,
            grasp_height_mm=round(grasp_h, 4),
            failed_stage=PilotFailedStage.NONE,
            approach_ok=True,
            tube_slipped=False,
            stable_insert=True,
            human_time_sec=round(human_sec, 4),
            sim_count=0,
            action_taken=action,
            true_height_mm=round(true_h, 4),
            system_est_height_mm=round(est_h, 4),
            notes=rec_notes,
        )
        validated = append_pilot_trial(
            record,
            csv_path=pilot_dir / "pilot_trials.csv",
            jsonl_path=pilot_dir / "pilot_trials.jsonl",
        )
        return {
            "status": "ok",
            "stored_target": "pilot_trials",
            "source_backend": PilotSourceBackend.CAMERA_OBLIQUE.value,
            "near_edge_cliff": near_edge_cliff,
            "record": validated.to_dict(),
        }

    demo_path = pilot_dir / DEMO_JSONL_NAME
    existing_demo = _read_jsonl_lines(demo_path)
    if any(r.get("trial_id") == trial_id for r in existing_demo):
        raise SchemaValidationError(f"Duplicate demo trial_id '{trial_id}' in {demo_path}")

    demo_entry = {
        "trial_id": trial_id,
        "date": date_str,
        "source_backend": "webar_ui_demo",
        "is_live_webcam": is_live_webcam,
        "confirm_physical_prop": confirm_physical_prop,
        "interface_mode": interface_mode,
        "projection_mode": projection_mode,
        "tube_id": tube_id,
        "target_slot": target_slot,
        "action_taken": action.value,
        "true_height_mm": round(true_h, 4),
        "system_est_height_mm": round(est_h, 4),
        "grasp_height_mm": round(grasp_h, 4),
        "pointing_error_mm": pointing_err,
        "abs_error_mm": abs_err,
        "near_edge_cliff": near_edge_cliff,
        "human_time_sec": round(human_sec, 4),
        "click_count": click_count_raw,
        "nasa_tlx": nasa_tlx,
        "notes": notes,
    }
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    with demo_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(demo_entry, sort_keys=False) + "\n")

    return {
        "status": "ok",
        "stored_target": DEMO_JSONL_NAME,
        "source_backend": "webar_ui_demo",
        "near_edge_cliff": near_edge_cliff,
        "record": demo_entry,
    }


def _parse_opt_point_px(raw: Any, field: str) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"Field '{field}' must be [x, y] pixel coordinates")
    x = _require_finite_float(raw[0], f"{field}[0]", minimum=0.0)
    y = _require_finite_float(raw[1], f"{field}[1]", minimum=0.0)
    return [round(x, 2), round(y, 2)]


def _annotations_filename_for_dir(robocoin_dir: Path, split: str | None = None) -> str:
    if split == "formal10" or robocoin_dir.name == "robocoin_formal10":
        return FORMAL10_ANNOTATIONS_NAME
    return ROBOCOIN_ANNOTATIONS_NAME


def build_robocoin_manifest_payload(
    robocoin_dir: Path = DEFAULT_ROBOCOIN_DEMO_DIR,
    split: str = "demo5",
) -> dict[str, Any]:
    """Load the RoboCOIN split manifest alongside live annotation summary metrics."""
    manifest_path = robocoin_dir / "manifest.json"
    ann_name = _annotations_filename_for_dir(robocoin_dir, split=split)
    ann_rows = _read_jsonl_lines(robocoin_dir / ann_name)
    ep_ids = sorted({str(r.get("episode_id", "")) for r in ann_rows if r.get("episode_id")})
    verifiable_count = sum(1 for r in ann_rows if r.get("verifiability_status") == "verifiable")
    uncertain_count = sum(1 for r in ann_rows if r.get("verifiability_status") == "uncertain")
    unverifiable_count = sum(1 for r in ann_rows if r.get("verifiability_status") == "unverifiable")
    occlusion_count = sum(1 for r in ann_rows if r.get("occlusion_flag", "none") != "none")
    head_verified_count = sum(1 for r in ann_rows if bool(r.get("head_view_verified", False)))

    annotation_summary = {
        "total_annotations": len(ann_rows),
        "annotated_episodes_count": len(ep_ids),
        "annotated_episodes": ep_ids,
        "verifiable_count": verifiable_count,
        "uncertain_count": uncertain_count,
        "unverifiable_count": unverifiable_count,
        "occlusion_count": occlusion_count,
        "head_verified_count": head_verified_count,
    }
    if not manifest_path.is_file():
        return {
            "available": False,
            "split": split,
            "annotations_file": ann_name,
            "robocoin_dir": str(robocoin_dir),
            "episodes": [],
            "annotation_summary": annotation_summary,
        }
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["available"] = True
    manifest["split"] = split
    manifest["annotations_file"] = ann_name
    manifest["robocoin_dir"] = str(robocoin_dir)
    manifest["annotation_summary"] = annotation_summary
    return manifest


def record_robocoin_annotation(
    payload: dict[str, Any],
    robocoin_dir: Path = DEFAULT_ROBOCOIN_DEMO_DIR,
    split: str = "demo5",
) -> dict[str, Any]:
    """Validate and save one RoboCOIN offline video annotation into the split's JSONL file."""
    if not isinstance(payload, dict):
        raise ValueError("Annotation payload must be a JSON object")

    episode_id = str(payload.get("episode_id") or "").strip()
    if not episode_id:
        raise ValueError("Field 'episode_id' is required")
    view = str(payload.get("view", "chest")).strip().lower()
    if view not in VALID_ROBOCOIN_VIEWS:
        raise ValueError(f"Field 'view' must be one of {sorted(VALID_ROBOCOIN_VIEWS)}, got {view!r}")
    moment = str(payload.get("moment", "approach_grasp")).strip().lower()
    if moment not in VALID_ROBOCOIN_MOMENTS:
        raise ValueError(
            f"Field 'moment' must be one of {sorted(VALID_ROBOCOIN_MOMENTS)}, got {moment!r}"
        )

    frame_raw = payload.get("frame_index", 0)
    if isinstance(frame_raw, bool) or not isinstance(frame_raw, int) or frame_raw < 0:
        raise ValueError(f"Field 'frame_index' must be integer >= 0, got {frame_raw!r}")
    time_sec = _require_finite_float(payload.get("time_sec", 0.0), "time_sec", minimum=0.0)

    tube_id = str(payload.get("tube_id") or "").strip()
    source_slot_id = str(payload.get("source_slot_id") or "").strip()
    target_slot_id = str(payload.get("target_slot_id") or "").strip()
    if not tube_id:
        raise ValueError("Field 'tube_id' must be non-empty")
    if not source_slot_id:
        raise ValueError("Field 'source_slot_id' must be non-empty")
    if not target_slot_id:
        raise ValueError("Field 'target_slot_id' must be non-empty")

    occlusion_flag = str(payload.get("occlusion_flag", "none")).strip().lower()
    if occlusion_flag not in VALID_OCCLUSION_FLAGS:
        raise ValueError(
            f"Field 'occlusion_flag' must be one of {sorted(VALID_OCCLUSION_FLAGS)}, got {occlusion_flag!r}"
        )
    verifiability_status = str(payload.get("verifiability_status", "verifiable")).strip().lower()
    if verifiability_status not in VALID_VERIFIABILITY:
        raise ValueError(
            f"Field 'verifiability_status' must be one of {sorted(VALID_VERIFIABILITY)}, got {verifiability_status!r}"
        )
    head_view_verified = bool(payload.get("head_view_verified", False))
    human_time_sec = _require_finite_float(
        payload.get("human_time_sec", 0.0), "human_time_sec", minimum=0.0
    )
    click_count_raw = payload.get("click_count", 0)
    if isinstance(click_count_raw, bool) or not isinstance(click_count_raw, int) or click_count_raw < 0:
        raise ValueError("Field 'click_count' must be integer >= 0")

    barrel_top_px = _parse_opt_point_px(payload.get("barrel_top_px"), "barrel_top_px")
    barrel_bottom_px = _parse_opt_point_px(payload.get("barrel_bottom_px"), "barrel_bottom_px")
    grasp_point_px = _parse_opt_point_px(payload.get("grasp_point_px"), "grasp_point_px")
    target_slot_px = _parse_opt_point_px(payload.get("target_slot_px"), "target_slot_px")

    norm_height_clamped: float | None = None
    norm_height_raw: float | None = None
    if barrel_top_px is not None and barrel_bottom_px is not None and grasp_point_px is not None:
        dx = barrel_top_px[0] - barrel_bottom_px[0]
        dy = barrel_top_px[1] - barrel_bottom_px[1]
        len_sq = dx * dx + dy * dy
        if len_sq <= 1e-6:
            raise ValueError("barrel_top_px and barrel_bottom_px must not coincide")
        proj = ((grasp_point_px[0] - barrel_bottom_px[0]) * dx + (grasp_point_px[1] - barrel_bottom_px[1]) * dy) / len_sq
        norm_height_raw = round(proj, 4)
        norm_height_clamped = round(max(0.0, min(1.0, proj)), 4)

    now_utc = datetime.now(timezone.utc)
    annotation_id = str(payload.get("annotation_id") or "").strip()
    if not annotation_id:
        annotation_id = f"robo_{episode_id}_{moment}_{now_utc.strftime('%Y%m%dT%H%M%S_%f')}"

    ann_name = _annotations_filename_for_dir(robocoin_dir, split=split)
    ann_path = robocoin_dir / ann_name
    existing = _read_jsonl_lines(ann_path)
    if any(r.get("annotation_id") == annotation_id for r in existing):
        raise SchemaValidationError(f"Duplicate annotation_id '{annotation_id}' in {ann_path}")

    split_role = "formal_10ep_unseen" if ann_name == FORMAL10_ANNOTATIONS_NAME else "demo_pilot_5ep"
    entry = {
        "annotation_id": annotation_id,
        "recorded_at_utc": now_utc.isoformat(),
        "split_role": split_role,
        "episode_id": episode_id,
        "view": view,
        "moment": moment,
        "frame_index": frame_raw,
        "time_sec": round(time_sec, 4),
        "tube_id": tube_id,
        "source_slot_id": source_slot_id,
        "target_slot_id": target_slot_id,
        "barrel_top_px": barrel_top_px,
        "barrel_bottom_px": barrel_bottom_px,
        "grasp_point_px": grasp_point_px,
        "target_slot_px": target_slot_px,
        "normalized_barrel_height": norm_height_clamped,
        "normalized_barrel_height_unclamped": norm_height_raw,
        "occlusion_flag": occlusion_flag,
        "verifiability_status": verifiability_status,
        "head_view_verified": head_view_verified,
        "human_time_sec": round(human_time_sec, 4),
        "click_count": click_count_raw,
        "notes": str(payload.get("notes") or "").strip(),
    }
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    with ann_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=False) + "\n")

    return {
        "status": "ok",
        "stored_target": ann_name,
        "record": entry,
    }


def record_route_a_camera_oblique(
    payload: dict[str, Any],
    cam_dir: Path = DEFAULT_ROUTE_A_CAM_DIR,
) -> dict[str, Any]:
    """Persist Route A measurements and capture failures in separate logs."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")
    if payload.get("is_live_webcam") is not True:
        raise ValueError("Rejected non-live camera_oblique submission (is_live_webcam must be true)")

    failure_reason = payload.get("failure_reason")
    if failure_reason is not None and (
        not isinstance(failure_reason, str) or failure_reason not in ROUTE_A_CAM_FAILURE_REASONS
    ):
        raise ValueError("Unrecognized camera capture failure reason")
    marker_id_count = payload.get("marker_id_count")
    if type(marker_id_count) is not int or not 0 <= marker_id_count <= 4:
        raise ValueError("Expected marker_id_count between zero and four")
    if (marker_id_count == 0) != (failure_reason == "no_markers"):
        raise ValueError("Only a no_markers capture failure can have zero markers")

    view_tag = str(payload.get("view_tag") or "").strip()
    if not view_tag:
        raise ValueError("Field 'view_tag' is required (e.g. oblique_30deg)")

    err_raw = payload.get("pnp_reproj_err_px")
    pnp_reproj_err_px = None if err_raw is None else _require_finite_float(err_raw, "pnp_reproj_err_px", minimum=0.0)
    elev_raw = payload.get("elev_deg")
    elev_deg = _require_finite_float(elev_raw, "elev_deg", minimum=0.0) if elev_raw is not None else None
    ts = str(payload.get("timestamp") or datetime.now(timezone.utc).isoformat()).strip()
    projection_mode = payload.get("projection_mode", "cylinder_aware")
    if projection_mode not in ("planar_raycast", "cylinder_aware"):
        raise ValueError("Unrecognized projection_mode")

    entry = {
        "timestamp": ts,
        "source_backend": "camera_oblique",
        "view_tag": view_tag,
        "pnp_reproj_err_px": round(pnp_reproj_err_px, 4) if pnp_reproj_err_px is not None else None,
        "marker_id_count": marker_id_count,
        "elev_deg": round(elev_deg, 2) if elev_deg is not None else None,
        "projection_mode": projection_mode,
        "notes": str(payload.get("notes") or "").strip(),
    }
    if failure_reason is None:
        if pnp_reproj_err_px is None:
            raise ValueError("Camera measurements require a PnP reprojection error")
        h_true_mm = _require_finite_float(payload.get("h_true_mm"), "h_true_mm", minimum=0.0)
        h_sys_mm = _require_finite_float(payload.get("h_sys_mm"), "h_sys_mm")
        entry.update(h_true_mm=round(h_true_mm, 4), h_sys_mm=round(h_sys_mm, 4),
                     delta_click_mm=round(h_sys_mm - h_true_mm, 4),
                     abs_delta_click_mm=round(abs(h_sys_mm - h_true_mm), 4))
    else:
        entry["failure_reason"] = failure_reason

    def size_pair(value: Any, name: str) -> list[int]:
        if not isinstance(value, list) or len(value) != 2 or any(type(v) is not int or v <= 0 for v in value):
            raise ValueError(f"Expected a positive integer size pair for {name}")
        return value

    def numeric_vector(value: Any, name: str, length: int) -> list[float]:
        if not isinstance(value, list) or len(value) != length:
            raise ValueError(f"Expected {length} coordinates for {name}")
        return [_require_finite_float(v, name) for v in value]

    capture_id = payload.get("capture_id")
    if "click_px" in payload or capture_id is not None or failure_reason is not None:
        frame_size = size_pair(payload.get("frame_size_px"), "frame_size_px")
        click = numeric_vector(payload.get("click_px"), "click_px", 2)
        entry["click_px"] = [
            _require_finite_float(v, "click_px", minimum=0, maximum=size)
            for v, size in zip(click, frame_size)
        ]
        entry["frame_size_px"] = frame_size
        entry["fovy_deg"] = _require_finite_float(payload.get("fovy_deg"), "fovy_deg", minimum=1, maximum=179)
        if failure_reason is None:
            for name in ("cylinder_mm", "planar_mm"):
                entry[name] = _require_finite_float(payload.get(name), name)

    if capture_id is not None or failure_reason is not None:
        if not isinstance(capture_id, str) or not re.fullmatch(r"[a-f0-9-]{36}", capture_id):
            raise ValueError("Expected capture_id for the camera frame")
        entry["capture_id"] = capture_id
        entry["source_size_px"] = size_pair(payload.get("source_size_px"), "source_size_px")
        markers = payload.get("markers")
        if not isinstance(markers, list) or len(markers) != marker_id_count:
            raise ValueError("Expected corner observations for the detected markers")
        entry["markers"] = []
        used_ids = set()
        for marker in markers:
            if not isinstance(marker, dict) or type(marker.get("id")) is not int or marker["id"] not in range(4) or marker["id"] in used_ids:
                raise ValueError("Expected distinct ArUco marker IDs between 0 and 3")
            corners = marker.get("corners")
            if not isinstance(corners, list) or len(corners) != 4:
                raise ValueError("Expected four corners per marker")
            used_ids.add(marker["id"])
            entry["markers"].append({"id": marker["id"], "corners": [numeric_vector(p, "marker corner", 2) for p in corners]})
        pose = payload.get("pose")
        if failure_reason in ("no_markers", "pose_unavailable"):
            if pose is not None or pnp_reproj_err_px is not None:
                raise ValueError("Missing-pose captures cannot supply a pose or reprojection error")
            entry["pose"] = None
        else:
            if not isinstance(pose, dict) or pnp_reproj_err_px is None:
                raise ValueError("Expected the PnP pose and reprojection error")
            rotation, intrinsics = pose.get("R"), pose.get("K")
            if not isinstance(rotation, list) or len(rotation) != 3 or not isinstance(intrinsics, dict):
                raise ValueError("Expected a rotation matrix and camera intrinsics")
            entry["pose"] = {
                "R": [numeric_vector(row, "pose.R", 3) for row in rotation],
                "t_mm": numeric_vector(pose.get("t_mm"), "pose.t_mm", 3),
                "K": {key: _require_finite_float(intrinsics.get(key), f"pose.K.{key}", minimum=0.0)
                      for key in ("fx", "fy", "cx", "cy")},
                "camera_world_mm": numeric_vector(pose.get("camera_world_mm"), "pose.camera_world_mm", 3),
            }
        held_out = payload.get("holdout_marker")
        if held_out is not None:
            if entry["pose"] is None or not isinstance(held_out, dict) or held_out.get("marker_id") != 3 or 3 not in used_ids or len(used_ids) < 3:
                raise ValueError("The held-out residual requires marker 3 and at least two fitted markers")
            entry["holdout_marker"] = {
                "marker_id": 3,
                "rms_px": _require_finite_float(held_out.get("rms_px"), "holdout_marker.rms_px", minimum=0.0),
            }
        if failure_reason is None:
            selected = "planar_mm" if projection_mode == "planar_raycast" else "cylinder_mm"
            if not math.isclose(h_sys_mm, entry[selected], abs_tol=1e-4):
                raise ValueError("Recorded height must match the selected projection on the captured frame")

    cam_dir.mkdir(parents=True, exist_ok=True)
    stored_target = ROUTE_A_CAM_JSONL if failure_reason is None else ROUTE_A_CAM_FAILURES_JSONL
    out_path = cam_dir / stored_target
    with _ROUTE_A_CAM_WRITE_LOCK:
        if capture_id is not None:
            for name in (ROUTE_A_CAM_JSONL, ROUTE_A_CAM_FAILURES_JSONL):
                existing = next((row for row in _read_jsonl_lines(cam_dir / name) if row.get("capture_id") == capture_id), None)
                if existing is not None:
                    if existing != entry:
                        raise ValueError("This capture was already saved with different values")
                    return {"status": "ok", "stored_target": name, "record": existing}
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    return {"status": "ok", "stored_target": stored_target, "record": entry}


def _studio3d_presets_payload(
    studio3d_dir: Path,
    *,
    randomize: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    from webar_bbo.virtual_space import default_studio_presets, sample_virtual_scene_spec
    import random as _random

    presets = {k: v.to_dict() for k, v in default_studio_presets().items()}
    if randomize:
        rng = _random.Random(int(seed))
        rand_spec = sample_virtual_scene_spec("studio_manual", rng, scene_idx=int(seed) % 10000, env_seed=0)
        rand_spec.scene_id = f"studio_rand_{seed}"
        presets["randomized"] = rand_spec.to_dict()
    scenes = _read_jsonl_lines(studio3d_dir / STUDIO3D_SCENES_JSONL)
    annotations = _read_jsonl_lines(studio3d_dir / STUDIO3D_ANNOTATIONS_JSONL)
    return {
        "presets": presets,
        "saved_scenes_count": len(scenes),
        "saved_annotations_count": len(annotations),
        "wm_checkpoint_available": (studio3d_dir / "models" / "stage_wm_portable.json").is_file(),
    }


def record_studio3d_scene(payload: dict[str, Any], *, studio3d_dir: Path) -> dict[str, Any]:
    from webar_bbo.virtual_space import VirtualSceneSpec

    if not isinstance(payload, dict):
        raise ValueError("Scene payload must be a JSON object")
    spec = VirtualSceneSpec.from_dict(payload, check_split_guard=True)
    entry = {
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **spec.to_dict(),
    }
    studio3d_dir.mkdir(parents=True, exist_ok=True)
    with (studio3d_dir / STUDIO3D_SCENES_JSONL).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "ok", "stored_target": STUDIO3D_SCENES_JSONL, "scene": entry}


def record_studio3d_annotation(payload: dict[str, Any], *, studio3d_dir: Path) -> dict[str, Any]:
    from webar_bbo.virtual_space import VirtualSceneSpec

    if not isinstance(payload, dict) or not isinstance(payload.get("scene_spec"), dict):
        raise ValueError("Annotation payload must include scene_spec object")
    spec = VirtualSceneSpec.from_dict(payload["scene_spec"], check_split_guard=True)
    u_px = _require_finite_float(payload.get("u_px"), "u_px", minimum=0.0)
    v_px = _require_finite_float(payload.get("v_px"), "v_px", minimum=0.0)
    h_true_mm = _require_finite_float(payload.get("h_true_mm"), "h_true_mm", minimum=0.0)
    h_cyl_mm = _require_finite_float(payload.get("h_cylinder_mm", h_true_mm), "h_cylinder_mm", minimum=0.0)
    h_planar_mm = _require_finite_float(payload.get("h_planar_mm", h_true_mm), "h_planar_mm", minimum=0.0)
    h_sys_mm = _require_finite_float(payload.get("h_sys_mm", h_cyl_mm), "h_sys_mm", minimum=0.0)
    delta_click_mm = round(h_sys_mm - h_true_mm, 3)

    entry = {
        "annotation_id": str(
            payload.get("annotation_id")
            or f"ann3d_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')}"
        ),
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_mode": str(payload.get("source_mode", "interactive_3d_studio")).strip(),
        "scene_id": spec.scene_id,
        "u_px": round(u_px, 2),
        "v_px": round(v_px, 2),
        "h_true_mm": round(h_true_mm, 3),
        "h_cylinder_mm": round(h_cyl_mm, 3),
        "h_planar_mm": round(h_planar_mm, 3),
        "h_sys_mm": round(h_sys_mm, 3),
        "delta_click_mm": delta_click_mm,
        "abs_delta_click_mm": round(abs(delta_click_mm), 3),
        "pnp_reproj_err_px": round(spec.grounding.pnp_reproj_err_px, 3),
        "target_slot_px": payload.get("target_slot_px"),
        "scene_spec": spec.to_dict(),
        "notes": str(payload.get("notes") or "").strip(),
    }
    studio3d_dir.mkdir(parents=True, exist_ok=True)
    with (studio3d_dir / STUDIO3D_ANNOTATIONS_JSONL).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"status": "ok", "stored_target": STUDIO3D_ANNOTATIONS_JSONL, "annotation": entry}


def _get_cached_portable_wm(ckpt_path: Path) -> Any | None:
    """Cache PortableStageWorldModel by resolved path & mtime for millisecond belief queries."""
    from webar_bbo.world_model import PortableStageWorldModel

    resolved = ckpt_path.resolve()
    if not resolved.is_file():
        return None
    mtime = float(resolved.stat().st_mtime)
    key = str(resolved)
    cached = _WM_MODEL_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    wm = PortableStageWorldModel.from_json_file(resolved)
    _WM_MODEL_CACHE[key] = (mtime, wm)
    return wm


_WM_MODEL_CACHE: dict[str, tuple[float, Any]] = {}


def predict_studio3d_world_model(payload: dict[str, Any], *, studio3d_dir: Path) -> dict[str, Any]:
    from webar_bbo.protocol import SkillParams
    from webar_bbo.virtual_space import VirtualSceneSpec

    if not isinstance(payload, dict) or not isinstance(payload.get("scene_spec"), dict):
        raise ValueError("Payload must include scene_spec object")
    spec = VirtualSceneSpec.from_dict(payload["scene_spec"], check_split_guard=False)
    raw_params = payload.get("params") or {}
    params = SkillParams(
        grasp_height=float(raw_params.get("grasp_height", 0.112)),
        approach_offset=float(raw_params.get("approach_offset", 0.055)),
        grip_width=float(raw_params.get("grip_width", 0.016)),
        lift_speed=float(raw_params.get("lift_speed", 0.15)),
        pre_place_height=float(raw_params.get("pre_place_height", 0.19)),
        insert_speed=float(raw_params.get("insert_speed", 0.14)),
        release_height=float(raw_params.get("release_height", 0.006)),
    ).clamp()

    ckpt_path = studio3d_dir / "models" / "stage_wm_portable.json"
    wm = _get_cached_portable_wm(ckpt_path)
    if wm is None:
        return {
            "status": "no_checkpoint",
            "message": f"Trained World Model checkpoint not found at {ckpt_path}; run train_world_model.py first.",
            "scene_feature_dim": len(spec.feature_vector()),
            "prediction": None,
        }
    pred = wm.predict(spec.feature_vector(), params.to_unit())
    return {
        "status": "ok",
        "checkpoint": str(ckpt_path),
        "model_type": wm.model_type,
        "prediction": pred.to_dict(),
    }


def _extract_recommended_params_from_hints(
    hints: list[Any],
    compiled_bounds: dict[str, tuple[float, float]],
) -> dict[str, float]:
    from webar_bbo.protocol import SkillParams

    rec = SkillParams(
        grasp_height=0.110,
        approach_offset=0.055,
        grip_width=0.016,
        lift_speed=0.15,
        pre_place_height=0.190,
        insert_speed=0.14,
        release_height=0.006,
    ).to_dict()
    weighted_sum: dict[str, float] = {}
    weight_tot: dict[str, float] = {}
    for h in hints:
        conf = float(getattr(h, "confidence", 0.5))
        for pn, val in (getattr(h, "prior_center", None) or {}).items():
            if pn in rec:
                weighted_sum[pn] = weighted_sum.get(pn, 0.0) + conf * float(val)
                weight_tot[pn] = weight_tot.get(pn, 0.0) + conf
    for pn, wt in weight_tot.items():
        if wt > 0.0:
            rec[pn] = weighted_sum[pn] / wt
    for pn, (lo, hi) in compiled_bounds.items():
        if pn in rec:
            rec[pn] = max(float(lo), min(float(hi), float(rec[pn])))
    return SkillParams(
        grasp_height=rec["grasp_height"],
        approach_offset=rec["approach_offset"],
        grip_width=rec["grip_width"],
        lift_speed=rec["lift_speed"],
        pre_place_height=rec["pre_place_height"],
        insert_speed=rec["insert_speed"],
        release_height=rec["release_height"],
    ).clamp().to_dict()


def compile_studio3d_semlang(
    payload: dict[str, Any],
    *,
    studio3d_dir: Path,
    transport: Any = None,
) -> dict[str, Any]:
    """Compile free-form WebAR utterance via SemLang (or regex baseline) into 7D priors & WM trust."""
    import time as _time

    from webar_bbo.protocol import SkillParams, StageName
    from webar_bbo.spatial_guidance import compile_webar_hints_to_prior
    from webar_bbo.stage_iii_agent import RegexKeywordCompiler, SemLangCompiler
    from webar_bbo.virtual_space import VirtualSceneSpec

    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")
    if payload.get("scene_spec") is not None and not isinstance(payload["scene_spec"], dict):
        raise ValueError("scene_spec must be a JSON object")
    utterance = str(payload.get("utterance") or "").strip()
    if not utterance:
        raise ValueError("utterance must be a non-empty string")
    backend = str(payload.get("backend") or "qwen").strip().lower()
    click_gh = _require_finite_float(
        payload.get("click_grasp_height_m", 0.110),
        "click_grasp_height_m",
        minimum=0.02,
        maximum=0.14,
    )

    t0 = _time.perf_counter()
    if backend == "regex":
        hints, trust_map, meta = RegexKeywordCompiler().compile(utterance, click_grasp_height_m=click_gh)
    elif backend == "qwen":
        compiler = SemLangCompiler(timeout_sec=15.0, transport=transport)
        hints, trust_map, meta = compiler.compile(utterance, click_grasp_height_m=click_gh)
    else:
        raise ValueError(f"Unsupported compiler backend '{backend}', expected 'qwen' or 'regex'")
    latency_ms = round((_time.perf_counter() - t0) * 1000.0, 2)

    compiled_bounds, _ = compile_webar_hints_to_prior(hints, min_confidence_for_hard_bounds=0.35)
    recommended = _extract_recommended_params_from_hints(hints, compiled_bounds)
    trust_dict = {st.value: round(float(trust_map.get(st, 1.0)), 4) for st in StageName}

    wm_preview: dict[str, Any] | None = None
    ckpt_path = studio3d_dir / "models" / "stage_wm_portable.json"
    wm = _get_cached_portable_wm(ckpt_path) if isinstance(payload.get("scene_spec"), dict) else None
    if isinstance(payload.get("scene_spec"), dict) and wm is not None:
        spec = VirtualSceneSpec.from_dict(payload["scene_spec"], check_split_guard=False)
        sp = SkillParams(
            grasp_height=recommended["grasp_height"],
            approach_offset=recommended["approach_offset"],
            grip_width=recommended["grip_width"],
            lift_speed=recommended["lift_speed"],
            pre_place_height=recommended["pre_place_height"],
            insert_speed=recommended["insert_speed"],
            release_height=recommended["release_height"],
        ).clamp()
        pred = wm.predict(spec.feature_vector(), sp.to_unit())
        eff_pof: dict[str, float] = {}
        eff_joint = 1.0
        for st in StageName:
            tau = trust_dict[st.value]
            ep = tau * float(pred.stage_pof[st.value]) + (1.0 - tau) * 0.5
            eff_pof[st.value] = round(ep, 4)
            eff_joint *= ep
        wm_preview = {
            "raw_joint_pof": round(float(pred.joint_pof), 4),
            "eff_joint_pof": round(eff_joint, 4),
            "raw_stage_pof": {k: round(float(v), 4) for k, v in pred.stage_pof.items()},
            "eff_stage_pof": eff_pof,
        }

    return {
        "status": "ok",
        "backend": backend,
        "latency_ms": latency_ms,
        "interpreted_conditions": str(meta.get("interpreted_conditions", "")),
        "rationale": str(meta.get("rationale", "")),
        "used_fallback": bool(meta.get("_used_fallback", False)),
        "wm_stage_trust": trust_dict,
        "hard_bounds": {k: [round(v[0], 5), round(v[1], 5)] for k, v in compiled_bounds.items()},
        "recommended_params": {k: round(float(v), 5) for k, v in recommended.items()},
        "hint_count": len(hints),
        "wm_preview": wm_preview,
    }


class StudioVision:
    """Render AutoBio RGB on demand for Web Studio clicks."""

    def __init__(self, autobio_dir: Path, studio3d_dir: Path) -> None:
        from webar_bbo.vision_grounding import PortableVisionGroundingModel

        self.autobio_dir = autobio_dir.resolve()
        self.model = PortableVisionGroundingModel.from_npz_file(studio3d_dir / "models/vision_grounding_portable.npz")
        self.lock = threading.Lock()

    def predict(self, spec: Any, raw_hit: Any) -> dict[str, float]:
        if not isinstance(raw_hit, list) or len(raw_hit) != 3:
            raise ValueError("vision_hit_m must contain three coordinates")
        hit = tuple(_require_finite_float(coord, "vision_hit_m coordinate") for coord in raw_hit)
        base = spec.source_pos_m
        radius = math.hypot(hit[0] - base[0], hit[1] - base[1])
        if abs(radius - spec.tube.radius_m) > 0.002 or not 0 <= hit[2] - base[2] <= spec.tube.height_m + 0.001:
            raise ValueError("Vision hit must be on the tube barrel")
        with self.lock:
            return self._predict(json.dumps(spec.to_dict(), sort_keys=True), hit)

    @lru_cache(maxsize=8)
    def _predict(self, encoded_spec: str, hit: tuple[float, ...]) -> dict[str, float]:
        from webar_bbo.autobio_evaluator import AutoBioMuJoCoEvaluator
        from webar_bbo.virtual_space import VirtualSceneSpec
        from webar_bbo.vision_grounding import predict_rendered_click

        raw = json.loads(encoded_spec)
        spec = VirtualSceneSpec.from_dict(raw, check_split_guard=False)
        os.environ.setdefault("MUJOCO_GL", "egl")
        cwd = Path.cwd()
        evaluator = None
        try:
            evaluator = AutoBioMuJoCoEvaluator(self.autobio_dir, spec.env_seed, spec.variant, scene_spec=raw)
            evaluator._expert.reset(seed=spec.env_seed)
            base = tuple(evaluator.scene_geometry["source_pos_m"])
            world_hit = tuple(v + a - b for v, a, b in zip(hit, base, spec.source_pos_m))
            return predict_rendered_click(self.model, evaluator, spec, world_hit, base)
        finally:
            os.chdir(cwd)
            if evaluator is not None:
                evaluator.close()


def compute_studio3d_belief_view(
    payload: dict[str, Any], *, studio3d_dir: Path, studio_vision: StudioVision | None = None
) -> dict[str, Any]:
    """Compute trust-weighted 4-stage PoF, epistemic uncertainty, height ribbon & counterfactuals."""
    from webar_bbo.belief_view import compute_belief_view
    from webar_bbo.protocol import SkillParams
    from webar_bbo.virtual_space import VirtualSceneSpec

    if not isinstance(payload, dict) or not isinstance(payload.get("scene_spec"), dict):
        raise ValueError("Payload must include scene_spec object")
    spec = VirtualSceneSpec.from_dict(payload["scene_spec"], check_split_guard=False)
    raw_params = payload.get("params") or {}
    params = SkillParams(
        grasp_height=float(raw_params.get("grasp_height", 0.112)),
        approach_offset=float(raw_params.get("approach_offset", 0.055)),
        grip_width=float(raw_params.get("grip_width", 0.016)),
        lift_speed=float(raw_params.get("lift_speed", 0.15)),
        pre_place_height=float(raw_params.get("pre_place_height", 0.19)),
        insert_speed=float(raw_params.get("insert_speed", 0.14)),
        release_height=float(raw_params.get("release_height", 0.006)),
    ).clamp()

    ckpt_path = studio3d_dir / "models" / "stage_wm_portable.json"
    wm = _get_cached_portable_wm(ckpt_path)
    vision_pred = payload.get("vision_pred") if isinstance(payload.get("vision_pred"), dict) else None
    vision_status = "configured" if studio_vision else "disabled"
    if studio_vision and payload.get("vision_hit_m") is not None:
        try:
            vision_pred = studio_vision.predict(spec, payload["vision_hit_m"])
        except (ValueError, RuntimeError, OSError) as exc:
            vision_pred = None
            vision_status = "unavailable"
            print(f"Studio grounding unavailable: {exc}", flush=True)
        else:
            vision_status = "rendered_rgb"
    out = compute_belief_view(
        wm,
        spec,
        params,
        wm_stage_trust=payload.get("wm_stage_trust"),
        contact_mode_pref=str(payload.get("contact_mode_pref") or "any"),
        vision_pred=vision_pred,
        last_surprise=payload.get("last_surprise") if isinstance(payload.get("last_surprise"), dict) else None,
        hard_bounds=payload.get("hard_bounds") if isinstance(payload.get("hard_bounds"), dict) else None,
    )
    out["status"] = "ok" if wm is not None else "no_checkpoint"
    out["grounding_summary"]["vision_status"] = vision_status
    return out


def record_studio3d_interaction(
    payload: dict[str, Any],
    *,
    stage_iii_dir: Path,
) -> dict[str, Any]:
    """Persist an isolated Stage III interactive Studio / user-study log record."""
    if not isinstance(payload, dict):
        raise ValueError("Interaction payload must be a JSON object")
    participant_id = str(payload.get("participant_id") or "anonymous").strip()[:64]
    event_type = str(payload.get("event_type") or "semlang_session").strip()[:64]
    elapsed_sec = _require_finite_float(payload.get("elapsed_sec", 0.0), "elapsed_sec", minimum=0.0)
    entry = {
        "interaction_id": f"s3int_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')}",
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "participant_id": participant_id,
        "event_type": event_type,
        "elapsed_sec": round(elapsed_sec, 3),
        "scene_id": str(payload.get("scene_id") or ""),
        "utterance": str(payload.get("utterance") or "")[:500],
        "compile_result": payload.get("compile_result"),
        "scene_spec": payload.get("scene_spec"),
        "session_id": str(payload.get("session_id") or ""),
        "params": payload.get("params"),
        "notes": str(payload.get("notes") or "")[:300],
    }
    out_dir = Path(stage_iii_dir) / "interactive_sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / STUDIO3D_INTERACTIONS_JSONL
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {
        "status": "ok",
        "stored_target": f"interactive_sessions/{STUDIO3D_INTERACTIONS_JSONL}",
        "record": entry,
    }


def make_handler(
    pilot_dir: Path,
    web_dir: Path,
    robocoin_dir: Path = DEFAULT_ROBOCOIN_DEMO_DIR,
    formal10_dir: Path = DEFAULT_ROBOCOIN_FORMAL10_DIR,
    route_a_cam_dir: Path = DEFAULT_ROUTE_A_CAM_DIR,
    studio3d_dir: Path = DEFAULT_STUDIO3D_DIR,
    stage_iii_dir: Path = DEFAULT_STAGE_III_DIR,
    studio_vision: StudioVision | None = None,
    hri_rehearsal_dir: Path | None = None,
    hri_backdrop_dir: Path | None = None,
) -> type[SimpleHTTPRequestHandler]:
    """Bind pilot_dir, web_dir & robocoin split dirs into a thread-safe HTTP handler."""
    pilot_dir = pilot_dir.resolve()
    web_dir = web_dir.resolve()
    route_a_cam_dir = route_a_cam_dir.resolve()
    studio3d_dir = studio3d_dir.resolve()
    stage_iii_dir = stage_iii_dir.resolve()
    backdrop = load_backdrop(hri_backdrop_dir) if hri_backdrop_dir else None
    rehearsal = HriRehearsal(hri_rehearsal_dir.resolve(), backdrop=backdrop) if hri_rehearsal_dir else None
    backdrop_files = {}
    if rehearsal and backdrop:
        config = backdrop.client_config()
        backdrop_files = {config["splat_url"]: backdrop.splat, config["photo_url"]: backdrop.photo}
    split_dirs = {
        "demo5": robocoin_dir.resolve(),
        "formal10": formal10_dir.resolve(),
    }

    def _resolve_split_dir(split_name: str | None) -> tuple[str, Path]:
        if split_name == "formal10":
            return "formal10", split_dirs["formal10"]
        return "demo5", split_dirs["demo5"]

    class WebARPilotHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(web_dir), **kwargs)

        def translate_path(self, path: str) -> str:
            file = backdrop_files.get(urlparse(path).path)
            return str(file) if file else super().translate_path(path)

        def end_headers(self) -> None:
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def guess_type(self, path: str) -> str:
            lower = path.lower()
            if lower.endswith(".svg"):
                return "image/svg+xml"
            if lower.endswith(".mp4"):
                return "video/mp4"
            if lower.endswith(".jpg") or lower.endswith(".jpeg"):
                return "image/jpeg"
            return super().guess_type(path)

        def _send_json(self, status_code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_robocoin_media(self, raw_subpath: str) -> None:
            rel_decoded = unquote(raw_subpath).lstrip("/")
            if not rel_decoded or ".." in Path(rel_decoded).parts:
                self.send_error(HTTPStatus.FORBIDDEN, "Invalid media path")
                return
            if rel_decoded.startswith("formal10/"):
                media_root = split_dirs["formal10"]
                rel_sub = rel_decoded[len("formal10/") :]
            elif rel_decoded.startswith("demo5/"):
                media_root = split_dirs["demo5"]
                rel_sub = rel_decoded[len("demo5/") :]
            else:
                media_root = split_dirs["demo5"]
                rel_sub = rel_decoded
            target = (media_root / rel_sub).resolve()
            if not target.is_relative_to(media_root):
                self.send_error(HTTPStatus.FORBIDDEN, "Access denied outside robocoin split")
                return
            if not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, f"Media file not found: {rel_decoded}")
                return

            total_size = target.stat().st_size
            ctype = self.guess_type(str(target))
            range_hdr = self.headers.get("Range")

            start = 0
            end = total_size - 1
            partial = False
            if range_hdr:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                if not match:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Invalid Range header")
                    return
                start_s, end_s = match.groups()
                if start_s == "" and end_s == "":
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Empty Range header")
                    return
                if start_s == "":
                    suffix_len = int(end_s)
                    if suffix_len <= 0:
                        self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, "Zero suffix Range")
                        return
                    start = max(0, total_size - suffix_len)
                    end = total_size - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else total_size - 1
                if total_size == 0 or start >= total_size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.end_headers()
                    return
                end = min(end, total_size - 1)
                partial = True

            length = max(0, end - start + 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
            self.end_headers()

            try:
                with target.open("rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            split_q = qs.get("split", ["demo5"])[0]
            split_name, active_robo_dir = _resolve_split_dir(split_q)
            if parsed.path == "/api/status":
                self._send_json(HTTPStatus.OK, build_status_payload(pilot_dir))
                return
            if parsed.path == "/api/demo-trials":
                rows = _read_jsonl_lines(pilot_dir / DEMO_JSONL_NAME)
                self._send_json(HTTPStatus.OK, {"count": len(rows), "trials": rows})
                return
            if parsed.path == "/api/robocoin/manifest":
                self._send_json(
                    HTTPStatus.OK,
                    build_robocoin_manifest_payload(active_robo_dir, split=split_name),
                )
                return
            if parsed.path == "/api/robocoin/annotations":
                ann_name = _annotations_filename_for_dir(active_robo_dir, split=split_name)
                rows = _read_jsonl_lines(active_robo_dir / ann_name)
                self._send_json(
                    HTTPStatus.OK,
                    {"split": split_name, "annotations_file": ann_name, "count": len(rows), "annotations": rows},
                )
                return
            if parsed.path == "/api/route-a/camera-oblique":
                with _ROUTE_A_CAM_WRITE_LOCK:
                    rows = _read_jsonl_lines(route_a_cam_dir / ROUTE_A_CAM_JSONL)
                    failures = _read_jsonl_lines(route_a_cam_dir / ROUTE_A_CAM_FAILURES_JSONL)
                self._send_json(HTTPStatus.OK, {"count": len(rows), "trials": rows,
                                               "failed_count": len(failures), "failed_attempts": failures})
                return
            if parsed.path == "/api/studio3d/presets":
                randomize = qs.get("randomize", ["0"])[0] in ("1", "true", "yes")
                seed_val = int(qs.get("seed", ["2026"])[0])
                self._send_json(
                    HTTPStatus.OK,
                    _studio3d_presets_payload(studio3d_dir, randomize=randomize, seed=seed_val),
                )
                return
            if parsed.path == "/api/studio3d/scenes":
                rows = _read_jsonl_lines(studio3d_dir / STUDIO3D_SCENES_JSONL)
                self._send_json(HTTPStatus.OK, {"count": len(rows), "scenes": rows})
                return
            if parsed.path == "/api/studio3d/annotations":
                rows = _read_jsonl_lines(studio3d_dir / STUDIO3D_ANNOTATIONS_JSONL)
                self._send_json(HTTPStatus.OK, {"count": len(rows), "annotations": rows})
                return
            if parsed.path == "/api/studio3d/interactions":
                rows = _read_jsonl_lines(stage_iii_dir / "interactive_sessions" / STUDIO3D_INTERACTIONS_JSONL)
                self._send_json(HTTPStatus.OK, {"count": len(rows), "interactions": rows})
                return
            if parsed.path.startswith("/robocoin-media/"):
                self._serve_robocoin_media(parsed.path[len("/robocoin-media/") :])
                return
            if parsed.path == "/":
                self.path = "/index.html"
            super().do_GET()

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            valid_posts = (
                "/api/trial",
                "/api/robocoin/annotations",
                "/api/route-a/camera-oblique",
                "/api/studio3d/scenes",
                "/api/studio3d/annotations",
                "/api/studio3d/predict_wm",
                "/api/studio3d/belief_view",
                "/api/studio3d/semlang_compile",
                "/api/studio3d/interactions",
                "/api/studio3d/rehearsal",
            )
            if parsed.path not in valid_posts or (parsed.path == "/api/studio3d/rehearsal" and rehearsal is None):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {parsed.path}"})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0 or content_len > 1_000_000:
                    raise ValueError(f"Invalid Content-Length: {content_len}")
                body = self.rfile.read(content_len)
                payload = json.loads(body.decode("utf-8"))
                if parsed.path == "/api/robocoin/annotations":
                    qs = parse_qs(parsed.query)
                    split_req = qs.get("split", [payload.get("split", "demo5")])[0]
                    split_name, active_robo_dir = _resolve_split_dir(split_req)
                    result = record_robocoin_annotation(
                        payload,
                        robocoin_dir=active_robo_dir,
                        split=split_name,
                    )
                elif parsed.path == "/api/route-a/camera-oblique":
                    result = record_route_a_camera_oblique(payload, cam_dir=route_a_cam_dir)
                elif parsed.path == "/api/studio3d/scenes":
                    result = record_studio3d_scene(payload, studio3d_dir=studio3d_dir)
                elif parsed.path == "/api/studio3d/annotations":
                    result = record_studio3d_annotation(payload, studio3d_dir=studio3d_dir)
                elif parsed.path == "/api/studio3d/predict_wm":
                    result = predict_studio3d_world_model(payload, studio3d_dir=studio3d_dir)
                elif parsed.path == "/api/studio3d/belief_view":
                    result = compute_studio3d_belief_view(payload, studio3d_dir=studio3d_dir, studio_vision=studio_vision)
                elif parsed.path == "/api/studio3d/semlang_compile":
                    result = compile_studio3d_semlang(payload, studio3d_dir=studio3d_dir)
                    record_studio3d_interaction(
                        {**payload, "event_type": "web_semlang_compile", "compile_result": result,
                         "scene_id": (payload.get("scene_spec") or {}).get("scene_id", "")},
                        stage_iii_dir=stage_iii_dir,
                    )
                elif parsed.path == "/api/studio3d/interactions":
                    result = record_studio3d_interaction(payload, stage_iii_dir=stage_iii_dir)
                elif parsed.path == "/api/studio3d/rehearsal":
                    result = rehearsal.advance(payload)
                else:
                    result = record_webar_ui_trial(payload, pilot_dir=pilot_dir)
                self._send_json(HTTPStatus.OK, result)
            except (json.JSONDecodeError, ValueError, SchemaValidationError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": str(exc)})

    return WebARPilotHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve WebAR BBO browser prototype and pilot API.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_DIR, help="Pilot artifact dir")
    parser.add_argument("--web-dir", type=Path, default=DEFAULT_WEB_DIR, help="Static WebAR web root")
    parser.add_argument(
        "--robocoin-dir",
        type=Path,
        default=DEFAULT_ROBOCOIN_DEMO_DIR,
        help="Prepared RoboCOIN demo5 media dir",
    )
    parser.add_argument(
        "--formal10-dir",
        type=Path,
        default=DEFAULT_ROBOCOIN_FORMAL10_DIR,
        help="Prepared RoboCOIN formal10 unseen media dir",
    )
    parser.add_argument("--open", action="store_true", help="Open browser tab after startup")
    parser.add_argument("--studio3d-dir", type=Path, default=DEFAULT_STUDIO3D_DIR)
    parser.add_argument("--route-a-cam-dir", type=Path, default=DEFAULT_ROUTE_A_CAM_DIR)
    parser.add_argument("--studio3d-autobio-dir", type=Path, help="Enable live Studio RGB grounding with AutoBio")
    parser.add_argument("--hri-rehearsal-dir", type=Path, help="Enable synthetic HRI rehearsal and store its logs here")
    parser.add_argument("--hri-backdrop-dir", type=Path, help="Use a registered image and Gaussian splat from scene.json")
    args = parser.parse_args()
    if args.hri_backdrop_dir and not args.hri_rehearsal_dir:
        parser.error("--hri-backdrop-dir requires --hri-rehearsal-dir")

    handler_cls = make_handler(
        args.pilot_dir,
        args.web_dir,
        robocoin_dir=args.robocoin_dir,
        formal10_dir=args.formal10_dir,
        route_a_cam_dir=args.route_a_cam_dir,
        studio3d_dir=args.studio3d_dir.resolve(),
        studio_vision=StudioVision(args.studio3d_autobio_dir, args.studio3d_dir) if args.studio3d_autobio_dir else None,
        hri_rehearsal_dir=args.hri_rehearsal_dir,
        hri_backdrop_dir=args.hri_backdrop_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}/"
    print(f"WebAR Pilot server listening on {url}")
    print(f"  RoboCOIN Video Demo : {url}video_demo.html")
    print(f"  Static web root     : {args.web_dir}")
    print(f"  Pilot log dir       : {args.pilot_dir}")
    print(f"  RoboCOIN media dir  : {args.robocoin_dir}")
    print("  Honesty gate        : demo/video clicks NEVER mutate frozen pilot_trials.csv")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down WebAR Pilot server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
