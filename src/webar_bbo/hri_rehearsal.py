"""Durable, within-subject HRI rehearsal with synthetic Studio scenes."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import re
from threading import Lock
from time import time
from typing import Any

from webar_bbo.hri_backdrop import HRI_HEIGHT, HRI_WIDTH, HriBackdrop
from webar_bbo.virtual_space import (
    VirtualSceneSpec,
    default_studio_presets,
    intersect_ray_with_tube_cylinder,
    pixel_to_world_ray,
)

ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
TUBE_XY = ((0.28, -0.14), (0.35, -0.14), (0.28, -0.20), (0.35, -0.20))
GRASP_BAND_MM = (70, 82)
TIME_LIMIT_SEC = 90
TLX_ITEMS = ("mental", "physical", "temporal", "performance", "effort", "frustration")


def rehearsal_assignment(participant: str) -> list[dict[str, Any]]:
    if not isinstance(participant, str) or not re.fullmatch(r"R[0-9]{3}", participant):
        raise ValueError("Enter a rehearsal code from R000 to R999.")
    number = int(participant[1:])
    return [
        {
            "period": i + 1,
            "condition": condition,
            "orbit": condition in "CD",
            "belief_on": condition in "BD",
            "task": (i + number // 4) % len(TUBE_XY),
        }
        for i, condition in enumerate(ORDERS[number % len(ORDERS)])
    ]


def rehearsal_scene(task: int) -> VirtualSceneSpec:
    scene = default_studio_presets()["cluttered_wet_s0"]
    x, y = TUBE_XY[task]
    camera = replace(scene.camera, width_px=HRI_WIDTH, height_px=HRI_HEIGHT)
    return replace(
        scene,
        scene_id=f"hri_rehearsal_{task + 1}",
        source_pos_m=(x, y, scene.table_z_m),
        target_pos_m=(x, -y, scene.table_z_m),
        camera=camera,
        barrier=replace(scene.barrier, include_cryo_collar=False),
        grounding=replace(
            scene.grounding, drift_offset_mm=26.0, pnp_reproj_err_px=1.6, is_low_residual_fn=True
        ),
    )


class HriRehearsal:
    def __init__(self, directory: Path, *, time_limit: float = TIME_LIMIT_SEC, backdrop: HriBackdrop | None = None):
        self.log_path = directory / "hri_rehearsal.jsonl"
        self.time_limit = time_limit
        self.lock = Lock()
        self.backdrop = backdrop

    def advance(self, request: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise ValueError("JSON object required.")
        participant = request.get("participant")
        assignments = rehearsal_assignment(participant)
        action = request.get("action")
        if action not in ("status", "start", "click", "realign", "repick", "stop", "ratings"):
            raise ValueError("Unknown rehearsal action.")
        request_id = request.get("request_id")
        if action != "status" and (
            not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,60}", request_id)
            or type(request.get("period")) is not int
        ):
            raise ValueError("A period and request ID are required.")

        with self.lock:
            events = []
            if self.log_path.is_file():
                with self.log_path.open(encoding="utf-8") as stream:
                    events = [row for line in stream if (row := json.loads(line))["participant"] == participant]
            backdrop_id = self.backdrop.asset_id if self.backdrop else None
            if any(row.get("backdrop_id") != backdrop_id for row in events):
                raise ValueError("This code was used with another backdrop. Use a new rehearsal code.")
            period = 1 + sum(row["event"] == "ratings" for row in events)
            if period > len(assignments):
                return {"state": "complete", "period": period}

            trial = assignments[period - 1]
            rows = [row for row in events if row["period"] == period]
            scene = rehearsal_scene(trial["task"])
            if self.backdrop:
                scene.camera = self.backdrop.camera
            presentation = ("splat" if trial["orbit"] else "photo") if self.backdrop else (
                "orbit_canvas" if trial["orbit"] else "fixed_canvas"
            )
            started = next((row for row in rows if row["event"] == "start"), None)
            # Sessions started with the original six-item form can still resume.
            trust_required = started is None or started.get("trust_required", False)
            stopped = next((row for row in rows if row["event"] == "finish"), None)
            now = time()

            def append(event: str, **fields: Any) -> dict[str, Any]:
                row = {
                    "dataset": "synthetic_hri_rehearsal",
                    "participant": participant, **trial,
                    "scene_id": scene.scene_id,
                    "backdrop_id": backdrop_id,
                    "presentation": presentation,
                    "timestamp": now,
                    "event": event,
                    **fields,
                }
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                return row

            deadline = started["deadline"] if started else None
            if started and not stopped and now >= deadline:
                stopped = append("finish", reason="timeout", elapsed_sec=started["limit_sec"])
            elapsed = max(0, now - started["timestamp"]) if started else 0.0
            realigned = any(row["event"] == "realign" for row in rows)
            if realigned:
                scene.grounding = replace(
                    scene.grounding, drift_offset_mm=0.0, pnp_reproj_err_px=1.5, is_low_residual_fn=False
                )

            duplicate = any(row.get("request_id") == request_id for row in events if request_id)
            if action != "status" and not duplicate and request["period"] == period:
                if action == "start" and not started:
                    deadline = now + self.time_limit
                    started = append("start", deadline=deadline, limit_sec=self.time_limit, trust_required=trust_required, request_id=request_id)
                elif started and not stopped and action in ("click", "realign", "repick", "stop"):
                    fields = {"elapsed_sec": round(elapsed, 3), "request_id": request_id}
                    if action == "click":
                        click = self._score_click(request, scene, trial["orbit"])
                        if click["in_band"]:
                            stopped = append("finish", reason="success", **click, **fields)
                        else:
                            rows.append(append("click", **click, **fields))
                    elif action == "stop":
                        stopped = append("finish", reason="stopped", **fields)
                    else:
                        rows.append(append(action, **fields))
                        if action == "realign":
                            scene.grounding = replace(
                                scene.grounding, drift_offset_mm=0.0, pnp_reproj_err_px=1.5,
                                is_low_residual_fn=False,
                            )
                elif stopped and action == "ratings":
                    ratings = request.get("ratings")
                    if (not isinstance(ratings, dict) or set(ratings) != set(TLX_ITEMS)
                            or any(type(value) is not int or not 0 <= value <= 100 for value in ratings.values())):
                        raise ValueError("Enter all six ratings as integers from 0 to 100.")
                    trust = request.get("trust")
                    if (trust_required or trust is not None) and (type(trust) is not int or not 0 <= trust <= 100):
                        raise ValueError("Enter a trust rating from 0 to 100.")
                    append("ratings", ratings=ratings, trust=trust, request_id=request_id)
                    state = "complete" if period == len(assignments) else "ready"
                    return {"state": state, "period": period + 1}

            # A retried click gets the same feedback. A new decision clears it.
            last_action = next((row for row in reversed(rows) if row["event"] in ("click", "realign", "repick")), {})
            feedback = last_action if last_action.get("event") == "click" else {}
            return {
                "state": "finished" if stopped else "active" if started else "ready",
                **trial,
                "backdrop": self.backdrop.client_config() if self.backdrop else None,
                "scene": scene.to_dict() if started and not stopped else None,
                "band_mm": GRASP_BAND_MM,
                "trust_required": trust_required,
                "remaining_sec": max(0, deadline - now) if deadline is not None and not stopped else None,
                "reason": stopped["reason"] if stopped else None,
                "selection_mm": feedback.get("height_mm"),
                "placement_mm": feedback.get("placement_mm"),
                "clicked": bool(feedback),
            }

    @staticmethod
    def _score_click(request: dict[str, Any], scene: VirtualSceneSpec, orbit: bool) -> dict[str, Any]:
        pixel = request.get("pixel")
        if (not isinstance(pixel, list) or len(pixel) != 2
                or any(type(coord) not in (int, float) or not math.isfinite(coord)
                       for coord in pixel)
                or not (0 <= pixel[0] <= scene.camera.width_px and 0 <= pixel[1] <= scene.camera.height_px)):
            raise ValueError("Click must be inside the study canvas.")
        camera = scene.camera
        if orbit:
            position = request.get("camera_pos")
            if (not isinstance(position, list) or len(position) != 3
                    or any(type(coord) not in (int, float) or not math.isfinite(coord) for coord in position)
                    or not 0.43 <= math.dist(position, camera.lookat_m) <= 2.62):
                raise ValueError("Orbit camera position is outside the study workspace.")
            camera = replace(camera, pos_m=tuple(position))
        origin, ray = pixel_to_world_ray(*pixel, camera)
        hit = intersect_ray_with_tube_cylinder(
            origin, ray, scene.source_pos_m, scene.tube.radius_m, scene.tube.height_m
        )
        height = (hit[2] - scene.source_pos_m[2]) * 1000 if hit else None
        if height is not None and not 0 <= height <= scene.tube.height_m * 1000:
            height = None
        placement = height + scene.grounding.drift_offset_mm if height is not None else None
        in_band = placement is not None and GRASP_BAND_MM[0] <= placement <= GRASP_BAND_MM[1]
        return {
            "pixel": pixel,
            "camera_pos": camera.pos_m,
            "height_mm": height,
            "placement_mm": placement,
            "drift_mm": scene.grounding.drift_offset_mm,
            "error_mm": abs(placement - sum(GRASP_BAND_MM) / 2) if placement is not None else None,
            "in_band": in_band,
        }
