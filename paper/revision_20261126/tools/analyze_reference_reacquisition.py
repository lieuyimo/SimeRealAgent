"""Measure reference reacquisition from recorded tabletop clips and surveyed heights."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from analyze_camera_calibration import BOARD_MARKER_CENTERS, _marker_world_corners


REFERENCE_IDS = (10, 11, 12)
TARGET_ID = 13
TOLERANCE_MM = 6.0
MAX_SPREAD_MM = 12.0
MAX_REACQUISITION_ATTEMPTS = 5
OCCLUSIONS = ("clear", "one_covered", "two_covered")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def detect_markers(detector, image):
    corners, ids, _ = detector.detectMarkers(image)
    return {int(marker): points.reshape(4, 2) for marker, points in zip(
        ids.ravel() if ids is not None else (), corners
    )}


def load_base_pose(path, detector, K, distortion, size, board_scale):
    image = cv2.imread(str(path))
    if image is None or image.shape[1::-1] != size:
        raise ValueError(f"{path}: base image must match calibrated resolution {size}")
    detected = detect_markers(detector, image)
    if not set(BOARD_MARKER_CENTERS).issubset(detected):
        raise ValueError(f"{path}: base image requires all four tabletop markers")
    xyz = np.vstack([_marker_world_corners(marker) * board_scale for marker in BOARD_MARKER_CENTERS])
    pixels = np.vstack([detected[marker] for marker in BOARD_MARKER_CENTERS])
    ok, rvec, tvec = cv2.solvePnP(xyz, pixels, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError(f"{path}: tabletop pose could not be fitted")
    rotation, _ = cv2.Rodrigues(rvec)
    origin = (-rotation.T @ tvec).ravel()
    fitted, _ = cv2.projectPoints(xyz, rvec, tvec, K, distortion)
    rms = float(np.sqrt(np.mean(np.sum((fitted.reshape(-1, 2) - pixels) ** 2, axis=1))))
    return rotation, origin, rms


def marker_height(corners, rotation, origin, K, distortion, plane_y_mm):
    points = cv2.undistortPoints(corners.astype(np.float64), K, distortion).reshape(4, 2)
    homogeneous = np.column_stack((points, np.ones(4)))
    center = np.cross(np.cross(homogeneous[0], homogeneous[2]),
                      np.cross(homogeneous[1], homogeneous[3]))
    if abs(center[2]) < 1e-12:
        return None
    direction = rotation.T @ (center / center[2])
    if abs(direction[1]) < 1e-9:
        return None
    depth = (plane_y_mm - origin[1]) / direction[1]
    return float(origin[2] + depth * direction[2]) if depth > 0 else None


def measure_frame(markers, rotation, origin, K, distortion, fixture, offset):
    heights = {}
    for marker in (*REFERENCE_IDS, TARGET_ID):
        if marker in markers:
            heights[marker] = marker_height(
                markers[marker], rotation, origin, K, distortion, fixture["plane_y_mm"]
            )
    errors = {
        marker: heights[marker] + offset - fixture["reference_heights_mm"][str(marker)]
        for marker in REFERENCE_IDS if heights.get(marker) is not None
    }
    spread = max(errors.values()) - min(errors.values()) if errors else None
    available = len(errors) >= 2 and spread <= MAX_SPREAD_MM
    target = heights.get(TARGET_ID)
    return {
        "detected_ids": sorted(markers),
        "reference_errors_mm": errors,
        "spread_mm": spread,
        "available": available,
        "offset_estimate_mm": median(errors.values()) if available else None,
        "target_error_mm": (
            target + offset - fixture["target_height_mm"] if target is not None else None
        ),
    }


def evaluate_clip(path, trial, detector, K, distortion, size, fixture, pose):
    rotation, origin, rms = pose
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"{path}: clip cannot be decoded or lacks frame rate")
        decision = trial["decision_frame"]
        cue = trial["cue_frame"]
        if type(decision) is not int or type(cue) is not int or not 0 <= decision < cue:
            raise ValueError(f"{path}: expected 0 <= decision_frame < cue_frame")
        offset = float(trial["offset_mm"])
        step = max(1, round(fps))
        if cue + MAX_REACQUISITION_ATTEMPTS * step >= video.get(cv2.CAP_PROP_FRAME_COUNT):
            raise ValueError(f"{path}: record the entire five-attempt window, even after a successful read")

        def sample(index):
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = video.read()
            if not ok:
                return {"frame": index, "available": False, "failure": "frame_unreadable"}
            if image.shape[1::-1] != size:
                raise ValueError(f"{path}: clip must match calibrated resolution {size}")
            markers = detect_markers(detector, image)
            return {"frame": index, **measure_frame(
                markers, rotation, origin, K, distortion, fixture, offset
            )}

        initial = sample(decision)
        attempts = []
        recovered = None
        for attempt in range(1, MAX_REACQUISITION_ATTEMPTS + 1):
            frame = cue + attempt * step
            check = {"attempt": attempt, "elapsed_s": (frame - cue) / fps, **sample(frame)}
            attempts.append(check)
            if check["available"]:
                recovered = check
                break
    finally:
        video.release()

    estimate = recovered["offset_estimate_mm"] if recovered else None
    target = recovered["target_error_mm"] if recovered else None
    return {
        **trial,
        "video_sha256": digest(path),
        "fps": fps,
        "base_pose_rms_px": rms,
        "initial": initial,
        "attempts": attempts,
        "reacquired": recovered is not None,
        "reacquisition_time_s": recovered["elapsed_s"] if recovered else None,
        "reacquisition_attempt_count": len(attempts),
        "estimated_offset_minus_injected_mm": estimate - offset if recovered else None,
        "threshold_agrees_with_injection": (
            (abs(estimate) > TOLERANCE_MM) == (abs(offset) > TOLERANCE_MM) if recovered else None
        ),
        "same_frame_target_error_before_mm": target,
        "same_frame_target_error_after_mm": target - estimate if target is not None else None,
    }


def summarize(rows):
    successes = [r for r in rows if r["reacquired"]]
    target_pairs = [r for r in successes if r["same_frame_target_error_after_mm"] is not None]
    return {
        "n_trials": len(rows),
        "n_stations": len({r["station_id"] for r in rows}),
        "n_decision_available": sum(r["initial"]["available"] for r in rows),
        "n_reacquired": len(successes),
        "reacquisition_rate": len(successes) / len(rows),
        "median_attempts_when_reacquired": (
            median(r["reacquisition_attempt_count"] for r in successes) if successes else None
        ),
        "median_seconds_when_reacquired": (
            median(r["reacquisition_time_s"] for r in successes) if successes else None
        ),
        "n_threshold_agreements": sum(r["threshold_agrees_with_injection"] for r in successes),
        "median_absolute_offset_error_mm": (
            median(abs(r["estimated_offset_minus_injected_mm"]) for r in successes) if successes else None
        ),
        "n_target_pairs": len(target_pairs),
        "target_mae_before_mm": (
            mean(abs(r["same_frame_target_error_before_mm"]) for r in target_pairs) if target_pairs else None
        ),
        "target_mae_after_mm": (
            mean(abs(r["same_frame_target_error_after_mm"]) for r in target_pairs) if target_pairs else None
        ),
    }


def analyze(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    intrinsics_path = root / manifest["intrinsics"]
    intrinsics = json.loads(intrinsics_path.read_text(encoding="utf-8"))
    K = np.asarray(intrinsics["K"], dtype=np.float64)
    distortion = np.asarray(intrinsics["dist_coeffs"], dtype=np.float64)
    size = tuple(intrinsics["image_size_px"])
    fixture = manifest["fixture"]
    if manifest["data_origin"] not in ("physical_tabletop", "synthetic_smoke"):
        raise ValueError("Set data_origin to physical_tabletop or synthetic_smoke")
    if set(fixture["reference_heights_mm"]) != {str(i) for i in REFERENCE_IDS}:
        raise ValueError("Supply independently surveyed heights for marker IDs 10, 11 and 12")
    if not all(np.isfinite(float(x)) for x in (
        fixture["plane_y_mm"], fixture["target_height_mm"], *fixture["reference_heights_mm"].values()
    )):
        raise ValueError("Fixture dimensions must be finite")
    if not manifest["trials"]:
        raise ValueError("The manifest has no trial clips")
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), parameters
    )
    poses = {}
    base_hashes = {}
    for station, entry in manifest["stations"].items():
        base_path = root / entry["base_image"]
        scale = float(entry["board_scale"])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{station}: invalid measured board scale")
        poses[station] = load_base_pose(base_path, detector, K, distortion, size, scale)
        base_hashes[station] = digest(base_path)

    rows = []
    seen = set()
    grouped = defaultdict(list)
    by_offset = defaultdict(list)
    for trial in manifest["trials"]:
        trial_id = trial["trial_id"]
        condition = trial["occlusion"]
        if trial_id in seen or condition not in OCCLUSIONS or not np.isfinite(float(trial["offset_mm"])):
            raise ValueError(f"{trial_id}: duplicate trial or invalid occlusion/offset")
        seen.add(trial_id)
        station = trial["station_id"]
        row = evaluate_clip(root / trial["video"], trial, detector, K, distortion, size, fixture, poses[station])
        rows.append(row)
        grouped[station, condition].append(row)
        by_offset[condition, float(trial["offset_mm"])].append(row)

    return {
        "data_origin": manifest["data_origin"],
        "offset_source": "injected vertical mapping translation",
        "manifest_sha256": digest(manifest_path),
        "intrinsics_sha256": digest(intrinsics_path),
        "base_images_sha256": base_hashes,
        "threshold_mm": TOLERANCE_MM,
        "max_spread_mm": MAX_SPREAD_MM,
        "attempt_budget": MAX_REACQUISITION_ATTEMPTS,
        "overall": summarize(rows),
        "by_station_and_occlusion": [
            {"station_id": station, "occlusion": condition, **summarize(values)}
            for (station, condition), values in sorted(grouped.items())
        ],
        "by_occlusion_and_offset": [
            {"occlusion": condition, "injected_offset_mm": offset, **summarize(values)}
            for (condition, offset), values in sorted(by_offset.items())
        ],
        "trials": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.manifest)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
