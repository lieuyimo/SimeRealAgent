#!/usr/bin/env python3
"""Generate 20 MuJoCo 3.3.0 AutoBio tabletop visual stimuli for the 2x3 HRI study.

Produces crisp 960x540 PNG images under ``study/web/stimuli/``:
  - S1_v0.png .. S1_v5.png  (6 variants; displayed AR crosshair 102 mm near cap, barrel click 76 mm)
  - S2_v0.png .. S2_v5.png  (6 variants; displayed AR crosshair aligned on low barrel 60 mm)
  - S3_v0.png .. S3_v5.png  (6 variants; displayed AR crosshair aligned on mid-barrel 76 mm)
  - P1.png, P2.png          (2 practice scenes)
  - manifest.json           (metadata & scenario/variant mapping for all 20 PNGs)

Strict anti-leakage policy:
  Images contain ONLY real AutoBio MuJoCo tabletop renderings plus purely
  geometric, language-neutral AR overlays (neutral millimeter scale ticks,
  unlabeled click marker, cyan AR crosshair reticle, and numeric displayed
  height readout matching ``displayed_height_mm`` only). No scenario IDs,
  no action labels, no ground-truth heights, and no drift/cause text are ever
  drawn onto any image.

Usage:
  MUJOCO_GL=egl PYTHONPATH=src third_party/.venv_autobio/bin/python \\
      paper/revision_20261126/study/render_stimuli.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Configure headless EGL & writable matplotlib cache before importing MuJoCo/AutoBio.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
STUDY_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = STUDY_DIR / "web" / "stimuli"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(AUTOBIO_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOBIO_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from hri_study import variant_spec_for  # noqa: E402

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from webar_bbo.autobio_evaluator import (  # noqa: E402
    _attach_autobio_lab_props,
    _configure_cluttered_wet_spec,
)
from webar_bbo.virtual_space import (  # noqa: E402
    VirtualCameraSpec,
    build_camera_basis,
    camera_basis_to_mujoco_quat,
    project_world_to_pixel,
)

# Output resolution and supersampling factor for crisp anti-aliased rendering.
OUT_W = 960
OUT_H = 540
SUPERSAMPLE = 2  # Render at 1920x1080 then downsample via LANCZOS.

# Macro optical zoom inset geometry (top-left of 960x540 frame).
INSET_X = 16
INSET_Y = 16
INSET_W = 232
INSET_H = 252
INSET_RADIUS = 12
INSET_FOVY = 16.8

# Six distinct source/target rack slots matching VARIANTS v0..v5.
VARIANT_LAYOUTS: tuple[dict[str, Any], ...] = (
    {
        "variant_idx": 0,
        "source_slot": (1, 0),  # (0.282, -0.128)
        "target_slot": (1, 4),  # (0.282,  0.128)
        "cam_azim_deg": -17.0,
        "cam_elev_deg": 23.5,
        "cam_dist_m": 0.84,
        "fovy_deg": 39.0,
        "arm_delta": (-0.06, -0.05, 0.04, -0.03, 0.04, 0.05),
        "barrier_h": 0.172,
        "barrier_rgba": (0.23, 0.34, 0.47, 0.96),
        "prop_shift_x": 0.00,
    },
    {
        "variant_idx": 1,
        "source_slot": (0, 1),  # (0.318, -0.164)
        "target_slot": (0, 3),  # (0.318,  0.164)
        "cam_azim_deg": -20.0,
        "cam_elev_deg": 22.5,
        "cam_dist_m": 0.86,
        "fovy_deg": 38.8,
        "arm_delta": (0.04, -0.02, -0.02, 0.02, 0.08, -0.04),
        "barrier_h": 0.184,
        "barrier_rgba": (0.26, 0.36, 0.44, 0.96),
        "prop_shift_x": -0.02,
    },
    {
        "variant_idx": 2,
        "source_slot": (1, 2),  # (0.282, -0.200)
        "target_slot": (1, 2),  # (0.282,  0.200)
        "cam_azim_deg": -14.5,
        "cam_elev_deg": 24.5,
        "cam_dist_m": 0.87,
        "fovy_deg": 39.5,
        "arm_delta": (-0.10, 0.02, 0.05, -0.04, 0.02, 0.08),
        "barrier_h": 0.168,
        "barrier_rgba": (0.21, 0.37, 0.49, 0.96),
        "prop_shift_x": 0.02,
    },
    {
        "variant_idx": 3,
        "source_slot": (0, 2),  # (0.318, -0.200)
        "target_slot": (0, 2),  # (0.318,  0.200)
        "cam_azim_deg": -22.0,
        "cam_elev_deg": 22.0,
        "cam_dist_m": 0.87,
        "fovy_deg": 39.0,
        "arm_delta": (0.07, -0.06, 0.03, 0.04, 0.10, -0.06),
        "barrier_h": 0.190,
        "barrier_rgba": (0.29, 0.35, 0.42, 0.96),
        "prop_shift_x": -0.015,
    },
    {
        "variant_idx": 4,
        "source_slot": (1, 1),  # (0.282, -0.164)
        "target_slot": (1, 3),  # (0.282,  0.164)
        "cam_azim_deg": -16.0,
        "cam_elev_deg": 23.2,
        "cam_dist_m": 0.85,
        "fovy_deg": 39.0,
        "arm_delta": (-0.02, 0.04, -0.03, 0.01, 0.05, 0.03),
        "barrier_h": 0.178,
        "barrier_rgba": (0.24, 0.32, 0.46, 0.96),
        "prop_shift_x": 0.015,
    },
    {
        "variant_idx": 5,
        "source_slot": (0, 0),  # (0.318, -0.128)
        "target_slot": (0, 4),  # (0.318,  0.128)
        "cam_azim_deg": -21.0,
        "cam_elev_deg": 24.0,
        "cam_dist_m": 0.84,
        "fovy_deg": 38.8,
        "arm_delta": (0.02, -0.04, 0.02, -0.02, 0.06, -0.02),
        "barrier_h": 0.186,
        "barrier_rgba": (0.22, 0.36, 0.45, 0.96),
        "prop_shift_x": -0.008,
    },
)

# Subtle per-scenario camera & arm offsets so S1_v{k}, S2_v{k}, S3_v{k} are each distinct captures
# while preserving matched workspace framing and strict visual neutrality across scenarios.
SCENARIO_JITTER: dict[str, dict[str, float]] = {
    "S1": {"azim": 0.0, "elev": 0.0, "dist": 0.00, "pan": 0.00},
    "S2": {"azim": 1.6, "elev": -0.8, "dist": 0.01, "pan": -0.05},
    "S3": {"azim": -1.4, "elev": 0.7, "dist": 0.015, "pan": 0.05},
}


@dataclass(frozen=True)
class StimulusSpec:
    stimulus_id: str
    filename: str
    scenario: str
    variant_idx: int | None
    practice: bool
    true_height_mm: float
    displayed_height_mm: float
    drift_mm: float
    grip_cue: str
    source_slot: tuple[int, int]
    target_slot: tuple[int, int]
    cam_azim_deg: float
    cam_elev_deg: float
    cam_dist_m: float
    fovy_deg: float
    arm_delta: tuple[float, float, float, float, float, float]
    barrier_h: float
    barrier_rgba: tuple[float, float, float, float]
    prop_shift_x: float


def build_stimulus_specs(
    p1_scenario: str = "S1",
    p2_scenario: str = "S3",
) -> list[StimulusSpec]:
    """Build deterministic specs for all 20 study stimuli (18 scored + 2 practice).

    Pulls per-variant ``true_height_mm``, ``displayed_height_mm``, ``drift_mm``, and
    ``grip_cue`` directly from ``hri_study.variant_spec_for`` so rendered visuals match
    the matched displayed-height counter-pairs 1:1.
    """
    specs: list[StimulusSpec] = []

    for scen in ("S1", "S2", "S3"):
        jit = SCENARIO_JITTER[scen]
        for lay in VARIANT_LAYOUTS:
            vidx = int(lay["variant_idx"])
            vid = f"{scen}_v{vidx}"
            vspec = variant_spec_for(scen, vid, practice=False)
            ad = lay["arm_delta"]
            specs.append(
                StimulusSpec(
                    stimulus_id=vid,
                    filename=f"{vid}.png",
                    scenario=scen,
                    variant_idx=vidx,
                    practice=False,
                    true_height_mm=float(vspec["true_height_mm"]),
                    displayed_height_mm=float(vspec["displayed_height_mm"]),
                    drift_mm=float(vspec["drift_mm"]),
                    grip_cue=str(vspec.get("grip_cue", "normal")),
                    source_slot=tuple(lay["source_slot"]),
                    target_slot=tuple(lay["target_slot"]),
                    cam_azim_deg=float(lay["cam_azim_deg"]) + jit["azim"],
                    cam_elev_deg=float(lay["cam_elev_deg"]) + jit["elev"],
                    cam_dist_m=float(lay["cam_dist_m"]) + jit["dist"],
                    fovy_deg=float(lay["fovy_deg"]),
                    arm_delta=(ad[0] + jit["pan"], ad[1], ad[2], ad[3], ad[4], ad[5]),
                    barrier_h=float(lay["barrier_h"]),
                    barrier_rgba=tuple(lay["barrier_rgba"]),
                    prop_shift_x=float(lay["prop_shift_x"]),
                )
            )

    # Practice scenes P1 and P2 use dedicated rack slots and camera angles distinct from S1..S3.
    p1_vspec = variant_spec_for(p1_scenario, "P1", practice=True)
    p2_vspec = variant_spec_for(p2_scenario, "P2", practice=True)
    specs.append(
        StimulusSpec(
            stimulus_id="P1",
            filename="P1.png",
            scenario=p1_scenario,
            variant_idx=None,
            practice=True,
            true_height_mm=float(p1_vspec["true_height_mm"]),
            displayed_height_mm=float(p1_vspec["displayed_height_mm"]),
            drift_mm=float(p1_vspec["drift_mm"]),
            grip_cue=str(p1_vspec.get("grip_cue", "normal")),
            source_slot=(0, 3),  # (0.318, -0.236)
            target_slot=(0, 1),  # (0.318,  0.236)
            cam_azim_deg=-18.5,
            cam_elev_deg=23.2,
            cam_dist_m=0.88,
            fovy_deg=39.2,
            arm_delta=(-0.04, -0.03, 0.03, 0.01, 0.07, -0.02),
            barrier_h=0.176,
            barrier_rgba=(0.25, 0.35, 0.46, 0.96),
            prop_shift_x=0.005,
        )
    )
    specs.append(
        StimulusSpec(
            stimulus_id="P2",
            filename="P2.png",
            scenario=p2_scenario,
            variant_idx=None,
            practice=True,
            true_height_mm=float(p2_vspec["true_height_mm"]),
            displayed_height_mm=float(p2_vspec["displayed_height_mm"]),
            drift_mm=float(p2_vspec["drift_mm"]),
            grip_cue=str(p2_vspec.get("grip_cue", "normal")),
            source_slot=(1, 3),  # (0.282, -0.236)
            target_slot=(1, 1),  # (0.282,  0.236)
            cam_azim_deg=-16.0,
            cam_elev_deg=24.0,
            cam_dist_m=0.88,
            fovy_deg=39.5,
            arm_delta=(0.05, -0.01, 0.01, -0.02, 0.05, 0.04),
            barrier_h=0.180,
            barrier_rgba=(0.22, 0.35, 0.48, 0.96),
            prop_shift_x=-0.010,
        )
    )
    return specs


def _load_font(size: int, *, mono: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-Bold.otf",
            "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
            "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _surface_point_toward_cam(
    tube_base: tuple[float, float, float],
    cam_pos: tuple[float, float, float],
    height_mm: float,
    tube_radius_m: float = 0.0145,
) -> tuple[float, float, float]:
    sx, sy, sz = tube_base
    dx = cam_pos[0] - sx
    dy = cam_pos[1] - sy
    norm = max(1e-6, math.hypot(dx, dy))
    return (
        sx + tube_radius_m * (dx / norm),
        sy + tube_radius_m * (dy / norm),
        sz + height_mm / 1000.0,
    )


def _draw_click_dot(draw: ImageDraw.ImageDraw, u: float, v: float, *, scale: float = 1.0) -> None:
    """Draw a purely geometric unlabeled white concentric physical click marker."""
    r_outer = 6.5 * scale
    r_inner = 2.8 * scale
    # Subtle dark contrast halo so white ring stays crisp on bright polypropylene barrel.
    draw.ellipse(
        (u - r_outer - 1.5, v - r_outer - 1.5, u + r_outer + 1.5, v + r_outer + 1.5),
        outline=(15, 23, 42, 225),
        width=max(2, int(round(2.4 * scale))),
    )
    draw.ellipse(
        (u - r_outer, v - r_outer, u + r_outer, v + r_outer),
        outline=(255, 255, 255, 245),
        width=max(2, int(round(1.8 * scale))),
    )
    draw.ellipse(
        (u - r_inner - 1.0, v - r_inner - 1.0, u + r_inner + 1.0, v + r_inner + 1.0),
        fill=(15, 23, 42, 215),
    )
    draw.ellipse(
        (u - r_inner, v - r_inner, u + r_inner, v + r_inner),
        fill=(255, 255, 255, 255),
    )


def _draw_ar_crosshair(
    draw: ImageDraw.ImageDraw,
    u: float,
    v: float,
    *,
    scale: float = 1.0,
) -> None:
    """Draw a uniform neutral cyan AR crosshair reticle at displayed_height_mm."""
    r = 12.5 * scale
    arm_in = 6.0 * scale
    arm_out = 18.5 * scale
    w_halo = max(3, int(round(3.6 * scale)))
    w_fg = max(2, int(round(2.0 * scale)))
    halo = (8, 18, 32, 230)
    cyan = (0, 229, 255, 255)

    # Dark contrast halo
    draw.ellipse((u - r, v - r, u + r, v + r), outline=halo, width=w_halo)
    for dx0, dy0, dx1, dy1 in (
        (-arm_out, 0, -arm_in, 0),
        (arm_in, 0, arm_out, 0),
        (0, -arm_out, 0, -arm_in),
        (0, arm_in, 0, arm_out),
    ):
        draw.line((u + dx0, v + dy0, u + dx1, v + dy1), fill=halo, width=w_halo)

    # Crisp cyan reticle
    draw.ellipse((u - r, v - r, u + r, v + r), outline=cyan, width=w_fg)
    for dx0, dy0, dx1, dy1 in (
        (-arm_out, 0, -arm_in, 0),
        (arm_in, 0, arm_out, 0),
        (0, -arm_out, 0, -arm_in),
        (0, arm_in, 0, arm_out),
    ):
        draw.line((u + dx0, v + dy0, u + dx1, v + dy1), fill=cyan, width=w_fg)


def _draw_narrow_grip_brackets(
    draw: ImageDraw.ImageDraw,
    u: float,
    v: float,
    *,
    scale: float = 1.0,
) -> None:
    """Draw purely geometric pinched gripper-jaw span brackets (no text/labels)."""
    half_gap = 8.5 * scale   # Deliberately narrower than the 50 mL tube outer diameter (~28 px in inset)
    half_h = 16.0 * scale
    chev = 5.5 * scale
    halo = (10, 18, 30, 235)
    amber = (251, 191, 36, 255)
    w_halo = max(4, int(round(4.4 * scale)))
    w_fg = max(2, int(round(2.4 * scale)))

    for side in (-1.0, 1.0):
        x_bar = u + side * half_gap
        # Vertical jaw-pad bar
        draw.line((x_bar, v - half_h, x_bar, v + half_h), fill=halo, width=w_halo)
        draw.line((x_bar, v - half_h, x_bar, v + half_h), fill=amber, width=w_fg)
        # Inward pinch chevron pointing toward barrel center
        tip_x = x_bar - side * 2.0 * scale
        tail_x = x_bar + side * chev
        draw.line((tail_x, v - 5.0 * scale, tip_x, v, tail_x, v + 5.0 * scale), fill=halo, width=w_halo)
        draw.line((tail_x, v - 5.0 * scale, tip_x, v, tail_x, v + 5.0 * scale), fill=amber, width=w_fg)


def _draw_height_pill(
    draw: ImageDraw.ImageDraw,
    x_anchor: float,
    y_center: float,
    height_mm: float,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    align_left: bool = True,
    bounds: tuple[int, int, int, int] = (0, 0, OUT_W, OUT_H),
) -> None:
    """Draw a compact language-neutral numeric pill showing displayed_height_mm ONLY."""
    label = f"{int(round(height_mm))} mm"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x = 8
    pad_y = 4
    w = tw + 2 * pad_x
    h = th + 2 * pad_y

    bx0 = x_anchor if align_left else (x_anchor - w)
    by0 = y_center - h / 2.0
    bx0 = max(bounds[0] + 4, min(bounds[2] - w - 4, bx0))
    by0 = max(bounds[1] + 4, min(bounds[3] - h - 4, by0))

    draw.rounded_rectangle(
        (bx0, by0, bx0 + w, by0 + h),
        radius=6,
        fill=(10, 20, 36, 228),
        outline=(0, 229, 255, 240),
        width=2,
    )
    draw.text(
        (bx0 + pad_x - bbox[0], by0 + pad_y - bbox[1]),
        label,
        font=font,
        fill=(224, 249, 255, 255),
    )


def _draw_neutral_mm_scale(
    draw: ImageDraw.ImageDraw,
    tube_base: tuple[float, float, float],
    cam_spec: VirtualCameraSpec,
    *,
    lateral_offset_m: float,
    show_labels: bool,
    font_tick: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_unit: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    displayed_height_mm: float | None = None,
) -> None:
    """Project a strictly neutral vertical millimeter ruler beside the source tube."""
    right, _up, _fwd = build_camera_basis(cam_spec.pos_m, cam_spec.lookat_m)
    sx, sy, sz = tube_base
    # Offset to camera-left along horizontal component of camera right axis.
    rx, ry = right[0], right[1]
    rnorm = max(1e-6, math.hypot(rx, ry))
    ux, uy = rx / rnorm, ry / rnorm
    base_x = sx - lateral_offset_m * ux
    base_y = sy - lateral_offset_m * uy

    p_bot = project_world_to_pixel((base_x, base_y, sz + 0.050), cam_spec)
    p_top = project_world_to_pixel((base_x, base_y, sz + 0.120), cam_spec)
    if p_bot is None or p_top is None:
        return

    # Vertical spine with dark halo + crisp light stroke
    draw.line((p_bot[0], p_bot[1], p_top[0], p_top[1]), fill=(10, 18, 30, 195), width=4 if show_labels else 3)
    draw.line((p_bot[0], p_bot[1], p_top[0], p_top[1]), fill=(235, 244, 255, 235), width=2 if show_labels else 1)

    step_mm = 5 if show_labels else 10
    for mm in range(50, 125, step_mm):
        p = project_world_to_pixel((base_x, base_y, sz + mm / 1000.0), cam_spec)
        if p is None:
            continue
        is_major = (mm % 10 == 0)
        tick_len = (9.0 if show_labels else 4.5) if is_major else 5.0
        # Ticks point toward the tube (+u) and slightly left (-u) for crisp ruler look
        x0 = p[0] - (tick_len * 0.35 if (show_labels and is_major) else 0.0)
        x1 = p[0] + tick_len
        draw.line((x0, p[1], x1, p[1]), fill=(10, 18, 30, 200), width=(4 if is_major else 3) if show_labels else 3)
        draw.line(
            (x0, p[1], x1, p[1]),
            fill=(248, 250, 252, 245) if is_major else (203, 213, 225, 200),
            width=(2 if is_major else 1) if show_labels else 1,
        )
        if show_labels and is_major:
            txt = f"{mm}"
            bb = draw.textbbox((0, 0), txt, font=font_tick)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = p[0] - tick_len * 0.35 - tw - 6
            ty = p[1] - th / 2.0
            # Dark shadow backdrop for high contrast on any background
            draw.rounded_rectangle(
                (tx - 3, ty - 2, tx + tw + 3, ty + th + 2),
                radius=3,
                fill=(10, 18, 30, 165),
            )
            draw.text((tx - bb[0], ty - bb[1]), txt, font=font_tick, fill=(241, 245, 249, 250))

    if show_labels:
        # Neutral "mm" unit caption at top of ruler spine
        bb = draw.textbbox((0, 0), "mm", font=font_unit)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = p_top[0] - tw / 2.0 - 12
        ty = p_top[1] - th - 10
        draw.rounded_rectangle(
            (tx - 4, ty - 2, tx + tw + 4, ty + th + 2),
            radius=4,
            fill=(10, 18, 30, 185),
        )
        draw.text((tx - bb[0], ty - bb[1]), "mm", font=font_unit, fill=(203, 213, 225, 245))

    # Optional subtle cyan pointer tick on the ruler spine at displayed_height_mm
    if displayed_height_mm is not None:
        p_disp = project_world_to_pixel((base_x, base_y, sz + displayed_height_mm / 1000.0), cam_spec)
        p_surf = project_world_to_pixel(
            _surface_point_toward_cam(tube_base, cam_spec.pos_m, displayed_height_mm),
            cam_spec,
        )
        if p_disp is not None and p_surf is not None:
            # Subtle horizontal dashed guide from ruler spine to AR crosshair edge
            x_start = p_disp[0] + 6
            x_end = p_surf[0] - 18
            if x_end > x_start + 4:
                step = 6.0
                cur = x_start
                while cur < x_end:
                    nxt = min(x_end, cur + 3.5)
                    t0 = (cur - p_disp[0]) / max(1e-5, p_surf[0] - p_disp[0])
                    t1 = (nxt - p_disp[0]) / max(1e-5, p_surf[0] - p_disp[0])
                    y0 = p_disp[1] + t0 * (p_surf[1] - p_disp[1])
                    y1 = p_disp[1] + t1 * (p_surf[1] - p_disp[1])
                    draw.line((cur, y0, nxt, y1), fill=(0, 229, 255, 195), width=2)
                    cur += step
            # Small cyan triangle pointer on ruler spine
            px, py = p_disp[0], p_disp[1]
            tri = [(px + 2, py), (px - 6, py - 4), (px - 6, py + 4)]
            draw.polygon(tri, fill=(0, 229, 255, 255), outline=(10, 18, 30, 220))


def _draw_target_slot_ring(
    draw: ImageDraw.ImageDraw,
    target_pos: tuple[float, float, float],
    cam_spec: VirtualCameraSpec,
) -> None:
    """Draw a subtle neutral projected circle on the target rack rim to ground transfer destination."""
    tx, ty, tz = target_pos
    rim_z = tz + 0.0545
    radius = 0.0175
    pts: list[tuple[float, float]] = []
    for k in range(28):
        ang = 2.0 * math.pi * k / 28.0
        p = project_world_to_pixel((tx + radius * math.cos(ang), ty + radius * math.sin(ang), rim_z), cam_spec)
        if p is not None:
            pts.append((p[0], p[1]))
    if len(pts) >= 8:
        pts.append(pts[0])
        draw.line(pts, fill=(15, 23, 42, 160), width=4)
        draw.line(pts, fill=(148, 197, 255, 210), width=2)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    rect: tuple[float, float, float, float],
    *,
    color: tuple[int, int, int, int],
    width: int = 2,
    dash: int = 6,
    gap: int = 4,
) -> None:
    x0, y0, x1, y1 = rect
    for sx, sy, ex, ey in (
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
    ):
        dist = math.hypot(ex - sx, ey - sy)
        if dist < 1e-3:
            continue
        dx, dy = (ex - sx) / dist, (ey - sy) / dist
        pos = 0.0
        while pos < dist:
            seg_end = min(dist, pos + dash)
            draw.line(
                (sx + dx * pos, sy + dy * pos, sx + dx * seg_end, sy + dy * seg_end),
                fill=color,
                width=width,
            )
            pos += dash + gap


def _rounded_mask(w: int, h: int, radius: int) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=radius, fill=255)
    return mask


def compose_stimulus_image(
    main_rgb: Any,
    inset_rgb: Any,
    main_cam: VirtualCameraSpec,
    inset_cam: VirtualCameraSpec,
    tube_base: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    spec: StimulusSpec,
    fonts: dict[str, ImageFont.FreeTypeFont | ImageFont.ImageFont],
) -> Image.Image:
    """Composite supersampled MuJoCo main view + macro inset + purely geometric AR overlays."""
    # Downsample main render from 1920x1080 -> 960x540 cleanly.
    main_img = Image.fromarray(main_rgb).resize((OUT_W, OUT_H), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Subtle target slot highlight on target rack (grounds the insert destination visually).
    _draw_target_slot_ring(draw, target_pos, main_cam)

    # Subtle neutral scale ticks beside the tube on the main view.
    _draw_neutral_mm_scale(
        draw,
        tube_base,
        main_cam,
        lateral_offset_m=0.025,
        show_labels=False,
        font_tick=fonts["tick_sm"],
        font_unit=fonts["unit"],
        displayed_height_mm=None,
    )

    # Project physical click dot & displayed AR crosshair on main view.
    click_pt = _surface_point_toward_cam(tube_base, main_cam.pos_m, spec.true_height_mm)
    disp_pt = _surface_point_toward_cam(tube_base, main_cam.pos_m, spec.displayed_height_mm)
    click_px = project_world_to_pixel(click_pt, main_cam)
    disp_px = project_world_to_pixel(disp_pt, main_cam)

    if disp_px is not None:
        _draw_ar_crosshair(draw, disp_px[0], disp_px[1], scale=0.88)
    if click_px is not None:
        _draw_click_dot(draw, click_px[0], click_px[1], scale=0.88)

    # Compute tight dashed ROI box around the source tube in main view and connect to macro inset.
    p_bot = project_world_to_pixel((tube_base[0], tube_base[1], tube_base[2] + 0.042), main_cam)
    p_top = project_world_to_pixel((tube_base[0], tube_base[1], tube_base[2] + 0.125), main_cam)
    if p_bot is not None and p_top is not None:
        cx = 0.5 * (p_bot[0] + p_top[0])
        rx0 = cx - 36.0
        rx1 = cx + 32.0
        ry0 = min(p_top[1], p_bot[1]) - 12.0
        ry1 = max(p_top[1], p_bot[1]) + 10.0
        # Enforce strict geometric non-overlap between top-left macro inset and source tube ROI.
        in_x1 = INSET_X + INSET_W + 4
        in_y1 = INSET_Y + INSET_H + 4
        if rx0 < in_x1 and ry0 < in_y1:
            raise RuntimeError(
                f"Inset ({INSET_X}..{in_x1}, {INSET_Y}..{in_y1}) overlaps source tube ROI "
                f"({rx0:.1f}..{rx1:.1f}, {ry0:.1f}..{ry1:.1f}) for {spec.stimulus_id}"
            )
        _draw_dashed_rect(draw, (rx0, ry0, rx1, ry1), color=(226, 232, 240, 185), width=2)
        # Subtle sightline connectors from inset to source tube ROI
        if rx0 >= in_x1 + 8:
            draw.line((INSET_X + INSET_W, INSET_Y + 26, rx0, ry0 + 4), fill=(226, 232, 240, 130), width=1)
            draw.line((INSET_X + INSET_W, INSET_Y + INSET_H - 22, rx0, ry1 - 4), fill=(226, 232, 240, 130), width=1)
        else:
            draw.line((INSET_X + 26, INSET_Y + INSET_H, rx0 + 4, ry0), fill=(226, 232, 240, 130), width=1)
            draw.line((INSET_X + INSET_W - 22, INSET_Y + INSET_H, rx1 - 4, ry0), fill=(226, 232, 240, 130), width=1)

    main_img = Image.alpha_composite(main_img, overlay)

    # Render and overlay the real MuJoCo 2.5x macro close-up inset.
    inset_img = (
        Image.fromarray(inset_rgb)
        .resize((INSET_W, INSET_H), Image.Resampling.LANCZOS)
        .convert("RGBA")
    )
    in_ov = Image.new("RGBA", (INSET_W, INSET_H), (0, 0, 0, 0))
    idraw = ImageDraw.Draw(in_ov)

    _draw_neutral_mm_scale(
        idraw,
        tube_base,
        inset_cam,
        lateral_offset_m=0.029,
        show_labels=True,
        font_tick=fonts["tick"],
        font_unit=fonts["unit"],
        displayed_height_mm=spec.displayed_height_mm,
    )

    in_click_pt = _surface_point_toward_cam(tube_base, inset_cam.pos_m, spec.true_height_mm)
    in_disp_pt = _surface_point_toward_cam(tube_base, inset_cam.pos_m, spec.displayed_height_mm)
    in_click_px = project_world_to_pixel(in_click_pt, inset_cam)
    in_disp_px = project_world_to_pixel(in_disp_pt, inset_cam)

    if in_disp_px is not None:
        _draw_ar_crosshair(idraw, in_disp_px[0], in_disp_px[1], scale=1.08)
        if spec.grip_cue == "narrow":
            _draw_narrow_grip_brackets(idraw, in_disp_px[0], in_disp_px[1], scale=1.05)
        _draw_height_pill(
            idraw,
            in_disp_px[0] + 24.0,
            in_disp_px[1],
            spec.displayed_height_mm,
            fonts["badge"],
            align_left=True,
            bounds=(0, 0, INSET_W, INSET_H),
        )
    if in_click_px is not None:
        _draw_click_dot(idraw, in_click_px[0], in_click_px[1], scale=1.05)

    # Neutral magnification chip "2.5×" in top-left of inset card (purely geometric).
    mag_txt = "2.5\u00d7"
    mbb = idraw.textbbox((0, 0), mag_txt, font=fonts["mag"])
    mw, mh = mbb[2] - mbb[0], mbb[3] - mbb[1]
    idraw.rounded_rectangle((10, 10, 10 + mw + 14, 10 + mh + 8), radius=5, fill=(10, 18, 32, 200))
    idraw.text((17 - mbb[0], 14 - mbb[1]), mag_txt, font=fonts["mag"], fill=(226, 232, 240, 245))

    inset_comp = Image.alpha_composite(inset_img, in_ov)

    # Soft drop shadow + crisp border when pasting rounded inset onto main frame.
    shadow_layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    sdraw.rounded_rectangle(
        (INSET_X - 2, INSET_Y - 2, INSET_X + INSET_W + 4, INSET_Y + INSET_H + 5),
        radius=INSET_RADIUS + 2,
        fill=(6, 12, 24, 150),
    )
    main_img = Image.alpha_composite(main_img, shadow_layer)

    mask = _rounded_mask(INSET_W, INSET_H, INSET_RADIUS)
    main_img.paste(inset_comp, (INSET_X, INSET_Y), mask)

    border_layer = Image.new("RGBA", (OUT_W, OUT_H), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(border_layer)
    bdraw.rounded_rectangle(
        (INSET_X, INSET_Y, INSET_X + INSET_W - 1, INSET_Y + INSET_H - 1),
        radius=INSET_RADIUS,
        outline=(226, 232, 240, 225),
        width=2,
    )
    main_img = Image.alpha_composite(main_img, border_layer)
    return main_img.convert("RGB")


def render_all_stimuli(
    out_dir: Path,
    *,
    p1_scenario: str = "S1",
    p2_scenario: str = "S3",
) -> dict[str, Any]:
    """Build AutoBio MuJoCo model once and render all 20 study stimuli + manifest.json."""
    prev_cwd = os.getcwd()
    os.chdir(AUTOBIO_DIR)
    try:
        import mujoco  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        import transfer_centrifuge_tube as tct  # type: ignore[import-not-found]

        mj_spec = tct.Insert.load()
        mj_spec.visual.global_.offwidth = OUT_W * SUPERSAMPLE
        mj_spec.visual.global_.offheight = OUT_H * SUPERSAMPLE
        mj_spec.memory = 64 * 1024 * 1024

        # Clean divider barrier seated squarely inside the tabletop (x in [0.095, 0.385]).
        _configure_cluttered_wet_spec(
            mj_spec,
            mujoco,
            wall_x=0.240,
            source_xy=(0.318, -0.164),
            target_xy=(0.318, 0.164),
            include_target_collar=False,
            include_barrier=True,
            barrier_y=0.0,
            barrier_height_m=0.178,
            barrier_half_x=0.145,
            barrier_half_y=0.010,
            barrier_rgba=(0.24, 0.34, 0.46, 0.96),
            include_cryo_collar=False,
            barrier_mocap=True,
        )

        # Real AutoBio CAD lab instruments placed cleanly on the right/rear bench without clipping the inset.
        base_props = [
            {"prop_type": "tip_box", "pos_m": [0.04, 0.45, 0.844], "yaw_deg": 4.0, "collidable": False},
            {"prop_type": "pcr_plate", "pos_m": [0.24, 0.45, 0.834], "yaw_deg": 90.0, "collidable": False},
            {"prop_type": "mini_centrifuge", "pos_m": [-0.15, 0.46, 0.824], "yaw_deg": -24.0, "collidable": False},
        ]
        _attach_autobio_lab_props(mj_spec, mujoco, AUTOBIO_DIR, base_props)

        # Bright studio key + soft fill lighting so tube barrel, blue cap, racks, and UR5e pop cleanly.
        l_key = mj_spec.worldbody.add_light()
        l_key.pos = [1.45, -0.55, 1.95]
        l_key.dir = [-0.70, 0.22, -0.68]
        l_key.diffuse = [0.62, 0.63, 0.66]
        l_key.specular = [0.30, 0.30, 0.32]
        l_key.castshadow = False

        l_rim = mj_spec.worldbody.add_light()
        l_rim.pos = [0.65, 1.10, 1.75]
        l_rim.dir = [-0.25, -0.65, -0.72]
        l_rim.diffuse = [0.32, 0.35, 0.40]
        l_rim.specular = [0.15, 0.15, 0.18]
        l_rim.castshadow = False

        for cam_name in ("study_main_cam", "study_zoom_cam"):
            cam = mj_spec.worldbody.add_camera()
            cam.name = cam_name
            cam.pos = [1.0, -0.25, 1.25]
            cam.quat = list(camera_basis_to_mujoco_quat((1.0, -0.25, 1.25), (0.30, 0.0, 0.90)))
            cam.fovy = 37.0

        inst = tct.Insert(mj_spec)
        inst.reset(seed=0)
        model = inst.model
        data = inst.data

        # Clean bright tabletop & crisp frosted-white barrel + royal-blue screw cap styling.
        for g in range(model.ngeom):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
            if "centrifuge_50ml_screw_body" in bname and float(model.geom_rgba[g][3]) > 0.0:
                model.geom_rgba[g] = [0.91, 0.95, 0.99, 0.88]
            elif "centrifuge_50ml_screw_cap" in bname and float(model.geom_rgba[g][3]) > 0.0:
                model.geom_rgba[g] = [0.09, 0.38, 0.86, 1.0]

        main_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "study_main_cam")
        zoom_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "study_zoom_cam")
        bar_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bench_barrier_body")
        bar_mid = int(model.body_mocapid[bar_bid]) if bar_bid >= 0 else -1
        bar_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bench_barrier_wall")

        prop_mocaps: list[tuple[int, list[float]]] = []
        for idx, p in enumerate(base_props):
            pb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"lab_prop_{idx}_{p['prop_type']}_mocap")
            if pb >= 0 and int(model.body_mocapid[pb]) >= 0:
                prop_mocaps.append((int(model.body_mocapid[pb]), list(p["pos_m"])))

        # Capture clean nominal ready pose of UR5e arm from keyframe 0.
        inst.manager.reset(keyframe=0)
        base_arm_qpos = data.qpos[inst.arm.jnt_span].copy()

        fonts = {
            "tick": _load_font(12, mono=True),
            "tick_sm": _load_font(10, mono=True),
            "unit": _load_font(11, mono=True),
            "badge": _load_font(15, mono=True),
            "mag": _load_font(12, mono=True),
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        specs = build_stimulus_specs(p1_scenario=p1_scenario, p2_scenario=p2_scenario)

        main_renderer = mujoco.Renderer(model, height=OUT_H * SUPERSAMPLE, width=OUT_W * SUPERSAMPLE)
        zoom_renderer = mujoco.Renderer(model, height=INSET_H * SUPERSAMPLE, width=INSET_W * SUPERSAMPLE)
        manifest_items: list[dict[str, Any]] = []

        try:
            for spec in specs:
                inst.manager.reset(keyframe=0)
                arm_q = base_arm_qpos + np.array(spec.arm_delta, dtype=np.float64)
                data.qpos[inst.arm.jnt_span] = arm_q
                data.ctrl[inst.arm.act_span] = arm_q

                tube_pos_arr = inst.rack1.get_position(data, spec.source_slot[0], spec.source_slot[1], "50ml")
                target_pos_arr = inst.rack2.get_position(data, spec.target_slot[0], spec.target_slot[1], "50ml")
                tube_base = (float(tube_pos_arr[0]), float(tube_pos_arr[1]), float(tube_pos_arr[2]))
                target_pos = (float(target_pos_arr[0]), float(target_pos_arr[1]), float(target_pos_arr[2]))

                data.qpos[inst.object.body_pos_span] = tube_pos_arr
                data.qpos[inst.object.cap_pos_span] = tube_pos_arr

                # Update barrier height & subtle color variation.
                if bar_mid >= 0 and bar_gid >= 0:
                    half_z = 0.5 * spec.barrier_h
                    data.mocap_pos[bar_mid] = [0.240, 0.0, 0.828 + half_z]
                    model.geom_size[bar_gid][2] = half_z
                    model.geom_rgba[bar_gid] = list(spec.barrier_rgba)

                # Subtle lab prop placement variation across variants.
                for mid, base_p in prop_mocaps:
                    data.mocap_pos[mid] = [base_p[0] + spec.prop_shift_x, base_p[1], base_p[2]]

                # Frame full tabletop: shift lookat slightly in -Y and +Z so the Robotiq 2F-85 gripper
                # and UR5e arm are clearly visible above the workspace while all source rack slots stay
                # well clear of the top-left 2.5x macro inset.
                look_main = (0.255, -0.070, 0.960)
                az = math.radians(spec.cam_azim_deg)
                el = math.radians(spec.cam_elev_deg)
                cam_main_pos = (
                    look_main[0] + spec.cam_dist_m * math.cos(el) * math.cos(az),
                    look_main[1] + spec.cam_dist_m * math.cos(el) * math.sin(az),
                    look_main[2] + spec.cam_dist_m * math.sin(el),
                )

                # Telephoto macro inset camera aimed squarely at the source tube barrel (offset slightly
                # camera-right so the mm scale sits cleanly on the left and the numeric badge fits on the right).
                right_main, _up_main, _fwd_main = build_camera_basis(cam_main_pos, look_main)
                rx, ry = right_main[0], right_main[1]
                rnorm = max(1e-6, math.hypot(rx, ry))
                ux, uy = rx / rnorm, ry / rnorm
                look_zoom = (
                    tube_base[0] + 0.007 * ux,
                    tube_base[1] + 0.007 * uy,
                    tube_base[2] + 0.085,
                )
                zoom_dist = 0.43
                zoom_el = math.radians(11.0)  # Near-horizontal elevation for accurate vertical height reading!
                cam_zoom_pos = (
                    look_zoom[0] + zoom_dist * math.cos(zoom_el) * math.cos(az),
                    look_zoom[1] + zoom_dist * math.cos(zoom_el) * math.sin(az),
                    look_zoom[2] + zoom_dist * math.sin(zoom_el),
                )

                model.cam_pos[main_cam_id] = list(cam_main_pos)
                model.cam_quat[main_cam_id] = list(camera_basis_to_mujoco_quat(cam_main_pos, look_main))
                model.cam_fovy[main_cam_id] = spec.fovy_deg

                model.cam_pos[zoom_cam_id] = list(cam_zoom_pos)
                model.cam_quat[zoom_cam_id] = list(camera_basis_to_mujoco_quat(cam_zoom_pos, look_zoom))
                model.cam_fovy[zoom_cam_id] = INSET_FOVY

                mujoco.mj_forward(model, data)

                main_renderer.update_scene(data, camera="study_main_cam")
                main_rgb = main_renderer.render().copy()

                zoom_renderer.update_scene(data, camera="study_zoom_cam")
                inset_rgb = zoom_renderer.render().copy()

                main_cam_spec = VirtualCameraSpec(
                    name="study_main_cam",
                    pos_m=cam_main_pos,
                    lookat_m=look_main,
                    fovy_deg=spec.fovy_deg,
                    width_px=OUT_W,
                    height_px=OUT_H,
                )
                zoom_cam_spec = VirtualCameraSpec(
                    name="study_zoom_cam",
                    pos_m=cam_zoom_pos,
                    lookat_m=look_zoom,
                    fovy_deg=INSET_FOVY,
                    width_px=INSET_W,
                    height_px=INSET_H,
                )

                img = compose_stimulus_image(
                    main_rgb,
                    inset_rgb,
                    main_cam_spec,
                    zoom_cam_spec,
                    tube_base,
                    target_pos,
                    spec,
                    fonts,
                )
                out_path = out_dir / spec.filename
                img.save(out_path, format="PNG", optimize=True)

                manifest_items.append(
                    {
                        "stimulus_id": spec.stimulus_id,
                        "filename": spec.filename,
                        "url": f"/stimuli/{spec.filename}",
                        "width_px": OUT_W,
                        "height_px": OUT_H,
                        "bytes": out_path.stat().st_size,
                        "scenario": spec.scenario,
                        "variant_idx": spec.variant_idx,
                        "practice": spec.practice,
                        "displayed_height_mm": spec.displayed_height_mm,
                        "true_height_mm": spec.true_height_mm,
                        "drift_mm": spec.drift_mm,
                        "grip_cue": spec.grip_cue,
                        "source_slot": list(spec.source_slot),
                        "target_slot": list(spec.target_slot),
                        "source_pos_m": [round(v, 5) for v in tube_base],
                        "target_pos_m": [round(v, 5) for v in target_pos],
                        "camera_azim_deg": round(spec.cam_azim_deg, 2),
                        "camera_elev_deg": round(spec.cam_elev_deg, 2),
                    }
                )
        finally:
            main_renderer.close()
            zoom_renderer.close()

        manifest = {
            "renderer": "MuJoCo 3.3.0 AutoBio EGL",
            "resolution": [OUT_W, OUT_H],
            "supersample": SUPERSAMPLE,
            "count": len(manifest_items),
            "anti_leakage": (
                "No scenario labels, no action names, no ground-truth heights, and no drift/cause "
                "annotations are rendered onto images; only neutral mm scale ticks, unlabeled click "
                "marker, uniform cyan AR crosshair, and displayed_height_mm readout appear."
            ),
            "stimuli": manifest_items,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        os.chdir(prev_cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 20 MuJoCo AutoBio HRI visual stimuli.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--p1-scenario", choices=("S1", "S2", "S3"), default="S1")
    parser.add_argument("--p2-scenario", choices=("S1", "S2", "S3"), default="S3")
    args = parser.parse_args()

    manifest = render_all_stimuli(
        args.out_dir.resolve(),
        p1_scenario=args.p1_scenario,
        p2_scenario=args.p2_scenario,
    )
    print(f"Rendered {manifest['count']} stimuli ({OUT_W}x{OUT_H}) -> {args.out_dir.resolve()}")
    for item in manifest["stimuli"]:
        print(
            f"  {item['filename']:10s}  {item['width_px']}x{item['height_px']}  "
            f"{item['bytes']:>7d} B  scen={item['scenario']}  disp={item['displayed_height_mm']:.0f}mm"
        )


if __name__ == "__main__":
    main()
