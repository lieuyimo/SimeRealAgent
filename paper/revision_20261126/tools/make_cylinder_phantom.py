#!/usr/bin/env python3
"""Generate a precision 1:1 A4 printable cylindrical calibration phantom (SVG + PDF).

Matches a standard 50 mL centrifuge tube proxy:
  - Outer diameter D = 28.0 mm (radius r = 14.0 mm, circumference = pi * 28.0 = 87.9646 mm)
  - Cylinder height H = 120.0 mm (base datum z = 0.0 mm to top rim z = 120.0 mm)
  - 5 circumferential target rings (0.9 mm solid black) at z = 70.0, 82.0, 95.0, 107.0, 115.0 mm
  - 2 identical cylinder wraps (primary + spare) with +14.0 mm glue tab and 8x 10.0 mm base tabs
  - 2 circular inner stiffening discs (D = 27.8 mm + 8 radial fold tabs + center crosshair)
  - 100.0 mm vertical (Y/Z) + 50.0 mm horizontal (X) print-scale verification bars
  - +9.0 mm positive-control shift guide strip (two D = 28.0 mm circles separated by 9.0 mm along +X)

Requires pycairo (system python3) for direct exact-point vector PDF emission.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Iterable, Sequence

try:
    import cairo
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "pycairo is required to emit exact-scale vector PDF. "
        "Run with system python3 (e.g. `python3 paper/revision_20261126/tools/make_cylinder_phantom.py`)."
    ) from exc

# ---------------------------------------------------------------------------
# Exact physical dimensions (all lengths in millimeters)
# ---------------------------------------------------------------------------
PAGE_W_MM = 210.0
PAGE_H_MM = 297.0
PT_PER_MM = 72.0 / 25.4  # 2.834645669291339 pt/mm

TUBE_DIAM_MM = 28.0
TUBE_RADIUS_MM = TUBE_DIAM_MM / 2.0  # 14.0 mm
BODY_W_MM = math.pi * TUBE_DIAM_MM  # 87.96459430051421 mm
BODY_H_MM = 120.0
GLUE_W_MM = 14.0
WRAP_TOTAL_W_MM = BODY_W_MM + GLUE_W_MM  # 101.96459430051421 mm
TAB_H_MM = 10.0
N_BASE_TABS = 8
TAB_TIP_WIDTH_MM = 3.0  # <= 2*(14-10)*tan(pi/8) = 3.31 mm so tabs fold inward without colliding

RING_STROKE_MM = 0.9
TARGET_RINGS_MM: tuple[tuple[str, float], ...] = (
    ("R1", 70.0),
    ("R2", 82.0),
    ("R3", 95.0),
    ("R4", 107.0),
    ("R5", 115.0),
)

DISC_INNER_DIAM_MM = 27.8
DISC_INNER_R_MM = DISC_INNER_DIAM_MM / 2.0  # 13.9 mm
DISC_TAB_LEN_MM = 5.0
DISC_OUTER_R_MM = DISC_INNER_R_MM + DISC_TAB_LEN_MM  # 18.9 mm
DISC_N_TABS = 8

SHIFT_MM = 9.0
SCALE_BAR_V_MM = 100.0
SCALE_BAR_H_MM = 50.0

FONT_FAMILY_CAIRO = "Liberation Sans"
FONT_FAMILY_SVG = "Liberation Sans, Noto Sans, DejaVu Sans, Arial, sans-serif"

# Layout anchor coordinates (mm)
WRAP_X0 = 8.5
WRAP1_Y_TOP = 19.5
WRAP2_Y_TOP = 157.5

DISC1_CENTER = (138.5, 44.5)
DISC2_CENTER = (182.0, 44.5)

SHIFT_STRIP_X = 119.5
SHIFT_STRIP_Y = 81.5
SHIFT_STRIP_W = 80.0
SHIFT_STRIP_H = 30.0
SHIFT_CY = SHIFT_STRIP_Y + SHIFT_STRIP_H / 2.0  # 96.5 mm
SHIFT_CX_NOMINAL = 138.5
SHIFT_CX_SHIFTED = SHIFT_CX_NOMINAL + SHIFT_MM  # 147.5 mm

SCALE_V_X = 178.0
SCALE_V_Y_TOP = 140.0
SCALE_V_W = 6.0
SCALE_V_H = SCALE_BAR_V_MM  # 100.0 mm -> y=140.0..240.0

SCALE_H_X = 119.5
SCALE_H_Y = 231.0
SCALE_H_W = SCALE_BAR_H_MM  # 50.0 mm -> x=119.5..169.5
SCALE_H_H = 4.5


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    if len(c) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {color!r}")
    return (
        int(c[0:2], 16) / 255.0,
        int(c[2:4], 16) / 255.0,
        int(c[4:6], 16) / 255.0,
    )


def _fmt(val: float) -> str:
    s = f"{val:.4f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class DualCanvas:
    """Simultaneously renders identical millimeter-exact geometry to SVG and Cairo PDF."""

    def __init__(self, pdf_path: Path, width_mm: float = PAGE_W_MM, height_mm: float = PAGE_H_MM) -> None:
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.pdf_path = pdf_path
        self.surface = cairo.PDFSurface(str(pdf_path), width_mm * PT_PER_MM, height_mm * PT_PER_MM)
        self.ctx = cairo.Context(self.surface)
        self.ctx.set_line_join(cairo.LINE_JOIN_MITER)
        self.ctx.set_line_cap(cairo.LINE_CAP_BUTT)

        self.svg_lines: list[str] = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'width="{_fmt(width_mm)}mm" height="{_fmt(height_mm)}mm" '
                f'viewBox="0 0 {_fmt(width_mm)} {_fmt(height_mm)}">'
            ),
        ]
        self._indent = 1

    def _pad(self) -> str:
        return "  " * self._indent

    def begin_group(self, group_id: str, extra_attrs: dict[str, str] | None = None) -> None:
        attrs = f'id="{_xml_escape(group_id)}"'
        if extra_attrs:
            for key, val in extra_attrs.items():
                attrs += f' {key}="{_xml_escape(val)}"'
        self.svg_lines.append(f"{self._pad()}<g {attrs}>")
        self._indent += 1

    def end_group(self) -> None:
        self._indent -= 1
        self.svg_lines.append(f"{self._pad()}</g>")

    def comment(self, text: str) -> None:
        self.svg_lines.append(f"{self._pad()}<!-- {text} -->")

    def _apply_stroke(
        self,
        stroke: str,
        stroke_width: float,
        dash: Sequence[float] | None,
        line_cap: str,
        stroke_alpha: float,
    ) -> None:
        r, g, b = _hex_to_rgb(stroke)
        self.ctx.set_source_rgba(r, g, b, stroke_alpha)
        self.ctx.set_line_width(stroke_width * PT_PER_MM)
        if dash:
            self.ctx.set_dash([d * PT_PER_MM for d in dash], 0.0)
        else:
            self.ctx.set_dash([], 0.0)
        cap_map = {
            "butt": cairo.LINE_CAP_BUTT,
            "round": cairo.LINE_CAP_ROUND,
            "square": cairo.LINE_CAP_SQUARE,
        }
        self.ctx.set_line_cap(cap_map.get(line_cap, cairo.LINE_CAP_BUTT))

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str | None = None,
        fill_alpha: float = 1.0,
        stroke: str | None = None,
        stroke_width: float = 0.35,
        dash: Sequence[float] | None = None,
        rx: float = 0.0,
        elem_id: str | None = None,
        extra_attrs: dict[str, str] | None = None,
    ) -> None:
        # Cairo drawing
        self.ctx.new_path()
        if rx > 0.0:
            x0, y0 = x * PT_PER_MM, y * PT_PER_MM
            ww, hh = w * PT_PER_MM, h * PT_PER_MM
            rr = min(rx, w / 2.0, h / 2.0) * PT_PER_MM
            self.ctx.arc(x0 + ww - rr, y0 + rr, rr, -math.pi / 2.0, 0.0)
            self.ctx.arc(x0 + ww - rr, y0 + hh - rr, rr, 0.0, math.pi / 2.0)
            self.ctx.arc(x0 + rr, y0 + hh - rr, rr, math.pi / 2.0, math.pi)
            self.ctx.arc(x0 + rr, y0 + rr, rr, math.pi, 3.0 * math.pi / 2.0)
            self.ctx.close_path()
        else:
            self.ctx.rectangle(x * PT_PER_MM, y * PT_PER_MM, w * PT_PER_MM, h * PT_PER_MM)

        if fill is not None:
            r, g, b = _hex_to_rgb(fill)
            self.ctx.set_source_rgba(r, g, b, fill_alpha)
            if stroke is not None:
                self.ctx.fill_preserve()
            else:
                self.ctx.fill()
        if stroke is not None:
            self._apply_stroke(stroke, stroke_width, dash, "butt", 1.0)
            self.ctx.stroke()

        # SVG emission
        parts = [f'x="{_fmt(x)}"', f'y="{_fmt(y)}"', f'width="{_fmt(w)}"', f'height="{_fmt(h)}"']
        if elem_id:
            parts.insert(0, f'id="{_xml_escape(elem_id)}"')
        if rx > 0.0:
            parts.append(f'rx="{_fmt(rx)}"')
        if fill is not None:
            parts.append(f'fill="{fill}"')
            if fill_alpha < 1.0:
                parts.append(f'fill-opacity="{_fmt(fill_alpha)}"')
        else:
            parts.append('fill="none"')
        if stroke is not None:
            parts.append(f'stroke="{stroke}"')
            parts.append(f'stroke-width="{_fmt(stroke_width)}"')
            if dash:
                parts.append(f'stroke-dasharray="{",".join(_fmt(d) for d in dash)}"')
        else:
            parts.append('stroke="none"')
        if extra_attrs:
            for k, v in extra_attrs.items():
                parts.append(f'{k}="{_xml_escape(v)}"')
        self.svg_lines.append(f"{self._pad()}<rect {' '.join(parts)} />")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = "#000000",
        stroke_width: float = 0.35,
        dash: Sequence[float] | None = None,
        line_cap: str = "butt",
        stroke_alpha: float = 1.0,
        elem_id: str | None = None,
        extra_attrs: dict[str, str] | None = None,
    ) -> None:
        self.ctx.new_path()
        self.ctx.move_to(x1 * PT_PER_MM, y1 * PT_PER_MM)
        self.ctx.line_to(x2 * PT_PER_MM, y2 * PT_PER_MM)
        self._apply_stroke(stroke, stroke_width, dash, line_cap, stroke_alpha)
        self.ctx.stroke()

        parts = [
            f'x1="{_fmt(x1)}"',
            f'y1="{_fmt(y1)}"',
            f'x2="{_fmt(x2)}"',
            f'y2="{_fmt(y2)}"',
            f'stroke="{stroke}"',
            f'stroke-width="{_fmt(stroke_width)}"',
            f'stroke-linecap="{line_cap}"',
        ]
        if elem_id:
            parts.insert(0, f'id="{_xml_escape(elem_id)}"')
        if stroke_alpha < 1.0:
            parts.append(f'stroke-opacity="{_fmt(stroke_alpha)}"')
        if dash:
            parts.append(f'stroke-dasharray="{",".join(_fmt(d) for d in dash)}"')
        if extra_attrs:
            for k, v in extra_attrs.items():
                parts.append(f'{k}="{_xml_escape(v)}"')
        self.svg_lines.append(f"{self._pad()}<line {' '.join(parts)} />")

    def polygon(
        self,
        points: Sequence[tuple[float, float]],
        *,
        fill: str | None = None,
        fill_alpha: float = 1.0,
        stroke: str | None = "#000000",
        stroke_width: float = 0.35,
        dash: Sequence[float] | None = None,
        closed: bool = True,
        elem_id: str | None = None,
    ) -> None:
        if not points:
            return
        self.ctx.new_path()
        self.ctx.move_to(points[0][0] * PT_PER_MM, points[0][1] * PT_PER_MM)
        for px, py in points[1:]:
            self.ctx.line_to(px * PT_PER_MM, py * PT_PER_MM)
        if closed:
            self.ctx.close_path()

        if fill is not None and closed:
            r, g, b = _hex_to_rgb(fill)
            self.ctx.set_source_rgba(r, g, b, fill_alpha)
            if stroke is not None:
                self.ctx.fill_preserve()
            else:
                self.ctx.fill()
        if stroke is not None:
            self._apply_stroke(stroke, stroke_width, dash, "butt", 1.0)
            self.ctx.stroke()

        tag = "polygon" if closed else "polyline"
        pts_str = " ".join(f"{_fmt(px)},{_fmt(py)}" for px, py in points)
        parts = [f'points="{pts_str}"']
        if elem_id:
            parts.insert(0, f'id="{_xml_escape(elem_id)}"')
        if fill is not None and closed:
            parts.append(f'fill="{fill}"')
            if fill_alpha < 1.0:
                parts.append(f'fill-opacity="{_fmt(fill_alpha)}"')
        else:
            parts.append('fill="none"')
        if stroke is not None:
            parts.append(f'stroke="{stroke}"')
            parts.append(f'stroke-width="{_fmt(stroke_width)}"')
            if dash:
                parts.append(f'stroke-dasharray="{",".join(_fmt(d) for d in dash)}"')
        else:
            parts.append('stroke="none"')
        self.svg_lines.append(f"{self._pad()}<{tag} {' '.join(parts)} />")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str | None = None,
        fill_alpha: float = 1.0,
        stroke: str | None = "#000000",
        stroke_width: float = 0.35,
        dash: Sequence[float] | None = None,
        elem_id: str | None = None,
        extra_attrs: dict[str, str] | None = None,
    ) -> None:
        self.ctx.new_path()
        self.ctx.arc(cx * PT_PER_MM, cy * PT_PER_MM, r * PT_PER_MM, 0.0, 2.0 * math.pi)
        self.ctx.close_path()
        if fill is not None:
            rr, gg, bb = _hex_to_rgb(fill)
            self.ctx.set_source_rgba(rr, gg, bb, fill_alpha)
            if stroke is not None:
                self.ctx.fill_preserve()
            else:
                self.ctx.fill()
        if stroke is not None:
            self._apply_stroke(stroke, stroke_width, dash, "butt", 1.0)
            self.ctx.stroke()

        parts = [f'cx="{_fmt(cx)}"', f'cy="{_fmt(cy)}"', f'r="{_fmt(r)}"']
        if elem_id:
            parts.insert(0, f'id="{_xml_escape(elem_id)}"')
        if fill is not None:
            parts.append(f'fill="{fill}"')
            if fill_alpha < 1.0:
                parts.append(f'fill-opacity="{_fmt(fill_alpha)}"')
        else:
            parts.append('fill="none"')
        if stroke is not None:
            parts.append(f'stroke="{stroke}"')
            parts.append(f'stroke-width="{_fmt(stroke_width)}"')
            if dash:
                parts.append(f'stroke-dasharray="{",".join(_fmt(d) for d in dash)}"')
        else:
            parts.append('stroke="none"')
        if extra_attrs:
            for k, v in extra_attrs.items():
                parts.append(f'{k}="{_xml_escape(v)}"')
        self.svg_lines.append(f"{self._pad()}<circle {' '.join(parts)} />")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size_mm: float = 2.6,
        fill: str = "#0f172a",
        bold: bool = False,
        anchor: str = "start",
        rotate_deg: float = 0.0,
    ) -> None:
        weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
        self.ctx.save()
        self.ctx.select_font_face(FONT_FAMILY_CAIRO, cairo.FONT_SLANT_NORMAL, weight)
        self.ctx.set_font_size(size_mm * PT_PER_MM)
        r, g, b = _hex_to_rgb(fill)
        self.ctx.set_source_rgb(r, g, b)

        ext = self.ctx.text_extents(content)
        dx = 0.0
        if anchor == "middle":
            dx = -ext.x_advance / 2.0
        elif anchor == "end":
            dx = -ext.x_advance

        self.ctx.translate(x * PT_PER_MM, y * PT_PER_MM)
        if rotate_deg != 0.0:
            self.ctx.rotate(math.radians(rotate_deg))
        self.ctx.move_to(dx, 0.0)
        self.ctx.show_text(content)
        self.ctx.restore()

        attrs = [
            f'x="{_fmt(x)}"',
            f'y="{_fmt(y)}"',
            f'font-family="{FONT_FAMILY_SVG}"',
            f'font-size="{_fmt(size_mm)}"',
            f'fill="{fill}"',
        ]
        if bold:
            attrs.append('font-weight="bold"')
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if rotate_deg != 0.0:
            attrs.append(f'transform="rotate({_fmt(rotate_deg)} {_fmt(x)} {_fmt(y)})"')
        self.svg_lines.append(f"{self._pad()}<text {' '.join(attrs)}>{_xml_escape(content)}</text>")

    def finish(self, svg_path: Path) -> None:
        self.ctx.show_page()
        self.surface.finish()
        self.svg_lines.append("</svg>")
        svg_path.write_text("\n".join(self.svg_lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Sheet drawing components
# ---------------------------------------------------------------------------
def draw_header(canvas: DualCanvas) -> None:
    canvas.begin_group("page-frame")
    canvas.rect(0.0, 0.0, PAGE_W_MM, PAGE_H_MM, fill="#ffffff", stroke=None)
    canvas.rect(5.0, 5.0, PAGE_W_MM - 10.0, PAGE_H_MM - 10.0, fill=None, stroke="#cbd5e1", stroke_width=0.3)
    canvas.end_group()

    canvas.begin_group("header")
    canvas.text(
        8.5,
        10.4,
        "1:1 Printable Cylindrical Calibration Phantom (D = 28.0 mm, H = 120.0 mm | 50 mL Tube Proxy)",
        size_mm=3.9,
        bold=True,
        fill="#0f172a",
    )
    canvas.text(
        8.5,
        14.1,
        "PRINT AT 100% ACTUAL SIZE (A4 210x297 mm, Disable Fit-to-Page)  |  Verify 100.0 mm & 50.0 mm bars before cutting.",
        size_mm=2.35,
        fill="#475569",
    )
    canvas.line(8.5, 15.8, 201.5, 15.8, stroke="#cbd5e1", stroke_width=0.3)
    canvas.end_group()


def draw_cylinder_wrap(canvas: DualCanvas, x0: float, y_top: float, tag: str, subtitle: str) -> None:
    x_seam = x0 + BODY_W_MM
    x_right = x_seam + GLUE_W_MM
    y_base = y_top + BODY_H_MM
    y_tabs_bot = y_base + TAB_H_MM
    x_front_mid = x0 + BODY_W_MM / 2.0

    canvas.begin_group(
        f"cylinder-wrap-{tag}",
        {
            "data-body-width-mm": f"{BODY_W_MM:.4f}",
            "data-body-height-mm": f"{BODY_H_MM:.4f}",
            "data-glue-width-mm": f"{GLUE_W_MM:.4f}",
            "data-tab-height-mm": f"{TAB_H_MM:.4f}",
        },
    )

    # 1. Glue overlap tab (+14.0 mm wide, chamfered top/bottom outer corners for clean rolling)
    chamfer = 2.5
    glue_poly = [
        (x_seam, y_top),
        (x_right, y_top + chamfer),
        (x_right, y_base - chamfer),
        (x_seam, y_base),
    ]
    canvas.polygon(
        glue_poly,
        fill="#f1f5f9",
        stroke="#0f172a",
        stroke_width=0.35,
        elem_id=f"{tag}-glue-tab",
    )

    # Subtle alignment ticks extending into the glue tab at each target ring height
    for _, z_mm in TARGET_RINGS_MM:
        y_ring = y_base - z_mm
        canvas.line(x_seam + 0.4, y_ring, x_seam + 3.2, y_ring, stroke="#94a3b8", stroke_width=0.25)

    # Vertical glue instructions inside glue tab (hidden once rolled)
    canvas.text(
        x_seam + 7.2,
        y_top + BODY_H_MM * 0.50,
        f"{subtitle}  |  GLUE TAB (+14 mm) — Align left edge to dashed seam -> exact D=28.0 mm",
        size_mm=2.15,
        fill="#334155",
        bold=True,
        anchor="middle",
        rotate_deg=90.0,
    )
    # Small leftward arrows pointing to the exact alignment seam
    for z_arr in (22.0, 56.0, 100.0):
        y_a = y_base - z_arr
        canvas.line(x_seam + 4.4, y_a, x_seam + 1.0, y_a, stroke="#0284c7", stroke_width=0.3)
        canvas.polygon(
            [(x_seam + 0.8, y_a), (x_seam + 2.1, y_a - 0.7), (x_seam + 2.1, y_a + 0.7)],
            fill="#0284c7",
            stroke=None,
        )

    # Rim datum captions neatly on glue tab (kept off cylinder face)
    canvas.text(x_seam + 1.4, y_top + 3.2, "z=120", size_mm=1.8, fill="#64748b")
    canvas.text(x_seam + 1.4, y_base - 1.4, "z=0.0", size_mm=1.8, fill="#64748b")

    # 2. Main cylinder body background (pure white for high-contrast rings)
    canvas.rect(
        x0,
        y_top,
        BODY_W_MM,
        BODY_H_MM,
        fill="#ffffff",
        stroke=None,
        elem_id=f"{tag}-body-fill",
    )

    # 3. 5 high-contrast circumferential target rings (0.9 mm solid crisp black)
    #    Keep front half pure geometric lines; tiny subtle labels ONLY near back glue seam (x ~ 78..86 mm)
    for ring_name, z_mm in TARGET_RINGS_MM:
        y_ring = y_base - z_mm
        canvas.line(
            x0,
            y_ring,
            x_seam,
            y_ring,
            stroke="#000000",
            stroke_width=RING_STROKE_MM,
            line_cap="butt",
            elem_id=f"{tag}-ring-{ring_name.lower()}",
            extra_attrs={"data-z-mm": f"{z_mm:.1f}"},
        )
        canvas.text(
            x_seam - 1.2,
            y_ring - 1.25,
            f"{ring_name} ({int(z_mm)}mm)",
            size_mm=1.95,
            fill="#64748b",
            anchor="end",
        )

    # Subtle rear-only datum annotation near seam at z=0.0 mm
    canvas.text(
        x_seam - 1.2,
        y_base - 1.3,
        "z = 0.0 mm datum",
        size_mm=1.85,
        fill="#64748b",
        anchor="end",
    )
    # Tiny subtle front-center alignment tick on base datum line only (away from target ring zone)
    canvas.line(x_front_mid, y_base - 1.8, x_front_mid, y_base + 1.8, stroke="#94a3b8", stroke_width=0.25)

    # 4. Crisp solid cut edges (top rim z=120 mm, left edge x=0) and base datum fold line (z=0.0 mm)
    canvas.line(
        x0,
        y_top,
        x_seam,
        y_top,
        stroke="#000000",
        stroke_width=0.40,
        elem_id=f"{tag}-top-rim",
        extra_attrs={"data-z-mm": "120.0"},
    )
    canvas.line(x0, y_top, x0, y_base, stroke="#000000", stroke_width=0.40, elem_id=f"{tag}-left-edge")
    canvas.line(
        x0,
        y_base,
        x_seam,
        y_base,
        stroke="#0f172a",
        stroke_width=0.45,
        elem_id=f"{tag}-base-datum",
        extra_attrs={"data-z-mm": "0.0"},
    )

    # 5. Crisp dashed alignment seam line at exact x = x0 + 87.9646 mm
    canvas.line(
        x_seam,
        y_top,
        x_seam,
        y_base,
        stroke="#0284c7",
        stroke_width=0.45,
        dash=(2.4, 1.4),
        elem_id=f"{tag}-seam-line",
        extra_attrs={"data-circumference-mm": f"{BODY_W_MM:.4f}"},
    )

    # 6. Bottom mounting tabs: 8 trapezoidal fold tabs (10.0 mm tall below z = 0.0 mm)
    tab_pitch = BODY_W_MM / N_BASE_TABS
    inset = (tab_pitch - TAB_TIP_WIDTH_MM) / 2.0
    for idx in range(N_BASE_TABS):
        tx0 = x0 + idx * tab_pitch
        tx1 = tx0 + tab_pitch
        tab_pts = [
            (tx0, y_base),
            (tx0 + inset, y_tabs_bot),
            (tx1 - inset, y_tabs_bot),
            (tx1, y_base),
        ]
        canvas.polygon(tab_pts, fill="#f8fafc", stroke=None, closed=True)
        canvas.polygon(
            tab_pts,
            fill=None,
            stroke="#0f172a",
            stroke_width=0.35,
            closed=False,
            elem_id=f"{tag}-base-tab-{idx + 1}",
        )

    # Re-stroke base datum cleanly on top of tab fills so z=0.0 mm line is razor-sharp
    canvas.line(x0, y_base, x_seam, y_base, stroke="#0f172a", stroke_width=0.45)

    # Neat note in the whitespace right below the glue tab
    canvas.text(x_seam + 1.0, y_base + 4.0, "8x Base Tabs", size_mm=1.9, fill="#475569", bold=True)
    canvas.text(x_seam + 1.0, y_base + 6.6, "(10 mm tall)", size_mm=1.8, fill="#64748b")
    canvas.text(x_seam + 1.0, y_base + 9.1, "Fold 90 deg", size_mm=1.8, fill="#64748b")

    canvas.end_group()


def draw_stiffening_disc(canvas: DualCanvas, cx: float, cy: float, disc_id: str, label: str) -> None:
    canvas.begin_group(
        disc_id,
        {
            "data-inner-diameter-mm": f"{DISC_INNER_DIAM_MM:.2f}",
            "data-outer-diameter-mm": f"{2.0 * DISC_OUTER_R_MM:.2f}",
        },
    )

    # Outer star-like contour of 8 radial trapezoidal fold tabs around r = 13.9 mm
    sector_rad = 2.0 * math.pi / DISC_N_TABS
    base_half = math.radians(21.0)
    tip_half = math.radians(15.5)
    outline_pts: list[tuple[float, float]] = []
    for k in range(DISC_N_TABS):
        theta_c = (k + 0.5) * sector_rad
        a_notch_l = k * sector_rad
        a_base_l = theta_c - base_half
        a_tip_l = theta_c - tip_half
        a_tip_r = theta_c + tip_half
        a_base_r = theta_c + base_half

        outline_pts.append(
            (cx + DISC_INNER_R_MM * math.cos(a_notch_l), cy + DISC_INNER_R_MM * math.sin(a_notch_l))
        )
        outline_pts.append(
            (cx + DISC_INNER_R_MM * math.cos(a_base_l), cy + DISC_INNER_R_MM * math.sin(a_base_l))
        )
        outline_pts.append(
            (cx + DISC_OUTER_R_MM * math.cos(a_tip_l), cy + DISC_OUTER_R_MM * math.sin(a_tip_l))
        )
        outline_pts.append(
            (cx + DISC_OUTER_R_MM * math.cos(a_tip_r), cy + DISC_OUTER_R_MM * math.sin(a_tip_r))
        )
        outline_pts.append(
            (cx + DISC_INNER_R_MM * math.cos(a_base_r), cy + DISC_INNER_R_MM * math.sin(a_base_r))
        )

    canvas.polygon(
        outline_pts,
        fill="#f8fafc",
        stroke="#000000",
        stroke_width=0.35,
        closed=True,
        elem_id=f"{disc_id}-tabs-outline",
    )

    # Inner stiffening circle (exact D = 27.8 mm, dashed fold crease)
    canvas.circle(
        cx,
        cy,
        DISC_INNER_R_MM,
        fill="#ffffff",
        stroke="#0f172a",
        stroke_width=0.40,
        dash=(1.8, 1.1),
        elem_id=f"{disc_id}-inner-circle",
        extra_attrs={"data-diameter-mm": f"{DISC_INNER_DIAM_MM:.2f}"},
    )

    # Center crosshair
    ch = 5.5
    canvas.line(cx - ch, cy, cx + ch, cy, stroke="#475569", stroke_width=0.28)
    canvas.line(cx, cy - ch, cx, cy + ch, stroke="#475569", stroke_width=0.28)
    canvas.circle(cx, cy, 0.65, fill="#0f172a", stroke=None)

    canvas.text(cx, cy - 7.3, label, size_mm=2.1, bold=True, fill="#0f172a", anchor="middle")
    canvas.text(cx, cy + 8.9, f"D = {DISC_INNER_DIAM_MM:.1f} mm", size_mm=2.0, fill="#334155", anchor="middle")

    canvas.end_group()


def draw_stiffening_discs_section(canvas: DualCanvas) -> None:
    canvas.begin_group("stiffening-discs-section")
    canvas.text(
        119.5,
        22.2,
        "STIFFENING DISCS (2x — Inner D = 27.8 mm)",
        size_mm=2.85,
        bold=True,
        fill="#0f172a",
    )
    draw_stiffening_disc(canvas, DISC1_CENTER[0], DISC1_CENTER[1], "stiffening-disc-top", "TOP DISC")
    draw_stiffening_disc(canvas, DISC2_CENTER[0], DISC2_CENTER[1], "stiffening-disc-base", "BASE DISC")
    canvas.text(
        119.5,
        68.2,
        "Cut solid outer tabs; fold on dashed D=27.8 mm circle & glue inside ends.",
        size_mm=2.05,
        fill="#475569",
    )
    canvas.end_group()


def draw_shift_guide(canvas: DualCanvas) -> None:
    x0 = SHIFT_STRIP_X
    y0 = SHIFT_STRIP_Y
    w = SHIFT_STRIP_W
    h = SHIFT_STRIP_H
    cy = SHIFT_CY
    cx0 = SHIFT_CX_NOMINAL
    cx1 = SHIFT_CX_SHIFTED

    canvas.begin_group(
        "shift-guide-9mm",
        {
            "data-shift-mm": f"{SHIFT_MM:.4f}",
            "data-circle-diameter-mm": f"{TUBE_DIAM_MM:.2f}",
        },
    )
    canvas.text(
        x0,
        78.3,
        "+9.0 mm POSITIVE-CONTROL SHIFT GUIDE",
        size_mm=2.85,
        bold=True,
        fill="#0f172a",
    )

    # Cutout strip rectangle (80 x 30 mm; 30 mm fits cleanly in the 32 mm gap between ArUco ID 0-3)
    canvas.rect(
        x0,
        y0,
        w,
        h,
        fill="#f8fafc",
        stroke="#000000",
        stroke_width=0.40,
        elem_id="shift-strip-border",
    )

    # Reticle alignment axis lines (centerline along X + vertical crosshair at nominal 0 mm)
    canvas.line(x0, cy, cx1 + TUBE_RADIUS_MM + 2.0, cy, stroke="#64748b", stroke_width=0.25)
    canvas.line(cx0, y0, cx0, y0 + h, stroke="#0284c7", stroke_width=0.28)
    canvas.line(cx1, y0 + 1.0, cx1, y0 + h - 1.0, stroke="#dc2626", stroke_width=0.25, dash=(1.2, 1.0))

    # Crisp edge alignment ticks at left edge (y=cy) and top/bottom edges (x=cx0) for ArUco reticle alignment
    canvas.line(x0, cy, x0 + 3.2, cy, stroke="#0f172a", stroke_width=0.55)
    canvas.line(cx0, y0, cx0, y0 + 2.2, stroke="#0f172a", stroke_width=0.55)
    canvas.line(cx0, y0 + h - 2.2, cx0, y0 + h, stroke="#0f172a", stroke_width=0.55)

    # Circle 0: 0 mm Nominal (solid blue, D = 28.0 mm)
    canvas.circle(
        cx0,
        cy,
        TUBE_RADIUS_MM,
        fill="#e0f2fe",
        fill_alpha=0.35,
        stroke="#0284c7",
        stroke_width=0.55,
        elem_id="shift-circle-nominal",
        extra_attrs={"data-offset-mm": "0.0", "data-diameter-mm": "28.0"},
    )

    # Circle 1: +9.0 mm Positive-Control Shift (dashed red, D = 28.0 mm — distinct even in B&W!)
    canvas.circle(
        cx1,
        cy,
        TUBE_RADIUS_MM,
        fill="#fee2e2",
        fill_alpha=0.25,
        stroke="#dc2626",
        stroke_width=0.55,
        dash=(2.2, 1.2),
        elem_id="shift-circle-plus9mm",
        extra_attrs={"data-offset-mm": "9.0", "data-diameter-mm": "28.0"},
    )

    # Center dots
    canvas.circle(cx0, cy, 0.85, fill="#0284c7", stroke=None)
    canvas.circle(cx1, cy, 0.85, fill="#dc2626", stroke=None)

    # Exact +9.0 mm center-to-center dimension arrow
    y_dim = cy - 4.8
    canvas.line(cx0, y_dim, cx1, y_dim, stroke="#0f172a", stroke_width=0.32)
    canvas.line(cx0, cy - 1.3, cx0, y_dim - 0.9, stroke="#0f172a", stroke_width=0.22)
    canvas.line(cx1, cy - 1.3, cx1, y_dim - 0.9, stroke="#0f172a", stroke_width=0.22)
    canvas.polygon(
        [(cx1, y_dim), (cx1 - 1.7, y_dim - 0.65), (cx1 - 1.7, y_dim + 0.65)],
        fill="#0f172a",
        stroke=None,
    )
    dim_cx = (cx0 + cx1) / 2.0
    canvas.rect(
        dim_cx - 4.1,
        y_dim - 3.3,
        8.2,
        2.5,
        fill="#ffffff",
        fill_alpha=0.92,
        stroke=None,
        rx=0.5,
    )
    canvas.text(
        dim_cx,
        y_dim - 1.4,
        "+9.0 mm",
        size_mm=1.8,
        bold=True,
        fill="#0f172a",
        anchor="middle",
    )

    # Subtle labels inside left/right crescent regions
    canvas.text(cx0 - 9.2, cy + 3.4, "0", size_mm=2.2, bold=True, fill="#0284c7", anchor="middle")
    canvas.text(cx1 + 9.2, cy + 3.4, "+9", size_mm=2.2, bold=True, fill="#dc2626", anchor="middle")

    # Right-hand legend wing inside the cutout strip (x = 164.0..198.5)
    lx = 164.5
    canvas.text(lx, y0 + 5.5, "SHIFT GUIDE (+X)", size_mm=2.2, bold=True, fill="#0f172a")
    canvas.line(lx, y0 + 9.2, lx + 4.8, y0 + 9.2, stroke="#0284c7", stroke_width=0.6)
    canvas.text(lx + 6.0, y0 + 9.9, "0 mm Nominal", size_mm=1.95, fill="#0284c7", bold=True)

    canvas.line(lx, y0 + 13.8, lx + 4.8, y0 + 13.8, stroke="#dc2626", stroke_width=0.6, dash=(1.6, 0.9))
    canvas.text(lx + 6.0, y0 + 14.5, "+9.0 mm Shift", size_mm=1.95, fill="#dc2626", bold=True)

    canvas.text(lx, y0 + 19.5, "Circles: D = 28.0 mm", size_mm=1.85, fill="#334155")
    canvas.text(lx, y0 + 23.4, "Align 0-ticks to reticle", size_mm=1.85, fill="#334155")

    # +X direction arrow at bottom of right wing
    ay = y0 + 26.8
    canvas.line(lx, ay, lx + 22.0, ay, stroke="#0f172a", stroke_width=0.35)
    canvas.polygon([(lx + 23.5, ay), (lx + 21.5, ay - 0.8), (lx + 21.5, ay + 0.8)], fill="#0f172a", stroke=None)
    canvas.text(lx + 25.0, ay + 0.7, "+X", size_mm=2.0, bold=True, fill="#0f172a")

    canvas.text(
        x0,
        y0 + h + 4.0,
        "Cut 80x30 mm strip; align 0 mm ticks to ArUco reticle (clears ID 0-3).",
        size_mm=2.0,
        fill="#475569",
    )
    canvas.text(
        x0,
        y0 + h + 7.2,
        "Exact 9.0 mm center-to-center +X positive-control shift (no spacer block).",
        size_mm=2.0,
        fill="#475569",
    )
    canvas.end_group()


def draw_specs_and_scale_bars(canvas: DualCanvas) -> None:
    # 1. Specification Summary Box (left sub-column)
    sx, sy, sw, sh = 119.5, 127.0, 51.5, 92.0
    canvas.begin_group("spec-summary")
    canvas.rect(sx, sy, sw, sh, fill="#f8fafc", stroke="#cbd5e1", stroke_width=0.35, rx=1.5)
    canvas.text(sx + 3.0, sy + 5.8, "PHANTOM SPECIFICATIONS", size_mm=2.4, bold=True, fill="#0f172a")

    spec_rows = [
        ("Outer Diameter:", "28.0 mm (r = 14.0)"),
        ("Circumference:", f"{BODY_W_MM:.3f} mm"),
        ("Total Height:", "120.0 mm (z = 0..120)"),
        ("Glue Overlap:", "+14.0 mm"),
        ("Base Fold Tabs:", "8 x 10.0 mm"),
        ("Stiffening Discs:", "2 x D = 27.8 mm"),
        ("Shift Control:", "+9.0 mm (+X axis)"),
    ]
    yy = sy + 11.4
    for key, val in spec_rows:
        canvas.text(sx + 3.0, yy, key, size_mm=2.0, bold=True, fill="#334155")
        canvas.text(sx + sw - 2.8, yy, val, size_mm=2.0, fill="#0f172a", anchor="end")
        yy += 5.1

    canvas.line(sx + 2.5, yy - 1.5, sx + sw - 2.5, yy - 1.5, stroke="#cbd5e1", stroke_width=0.3)
    yy += 3.4
    canvas.text(sx + 3.0, yy, "TARGET RINGS (0.9 mm black)", size_mm=2.2, bold=True, fill="#0f172a")
    yy += 5.2
    canvas.text(sx + 3.0, yy, "R1:  70.0 mm", size_mm=2.05, fill="#0f172a")
    canvas.text(sx + 27.5, yy, "R4: 107.0 mm", size_mm=2.05, fill="#0f172a")
    yy += 4.9
    canvas.text(sx + 3.0, yy, "R2:  82.0 mm", size_mm=2.05, fill="#0f172a")
    canvas.text(sx + 27.5, yy, "R5: 115.0 mm", size_mm=2.05, fill="#0f172a")
    yy += 4.9
    canvas.text(sx + 3.0, yy, "R3:  95.0 mm", size_mm=2.05, fill="#0f172a")
    canvas.text(sx + 27.5, yy, "(from z = 0)", size_mm=1.95, fill="#64748b")

    canvas.line(sx + 2.5, yy + 3.4, sx + sw - 2.5, yy + 3.4, stroke="#cbd5e1", stroke_width=0.3)
    canvas.text(sx + 3.0, yy + 8.0, "Camera-facing front half has", size_mm=1.95, fill="#475569")
    canvas.text(sx + 3.0, yy + 11.4, "pure lines only (blind clicking);", size_mm=1.95, fill="#475569")
    canvas.text(sx + 3.0, yy + 14.8, "labels sit near rear glue seam.", size_mm=1.95, fill="#475569")
    canvas.end_group()

    # 2. 50.0 mm Horizontal X-Axis Scale Verification Bar (below Spec Box)
    hx, hy, hw, hh = SCALE_H_X, SCALE_H_Y, SCALE_H_W, SCALE_H_H
    canvas.begin_group("scale-bar-50mm-x", {"data-length-mm": f"{SCALE_BAR_H_MM:.1f}"})
    canvas.text(hx, hy - 2.2, "50.0 mm X-Axis Scale Check", size_mm=2.25, bold=True, fill="#0f172a")
    for idx in range(5):
        fill = "#0f172a" if idx % 2 == 0 else "#ffffff"
        canvas.rect(hx + idx * 10.0, hy, 10.0, hh, fill=fill, stroke=None)
    canvas.rect(hx, hy, hw, hh, fill=None, stroke="#000000", stroke_width=0.40, elem_id="scale-bar-50mm-frame")
    for mm_tick in (0, 10, 20, 25, 30, 40, 50):
        tx = hx + mm_tick
        tlen = 2.0 if mm_tick in (0, 25, 50) else 1.1
        canvas.line(tx, hy + hh, tx, hy + hh + tlen, stroke="#0f172a", stroke_width=0.32)
    canvas.text(hx, hy + hh + 4.8, "0", size_mm=2.0, fill="#0f172a", anchor="start")
    canvas.text(hx + 25.0, hy + hh + 4.8, "25", size_mm=2.0, fill="#0f172a", anchor="middle")
    canvas.text(hx + 50.0, hy + hh + 4.8, "50 mm", size_mm=2.0, fill="#0f172a", anchor="end")
    canvas.end_group()

    # 3. 100.0 mm Vertical Print-Scale Verification Bar (Exact 100.0 mm = 283.4646 pt along Y/Z)
    vx, vy_top, vw, vh = SCALE_V_X, SCALE_V_Y_TOP, SCALE_V_W, SCALE_V_H
    vy_bot = vy_top + vh  # 240.0 mm
    canvas.begin_group("scale-bar-100mm", {"data-length-mm": f"{SCALE_BAR_V_MM:.1f}"})
    canvas.text(vx + 11.0, vy_top - 9.8, "100.0 mm", size_mm=2.6, bold=True, fill="#0f172a", anchor="middle")
    canvas.text(vx + 11.0, vy_top - 6.3, "Scale Bar", size_mm=2.15, bold=True, fill="#334155", anchor="middle")
    canvas.text(vx + 11.0, vy_top - 3.3, "(Y / Z Check)", size_mm=1.8, fill="#64748b", anchor="middle")

    # 10 alternating 10.0 mm black/white blocks (0 at bottom -> 100 mm at top)
    for idx in range(10):
        seg_y = vy_bot - (idx + 1) * 10.0
        fill = "#000000" if idx % 2 == 0 else "#ffffff"
        canvas.rect(vx, seg_y, vw, 10.0, fill=fill, stroke=None)

    # Exact outer border frame + exact 100.0 mm verification spine line
    canvas.rect(
        vx,
        vy_top,
        vw,
        vh,
        fill=None,
        stroke="#000000",
        stroke_width=0.45,
        elem_id="scale-bar-100mm-frame",
    )
    canvas.line(
        vx,
        vy_top,
        vx,
        vy_bot,
        stroke="#000000",
        stroke_width=0.45,
        elem_id="scale-bar-100mm-edge",
        extra_attrs={"data-length-mm": "100.0"},
    )

    # Ticks: every 10 mm minor, 0 / 50 / 100 mm major with crisp labels
    for mm in range(0, 101, 10):
        ty = vy_bot - mm
        is_major = mm in (0, 50, 100)
        tick_len = 3.0 if is_major else 1.6
        sw_tick = 0.40 if is_major else 0.25
        canvas.line(vx + vw, ty, vx + vw + tick_len, ty, stroke="#0f172a", stroke_width=sw_tick)
        if is_major:
            canvas.text(
                vx + vw + 3.8,
                ty + 0.75,
                f"{mm} mm",
                size_mm=2.2,
                bold=True,
                fill="#0f172a",
            )
        else:
            canvas.text(
                vx + vw + 2.4,
                ty + 0.6,
                f"{mm}",
                size_mm=1.65,
                fill="#64748b",
            )

    canvas.text(
        vx + 11.0,
        vy_bot + 5.2,
        "Check <=0.5mm",
        size_mm=1.85,
        fill="#475569",
        anchor="middle",
    )
    canvas.end_group()


def draw_assembly_checklist(canvas: DualCanvas) -> None:
    x0, y0, w, h = 119.5, 250.5, 81.5, 37.0
    canvas.begin_group("assembly-checklist")
    canvas.rect(x0, y0, w, h, fill="#f8fafc", stroke="#cbd5e1", stroke_width=0.35, rx=1.5)
    canvas.text(x0 + 3.0, y0 + 5.2, "QUICK ASSEMBLY & USE", size_mm=2.4, bold=True, fill="#0f172a")
    steps = [
        "1. Print A4 at 100% (no Fit-to-Page); verify 100 mm & 50 mm bars.",
        "2. Cut wrap + 2 discs; pre-curl paper gently around a pen/bottle.",
        "3. Glue left edge EXACTLY onto blue dashed seam -> D = 28.0 mm.",
        "4. Insert & glue Top/Base D=27.8 mm discs (+ optional paper core).",
        "5. Aim seam away from camera so front click face stays clean.",
        "6. Fold 8 base tabs in/out; align on ArUco reticle (+9 mm strip).",
    ]
    yy = y0 + 10.2
    for line_txt in steps:
        canvas.text(x0 + 3.0, yy, line_txt, size_mm=1.98, fill="#334155")
        yy += 4.6
    canvas.end_group()


# ---------------------------------------------------------------------------
# Mathematical self-verification of both SVG and PDF outputs
# ---------------------------------------------------------------------------
def verify_outputs(svg_path: Path, pdf_path: Path) -> dict[str, float]:
    # 1. Verify SVG geometry
    tree = ET.parse(svg_path)
    root = tree.getroot()
    assert root.attrib.get("width") == "210mm", f"Bad SVG width: {root.attrib.get('width')}"
    assert root.attrib.get("height") == "297mm", f"Bad SVG height: {root.attrib.get('height')}"
    assert root.attrib.get("viewBox") == "0 0 210 297", f"Bad SVG viewBox: {root.attrib.get('viewBox')}"

    ns = {"svg": "http://www.w3.org/2000/svg"}
    by_id = {el.attrib["id"]: el for el in root.findall(".//*[@id]", ns)}

    for tag in ("primary", "spare"):
        base_y = float(by_id[f"{tag}-base-datum"].attrib["y1"])
        top_y = float(by_id[f"{tag}-top-rim"].attrib["y1"])
        left_x = float(by_id[f"{tag}-top-rim"].attrib["x1"])
        seam_x = float(by_id[f"{tag}-top-rim"].attrib["x2"])
        assert abs((base_y - top_y) - BODY_H_MM) < 1e-3, f"{tag} height mismatch"
        assert abs((seam_x - left_x) - BODY_W_MM) < 1e-3, f"{tag} circumference mismatch"
        for rname, z_mm in TARGET_RINGS_MM:
            ring_el = by_id[f"{tag}-ring-{rname.lower()}"]
            ry = float(ring_el.attrib["y1"])
            assert abs((base_y - ry) - z_mm) < 1e-3, f"{tag} {rname} z mismatch"
            assert abs(float(ring_el.attrib["stroke-width"]) - RING_STROKE_MM) < 1e-3

    c0 = by_id["shift-circle-nominal"]
    c1 = by_id["shift-circle-plus9mm"]
    shift_dx_mm = float(c1.attrib["cx"]) - float(c0.attrib["cx"])
    assert abs(shift_dx_mm - SHIFT_MM) < 1e-4, f"Shift dx mismatch: {shift_dx_mm}"
    assert abs(float(c0.attrib["r"]) - TUBE_RADIUS_MM) < 1e-4
    assert abs(float(c1.attrib["r"]) - TUBE_RADIUS_MM) < 1e-4

    bar_el = by_id["scale-bar-100mm-edge"]
    bar_len_mm = float(bar_el.attrib["y2"]) - float(bar_el.attrib["y1"])
    assert abs(bar_len_mm - SCALE_BAR_V_MM) < 1e-4, f"100 mm bar mismatch: {bar_len_mm}"

    # 2. Verify PDF MediaBox and decompressed vector coordinates in points
    pdf_bytes = pdf_path.read_bytes()

    # Extract decompressed page content & object streams (PDF 1.7 stores /Page in /ObjStm)
    streams: list[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        raw = m.group(1)
        try:
            streams.append(zlib.decompress(raw).decode("latin-1", errors="ignore"))
        except zlib.error:
            streams.append(raw.decode("latin-1", errors="ignore"))
    joined_stream = "\n".join(streams)
    searchable_text = pdf_bytes.decode("latin-1", errors="ignore") + "\n" + joined_stream

    mb_match = re.search(
        r"/MediaBox\s*\[\s*([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s*\]",
        searchable_text,
    )
    assert mb_match is not None, "MediaBox not found in PDF"
    mb = [float(x) for x in mb_match.groups()]
    expected_w_pt = PAGE_W_MM * PT_PER_MM
    expected_h_pt = PAGE_H_MM * PT_PER_MM
    assert abs(mb[2] - expected_w_pt) < 0.01, f"PDF width pt mismatch: {mb[2]} vs {expected_w_pt}"
    assert abs(mb[3] - expected_h_pt) < 0.01, f"PDF height pt mismatch: {mb[3]} vs {expected_h_pt}"

    # Parse all simple "x1 y1 m x2 y2 l" line segments in the PDF stream
    seg_re = re.compile(
        r"([0-9.\-]+)\s+([0-9.\-]+)\s+m\s+([0-9.\-]+)\s+([0-9.\-]+)\s+l"
    )
    segments = [
        (float(a), float(b), float(c), float(d))
        for a, b, c, d in seg_re.findall(joined_stream)
    ]

    expected_100mm_pt = 100.0 * PT_PER_MM  # 283.4645669 pt
    expected_body_w_pt = BODY_W_MM * PT_PER_MM  # 249.348456 pt
    expected_ring_span_matches = 0
    found_100mm_pt: float | None = None

    for x1, y1, x2, y2 in segments:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx < 0.01 and abs(dy - expected_100mm_pt) < 0.01:
            found_100mm_pt = dy
        if dy < 0.01 and abs(dx - expected_body_w_pt) < 0.02:
            expected_ring_span_matches += 1

    assert found_100mm_pt is not None, (
        f"Exact 100.0 mm ({expected_100mm_pt:.4f} pt) vertical line not found in PDF stream!"
    )
    # Two wraps * (5 rings + top rim + base datum + re-stroked base datum) >= 14 exact-width horizontal lines
    assert expected_ring_span_matches >= 14, (
        f"Expected >=14 horizontal lines of width {expected_body_w_pt:.4f} pt, got {expected_ring_span_matches}"
    )

    return {
        "pdf_width_pt": mb[2],
        "pdf_height_pt": mb[3],
        "bar_100mm_pt": found_100mm_pt,
        "expected_100mm_pt": expected_100mm_pt,
        "body_width_mm": BODY_W_MM,
        "body_width_pt": expected_body_w_pt,
        "shift_dx_mm": shift_dx_mm,
        "exact_width_lines_in_pdf": float(expected_ring_span_matches),
    }


def generate(svg_path: Path, pdf_path: Path) -> dict[str, float]:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    canvas = DualCanvas(pdf_path=pdf_path, width_mm=PAGE_W_MM, height_mm=PAGE_H_MM)
    draw_header(canvas)
    draw_cylinder_wrap(canvas, WRAP_X0, WRAP1_Y_TOP, tag="primary", subtitle="WRAP 1 (PRIMARY)")
    draw_cylinder_wrap(canvas, WRAP_X0, WRAP2_Y_TOP, tag="spare", subtitle="WRAP 2 (SPARE)")
    draw_stiffening_discs_section(canvas)
    draw_shift_guide(canvas)
    draw_specs_and_scale_bars(canvas)
    draw_assembly_checklist(canvas)
    canvas.finish(svg_path)

    return verify_outputs(svg_path, pdf_path)


def main(argv: Iterable[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent / "print"
    parser = argparse.ArgumentParser(description="Generate 1:1 A4 cylindrical calibration phantom SVG and PDF.")
    parser.add_argument(
        "--svg",
        type=Path,
        default=default_root / "cylinder_phantom_a4.svg",
        help="Output SVG path",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=default_root / "cylinder_phantom_a4.pdf",
        help="Output PDF path",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    metrics = generate(args.svg, args.pdf)
    print(f"Wrote SVG: {args.svg}")
    print(f"Wrote PDF: {args.pdf}")
    print(
        f"Verified PDF MediaBox: {metrics['pdf_width_pt']:.3f} x {metrics['pdf_height_pt']:.3f} pt "
        f"(A4 exact = {PAGE_W_MM * PT_PER_MM:.3f} x {PAGE_H_MM * PT_PER_MM:.3f} pt)"
    )
    print(
        f"Verified 100.0 mm bar in PDF stream: {metrics['bar_100mm_pt']:.4f} pt "
        f"(exact = {metrics['expected_100mm_pt']:.4f} pt, err = {abs(metrics['bar_100mm_pt'] - metrics['expected_100mm_pt']):.6f} pt)"
    )
    print(
        f"Verified wrap width: {metrics['body_width_mm']:.4f} mm ({metrics['body_width_pt']:.4f} pt), "
        f"shift dx: {metrics['shift_dx_mm']:.4f} mm, exact-width PDF lines: {int(metrics['exact_width_lines_in_pdf'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
