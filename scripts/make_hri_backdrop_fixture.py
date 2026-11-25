"""Create a synthetic registered backdrop pair for testing the Studio importer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct

from PIL import Image, ImageDraw

from fit_splat_alignment import fit_alignment
from webar_bbo.hri_rehearsal import rehearsal_scene
from webar_bbo.virtual_space import project_world_to_pixel


def make_fixture(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    scene = rehearsal_scene(0)
    camera = scene.camera
    origin_z = scene.table_z_m
    reference_points = [
        ("front_left", (0.09, -0.33, 0.0), "fit", (72, 176, 226)),
        ("front_right", (0.09, 0.33, 0.0), "fit", (72, 176, 226)),
        ("back_left", (0.61, -0.33, 0.0), "fit", (72, 176, 226)),
        ("back_right", (0.61, 0.33, 0.0), "fit", (72, 176, 226)),
        ("off_plane", (0.49, 0.27, 0.135), "holdout", (224, 75, 168)),
    ]

    def splat_xyz(bench_xyz):
        x, y, z = bench_xyz
        return ((y + 0.045) / 0.1, (0.033 - x) / 0.1, (z - 0.018) / 0.1)

    anchors = {
        "anchors": [
            {"id": key, "use": use, "splat_xyz": list(splat_xyz(xyz)),
             "bench_mm": [coordinate * 1000 for coordinate in xyz]}
            for key, xyz, use, _ in reference_points
        ]
    }
    points = []
    for i in range(44):
        for j in range(55):
            hue = 7 if (i // 5 + j // 5) % 2 else 0
            points.append(((0.04 + i * 0.014, -0.38 + j * 0.014, -0.005), 0.011, (70+hue, 96+hue, 113+hue)))
    for _, center, _, color in reference_points:
        points.append((center, 0.02, color))

    properties = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"]
    header.extend(f"property float {name}" for name in properties.split())
    header.extend(["end_header", ""])
    with (directory / "bench.ply").open("wb") as stream:
        stream.write("\n".join(header).encode("ascii"))
        for point, radius, color in points:
            sh = [(component / 255 - 0.5) / 0.28209479177387814 for component in color]
            scale = math.log(radius / 0.1)
            stream.write(struct.pack("<17f", *splat_xyz(point), 0, 0, 0, *sh, 5, scale, scale, scale, 1, 0, 0, 0))

    image = Image.new("RGB", (camera.width_px, camera.height_px), (15, 23, 42))
    draw = ImageDraw.Draw(image)
    projected = []
    for (x, y, z), radius, color in points:
        u, v, depth = project_world_to_pixel((x, y, z + origin_z), camera)
        size = radius * camera.height_px / (2 * depth * math.tan(math.radians(camera.fovy_deg / 2)))
        projected.append((depth, u, v, size, color))
    for _, u, v, radius, color in sorted(projected, reverse=True):
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=color)
    image.save(directory / "bench.png")

    manifest = {
        "splat": "bench.ply",
        "photo": "bench.png",
        "alignment": "alignment.json",
        "bench_origin_world_m": [0, 0, origin_z],
        "camera": camera.to_dict(),
    }
    for name, data in (
        ("scene.json", manifest), ("anchors.json", anchors),
        ("alignment.json", fit_alignment(anchors, max_holdout_mm=0.01)),
    ):
        (directory / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    make_fixture(parser.parse_args().out_dir)
