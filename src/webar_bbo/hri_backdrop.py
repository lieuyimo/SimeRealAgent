"""Load a co-registered fixed image, Gaussian splat and Studio camera."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

from webar_bbo.virtual_space import VirtualCameraSpec

HRI_WIDTH = 840
HRI_HEIGHT = 560


def _vector(value: object, length: int, label: str) -> tuple[float, ...]:
    if (not isinstance(value, list) or len(value) != length
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError(f"{label} must contain {length} finite numbers")
    return tuple(value)


@dataclass(frozen=True)
class HriBackdrop:
    camera: VirtualCameraSpec
    splat: Path
    photo: Path
    world_from_splat_m: list[list[float]]
    asset_id: str

    def client_config(self) -> dict:
        return {
            "id": self.asset_id,
            "splat_url": f"/hri-backdrop/splat{self.splat.suffix.lower()}",
            "photo_url": f"/hri-backdrop/photo{self.photo.suffix.lower()}",
            "camera": self.camera.to_dict(),
            "world_from_splat_m": self.world_from_splat_m,
        }


def load_backdrop(directory: Path) -> HriBackdrop:
    directory = directory.resolve()
    manifest_path = directory / "scene.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("HRI backdrop scene.json must contain an object")

    def asset(key: str, suffixes: tuple[str, ...]) -> Path:
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing HRI backdrop {key}")
        path = (directory / value).resolve()
        if (not path.is_relative_to(directory) or path.suffix.lower() not in suffixes
                or not path.is_file()):
            raise ValueError(f"HRI backdrop {key} must be a supported file inside {directory}")
        return path

    splat = asset("splat", (".ply", ".spz", ".sog", ".splat"))
    photo = asset("photo", (".jpg", ".jpeg", ".png", ".webp"))
    alignment = asset("alignment", (".json",))
    report = json.loads(alignment.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("passes_holdout_tolerance") is False:
        raise ValueError("HRI backdrop alignment report failed held-out validation")
    transform = report.get("bench_from_splat_m")
    if not isinstance(transform, list) or len(transform) != 4:
        raise ValueError("Missing 4×4 bench_from_splat_m in the alignment report")
    matrix = [list(_vector(row, 4, "alignment row")) for row in transform]
    if matrix[3] != [0, 0, 0, 1]:
        raise ValueError("Backdrop alignment must be affine")
    axes = list(zip(*(row[:3] for row in matrix[:3])))
    scale = math.hypot(*axes[0])
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("Backdrop alignment must have positive scale")
    unit = [tuple(component / scale for component in axis) for axis in axes]
    a, b, c = unit
    determinant = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        + a[1] * (b[2] * c[0] - b[0] * c[2])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if (any(not math.isclose(math.hypot(*axis), 1.0, rel_tol=1e-6) for axis in unit)
            or not math.isclose(determinant, 1.0, rel_tol=1e-6)):
        raise ValueError("Backdrop alignment must be a proper rotation with uniform scale")
    origin = _vector(manifest.get("bench_origin_world_m"), 3, "bench_origin_world_m")
    for axis, coordinate in enumerate(origin):
        matrix[axis][3] += coordinate

    raw_cam = manifest.get("camera")
    if not isinstance(raw_cam, dict):
        raise ValueError("An aligned fixed camera is required")
    position = _vector(raw_cam.get("pos_m"), 3, "camera.pos_m")
    lookat = _vector(raw_cam.get("lookat_m"), 3, "camera.lookat_m")
    distance = math.dist(position, lookat)
    fovy = raw_cam.get("fovy_deg")
    if (not 0.45 <= distance <= 2.6 or type(fovy) not in (int, float) or not 20 <= fovy <= 90
            or raw_cam.get("width_px") != HRI_WIDTH or raw_cam.get("height_px") != HRI_HEIGHT):
        raise ValueError(f"Use a Studio camera with a {HRI_WIDTH}×{HRI_HEIGHT} fixed image")
    camera = VirtualCameraSpec(
        name="hri_backdrop", pos_m=position, lookat_m=lookat, fovy_deg=fovy,
        width_px=HRI_WIDTH, height_px=HRI_HEIGHT,
    )

    digest = sha256()
    for path in (manifest_path, alignment, photo, splat):
        with path.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return HriBackdrop(camera, splat, photo, matrix, digest.hexdigest())
