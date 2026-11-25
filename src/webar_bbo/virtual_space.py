"""Unified 3D virtual workspace specification, exact camera-cylinder geometry, and MuJoCo/Three.js sync."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any

from webar_bbo.protocol import SchemaValidationError


HELD_OUT_MULTILAYOUT_SEEDS: frozenset[int] = frozenset({1, 2, 4, 7, 9, 11})
OOD_TEST_MIN_SEED = 100
TRAIN_SEED_RANGE = (20, 79)
VAL_SEED_RANGE = (80, 99)

VALID_SPLITS = ("train", "val", "ood_test", "studio_manual")
VALID_VARIANTS = ("nominal", "cluttered_wet")
SCENE_FEATURE_DIM = 20

AUTOBIO_LAB_PROP_CATALOG: dict[str, dict[str, Any]] = {
    "mini_centrifuge": {
        "rel_xml": "model/instrument/centrifuge_tiangen_tgear_mini.xml",
        "label": "TianGen Mini Centrifuge",
        "default_z_m": 0.824,
        "footprint_radius_m": 0.105,
    },
    "thermal_cycler": {
        "rel_xml": "model/instrument/thermal_cycler_biorad_c1000.xml",
        "label": "Bio-Rad C1000 PCR Cycler",
        "default_z_m": 0.824,
        "footprint_radius_m": 0.185,
    },
    "centrifuge_5430": {
        "rel_xml": "model/instrument/centrifuge_eppendorf_5430.xml",
        "label": "Eppendorf 5430 Centrifuge",
        "default_z_m": 0.824,
        "footprint_radius_m": 0.195,
    },
    "tip_box": {
        "rel_xml": "model/object/tip_box.gen.xml",
        "label": "24-Slot Pipette Tip Box",
        "default_z_m": 0.844,
        "footprint_radius_m": 0.036,
    },
    "pcr_plate": {
        "rel_xml": "model/object/pcr_plate_96well.gen.xml",
        "label": "96-Well PCR Plate",
        "default_z_m": 0.834,
        "footprint_radius_m": 0.072,
    },
    "pipette_rack": {
        "rel_xml": "model/object/pipette_rack.gen.xml",
        "label": "Tri-Pipette Rack",
        "default_z_m": 0.824,
        "footprint_radius_m": 0.110,
    },
    "extra_rack": {
        "rel_xml": "model/object/centrifuge_10slot.gen.xml",
        "label": "Extra 10-Slot Tube Rack",
        "default_z_m": 0.854,
        "footprint_radius_m": 0.115,
    },
}

_CAM_FRONT_POS = (1.20, 0.0, 1.45)
_CAM_LEFT_POS = (0.0, -1.20, 1.45)


def assert_split_seed_valid(split: str, env_seed: int) -> None:
    """Enforce strict OOD separation between training/validation and held-out layouts."""
    if split not in VALID_SPLITS:
        raise SchemaValidationError(f"Unsupported scene split '{split}', expected one of {VALID_SPLITS}")
    if env_seed < 0:
        raise SchemaValidationError(f"env_seed must be >= 0, got {env_seed}")
    if split in ("train", "val"):
        if env_seed in HELD_OUT_MULTILAYOUT_SEEDS:
            raise SchemaValidationError(
                f"OOD leakage guard: held-out seed {env_seed} cannot appear in split='{split}'"
            )
        if env_seed >= OOD_TEST_MIN_SEED:
            raise SchemaValidationError(
                f"OOD leakage guard: test seed {env_seed} >= {OOD_TEST_MIN_SEED} cannot appear in split='{split}'"
            )
    if split == "train" and not (TRAIN_SEED_RANGE[0] <= env_seed <= TRAIN_SEED_RANGE[1]):
        raise SchemaValidationError(
            f"Train seed {env_seed} outside allowed range {TRAIN_SEED_RANGE}"
        )
    if split == "val" and not (VAL_SEED_RANGE[0] <= env_seed <= VAL_SEED_RANGE[1]):
        raise SchemaValidationError(
            f"Validation seed {env_seed} outside allowed range {VAL_SEED_RANGE}"
        )


def _vec3_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec3_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec3_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(max(1e-18, _vec3_dot(a, a)))


def _vec3_unit(a: tuple[float, float, float]) -> tuple[float, float, float]:
    n = _vec3_norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def build_camera_basis(
    pos_m: tuple[float, float, float],
    lookat_m: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Return right (+X), cam_up (+Y), forward (-Z) orthonormal camera axes in world coordinates."""
    forward = _vec3_unit(_vec3_sub(lookat_m, pos_m))
    up_ref = (0.0, 0.0, 1.0) if abs(forward[2]) < 0.98 else (0.0, 1.0, 0.0)
    right = _vec3_unit(_vec3_cross(forward, up_ref))
    cam_up = _vec3_unit(_vec3_cross(right, forward))
    return right, cam_up, forward


def camera_basis_to_mujoco_quat(
    pos_m: tuple[float, float, float],
    lookat_m: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Convert camera pose into MuJoCo wxyz quaternion (where camera looks along -Z and +Y is up)."""
    right, cam_up, forward = build_camera_basis(pos_m, lookat_m)
    local_z = (-forward[0], -forward[1], -forward[2])
    m00, m01, m02 = right[0], cam_up[0], local_z[0]
    m10, m11, m12 = right[1], cam_up[1], local_z[1]
    m20, m21, m22 = right[2], cam_up[2], local_z[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


@dataclass
class TubeGeometrySpec:
    radius_m: float = 0.014
    height_m: float = 0.11965
    mass_scale: float = 6.0
    friction: float = 0.14
    body_rgba: tuple[float, float, float, float] = (0.86, 0.91, 0.96, 0.78)
    cap_rgba: tuple[float, float, float, float] = (0.12, 0.35, 0.76, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "radius_m": round(float(self.radius_m), 5),
            "height_m": round(float(self.height_m), 5),
            "mass_scale": round(float(self.mass_scale), 4),
            "friction": round(float(self.friction), 4),
            "body_rgba": [round(float(v), 4) for v in self.body_rgba],
            "cap_rgba": [round(float(v), 4) for v in self.cap_rgba],
        }


@dataclass
class BarrierSpec:
    enabled: bool = True
    x_m: float = 0.318
    y_m: float = 0.0
    height_m: float = 0.164
    half_x_m: float = 0.18
    half_y_m: float = 0.012
    include_cryo_collar: bool = True
    include_target_collar: bool = True
    rgba: tuple[float, float, float, float] = (0.22, 0.32, 0.44, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "x_m": round(float(self.x_m), 4),
            "y_m": round(float(self.y_m), 4),
            "height_m": round(float(self.height_m), 4),
            "half_x_m": round(float(self.half_x_m), 4),
            "half_y_m": round(float(self.half_y_m), 4),
            "include_cryo_collar": bool(self.include_cryo_collar),
            "include_target_collar": bool(self.include_target_collar),
            "rgba": [round(float(v), 4) for v in self.rgba],
        }


@dataclass
class VirtualCameraSpec:
    name: str = "webar_studio_cam"
    pos_m: tuple[float, float, float] = _CAM_FRONT_POS
    lookat_m: tuple[float, float, float] = (0.318, 0.0, 0.90)
    fovy_deg: float = 45.0
    width_px: int = 256
    height_px: int = 256

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "pos_m": [round(float(v), 5) for v in self.pos_m],
            "lookat_m": [round(float(v), 5) for v in self.lookat_m],
            "fovy_deg": round(float(self.fovy_deg), 3),
            "width_px": int(self.width_px),
            "height_px": int(self.height_px),
        }


@dataclass
class GroundingSpec:
    drift_offset_mm: float = 0.0
    pnp_reproj_err_px: float = 1.8
    is_low_residual_fn: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "drift_offset_mm": round(float(self.drift_offset_mm), 3),
            "pnp_reproj_err_px": round(float(self.pnp_reproj_err_px), 3),
            "is_low_residual_fn": bool(self.is_low_residual_fn),
        }


@dataclass
class LabPropSpec:
    """Real AutoBio CAD laboratory instrument or consumable prop attached to benchtop."""

    prop_type: str
    pos_m: tuple[float, float, float]
    yaw_deg: float = 0.0
    collidable: bool = True

    def validate(self) -> None:
        if self.prop_type not in AUTOBIO_LAB_PROP_CATALOG:
            raise SchemaValidationError(
                f"Unsupported lab prop_type '{self.prop_type}', expected one of {tuple(AUTOBIO_LAB_PROP_CATALOG)}"
            )
        if len(self.pos_m) != 3 or not all(math.isfinite(float(v)) for v in self.pos_m):
            raise SchemaValidationError(f"lab_props.pos_m must have 3 finite coordinates, got {self.pos_m}")
        if not math.isfinite(float(self.yaw_deg)):
            raise SchemaValidationError(f"lab_props.yaw_deg must be finite, got {self.yaw_deg}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "prop_type": str(self.prop_type),
            "pos_m": [round(float(v), 5) for v in self.pos_m],
            "yaw_deg": round(float(self.yaw_deg), 2),
            "collidable": bool(self.collidable),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LabPropSpec":
        pos = raw["pos_m"]
        obj = cls(
            prop_type=str(raw["prop_type"]),
            pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            yaw_deg=float(raw.get("yaw_deg", 0.0)),
            collidable=bool(raw.get("collidable", True)),
        )
        obj.validate()
        return obj


@dataclass
class VirtualSceneSpec:
    scene_id: str
    split: str = "studio_manual"
    env_seed: int = 0
    variant: str = "cluttered_wet"
    table_z_m: float = 0.830
    source_pos_m: tuple[float, float, float] = (0.318, -0.128, 0.830)
    target_pos_m: tuple[float, float, float] = (0.318, 0.128, 0.830)
    tube: TubeGeometrySpec = field(default_factory=TubeGeometrySpec)
    barrier: BarrierSpec = field(default_factory=BarrierSpec)
    camera: VirtualCameraSpec = field(default_factory=VirtualCameraSpec)
    grounding: GroundingSpec = field(default_factory=GroundingSpec)
    lab_props: list[LabPropSpec] = field(default_factory=list)
    notes: str = ""

    def validate(self, check_split_guard: bool = True) -> None:
        if not self.scene_id:
            raise SchemaValidationError("scene_id must be non-empty")
        if self.variant not in VALID_VARIANTS:
            raise SchemaValidationError(f"Unsupported variant '{self.variant}'")
        if check_split_guard:
            assert_split_seed_valid(self.split, int(self.env_seed))
        if not (0.5 <= self.table_z_m <= 1.2):
            raise SchemaValidationError(f"table_z_m out of range: {self.table_z_m}")
        if not (0.008 <= self.tube.radius_m <= 0.030):
            raise SchemaValidationError(f"tube.radius_m out of range: {self.tube.radius_m}")
        if not (0.08 <= self.tube.friction <= 1.2):
            raise SchemaValidationError(f"tube.friction out of range: {self.tube.friction}")
        if not (0.0 <= self.barrier.height_m <= 0.25):
            raise SchemaValidationError(f"barrier.height_m out of range: {self.barrier.height_m}")
        if not (20.0 <= self.camera.fovy_deg <= 90.0):
            raise SchemaValidationError(f"camera.fovy_deg out of range: {self.camera.fovy_deg}")
        if self.camera.width_px < 64 or self.camera.height_px < 64:
            raise SchemaValidationError("camera width/height must be >= 64")
        for prop in self.lab_props:
            prop.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": str(self.scene_id),
            "split": str(self.split),
            "env_seed": int(self.env_seed),
            "variant": str(self.variant),
            "table_z_m": round(float(self.table_z_m), 5),
            "source_pos_m": [round(float(v), 5) for v in self.source_pos_m],
            "target_pos_m": [round(float(v), 5) for v in self.target_pos_m],
            "tube": self.tube.to_dict(),
            "barrier": self.barrier.to_dict(),
            "camera": self.camera.to_dict(),
            "grounding": self.grounding.to_dict(),
            "lab_props": [p.to_dict() for p in self.lab_props],
            "notes": str(self.notes),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, check_split_guard: bool = True) -> "VirtualSceneSpec":
        tube_raw = raw.get("tube") or {}
        bar_raw = raw.get("barrier") or {}
        cam_raw = raw.get("camera") or {}
        gnd_raw = raw.get("grounding") or {}
        obj = cls(
            scene_id=str(raw["scene_id"]),
            split=str(raw.get("split", "studio_manual")),
            env_seed=int(raw.get("env_seed", 0)),
            variant=str(raw.get("variant", "cluttered_wet")),
            table_z_m=float(raw.get("table_z_m", 0.830)),
            source_pos_m=tuple(float(v) for v in raw.get("source_pos_m", (0.318, -0.128, 0.830))),  # type: ignore[arg-type]
            target_pos_m=tuple(float(v) for v in raw.get("target_pos_m", (0.318, 0.128, 0.830))),  # type: ignore[arg-type]
            tube=TubeGeometrySpec(
                radius_m=float(tube_raw.get("radius_m", 0.014)),
                height_m=float(tube_raw.get("height_m", 0.11965)),
                mass_scale=float(tube_raw.get("mass_scale", 6.0)),
                friction=float(tube_raw.get("friction", 0.14)),
                body_rgba=tuple(float(v) for v in tube_raw.get("body_rgba", (0.86, 0.91, 0.96, 0.78))),  # type: ignore[arg-type]
                cap_rgba=tuple(float(v) for v in tube_raw.get("cap_rgba", (0.12, 0.35, 0.76, 1.0))),  # type: ignore[arg-type]
            ),
            barrier=BarrierSpec(
                enabled=bool(bar_raw.get("enabled", True)),
                x_m=float(bar_raw.get("x_m", 0.318)),
                y_m=float(bar_raw.get("y_m", 0.0)),
                height_m=float(bar_raw.get("height_m", 0.164)),
                half_x_m=float(bar_raw.get("half_x_m", 0.18)),
                half_y_m=float(bar_raw.get("half_y_m", 0.012)),
                include_cryo_collar=bool(bar_raw.get("include_cryo_collar", True)),
                include_target_collar=bool(bar_raw.get("include_target_collar", True)),
                rgba=tuple(float(v) for v in bar_raw.get("rgba", (0.22, 0.32, 0.44, 1.0))),  # type: ignore[arg-type]
            ),
            camera=VirtualCameraSpec(
                name=str(cam_raw.get("name", "webar_studio_cam")),
                pos_m=tuple(float(v) for v in cam_raw.get("pos_m", _CAM_FRONT_POS)),  # type: ignore[arg-type]
                lookat_m=tuple(float(v) for v in cam_raw.get("lookat_m", (0.318, 0.0, 0.90))),  # type: ignore[arg-type]
                fovy_deg=float(cam_raw.get("fovy_deg", 45.0)),
                width_px=int(cam_raw.get("width_px", 256)),
                height_px=int(cam_raw.get("height_px", 256)),
            ),
            grounding=GroundingSpec(
                drift_offset_mm=float(gnd_raw.get("drift_offset_mm", 0.0)),
                pnp_reproj_err_px=float(gnd_raw.get("pnp_reproj_err_px", 1.8)),
                is_low_residual_fn=bool(gnd_raw.get("is_low_residual_fn", False)),
            ),
            lab_props=[LabPropSpec.from_dict(p) for p in (raw.get("lab_props") or [])],
            notes=str(raw.get("notes", "")),
        )
        obj.validate(check_split_guard=check_split_guard)
        return obj

    def feature_vector(self) -> list[float]:
        """Encode 3D scene geometry and physical context into a fixed 20D normalized vector."""
        sx, sy, sz = self.source_pos_m
        tx, ty, tz = self.target_pos_m
        dx = tx - sx
        dy = ty - sy
        dist = math.hypot(dx, dy)
        bar_h = self.barrier.height_m if self.barrier.enabled else 0.0
        # Barrier alignment relative to segment from source to target
        seg_mid_y = 0.5 * (sy + ty)
        y_clear = abs(self.barrier.y_m - seg_mid_y)
        x_cover = max(0.0, self.barrier.half_x_m - abs(0.5 * (sx + tx) - self.barrier.x_m))
        cx, cy, cz = self.camera.pos_m
        cdist = _vec3_norm((cx - sx, cy - sy, cz - sz))
        elev = math.degrees(math.asin(max(-1.0, min(1.0, (cz - sz) / max(1e-6, cdist)))))
        return [
            round(sx, 5),
            round(sy, 5),
            round(tx, 5),
            round(ty, 5),
            round(dx, 5),
            round(dy, 5),
            round(dist, 5),
            round(bar_h / 0.20, 5),
            round(self.barrier.x_m, 5),
            round(self.barrier.y_m, 5),
            round(y_clear, 5),
            round(x_cover / 0.20, 5),
            1.0 if self.barrier.enabled else 0.0,
            1.0 if self.barrier.include_cryo_collar else 0.0,
            1.0 if self.barrier.include_target_collar else 0.0,
            round(self.tube.mass_scale / 6.0, 5),
            round(self.tube.friction, 5),
            1.0 if self.variant == "cluttered_wet" else 0.0,
            round(elev / 60.0, 5),
            round(self.camera.fovy_deg / 60.0, 5),
        ]


def estimate_slot_positions_from_seed(env_seed: int, table_z_m: float = 0.830) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Fast pure-Python deterministic proxy for nominal slot layout when MuJoCo probe is absent."""
    if env_seed == 0:
        return (0.318, -0.128, table_z_m), (0.318, 0.128, table_z_m)
    rng = random.Random(int(env_seed) * 97 + 13)
    sx = 0.30 + rng.uniform(-0.10, 0.10)
    sy = -0.30 + rng.uniform(0.05, 0.22)
    tx = 0.30 + rng.uniform(-0.12, 0.12)
    ty = 0.10 + rng.uniform(0.02, 0.22)
    return (round(sx, 5), round(sy, 5), table_z_m), (round(tx, 5), round(ty, 5), table_z_m)


def default_studio_presets() -> dict[str, VirtualSceneSpec]:
    """Return built-in Stage I/II canonical 3D scenes synchronized with AutoBio MuJoCo."""
    presets = {
        "nominal_s0": VirtualSceneSpec(
            scene_id="preset_nominal_s0",
            split="studio_manual",
            env_seed=0,
            variant="nominal",
            source_pos_m=(0.318, -0.128, 0.830),
            target_pos_m=(0.318, 0.128, 0.830),
            tube=TubeGeometrySpec(mass_scale=1.0, friction=0.80),
            barrier=BarrierSpec(enabled=False, height_m=0.0, include_cryo_collar=False, include_target_collar=False),
            camera=VirtualCameraSpec(pos_m=_CAM_FRONT_POS, lookat_m=(0.318, 0.0, 0.89), fovy_deg=45.0),
            notes="Canonical Stage I nominal insert cell (seed=0)",
        ),
        "cluttered_wet_s0": VirtualSceneSpec(
            scene_id="preset_cluttered_wet_s0",
            split="studio_manual",
            env_seed=0,
            variant="cluttered_wet",
            source_pos_m=(0.318, -0.128, 0.830),
            target_pos_m=(0.318, 0.128, 0.830),
            tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
            barrier=BarrierSpec(enabled=True, x_m=0.318, y_m=0.0, height_m=0.164, include_cryo_collar=True, include_target_collar=True),
            camera=VirtualCameraSpec(pos_m=_CAM_FRONT_POS, lookat_m=(0.318, 0.0, 0.91), fovy_deg=45.0),
            notes="Canonical Stage I cluttered_wet stress test (164mm barrier, mu=0.14, 6x mass)",
        ),
        "multilayout_slot1": VirtualSceneSpec(
            scene_id="preset_multilayout_slot1",
            split="ood_test",
            env_seed=1,
            variant="cluttered_wet",
            source_pos_m=(0.244, -0.256, 0.830),
            target_pos_m=(0.362, 0.214, 0.830),
            tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
            barrier=BarrierSpec(enabled=True, x_m=0.300, y_m=0.0, height_m=0.164, include_cryo_collar=True, include_target_collar=False),
            camera=VirtualCameraSpec(pos_m=(1.15, -0.25, 1.42), lookat_m=(0.30, 0.0, 0.90), fovy_deg=45.0),
            notes="Held-out multilayout6 failure slot (env_seed=1)",
        ),
        "multilayout_slot11": VirtualSceneSpec(
            scene_id="preset_multilayout_slot11",
            split="ood_test",
            env_seed=11,
            variant="cluttered_wet",
            source_pos_m=(0.244, -0.232, 0.830),
            target_pos_m=(0.356, 0.256, 0.830),
            tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
            barrier=BarrierSpec(enabled=True, x_m=0.300, y_m=0.0, height_m=0.164, include_cryo_collar=True, include_target_collar=False),
            camera=VirtualCameraSpec(pos_m=(1.15, 0.22, 1.42), lookat_m=(0.30, 0.0, 0.90), fovy_deg=45.0),
            notes="Held-out multilayout6 slot 11 solved by Diagnostic v2 (env_seed=11)",
        ),
        "bio_lab_cluttered_s0": VirtualSceneSpec(
            scene_id="preset_bio_lab_cluttered_s0",
            split="studio_manual",
            env_seed=0,
            variant="cluttered_wet",
            source_pos_m=(0.318, -0.128, 0.830),
            target_pos_m=(0.318, 0.128, 0.830),
            tube=TubeGeometrySpec(mass_scale=6.0, friction=0.14),
            barrier=BarrierSpec(enabled=True, x_m=0.318, y_m=0.0, height_m=0.164, include_cryo_collar=True, include_target_collar=True),
            camera=VirtualCameraSpec(pos_m=_CAM_FRONT_POS, lookat_m=(0.28, 0.0, 0.92), fovy_deg=45.0),
            lab_props=[
                LabPropSpec(prop_type="mini_centrifuge", pos_m=(0.10, -0.46, 0.824), yaw_deg=15.0, collidable=True),
                LabPropSpec(prop_type="thermal_cycler", pos_m=(-0.02, 0.48, 0.824), yaw_deg=-90.0, collidable=True),
                LabPropSpec(prop_type="tip_box", pos_m=(0.26, -0.44, 0.844), yaw_deg=0.0, collidable=True),
                LabPropSpec(prop_type="pcr_plate", pos_m=(0.24, 0.44, 0.834), yaw_deg=90.0, collidable=True),
                LabPropSpec(prop_type="pipette_rack", pos_m=(-0.22, -0.46, 0.824), yaw_deg=25.0, collidable=True),
            ],
            notes="AutoBio real CAD cluttered digital bio-lab bench (instruments + consumables around transfer cell)",
        ),
    }
    return presets


def sample_virtual_scene_spec(
    split: str,
    rng: random.Random,
    scene_idx: int,
    *,
    env_seed: int | None = None,
    width_px: int = 256,
    height_px: int = 256,
) -> VirtualSceneSpec:
    """Sample a randomized 3D workspace spec with strict train/val/OOD seed separation."""
    if split == "train":
        seed_val = rng.randint(*TRAIN_SEED_RANGE) if env_seed is None else int(env_seed)
    elif split == "val":
        seed_val = rng.randint(*VAL_SEED_RANGE) if env_seed is None else int(env_seed)
    elif split == "ood_test":
        seed_val = rng.randint(OOD_TEST_MIN_SEED, OOD_TEST_MIN_SEED + 49) if env_seed is None else int(env_seed)
    else:
        seed_val = 0 if env_seed is None else int(env_seed)
    assert_split_seed_valid(split, seed_val)

    variant = "cluttered_wet" if rng.random() < 0.78 else "nominal"
    src_pos, dst_pos = estimate_slot_positions_from_seed(seed_val)
    bar_enabled = (variant == "cluttered_wet") or (rng.random() < 0.5)
    bar_h = rng.uniform(0.06, 0.185) if bar_enabled else 0.0
    bar_x = 0.5 * (src_pos[0] + dst_pos[0]) + rng.uniform(-0.04, 0.04)
    bar_y = 0.5 * (src_pos[1] + dst_pos[1]) + rng.uniform(-0.04, 0.04)
    cryo = variant == "cluttered_wet" and rng.random() < 0.85
    target_collar = variant == "cluttered_wet" and rng.random() < 0.65

    if variant == "cluttered_wet":
        mass_scale = rng.choice([2.0, 4.0, 6.0, 6.0])
        friction = rng.uniform(0.12, 0.35)
    else:
        mass_scale = rng.choice([1.0, 1.5, 2.5])
        friction = rng.uniform(0.45, 0.85)

    # Randomize oblique WebAR camera pose around source/workspace
    azim_deg = rng.uniform(-115.0, 35.0)
    elev_deg = rng.uniform(22.0, 46.0)
    cam_dist = rng.uniform(0.88, 1.42)
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    look_x = src_pos[0] + rng.uniform(-0.04, 0.04)
    look_y = src_pos[1] + rng.uniform(-0.04, 0.06)
    look_z = src_pos[2] + rng.uniform(0.05, 0.09)
    cam_x = look_x + cam_dist * math.cos(el) * math.cos(az)
    cam_y = look_y + cam_dist * math.cos(el) * math.sin(az)
    cam_z = look_z + cam_dist * math.sin(el)
    fovy = rng.uniform(39.0, 52.0)

    # Sample grounding error regime including low-PnP false-negative drift
    is_drifted = rng.random() < 0.45
    if is_drifted:
        sign = 1.0 if rng.random() < 0.5 else -1.0
        drift_mm = sign * rng.uniform(4.5, 16.0)
        is_fn = rng.random() < 0.25
        pnp_px = rng.uniform(0.7, 2.2) if is_fn else rng.uniform(4.0, 14.0)
    else:
        drift_mm = rng.gauss(0.0, 0.9)
        is_fp = rng.random() < 0.15
        is_fn = False
        pnp_px = rng.uniform(3.8, 9.0) if is_fp else rng.uniform(0.6, 2.4)

    bar_colors = [
        (0.22, 0.32, 0.44, 1.0),
        (0.28, 0.36, 0.40, 1.0),
        (0.35, 0.32, 0.28, 1.0),
        (0.20, 0.38, 0.48, 1.0),
    ]
    tube_colors = [
        (0.86, 0.91, 0.96, 0.78),
        (0.90, 0.94, 0.97, 0.82),
        (0.82, 0.88, 0.93, 0.75),
    ]
    cap_colors = [
        (0.12, 0.35, 0.76, 1.0),
        (0.10, 0.46, 0.68, 1.0),
        (0.74, 0.28, 0.18, 1.0),
    ]

    prop_pool = tuple(AUTOBIO_LAB_PROP_CATALOG.keys())
    compact_pool = ("tip_box", "pcr_plate", "mini_centrifuge", "pipette_rack")
    sampled_props: list[LabPropSpec] = []
    placed_footprints: list[tuple[float, float, float]] = []
    bar_half_x = rng.uniform(0.14, 0.20)

    def _prop_is_clear(px: float, py: float, r_p: float) -> bool:
        if abs(px) + r_p > 0.39 or abs(py) + r_p > 0.63:
            return False
        if math.hypot(px - 0.30, py + 0.20) < r_p + 0.14 or math.hypot(px - src_pos[0], py - src_pos[1]) < r_p + 0.14:
            return False
        if math.hypot(px - 0.30, py - 0.20) < r_p + 0.14 or math.hypot(px - dst_pos[0], py - dst_pos[1]) < r_p + 0.14:
            return False
        if math.hypot(px + 0.10, py) < r_p + 0.18:
            return False
        if bar_enabled and abs(px - bar_x) <= bar_half_x + 0.04 + r_p and abs(py - bar_y) < r_p + 0.03:
            return False
        return all(math.hypot(px - qx, py - qy) >= r_p + r_q + 0.03 for qx, qy, r_q in placed_footprints)

    n_props = rng.randint(1, 3)
    for p_idx in range(n_props):
        side = -1.0 if p_idx % 2 == 0 else 1.0
        for candidate_pool in ((rng.choice(prop_pool),), compact_pool):
            chosen: LabPropSpec | None = None
            ptype = rng.choice(candidate_pool)
            r_p = float(AUTOBIO_LAB_PROP_CATALOG[ptype]["footprint_radius_m"])
            pz = float(AUTOBIO_LAB_PROP_CATALOG[ptype]["default_z_m"])
            for _ in range(24):
                px = rng.uniform(-0.30, 0.30)
                py = side * rng.uniform(0.36, 0.56)
                if _prop_is_clear(px, py, r_p):
                    chosen = LabPropSpec(
                        prop_type=ptype,
                        pos_m=(round(px, 4), round(py, 4), pz),
                        yaw_deg=round(rng.uniform(-180.0, 180.0), 1),
                        collidable=True,
                    )
                    placed_footprints.append((px, py, r_p))
                    break
            if chosen is not None:
                sampled_props.append(chosen)
                break

    spec = VirtualSceneSpec(
        scene_id=f"{split}_{scene_idx:05d}_s{seed_val}",
        split=split,
        env_seed=seed_val,
        variant=variant,
        table_z_m=0.830,
        source_pos_m=src_pos,
        target_pos_m=dst_pos,
        tube=TubeGeometrySpec(
            radius_m=0.014,
            height_m=0.11965,
            mass_scale=mass_scale,
            friction=friction,
            body_rgba=rng.choice(tube_colors),
            cap_rgba=rng.choice(cap_colors),
        ),
        barrier=BarrierSpec(
            enabled=bar_enabled,
            x_m=bar_x,
            y_m=bar_y,
            height_m=bar_h,
            half_x_m=bar_half_x,
            half_y_m=0.012,
            include_cryo_collar=cryo,
            include_target_collar=target_collar,
            rgba=rng.choice(bar_colors),
        ),
        camera=VirtualCameraSpec(
            name="webar_studio_cam",
            pos_m=(cam_x, cam_y, cam_z),
            lookat_m=(look_x, look_y, look_z),
            fovy_deg=fovy,
            width_px=width_px,
            height_px=height_px,
        ),
        grounding=GroundingSpec(
            drift_offset_mm=drift_mm,
            pnp_reproj_err_px=pnp_px,
            is_low_residual_fn=is_fn,
        ),
        lab_props=sampled_props,
    )
    spec.validate(check_split_guard=True)
    return spec


def project_world_to_pixel(
    world_pt: tuple[float, float, float],
    camera: VirtualCameraSpec,
) -> tuple[float, float, float] | None:
    """Project a 3D world point onto pixel coordinates (u, v, depth_m) via exact pinhole intrinsics."""
    right, cam_up, forward = build_camera_basis(camera.pos_m, camera.lookat_m)
    d = _vec3_sub(world_pt, camera.pos_m)
    z_fwd = _vec3_dot(d, forward)
    if z_fwd <= 1e-4:
        return None
    x_c = _vec3_dot(d, right)
    y_c = _vec3_dot(d, cam_up)
    fy = (0.5 * camera.height_px) / math.tan(0.5 * math.radians(camera.fovy_deg))
    fx = fy
    u = 0.5 * camera.width_px + fx * (x_c / z_fwd)
    v = 0.5 * camera.height_px - fy * (y_c / z_fwd)
    return (u, v, z_fwd)


def pixel_to_world_ray(
    u_px: float,
    v_px: float,
    camera: VirtualCameraSpec,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return (origin_m, unit_dir) in world frame for pixel (u_px, v_px)."""
    right, cam_up, forward = build_camera_basis(camera.pos_m, camera.lookat_m)
    fy = (0.5 * camera.height_px) / math.tan(0.5 * math.radians(camera.fovy_deg))
    fx = fy
    nx = (u_px - 0.5 * camera.width_px) / fx
    ny = (0.5 * camera.height_px - v_px) / fy
    raw = (
        forward[0] + nx * right[0] + ny * cam_up[0],
        forward[1] + nx * right[1] + ny * cam_up[1],
        forward[2] + nx * right[2] + ny * cam_up[2],
    )
    return camera.pos_m, _vec3_unit(raw)


def intersect_ray_with_tube_cylinder(
    ray_origin: tuple[float, float, float],
    ray_dir: tuple[float, float, float],
    tube_base_m: tuple[float, float, float],
    radius_m: float,
    tube_height_m: float,
) -> tuple[float, float, float] | None:
    """Intersect 3D view ray with the front surface of a vertical cylinder of given base and radius."""
    ox = ray_origin[0] - tube_base_m[0]
    oy = ray_origin[1] - tube_base_m[1]
    dx, dy, dz = ray_dir
    a = dx * dx + dy * dy
    if a <= 1e-12:
        return None
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - radius_m * radius_m
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sqrt_d = math.sqrt(disc)
    t_near = (-b - sqrt_d) / (2.0 * a)
    t_far = (-b + sqrt_d) / (2.0 * a)
    for t in (t_near, t_far):
        if t <= 1e-4:
            continue
        hit_z = ray_origin[2] + t * dz
        if tube_base_m[2] - 0.005 <= hit_z <= tube_base_m[2] + tube_height_m + 0.010:
            return (
                ray_origin[0] + t * dx,
                ray_origin[1] + t * dy,
                hit_z,
            )
    return None


def intersect_ray_with_vertical_plane(
    ray_origin: tuple[float, float, float],
    ray_dir: tuple[float, float, float],
    axis_center_m: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    """Intersect 3D view ray with the vertical plane passing through the tube axis facing the camera."""
    to_cam_xy = (ray_origin[0] - axis_center_m[0], ray_origin[1] - axis_center_m[1])
    norm = math.hypot(to_cam_xy[0], to_cam_xy[1])
    if norm <= 1e-9:
        return None
    nx, ny = to_cam_xy[0] / norm, to_cam_xy[1] / norm
    denom = ray_dir[0] * nx + ray_dir[1] * ny
    if abs(denom) <= 1e-9:
        return None
    t = ((axis_center_m[0] - ray_origin[0]) * nx + (axis_center_m[1] - ray_origin[1]) * ny) / denom
    if t <= 1e-4:
        return None
    return (
        ray_origin[0] + t * ray_dir[0],
        ray_origin[1] + t * ray_dir[1],
        ray_origin[2] + t * ray_dir[2],
    )


def compute_click_grounding_sample(
    spec: VirtualSceneSpec,
    target_h_true_mm: float,
    *,
    azimuth_surface_offset_rad: float = 0.0,
) -> dict[str, Any] | None:
    """Compute exact 2D pixel click, planar parallax vs cylinder height, and drift discrepancy."""
    sx, sy, sz = spec.source_pos_m
    r_m = spec.tube.radius_m
    to_cam = (spec.camera.pos_m[0] - sx, spec.camera.pos_m[1] - sy)
    base_ang = math.atan2(to_cam[1], to_cam[0]) + azimuth_surface_offset_rad
    surf_pt = (
        sx + r_m * math.cos(base_ang),
        sy + r_m * math.sin(base_ang),
        sz + target_h_true_mm / 1000.0,
    )
    proj = project_world_to_pixel(surf_pt, spec.camera)
    if proj is None:
        return None
    u_px, v_px, _ = proj
    if not (4.0 <= u_px <= spec.camera.width_px - 4.0 and 4.0 <= v_px <= spec.camera.height_px - 4.0):
        return None

    # Reconstruct via cylinder intersection vs planar raycast
    orig, ray_dir = pixel_to_world_ray(u_px, v_px, spec.camera)
    hit_cyl = intersect_ray_with_tube_cylinder(orig, ray_dir, spec.source_pos_m, r_m, spec.tube.height_m)
    hit_plane = intersect_ray_with_vertical_plane(orig, ray_dir, spec.source_pos_m)
    if hit_cyl is None or hit_plane is None:
        return None

    h_cyl_mm = (hit_cyl[2] - sz) * 1000.0
    h_planar_mm = (hit_plane[2] - sz) * 1000.0
    # Simulated system estimate includes calibration drift relative to true physical height
    drift = spec.grounding.drift_offset_mm
    h_sys_mm = h_cyl_mm + drift

    base_proj = project_world_to_pixel(spec.source_pos_m, spec.camera)
    top_proj = project_world_to_pixel((sx, sy, sz + spec.tube.height_m), spec.camera)
    slot_proj = project_world_to_pixel(spec.target_pos_m, spec.camera)
    if base_proj is None or top_proj is None or slot_proj is None:
        return None

    cdist = _vec3_norm(_vec3_sub(spec.camera.pos_m, spec.source_pos_m))
    elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, (spec.camera.pos_m[2] - sz) / max(1e-6, cdist)))))

    return {
        "u_px": round(u_px, 2),
        "v_px": round(v_px, 2),
        "u_norm": round(u_px / spec.camera.width_px, 5),
        "v_norm": round(v_px / spec.camera.height_px, 5),
        "tube_base_px": [round(base_proj[0], 2), round(base_proj[1], 2)],
        "tube_top_px": [round(top_proj[0], 2), round(top_proj[1], 2)],
        "target_slot_px": [round(slot_proj[0], 2), round(slot_proj[1], 2)],
        "h_true_mm": round(target_h_true_mm, 3),
        "h_cylinder_mm": round(h_cyl_mm, 3),
        "h_planar_mm": round(h_planar_mm, 3),
        "h_sys_mm": round(h_sys_mm, 3),
        "delta_click_mm": round(h_sys_mm - target_h_true_mm, 3),
        "abs_delta_click_mm": round(abs(h_sys_mm - target_h_true_mm), 3),
        "parallax_bias_mm": round(h_planar_mm - h_cyl_mm, 3),
        "is_drifted": abs(drift) >= 2.5,
        "pnp_reproj_err_px": round(spec.grounding.pnp_reproj_err_px, 3),
        "is_low_residual_fn": bool(spec.grounding.is_low_residual_fn),
        "cam_elev_deg": round(elev_deg, 2),
        "cam_fovy_deg": round(spec.camera.fovy_deg, 2),
    }


def render_virtual_scene_rgb(
    evaluator: Any,
    spec: VirtualSceneSpec,
) -> Any:
    """Render synchronized RGB uint8 image (H, W, 3) from AutoBio MuJoCo model/data via EGL."""
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco  # type: ignore[import-not-found]

    expert = evaluator._expert
    model = expert.model
    data = expert.data
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, spec.camera.name)
    if cam_id < 0:
        raise RuntimeError(f"Camera '{spec.camera.name}' not found in MuJoCo model")

    # Apply camera pose/fovy dynamically onto model cam before rendering
    model.cam_pos[cam_id] = list(spec.camera.pos_m)
    model.cam_quat[cam_id] = list(camera_basis_to_mujoco_quat(spec.camera.pos_m, spec.camera.lookat_m))
    model.cam_fovy[cam_id] = float(spec.camera.fovy_deg)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=int(spec.camera.height_px), width=int(spec.camera.width_px))
    try:
        renderer.update_scene(data, camera=spec.camera.name)
        rgb = renderer.render().copy()
    finally:
        renderer.close()
    return rgb
