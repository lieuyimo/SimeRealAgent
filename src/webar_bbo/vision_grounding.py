"""Dual-Head 2D->3D Grasp Height & Spatial Drift Grounding Network.

Trained on synchronized 3D virtual workspace renders (RGB + Gaussian click heatmap + pinhole metadata)
to jointly predict:
  Head 1: Metric grasp height (mm) + calibrated heteroscedastic uncertainty sigma_h (mm)
  Head 2: Spatial registration drift probability & signed error |delta_click| (mm), including
          low-PnP-residual false negatives where rack displacement shifts the 3D tube position.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from webar_bbo.protocol import SchemaValidationError


@dataclass
class VisionGroundingSample:
    sample_id: str
    scene_id: str
    split: str
    image_relpath: str
    u_px: float
    v_px: float
    u_norm: float
    v_norm: float
    width_px: int
    height_px: int
    h_true_mm: float
    h_cylinder_mm: float
    h_planar_mm: float
    h_sys_mm: float
    delta_click_mm: float
    abs_delta_click_mm: float
    is_drifted: bool
    pnp_reproj_err_px: float
    is_low_residual_fn: bool
    cam_elev_deg: float
    cam_fovy_deg: float
    tube_base_px: list[float]
    tube_top_px: list[float]
    target_slot_px: list[float]

    def validate(self) -> None:
        if not self.sample_id or not self.scene_id:
            raise SchemaValidationError("VisionGroundingSample missing sample_id or scene_id")
        if not (0.0 <= self.u_norm <= 1.0 and 0.0 <= self.v_norm <= 1.0):
            raise SchemaValidationError(f"Normalized click out of range: {(self.u_norm, self.v_norm)}")
        if self.width_px < 64 or self.height_px < 64:
            raise SchemaValidationError("Image size must be >= 64x64")
        if self.pnp_reproj_err_px < 0.0 or self.abs_delta_click_mm < 0.0:
            raise SchemaValidationError("Residuals cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "scene_id": self.scene_id,
            "split": self.split,
            "image_relpath": self.image_relpath,
            "u_px": round(float(self.u_px), 2),
            "v_px": round(float(self.v_px), 2),
            "u_norm": round(float(self.u_norm), 5),
            "v_norm": round(float(self.v_norm), 5),
            "width_px": int(self.width_px),
            "height_px": int(self.height_px),
            "h_true_mm": round(float(self.h_true_mm), 3),
            "h_cylinder_mm": round(float(self.h_cylinder_mm), 3),
            "h_planar_mm": round(float(self.h_planar_mm), 3),
            "h_sys_mm": round(float(self.h_sys_mm), 3),
            "delta_click_mm": round(float(self.delta_click_mm), 3),
            "abs_delta_click_mm": round(float(self.abs_delta_click_mm), 3),
            "is_drifted": bool(self.is_drifted),
            "pnp_reproj_err_px": round(float(self.pnp_reproj_err_px), 3),
            "is_low_residual_fn": bool(self.is_low_residual_fn),
            "cam_elev_deg": round(float(self.cam_elev_deg), 2),
            "cam_fovy_deg": round(float(self.cam_fovy_deg), 2),
            "tube_base_px": [round(float(v), 2) for v in self.tube_base_px],
            "tube_top_px": [round(float(v), 2) for v in self.tube_top_px],
            "target_slot_px": [round(float(v), 2) for v in self.target_slot_px],
        }


def make_click_heatmap_grid(
    width_px: int,
    height_px: int,
    u_norm: float,
    v_norm: float,
    sigma_px: float = 8.0,
) -> list[list[float]]:
    """Pure-Python 2D Gaussian click heatmap in [0, 1] centered at (u_norm, v_norm)."""
    cx = float(u_norm) * float(width_px)
    cy = float(v_norm) * float(height_px)
    inv_2s2 = 1.0 / (2.0 * float(sigma_px) * float(sigma_px))
    grid: list[list[float]] = []
    for y in range(height_px):
        dy2 = (y - cy) * (y - cy)
        row = [math.exp(-((x - cx) * (x - cx) + dy2) * inv_2s2) for x in range(width_px)]
        grid.append(row)
    return grid


def metadata_vector_from_sample(row: dict[str, Any]) -> list[float]:
    """Normalize 6D geometric/PnP metadata inputs for DualHeadGroundingNet."""
    return [
        float(row["u_norm"]),
        float(row["v_norm"]),
        min(3.0, float(row["pnp_reproj_err_px"]) / 5.0),
        float(row["cam_elev_deg"]) / 60.0,
        float(row["cam_fovy_deg"]) / 60.0,
        min(2.0, float(row.get("h_sys_mm", 90.0)) / 150.0),
    ]


def build_torch_dual_head_grounding_net(meta_dim: int = 6) -> Any:
    """Construct lightweight 4-channel CNN + metadata fusion network (lazy torch)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    class DualHeadGroundingNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Input image tensor: (B, 4, H, W) = [R, G, B, click_heatmap] normalized to [0, 1]
            self.backbone = nn.Sequential(
                nn.Conv2d(4, 24, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(24),
                nn.SiLU(),
                nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(48),
                nn.SiLU(),
                nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(96),
                nn.SiLU(),
                nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.meta_mlp = nn.Sequential(
                nn.Linear(meta_dim, 32),
                nn.LayerNorm(32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
            )
            self.fusion = nn.Sequential(
                nn.Linear(128 + 32, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(p=0.10),
                nn.Linear(96, 64),
                nn.SiLU(),
            )
            # Head 1: h_grasp_mm (centered around 90mm) and log_sigma_h
            self.height_head = nn.Linear(64, 2)
            # Head 2: drift_logit and log1p(|delta_click_mm|)
            self.drift_head = nn.Linear(64, 2)

        def forward(self, img4: Any, meta: Any) -> dict[str, Any]:
            vis = self.backbone(img4).flatten(1)
            m = self.meta_mlp(meta)
            h = self.fusion(torch.cat([vis, m], dim=-1))
            h_out = self.height_head(h)
            d_out = self.drift_head(h)
            h_pred_mm = 90.0 + 60.0 * h_out[:, 0]
            log_sigma_h = torch.clamp(h_out[:, 1], min=-2.0, max=4.0)
            drift_logit = d_out[:, 0]
            abs_err_mm = torch.nn.functional.softplus(d_out[:, 1]) * 10.0
            return {
                "h_pred_mm": h_pred_mm,
                "log_sigma_h": log_sigma_h,
                "drift_logit": drift_logit,
                "abs_err_mm": abs_err_mm,
            }

    return DualHeadGroundingNet()


def _sigmoid_scalar(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _softplus_scalar(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def export_torch_vision_grounding_to_npz(net: Any, out_path: Path) -> Path:
    """Fold Conv2d+BatchNorm2d pairs and export DualHeadGroundingNet weights to compressed NumPy .npz."""
    import numpy as np  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    net_cpu = net.eval()
    arrays: dict[str, Any] = {}
    conv_idx = 0
    mods = list(net_cpu.backbone)
    with torch.no_grad():
        for i in range(len(mods) - 1):
            m_conv, m_bn = mods[i], mods[i + 1]
            if isinstance(m_conv, torch.nn.Conv2d) and isinstance(m_bn, torch.nn.BatchNorm2d):
                w = m_conv.weight.detach().cpu().numpy().astype(np.float32)
                b = (
                    m_conv.bias.detach().cpu().numpy().astype(np.float32)
                    if m_conv.bias is not None
                    else np.zeros((w.shape[0],), dtype=np.float32)
                )
                gamma = m_bn.weight.detach().cpu().numpy().astype(np.float32)
                beta = m_bn.bias.detach().cpu().numpy().astype(np.float32)
                mean = m_bn.running_mean.detach().cpu().numpy().astype(np.float32)
                var = m_bn.running_var.detach().cpu().numpy().astype(np.float32)
                scale = gamma / np.sqrt(var + float(m_bn.eps))
                arrays[f"conv{conv_idx}_w"] = (w * scale[:, None, None, None]).astype(np.float32)
                arrays[f"conv{conv_idx}_b"] = ((b - mean) * scale + beta).astype(np.float32)
                conv_idx += 1

        arrays["meta_l0_w"] = net_cpu.meta_mlp[0].weight.detach().cpu().numpy().T.astype(np.float32)
        arrays["meta_l0_b"] = net_cpu.meta_mlp[0].bias.detach().cpu().numpy().astype(np.float32)
        arrays["meta_ln_w"] = net_cpu.meta_mlp[1].weight.detach().cpu().numpy().astype(np.float32)
        arrays["meta_ln_b"] = net_cpu.meta_mlp[1].bias.detach().cpu().numpy().astype(np.float32)
        arrays["meta_l1_w"] = net_cpu.meta_mlp[3].weight.detach().cpu().numpy().T.astype(np.float32)
        arrays["meta_l1_b"] = net_cpu.meta_mlp[3].bias.detach().cpu().numpy().astype(np.float32)

        arrays["fus_l0_w"] = net_cpu.fusion[0].weight.detach().cpu().numpy().T.astype(np.float32)
        arrays["fus_l0_b"] = net_cpu.fusion[0].bias.detach().cpu().numpy().astype(np.float32)
        arrays["fus_ln_w"] = net_cpu.fusion[1].weight.detach().cpu().numpy().astype(np.float32)
        arrays["fus_ln_b"] = net_cpu.fusion[1].bias.detach().cpu().numpy().astype(np.float32)
        arrays["fus_l1_w"] = net_cpu.fusion[4].weight.detach().cpu().numpy().T.astype(np.float32)
        arrays["fus_l1_b"] = net_cpu.fusion[4].bias.detach().cpu().numpy().astype(np.float32)

        arrays["height_w"] = net_cpu.height_head.weight.detach().cpu().numpy().T.astype(np.float32)
        arrays["height_b"] = net_cpu.height_head.bias.detach().cpu().numpy().astype(np.float32)
        arrays["drift_w"] = net_cpu.drift_head.weight.detach().cpu().numpy().T.astype(np.float32)
        arrays["drift_b"] = net_cpu.drift_head.bias.detach().cpu().numpy().astype(np.float32)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


class PortableVisionGroundingModel:
    """Pure-NumPy portable inference wrapper for exported DualHeadGroundingNet checkpoints (.npz)."""

    def __init__(self, weights: dict[str, Any]) -> None:
        self.weights = {str(k): weights[k] for k in weights}

    @classmethod
    def from_npz_file(cls, path: Path) -> "PortableVisionGroundingModel":
        import numpy as np  # type: ignore[import-not-found]

        with np.load(Path(path), allow_pickle=False) as data:
            return cls({k: np.asarray(data[k], dtype=np.float32) for k in data.files})

    @staticmethod
    def _conv2d_stride2_pad1(x: Any, w: Any, b: Any, np_mod: Any) -> Any:
        x_pad = np_mod.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
        patches = np_mod.lib.stride_tricks.sliding_window_view(x_pad, (3, 3), axis=(1, 2))
        patches_s2 = patches[:, ::2, ::2, :, :]
        return np_mod.tensordot(w, patches_s2, axes=([1, 2, 3], [0, 3, 4])) + b[:, None, None]

    @staticmethod
    def _silu(x: Any, np_mod: Any) -> Any:
        xc = np_mod.clip(x, -30.0, 30.0)
        return x * (1.0 / (1.0 + np_mod.exp(-xc)))

    @staticmethod
    def _layernorm(x: Any, w: Any, b: Any, np_mod: Any, eps: float = 1e-5) -> Any:
        mu = float(x.mean())
        var = float(((x - mu) ** 2).mean())
        return ((x - mu) / math.sqrt(var + eps)) * w + b

    def predict(self, rgb_hwc_uint8: Any, sample_meta: dict[str, Any]) -> dict[str, float]:
        import numpy as np  # type: ignore[import-not-found]

        rgb = np.asarray(rgb_hwc_uint8, dtype=np.float32)
        if rgb.ndim == 3 and rgb.shape[2] == 3:
            rgb_chw = (rgb / 255.0).transpose(2, 0, 1)
        elif rgb.ndim == 3 and rgb.shape[0] == 3:
            rgb_chw = rgb / 255.0 if float(rgb.max()) > 1.5 else rgb
        else:
            raise ValueError(f"Expected RGB image (H,W,3) or (3,H,W), got shape {rgb.shape}")

        _, h_px, w_px = rgb_chw.shape
        yy, xx = np.ogrid[:h_px, :w_px]
        sigma = max(4.0, w_px * 0.03)
        cx = float(sample_meta["u_norm"]) * max(1, w_px - 1)
        cy = float(sample_meta["v_norm"]) * max(1, h_px - 1)
        hm = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma * sigma))).astype(np.float32)
        x = np.concatenate([rgb_chw, hm[None, :, :]], axis=0).astype(np.float32)

        wt = self.weights
        for idx in range(4):
            x = self._conv2d_stride2_pad1(x, wt[f"conv{idx}_w"], wt[f"conv{idx}_b"], np)
            x = self._silu(x, np)
        vis = x.mean(axis=(1, 2))

        meta = np.asarray(metadata_vector_from_sample(sample_meta), dtype=np.float32)
        m = self._layernorm(meta @ wt["meta_l0_w"] + wt["meta_l0_b"], wt["meta_ln_w"], wt["meta_ln_b"], np)
        m = self._silu(m, np)
        m = self._silu(m @ wt["meta_l1_w"] + wt["meta_l1_b"], np)

        f = np.concatenate([vis, m], axis=0)
        f = self._layernorm(f @ wt["fus_l0_w"] + wt["fus_l0_b"], wt["fus_ln_w"], wt["fus_ln_b"], np)
        f = self._silu(f, np)
        f = self._silu(f @ wt["fus_l1_w"] + wt["fus_l1_b"], np)

        h_out = f @ wt["height_w"] + wt["height_b"]
        d_out = f @ wt["drift_w"] + wt["drift_b"]
        h_pred_mm = 90.0 + 60.0 * float(h_out[0])
        log_sigma_h = max(-2.0, min(4.0, float(h_out[1])))
        sigma_h_mm = 20.0 * math.exp(log_sigma_h)
        drift_logit = float(d_out[0])
        abs_err_mm = _softplus_scalar(float(d_out[1])) * 10.0

        return {
            "h_pred_mm": round(h_pred_mm, 3),
            "sigma_h_mm": round(sigma_h_mm, 3),
            "p_drift": round(_sigmoid_scalar(drift_logit), 4),
            "abs_err_mm": round(abs_err_mm, 3),
        }


def predict_rendered_click(
    model: PortableVisionGroundingModel,
    evaluator: Any,
    spec: Any,
    hit_world_m: tuple[float, float, float],
    tube_base_m: tuple[float, float, float],
) -> dict[str, float]:
    """Project a world-space click into the RGB camera used by the grounding model."""
    from dataclasses import replace
    from webar_bbo.virtual_space import project_world_to_pixel, render_virtual_scene_rgb

    camera = replace(spec.camera, width_px=256, height_px=256)
    pixel = project_world_to_pixel(hit_world_m, camera)
    if pixel is None or not all(0 <= component < 256 for component in pixel):
        raise ValueError("Selected point is outside the virtual RGB camera")
    camera_distance = math.dist(camera.pos_m, tube_base_m)
    if camera_distance < 1e-6:
        raise ValueError("Virtual RGB camera coincides with the tube base")
    elevation = math.degrees(math.asin((camera.pos_m[2] - tube_base_m[2]) / camera_distance))
    rgb = render_virtual_scene_rgb(evaluator, replace(spec, camera=camera))
    return model.predict(rgb, {
        "u_norm": pixel[0] / 256,
        "v_norm": pixel[1] / 256,
        "pnp_reproj_err_px": spec.grounding.pnp_reproj_err_px,
        "cam_elev_deg": elevation,
        "cam_fovy_deg": camera.fovy_deg,
        "h_sys_mm": (hit_world_m[2] - tube_base_m[2]) * 1000 + spec.grounding.drift_offset_mm,
    })
