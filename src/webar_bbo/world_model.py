"""Structured Four-Stage Physics World Model, Portable Inference, and Physical Surprise Diagnostics.

The world model factorizes 7D skill evaluation into sequential stage transitions:
  z_0 = Enc(scene_3d),  (z_s, m_s, pass_s, c_s) = Transition_s(z_{s-1}, theta_s)
for s in [grasp, lift, transport, insert], using an ensemble of K=5 networks to quantify
epistemic uncertainty and compute counterfactual Surprise signals for drift vs. utility diagnosis.

Inference via PortableStageWorldModel uses pure Python/NumPy so it runs seamlessly in both
system Python environments (no PyTorch required) and full GPU training environments.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from webar_bbo.protocol import PARAM_NAMES, STAGE_ORDER, STAGE_PARAM_SUBSPACE, StageName
from webar_bbo.virtual_space import SCENE_FEATURE_DIM


STAGE_NAMES: tuple[str, ...] = tuple(st.value for st in STAGE_ORDER)
STAGE_PARAM_INDICES: dict[str, tuple[int, ...]] = {
    st.value: tuple(PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[st])
    for st in STAGE_ORDER
}
TELE_SUMMARY_DIM = 8
# [grip_N/150, lift_rise_mm/220, lift_slip_mm/20, bar_N/120, rack_N/120, tilt_deg/90, horiz_err_mm/50, z_dev_mm/20]


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def extract_stage_targets(
    eval_result: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert raw MuJoCo eval_result + 50 Hz telemetry into supervised per-stage targets and masks."""
    exec_list = set(eval_result.get("executed_stages") or [])
    margins_raw = eval_result.get("stage_margins") or {}
    stage_masks = [1.0 if st in exec_list else 0.0 for st in STAGE_NAMES]
    stage_margins = [float(margins_raw.get(st, 0.0)) for st in STAGE_NAMES]
    stage_pass = [1.0 if (st in exec_list and float(margins_raw.get(st, 0.0)) > 0.0) else 0.0 for st in STAGE_NAMES]

    scalars = (telemetry or {}).get("scalars") or {}
    peaks = (telemetry or {}).get("stage_peaks") or {}
    grasp_pk = peaks.get("grasp") or {}
    lift_pk = peaks.get("lift") or {}
    trans_pk = peaks.get("transport") or {}
    ins_pk = peaks.get("insert") or {}

    grip_n = max(float(grasp_pk.get("peak_gripper_normal_N", 0.0)), float(lift_pk.get("peak_gripper_normal_N", 0.0)))
    lift_rise_mm = float(scalars.get("lift_rise_mm", 0.0))
    lift_slip_mm = float(lift_pk.get("max_slip_mm", scalars.get("lift_in_hand_slip_mm", 0.0)))
    bar_n = max(
        float(lift_pk.get("peak_barrier_contact_N", 0.0)),
        float(trans_pk.get("peak_barrier_contact_N", 0.0)),
        float(ins_pk.get("peak_barrier_contact_N", 0.0)),
    )
    rack_n = max(
        float(grasp_pk.get("peak_rack_contact_N", 0.0)),
        float(trans_pk.get("peak_rack_contact_N", 0.0)),
        float(ins_pk.get("peak_rack_contact_N", 0.0)),
    )
    max_tilt_deg = max(
        float(grasp_pk.get("peak_tilt_deg", 0.0)),
        float(lift_pk.get("peak_tilt_deg", 0.0)),
        float(trans_pk.get("peak_tilt_deg", 0.0)),
        float(ins_pk.get("peak_tilt_deg", 0.0)),
    )
    horiz_err_mm = float(eval_result.get("pos_error_m", 0.0)) * 1000.0
    z_dev_mm = float(scalars.get("final_z_dev_mm", 0.0))

    tele_vec = [
        max(0.0, min(2.0, grip_n / 150.0)),
        max(-0.5, min(1.5, lift_rise_mm / 220.0)),
        max(0.0, min(3.0, lift_slip_mm / 20.0)),
        max(0.0, min(2.0, bar_n / 120.0)),
        max(0.0, min(2.0, rack_n / 120.0)),
        max(0.0, min(2.0, max_tilt_deg / 90.0)),
        max(0.0, min(4.0, horiz_err_mm / 50.0)),
        max(0.0, min(2.0, z_dev_mm / 20.0)),
    ]
    tele_masks = [
        stage_masks[0],  # grip_N observed in grasp/lift
        stage_masks[1],  # lift_rise observed if lift executed
        stage_masks[1],  # lift_slip observed if lift executed
        max(stage_masks[1], stage_masks[2]),  # barrier force
        max(stage_masks[0], stage_masks[2], stage_masks[3]),  # rack force
        1.0 if any(stage_masks) else 0.0,
        1.0 if any(stage_masks) else 0.0,
        stage_masks[3],  # z_dev observed at insert
    ]
    return {
        "stage_masks": stage_masks,
        "stage_margins": stage_margins,
        "stage_pass": stage_pass,
        "tele_vec": [round(v, 5) for v in tele_vec],
        "tele_masks": tele_masks,
        "success": 1.0 if eval_result.get("success") else 0.0,
        "objective": float(eval_result.get("objective_score", -1.8)),
    }


@dataclass
class WorldModelPrediction:
    stage_margin_mean: dict[str, float]
    stage_margin_std: dict[str, float]
    stage_pof: dict[str, float]
    joint_pof: float
    epistemic_std: float
    objective_mean: float
    objective_std: float
    tele_pred: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_margin_mean": {k: round(v, 4) for k, v in self.stage_margin_mean.items()},
            "stage_margin_std": {k: round(v, 4) for k, v in self.stage_margin_std.items()},
            "stage_pof": {k: round(v, 4) for k, v in self.stage_pof.items()},
            "joint_pof": round(self.joint_pof, 4),
            "epistemic_std": round(self.epistemic_std, 4),
            "objective_mean": round(self.objective_mean, 4),
            "objective_std": round(self.objective_std, 4),
            "tele_pred": {k: round(v, 3) for k, v in self.tele_pred.items()},
        }


def _linear_fwd(x: list[float], w: list[list[float]], b: list[float]) -> list[float]:
    return [sum(w[i][j] * x[j] for j in range(len(x))) + b[i] for i in range(len(b))]


def _layernorm_fwd(x: list[float], gamma: list[float], beta: list[float], eps: float = 1e-5) -> list[float]:
    n = len(x)
    mu = sum(x) / n
    var = sum((v - mu) * (v - mu) for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(x[i] - mu) * inv * gamma[i] + beta[i] for i in range(n)]


def _mlp_fwd(x: list[float], layers: list[dict[str, Any]]) -> list[float]:
    h = list(x)
    for idx, layer in enumerate(layers):
        ltype = layer["type"]
        if ltype == "linear":
            h = _linear_fwd(h, layer["weight"], layer["bias"])
        elif ltype == "layernorm":
            h = _layernorm_fwd(h, layer["weight"], layer["bias"])
        elif ltype == "silu":
            h = [_silu(v) for v in h]
        elif ltype == "relu":
            h = [max(0.0, v) for v in h]
        else:
            raise ValueError(f"Unsupported layer type: {ltype}")
    return h


def _mlp_fwd_np(x_batch: Any, layers: list[dict[str, Any]], np_mod: Any) -> Any:
    h = x_batch
    for layer in layers:
        ltype = layer["type"]
        if ltype == "linear":
            h = h @ layer["weight_T"] + layer["bias"]
        elif ltype == "layernorm":
            mu = h.mean(axis=-1, keepdims=True)
            var = ((h - mu) ** 2).mean(axis=-1, keepdims=True)
            inv = 1.0 / np_mod.sqrt(var + 1e-5)
            h = (h - mu) * inv * layer["weight"] + layer["bias"]
        elif ltype == "silu":
            hc = np_mod.clip(h, -30.0, 30.0)
            h = h * (1.0 / (1.0 + np_mod.exp(-hc)))
        elif ltype == "relu":
            h = np_mod.maximum(0.0, h)
        else:
            raise ValueError(f"Unsupported layer type: {ltype}")
    return h


class PortableStageWorldModel:
    """Pure-Python portable inference wrapper for the K-member 4-stage transition ensemble."""

    def __init__(self, weights_dict: dict[str, Any]) -> None:
        self.meta = dict(weights_dict.get("meta") or {})
        self.model_type = str(weights_dict.get("model_type", "stage_transition_ensemble"))
        self.members: list[dict[str, Any]] = list(weights_dict["members"])
        if not self.members:
            raise ValueError("PortableStageWorldModel requires at least 1 ensemble member")
        self._np_mod: Any = None
        self._np_members: list[dict[str, Any]] | None = None
        self._np_tried: bool = False

    def _convert_layers_np(self, layers: list[dict[str, Any]], np_mod: Any) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for layer in layers:
            ltype = layer["type"]
            if ltype == "linear":
                converted.append(
                    {
                        "type": "linear",
                        "weight_T": np_mod.asarray(layer["weight"], dtype=np_mod.float64).T,
                        "bias": np_mod.asarray(layer["bias"], dtype=np_mod.float64),
                    }
                )
            elif ltype == "layernorm":
                converted.append(
                    {
                        "type": "layernorm",
                        "weight": np_mod.asarray(layer["weight"], dtype=np_mod.float64),
                        "bias": np_mod.asarray(layer["bias"], dtype=np_mod.float64),
                    }
                )
            else:
                converted.append({"type": ltype})
        return converted

    def _ensure_np_members(self) -> list[dict[str, Any]] | None:
        if self._np_tried:
            return self._np_members
        self._np_tried = True
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return None
        conv_members: list[dict[str, Any]] = []
        for mem in self.members:
            if self.model_type == "scalar_surrogate_ensemble":
                conv_members.append({"net": self._convert_layers_np(mem["net"], np)})
            else:
                conv_members.append(
                    {
                        "scene_encoder": self._convert_layers_np(mem["scene_encoder"], np),
                        "transitions": {
                            st: self._convert_layers_np(mem["transitions"][st], np) for st in STAGE_NAMES
                        },
                        "stage_heads": {
                            st: self._convert_layers_np(mem["stage_heads"][st], np) for st in STAGE_NAMES
                        },
                        "tele_head": self._convert_layers_np(mem["tele_head"], np),
                        "obj_head": self._convert_layers_np(mem["obj_head"], np),
                    }
                )
        self._np_mod = np
        self._np_members = conv_members
        return self._np_members

    @classmethod
    def from_json_file(cls, path: Path) -> "PortableStageWorldModel":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(raw)

    def to_json_file(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"model_type": self.model_type, "meta": self.meta, "members": self.members}),
            encoding="utf-8",
        )

    def _predict_member_stage(self, member: dict[str, Any], scene_feat: list[float], u: list[float]) -> tuple[list[float], list[float], list[float], float]:
        if self.model_type == "scalar_surrogate_ensemble":
            out = _mlp_fwd(list(scene_feat) + list(u), member["net"])
            # Scalar baseline returns [logit_pass, obj] -> expand uniformly for comparison
            p_joint = _sigmoid(out[0])
            m_proxy = max(-1.0, min(1.0, out[0] / 3.0))
            return [m_proxy] * 4, [p_joint ** 0.25] * 4, [0.0] * TELE_SUMMARY_DIM, out[1]

        z = _mlp_fwd(scene_feat, member["scene_encoder"])
        margins: list[float] = []
        pofs: list[float] = []
        for st in STAGE_NAMES:
            sub_u = [u[i] for i in STAGE_PARAM_INDICES[st]]
            z = _mlp_fwd(z + sub_u, member["transitions"][st])
            head = _mlp_fwd(z, member["stage_heads"][st])
            margins.append(max(-1.0, min(1.0, math.tanh(head[0]))))
            pofs.append(_sigmoid(head[1]))
        tele = _mlp_fwd(z, member["tele_head"])
        obj_val = _mlp_fwd(z, member["obj_head"])[0]
        return margins, pofs, tele, obj_val

    def _predict_batch_numpy(self, scene_feat: list[float], u_batch: list[list[float]], np_members: list[dict[str, Any]]) -> list[WorldModelPrediction]:
        np = self._np_mod
        n = len(u_batch)
        k_n = len(np_members)
        scene_arr = np.asarray(scene_feat, dtype=np.float64)[None, :]
        u_arr = np.asarray(u_batch, dtype=np.float64)

        m_all = np.empty((k_n, n, 4), dtype=np.float64)
        p_all = np.empty((k_n, n, 4), dtype=np.float64)
        tele_all = np.zeros((k_n, n, TELE_SUMMARY_DIM), dtype=np.float64)
        obj_all = np.empty((k_n, n), dtype=np.float64)

        if self.model_type == "scalar_surrogate_ensemble":
            x_in = np.concatenate([np.broadcast_to(scene_arr, (n, scene_arr.shape[1])), u_arr], axis=1)
            for k_idx, mem in enumerate(np_members):
                out = _mlp_fwd_np(x_in, mem["net"], np)
                logit = out[:, 0]
                p_joint = 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))
                p_stage = p_joint ** 0.25
                m_proxy = np.clip(logit / 3.0, -1.0, 1.0)
                m_all[k_idx] = m_proxy[:, None]
                p_all[k_idx] = p_stage[:, None]
                obj_all[k_idx] = out[:, 1]
        else:
            for k_idx, mem in enumerate(np_members):
                z0 = _mlp_fwd_np(scene_arr, mem["scene_encoder"], np)
                z = np.broadcast_to(z0, (n, z0.shape[1]))
                for st_idx, st in enumerate(STAGE_NAMES):
                    sub_u = u_arr[:, STAGE_PARAM_INDICES[st]]
                    z = _mlp_fwd_np(np.concatenate([z, sub_u], axis=1), mem["transitions"][st], np)
                    head = _mlp_fwd_np(z, mem["stage_heads"][st], np)
                    m_all[k_idx, :, st_idx] = np.clip(np.tanh(head[:, 0]), -1.0, 1.0)
                    p_all[k_idx, :, st_idx] = 1.0 / (1.0 + np.exp(-np.clip(head[:, 1], -30.0, 30.0)))
                tele_all[k_idx] = _mlp_fwd_np(z, mem["tele_head"], np)
                obj_all[k_idx] = _mlp_fwd_np(z, mem["obj_head"], np)[:, 0]

        m_mu = m_all.mean(axis=0)
        m_sd = np.sqrt(np.maximum(0.0, ((m_all - m_mu[None, :, :]) ** 2).mean(axis=0)))
        p_mu = p_all.mean(axis=0)
        joint_arr = p_mu[:, 0] * p_mu[:, 1] * p_mu[:, 2] * p_mu[:, 3]
        epi_arr = m_sd.mean(axis=1)
        obj_mu = obj_all.mean(axis=0)
        obj_sd = np.sqrt(np.maximum(0.0, ((obj_all - obj_mu[None, :]) ** 2).mean(axis=0)))
        tele_mu = tele_all.mean(axis=0)

        preds: list[WorldModelPrediction] = []
        for i in range(n):
            tm = tele_mu[i]
            preds.append(
                WorldModelPrediction(
                    stage_margin_mean={st: float(m_mu[i, idx]) for idx, st in enumerate(STAGE_NAMES)},
                    stage_margin_std={st: float(m_sd[i, idx]) for idx, st in enumerate(STAGE_NAMES)},
                    stage_pof={st: float(p_mu[i, idx]) for idx, st in enumerate(STAGE_NAMES)},
                    joint_pof=float(joint_arr[i]),
                    epistemic_std=float(epi_arr[i]),
                    objective_mean=float(obj_mu[i]),
                    objective_std=float(obj_sd[i]),
                    tele_pred={
                        "pred_grip_N": max(0.0, float(tm[0]) * 150.0),
                        "pred_lift_rise_mm": float(tm[1]) * 220.0,
                        "pred_lift_slip_mm": max(0.0, float(tm[2]) * 20.0),
                        "pred_barrier_N": max(0.0, float(tm[3]) * 120.0),
                        "pred_rack_N": max(0.0, float(tm[4]) * 120.0),
                        "pred_tilt_deg": max(0.0, float(tm[5]) * 90.0),
                        "pred_horiz_err_mm": max(0.0, float(tm[6]) * 50.0),
                        "pred_z_dev_mm": max(0.0, float(tm[7]) * 20.0),
                    },
                )
            )
        return preds

    def _predict_batch_python(self, scene_feat: list[float], u_batch: list[list[float]]) -> list[WorldModelPrediction]:
        preds: list[WorldModelPrediction] = []
        k_n = float(len(self.members))
        for u in u_batch:
            m_all = [[] for _ in range(4)]
            p_all = [[] for _ in range(4)]
            tele_acc = [0.0] * TELE_SUMMARY_DIM
            obj_list: list[float] = []
            for mem in self.members:
                ms, ps, ts, obj = self._predict_member_stage(mem, scene_feat, u)
                for idx in range(4):
                    m_all[idx].append(ms[idx])
                    p_all[idx].append(ps[idx])
                for j in range(TELE_SUMMARY_DIM):
                    tele_acc[j] += ts[j]
                obj_list.append(obj)

            m_mean: dict[str, float] = {}
            m_std: dict[str, float] = {}
            pof_mean: dict[str, float] = {}
            joint = 1.0
            for idx, st in enumerate(STAGE_NAMES):
                mu = sum(m_all[idx]) / k_n
                var = sum((x - mu) * (x - mu) for x in m_all[idx]) / max(1.0, k_n)
                sd = math.sqrt(max(0.0, var))
                pmu = sum(p_all[idx]) / k_n
                m_mean[st] = mu
                m_std[st] = sd
                pof_mean[st] = pmu
                joint *= pmu

            obj_mu = sum(obj_list) / k_n
            obj_var = sum((x - obj_mu) * (x - obj_mu) for x in obj_list) / max(1.0, k_n)
            tele_mu = [v / k_n for v in tele_acc]
            preds.append(
                WorldModelPrediction(
                    stage_margin_mean=m_mean,
                    stage_margin_std=m_std,
                    stage_pof=pof_mean,
                    joint_pof=joint,
                    epistemic_std=sum(m_std.values()) / 4.0,
                    objective_mean=obj_mu,
                    objective_std=math.sqrt(max(0.0, obj_var)),
                    tele_pred={
                        "pred_grip_N": max(0.0, tele_mu[0] * 150.0),
                        "pred_lift_rise_mm": tele_mu[1] * 220.0,
                        "pred_lift_slip_mm": max(0.0, tele_mu[2] * 20.0),
                        "pred_barrier_N": max(0.0, tele_mu[3] * 120.0),
                        "pred_rack_N": max(0.0, tele_mu[4] * 120.0),
                        "pred_tilt_deg": max(0.0, tele_mu[5] * 90.0),
                        "pred_horiz_err_mm": max(0.0, tele_mu[6] * 50.0),
                        "pred_z_dev_mm": max(0.0, tele_mu[7] * 20.0),
                    },
                )
            )
        return preds

    def predict_batch(self, scene_feat: list[float], u_batch: list[list[float]]) -> list[WorldModelPrediction]:
        if len(u_batch) >= 4:
            np_members = self._ensure_np_members()
            if np_members is not None:
                return self._predict_batch_numpy(scene_feat, u_batch, np_members)
        return self._predict_batch_python(scene_feat, u_batch)

    def predict(self, scene_feat: list[float], u: list[float]) -> WorldModelPrediction:
        return self.predict_batch(scene_feat, [u])[0]


def compute_world_model_surprise(
    prediction: WorldModelPrediction,
    *,
    success: bool,
    failed_stage: str | None,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnose grounding drift vs. bad suggestion from WM counterfactual surprise."""
    p_grasp = prediction.stage_pof["grasp"]
    pred_grip_n = prediction.tele_pred.get("pred_grip_N", 0.0)
    peaks = (telemetry or {}).get("stage_peaks") or {}
    scalars = (telemetry or {}).get("scalars") or {}
    obs_grip_n = float((peaks.get("grasp") or {}).get("peak_gripper_normal_N", 0.0))
    obs_bar_n = max(
        float((peaks.get("lift") or {}).get("peak_barrier_contact_N", 0.0)),
        float((peaks.get("transport") or {}).get("peak_barrier_contact_N", 0.0)),
    )
    obs_lift_mm = float(scalars.get("lift_rise_mm", 0.0))

    grasp_failed = (not success) and failed_stage == StageName.GRASP.value
    # Air-grasp despite WM predicting solid grasp = high physical surprise -> hidden spatial drift
    air_grasp_surprise = 0.0
    if grasp_failed and obs_grip_n < 15.0:
        air_grasp_surprise = max(0.0, p_grasp - 0.35) + max(0.0, min(1.0, pred_grip_n / 90.0)) * 0.5
        air_grasp_surprise = min(1.0, air_grasp_surprise)

    barrier_surprise = 0.0
    if (not success) and failed_stage == StageName.TRANSPORT.value and obs_bar_n >= 15.0:
        pred_bar_n = prediction.tele_pred.get("pred_barrier_N", 0.0)
        if pred_bar_n < 10.0:
            barrier_surprise = min(1.0, obs_bar_n / 80.0)

    cues: list[str] = []
    if (
        grasp_failed
        and obs_grip_n < 15.0
        and p_grasp >= 0.70
        and pred_grip_n >= 70.0
        and prediction.epistemic_std < 0.18
    ):
        cues.append(
            f"WM_SURPRISE_DRIFT_SUSPECTED:wm_p_grasp={p_grasp:.2f},pred_grip_N={pred_grip_n:.1f},obs_grip_N={obs_grip_n:.1f}"
        )
    elif grasp_failed and p_grasp <= 0.40:
        cues.append(
            f"WM_CONFIRMS_BAD_SUGGESTION:wm_p_grasp={p_grasp:.2f},pred_lift_mm={prediction.tele_pred.get('pred_lift_rise_mm', 0.0):.1f},obs_lift_mm={obs_lift_mm:.1f}"
        )
    elif barrier_surprise >= 0.5:
        cues.append(f"WM_UNEXPECTED_BARRIER_HIT:obs_bar_N={obs_bar_n:.1f}")

    return {
        "wm_p_grasp": round(p_grasp, 4),
        "wm_joint_pof": round(prediction.joint_pof, 4),
        "wm_epistemic_std": round(prediction.epistemic_std, 4),
        "air_grasp_surprise": round(air_grasp_surprise, 4),
        "barrier_surprise": round(barrier_surprise, 4),
        "surprise_score": round(max(air_grasp_surprise, barrier_surprise), 4),
        "drift_suspected_by_wm": any(c.startswith("WM_SURPRISE_DRIFT_SUSPECTED") for c in cues),
        "bad_suggestion_confirmed_by_wm": any(c.startswith("WM_CONFIRMS_BAD_SUGGESTION") for c in cues),
        "cues": cues,
    }


def _export_linear_stack(seq: Any) -> list[dict[str, Any]]:
    import torch.nn as nn  # type: ignore[import-not-found]

    layers: list[dict[str, Any]] = []
    for mod in seq:
        if isinstance(mod, nn.Linear):
            layers.append(
                {
                    "type": "linear",
                    "weight": mod.weight.detach().cpu().tolist(),
                    "bias": mod.bias.detach().cpu().tolist(),
                }
            )
        elif isinstance(mod, nn.LayerNorm):
            layers.append(
                {
                    "type": "layernorm",
                    "weight": mod.weight.detach().cpu().tolist(),
                    "bias": mod.bias.detach().cpu().tolist(),
                }
            )
        elif isinstance(mod, nn.SiLU):
            layers.append({"type": "silu"})
        elif isinstance(mod, nn.ReLU):
            layers.append({"type": "relu"})
        else:
            raise TypeError(f"Cannot export module type {type(mod)}")
    return layers


def build_torch_stage_transition_net(
    scene_dim: int = SCENE_FEATURE_DIM,
    latent_dim: int = 64,
    hidden_dim: int = 64,
) -> Any:
    """Construct one PyTorch 4-stage physical state-transition World Model network."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    class StageTransitionWorldModelNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scene_dim = int(scene_dim)
            self.latent_dim = int(latent_dim)
            self.scene_encoder = nn.Sequential(
                nn.Linear(self.scene_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.SiLU(),
            )
            self.transitions = nn.ModuleDict()
            self.stage_heads = nn.ModuleDict()
            for st in STAGE_NAMES:
                p_dim = len(STAGE_PARAM_INDICES[st])
                self.transitions[st] = nn.Sequential(
                    nn.Linear(latent_dim + p_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, latent_dim),
                    nn.LayerNorm(latent_dim),
                    nn.SiLU(),
                )
                self.stage_heads[st] = nn.Sequential(
                    nn.Linear(latent_dim, 32),
                    nn.SiLU(),
                    nn.Linear(32, 2),  # [raw_margin, pass_logit]
                )
            self.tele_head = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, TELE_SUMMARY_DIM),
            )
            self.obj_head = nn.Sequential(
                nn.Linear(latent_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )

        def forward(self, scene_feat: Any, u: Any) -> dict[str, Any]:
            z = self.scene_encoder(scene_feat)
            margins = []
            logits = []
            for st in STAGE_NAMES:
                idx = list(STAGE_PARAM_INDICES[st])
                sub_u = u[:, idx]
                z = self.transitions[st](torch.cat([z, sub_u], dim=-1))
                head = self.stage_heads[st](z)
                margins.append(torch.tanh(head[:, 0]))
                logits.append(head[:, 1])
            return {
                "stage_margins": torch.stack(margins, dim=1),
                "stage_logits": torch.stack(logits, dim=1),
                "tele": self.tele_head(z),
                "objective": self.obj_head(z).squeeze(-1),
            }

        def export_member_dict(self) -> dict[str, Any]:
            return {
                "scene_encoder": _export_linear_stack(self.scene_encoder),
                "transitions": {st: _export_linear_stack(self.transitions[st]) for st in STAGE_NAMES},
                "stage_heads": {st: _export_linear_stack(self.stage_heads[st]) for st in STAGE_NAMES},
                "tele_head": _export_linear_stack(self.tele_head),
                "obj_head": _export_linear_stack(self.obj_head),
            }

    return StageTransitionWorldModelNet()


def build_torch_scalar_surrogate_net(
    scene_dim: int = SCENE_FEATURE_DIM,
    hidden_dim: int = 96,
) -> Any:
    """Construct scalar ablation surrogate predicting only joint pass logit and objective."""
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    class ScalarSurrogateNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(int(scene_dim) + 7, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2),
            )

        def forward(self, scene_feat: Any, u: Any) -> dict[str, Any]:
            out = self.net(torch.cat([scene_feat, u], dim=-1))
            return {
                "joint_logit": out[:, 0],
                "objective": out[:, 1],
            }

        def export_member_dict(self) -> dict[str, Any]:
            return {"net": _export_linear_stack(self.net)}

    return ScalarSurrogateNet()


def export_torch_ensemble_to_portable(
    models: list[Any],
    *,
    model_type: str = "stage_transition_ensemble",
    meta: dict[str, Any] | None = None,
) -> PortableStageWorldModel:
    """Convert trained PyTorch ensemble members into pure-Python PortableStageWorldModel."""
    return PortableStageWorldModel(
        {
            "model_type": model_type,
            "meta": dict(meta or {}),
            "members": [m.export_member_dict() for m in models],
        }
    )
