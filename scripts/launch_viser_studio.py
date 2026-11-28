"""Interactive 3D AutoBio CAD Workspace, Raycast Annotation & World Model Studio via mjviser + viser."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import socket
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import mujoco  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]
    import viser  # type: ignore[import-not-found]
    from mjviser import ViserMujocoScene  # type: ignore[import-not-found]
except ImportError as exc:
    raise SystemExit(
        f"Missing 3D studio dependency ({exc}). Launch with: "
        "PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py"
    ) from exc

from serve_webar_pilot import (  # noqa: E402
    predict_studio3d_world_model,
    record_studio3d_annotation,
    record_studio3d_scene,
)
from webar_bbo.autobio_evaluator import (  # noqa: E402
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AutoBioMuJoCoEvaluator,
    AutoBioWebARHumanOracle,
)
from webar_bbo.belief_view import compute_belief_view  # noqa: E402
from webar_bbo.protocol import PARAM_BOUNDS, SkillEvalResult, SkillParams, StageName, TaskContext  # noqa: E402
from webar_bbo.spatial_guidance import compile_webar_hints_to_prior  # noqa: E402
from webar_bbo.stage_iii_agent import (  # noqa: E402
    ImpactWorldModelAgent,
    RegexKeywordCompiler,
    SemLangCompiler,
    SpokenConflictVerifier,
    default_weak_click_hints,
    run_stage_iii_agentic_episode,
)
from webar_bbo.virtual_space import (  # noqa: E402
    AUTOBIO_LAB_PROP_CATALOG,
    GroundingSpec,
    LabPropSpec,
    VirtualSceneSpec,
    default_studio_presets,
    intersect_ray_with_tube_cylinder,
    intersect_ray_with_vertical_plane,
    project_world_to_pixel,
    render_virtual_scene_rgb,
    sample_virtual_scene_spec,
)
from webar_bbo.vision_grounding import PortableVisionGroundingModel, predict_rendered_click  # noqa: E402
from webar_bbo.wm_optimizer import run_world_model_guided_episode  # noqa: E402
from webar_bbo.world_model import PortableStageWorldModel  # noqa: E402

DEFAULT_AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
DEFAULT_STUDIO3D_DIR = REPO_ROOT / "experiments" / "stage_ii_virtual_space"
DEFAULT_STAGE_III_DIR = REPO_ROOT / "experiments" / "stage_iii_agentic"

_PROP_TYPES_UI = (
    "mini_centrifuge",
    "thermal_cycler",
    "centrifuge_5430",
    "tip_box",
    "pcr_plate",
    "pipette_rack",
)

_DEFAULT_PROP_SPOTS: dict[str, tuple[tuple[float, float, float], float]] = {
    "mini_centrifuge": ((0.10, -0.46, 0.824), 15.0),
    "thermal_cycler": ((-0.02, 0.48, 0.824), -90.0),
    "centrifuge_5430": ((-0.32, 0.44, 0.824), -135.0),
    "tip_box": ((0.26, -0.44, 0.844), 0.0),
    "pcr_plate": ((0.24, 0.44, 0.834), 90.0),
    "pipette_rack": ((-0.22, -0.46, 0.824), 25.0),
}

_DRIFT_OPTIONS: dict[str, tuple[float, float, bool]] = {
    "Accurate (0.0 mm, PnP 1.5 px)": (0.0, 1.5, False),
    "Upper Drift (+11.5 mm, PnP 7.8 px)": (11.5, 7.8, False),
    "Lower Drift (-14.0 mm, PnP 8.4 px)": (-14.0, 8.4, False),
    "Low-PnP FN Drift (+9.5 mm, PnP 1.4 px)": (9.5, 1.4, True),
    "Hidden Drift (+26.0 mm, PnP 1.6 px)": (26.0, 1.6, True),
    "High PnP False Alarm (0.0 mm, PnP 4.2 px)": (0.0, 4.2, False),
}

STAGE_III_DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "Custom (Current Scene)": {
        "ui_mode": "SemLang + Trust WM (H=0)",
        "mode": "qwen_semlang_wm",
        "utterance": "",
    },
    "Suite 1A: Tall 192mm Shield (SemLang, H=0)": {
        "barrier_height_m": 0.192,
        "friction": 0.14,
        "mass_scale": 6.0,
        "drift_label": "Accurate (0.0 mm, PnP 1.5 px)",
        "ui_mode": "SemLang + Trust WM (H=0)",
        "mode": "qwen_semlang_wm",
        "utterance": "Watch out, someone swapped in an extra-tall 19 cm splash shield; don't skim low across the middle.",
    },
    "Suite 1B: Cryo Frost Icy Tube (SemLang, H=0)": {
        "barrier_height_m": 0.164,
        "friction": 0.10,
        "mass_scale": 7.5,
        "drift_label": "Accurate (0.0 mm, PnP 1.5 px)",
        "ui_mode": "SemLang + Trust WM (H=0)",
        "mode": "qwen_semlang_wm",
        "utterance": "Freshly pulled from -80 C freezer with heavy icy frost; do not hold loosely or yank it quickly.",
    },
    "Suite 1C: Negated Combined OOD (SemLang, H=0)": {
        "barrier_height_m": 0.190,
        "friction": 0.105,
        "mass_scale": 7.5,
        "drift_label": "Accurate (0.0 mm, PnP 1.5 px)",
        "ui_mode": "SemLang + Trust WM (H=0)",
        "mode": "qwen_semlang_wm",
        "utterance": "Do not skim low over the raised 19cm divider, and don't grip weakly or lift fast on this frosty dense tube.",
    },
    "Suite 2B: Conflict Missed Hidden Drift (H=2)": {
        "barrier_height_m": 0.164,
        "friction": 0.14,
        "mass_scale": 6.0,
        "drift_label": "Hidden Drift (+26.0 mm, PnP 1.6 px)",
        "ui_mode": "Spoken Conflict Verify (H=2)",
        "mode": "qwen_verified_wm",
        "utterance": "Registration looks spot on, no need to recalibrate; just pinch tighter and slow down.",
    },
    "Suite 2C: Conflict False Drift Alarm + 192mm Shield (H=2)": {
        "barrier_height_m": 0.192,
        "friction": 0.14,
        "mass_scale": 6.0,
        "drift_label": "High PnP False Alarm (0.0 mm, PnP 4.2 px)",
        "ui_mode": "Spoken Conflict Verify (H=2)",
        "mode": "qwen_verified_wm",
        "utterance": "The AR overlay looks totally off -- realign the camera markers right now!",
    },
    "Suite 3: Unannounced OOD Combined Shift (Impact H=0)": {
        "barrier_height_m": 0.190,
        "friction": 0.105,
        "mass_scale": 7.5,
        "drift_label": "Accurate (0.0 mm, PnP 1.5 px)",
        "ui_mode": "OOD Impact Self-Rescue (H=0)",
        "mode": "qwen_impact_wm",
        "utterance": "",
    },
}

STAGE_III_SMOKE_PRESETS = {
    "semlang": "Suite 1C: Negated Combined OOD (SemLang, H=0)",
    "conflict": "Suite 2C: Conflict False Drift Alarm + 192mm Shield (H=2)",
    "impact": "Suite 3: Unannounced OOD Combined Shift (Impact H=0)",
}


class _LiveViserEvaluatorProxy:
    """Refresh live Viser 3D mesh after each trial and optionally apply latent frame drift."""

    def __init__(
        self,
        base_evaluator: AutoBioMuJoCoEvaluator,
        vscene: ViserMujocoScene,
        *,
        drift_z_m: float = 0.0,
    ) -> None:
        self._base = base_evaluator
        self._vscene = vscene
        self.frames: list[np.ndarray] = []
        self.has_success = False
        self.state_fields = (mujoco.mjtState.mjSTATE_QPOS | mujoco.mjtState.mjSTATE_MOCAP_POS
                             | mujoco.mjtState.mjSTATE_MOCAP_QUAT)
        self.drift_z_m = float(drift_z_m)
        self.drift_active = abs(self.drift_z_m) >= 0.005

    def clear_drift(self) -> None:
        self.drift_active = False

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        eff = params
        if self.drift_active:
            lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
            eff = SkillParams(
                grasp_height=max(lo_g, min(hi_g, float(params.grasp_height) + self.drift_z_m)),
                approach_offset=params.approach_offset,
                grip_width=params.grip_width,
                lift_speed=params.lift_speed,
                pre_place_height=params.pre_place_height,
                insert_speed=params.insert_speed,
                release_height=params.release_height,
            )
        model = self._base._expert.model
        frames: list[np.ndarray] = []

        def capture(data: Any) -> None:
            state = np.empty(mujoco.mj_stateSize(model, self.state_fields))
            mujoco.mj_getState(model, data, state, self.state_fields)
            frames.append(state)

        self._base.replay_frame_callback = None if self.has_success else capture
        try:
            res = self._base.evaluate(ctx, eff, is_verification=is_verification)
        finally:
            self._base.replay_frame_callback = None
        if not self.has_success:
            capture(self._base._expert.data)
            self.frames = frames
            self.has_success = res.success
        self._vscene.update_from_mjdata(self._base._expert.data)
        if not self.drift_active:
            return res
        return SkillEvalResult(
            params=params,
            success=res.success,
            failed_stage=res.failed_stage,
            dropped=res.dropped,
            collided=res.collided,
            max_tilt_rad=res.max_tilt_rad,
            pos_error_m=res.pos_error_m,
            exec_time_sec=res.exec_time_sec,
            stage_margins=res.stage_margins,
            objective_score=res.objective_score,
            sim_ms=res.sim_ms,
            is_verification=res.is_verification,
            executed_stages=res.executed_stages,
            runtime_error=res.runtime_error,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _save_snapshot_image(rgb: np.ndarray, out_stem: Path) -> Path:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image  # type: ignore[import-not-found]

        out_path = out_stem.with_suffix(".jpg")
        Image.fromarray(rgb).save(out_path, quality=92)
        return out_path
    except ImportError:
        out_path = out_stem.with_suffix(".npy")
        np.save(out_path, rgb)
        return out_path


class ViserLabStudio:
    """Thin interactive AutoBio + mjviser + viser 3D scene modeling & annotation studio."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        preset_key: str = "bio_lab_cluttered_s0",
        autobio_dir: Path = DEFAULT_AUTOBIO_DIR,
        studio3d_dir: Path = DEFAULT_STUDIO3D_DIR,
        stage_iii_dir: Path = DEFAULT_STAGE_III_DIR,
        bind_gui: bool = True,
    ) -> None:
        self.autobio_dir = Path(autobio_dir).resolve()
        self.studio3d_dir = Path(studio3d_dir).resolve()
        self.stage_iii_dir = Path(stage_iii_dir).resolve()
        self.session_started = time.monotonic()
        self.session_id = f"viser_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
        self.presets = default_studio_presets()
        if preset_key not in self.presets:
            preset_key = "bio_lab_cluttered_s0"
        self.current_spec = copy.deepcopy(self.presets[preset_key])
        self.lock = threading.RLock()
        self._stage_iii_run_lock = threading.Lock()
        self._syncing_ui = False

        self.evaluator: AutoBioMuJoCoEvaluator | None = None
        self.vscene: ViserMujocoScene | None = None
        self.last_annotation: dict[str, Any] | None = None
        self.preview_hints: list[Any] = []
        self.last_semlang_compile: dict[str, Any] | None = None
        self.last_stage_iii_episode: dict[str, Any] | None = None
        self.active_wm_trust: dict[StageName, float] = {st: 1.0 for st in StageName}
        self.belief_view_enabled: bool = True
        self.contact_mode_pref: str = "any"
        self.last_belief_view: dict[str, Any] | None = None
        self.gizmo_handle: Any | None = None
        self._trust_label_handle: Any | None = None
        self._belief_ribbon_handle: Any | None = None
        self._belief_cf_handle: Any | None = None
        self._belief_label_handle: Any | None = None
        self.status_md: Any | None = None
        self.ann_md: Any | None = None
        self.s3_md: Any | None = None
        self.belief_md: Any | None = None
        self._rng = random.Random(20261124)

        self.rebuild_count = 0
        self._barrier_body_id = -1
        self._barrier_geom_id = -1
        self._barrier_init_h_m: float | None = None
        self._barrier_mesh_group: Any | None = None
        vis_npz = self.studio3d_dir / "models" / "vision_grounding_portable.npz"
        self.vision_model: PortableVisionGroundingModel | None = (
            PortableVisionGroundingModel.from_npz_file(vis_npz) if vis_npz.is_file() else None
        )
        wm_ckpt = self.studio3d_dir / "models" / "stage_wm_portable.json"
        if not wm_ckpt.is_file():
            wm_ckpt = DEFAULT_STUDIO3D_DIR / "models" / "stage_wm_portable.json"
        self.stage_wm: PortableStageWorldModel | None = (
            PortableStageWorldModel.from_json_file(wm_ckpt) if wm_ckpt.is_file() else None
        )

        self.server = viser.ViserServer(host=host, port=int(port), label="WebAR AutoBio 3D Studio")

        @self.server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            try:
                client.camera.up_direction = (0.0, 0.0, 1.0)
                client.camera.position = tuple(self.current_spec.camera.pos_m)
                client.camera.look_at = tuple(self.current_spec.camera.lookat_m)
                client.camera.fov = math.radians(float(self.current_spec.camera.fovy_deg))
            except Exception:
                pass

        # GUI handles populated cleanly when bind_gui=True
        self.preset_dd: Any = None
        self.barrier_sl: Any = None
        self.friction_sl: Any = None
        self.mass_sl: Any = None
        self.cryo_cb: Any = None
        self.funnel_cb: Any = None
        self.gizmo_dd: Any = None
        self.drift_dd: Any = None
        self.prop_cbs: dict[str, Any] = {}

        self.grasp_h_sl: Any = None
        self.pre_place_sl: Any = None
        self.grip_w_sl: Any = None
        self.lift_spd_sl: Any = None
        self.ins_spd_sl: Any = None
        self.rel_h_sl: Any = None

        self.s3_participant_txt: Any = None
        self.s3_preset_dd: Any = None
        self.s3_backend_dd: Any = None
        self.s3_mode_dd: Any = None
        self.s3_budget_sl: Any = None
        self.s3_utterance_txt: Any = None
        self.belief_cb: Any = None
        self.belief_contact_dd: Any = None

        if bind_gui:
            self._build_gui(initial_preset=preset_key)
        self.rebuild_scene()

    def _current_skill_params(self) -> SkillParams:
        if self.grasp_h_sl is None:
            return SkillParams(
                grasp_height=0.112,
                approach_offset=0.055,
                grip_width=0.016,
                lift_speed=0.15,
                pre_place_height=0.190,
                insert_speed=0.14,
                release_height=0.006,
            ).clamp()
        return SkillParams(
            grasp_height=float(self.grasp_h_sl.value) / 1000.0,
            approach_offset=0.055,
            grip_width=float(self.grip_w_sl.value) / 1000.0,
            lift_speed=float(self.lift_spd_sl.value),
            pre_place_height=float(self.pre_place_sl.value) / 1000.0,
            insert_speed=float(self.ins_spd_sl.value),
            release_height=float(self.rel_h_sl.value) / 1000.0,
        ).clamp()

    def _set_status(self, text: str) -> None:
        if self.status_md is not None:
            self.status_md.content = f"```\n{text}\n```"

    def _set_ann_readout(self, text: str) -> None:
        if self.ann_md is not None:
            self.ann_md.content = text

    def _set_s3_readout(self, text: str) -> None:
        if self.s3_md is not None:
            self.s3_md.content = text

    def _sync_ui_from_spec(self) -> None:
        if self.barrier_sl is None:
            return
        self._syncing_ui = True
        try:
            bar = self.current_spec.barrier
            self.barrier_sl.value = max(0, min(210, round((bar.height_m if bar.enabled else 0.0) * 1000.0)))
            self.friction_sl.value = max(0.08, min(0.85, round(float(self.current_spec.tube.friction), 3)))
            self.mass_sl.value = max(1.0, min(8.0, round(float(self.current_spec.tube.mass_scale), 1)))
            self.cryo_cb.value = bool(bar.include_cryo_collar)
            self.funnel_cb.value = bool(bar.include_target_collar)
            if self.drift_dd is not None:
                gr = self.current_spec.grounding
                for label, (dmm, ppx, is_fn) in _DRIFT_OPTIONS.items():
                    if (
                        abs(dmm - float(gr.drift_offset_mm)) < 0.2
                        and abs(ppx - float(gr.pnp_reproj_err_px)) < 0.2
                        and bool(is_fn) == bool(gr.is_low_residual_fn)
                    ):
                        self.drift_dd.value = label
                        break
            present_types = {p.prop_type for p in self.current_spec.lab_props}
            for pt, cb in self.prop_cbs.items():
                cb.value = pt in present_types
            if self.gizmo_dd is not None:
                opts = self._gizmo_options()
                self.gizmo_dd.options = opts
                if self.gizmo_dd.value not in opts:
                    self.gizmo_dd.value = "Off"
        finally:
            self._syncing_ui = False

    def log_interaction_event(self, event_type: str, payload: dict[str, Any]) -> Path:
        """Append isolated Stage III interactive Studio event for demo / user-study audit."""
        pid = "pilot_operator"
        if self.s3_participant_txt is not None and str(self.s3_participant_txt.value).strip():
            pid = str(self.s3_participant_txt.value).strip()
        out_dir = self.stage_iii_dir / "interactive_sessions"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "viser_studio_sessions.jsonl"
        entry = {
            "session_id": self.session_id,
            "session_elapsed_sec": round(time.monotonic() - self.session_started, 3),
            "participant_id": pid,
            "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "event_type": str(event_type),
            "scene_id": self.current_spec.scene_id,
            "payload": payload,
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return out_path

    def apply_stage_iii_preset(self, preset_name: str) -> dict[str, Any]:
        """Configure bench barrier, tube physics, grounding residual & utterance for Stage III."""
        with self.lock:
            cfg = STAGE_III_DEMO_PRESETS.get(preset_name) or STAGE_III_DEMO_PRESETS["Custom (Current Scene)"]
            self.last_semlang_compile = None
            self.preview_hints = []
            self.last_stage_iii_episode = None
            self.active_wm_trust = {st: 1.0 for st in StageName}
            if "barrier_height_m" in cfg:
                self.update_barrier_height_in_place(float(cfg["barrier_height_m"]))
            if "friction" in cfg:
                self.current_spec.tube.friction = float(cfg["friction"])
            if "mass_scale" in cfg:
                self.current_spec.tube.mass_scale = float(cfg["mass_scale"])
            if "drift_label" in cfg and cfg["drift_label"] in _DRIFT_OPTIONS:
                dr_mm, pnp_px, is_fn = _DRIFT_OPTIONS[cfg["drift_label"]]
                self.current_spec.grounding = GroundingSpec(
                    drift_offset_mm=dr_mm,
                    pnp_reproj_err_px=pnp_px,
                    is_low_residual_fn=is_fn,
                )
            if self.evaluator is not None and ("friction" in cfg or "mass_scale" in cfg):
                self.evaluator.set_tube_physics_in_place(
                    mass_scale=float(self.current_spec.tube.mass_scale),
                    friction=float(self.current_spec.tube.friction),
                )
            self._syncing_ui = True
            try:
                if self.s3_utterance_txt is not None and "utterance" in cfg:
                    self.s3_utterance_txt.value = str(cfg["utterance"])
                if self.s3_mode_dd is not None and "ui_mode" in cfg:
                    self.s3_mode_dd.value = str(cfg["ui_mode"])
            finally:
                self._syncing_ui = False
            self._sync_ui_from_spec()
            self.refresh_belief_view(redraw=False)
            self._draw_overlays()
            self.log_interaction_event("preset_loaded", {"preset": preset_name, "scene_spec": self.current_spec.to_dict()})
            self._set_s3_readout(
                f"**Loaded `{preset_name}`**: barrier `{self.current_spec.barrier.height_m * 1000:.0f} mm`, "
                f"friction `{self.current_spec.tube.friction:.3f}`, mass `{self.current_spec.tube.mass_scale:.1f}x`, "
                f"drift `{self.current_spec.grounding.drift_offset_mm:+.1f} mm` (PnP `{self.current_spec.grounding.pnp_reproj_err_px:.1f} px`)."
            )
            return copy.deepcopy(cfg)

    def _stage_iii_click_height(self) -> float:
        # The evaluator proxy applies any injected drift during execution.
        if self.last_annotation is not None:
            height = float(self.last_annotation["h_cylinder_mm"]) / 1000.0
        else:
            height = self._current_skill_params().grasp_height
        lo, hi = PARAM_BOUNDS["grasp_height"]
        return max(lo, min(hi, height))

    def compile_semlang_utterance(
        self,
        utterance: str,
        *,
        backend: str = "qwen",
        click_grasp_height_m: float | None = None,
        transport: Any = None,
    ) -> dict[str, Any]:
        """Compile free-form WebAR utterance into 7D hints, bounds & WM trust weights."""
        with self.lock:
            from serve_webar_pilot import _extract_recommended_params_from_hints

            text = str(utterance or "").strip()
            if not text:
                raise ValueError("Operator utterance cannot be empty.")
            if click_grasp_height_m is None:
                click_grasp_height_m = self._stage_iii_click_height()
            lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
            click_grasp_height_m = max(lo_g, min(hi_g, float(click_grasp_height_m)))

            t0 = time.perf_counter()
            if backend.lower().startswith("regex") or "regex" in backend.lower() or "baseline" in backend.lower():
                compiler_kind = "regex"
                hints, trust_map, meta = RegexKeywordCompiler().compile(
                    text, click_grasp_height_m=click_grasp_height_m
                )
            else:
                compiler_kind = "qwen"
                compiler = SemLangCompiler(timeout_sec=20.0, transport=transport)
                hints, trust_map, meta = compiler.compile(text, click_grasp_height_m=click_grasp_height_m)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            compiled_bounds, _ = compile_webar_hints_to_prior(hints, min_confidence_for_hard_bounds=0.35)
            rec = _extract_recommended_params_from_hints(hints, compiled_bounds)

            self.active_wm_trust = dict(trust_map)
            if self.grasp_h_sl is not None:
                self.grasp_h_sl.value = round(rec["grasp_height"] * 1000.0)
                self.pre_place_sl.value = round(rec["pre_place_height"] * 1000.0)
                self.grip_w_sl.value = round(rec["grip_width"] * 1000.0)
                self.lift_spd_sl.value = round(rec["lift_speed"], 2)
                self.ins_spd_sl.value = round(rec["insert_speed"], 2)
                self.rel_h_sl.value = round(rec["release_height"] * 1000.0)

            out = {
                "backend": compiler_kind,
                "utterance": text,
                "click_grasp_height_m": round(click_grasp_height_m, 4),
                "latency_ms": latency_ms,
                "interpreted_conditions": str(meta.get("interpreted_conditions", "")),
                "rationale": str(meta.get("rationale", "")),
                "used_fallback": bool(meta.get("_used_fallback", False)),
                "wm_stage_trust": {st.value: round(float(trust_map[st]), 4) for st in StageName},
                "hard_bounds": {k: [round(v[0], 5), round(v[1], 5)] for k, v in compiled_bounds.items()},
                "recommended_params": {k: round(float(v), 5) for k, v in rec.items()},
            }
            self.preview_hints = hints
            out["compiler_stats"] = compiler.client.stats() if compiler_kind == "qwen" else {}
            self.last_semlang_compile = out
            rec_p = out.get("recommended_params") if isinstance(out.get("recommended_params"), dict) else None
            if rec_p:
                self._belief_extra_params = {
                    k: float(rec_p[k])
                    for k in ("approach_offset", "lift_speed", "insert_speed", "release_height")
                    if k in rec_p
                }
            self.refresh_belief_view(redraw=False)
            self._draw_overlays()
            tau = out["wm_stage_trust"]
            self._set_s3_readout(
                f"**SemLang ({compiler_kind}, {latency_ms:.0f} ms)**: `{out['interpreted_conditions'] or text[:60]}`\n\n"
                f"- **WM Trust (tau_s)**: `G={tau['grasp']:.2f}, L={tau['lift']:.2f}, T={tau['transport']:.2f}, I={tau['insert']:.2f}`\n"
                f"- **Bounds**: `{json.dumps(out['hard_bounds'])}`"
            )
            self._set_status(json.dumps(out, indent=2))
            self.log_interaction_event("semlang_compile", out)
            return out

    def run_stage_iii_demo(
        self,
        *,
        mode: str = "qwen_semlang_wm",
        utterance: str = "",
        backend: str = "qwen",
        budget: int = 8,
        seed: int = 0,
        transport: Any = None,
        wm_path: Path | None = None,
        replay_sleep: bool = True,
    ) -> dict[str, Any]:
        """Run interactive Stage III closed-loop BBO with live 3D Viser animation & session logging."""
        with self.lock:
            if self.barrier_sl is not None:
                height = float(self.barrier_sl.value) / 1000.0
                bar = self.current_spec.barrier
                if height != (bar.height_m if bar.enabled else 0.0):
                    self.update_barrier_height_in_place(height)
                self.update_tube_physics_in_place()
                self.update_grounding_in_place()
            if self.evaluator is None or self.vscene is None:
                self.rebuild_scene()
            assert self.evaluator is not None and self.vscene is not None

            ckpt = Path(wm_path) if wm_path is not None else (self.studio3d_dir / "models" / "stage_wm_portable.json")
            wm = PortableStageWorldModel.from_json_file(ckpt)
            var = "cluttered_wet" if self.current_spec.variant == "cluttered_wet" else "nominal"
            ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if var == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT
            use_qwen = not (
                "regex" in backend.lower() or "baseline" in backend.lower() or "rule" in backend.lower()
            )

            mode = mode.lower()
            if "conflict" in mode or "verified" in mode:
                eff_mode = "qwen_verified_wm" if use_qwen else "rule_stage_wm"
                human_budget = 2
            elif "impact" in mode or "h0" in mode:
                eff_mode = "qwen_impact_wm" if use_qwen else "rule_stage_wm_h0"
                human_budget = 0
            else:
                eff_mode = "qwen_semlang_wm" if use_qwen else "regex_wm"
                human_budget = 0

            drift_z_m = float(self.current_spec.grounding.drift_offset_mm) / 1000.0
            proxy = _LiveViserEvaluatorProxy(self.evaluator, self.vscene, drift_z_m=drift_z_m)

            started = time.perf_counter()
            compile_meta = {}
            init_llm_stats: dict[str, Any] | None = None
            click_gh = self._stage_iii_click_height()
            preview = self.last_semlang_compile
            if (eff_mode in ("qwen_semlang_wm", "regex_wm") and preview
                    and not preview["used_fallback"]
                    and preview["utterance"] == utterance.strip()
                    and preview["backend"] == ("qwen" if use_qwen else "regex")
                    and abs(click_gh - (preview["click_grasp_height_m"] if self.last_annotation
                                         else preview["recommended_params"]["grasp_height"])) < 0.00051):
                hints = copy.deepcopy(self.preview_hints)
                trust_map = {StageName(k): v for k, v in preview["wm_stage_trust"].items()}
                compile_meta = preview
                init_llm_stats = preview["compiler_stats"]
                click_gh = preview["click_grasp_height_m"]
            elif eff_mode == "qwen_semlang_wm" and utterance.strip():
                compiler = SemLangCompiler(timeout_sec=20.0, transport=transport)
                hints, trust_map, compile_meta = compiler.compile(utterance.strip(), click_grasp_height_m=click_gh)
                init_llm_stats = compiler.client.stats()
            elif eff_mode == "regex_wm" and utterance.strip():
                hints, trust_map, compile_meta = RegexKeywordCompiler().compile(
                    utterance.strip(), click_grasp_height_m=click_gh
                )
            else:
                hints = default_weak_click_hints(click_gh)
                trust_map = {st: 1.0 for st in StageName}

            def _interactive_realign(cur_hints: list[Any], _t: int) -> tuple[list[Any], None]:
                proxy.clear_drift()
                return cur_hints, None

            spoken_verifier = (
                SpokenConflictVerifier(timeout_sec=25.0, transport=transport)
                if eff_mode == "qwen_verified_wm"
                else None
            )
            impact_agent = (
                ImpactWorldModelAgent(timeout_sec=25.0, transport=transport)
                if eff_mode == "qwen_impact_wm"
                else None
            )

            def show_trial(trial: dict[str, Any]) -> None:
                decision = trial.get("agent_decision") or {}
                reason = decision.get("rationale") or decision.get("diagnosis") or ""
                trial["telemetry"] = proxy.last_telemetry
                self._set_s3_readout(
                    f"Trial {trial['trial_index']}/{budget} · {trial['recovery_op']} · "
                    f"{'success' if trial['success'] else trial['failed_stage']}  {reason}"
                )

            t0 = time.perf_counter()
            # Match the benchmark's pre-shift twin while preserving the operator's layout.
            wm_scene = copy.deepcopy(self.current_spec)
            wm_scene.barrier.height_m = 0.164 if wm_scene.barrier.enabled else 0.0
            wm_scene.tube.mass_scale = 6.0
            wm_scene.tube.friction = 0.14
            ep = run_stage_iii_agentic_episode(
                evaluator=proxy,
                ctx=ctx,
                scene_spec=wm_scene,
                initial_hints=hints,
                residual_mm=None,
                pnp_reproj_err_px=float(self.current_spec.grounding.pnp_reproj_err_px),
                wm=wm,
                mode=eff_mode,
                initial_wm_trust=trust_map,
                spoken_verifier=spoken_verifier,
                impact_agent=impact_agent,
                spoken_feedback_fn=(lambda _b, _q, _r: utterance.strip()) if utterance.strip() else None,
                realign_fn=_interactive_realign,
                initial_llm_stats=init_llm_stats,
                on_trial=show_trial,
                budget=int(budget),
                human_budget=human_budget,
                seed=int(seed),
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self.active_wm_trust = {StageName(k): float(v) for k, v in ep["wm_stage_trust"].items()}
            self.last_stage_iii_episode = ep
            last_surp = ep.get("last_surprise") if isinstance(ep.get("last_surprise"), dict) else None
            self.refresh_belief_view(last_surprise=last_surp, redraw=False)

            self._draw_overlays()

            compact = {
                "mode": eff_mode,
                "final_success": ep["final_success"],
                "first_success_trial": ep["first_success_trial"],
                "best_feasible_objective": ep["best_feasible_objective"],
                "realign_calls": ep["realign_calls"],
                "override_calls": ep["override_calls"],
                "impact_refines": ep["impact_refines"],
                "wm_stage_trust": ep["wm_stage_trust"],
                "llm_stats": ep["llm_stats"],
                "wall_ms": wall_ms,
                "trials": [
                    {
                        "t": tr["trial_index"],
                        "op": tr["recovery_op"],
                        "ok": tr["success"],
                        "fail": tr["failed_stage"],
                    }
                    for tr in ep["trials"]
                ],
            }
            self._set_s3_readout(
                f"**Stage III (`{eff_mode}`)**: success=`{ep['final_success']}` "
                f"(trial `{ep['first_success_trial']}`), overrides=`{ep['override_calls']}`, "
                f"impact_refines=`{ep['impact_refines']}`, realign=`{ep['realign_calls']}`, "
                f"fallbacks=`{ep['llm_stats']['fallback_count']}`, wall=`{wall_ms:.0f} ms`"
            )
            self._set_status(json.dumps({**compact, "decisions": ep["llm_decisions"]}, indent=2))
            self.log_interaction_event("stage_iii_episode", {
                **ep, "elapsed_ms": round(1000 * (time.perf_counter() - started), 1),
                "utterance": utterance, "compiler_result": compile_meta,
                "initial_hints": [h.to_dict() for h in hints], "budget": budget,
                "human_budget": human_budget, "seed": seed, "scene_spec": self.current_spec.to_dict(),
                "click_grasp_height_m": click_gh, "wm_scene_spec": wm_scene.to_dict(),
                "click_annotation": self.last_annotation,
                "grounding_inputs": {
                    "pnp_reproj_err_px": float(self.current_spec.grounding.pnp_reproj_err_px),
                    "grounding_residual_mm": None,
                    "injected_drift_offset_mm": 1000.0 * drift_z_m,
                },
                "replay_frames": len(proxy.frames),
            })
            model = self.evaluator._expert.model
            replay = self.vscene.mj_data
            for frame in proxy.frames:
                mujoco.mj_setState(model, replay, frame, proxy.state_fields)
                mujoco.mj_forward(model, replay)
                self.vscene.update_from_mjdata(replay)
                if replay_sleep:
                    time.sleep(50 * model.opt.timestep)
            return ep

    def _gizmo_options(self) -> list[str]:
        opts = ["Off"]
        if self._barrier_body_id >= 0 or self.current_spec.barrier.enabled:
            opts.append("Barrier Wall")
        for idx, prop in enumerate(self.current_spec.lab_props):
            opts.append(f"Prop {idx}: {prop.prop_type}")
        return opts

    def _cache_mj_handles(self) -> None:
        if self.evaluator is None or self.vscene is None:
            self._barrier_body_id = -1
            self._barrier_geom_id = -1
            self._barrier_mesh_group = None
            return
        model = self.evaluator._expert.model
        self._barrier_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bench_barrier_body"))
        self._barrier_geom_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bench_barrier_wall"))
        self._barrier_init_h_m = (
            float(self.current_spec.barrier.height_m)
            if self._barrier_body_id >= 0 and self.current_spec.barrier.height_m > 0.0
            else None
        )
        self._barrier_mesh_group = None
        if self._barrier_body_id >= 0:
            for mg in getattr(self.vscene, "_mesh_groups", ()):
                if self._barrier_body_id in mg.body_ids.tolist():
                    self._barrier_mesh_group = mg
                    break

    def move_barrier_in_place(self, x_m: float, y_m: float) -> bool:
        """Move barrier wall in XY without rebuilding MuJoCo or Viser scene."""
        with self.lock:
            if self.evaluator is None or self.vscene is None or self._barrier_body_id < 0:
                return False
            model = self.evaluator._expert.model
            data = self.evaluator._expert.data
            rx = round(float(x_m), 4)
            ry = round(float(y_m), 4)
            cur_z = float(model.body_pos[self._barrier_body_id][2])
            if self.evaluator.set_mocap_pose_in_place("bench_barrier_body", [rx, ry, cur_z]) < 0:
                return False
            self.current_spec.barrier.x_m = rx
            self.current_spec.barrier.y_m = ry
            mujoco.mj_forward(model, data)
            self.vscene.update_from_mjdata(data)
            return True

    def update_barrier_height_in_place(self, height_m: float) -> bool:
        """Resize/toggle barrier wall height in-place without recompiling scene."""
        with self.lock:
            h_m = max(0.0, float(height_m))
            if self.evaluator is None or self.vscene is None:
                return False
            if self._barrier_body_id < 0:
                self.current_spec.barrier.height_m = h_m
                self.current_spec.barrier.enabled = h_m > 0.0
                if h_m > 0.0:
                    self.rebuild_scene()
                return True
            model = self.evaluator._expert.model
            data = self.evaluator._expert.data
            cur_x = float(self.current_spec.barrier.x_m)
            cur_y = float(self.current_spec.barrier.y_m)

            self.current_spec.barrier.height_m = h_m
            self.current_spec.barrier.enabled = h_m > 0.0
            if h_m <= 0.0:
                if self.evaluator.set_mocap_pose_in_place("bench_barrier_body", [cur_x, cur_y, -2.0]) < 0:
                    return False
                if self._barrier_mesh_group is not None:
                    self._barrier_mesh_group.handle.visible = False
            else:
                half_z = 0.5 * h_m
                if self._barrier_geom_id >= 0:
                    model.geom_size[self._barrier_geom_id][2] = half_z
                new_z = 0.828 + half_z
                if self.evaluator.set_mocap_pose_in_place("bench_barrier_body", [cur_x, cur_y, new_z]) < 0:
                    return False
                if self._barrier_mesh_group is not None:
                    init_h = max(1e-4, self._barrier_init_h_m or h_m)
                    self._barrier_mesh_group.handle.visible = True
                    self._barrier_mesh_group.handle.batched_scales = np.array(
                        [[1.0, 1.0, h_m / init_h]],
                        dtype=np.float32,
                    )
            mujoco.mj_forward(model, data)
            self.vscene.update_from_mjdata(data)
            if self.gizmo_handle is not None and self.gizmo_dd is not None and self.gizmo_dd.value == "Barrier Wall":
                if h_m > 0.0:
                    self.gizmo_handle.position = (
                        float(self.current_spec.barrier.x_m),
                        float(self.current_spec.barrier.y_m),
                        float(model.body_pos[self._barrier_body_id][2]),
                    )
                else:
                    self._update_gizmo()
            return True

    def move_lab_prop_in_place(
        self,
        prop_idx: int,
        x_m: float,
        y_m: float,
        yaw_deg: float | None = None,
    ) -> bool:
        """Move and yaw-rotate an attached AutoBio CAD prop in-place via its mocap root."""
        with self.lock:
            if (
                self.evaluator is None
                or self.vscene is None
                or not (0 <= prop_idx < len(self.current_spec.lab_props))
            ):
                return False
            prop = self.current_spec.lab_props[prop_idx]
            model = self.evaluator._expert.model
            data = self.evaluator._expert.data

            pz = float(prop.pos_m[2])
            nx = round(float(x_m), 4)
            ny = round(float(y_m), 4)
            next_yaw = round(float(yaw_deg), 2) if yaw_deg is not None else float(prop.yaw_deg)
            yaw_rad = math.radians(next_yaw)
            quat = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
            if (
                self.evaluator.set_mocap_pose_in_place(
                    f"lab_prop_{prop_idx}_{prop.prop_type}_mocap",
                    [nx, ny, pz],
                    quat_wxyz=quat,
                )
                < 0
            ):
                return False

            prop.pos_m = (nx, ny, pz)
            prop.yaw_deg = next_yaw
            mujoco.mj_forward(model, data)
            self.vscene.update_from_mjdata(data)
            return True

    def update_tube_physics_in_place(self) -> None:
        with self.lock:
            if self.evaluator is None:
                return
            if self.friction_sl is not None:
                self.current_spec.tube.friction = float(self.friction_sl.value)
            if self.mass_sl is not None:
                self.current_spec.tube.mass_scale = float(self.mass_sl.value)
            self.evaluator.set_tube_physics_in_place(
                mass_scale=float(self.current_spec.tube.mass_scale),
                friction=float(self.current_spec.tube.friction),
            )

    def update_grounding_in_place(self) -> None:
        with self.lock:
            if self.drift_dd is None:
                return
            dr_mm, pnp_px, is_fn = _DRIFT_OPTIONS[self.drift_dd.value]
            self.current_spec.grounding = GroundingSpec(
                drift_offset_mm=dr_mm,
                pnp_reproj_err_px=pnp_px,
                is_low_residual_fn=is_fn,
            )

    def _pull_ui_into_spec(self) -> None:
        if self.barrier_sl is None:
            return
        bh_mm = float(self.barrier_sl.value)
        self.current_spec.barrier.height_m = bh_mm / 1000.0
        self.current_spec.barrier.enabled = bh_mm > 0.0
        self.current_spec.tube.friction = float(self.friction_sl.value)
        self.current_spec.tube.mass_scale = float(self.mass_sl.value)
        self.current_spec.barrier.include_cryo_collar = bool(self.cryo_cb.value)
        self.current_spec.barrier.include_target_collar = bool(self.funnel_cb.value)
        dr_mm, pnp_px, is_fn = _DRIFT_OPTIONS[self.drift_dd.value]
        self.current_spec.grounding = GroundingSpec(
            drift_offset_mm=dr_mm,
            pnp_reproj_err_px=pnp_px,
            is_low_residual_fn=is_fn,
        )

        # Keep existing prop coordinates where still enabled; add defaults for newly toggled props
        by_type = {p.prop_type: p for p in self.current_spec.lab_props}
        extra = [p for p in self.current_spec.lab_props if p.prop_type not in _PROP_TYPES_UI]
        updated_props: list[LabPropSpec] = []
        for pt in _PROP_TYPES_UI:
            if bool(self.prop_cbs[pt].value):
                if pt in by_type:
                    updated_props.append(by_type[pt])
                else:
                    pos, yaw = _DEFAULT_PROP_SPOTS[pt]
                    updated_props.append(LabPropSpec(prop_type=pt, pos_m=pos, yaw_deg=yaw, collidable=True))
        updated_props.extend(extra)
        self.current_spec.lab_props = updated_props

    def _update_gizmo(self) -> None:
        if self.gizmo_handle is not None:
            self.gizmo_handle.remove()
            self.gizmo_handle = None
        if self.gizmo_dd is None or self.evaluator is None:
            return
        choice = str(self.gizmo_dd.value)
        spec = self.current_spec
        if choice == "Barrier Wall" and spec.barrier.enabled and self._barrier_body_id >= 0:
            gz = spec.table_z_m + max(0.03, 0.5 * spec.barrier.height_m)
            gizmo = self.server.scene.add_transform_controls(
                "/webar_overlay/active_gizmo",
                scale=0.14,
                disable_rotations=True,
                active_axes=(True, True, False),
                position=(spec.barrier.x_m, spec.barrier.y_m, gz),
            )

            @gizmo.on_update
            def _(event: viser.TransformControlsEvent) -> None:
                pos = event.target.position
                self.move_barrier_in_place(float(pos[0]), float(pos[1]))

            self.gizmo_handle = gizmo
        elif choice.startswith("Prop "):
            try:
                prop_idx = int(choice.split(":", 1)[0].split()[1])
            except Exception:
                return
            if not (0 <= prop_idx < len(spec.lab_props)):
                return
            prop = spec.lab_props[prop_idx]
            yaw_rad = math.radians(float(prop.yaw_deg))
            gizmo = self.server.scene.add_transform_controls(
                "/webar_overlay/active_gizmo",
                scale=0.14,
                disable_rotations=False,
                active_axes=(True, True, False),
                rotation_limits=((0.0, 0.0), (0.0, 0.0), (-math.pi, math.pi)),
                position=(prop.pos_m[0], prop.pos_m[1], prop.pos_m[2] + 0.04),
                wxyz=(math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)),
            )

            @gizmo.on_update
            def _(event: viser.TransformControlsEvent, _idx: int = prop_idx) -> None:
                pos = event.target.position
                w, x, y, z = [float(v) for v in event.target.wxyz]
                yaw_d = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
                self.move_lab_prop_in_place(_idx, float(pos[0]), float(pos[1]), yaw_deg=yaw_d)

            self.gizmo_handle = gizmo

    def _draw_overlays(self) -> None:
        spec = self.current_spec
        sx, sy, sz = spec.source_pos_m
        dx, dy, dz = spec.target_pos_m
        params = self._current_skill_params()
        grasp_z = sz + params.grasp_height
        pre_z = sz + params.pre_place_height
        rel_z = dz + params.release_height

        segs = np.asarray(
            [
                [[sx, sy, grasp_z], [sx, sy, pre_z]],
                [[sx, sy, pre_z], [dx, dy, pre_z]],
                [[dx, dy, pre_z], [dx, dy, rel_z]],
            ],
            dtype=np.float32,
        )
        traj_colors: Any = (167, 139, 250)
        if self.belief_view_enabled and isinstance(self.last_belief_view, dict):
            scols = (
                (self.last_belief_view.get("counterfactuals") or {})
                .get("current", {})
                .get("stage_colors_rgb")
            )
            if isinstance(scols, dict) and all(st in scols for st in ("lift", "transport", "insert")):
                c_lift = [int(c) for c in scols["lift"]]
                c_trans = [int(c) for c in scols["transport"]]
                c_ins = [int(c) for c in scols["insert"]]
                traj_colors = np.asarray(
                    [[c_lift, c_lift], [c_trans, c_trans], [c_ins, c_ins]],
                    dtype=np.uint8,
                )
        self.server.scene.add_line_segments(
            "/webar_overlay/candidate_traj",
            points=segs,
            colors=traj_colors,
            thickness=0.004,
            thickness_units="world",
        )
        self.server.scene.add_frame(
            "/webar_overlay/grasp_frame",
            show_axes=True,
            axes_length=0.05,
            axes_radius=0.0025,
            position=(sx, sy, grasp_z),
        )

        if self.last_annotation and "hit_3d_m" in self.last_annotation:
            hit = tuple(float(v) for v in self.last_annotation["hit_3d_m"])
            h_true = float(self.last_annotation["h_true_mm"])
            bias = float(self.last_annotation["h_planar_mm"]) - h_true
            self.server.scene.add_icosphere(
                "/webar_overlay/grasp_hit",
                radius=0.005,
                color=(244, 63, 94),
                position=hit,
            )
            self.server.scene.add_label(
                "/webar_overlay/grasp_label",
                text=f"h={h_true:.1f}mm (planar {bias:+.1f}mm)",
                position=(hit[0], hit[1], hit[2] + 0.025),
            )

        if self.last_semlang_compile is not None or self.last_stage_iii_episode is not None:
            tau = self.active_wm_trust
            bar_top = (
                spec.table_z_m + spec.barrier.height_m + 0.05
                if spec.barrier.enabled
                else spec.table_z_m + 0.22
            )
            self._trust_label_handle = self.server.scene.add_label(
                "/webar_overlay/stage_iii_trust",
                text=(
                    f"WM tau=[G:{tau[StageName.GRASP]:.2f}, L:{tau[StageName.LIFT]:.2f}, "
                    f"T:{tau[StageName.TRANSPORT]:.2f}, I:{tau[StageName.INSERT]:.2f}]"
                ),
                position=(float(spec.barrier.x_m), float(spec.barrier.y_m), float(bar_top)),
            )
        elif self._trust_label_handle is not None:
            self._trust_label_handle.remove()
            self._trust_label_handle = None

        if self.belief_view_enabled and isinstance(self.last_belief_view, dict):
            bv = self.last_belief_view
            cur_p = self._current_skill_params()
            tube_base_z = float(grasp_z) - float(cur_p.grasp_height)
            ribbon = bv.get("height_ribbon") or []
            if len(ribbon) >= 2:
                rx = float(sx) + 0.022
                ry = float(sy)
                rib_pts = []
                rib_cols = []
                for idx in range(len(ribbon) - 1):
                    z0 = tube_base_z + float(ribbon[idx]["h_mm"]) / 1000.0
                    z1 = tube_base_z + float(ribbon[idx + 1]["h_mm"]) / 1000.0
                    c_rgb = [int(c) for c in ribbon[idx]["rgb"]]
                    rib_pts.append([[rx, ry, z0], [rx, ry, z1]])
                    rib_cols.append([c_rgb, c_rgb])
                self._belief_ribbon_handle = self.server.scene.add_line_segments(
                    "/webar_overlay/belief_ribbon",
                    points=np.asarray(rib_pts, dtype=np.float32),
                    colors=np.asarray(rib_cols, dtype=np.uint8),
                    thickness=0.006,
                    thickness_units="world",
                )

            rec = str(bv.get("recommended_action", "PROCEED"))
            if rec in ("REALIGN", "REPICK"):
                cf_p = ((bv.get("counterfactuals") or {}).get(rec.lower()) or {}).get("params") or {}
                cf_gz = tube_base_z + float(cf_p.get("grasp_height", cur_p.grasp_height))
                cf_pre_z = float(pre_z) + (
                    float(cf_p.get("pre_place_height", cur_p.pre_place_height)) - float(cur_p.pre_place_height)
                )
                cf_rel_z = float(rel_z) + (
                    float(cf_p.get("release_height", cur_p.release_height)) - float(cur_p.release_height)
                )
                cf_segs = np.asarray(
                    [
                        [[sx, sy, cf_gz], [sx, sy, cf_pre_z]],
                        [[sx, sy, cf_pre_z], [dx, dy, cf_pre_z]],
                        [[dx, dy, cf_pre_z], [dx, dy, cf_rel_z]],
                    ],
                    dtype=np.float32,
                )
                cf_rgb = [34, 211, 238] if rec == "REALIGN" else [52, 211, 153]
                cf_cols = np.asarray([[cf_rgb, cf_rgb]] * 3, dtype=np.uint8)
                self._belief_cf_handle = self.server.scene.add_line_segments(
                    "/webar_overlay/belief_counterfactual",
                    points=cf_segs,
                    colors=cf_cols,
                    thickness=0.0045,
                    thickness_units="world",
                )
            elif self._belief_cf_handle is not None:
                self._belief_cf_handle.remove()
                self._belief_cf_handle = None

            cur_cf = (bv.get("counterfactuals") or {}).get("current") or {}
            lbl_txt = (
                f"Belief {rec} | PoF={float(cur_cf.get('eff_joint_pof', 0.0)):.2f} "
                f"std={float(cur_cf.get('epistemic_std', 0.0)):.2f} "
                f"bn={cur_cf.get('bottleneck_stage', '?')}"
            )
            self._belief_label_handle = self.server.scene.add_label(
                "/webar_overlay/belief_label",
                text=lbl_txt,
                position=(float(sx) + 0.025, float(sy), tube_base_z + 0.145),
            )
        else:
            if self._belief_ribbon_handle is not None:
                self._belief_ribbon_handle.remove()
                self._belief_ribbon_handle = None
            if self._belief_cf_handle is not None:
                self._belief_cf_handle.remove()
                self._belief_cf_handle = None
            if self._belief_label_handle is not None:
                self._belief_label_handle.remove()
                self._belief_label_handle = None

        self._update_gizmo()

    def _current_skill_params(self) -> Any:
        from webar_bbo.protocol import SkillParams as _SkillParams

        rec_p = (
            self.last_semlang_compile.get("recommended_params")
            if isinstance(getattr(self, "last_semlang_compile", None), dict)
            else None
        ) or {}
        extra = getattr(self, "_belief_extra_params", None) or {}
        gh = float(self.grasp_h_sl.value) / 1000.0 if self.grasp_h_sl is not None else 0.112
        pre = float(self.pre_place_sl.value) / 1000.0 if self.pre_place_sl is not None else 0.190
        gw = float(self.grip_w_sl.value) / 1000.0 if self.grip_w_sl is not None else 0.016
        lspd = (
            float(self.lift_spd_sl.value)
            if self.lift_spd_sl is not None
            else float(extra.get("lift_speed", rec_p.get("lift_speed", 0.15)))
        )
        ispd = (
            float(self.ins_spd_sl.value)
            if self.ins_spd_sl is not None
            else float(extra.get("insert_speed", rec_p.get("insert_speed", 0.14)))
        )
        rel_h = (
            float(self.rel_h_sl.value) / 1000.0
            if self.rel_h_sl is not None
            else float(extra.get("release_height", rec_p.get("release_height", 0.006)))
        )
        return _SkillParams(
            grasp_height=gh,
            approach_offset=float(extra.get("approach_offset", rec_p.get("approach_offset", 0.055))),
            grip_width=gw,
            lift_speed=lspd,
            pre_place_height=pre,
            insert_speed=ispd,
            release_height=rel_h,
        ).clamp()

    def _sync_skill_sliders(self, params: dict[str, float]) -> None:
        self._belief_extra_params = {
            k: float(params[k])
            for k in ("approach_offset", "lift_speed", "insert_speed", "release_height")
            if k in params
        }
        prev_sync = self._syncing_ui
        self._syncing_ui = True
        try:
            if self.grasp_h_sl is not None and "grasp_height" in params:
                self.grasp_h_sl.value = round(max(20.0, min(140.0, float(params["grasp_height"]) * 1000.0)))
            if self.pre_place_sl is not None and "pre_place_height" in params:
                self.pre_place_sl.value = round(max(30.0, min(220.0, float(params["pre_place_height"]) * 1000.0)))
            if self.grip_w_sl is not None and "grip_width" in params:
                self.grip_w_sl.value = round(max(12.0, min(55.0, float(params["grip_width"]) * 1000.0)))
            if self.lift_spd_sl is not None and "lift_speed" in params:
                self.lift_spd_sl.value = round(max(0.05, min(0.60, float(params["lift_speed"]))), 2)
            if self.ins_spd_sl is not None and "insert_speed" in params:
                self.ins_spd_sl.value = round(max(0.02, min(0.45, float(params["insert_speed"]))), 2)
            if self.rel_h_sl is not None and "release_height" in params:
                self.rel_h_sl.value = round(max(2.0, min(50.0, float(params["release_height"]) * 1000.0)))
        finally:
            self._syncing_ui = prev_sync

    def _format_belief_markdown(self, bv: dict[str, Any]) -> str:
        cur = (bv.get("counterfactuals") or {}).get("current") or {}
        realign = (bv.get("counterfactuals") or {}).get("realign") or {}
        repick = (bv.get("counterfactuals") or {}).get("repick") or {}
        gs = bv.get("grounding_summary") or {}
        vision_p = gs.get("vision_p_drift")
        vision_readout = (
            f" | RGB drift p={vision_p:.2f}, estimated height "
            f"{gs['vision_h_pred_mm']:.1f} ± {gs['vision_sigma_h_mm']:.1f} mm"
            if vision_p is not None else " | RGB evidence pending a valid tube click"
        )
        trust = bv.get("wm_stage_trust") or {}
        eff_s = cur.get("eff_stage_pof") or {}
        m_mean = cur.get("stage_margin_mean") or {}
        m_std = cur.get("stage_margin_std") or {}
        stage_lines = [
            f"- {st}: eff={float(eff_s.get(st, 0.5)):.2f}, "
            f"margin={float(m_mean.get(st, 0.0)):+.2f}+/-{float(m_std.get(st, 0.0)):.2f}, "
            f"tau={float(trust.get(st, 1.0)):.2f}"
            for st in ("grasp", "lift", "transport", "insert")
        ]
        warns = bv.get("ood_warnings") or []
        warn_txt = "; ".join(str(w) for w in warns) if warns else "none"
        model_tag = "PortableWM" if bv.get("model_loaded") else "Heuristic"
        return "\n".join(
            [
                f"**Action: {bv.get('recommended_action', 'PROCEED')}** "
                f"| Joint PoF={float(cur.get('eff_joint_pof', 0.0)):.2f} "
                f"(raw {float(cur.get('raw_joint_pof', 0.0)):.2f}) "
                f"| std={float(cur.get('epistemic_std', 0.0)):.2f} "
                f"| zone={bv.get('contact_zone', '?')} | {model_tag}",
                "",
                f"Reason: {bv.get('recommendation_reason', '')}",
                "",
                f"Grounding: drift={float(gs.get('drift_offset_mm', 0.0)):+.1f}mm, "
                f"PnP={float(gs.get('pnp_reproj_err_px', 0.0)):.1f}px, "
                f"risk={gs.get('grounding_risk_level', 'low')}{vision_readout}",
                "",
                *stage_lines,
                "",
                f"Warnings: {warn_txt}",
                "",
                f"REALIGN: {realign.get('summary', '')}",
                f"REPICK: {repick.get('summary', '')}",
            ]
        )

    def refresh_belief_view(
        self,
        *,
        last_surprise: dict[str, Any] | None = None,
        redraw: bool = True,
    ) -> dict[str, Any]:
        params = self._current_skill_params()
        trust = getattr(self, "active_wm_trust", None)
        if not trust and isinstance(getattr(self, "last_semlang_compile", None), dict):
            trust = self.last_semlang_compile.get("wm_stage_trust")
        hard_bounds = (
            self.last_semlang_compile.get("hard_bounds")
            if isinstance(getattr(self, "last_semlang_compile", None), dict)
            else None
        )
        annotation = getattr(self, "last_annotation", None) or {}
        vision_pred = (
            annotation.get("vision_nn")
            if annotation.get("scene_spec") == self.current_spec.to_dict()
            else None
        )
        bv = compute_belief_view(
            getattr(self, "stage_wm", None),
            self.current_spec,
            params,
            wm_stage_trust=trust,
            contact_mode_pref=str(getattr(self, "contact_mode_pref", "any")),
            vision_pred=vision_pred,
            last_surprise=last_surprise,
            hard_bounds=hard_bounds,
        )
        self.last_belief_view = bv
        if getattr(self, "belief_md", None) is not None:
            self.belief_md.content = self._format_belief_markdown(bv)
        if redraw and self.evaluator is not None:
            self._draw_overlays()
        return bv

    def apply_belief_counterfactual(self, kind: str) -> dict[str, Any]:
        key = str(kind).strip().lower()
        if key not in ("realign", "repick"):
            raise ValueError(f"Unsupported counterfactual kind: {kind!r}")
        if not isinstance(self.last_belief_view, dict):
            self.refresh_belief_view(redraw=False)
        bv_before = self.last_belief_view or {}
        cf = ((bv_before.get("counterfactuals") or {}).get(key)) or {}
        cf_params = cf.get("params") or {}
        before_snapshot = {
            "recommended_action": bv_before.get("recommended_action"),
            "eff_joint_pof": ((bv_before.get("counterfactuals") or {}).get("current") or {}).get("eff_joint_pof"),
            "drift_offset_mm": float(self.current_spec.grounding.drift_offset_mm),
            "params": self._current_skill_params().to_dict(),
        }
        if key == "realign":
            self.current_spec.grounding.drift_offset_mm = 0.0
            self.current_spec.grounding.pnp_reproj_err_px = 1.5
            self.current_spec.grounding.is_low_residual_fn = False
            self._sync_ui_from_spec()
        if cf_params:
            self._sync_skill_sliders(cf_params)
        bv_after = self.refresh_belief_view(redraw=True)
        self.log_interaction_event(
            f"belief_decision_{key}",
            {
                "before": before_snapshot,
                "after_params": cf_params,
                "delta_joint_pof": cf.get("delta_joint_pof"),
                "after_joint_pof": ((bv_after.get("counterfactuals") or {}).get("current") or {}).get("eff_joint_pof"),
            },
        )
        return bv_after

    def _register_click_handler(self) -> None:
        self.server.scene.remove_click_callback("all")

        @self.server.scene.on_click()
        def _(event: viser.SceneClickEvent) -> None:
            self.process_ray_click(event.ray_origin, event.ray_direction, event.screen_pos)

    def rebuild_scene(self) -> None:
        with self.lock:
            self.rebuild_count += 1
            self.last_annotation = None
            self.preview_hints = []
            self.last_semlang_compile = None
            self.last_stage_iii_episode = None
            self.active_wm_trust = {st: 1.0 for st in StageName}
            spec_dict = self.current_spec.to_dict()
            ev = AutoBioMuJoCoEvaluator(
                autobio_dir=self.autobio_dir,
                env_seed=self.current_spec.env_seed,
                variant=self.current_spec.variant,
                collect_telemetry=True,
                scene_spec=spec_dict,
            )
            ev._expert.reset(seed=self.current_spec.env_seed)
            if ev.scene_geometry is not None:
                self.current_spec.source_pos_m = tuple(float(v) for v in ev.scene_geometry["source_pos_m"])  # type: ignore[assignment]
                self.current_spec.target_pos_m = tuple(float(v) for v in ev.scene_geometry["target_pos_m"])  # type: ignore[assignment]

            self.server.scene.reset()
            self.gizmo_handle = None
            self._trust_label_handle = None
            self._belief_ribbon_handle = None
            self._belief_cf_handle = None
            self._belief_label_handle = None
            vscene = ViserMujocoScene(server=self.server, mj_model=ev._expert.model, num_envs=1)
            vscene.update_from_mjdata(ev._expert.data)
            old_evaluator = self.evaluator
            self.evaluator = ev
            self.vscene = vscene
            if old_evaluator is not None:
                old_evaluator.close()
            self._cache_mj_handles()
            self._sync_ui_from_spec()

            self._register_click_handler()
            self.refresh_belief_view(redraw=False)
            self._draw_overlays()
            self._set_ann_readout("Click directly on the 50mL centrifuge tube in 3D to annotate.")
            self._set_status(
                f"Scene ready: {self.current_spec.scene_id} | props={len(self.current_spec.lab_props)} "
                f"| geoms={ev._expert.model.ngeom} | nq={ev._expert.model.nq} | rebuilds={self.rebuild_count}"
            )

    def process_ray_click(
        self,
        ray_origin: tuple[float, float, float],
        ray_direction: tuple[float, float, float],
        screen_pos: tuple[float, float] = (0.5, 0.5),
    ) -> dict[str, Any] | None:
        with self.lock:
            if self.evaluator is None:
                return None
            model = self.evaluator._expert.model
            data = self.evaluator._expert.data
            # Live tube base world coordinate from MuJoCo body pose
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "2/centrifuge_50ml_screw_body")
            tube_base = tuple(float(v) for v in data.xpos[bid]) if bid >= 0 else self.current_spec.source_pos_m

            geom_out = np.zeros((1, 1), dtype=np.int32)
            dist = mujoco.mj_ray(
                model,
                data,
                np.asarray(ray_origin, dtype=np.float64).reshape(3, 1),
                np.asarray(ray_direction, dtype=np.float64).reshape(3, 1),
                None,
                1,
                -1,
                geom_out,
            )
            mj_hit_name = "none"
            if dist >= 0 and int(geom_out[0, 0]) >= 0:
                gid = int(geom_out[0, 0])
                gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
                mj_hit_name = f"{gname or bname}"

            hit_cyl = intersect_ray_with_tube_cylinder(
                ray_origin,
                ray_direction,
                tube_base,
                self.current_spec.tube.radius_m,
                self.current_spec.tube.height_m,
            )
            hit_plane = intersect_ray_with_vertical_plane(ray_origin, ray_direction, tube_base)
            if hit_cyl is None or hit_plane is None:
                self._set_ann_readout(f"Missed 50mL tube cylinder (MuJoCo ray hit: `{mj_hit_name}`).")
                return None

            h_cyl_mm = (hit_cyl[2] - tube_base[2]) * 1000.0
            h_planar_mm = (hit_plane[2] - tube_base[2]) * 1000.0
            h_sys_mm = h_cyl_mm + self.current_spec.grounding.drift_offset_mm
            dst_proj = project_world_to_pixel(self.current_spec.target_pos_m, self.current_spec.camera)
            u_px = max(0.0, min(float(self.current_spec.camera.width_px), float(screen_pos[0]) * self.current_spec.camera.width_px))
            v_px = max(0.0, min(float(self.current_spec.camera.height_px), float(screen_pos[1]) * self.current_spec.camera.height_px))

            ann = {
                "source_mode": "mjviser_3d_studio",
                "u_px": round(u_px, 2),
                "v_px": round(v_px, 2),
                "hit_3d_m": [round(float(v), 5) for v in hit_cyl],
                "h_true_mm": round(h_cyl_mm, 3),
                "h_cylinder_mm": round(h_cyl_mm, 3),
                "h_planar_mm": round(h_planar_mm, 3),
                "h_sys_mm": round(h_sys_mm, 3),
                "mj_hit_name": mj_hit_name,
                "target_slot_px": [round(dst_proj[0], 2), round(dst_proj[1], 2)] if dst_proj else None,
                "scene_spec": copy.deepcopy(self.current_spec.to_dict()),
            }
            vision_text = ""
            if self.vision_model is not None and self.evaluator is not None:
                try:
                    v_pred = predict_rendered_click(
                        self.vision_model, self.evaluator, self.current_spec, hit_cyl, tube_base,
                    )
                    ann["vision_nn"] = v_pred
                    vision_text = (
                        f" | **NN:** `h_pred={v_pred['h_pred_mm']:.1f}±{v_pred['sigma_h_mm']:.1f} mm`, "
                        f"`p_drift={v_pred['p_drift']:.2f}`"
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    vision_text = f" | RGB grounding unavailable: {exc}"
            self.log_interaction_event("tube_click", ann)
            self.last_annotation = ann
            if self.grasp_h_sl is not None:
                prev_sync = self._syncing_ui
                self._syncing_ui = True
                try:
                    self.grasp_h_sl.value = round(max(20.0, min(140.0, h_cyl_mm)))
                finally:
                    self._syncing_ui = prev_sync
            self.refresh_belief_view(redraw=False)
            self._draw_overlays()
            self._set_ann_readout(
                f"**Tube Hit (`{mj_hit_name}`)**: `h_true={h_cyl_mm:.2f} mm` | "
                f"`h_planar={h_planar_mm:.2f} mm` (`bias {h_planar_mm - h_cyl_mm:+.2f} mm`) | "
                f"`h_sys={h_sys_mm:.2f} mm` (`drift {self.current_spec.grounding.drift_offset_mm:+.1f} mm`){vision_text}"
            )
            return ann

    def _build_gui(self, initial_preset: str) -> None:
        with self.server.gui.add_folder("1. AutoBio 3D Lab & Instruments"):
            self.preset_dd = self.server.gui.add_dropdown(
                "Preset Layout",
                options=list(self.presets.keys()),
                initial_value=initial_preset,
            )
            rand_btn = self.server.gui.add_button("Randomize Lab Scene")
            self.barrier_sl = self.server.gui.add_slider("Barrier Height (mm)", min=0, max=210, step=2, initial_value=164)
            self.friction_sl = self.server.gui.add_slider("Surface Friction mu", min=0.08, max=0.85, step=0.005, initial_value=0.14)
            self.mass_sl = self.server.gui.add_slider("Tube Mass Scale", min=1.0, max=8.0, step=0.5, initial_value=6.0)
            self.cryo_cb = self.server.gui.add_checkbox("Cryo Collar", initial_value=True)
            self.funnel_cb = self.server.gui.add_checkbox("Target Funnel Collar", initial_value=True)
            for pt in _PROP_TYPES_UI:
                self.prop_cbs[pt] = self.server.gui.add_checkbox(
                    str(AUTOBIO_LAB_PROP_CATALOG[pt]["label"]),
                    initial_value=False,
                )
            self.drift_dd = self.server.gui.add_dropdown(
                "Injected Grounding Drift",
                options=list(_DRIFT_OPTIONS.keys()),
                initial_value="Accurate (0.0 mm, PnP 1.5 px)",
            )
            self.gizmo_dd = self.server.gui.add_dropdown(
                "3D Gizmo Target",
                options=self._gizmo_options(),
                initial_value="Off",
            )
            rebuild_btn = self.server.gui.add_button("Apply Structural Changes (Add/Remove Props / Collars)", color="blue")

        with self.server.gui.add_folder("2. 7D Skill, World Model & Physics"):
            self.grasp_h_sl = self.server.gui.add_slider("grasp_height (mm)", min=20, max=140, step=1, initial_value=112)
            self.pre_place_sl = self.server.gui.add_slider("pre_place_h (mm)", min=30, max=220, step=2, initial_value=190)
            self.grip_w_sl = self.server.gui.add_slider("grip_width (mm)", min=12, max=55, step=1, initial_value=16)
            self.lift_spd_sl = self.server.gui.add_slider("lift_speed (m/s)", min=0.05, max=0.60, step=0.01, initial_value=0.15)
            self.ins_spd_sl = self.server.gui.add_slider("insert_speed (m/s)", min=0.02, max=0.45, step=0.01, initial_value=0.14)
            self.rel_h_sl = self.server.gui.add_slider("release_height (mm)", min=2, max=50, step=1, initial_value=6)
            wm_btn = self.server.gui.add_button("Query World Model")
            rollout_btn = self.server.gui.add_button("Run Real MuJoCo Rollout", color="green")
            bbo_btn = self.server.gui.add_button("Run 8-Trial Closed-Loop WM BBO Demo", color="orange")

        with self.server.gui.add_folder("3. Data Collection & Export (Stage II Isolated)"):
            save_scene_btn = self.server.gui.add_button("Save 3D Scene")
            save_ann_btn = self.server.gui.add_button("Save 3D Annotation")
            export_btn = self.server.gui.add_button("Capture EGL RGB + Export scene_spec.json")
            self.ann_md = self.server.gui.add_markdown("Click the 50mL tube in 3D to annotate grasp point.")
            self.status_md = self.server.gui.add_markdown("```\nInitializing...\n```")

        with self.server.gui.add_folder("4. Stage III: Agentic OOD Studio"):
            self.s3_participant_txt = self.server.gui.add_text("Participant / Operator ID", initial_value="pilot_operator")
            self.s3_preset_dd = self.server.gui.add_dropdown(
                "Stage III Scenario Preset",
                options=list(STAGE_III_DEMO_PRESETS.keys()),
                initial_value="Suite 1C: Negated Combined OOD (SemLang, H=0)",
            )
            load_s3_preset_btn = self.server.gui.add_button("Load Stage III OOD Scenario")
            self.s3_backend_dd = self.server.gui.add_dropdown(
                "Agent Backend",
                options=["Live Qwen (qwen38)", "Offline Rule / Regex Baseline"],
                initial_value="Live Qwen (qwen38)",
            )
            self.s3_mode_dd = self.server.gui.add_dropdown(
                "Closed-Loop Mode",
                options=[
                    "SemLang + Trust WM (H=0)",
                    "Spoken Conflict Verify (H=2)",
                    "OOD Impact Self-Rescue (H=0)",
                ],
                initial_value="SemLang + Trust WM (H=0)",
            )
            self.s3_budget_sl = self.server.gui.add_slider(
                "Stage III Budget (trials)", min=3, max=12, step=1, initial_value=8
            )
            self.s3_utterance_txt = self.server.gui.add_text(
                "Operator Utterance / Spoken Feedback",
                initial_value=str(STAGE_III_DEMO_PRESETS["Suite 1C: Negated Combined OOD (SemLang, H=0)"]["utterance"]),
            )
            compile_s3_btn = self.server.gui.add_button("Compile SemLang -> 7D Prior & Trust", color="blue")
            run_s3_btn = self.server.gui.add_button("Run Stage III Closed-Loop Demo", color="green")
            self.s3_md = self.server.gui.add_markdown("Stage III idle. Load a scenario or enter natural language above.")

        with self.server.gui.add_folder("5. Human-Readable Belief View", expand_by_default=True):
            self.belief_cb = self.server.gui.add_checkbox("Belief View Overlay", initial_value=True)
            self.belief_contact_dd = self.server.gui.add_dropdown(
                "Contact Mode Pref",
                options=("any", "body_only"),
                initial_value="any",
            )
            apply_realign_btn = self.server.gui.add_button("Apply Recommended REALIGN", color="cyan")
            apply_repick_btn = self.server.gui.add_button("Apply Recommended REPICK", color="green")
            self.belief_md = self.server.gui.add_markdown("Belief View loading...")

        self._sync_ui_from_spec()

        @load_s3_preset_btn.on_click
        def _(_) -> None:
            self.apply_stage_iii_preset(self.s3_preset_dd.value)

        @compile_s3_btn.on_click
        def _(_) -> None:
            try:
                self.compile_semlang_utterance(self.s3_utterance_txt.value, backend=self.s3_backend_dd.value)
            except Exception as exc:
                self._set_s3_readout(f"Compilation failed: {exc}")

        @run_s3_btn.on_click
        def _(_) -> None:
            if not self._stage_iii_run_lock.acquire(blocking=False):
                return
            run_s3_btn.disabled = True
            self._set_s3_readout("Running Stage III physics trials…")
            try:
                self.run_stage_iii_demo(mode=self.s3_mode_dd.value, utterance=self.s3_utterance_txt.value,
                                        backend=self.s3_backend_dd.value, budget=int(self.s3_budget_sl.value))
            except Exception as exc:
                self._set_s3_readout(f"Episode failed: {exc}")
            finally:
                run_s3_btn.disabled = False
                self._stage_iii_run_lock.release()

        @self.preset_dd.on_update
        def _(_) -> None:
            if self._syncing_ui:
                return
            with self.lock:
                self.current_spec = copy.deepcopy(self.presets[self.preset_dd.value])
                self._sync_ui_from_spec()
                self.rebuild_scene()

        @rand_btn.on_click
        def _(_) -> None:
            with self.lock:
                sidx = self._rng.randint(100, 9999)
                spec = sample_virtual_scene_spec("studio_manual", self._rng, scene_idx=sidx, env_seed=0)
                spec.scene_id = f"viser_rand_{sidx}"
                self.current_spec = spec
                self._sync_ui_from_spec()
                self.rebuild_scene()

        @self.gizmo_dd.on_update
        def _(_) -> None:
            if self._syncing_ui:
                return
            with self.lock:
                self._update_gizmo()

        @self.barrier_sl.on_update
        def _(_) -> None:
            if self._syncing_ui:
                return
            self.update_barrier_height_in_place(float(self.barrier_sl.value) / 1000.0)
            with self.lock:
                self.refresh_belief_view()

        for sl in (self.friction_sl, self.mass_sl):
            @sl.on_update
            def _(_) -> None:
                if self._syncing_ui:
                    return
                self.update_tube_physics_in_place()
                with self.lock:
                    self.refresh_belief_view()

        @self.drift_dd.on_update
        def _(_) -> None:
            if self._syncing_ui:
                return
            self.update_grounding_in_place()
            with self.lock:
                self.refresh_belief_view()

        @rebuild_btn.on_click
        def _(_) -> None:
            with self.lock:
                self._pull_ui_into_spec()
                self.rebuild_scene()

        for sl in (self.grasp_h_sl, self.pre_place_sl, self.grip_w_sl, self.lift_spd_sl, self.ins_spd_sl, self.rel_h_sl):
            @sl.on_update
            def _(_) -> None:
                if self._syncing_ui:
                    return
                with self.lock:
                    if self.evaluator is not None:
                        self.refresh_belief_view()

        @self.belief_cb.on_update
        def _(_) -> None:
            with self.lock:
                self.belief_view_enabled = bool(self.belief_cb.value)
                self.log_interaction_event("belief_view_toggle", {"enabled": self.belief_view_enabled})
                if self.evaluator is not None:
                    self._draw_overlays()

        @self.belief_contact_dd.on_update
        def _(_) -> None:
            if self._syncing_ui:
                return
            with self.lock:
                self.contact_mode_pref = str(self.belief_contact_dd.value)
                self.log_interaction_event("belief_contact_mode", {"contact_mode_pref": self.contact_mode_pref})
                if self.evaluator is not None:
                    self.refresh_belief_view()

        @apply_realign_btn.on_click
        def _(_) -> None:
            with self.lock:
                if self.evaluator is not None:
                    self.apply_belief_counterfactual("realign")

        @apply_repick_btn.on_click
        def _(_) -> None:
            with self.lock:
                if self.evaluator is not None:
                    self.apply_belief_counterfactual("repick")

        @wm_btn.on_click
        def _(_) -> None:
            with self.lock:
                self._pull_ui_into_spec()
                params = self._current_skill_params()
                out = predict_studio3d_world_model(
                    {"scene_spec": self.current_spec.to_dict(), "params": params.to_dict()},
                    studio3d_dir=self.studio3d_dir,
                )
                self._set_status(json.dumps(out, indent=2))

        @rollout_btn.on_click
        def _(_) -> None:
            with self.lock:
                self._pull_ui_into_spec()
                if self.evaluator is None or self.vscene is None:
                    self.rebuild_scene()
                assert self.evaluator is not None and self.vscene is not None
                params = self._current_skill_params()
                ctx = (
                    AUTOBIO_HARD_7D_TASK_CONTEXT
                    if self.current_spec.variant == "cluttered_wet"
                    else AUTOBIO_7D_TASK_CONTEXT
                )
                res = self.evaluator.evaluate(ctx, params, is_verification=False)
                self.vscene.update_from_mjdata(self.evaluator._expert.data)
                summary = {
                    "success": res.success,
                    "failed_stage": res.failed_stage.value if res.failed_stage else None,
                    "objective_score": round(float(res.objective_score), 4),
                    "stage_margins": {k.value: round(float(v), 4) for k, v in res.stage_margins.items()},
                    "sim_ms": round(float(res.sim_ms), 1),
                    "runtime_error": res.runtime_error,
                    "telemetry_scalars": (self.evaluator.last_telemetry or {}).get("scalars"),
                }
                self._set_status(json.dumps(summary, indent=2))

        @bbo_btn.on_click
        def _(_) -> None:
            with self.lock:
                self._pull_ui_into_spec()
                if self.evaluator is None or self.vscene is None:
                    self.rebuild_scene()
                assert self.evaluator is not None and self.vscene is not None
                wm_ckpt = self.studio3d_dir / "models" / "stage_wm_portable.json"
                wm = PortableStageWorldModel.from_json_file(wm_ckpt) if wm_ckpt.is_file() else None
                var = "cluttered_wet" if self.current_spec.variant == "cluttered_wet" else "nominal"
                ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if var == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT
                oracle = AutoBioWebARHumanOracle(regime="misleading", seed=0, variant=var)
                hints, _, _ = oracle.initial_hints(ctx)
                ep = run_world_model_guided_episode(
                    evaluator=self.evaluator,
                    ctx=ctx,
                    scene_spec=self.current_spec,
                    oracle=AutoBioWebARHumanOracle(regime="misleading", seed=0, variant=var),
                    initial_hints=hints,
                    residual_mm=None,
                    wm=wm,
                    arbiter_mode="rule_wm",
                    budget=8,
                    human_budget=2,
                    seed=0,
                )
                best_t = next((tr for tr in ep["trials"] if tr["success"]), ep["trials"][-1])
                self.evaluator.evaluate(ctx, SkillParams.from_dict(best_t["params"]), is_verification=False)
                self.vscene.update_from_mjdata(self.evaluator._expert.data)
                compact = {
                    "final_success": ep["final_success"],
                    "first_success_trial": ep["first_success_trial"],
                    "best_feasible_objective": ep["best_feasible_objective"],
                    "realign_calls": ep["realign_calls"],
                    "repick_calls": ep["repick_calls"],
                    "wm_surprise_flags": ep["wm_surprise_flags"],
                    "trials": [
                        {
                            "t": tr["trial_index"],
                            "op": tr["recovery_op"],
                            "ok": tr["success"],
                            "fail": tr["failed_stage"],
                            "surprise": (tr.get("wm_surprise") or {}).get("cues", []),
                        }
                        for tr in ep["trials"]
                    ],
                }
                self._set_status(json.dumps(compact, indent=2))

        @save_scene_btn.on_click
        def _(_) -> None:
            with self.lock:
                self._pull_ui_into_spec()
                out = record_studio3d_scene(self.current_spec.to_dict(), studio3d_dir=self.studio3d_dir)
                self._set_status(json.dumps(out, indent=2))

        @save_ann_btn.on_click
        def _(_) -> None:
            if self.last_annotation is None:
                self._set_status("Click the 50mL centrifuge tube in 3D first.")
                return
            out = record_studio3d_annotation(self.last_annotation, studio3d_dir=self.studio3d_dir)
            self._set_status(json.dumps(out, indent=2))

        @export_btn.on_click
        def _(_) -> None:
            with self.lock:
                self._pull_ui_into_spec()
                if self.evaluator is None:
                    self.rebuild_scene()
                assert self.evaluator is not None
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                exp_dir = self.studio3d_dir / "manual_exports"
                exp_dir.mkdir(parents=True, exist_ok=True)
                spec_path = exp_dir / f"{self.current_spec.scene_id}_{stamp}_spec.json"
                spec_path.write_text(json.dumps(self.current_spec.to_dict(), indent=2), encoding="utf-8")
                rgb = render_virtual_scene_rgb(self.evaluator, self.current_spec)
                img_path = _save_snapshot_image(rgb, exp_dir / f"{self.current_spec.scene_id}_{stamp}_rgb")
                self._set_status(
                    json.dumps({"status": "ok", "spec_path": str(spec_path), "rgb_path": str(img_path)}, indent=2)
                )


def run_smoke(autobio_dir: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir).resolve()
        port = _find_free_port("127.0.0.1")
        studio = ViserLabStudio(
            host="127.0.0.1",
            port=port,
            preset_key="bio_lab_cluttered_s0",
            autobio_dir=autobio_dir,
            studio3d_dir=tmp,
            stage_iii_dir=tmp,
            bind_gui=True,
        )
        try:
            assert studio.evaluator is not None and studio.vscene is not None
            assert studio.rebuild_count == 1
            # Test instant in-place position/height/physics edits (ZERO full-scene rebuilds!)
            t_ip0 = time.perf_counter()
            assert studio.move_barrier_in_place(0.295, 0.025)
            assert studio.update_barrier_height_in_place(0.120)
            assert studio.move_lab_prop_in_place(0, 0.14, -0.42, yaw_deg=45.0)
            studio.update_tube_physics_in_place()
            in_place_ms = round((time.perf_counter() - t_ip0) * 1000.0, 2)
            assert studio.rebuild_count == 1, f"Expected 1 rebuild, got {studio.rebuild_count}"

            # Verify moved prop/barrier persist across expert.reset(seed=0)
            studio.evaluator._expert.reset(seed=0)
            m = studio.evaluator._expert.model
            d = studio.evaluator._expert.data
            p0_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lab_prop_0_mini_centrifuge/body")
            bar_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bench_barrier_body")
            assert p0_bid >= 0 and bar_bid >= 0
            assert abs(float(d.xpos[bar_bid][0]) - 0.295) < 1e-4
            assert abs(float(d.xpos[p0_bid][0]) - 0.14) < 0.02

            # Synthetic camera ray aiming directly at z = tube_base_z + 0.098 m front surface
            sx, sy, sz = studio.current_spec.source_pos_m
            r_m = studio.current_spec.tube.radius_m
            ray_orig = (sx + 0.70, sy - 0.12, sz + 0.18)
            target_pt = (sx + r_m, sy, sz + 0.098)
            dvec = (target_pt[0] - ray_orig[0], target_pt[1] - ray_orig[1], target_pt[2] - ray_orig[2])
            dn = math.sqrt(sum(v * v for v in dvec))
            ray_dir = (dvec[0] / dn, dvec[1] / dn, dvec[2] / dn)

            ann = studio.process_ray_click(ray_orig, ray_dir, (0.48, 0.52))
            if ann is None or abs(float(ann["h_cylinder_mm"]) - 98.0) > 0.2:
                raise AssertionError(f"Unexpected synthetic ray click result: {ann}")

            saved_scene = record_studio3d_scene(studio.current_spec.to_dict(), studio3d_dir=tmp)
            saved_ann = record_studio3d_annotation(ann, studio3d_dir=tmp)
            wm_res = predict_studio3d_world_model(
                {"scene_spec": studio.current_spec.to_dict(), "params": {"grasp_height": 0.098}},
                studio3d_dir=tmp,
            )
            rgb = render_virtual_scene_rgb(studio.evaluator, studio.current_spec)
            img_path = _save_snapshot_image(rgb, tmp / "smoke_rgb")
            trained_wm_status = "missing"
            if (DEFAULT_STUDIO3D_DIR / "models" / "stage_wm_portable.json").is_file():
                trained_wm_res = predict_studio3d_world_model(
                    {"scene_spec": studio.current_spec.to_dict(), "params": {"grasp_height": 0.110}},
                    studio3d_dir=DEFAULT_STUDIO3D_DIR,
                )
                trained_wm_status = trained_wm_res["status"]
            trained_vis_pred: dict[str, Any] | None = None
            vis_npz = DEFAULT_STUDIO3D_DIR / "models" / "vision_grounding_portable.npz"
            if vis_npz.is_file():
                trained_vis_pred = PortableVisionGroundingModel.from_npz_file(vis_npz).predict(
                    rgb,
                    {
                        "u_norm": ann["u_px"] / max(1.0, float(studio.current_spec.camera.width_px)),
                        "v_norm": ann["v_px"] / max(1.0, float(studio.current_spec.camera.height_px)),
                        "pnp_reproj_err_px": 1.5,
                        "cam_elev_deg": 30.0,
                        "cam_fovy_deg": studio.current_spec.camera.fovy_deg,
                        "h_sys_mm": ann["h_sys_mm"],
                    },
                )

            # Offline mock Stage III UI + SemLang + closed-loop replay + trust-label clearing check
            def _smoke_semlang_transport(
                _url: str, _body: dict[str, Any], _hdrs: dict[str, str], _timeout: float
            ) -> dict[str, Any]:
                return {
                    "usage": {"prompt_tokens": 120, "completion_tokens": 48},
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {
                                        "interpreted_conditions": "19cm wall + tight grip + slow lift",
                                        "stage_hints": [
                                            {
                                                "target_stage": "transport",
                                                "prior_center_updates": [{"param": "pre_place_height", "value": 0.208}],
                                                "hard_bounds": [{"param": "pre_place_height", "low": 0.195, "high": 0.220}],
                                                "confidence": 0.92,
                                                "transfer_scope": "clearance_dependent",
                                            }
                                        ],
                                        "wm_stage_trust": {"grasp": 0.85, "lift": 0.25, "transport": 0.20, "insert": 0.90},
                                        "rationale": "Negated low clearance compiled safely.",
                                    }
                                )
                            },
                        }
                    ],
                }

            studio.apply_stage_iii_preset("Suite 1C: Negated Combined OOD (SemLang, H=0)")
            assert abs(studio.current_spec.barrier.height_m - 0.190) < 1e-6
            assert abs(studio.current_spec.tube.friction - 0.105) < 1e-6
            sem_out = studio.compile_semlang_utterance(
                str(studio.s3_utterance_txt.value),
                backend="qwen",
                transport=_smoke_semlang_transport,
            )
            assert sem_out["wm_stage_trust"]["transport"] <= 0.25
            assert "pre_place_height" in sem_out["hard_bounds"]
            assert studio._trust_label_handle is not None

            wm_ckpt = DEFAULT_STUDIO3D_DIR / "models" / "stage_wm_portable.json"
            s3_demo_trials = 0
            if wm_ckpt.is_file():
                ep = studio.run_stage_iii_demo(
                    mode="qwen_semlang_wm",
                    utterance=str(studio.s3_utterance_txt.value),
                    backend="qwen",
                    budget=2,
                    seed=0,
                    transport=_smoke_semlang_transport,
                    wm_path=wm_ckpt,
                    replay_sleep=False,
                )
                assert len(ep["trials"]) == 2
                assert ep["runtime_error_count"] == 0
                s3_demo_trials = len(ep["trials"])

            studio.apply_stage_iii_preset("Custom (Current Scene)")
            assert studio._trust_label_handle is None

            assert studio.last_belief_view is not None
            assert len(studio.last_belief_view["height_ribbon"]) == 15
            assert studio._belief_ribbon_handle is not None
            studio.belief_view_enabled = False
            studio._draw_overlays()
            assert studio._belief_ribbon_handle is None
            assert studio._belief_cf_handle is None
            assert studio._belief_label_handle is None
            studio.belief_view_enabled = True
            studio._draw_overlays()
            assert studio._belief_ribbon_handle is not None
            bv_after = studio.apply_belief_counterfactual("repick")
            assert bv_after is not None and len(bv_after["height_ribbon"]) == 15
            assert studio._belief_ribbon_handle is not None

            studio.current_spec.grounding.drift_offset_mm = 26.0
            studio.current_spec.grounding.pnp_reproj_err_px = 1.6
            studio.current_spec.grounding.is_low_residual_fn = True
            bv_drifted = studio.refresh_belief_view(last_surprise={"drift_suspected_by_wm": True})
            assert bv_drifted["recommended_action"] == "REALIGN"
            bv_realigned = studio.apply_belief_counterfactual("realign")
            assert bv_realigned is not None
            assert studio.current_spec.grounding.drift_offset_mm == 0.0
            assert studio.drift_dd.value == "Accurate (0.0 mm, PnP 1.5 px)"

            session_log = tmp / "interactive_sessions" / "viser_studio_sessions.jsonl"
            session_lines = [ln for ln in session_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(session_lines) >= 5
            assert any("belief_decision_repick" in ln for ln in session_lines)
            assert any("belief_decision_realign" in ln for ln in session_lines)

            return {
                "ok": True,
                "port": port,
                "preset": studio.current_spec.scene_id,
                "rebuild_count": studio.rebuild_count,
                "in_place_move_ms": in_place_ms,
                "moved_barrier_pos": [round(float(v), 4) for v in d.xpos[bar_bid]],
                "moved_prop0_pos": [round(float(v), 4) for v in d.xpos[p0_bid]],
                "lab_props_count": len(studio.current_spec.lab_props),
                "model_ngeom": int(studio.evaluator._expert.model.ngeom),
                "model_nq": int(studio.evaluator._expert.model.nq),
                "h_cylinder_mm": ann["h_cylinder_mm"],
                "h_planar_mm": ann["h_planar_mm"],
                "mj_hit_name": ann["mj_hit_name"],
                "scene_status": saved_scene["status"],
                "ann_status": saved_ann["status"],
                "wm_status": wm_res["status"],
                "trained_wm_status": trained_wm_status,
                "trained_vision_pred": trained_vis_pred,
                "stage_iii_semlang_ok": True,
                "stage_iii_demo_trials": s3_demo_trials,
                "stage_iii_session_log_count": len(session_lines),
                "egl_rgb_shape": list(rgb.shape),
                "egl_snapshot": img_path.name,
            }
        finally:
            studio.server.stop()
            if studio.evaluator is not None:
                studio.evaluator.close()


def run_stage_iii_smoke(
    case: str, autobio_dir: Path, studio3d_dir: Path, log_dir: Path
) -> dict[str, Any]:
    """Exercise one Studio episode against the configured live backend."""
    import resource

    started = time.monotonic()
    port = _find_free_port()
    preset = STAGE_III_SMOKE_PRESETS[case]
    studio = ViserLabStudio(
        port=port,
        preset_key="multilayout_slot1",
        autobio_dir=autobio_dir,
        studio3d_dir=studio3d_dir,
        stage_iii_dir=log_dir,
    )
    try:
        with urlopen(f"http://127.0.0.1:{studio.server.get_port()}/", timeout=5) as ui:
            ui_status = ui.status
        studio.s3_participant_txt.value = "automated_smoke"
        cfg = studio.apply_stage_iii_preset(preset)
        sx, sy, sz = studio.current_spec.source_pos_m
        ray_origin = (sx + 0.70, sy - 0.12, sz + 0.18)
        point = (sx + studio.current_spec.tube.radius_m, sy, sz + 0.112)
        direction = np.asarray(point) - np.asarray(ray_origin)
        direction /= np.linalg.norm(direction)
        annotation = studio.process_ray_click(ray_origin, tuple(direction))
        if annotation is None:
            raise RuntimeError("The scripted smoke-test ray missed the tube")
        summary: dict[str, Any] = {
            "case": case,
            "preset": preset,
            "ui_http_status": ui_status,
            "session_id": studio.session_id,
            "click_annotation": annotation,
        }
        if case == "semlang":
            compilation = studio.compile_semlang_utterance(cfg["utterance"])
            summary["compilation"] = compilation
            if compilation["used_fallback"]:
                summary["blocked"] = compilation["rationale"]

        if "blocked" not in summary:
            episode = studio.run_stage_iii_demo(mode=cfg["mode"], utterance=cfg["utterance"])
            stats = episode["llm_stats"]
            used_live_model = stats["calls"] > 0 and not any(
                stats[key] for key in ("fallback_count", "api_error_count", "downgrade_count")
            )
            summary.update(
                ok=ui_status == 200 and used_live_model and episode["runtime_error_count"] == 0,
                live_model_exercised=used_live_model,
                episode=episode,
            )
        else:
            summary["ok"] = False
    finally:
        studio.server.stop()
        if studio.evaluator is not None:
            studio.evaluator.close()

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib_divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    summary.update(
        wall_sec=round(time.monotonic() - started, 2),
        peak_rss_mib=round(peak_rss / mib_divisor, 1),
        jsonl=str(log_dir / "interactive_sessions" / "viser_studio_sessions.jsonl"),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch mjviser + viser AutoBio Real-CAD 3D Studio.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--preset", default="bio_lab_cluttered_s0")
    parser.add_argument("--autobio-dir", type=Path, default=DEFAULT_AUTOBIO_DIR)
    parser.add_argument("--studio3d-dir", type=Path, default=DEFAULT_STUDIO3D_DIR)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--smoke", action="store_true", help="Run headless verification and exit")
    checks.add_argument(
        "--stage-iii-smoke", choices=STAGE_III_SMOKE_PRESETS, help="Run one live-Qwen Stage III case and exit"
    )
    parser.add_argument("--stage-iii-dir", type=Path, help="Directory for Stage III session logs")
    args = parser.parse_args()

    if args.smoke:
        summary = run_smoke(args.autobio_dir.resolve())
        print(json.dumps(summary, indent=2))
        return
    if args.stage_iii_smoke:
        log_dir = (args.stage_iii_dir or DEFAULT_STAGE_III_DIR / "smoke_runs").resolve()
        summary = run_stage_iii_smoke(args.stage_iii_smoke, args.autobio_dir, args.studio3d_dir, log_dir)
        print(json.dumps(summary, indent=2))
        raise SystemExit(0 if summary["ok"] else 1)

    studio = ViserLabStudio(
        host=args.host,
        port=args.port,
        preset_key=args.preset,
        autobio_dir=args.autobio_dir,
        studio3d_dir=args.studio3d_dir,
        stage_iii_dir=args.stage_iii_dir or DEFAULT_STAGE_III_DIR,
        bind_gui=True,
    )
    print(f"AutoBio Real-CAD 3D Studio running at http://{args.host}:{args.port}")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        studio.server.stop()
        if studio.evaluator is not None:
            studio.evaluator.close()


if __name__ == "__main__":
    main()
