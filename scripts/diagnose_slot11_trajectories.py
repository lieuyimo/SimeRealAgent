"""Diagnose held-out env_seed=11 transport-to-insert failure coupling in AutoBio MuJoCo 3.3.0.

Re-runs exact selected trials from experiments/remote_webar4070_v2/autobio_exp_a_trials.jsonl
at 50 Hz step logging: gripper/tube pose, in-hand vertical sag & slip, tilt, and mj_contactForce
(gripper, bench barrier wall, rack/collar contacts) without mutating upstream AutoBio XMLs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_bbo import AUTOBIO_HARD_7D_TASK_CONTEXT, SkillParams, StageName  # noqa: E402
from webar_bbo.autobio_evaluator import (  # noqa: E402
    _apply_wet_heavy_tube_physics,
    _configure_cluttered_wet_spec,
    _tilt_deg_from_quat,
)


AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
DEFAULT_TRIALS_PATH = REPO_ROOT / "experiments" / "remote_webar4070_v2" / "autobio_exp_a_trials.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "slot11_diagnostics"


def _classify_other_contact(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("2f85", "pad", "follower", "driver", "coupler", "spring_link", "base_mount")):
        return "gripper"
    if "bench_barrier_wall" in low:
        return "barrier"
    if any(k in low for k in ("cryo_collar", "target_collar", "rack")):
        return "rack"
    return "other"


def _load_target_cases(trials_path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in trials_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    targets = [
        ("misleading_t1_transport_fail", "misleading", 1),
        ("misleading_t4_insert_fail", "misleading", 4),
        ("misleading_t8_insert_fail", "misleading", 8),
        ("noisy_t8_success_ref", "noisy_oblique", 8),
    ]
    cases: list[dict[str, Any]] = []
    for case_id, regime, trial_idx in targets:
        matches = [
            r
            for r in rows
            if r.get("benchmark_block") == "multi_layout"
            and r.get("benchmark_label") == "MULTI_FULL_AGENTIC_WEBAR_BBO"
            and int(r.get("benchmark_env_seed", -1)) == 11
            and r.get("benchmark_regime") == regime
            and int(r.get("trial_index", -1)) == trial_idx
        ]
        if not matches:
            raise FileNotFoundError(
                f"Could not find env_seed=11 regime={regime} trial={trial_idx} in {trials_path}"
            )
        rec = matches[0]
        cases.append(
            {
                "case_id": case_id,
                "regime": regime,
                "trial_index": trial_idx,
                "recorded_eval": rec["eval_result"],
                "params": rec["params"],
            }
        )
    return cases


def run_slot11_diagnostics(
    trials_path: Path = DEFAULT_TRIALS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    trials_path = trials_path.resolve()
    out_dir = out_dir.resolve()
    cases = _load_target_cases(trials_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    old_cwd = Path.cwd()
    if str(AUTOBIO_DIR) not in sys.path:
        sys.path.insert(0, str(AUTOBIO_DIR))
    os.chdir(AUTOBIO_DIR)
    try:
        import mujoco  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        from kinematics import Pose  # type: ignore[import-not-found]
        from topp import Topp  # type: ignore[import-not-found]
        import transfer_centrifuge_tube as tct  # type: ignore[import-not-found]

        spec = tct.Insert.load()
        probe = tct.Insert(tct.Insert.load())
        probe.reset(seed=11)
        sp = probe.object.get_body_pose(probe.data).pos
        ep = probe.tube_end_pos
        _configure_cluttered_wet_spec(
            spec,
            mujoco,
            wall_x=0.300,
            source_xy=(float(sp[0]), float(sp[1])),
            target_xy=(float(ep[0]), float(ep[1])),
            include_target_collar=False,
        )

        class InstrumentedExpert(tct.Insert.Expert):
            def __init__(self, compiled_spec: Any) -> None:
                super().__init__(compiled_spec)
                self._tube_z_dof = self.model.joint("centrifuge_50ml_screw_body").dofadr.item() + 2
                self.trace: list[dict[str, Any]] = []
                self.cur_stage = "init"
                self._step_counter = 0
                self._pinch_eef_pos: Any = None
                self._pinch_body_pos: Any = None
                self._f6 = np.zeros(6, dtype=np.float64)

            def reset_trace(self) -> None:
                self.trace = []
                self.cur_stage = "init"
                self._step_counter = 0
                self._pinch_eef_pos = None
                self._pinch_body_pos = None

            def anchor_pinch(self) -> None:
                self._pinch_eef_pos = self.arm.get_site_pose(self.data).pos.copy()
                self._pinch_body_pos = self.object.get_body_pose(self.data).pos.copy()

            def _record_step(self) -> None:
                arm_p = self.arm.get_site_pose(self.data).pos
                body = self.object.get_body_pose(self.data)
                tilt_deg = _tilt_deg_from_quat(body.quat)
                vz = float(self.data.qvel[self._tube_z_dof])

                slip_mm = 0.0
                z_sag_mm = 0.0
                if self._pinch_eef_pos is not None and self._pinch_body_pos is not None:
                    rel_now = body.pos - arm_p
                    rel_init = self._pinch_body_pos - self._pinch_eef_pos
                    slip_mm = float(np.linalg.norm(rel_now - rel_init) * 1000.0)
                    # Positive z_sag_mm means tube slipped downward relative to gripper
                    z_sag_mm = float(((arm_p[2] - self._pinch_eef_pos[2]) - (body.pos[2] - self._pinch_body_pos[2])) * 1000.0)

                g_norm = 0.0
                g_tang = 0.0
                b_force = 0.0
                r_force = 0.0
                n_tube_con = 0
                for ci in range(self.data.ncon):
                    con = self.data.contact[ci]
                    b1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[con.geom1]) or ""
                    b2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[con.geom2]) or ""
                    g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                    g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                    t1 = "centrifuge_50ml" in b1 or "centrifuge_50ml" in g1
                    t2 = "centrifuge_50ml" in b2 or "centrifuge_50ml" in g2
                    if t1 == t2:
                        continue
                    n_tube_con += 1
                    mujoco.mj_contactForce(self.model, self.data, ci, self._f6)
                    fn = abs(float(self._f6[0]))
                    ft = float(math.hypot(self._f6[1], self._f6[2]))
                    other = f"{g2}|{b2}" if t1 else f"{g1}|{b1}"
                    kind = _classify_other_contact(other)
                    if kind == "gripper":
                        g_norm += fn
                        g_tang += ft
                    elif kind == "barrier":
                        b_force += math.hypot(fn, ft)
                    elif kind == "rack":
                        r_force += math.hypot(fn, ft)

                horiz_err_target_mm = float(np.linalg.norm(body.pos[:2] - self.tube_end_pos[:2]) * 1000.0)
                self.trace.append(
                    {
                        "sim_time_sec": round(float(self.data.time), 4),
                        "stage": self.cur_stage,
                        "eef_z_mm": round(float(arm_p[2]) * 1000.0, 2),
                        "tube_x_mm": round(float(body.pos[0]) * 1000.0, 2),
                        "tube_y_mm": round(float(body.pos[1]) * 1000.0, 2),
                        "tube_z_mm": round(float(body.pos[2]) * 1000.0, 2),
                        "tube_tilt_deg": round(tilt_deg, 3),
                        "tube_vz_mps": round(vz, 4),
                        "in_hand_slip_mm": round(slip_mm, 3),
                        "in_hand_z_sag_mm": round(z_sag_mm, 3),
                        "horiz_err_to_target_mm": round(horiz_err_target_mm, 2),
                        "gripper_normal_N": round(g_norm, 3),
                        "gripper_tangent_N": round(g_tang, 3),
                        "barrier_contact_N": round(b_force, 3),
                        "rack_contact_N": round(r_force, 3),
                        "n_tube_contacts": n_tube_con,
                    }
                )

            def step_and_log(self, info: dict) -> None:
                super().step_and_log(info)
                if self._step_counter % 10 == 0:
                    self._record_step()
                self._step_counter += 1

            def _follow(self, planner: Any, path: list[Any]) -> None:
                traj = planner.jnt_traj(path)
                num_steps = int((traj.duration + 0.15) / self.dt)
                for step in range(num_steps):
                    if step % self.period == 0:
                        self.data.ctrl[self.arm.act_span] = planner.query(traj, step * self.dt)
                    self.step_and_log({})

            def run_full_diagnostic(self, params: SkillParams) -> dict[str, Any]:
                self.arm.ik.initial_qpos = self.data.qpos[self.arm.jnt_span]
                start_body_pos = self.object.get_body_pose(self.data).pos.copy()
                start_cap_pos = self.object.get_cap_pose(self.data).pos.copy()
                vanilla_pose = self.object.get_end_effector_pose(self.data)

                target_grasp_z = float(start_body_pos[2]) + float(params.grasp_height)
                pre_z = target_grasp_z + float(params.approach_offset)
                eef_pose = Pose(
                    pos=np.array([start_cap_pos[0], start_cap_pos[1], target_grasp_z], dtype=np.float64),
                    quat=vanilla_pose.quat.copy(),
                )
                eef_pre = Pose(
                    pos=np.array([start_cap_pos[0], start_cap_pos[1], pre_z], dtype=np.float64),
                    quat=vanilla_pose.quat.copy(),
                )
                lift_planner = Topp(
                    dof=self.arm.dof,
                    qc_vel=0.25 + 2.8 * float(params.lift_speed),
                    qc_acc=0.25 + 4.0 * float(params.lift_speed),
                    ik=self.arm.ik.solve,
                )
                insert_planner = Topp(
                    dof=self.arm.dof,
                    qc_vel=0.20 + 2.5 * float(params.insert_speed),
                    qc_acc=0.20 + 3.0 * float(params.insert_speed),
                    ik=self.arm.ik.solve,
                )
                grip_ctrl = float(max(0.0, min(255.0, (0.085 - float(params.grip_width)) / 0.085 * 255.0)))

                self.cur_stage = "grasp"
                self.gripper_control(0.0)
                cur = self.arm.get_site_pose(self.data)
                self.path_follow(self.interpolate(cur, eef_pre, 5))
                self.path_follow(self.interpolate(eef_pre, eef_pose, 10))
                self.gripper_control(grip_ctrl)
                self.anchor_pinch()

                cur = self.arm.get_site_pose(self.data)
                grasp_pinch_z = float(cur.pos[2])
                term_pose = Pose(pos=cur.pos + np.array([0.0, 0.0, float(params.pre_place_height)]), quat=cur.quat)
                self.cur_stage = "lift"
                self._follow(lift_planner, self.interpolate(cur, term_pose, 20))

                self.cur_stage = "transport"
                cur = self.arm.get_site_pose(self.data)
                pre_end = self.tube_end_pos.copy()
                pre_end[2] = cur.pos[2]
                pre_end_pose = Pose(pos=pre_end, quat=cur.quat)
                self._follow(lift_planner, self.interpolate(cur, pre_end_pose, 20))

                self.cur_stage = "insert"
                end_pos = self.arm.get_site_pose(self.data).pos.copy()
                end_pos[2] = grasp_pinch_z + float(params.release_height)
                end_pose = Pose(pos=end_pos, quat=self.arm.get_site_pose(self.data).quat)
                self._follow(insert_planner, self.interpolate(pre_end_pose, end_pose, 20))

                self.cur_stage = "release"
                self.data.ctrl[self.arm.gripper_id] = 0.0
                for _ in range(200):
                    self.step_and_log({})

                cur = self.arm.get_site_pose(self.data)
                self.cur_stage = "retract"
                self.path_follow(self.interpolate(cur, Pose(pos=cur.pos + np.array([0.0, 0.0, 0.10]), quat=cur.quat), 20))
                final_b = self.object.get_body_pose(self.data)
                return {
                    "check_pass": bool(self.check()),
                    "final_horiz_err_mm": round(float(np.linalg.norm(final_b.pos[:2] - self.tube_end_pos[:2]) * 1000.0), 3),
                    "final_tilt_deg": round(_tilt_deg_from_quat(final_b.quat), 3),
                }

        expert = InstrumentedExpert(spec)
        _apply_wet_heavy_tube_physics(expert.model, mujoco)

        case_summaries: list[dict[str, Any]] = []
        all_traces: dict[str, list[dict[str, Any]]] = {}
        traj_jsonl = out_dir / "slot11_trajectories.jsonl"
        with traj_jsonl.open("w", encoding="utf-8") as f_jsonl:
            for c in cases:
                expert.reset(seed=11)
                expert.reset_trace()
                outcome = expert.run_full_diagnostic(SkillParams.from_dict(c["params"]))
                trace = expert.trace
                all_traces[c["case_id"]] = trace

                csv_path = out_dir / f"{c['case_id']}_50hz.csv"
                with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
                    w = csv.DictWriter(f_csv, fieldnames=list(trace[0].keys()))
                    w.writeheader()
                    w.writerows(trace)
                for pt in trace:
                    f_jsonl.write(json.dumps({"case_id": c["case_id"], **pt}) + "\n")

                def _stage_stats(stage_name: str) -> dict[str, Any]:
                    sub = [p for p in trace if p["stage"] == stage_name]
                    if not sub:
                        return {}
                    return {
                        "samples": len(sub),
                        "end_slip_mm": sub[-1]["in_hand_slip_mm"],
                        "end_z_sag_mm": sub[-1]["in_hand_z_sag_mm"],
                        "max_tilt_deg": max(p["tube_tilt_deg"] for p in sub),
                        "peak_gripper_normal_N": max(p["gripper_normal_N"] for p in sub),
                        "peak_gripper_tangent_N": max(p["gripper_tangent_N"] for p in sub),
                        "peak_barrier_contact_N": max(p["barrier_contact_N"] for p in sub),
                        "peak_rack_contact_N": max(p["rack_contact_N"] for p in sub),
                        "end_horiz_err_mm": sub[-1]["horiz_err_to_target_mm"],
                    }

                case_summaries.append(
                    {
                        "case_id": c["case_id"],
                        "regime": c["regime"],
                        "trial_index": c["trial_index"],
                        "params": c["params"],
                        "recorded_eval_failed_stage": c["recorded_eval"]["failed_stage"],
                        "full_run_outcome": outcome,
                        "stage_diagnostics": {
                            st: _stage_stats(st) for st in ("grasp", "lift", "transport", "insert", "release")
                        },
                        "peak_overall_slip_mm": max(p["in_hand_slip_mm"] for p in trace),
                        "peak_overall_z_sag_mm": max(p["in_hand_z_sag_mm"] for p in trace),
                        "peak_barrier_contact_N": max(p["barrier_contact_N"] for p in trace),
                        "peak_rack_contact_N": max(p["rack_contact_N"] for p in trace),
                        "csv_path": str(csv_path),
                    }
                )
    finally:
        os.chdir(old_cwd)

    # Render diagnostic multi-panel PNG
    import matplotlib  # type: ignore[import-not-found]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    colors = {
        "misleading_t1_transport_fail": "#dc2626",
        "misleading_t4_insert_fail": "#d97706",
        "misleading_t8_insert_fail": "#7c3aed",
        "noisy_t8_success_ref": "#059669",
    }
    for cid, trace in all_traces.items():
        ts = [p["sim_time_sec"] for p in trace]
        col = colors[cid]
        axes[0, 0].plot(ts, [p["tube_z_mm"] for p in trace], label=cid, color=col, linewidth=1.6)
        axes[0, 1].plot(ts, [p["in_hand_z_sag_mm"] for p in trace], label=cid, color=col, linewidth=1.6)
        axes[1, 0].plot(ts, [p["tube_tilt_deg"] for p in trace], label=cid, color=col, linewidth=1.6)
        axes[1, 1].plot(
            ts,
            [p["barrier_contact_N"] + p["rack_contact_N"] for p in trace],
            label=f"{cid} (ext)",
            color=col,
            linewidth=1.6,
        )
        axes[1, 1].plot(
            ts,
            [p["gripper_tangent_N"] for p in trace],
            linestyle="--",
            color=col,
            alpha=0.55,
            linewidth=1.0,
        )

    axes[0, 0].set_title("Tube Body Center Z (mm)")
    axes[0, 0].set_ylabel("Z (mm)")
    axes[0, 1].set_title("In-Hand Vertical Slip / Z-Sag Relative to Pinch (mm)")
    axes[0, 1].set_ylabel("Z-Sag (mm)")
    axes[1, 0].set_title("Tube Tilt Angle from Vertical (deg)")
    axes[1, 0].set_ylabel("Tilt (deg)")
    axes[1, 0].set_xlabel("Simulation Time (s)")
    axes[1, 1].set_title("Barrier+Rack Collision Forces (solid) & Gripper Tangential (dashed)")
    axes[1, 1].set_ylabel("Force (N)")
    axes[1, 1].set_xlabel("Simulation Time (s)")
    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("Held-Out Slot 11 (cluttered_wet, diagonal transfer) Trajectory Diagnostics", fontsize=12)
    fig.tight_layout()
    plot_path = out_dir / "slot11_trajectory_diagnostics.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    out_json = out_dir / "slot11_root_cause_summary.json"
    report = {
        "env_seed": 11,
        "variant": "cluttered_wet",
        "source_trials": str(trials_path),
        "plot_path": str(plot_path),
        "cases": case_summaries,
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_json} and {plot_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose env_seed=11 failure trajectories.")
    parser.add_argument("--trials-path", type=Path, default=DEFAULT_TRIALS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    run_slot11_diagnostics(trials_path=args.trials_path, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
