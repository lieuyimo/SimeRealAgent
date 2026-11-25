"""Run a simulator-state reference for the robosuite Round Nut Assembly task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config
from scipy.spatial.transform import Rotation


def run_reference(seed: int) -> dict:
    np.random.seed(seed)
    config = load_composite_controller_config(controller="BASIC", robot="Panda")
    right = config["body_parts"]["right"]
    right.update(input_type="absolute", input_ref_frame="world")
    config["body_parts"] = {"right": right}
    env = robosuite.make(
        "NutAssemblyRound", robots="Panda", controller_configs=config,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        control_freq=20, horizon=400, hard_reset=False, initialization_noise=None,
    )
    try:
        env.reset()
        nut_index = env.nut_to_id["round"]
        nut = env.nuts[nut_index]
        robot = env.robots[0]
        nut_body = env.obj_body_id[nut.name]
        grip_site = robot.eef_site_id["right"]
        gripper = robot.gripper["right"]
        sim_data = env.sim.data
        start_position = sim_data.site_xpos[grip_site].copy()
        start_orientation = Rotation.from_matrix(sim_data.site_xmat[grip_site].reshape(3, 3)).as_rotvec()
        for _ in range(20):
            env.step(np.r_[start_position, start_orientation, -1])

        nut_center = sim_data.body_xpos[nut_body].copy()
        handle = sim_data.site_xpos[env.object_site_ids[nut_index]].copy()
        peg = sim_data.body_xpos[env.peg2_body_id].copy()
        radial = handle - nut_center
        radial[2] = 0
        radial /= np.linalg.norm(radial)
        tangent = np.cross([0, 0, 1], radial)
        orientation = Rotation.from_matrix(np.column_stack([tangent, radial, [0, 0, -1]])).as_rotvec()
        phases = []

        def move(name: str, position: np.ndarray, grip: float, steps: int) -> None:
            command = np.r_[position, orientation, grip]
            for _ in range(steps):
                env.step(command)
            phases.append({
                "phase": name, "steps": steps,
                "commanded_grip_site_m": position.tolist(),
                "grip_site_m": sim_data.site_xpos[grip_site].tolist(),
                "nut_center_m": sim_data.body_xpos[nut_body].tolist(),
                "both_fingers_contact": bool(env._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms)),
                "task_success": bool(env._check_success()),
            })

        move("pregrasp", handle + [0, 0, 0.12], -1, 40)
        move("approach", handle + [0, 0, 0.008], -1, 45)
        move("grasp", handle + [0, 0, 0.008], 1, 30)
        move("lift", handle + [0, 0, 0.18], 1, 45)
        offset = sim_data.site_xpos[grip_site] - sim_data.body_xpos[nut_body]
        hover = np.r_[peg[:2], nut_center[2] + 0.21] + offset
        place = np.r_[peg[:2], nut_center[2] + 0.004] + offset
        move("transport", hover, 1, 60)
        move("insert", place, 1, 60)
        move("release", place, -1, 25)
        move("retract", hover, -1, 40)
        return {
            "seed": seed,
            "initial_nut_center_m": nut_center.tolist(),
            "peg_body_m": peg.tolist(),
            "success": phases[-1]["task_success"] and not phases[-1]["both_fingers_contact"],
            "phases": phases,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 4, 7, 9, 11])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide unique seeds")
    episodes = [run_reference(seed) for seed in args.seeds]
    report = {
        "task": "NutAssemblyRound",
        "robot": "Panda",
        "observation_source": "simulator geometry and contact state",
        "controller": "scripted absolute-pose operational-space control",
        "robosuite_version": robosuite.__version__,
        "mujoco_version": mujoco.__version__,
        "successes": sum(episode["success"] for episode in episodes),
        "episodes": episodes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Round Nut Assembly reference: {report['successes']}/{len(episodes)}")


if __name__ == "__main__":
    main()
