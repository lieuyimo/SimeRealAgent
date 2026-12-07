"""UR5e + 2F-85 tube-insert task config.

Same organisation as ``src/tasks/config/xhand_tube_insert/env_cfgs.py``:

  * scene assembly (robot / table / two 10-slot racks / 50 mL tube, with the
    official ``sim_world_pos_to_real_base`` + ``rotate_*_z90`` frame mapping),
  * the *unmodified* official reset event
    ``reset_xhand_tube_insert_tube_and_target`` (tube is spawned in a source-rack
    slot and the target slot pose is recorded on the env),
  * the *unmodified* official success criterion ``check_success`` with the same
    thresholds (|xy| < 15 mm, z in (5, 7) mm),
  * the same simulation options (1/750 s, elliptic cone, impratio 10,
    multiccd, 50 CCD iterations, decimation 25 -> 30 Hz).

Two deliberate reductions, both because this run verifies *physics* only:

  1. no Gaussian-splat cameras / RGB observation groups (they need the trained
     ``assets/scenes/lab2.ply`` background and produce pixels we do not use),
  2. no rack XY / material randomisation and no camera rotation randomisation,
     so every number below is reproducible from a fixed initial state.

The manipulator action space is the official ``DifferentialIKActionCfg``
(site-frame absolute pose, damped least squares) but pointed at the 2F-85 pad
midpoint site ``eef_tip`` instead of ``xhand:right_palm``.  The gripper itself
is not an action term: the 2F-85 tendon actuator is driven through
``sim.data.ctrl`` in its native [0, 255] scale.
"""
from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions.differential_ik import DifferentialIKActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from assets.mjcf.misc.simple_table import get_table_cfg
from assets.mjcf.object.centrifuge_10slot import (
    get_centrifuge_10slot_1_cfg,
    get_centrifuge_10slot_2_cfg,
    get_centrifuge_10slot_spec,
)
from assets.mjcf.object.centrifuge_50ml import get_centrifuge_50ml_cfg
from assets.mjcf.robot import UR5E_JOINT_ORDER as _UR5E_JOINT_ORDER  # noqa: F401
from src.tasks.config.xhand_tube_insert.env_cfgs import (
    check_success,
    reset_xhand_tube_insert_tube_and_target,
    rotate_pos_z90,
    rotate_quat_z90,
    sim_world_pos_to_real_base,
    sim_world_quat_to_real_base,
    target_tube_pose_w,
)
from src.tasks.mdp.observations import body_pose_w, joint_pos_abs

from dex2f85.ur5e_2f85 import (
    EEF_SITE,
    GRIPPER_JOINT_ORDER,
    UR5E_JOINT_ORDER,
    get_ur5e_2f85_cfg,
)

ENV_STEP_S = 1.0 / 30.0
EPISODE_LENGTH_S = 30.0

# Official tube/reset placement (see reset_xhand_tube_insert_tube_and_target).
SOURCE_ROW_IDX = 0
SOURCE_COL_IDX = 0
TARGET_ROW_IDX = 2
TARGET_COL_IDX = 0


def get_rack_spec():
    spec = get_centrifuge_10slot_spec()
    material = spec.material("centrifuge_10slot")
    material.specular = 0.6
    material.shininess = 0.55
    return spec


def make_ur5e_2f85_tube_insert_env_cfg(
    play: bool = False,
    tube_spawn_height: float = 0.0,
) -> ManagerBasedRlEnvCfg:
    robot_cfg = get_ur5e_2f85_cfg()

    table_cfg = get_table_cfg()
    table_cfg.init_state.pos = rotate_pos_z90(
        sim_world_pos_to_real_base(table_cfg.init_state.pos)
    )
    table_cfg.init_state.rot = rotate_quat_z90(
        sim_world_quat_to_real_base(table_cfg.init_state.rot)
    )

    rack_1_cfg = get_centrifuge_10slot_1_cfg()
    rack_1_pos = rotate_pos_z90(
        sim_world_pos_to_real_base(
            (0.025000005960464478, -0.3799999475479126, 0.8539999993294477)
        )
    )
    rack_1_cfg.init_state.pos = (
        rack_1_pos[0] + 0.01998,
        rack_1_pos[1] - 0.01494,
        rack_1_pos[2],
    )
    rack_1_cfg.init_state.rot = rotate_quat_z90(
        sim_world_quat_to_real_base(rack_1_cfg.init_state.rot)
    )
    rack_1_cfg.spec_fn = get_rack_spec

    rack_2_cfg = get_centrifuge_10slot_2_cfg()
    rack_2_pos = rotate_pos_z90(
        sim_world_pos_to_real_base(
            (-0.24099993705749512, -0.3935001611709595, 0.8539999993294477)
        )
    )
    rack_2_cfg.init_state.pos = (
        rack_2_pos[0] + 0.050,
        rack_2_pos[1] - 0.014,
        rack_2_pos[2],
    )
    rack_2_cfg.init_state.rot = rotate_quat_z90(
        sim_world_quat_to_real_base(rack_2_cfg.init_state.rot)
    )
    rack_2_cfg.spec_fn = get_rack_spec

    tube_cfg = get_centrifuge_50ml_cfg()
    tube_cfg.init_state.pos = rotate_pos_z90(
        sim_world_pos_to_real_base(tube_cfg.init_state.pos)
    )
    tube_cfg.init_state.rot = rotate_quat_z90(
        sim_world_quat_to_real_base(tube_cfg.init_state.rot)
    )

    terrain_cfg = TerrainEntityCfg(terrain_type="plane")
    terrain_cfg.init_state.pos = sim_world_pos_to_real_base(
        terrain_cfg.init_state.pos
    )
    terrain_cfg.init_state.rot = sim_world_quat_to_real_base(terrain_cfg.init_state.rot)

    scene = SceneCfg(
        terrain=terrain_cfg,
        entities={
            "robot": robot_cfg,
            "table": table_cfg,
            "centrifuge_10slot_1": rack_1_cfg,
            "centrifuge_10slot_2": rack_2_cfg,
            "centrifuge_50ml": tube_cfg,
        },
        num_envs=1,
        env_spacing=3.0,
    )

    observations = {
        "current_qpos": ObservationGroupCfg(
            {
                "current_qpos": ObservationTermCfg(
                    func=joint_pos_abs,
                    params={
                        "asset_cfg": SceneEntityCfg(
                            "robot",
                            joint_names=UR5E_JOINT_ORDER + GRIPPER_JOINT_ORDER,
                        ),
                    },
                ),
            },
            enable_corruption=False,
            history_length=1,
        ),
        "tube_body_pose_w": ObservationGroupCfg(
            {
                "tube_body_pose_w": ObservationTermCfg(
                    func=body_pose_w,
                    params={
                        "asset_cfg": SceneEntityCfg(
                            "centrifuge_50ml",
                            body_names=["centrifuge_50ml_screw_body"],
                        ),
                    },
                ),
            },
            enable_corruption=False,
            history_length=1,
        ),
        "target_tube_pose_w": ObservationGroupCfg(
            {
                "target_tube_pose_w": ObservationTermCfg(
                    func=target_tube_pose_w,
                ),
            },
            enable_corruption=False,
            history_length=1,
        ),
    }

    actions = {
        "site_pose": DifferentialIKActionCfg(
            entity_name="robot",
            actuator_names=UR5E_JOINT_ORDER,
            frame_type="site",
            frame_name=EEF_SITE,
            use_relative_mode=False,
            position_weight=1,
            orientation_weight=0.5,
        ),
    }

    events = {
        "reset_scene": EventTermCfg(
            func=envs_mdp.reset_scene_to_default,
            mode="reset",
        ),
        "reset_tube_and_target": EventTermCfg(
            func=reset_xhand_tube_insert_tube_and_target,
            mode="reset",
            params={
                "source_site_asset_cfg": SceneEntityCfg(
                    "centrifuge_10slot_1",
                    site_names=["centrifuge_10slot-50ml"],
                ),
                "target_site_asset_cfg": SceneEntityCfg(
                    "centrifuge_10slot_2",
                    site_names=["centrifuge_10slot-50ml"],
                ),
                "tube_cfg": SceneEntityCfg("centrifuge_50ml"),
                "source_row_idx": SOURCE_ROW_IDX,
                "source_col_idx": SOURCE_COL_IDX,
                "target_row_idx": TARGET_ROW_IDX,
                "target_col_idx": TARGET_COL_IDX,
                "height": tube_spawn_height,
            },
        ),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        # Official XHand-Tube-Insert success criterion, thresholds untouched.
        "success": TerminationTermCfg(
            func=check_success,
            params={
                "tube_cfg": SceneEntityCfg("centrifuge_50ml"),
                "max_tube_target_xy_dist": 0.015,
                "min_tube_z": 0.005,
                "max_tube_z": 0.007,
            },
        ),
    }

    sim = SimulationCfg(
        mujoco=MujocoCfg(
            timestep=1.0 / 750.0,
            impratio=10,
            cone="elliptic",
            ccd_iterations=50,
            multiccd=True,
        )
    )

    return ManagerBasedRlEnvCfg(
        scene=scene,
        observations=observations,
        actions=actions,
        events=events,
        terminations=terminations,
        sim=sim,
        decimation=25,
        episode_length_s=EPISODE_LENGTH_S,
        scale_rewards_by_dt=False,
    )
