"""UR5E + Robotiq 2F-85 gripper constants and EntityCfg for mjlab.

Structured after ``assets/mjcf/robot/ur5e_xhand.py`` (same layout: XML path,
joint/actuator constants, ARTICULATION, get_spec(), HOME_KEYFRAME, get_cfg()).

Differences vs. the XHand variant
---------------------------------
* The gripper is *attached at runtime* with ``MjSpec.attach`` to the upstream
  ``ur5e.xml`` at site ``attachment_site`` (prefix ``gripper/``), so no new XML
  file has to be written next to the upstream assets (which keeps
  ``meshdir="../../meshes/"`` valid).
* The upstream 2F-85 ``<actuator name="fingers_actuator">`` (a *tendon*
  position actuator with the documented ctrl range [0, 255]) is kept verbatim,
  because the ctrl -> opening calibration measured in this project is expressed
  in that scale.  It is therefore *not* an mjlab actuator object and is driven
  by writing ``sim.data.ctrl`` directly.
* A site ``eef_tip`` is added at the midpoint between the two finger pads
  (``PAD_MID_OFFSET`` in the ``attachment_site`` frame) so that the mjlab
  DifferentialIK action term can servo the grasp point.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import mujoco
import numpy as np

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from src import MJCF_ROOT
from assets.mjcf.robot import common as robot_common
from assets.mjcf.robot.common import enable_gravity_compensation, make_pd_actuator

# -----------------------------------------------------------------------------
# XML paths
# -----------------------------------------------------------------------------
UR5E_XML: Path = MJCF_ROOT / "robot" / "ur5e.xml"
GRIPPER_XML: Path = MJCF_ROOT / "robot" / "2f85.xml"
assert UR5E_XML.exists(), f"Missing MJCF: {UR5E_XML}"
assert GRIPPER_XML.exists(), f"Missing MJCF: {GRIPPER_XML}"

GRIPPER_PREFIX = "gripper/"
ATTACH_SITE = "attachment_site"
EEF_SITE = "eef_tip"
GRIPPER_ACTUATOR = GRIPPER_PREFIX + "fingers_actuator"

# Midpoint between the two finger pads, expressed in the ``attachment_site``
# frame.  Measured from the model: pad-centre z spans 0.14159 m (fully open) to
# 0.15472 m (ctrl 200), pad thickness along the closing axis is 4 mm each.
PAD_MID_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.1508)

# -----------------------------------------------------------------------------
# Joints / actuators
# -----------------------------------------------------------------------------
UR5E_JOINT_ORDER = robot_common.UR5E_JOINT_ORDER
UR5E_JOINT_SCALE = robot_common.UR5E_JOINT_SCALE
UR5E_JOINT_OFFSET = robot_common.UR5E_JOINT_OFFSET

# The 2F-85 is a single-DOF tendon-driven 4-bar linkage (8 joints, 1 actuator).
# NB: the *compiled model* keeps the attach prefix ("gripper/..."), while mjlab's
# Entity/MjSpec wrappers expose element names with the prefix stripped, so the
# action/observation expressions use the bare names below.
GRIPPER_JOINT_ORDER = (
    "right_driver_joint",
    "right_coupler_joint",
    "right_spring_link_joint",
    "right_follower_joint",
    "left_driver_joint",
    "left_coupler_joint",
    "left_spring_link_joint",
    "left_follower_joint",
)

UR5E_ACTUATORS = (
    # big joints
    make_pd_actuator("shoulder_pan", 2000.0, 100.0, 150.0),
    make_pd_actuator("shoulder_lift", 2000.0, 100.0, 150.0),
    make_pd_actuator("elbow", 2000.0, 100.0, 150.0),
    # small wrist joints
    make_pd_actuator("wrist_1", 500.0, 25.0, 28.0),
    make_pd_actuator("wrist_2", 500.0, 25.0, 28.0),
    make_pd_actuator("wrist_3", 500.0, 25.0, 28.0),
)

ARTICULATION = EntityArticulationInfoCfg(actuators=UR5E_ACTUATORS)


# -----------------------------------------------------------------------------
# Spec
# -----------------------------------------------------------------------------
def _add_eef_site(spec: mujoco.MjSpec) -> None:
    asite = spec.site(ATTACH_SITE)
    pos = np.asarray(asite.pos, dtype=float)
    quat = np.asarray(asite.quat, dtype=float)
    # NB: the authored attachment-site quat has norm 2, and mju_quat2Mat does
    # not normalise, so normalise first (MuJoCo itself normalises on compile).
    quat = quat / np.linalg.norm(quat)
    mat = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(mat, quat)
    offset = mat.reshape(3, 3) @ np.asarray(PAD_MID_OFFSET, dtype=float)
    asite.parent.add_site(
        name=EEF_SITE,
        pos=tuple(pos + offset),
        quat=tuple(quat),
        size=(0.004, 0.004, 0.004),
        rgba=(1.0, 0.0, 0.0, 0.5),
        group=5,
    )


def get_spec() -> mujoco.MjSpec:
    """UR5e + 2F-85, assembled the same way as the upstream ``ur5e_xhand.xml``.

    ``ur5e.xml`` ships ``<position>`` actuators; like
    ``common.load_spec_with_embedded_assets`` we drop them and let mjlab's
    IdealPd actuator config create them, so no XML edit is needed.  Gravity
    compensation is enabled over the ``base`` subtree (UR5e links *and* the
    attached gripper).
    """
    spec = mujoco.MjSpec.from_file(str(UR5E_XML))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    spec.attach(
        mujoco.MjSpec.from_file(str(GRIPPER_XML)),
        prefix=GRIPPER_PREFIX,
        site=ATTACH_SITE,
    )
    enable_gravity_compensation(spec.body("base"))
    _add_eef_site(spec)
    return spec


# -----------------------------------------------------------------------------
# Home keyframe (robot base pose / arm posture copied from the official
# XHand-Tube-Insert config so the workcell geometry is identical)
# -----------------------------------------------------------------------------
_SQRT_HALF = math.sqrt(0.5)

INSERT_ROBOT_BASE_POS = (0.0, 0.0, 0.0)
INSERT_ROBOT_BASE_ROT = (_SQRT_HALF, 0.0, 0.0, _SQRT_HALF)
INSERT_ROBOT_ARM_JOINT_POS = {
    "shoulder_pan": -0.5 * math.pi,
    "shoulder_lift": -0.5 * math.pi,
    "elbow": -0.5 * math.pi,
    "wrist_1": math.pi,
    "wrist_2": -0.5 * math.pi,
    "wrist_3": -0.25 * math.pi,
}

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=INSERT_ROBOT_BASE_POS,
    rot=INSERT_ROBOT_BASE_ROT,
    joint_pos={
        **INSERT_ROBOT_ARM_JOINT_POS,
        # fully open (ctrl = 0)
        r"right_.*_joint": 0.0,
        r"left_.*_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)


def get_ur5e_2f85_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=copy.deepcopy(HOME_KEYFRAME),
        spec_fn=get_spec,
        articulation=ARTICULATION,
    )


if __name__ == "__main__":  # pragma: no cover - debugging helper
    import mujoco.viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get_ur5e_2f85_cfg())
    mujoco.viewer.launch(robot.spec.compile())
