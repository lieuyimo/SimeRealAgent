"""Virtual overhead RGB fixture calibration and encoder-only palm kinematics."""

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from src.utils.policy_helpers.xhand_tube_insert_common import _XHAND_INSERT_PALM_REL_POSE


def render_rack_marker(renderer, scene_data, rack, setup, origin):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = np.asarray(setup['nominal_lookat_m']) + origin
    camera.azimuth, camera.elevation, camera.distance = 90, -90, setup['distance_m']
    renderer.update_scene(scene_data, camera=camera)
    scene = renderer.scene
    rig = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
    rack_rotation = scene_data.xmat[rack].reshape(3, 3)
    rack_position = scene_data.xpos[rack]
    side = setup['tag_side_m']
    marker_pos = np.asarray(setup['tag_center_rack_m'])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    dots = cv2.aruco.generateImageMarker(dictionary, setup['tag_id'], 6)

    def box(offset, halfside, color):
        if scene.ngeom == scene.maxgeom:
            raise RuntimeError('No render geometry slots available for the fixture marker')
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX,
                           np.array([halfside, halfside, 0.00005]),
                           rack_position + rack_rotation @ (marker_pos + offset),
                           rack_rotation.ravel(), np.array([color, color, color, 1], dtype=np.float32))
        geom.emission = 0.8 if color > 0.5 else 0.0
        scene.ngeom += 1

    box(np.array([0., 0., -0.0001]), side * 0.65, 1.0)
    for y, x in np.argwhere(dots == 0):
        box(np.array([(x - 2.5) * side / 6, (2.5 - y) * side / 6, 0.0]), side / 12, 0.005)
    return renderer.render().copy(), rig, dictionary


def estimate_rack(image, rig, dictionary, setup):
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    if ids is None or setup['tag_id'] not in ids:
        raise ValueError('Fixture tag not detected')
    observed = corners[int(np.flatnonzero(ids.ravel() == setup['tag_id'])[0])].reshape(4, 2).astype(float)
    half = setup['tag_side_m'] / 2
    reference = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    reference += np.asarray(setup['tag_center_rack_m'])
    height, width = image.shape[:2]
    focal = height * rig.frustum_near / (rig.frustum_top - rig.frustum_bottom)
    camera_matrix = np.array([[focal, 0., (width-1)/2 - focal*rig.frustum_center/rig.frustum_near],
                              [0., focal, (height-1)/2], [0., 0., 1.]])
    success, rvec, tvec = cv2.solvePnP(reference, observed, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE)
    if not success or float(tvec[2, 0]) <= 0:
        raise ValueError('Invalid fixture pose from calibrated RGB')
    expected, _ = cv2.projectPoints(reference, rvec, tvec, camera_matrix, None)
    reprojection = float(np.linalg.norm(expected.reshape(4,2) - observed, axis=1).max())
    if reprojection > setup['max_corner_reprojection_px']:
        raise ValueError(f'Fixture marker corner residual {reprojection} px')
    forward, up = np.asarray(rig.forward), np.asarray(rig.up)
    world_from_camera = np.column_stack((np.cross(forward, up), -up, forward))
    rotation = world_from_camera @ cv2.Rodrigues(rvec)[0]
    translation = np.asarray(rig.pos) + world_from_camera @ tvec.ravel()
    if rotation[2, 2] < 0.95:
        raise ValueError('Detected fixture axis incompatible with an overhead upright fixture')
    return rotation, translation, reprojection, observed


def palm_fk(raw, encoder, origin):
    term = raw.observation_manager._group_obs_term_cfgs['current_qpos'][0]
    joint_ids = term.params['asset_cfg'].joint_ids
    robot = raw.scene['robot']
    qpos_ids = robot.indexing.joint_q_adr[joint_ids].cpu().numpy()
    if len(qpos_ids) != len(encoder):
        raise ValueError('Encoder observations do not match calibrated robot joint order')
    model = raw.sim.mj_model
    data = mujoco.MjData(model)
    data.qpos[qpos_ids] = encoder
    mujoco.mj_kinematics(model, data)
    site = raw.action_manager.get_term('site_pose')._frame_id
    return data.site_xpos[site].copy() + origin, data.site_xmat[site].reshape(3, 3).copy()


def nominal_correction(raw, state, lane, reference, plan, output):
    settings = plan['camera_calibration']
    model = raw.sim.mj_model
    data = mujoco.MjData(model)
    for name in ('qpos', 'mocap_pos', 'mocap_quat'):
        getattr(data, name)[:] = state['tensors'][name][lane].numpy()
    mujoco.mj_kinematics(model, data)
    origin = state['tensors']['origins'][lane].numpy()
    rack_id = model.body(reference['rack_frame_body']).id
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, settings['image_width'])
    model.vis.global_.offheight = max(model.vis.global_.offheight, settings['image_height'])
    with mujoco.Renderer(model, height=settings['image_height'], width=settings['image_width']) as renderer:
        image, rig, dictionary = render_rack_marker(renderer, data, rack_id, settings, origin)
        cv2.imwrite(str(output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        rack_r, rack_t, residual, corners = estimate_rack(image, rig, dictionary, settings)
    encoders = state['obs']['current_qpos'][lane].numpy()
    palm_p, palm_r = palm_fk(raw, encoders, origin)
    local_offset = np.asarray(_XHAND_INSERT_PALM_REL_POSE[:3])
    palm_from_tube = Rotation.from_quat(_XHAND_INSERT_PALM_REL_POSE[3:], scalar_first=True).as_matrix()
    tube_r = palm_r @ palm_from_tube.T
    tube_p = palm_p - tube_r @ local_offset
    goal_p = rack_t + rack_r @ np.asarray((*reference['seat_xy_m'], reference['seat_z_m']))
    z, desired_z = tube_r[:, 2], rack_r[:, 2]
    swing = np.cross(z, desired_z)
    norm = np.linalg.norm(swing)
    angle = float(np.arctan2(norm, np.dot(z, desired_z)))
    rotation_limit = np.deg2rad(plan['max_alignment_swing_deg'])
    omega = swing * (min(angle, rotation_limit) / norm) if norm else np.zeros(3)
    new_offset = Rotation.from_rotvec(omega).apply(tube_r @ local_offset)
    delta = goal_p - tube_p + new_offset - tube_r @ local_offset
    delta[2] = 0
    delta *= min(1, plan['max_alignment_xy_m'] / max(np.linalg.norm(delta), 1e-15))
    return dict(delta_m=delta.tolist(), rotation_vector_rad=omega.tolist(), tag_max_reprojection_px=residual,
                tag_corners_px=corners.tolist(), estimated_rack_world_m=rack_t.tolist(),
                estimated_goal_world_m=goal_p.tolist(), estimated_tube_world_m=tube_p.tolist(),
                estimated_tube_axis_world=z.tolist(), nominal_grasp_transform=True)

def simulated_correction(raw, state, lane, reference, plan, rng=None):
    """C 分支：用「真值位姿 + 高斯噪声」模拟基准标记的位姿估计（见 DEBT-aruco-observation.md）。

    与 nominal_correction 的区别：不做渲染与 PnP，位姿直接由仿真真值加噪声得到，
    噪声 sigma 取 plan['camera_calibration']['substitution']['sigma_mm']。
    修正量计算与 nominal_correction 完全一致，保证两条路径可比。
    """
    import numpy as _np
    settings = plan['camera_calibration']
    sub = settings.get('substitution') or {}
    sigma_m = float(sub.get('sigma_mm', 2.05)) / 1000.0
    if rng is None:
        rng = _np.random.default_rng(0)

    model = raw.sim.mj_model
    data = mujoco.MjData(model)
    for name in ('qpos', 'mocap_pos', 'mocap_quat'):
        getattr(data, name)[:] = state['tensors'][name][lane].numpy()
    mujoco.mj_kinematics(model, data)
    origin = state['tensors']['origins'][lane].numpy()
    rack_id = model.body(reference['rack_frame_body']).id

    rack_p_true = data.xpos[rack_id] - origin
    rack_r_true = _np.array(data.xmat[rack_id]).reshape(3, 3).copy()

    # 只有平移被噪声污染；旋转保持不变（DemoTeach 的 2.05 mm 是对齐误差，不是姿态误差）
    noise = rng.normal(0.0, sigma_m, size=3)
    rack_t = rack_p_true + noise
    rack_r = rack_r_true

    encoders = state['obs']['current_qpos'][lane].numpy()
    palm_p, palm_r = palm_fk(raw, encoders, origin)
    local_offset = np.asarray(_XHAND_INSERT_PALM_REL_POSE[:3])
    palm_from_tube = Rotation.from_quat(_XHAND_INSERT_PALM_REL_POSE[3:], scalar_first=True).as_matrix()
    tube_r = palm_r @ palm_from_tube.T
    tube_p = palm_p - tube_r @ local_offset
    goal_p = rack_t + rack_r @ np.asarray((*reference['seat_xy_m'], reference['seat_z_m']))
    z, desired_z = tube_r[:, 2], rack_r[:, 2]
    swing = np.cross(z, desired_z)
    norm = np.linalg.norm(swing)
    angle = float(np.arctan2(norm, np.dot(z, desired_z)))
    rotation_limit = np.deg2rad(plan['max_alignment_swing_deg'])
    omega = swing * (min(angle, rotation_limit) / norm) if norm else np.zeros(3)
    new_offset = Rotation.from_rotvec(omega).apply(tube_r @ local_offset)
    delta = goal_p - tube_p + new_offset - tube_r @ local_offset
    delta[2] = 0
    delta *= min(1, plan['max_alignment_xy_m'] / max(np.linalg.norm(delta), 1e-15))
    return dict(delta_m=delta.tolist(), rotation_vector_rad=omega.tolist(),
                tag_max_reprojection_px=None, tag_corners_px=None,
                estimated_rack_world_m=rack_t.tolist(),
                estimated_goal_world_m=goal_p.tolist(),
                estimated_tube_world_m=tube_p.tolist(),
                estimated_tube_axis_world=z.tolist(),
                nominal_grasp_transform=True,
                pose_source='simulated_true_plus_noise',
                sigma_mm=sigma_m * 1000.0,
                applied_noise_m=noise.tolist())

