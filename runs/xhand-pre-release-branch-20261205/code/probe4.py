"""Probe 4: exercise the revised fixture measurement against simulator ground truth."""
import copy, json, math, sys
from pathlib import Path
import numpy as np, mujoco, cv2

RUN = Path("/home/user/.local/share/vr-webar/runs")
BASE = RUN / "xhand-pre-release-branch-20261205"
sys.path[:0] = [str(RUN / "xhand-post-release-20261205.svWpg562/review-pair-pinned-code"),
                str(RUN / "xhand-post-release-20261205.svWpg562/smoke16-code"),
                str(BASE / "code")]
from collect_post_release import make_environment, RslRlVecEnvWrapper
import fixture_observation as fo


class A:
    pass


args = A()
args.seats = RUN / "xhand-post-release-20261205.svWpg562/seats.json"
args.seed = 17
args.gpu = 0
OUT = BASE / "probes"
OUT.mkdir(exist_ok=True)
SETTINGS = json.loads((Path("/tmp/task1/protocol_camera.json")).read_text())
raw, seats, rev = make_environment(args, 1)
env = RslRlVecEnvWrapper(raw)


def sync(raw):
    model = raw.sim.mj_model
    data = mujoco.MjData(model)
    for name in ("qpos", "mocap_pos", "mocap_quat"):
        src = getattr(raw.sim.data, name, None)
        if src is None:
            continue
        arr = (src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)).reshape(-1)
        dst = getattr(data, name)
        if arr.size == dst.size:
            dst[:] = arr.reshape(dst.shape)
    mujoco.mj_kinematics(model, data)
    return model, data


try:
    for trial in range(4):
        env.reset()
        model, data = sync(raw)
        rack = model.body(seats["rack_frame_body"]).id
        gt_r, gt_t = data.xmat[rack].reshape(3, 3).copy(), data.xpos[rack].copy()
        yaw_gt = math.degrees(math.atan2(gt_r[1, 0], gt_r[0, 0]))
        print(f"trial {trial} GT rack pos {np.round(gt_t, 4).tolist()} yaw {yaw_gt:.2f}", flush=True)
        for side in (0.036, 0.050):
            settings = copy.deepcopy(SETTINGS)
            settings["tag_side_m"] = side
            camera = fo.camera_pose(model, data, settings)
            image = fo.render_fixture(model, data, settings, rack,
                                      OUT / f"fixture_{int(side*1000)}mm_t{trial}.png")
            try:
                rotation, translation, residual, corners = fo.estimate_rack(image, camera, settings)
            except Exception as exc:
                print(f"  side {side}: FAILED {exc}", flush=True)
                continue
            yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
            yaw_err = (yaw - yaw_gt + 180) % 360 - 180
            print(f"  side {side} residual {residual:.3f}px corners {np.round(corners,1).tolist()} "
                  f"rack err {(np.linalg.norm(translation[:2]-gt_t[:2])*1000):.2f}mm "
                  f"z err {((translation[2]-gt_t[2])*1000):.2f}mm yaw err {yaw_err:.2f}deg", flush=True)
finally:
    env.close()
