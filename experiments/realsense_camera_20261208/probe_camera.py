#!/usr/bin/env python3
"""D435i 探针：全部走 RealSense SDK（pyrealsense2），不自己拼 v4l2。

  python3 probe_camera.py info         # 设备信息 + 出厂内参
  python3 probe_camera.py capture      # 抓 RGB + 深度 + 对齐，存 PNG
  python3 probe_camera.py aruco        # 对着 A4 标定板检测 ArUco，报重投影残差

解释器：~/.local/share/cam/venv312/bin/python（pyrealsense2 2.59.2 + numpy + opencv）
系统 C++ SDK 同版本装在 /usr/local，工具在 /usr/local/bin/rs-*（rs-enumerate-devices -c）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # aruco/capture 需要，info 不需要
    cv2 = None

# D435i 出厂标定（可被 --calib 覆盖）
COLOR_MODES = ("1920x1080", "1280x720", "960x540", "640x480")
DEPTH_MODES = ("1280x720", "848x480", "640x480")

# aruco_pnp.js 里 makeIntrinsics() 的默认值，用来量化「猜 FOV」的代价
JS_DEFAULT_FOVY_DEG = 50.0


def _parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def open_pipeline(rs, color_size: str, depth_size: str, fps: int = 30):
    """启动 color+depth 双流。返回 (pipeline, profile)。"""
    cw, ch = _parse_size(color_size)
    dw, dh = _parse_size(depth_size)
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, fps)
    pipe = rs.pipeline()
    return pipe, pipe.start(cfg)


def cmd_info(args) -> int:
    import pyrealsense2 as rs

    devs = list(rs.context().query_devices())
    if not devs:
        print("没有设备", file=sys.stderr)
        return 1

    out = {"devices": [], "intrinsics": {}}
    for d in devs:
        info = {}
        for key in ("name", "serial_number", "firmware_version", "usb_type_descriptor",
                    "product_line", "product_id"):
            try:
                info[key] = d.get_info(getattr(rs.camera_info, key))
            except Exception:
                pass
        out["devices"].append(info)
        print(f"{info.get('name')}  SN={info.get('serial_number')}  "
              f"FW={info.get('firmware_version')}  USB={info.get('usb_type_descriptor')}")

    pipe, profile = open_pipeline(rs, args.rgb_size, args.depth_size)
    try:
        dev = profile.get_device()
        for stream, name in ((rs.stream.color, "color"), (rs.stream.depth, "depth")):
            intr = profile.get_stream(stream).as_video_stream_profile().get_intrinsics()
            out["intrinsics"][name] = {
                "width": intr.width, "height": intr.height,
                "fx": round(intr.fx, 4), "fy": round(intr.fy, 4),
                "ppx": round(intr.ppx, 4), "ppy": round(intr.ppy, 4),
                "model": str(intr.model),
                "coeffs": [round(float(c), 6) for c in intr.coeffs],
                # 这个 wheel 没暴露 hfov()/vfov()，按 fx/fy 反算
                "hfov_deg": round(2.0 * np.degrees(np.arctan(intr.width / (2.0 * intr.fx))), 3),
                "vfov_deg": round(2.0 * np.degrees(np.arctan(intr.height / (2.0 * intr.fy))), 3),
            }
            k = out["intrinsics"][name]
            print(f"{name:5s} {k['width']}x{k['height']}  fx={k['fx']} fy={k['fy']} "
                  f"ppx={k['ppx']} ppy={k['ppy']}  fov={k['hfov_deg']}x{k['vfov_deg']}°  "
                  f"model={k['model'].split('.')[-1]}")
        scale = dev.first_depth_sensor().get_depth_scale()
        out["depth_scale_m_per_unit"] = scale
        print(f"深度尺度: {scale} m/unit（即原始值单位 mm）")

        # depth → color 外参（对齐用）
        d2c = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_extrinsics_to(
            profile.get_stream(rs.stream.color))
        out["depth_to_color_extrinsics"] = {
            "translation_m": [round(float(t), 6) for t in d2c.translation],
            "baseline_m": round(float(np.linalg.norm(d2c.translation)), 6),
        }
        print(f"depth→color 基线: {np.linalg.norm(d2c.translation) * 1000:.2f} mm")

        # 猜 FOV 的代价
        ci = out["intrinsics"]["color"]
        f_guess = (ci["height"] / 2.0) / np.tan(np.deg2rad(JS_DEFAULT_FOVY_DEG) / 2.0)
        out["fovy_guess_cost"] = {
            "assumed_fovy_deg": JS_DEFAULT_FOVY_DEG,
            "fx_from_guess": round(float(f_guess), 2),
            "fx_true": ci["fx"],
            "relative_error": round(float(1.0 - f_guess / ci["fx"]), 4),
        }
        print(f"用 {JS_DEFAULT_FOVY_DEG}° 猜内参 → fx={f_guess:.1f}，实测 {ci['fx']:.1f}，"
              f"偏小 {100 * (1 - f_guess / ci['fx']):.1f}%")
    finally:
        pipe.stop()

    dest = Path(args.outdir) / "intrinsics.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n已写入 {dest}")
    return 0


def cmd_capture(args) -> int:
    import pyrealsense2 as rs

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    pipe, profile = open_pipeline(rs, args.rgb_size, args.depth_size)
    try:
        align = rs.align(rs.stream.color)
        for _ in range(args.warmup):
            frames = pipe.wait_for_frames()
        aligned = align.process(frames)
        color = np.asanyarray(aligned.get_color_frame().get_data())
        depth = np.asanyarray(aligned.get_depth_frame().get_data())
    finally:
        pipe.stop()

    raw_depth = np.asanyarray(frames.get_depth_frame().get_data())
    print(f"color {color.shape[1]}x{color.shape[0]}  mean={color.mean():.1f} std={color.std():.1f}")
    for label, d in (("depth(原始)", raw_depth), ("depth(对齐)", depth)):
        valid = d[d > 0]
        if valid.size:
            print(f"{label} {d.shape[1]}x{d.shape[0]}  有效 {100 * valid.size / d.size:.1f}%  "
                  f"中位 {np.median(valid):.0f} mm  {valid.min()}–{valid.max()} mm")
        else:
            print(f"{label} 无有效像素")

    if cv2 is None:
        print("没有 opencv，跳过写图", file=sys.stderr)
        return 0
    cv2.imwrite(str(outdir / "color.png"), color)
    vis = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET)
    cv2.imwrite(str(outdir / "depth_vis.png"), vis)
    (outdir / "capture.json").write_text(json.dumps(
        {"rgb_size": args.rgb_size, "depth_size": args.depth_size,
         "color_mean": float(color.mean()),
         "depth_valid_frac": float((depth > 0).mean()),
         "depth_median_mm": float(np.median(depth[depth > 0])) if (depth > 0).any() else None},
        indent=2), encoding="utf-8")
    print(f"已写入 {outdir}/color.png  depth_vis.png  capture.json")
    return 0


def _fit_plane(depth_m: np.ndarray, intr, rng, iterations: int = 200, tol: float = 0.004):
    """RANSAC 拟合深度图里的主导平面，返回 (n, d, inlier_ratio, rms)。

    只用深度，不需要任何靶标 —— 这是 T_base^front 的几何初值：
    平面法向给出相机相对桌面的俯角，平面到相机的距离给出安装高度。
    """
    h, w = depth_m.shape
    ys, xs = np.nonzero((depth_m > 0.05) & (depth_m < 3.0))
    if xs.size < 5000:
        return None
    pick = rng.choice(xs.size, size=min(xs.size, 40000), replace=False)
    z = depth_m[ys[pick], xs[pick]]
    x = (xs[pick] - intr["cx"]) * z / intr["fx"]
    y = (ys[pick] - intr["cy"]) * z / intr["fy"]
    pts = np.stack([x, y, z], axis=1)

    best = None
    for _ in range(iterations):
        idx = rng.choice(pts.shape[0], size=3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = -float(n @ p0)
        resid = np.abs(pts @ n + d)
        inliers = resid < tol
        count = int(inliers.sum())
        if best is None or count > best[0]:
            best = (count, n, d, inliers)
    if best is None:
        return None
    count, n, d, inliers = best
    # 用内点做最小二乘精修
    P = pts[inliers]
    centroid = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - centroid, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2])
    d = -float(n @ centroid)
    resid = np.abs(P @ n + d)
    if d < 0:          # 约定法向朝相机（相机在原点，点 z>0）
        n, d = -n, -d
    return {
        "normal": [round(float(v), 5) for v in n],
        "distance_m": round(abs(d), 4),
        "inlier_ratio": round(count / pts.shape[0], 3),
        "rms_mm": round(float(np.sqrt((resid ** 2).mean())) * 1000, 2),
        "tilt_from_optical_axis_deg": round(float(np.degrees(np.arccos(min(1.0, abs(n[2]))))), 2),
    }


def cmd_plane(args) -> int:
    """深度流拟桌面平面：不需要靶标，给出相机相对桌面的距离与俯角。"""
    import pyrealsense2 as rs

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    cw, ch = _parse_size(args.rgb_size)
    dw, dh = _parse_size(args.depth_size)
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, 30)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        al = rs.align(rs.stream.color)
        for _ in range(args.warmup):
            frames = pipe.wait_for_frames()
        frames = al.process(frames)
        depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        intr = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}
    finally:
        pipe.stop()

    plane = _fit_plane(depth / 1000.0, intr, np.random.default_rng(0))
    if plane is None:
        print("深度有效点不足，无法拟合平面", file=sys.stderr)
        return 1
    # 相机相对桌面的高度 = 平面到相机原点的垂直距离；俯角 = 法向与光轴夹角
    print(f"桌面平面: 相机到桌面 {plane['distance_m'] * 1000:.1f} mm  "
          f"俯角 {plane['tilt_from_optical_axis_deg']:.2f}°  "
          f"内点 {plane['inlier_ratio'] * 100:.1f}%  拟合 RMS {plane['rms_mm']} mm")
    (outdir / "plane.json").write_text(json.dumps(plane, indent=2), encoding="utf-8")
    print(f"已写入 {outdir / 'plane.json'}")
    return 0


def cmd_raw(args) -> int:
    """导出一帧原始 RGBA + 内参，供 node 侧的浏览器 JS 检测器直接消费。"""
    import pyrealsense2 as rs

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cw, ch = _parse_size(args.rgb_size)
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, cw, ch, rs.format.rgba8, 30)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)
    try:
        for _ in range(args.warmup):
            frames = pipe.wait_for_frames()
        rgba = np.asanyarray(frames.get_color_frame().get_data())
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = {"fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}
    finally:
        pipe.stop()

    rgba.tofile(str(outdir / "frame.rgba"))
    (outdir / "frame.json").write_text(json.dumps(
        {"width": cw, "height": ch, "intrinsics": K,
         "d435i_intrinsics": json.loads(
             (outdir / "intrinsics.json").read_text(encoding="utf-8"))["intrinsics"]["color"]
         if (outdir / "intrinsics.json").exists() else None},
        indent=2), encoding="utf-8")
    print(f"已导出 {outdir}/frame.rgba ({cw}x{ch} RGBA) 与 frame.json  K={K}")
    return 0


def cmd_aruco(args) -> int:
    import pyrealsense2 as rs

    if cv2 is None:
        print("需要 opencv", file=sys.stderr)
        return 2

    candidates = [Path(args.calib)] if args.calib else [
        Path(args.outdir) / "intrinsics.json",
        Path(__file__).with_name("out") / "intrinsics.json",
    ]
    calib = next((c for c in candidates if c.exists()), candidates[0])
    if calib.exists():
        intr = json.loads(calib.read_text(encoding="utf-8"))["intrinsics"]["color"]
        K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], np.float64)
        dist = np.array(intr["coeffs"], np.float64)
        estimated = False
        source = str(calib)
    else:
        print(f"没有 {calib}，退回 fovy={args.fovy} 估算（结果只反映自洽性）", file=sys.stderr)
        h = int(args.rgb_size.split("x")[1])
        w = int(args.rgb_size.split("x")[0])
        f = (h / 2.0) / np.tan(np.deg2rad(args.fovy) / 2.0)
        K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.float64)
        dist = np.zeros(5)
        estimated = True
        source = f"fovy={args.fovy}"

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"读不到 {args.image}", file=sys.stderr)
            return 1
    else:
        pipe, _ = open_pipeline(rs, args.rgb_size, args.depth_size)
        try:
            for _ in range(args.warmup):
                frames = pipe.wait_for_frames()
            img = np.asanyarray(frames.get_color_frame().get_data()).copy()
        finally:
            pipe.stop()
        Path(args.outdir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(args.outdir) / "aruco_frame.png"), img)

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        cv2.aruco.DetectorParameters(),
    )
    half = args.tag_side_m / 2.0
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float64)

    corners, ids, _ = detector.detectMarkers(img)
    h, w = img.shape[:2]
    result = {"intrinsics_source": source, "intrinsics_estimated": estimated,
              "image_size": [w, h], "tags": []}

    if ids is None:
        print(f"检测到 0 个标记（{w}x{h}，内参来源 {source}）")
        result["verdict"] = "no_tag"
    else:
        for c, tag_id in zip(corners, ids.flatten()):
            pts = c.reshape(4, 2)
            ok, rvec, tvec = cv2.solvePnP(obj, pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            entry = {"id": int(tag_id)}
            if ok:
                proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
                entry["reprojection_residual_px"] = round(
                    float(np.linalg.norm(proj.reshape(4, 2) - pts, axis=1).mean()), 3)
                entry["distance_m"] = round(float(np.linalg.norm(tvec)), 4)
            result["tags"].append(entry)
        residuals = [t["reprojection_residual_px"] for t in result["tags"] if "reprojection_residual_px" in t]
        if not residuals:
            print("检测到标记但 solvePnP 全部失败", file=sys.stderr)
            result["verdict"] = "pnp_failed"
            return 1
        worst = max(residuals)
        result["worst_residual_px"] = worst
        result["verdict"] = "pass" if worst < 1.0 else "fail_residual"
        print(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"\n最差重投影残差 {worst:.2f} px → {result['verdict']}（验收线 1.0 px）")
        if estimated:
            print("注意：内参是 fovy 估算的，残差偏小不代表几何正确。")

    (Path(args.outdir) / "aruco.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if result.get("verdict") == "pass" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["info", "capture", "aruco", "raw", "plane"])
    ap.add_argument("--outdir", default=str(Path(__file__).with_name("out")))
    ap.add_argument("--rgb-size", default="1280x720", choices=COLOR_MODES)
    ap.add_argument("--depth-size", default="640x480", choices=DEPTH_MODES)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--calib", help="intrinsics.json 路径")
    ap.add_argument("--image", help="aruco 模式改用已有图片")
    ap.add_argument("--tag-side-m", type=float, default=0.036)
    ap.add_argument("--fovy", type=float, default=JS_DEFAULT_FOVY_DEG)
    args = ap.parse_args()
    return {"info": cmd_info, "capture": cmd_capture, "aruco": cmd_aruco,
            "raw": cmd_raw, "plane": cmd_plane}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
