/**
 * 用**浏览器那一份** aruco_pnp.js 跑真实相机帧，验证端到端链路。
 *
 * 前置：python3 probe_camera.py raw   →  out/frame.rgba + out/frame.json
 * 运行：node experiments/realsense_camera_20261208/detect.mjs [outdir]
 *
 * 这里刻意不重写检测器：调用的就是 studio_3d / app.js 在浏览器里用的同一个模块，
 * 所以这个脚本通过，浏览器路径就是通的。
 */

import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = dirname(fileURLToPath(import.meta.url));
const pnp = require(join(here, "../../web/webar_pilot/aruco_pnp.js"));

const outdir = process.argv[2] || join(here, "out");
const meta = JSON.parse(readFileSync(join(outdir, "frame.json"), "utf8"));
const rgba = new Uint8ClampedArray(readFileSync(join(outdir, "frame.rgba")));

const { width, height } = meta;
if (rgba.length !== width * height * 4) {
  console.error(`帧尺寸不符: ${rgba.length} != ${width * height * 4}`);
  process.exit(2);
}

console.log(`帧 ${width}x${height}  内参来源: 相机实时 fx=${meta.intrinsics.fx.toFixed(2)}`);

const calib = pnp.d435iIntrinsics(width, height);
console.log(`出厂内参(${calib.source}): fx=${calib.fx.toFixed(3)} fy=${calib.fy.toFixed(3)} ` +
            `cx=${calib.cx.toFixed(3)} cy=${calib.cy.toFixed(3)}`);

const t0 = performance.now();
const detections = pnp.detectArucoMarkers(rgba, width, height);
const dtMs = performance.now() - t0;
console.log(`检测到 ${detections.length} 个标记（${dtMs.toFixed(1)} ms）`);
for (const d of detections) {
  console.log(`  id=${d.id} hamming=${d.hammingDist} corners=` +
              d.corners.map(([u, v]) => `(${u.toFixed(1)},${v.toFixed(1)})`).join(" "));
}

if (detections.length === 0) {
  console.log("\n没有标记。把 A4 板（calibration_sheet_a4.pdf，按 100% 打印）放进画面再跑。");
  process.exit(1);
}

const pose = pnp.solvePlanarPnP(detections, width, height, calib);
if (!pose) {
  console.error("检测到标记但 PnP 失败");
  process.exit(1);
}
console.log(`\n位姿 t=[${pose.t.map(v => v.toFixed(2))}] mm  ` +
            `重投影 RMS ${pose.reprojRmsPx} px  相机高度 ${pose.elevDeg}°`);

const holdout = pnp.holdoutMarkerResidual(detections, width, height, calib);
if (holdout) {
  const gate = 1.0;
  console.log(`留出标记 ID3 残差 ${holdout.rms_px.toFixed(3)} px → ` +
              `${holdout.rms_px < gate ? "通过" : "未通过"}（阈值 ${gate} px）`);
  process.exit(holdout.rms_px < gate ? 0 : 1);
}
console.log("未检测到 ID3，无法做留出校验（需要至少 3 个标记且含 ID3）");
process.exit(1);
