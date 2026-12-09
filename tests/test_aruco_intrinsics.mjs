/**
 * aruco_pnp 内参回归测试：验证「传真实内参」和「猜 fovy」的差别。
 *
 * 做法不依赖相机也不依赖图像：用真实 D435i 内参把一个已知位姿的标定板投影成
 * 四角像素，再把这组像素喂回 solvePlanarPnP，比较恢复出的位姿与真值。
 *
 * 运行：node tests/test_aruco_intrinsics.mjs
 */

import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const pnp = require("../web/webar_pilot/aruco_pnp.js");

const D2R = Math.PI / 180.0;

function rotX(a) {
  const c = Math.cos(a), s = Math.sin(a);
  return [[1, 0, 0], [0, c, -s], [0, s, c]];
}
function rotY(a) {
  const c = Math.cos(a), s = Math.sin(a);
  return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
}
function rotZ(a) {
  const c = Math.cos(a), s = Math.sin(a);
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
}
function mm(A, B) {
  const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      for (let k = 0; k < 3; k++) out[i][j] += A[i][k] * B[k][j];
  return out;
}
function mv(A, v) {
  return [0, 1, 2].map(i => A[i][0] * v[0] + A[i][1] * v[1] + A[i][2] * v[2]);
}

/** 用给定内参把标定板按位姿 (R, t) 投影成检测结果。 */
function synthesizeDetections(K, R, t) {
  const detections = [];
  for (const id of [0, 1, 2, 3]) {
    const corners = pnp.getMarkerWorldCorners(id).map(P => {
      const Pc = mv(R, P);
      const X = Pc[0] + t[0], Y = Pc[1] + t[1], Z = Pc[2] + t[2];
      return [K.fx * (X / Z) + K.cx, K.fy * (Y / Z) + K.cy];
    });
    detections.push({ id, corners });
  }
  return detections;
}

function poseError(R1, t1, R2, t2) {
  const dt = Math.hypot(t1[0] - t2[0], t1[1] - t2[1], t1[2] - t2[2]);
  let trace = 0;
  for (let i = 0; i < 3; i++) trace += (R1[i][0] * R2[i][0] + R1[i][1] * R2[i][1] + R1[i][2] * R2[i][2]);
  const angle = Math.acos(Math.min(1, Math.max(-1, (trace - 1) / 2))) / D2R;
  return { translationMm: dt, rotationDeg: angle };
}

// 真值位姿：相机在板上方 460 mm，俯角约 60°，带一点方位与滚转
const R_TRUE = mm(rotZ(8 * D2R), mm(rotX(60 * D2R), rotY(-5 * D2R)));
const T_TRUE = [12.0, -20.0, 460.0];

const cases = [
  { label: "1280x720 真实内参", size: [1280, 720] },
  { label: "640x480 真实内参", size: [640, 480] },
  { label: "1280x720 fovy=50°（旧默认）", size: [1280, 720], fovy: 50.0 },
  { label: "1280x720 fovy=43.36°（猜对这个型号）", size: [1280, 720], fovy: 43.36 },
];

let failures = 0;
console.log(`真值位姿: t = [${T_TRUE}] mm\n`);
for (const c of cases) {
  const [w, h] = c.size;
  const Kgen = c.fovy !== undefined
    ? pnp.makeIntrinsics(w, h, c.fovy)
    : pnp.makeIntrinsics(w, h, pnp.d435iIntrinsics(w, h));

  // 图像永远用「真实相机」生成，求解时用被测内参
  const Ktrue = pnp.makeIntrinsics(w, h, pnp.d435iIntrinsics(w, h));
  const detections = synthesizeDetections(Ktrue, R_TRUE, T_TRUE);

  const solved = pnp.solvePlanarPnP(detections, w, h, c.fovy !== undefined ? c.fovy : pnp.d435iIntrinsics(w, h));
  if (!solved) {
    console.log(`✗ ${c.label}: solvePlanarPnP 返回 null`);
    failures++;
    continue;
  }
  const err = poseError(R_TRUE, T_TRUE, solved.R, solved.t);
  const fmt = v => (Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(1));
  console.log(
    `${c.label}\n` +
    `  恢复 t = [${solved.t.map(fmt)}] mm   ｆx=${Kgen.fx.toFixed(1)}\n` +
    `  平移误差 ${err.translationMm.toFixed(2)} mm   旋转误差 ${err.rotationDeg.toFixed(3)}°   ` +
    `重投影 RMS ${solved.reprojRmsPx} px`
  );

  // 真实内参必须能自洽恢复；猜 fovy 的只记录偏差，不判失败
  if (c.fovy === undefined && err.translationMm > 1.0) {
    console.log(`  ✗ 误差超过 1 mm`);
    failures++;
  }
  console.log("");
}

// 留出标记残差：同一次拍摄里用 0/1/2 拟合、3 校验，真实内参下应远小于 1 px
const Ktrue = pnp.makeIntrinsics(1280, 720, pnp.d435iIntrinsics(1280, 720));
const detections = synthesizeDetections(Ktrue, R_TRUE, T_TRUE);
const holdoutReal = pnp.holdoutMarkerResidual(detections, 1280, 720, pnp.d435iIntrinsics(1280, 720));
const holdoutGuess = pnp.holdoutMarkerResidual(detections, 1280, 720, 50.0);
console.log(`留出标记残差（真实内参）: ${holdoutReal ? holdoutReal.rms_px.toFixed(4) : "null"} px`);
console.log(`留出标记残差（fovy=50°）: ${holdoutGuess ? holdoutGuess.rms_px.toFixed(4) : "null"} px`);

if (holdoutReal && holdoutReal.rms_px > 0.01) {
  console.log("✗ 真实内参下留出残差应接近 0");
  failures++;
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);
