(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WebARArucoPnP = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Official OpenCV DICT_4X4_50 bytesList for IDs 0..3 (MSB-first 4x4 grid, 1 = white, 0 = black)
  const DICT_4X4_50_TOP4 = {
    0: [181, 50],
    1: [15, 154],
    2: [51, 45],
    3: [153, 70],
  };

  // Exact world tabletop coordinates (mm) on calibration_sheet_a4.svg relative to Tube Base (0, 0, 0).
  // +X = right on sheet, +Y = up toward chessboard, +Z = upward normal from table.
  // Marker side = 24.0 mm => half = 12.0 mm. Centers: ID0(-33,+28), ID1(+33,+28), ID2(+33,-28), ID3(-33,-28)
  const BOARD_MARKER_CENTERS = {
    0: [-33.0, 28.0],
    1: [33.0, 28.0],
    2: [33.0, -28.0],
    3: [-33.0, -28.0],
  };
  const MARKER_HALF_MM = 12.0;

  function getMarkerWorldCorners(id) {
    const ctr = BOARD_MARKER_CENTERS[id];
    if (!ctr) return null;
    const cx = ctr[0];
    const cy = ctr[1];
    const h = MARKER_HALF_MM;
    // Canonical order: [TL, TR, BR, BL]
    return [
      [cx - h, cy + h, 0.0],
      [cx + h, cy + h, 0.0],
      [cx + h, cy - h, 0.0],
      [cx - h, cy - h, 0.0],
    ];
  }

  function decodeBytesToBits(b0, b1) {
    const bits = new Array(16);
    for (let i = 0; i < 8; i++) bits[i] = (b0 >> (7 - i)) & 1;
    for (let i = 0; i < 8; i++) bits[8 + i] = (b1 >> (7 - i)) & 1;
    return bits;
  }

  function rotateBitsCCW(bits) {
    const out = new Array(16);
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        out[r * 4 + c] = bits[c * 4 + (3 - r)];
      }
    }
    return out;
  }

  // Precompute all 4 orientations for IDs 0..3.
  // If sample bits read in CW corner order match `rot` CCW rotations of canonical,
  // rotating the corner array forward by `rot` aligns corner[0] with canonical TL!
  const PRECOMPUTED_ROTATIONS = [];
  for (const idStr of Object.keys(DICT_4X4_50_TOP4)) {
    const id = Number(idStr);
    let b = decodeBytesToBits(DICT_4X4_50_TOP4[id][0], DICT_4X4_50_TOP4[id][1]);
    const rots = [];
    for (let rot = 0; rot < 4; rot++) {
      rots.push({ id, rot, bits: b });
      b = rotateBitsCCW(b);
    }
    PRECOMPUTED_ROTATIONS.push(...rots);
  }

  // ---- Dense Linear Algebra Helpers (Homography, Jacobi Eigensolver, 6x6 Gauss) ----

  function solveLinear(A_in, b_in) {
    const n = b_in.length;
    const A = A_in.map((row) => row.slice());
    const b = b_in.slice();
    for (let i = 0; i < n; i++) {
      let piv = i;
      let maxV = Math.abs(A[i][i]);
      for (let r = i + 1; r < n; r++) {
        if (Math.abs(A[r][i]) > maxV) {
          maxV = Math.abs(A[r][i]);
          piv = r;
        }
      }
      if (maxV < 1e-12) return null;
      if (piv !== i) {
        [A[i], A[piv]] = [A[piv], A[i]];
        [b[i], b[piv]] = [b[piv], b[i]];
      }
      const d = A[i][i];
      for (let j = i; j < n; j++) A[i][j] /= d;
      b[i] /= d;
      for (let r = 0; r < n; r++) {
        if (r === i || A[r][i] === 0) continue;
        const f = A[r][i];
        for (let j = i; j < n; j++) A[r][j] -= f * A[i][j];
        b[r] -= f * b[i];
      }
    }
    return b;
  }

  function smallestEigenvectorSym(M_in) {
    const n = M_in.length;
    const A = M_in.map((row) => row.slice());
    const V = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => (i === j ? 1.0 : 0.0))
    );
    for (let iter = 0; iter < 40; iter++) {
      let p = 0, q = 1, maxOff = 0.0;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const av = Math.abs(A[i][j]);
          if (av > maxOff) {
            maxOff = av;
            p = i;
            q = j;
          }
        }
      }
      if (maxOff < 1e-12) break;
      const app = A[p][p], aqq = A[q][q], apq = A[p][q];
      const tau = (aqq - app) / (2.0 * apq);
      const t = tau >= 0 ? 1.0 / (tau + Math.sqrt(1 + tau * tau)) : -1.0 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1.0 / Math.sqrt(1 + t * t);
      const s = t * c;

      A[p][p] = app - t * apq;
      A[q][q] = aqq + t * apq;
      A[p][q] = A[q][p] = 0.0;
      for (let k = 0; k < n; k++) {
        if (k === p || k === q) continue;
        const akp = A[k][p], akq = A[k][q];
        A[k][p] = A[p][k] = c * akp - s * akq;
        A[k][q] = A[q][k] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq;
        V[k][q] = s * vkp + c * vkq;
      }
    }
    let minIdx = 0;
    for (let i = 1; i < n; i++) {
      if (A[i][i] < A[minIdx][minIdx]) minIdx = i;
    }
    return V.map((row) => row[minIdx]);
  }

  function normalizePts2D(pts) {
    let mx = 0, my = 0;
    for (const p of pts) {
      mx += p[0];
      my += p[1];
    }
    mx /= pts.length;
    my /= pts.length;
    let meanDist = 0;
    for (const p of pts) meanDist += Math.hypot(p[0] - mx, p[1] - my);
    meanDist /= pts.length;
    const s = meanDist > 1e-9 ? Math.SQRT2 / meanDist : 1.0;
    const T = [
      [s, 0, -s * mx],
      [0, s, -s * my],
      [0, 0, 1],
    ];
    const normPts = pts.map((p) => [s * (p[0] - mx), s * (p[1] - my)]);
    return { T, normPts };
  }

  function mat3Mul(A, B) {
    const out = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        out[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
      }
    }
    return out;
  }

  function computeHomography(srcPts, dstPts) {
    const n = srcPts.length;
    if (n < 4) return null;
    const { T: Ts, normPts: sp } = normalizePts2D(srcPts);
    const { T: Td, normPts: dp } = normalizePts2D(dstPts);
    const TdInv = [
      [1.0 / Td[0][0], 0, -Td[0][2] / Td[0][0]],
      [0, 1.0 / Td[1][1], -Td[1][2] / Td[1][1]],
      [0, 0, 1],
    ];

    const M = Array.from({ length: 9 }, () => new Array(9).fill(0.0));
    for (let k = 0; k < n; k++) {
      const x = sp[k][0], y = sp[k][1];
      const u = dp[k][0], v = dp[k][1];
      const r1 = [-x, -y, -1, 0, 0, 0, u * x, u * y, u];
      const r2 = [0, 0, 0, -x, -y, -1, v * x, v * y, v];
      for (let i = 0; i < 9; i++) {
        for (let j = 0; j < 9; j++) {
          M[i][j] += r1[i] * r1[j] + r2[i] * r2[j];
        }
      }
    }
    const h = smallestEigenvectorSym(M);
    const Hn = [
      [h[0], h[1], h[2]],
      [h[3], h[4], h[5]],
      [h[6], h[7], h[8]],
    ];
    return mat3Mul(TdInv, mat3Mul(Hn, Ts));
  }

  // ---- Pure-JS Fast ArUco Quad Detector ----

  function cross2(o, a, b) {
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  }

  function convexHull(pts) {
    if (pts.length <= 3) return pts.slice();
    const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
    const lower = [];
    for (const p of sorted) {
      while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
        lower.pop();
      }
      lower.push(p);
    }
    const upper = [];
    for (let i = sorted.length - 1; i >= 0; i--) {
      const p = sorted[i];
      while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
        upper.pop();
      }
      upper.push(p);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  function pointLineDist(p, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) return Math.hypot(p[0] - a[0], p[1] - a[1]);
    return Math.abs(dy * p[0] - dx * p[1] + b[0] * a[1] - b[1] * a[0]) / len;
  }

  function hullToQuad(hull, boundary = null) {
    const n = hull.length;
    if (n < 4) return null;
    // Start with 4 extreme vertices farthest along diagonals / cardinal axes
    let iTL = 0, iTR = 0, iBR = 0, iBL = 0;
    let sMin = Infinity, sMax = -Infinity, dMin = Infinity, dMax = -Infinity;
    for (let i = 0; i < n; i++) {
      const s = hull[i][0] + hull[i][1];
      const d = hull[i][0] - hull[i][1];
      if (s < sMin) { sMin = s; iTL = i; }
      if (s > sMax) { sMax = s; iBR = i; }
      if (d > dMax) { dMax = d; iTR = i; }
      if (d < dMin) { dMin = d; iBL = i; }
    }
    let idxs = Array.from(new Set([iTL, iTR, iBR, iBL])).sort((a, b) => a - b);
    if (idxs.length < 4) {
      idxs = [0, Math.floor(n / 4), Math.floor(n / 2), Math.floor((3 * n) / 4)];
    }

    // Constrained coordinate-descent strictly along cyclic arcs so vertices never collide or cross
    for (let pass = 0; pass < 4; pass++) {
      for (let k = 0; k < 4; k++) {
        const iPrev = idxs[(k + 3) % 4];
        const iNext = idxs[(k + 1) % 4];
        const prev = hull[iPrev];
        const next = hull[iNext];
        const arcLen = (iNext - iPrev + n) % n;
        let bestI = idxs[k];
        let bestD = Math.abs(cross2(prev, hull[bestI], next));
        for (let step = 1; step < arcLen; step++) {
          const i = (iPrev + step) % n;
          const area2 = Math.abs(cross2(prev, hull[i], next));
          if (area2 > bestD) {
            bestD = area2;
            bestI = i;
          }
        }
        idxs[k] = bestI;
      }
    }

    let quad = idxs.map((idx) => hull[idx]);
    // Ensure clockwise winding in image coordinates (TL -> TR -> BR -> BL)
    if (cross2(quad[0], quad[1], quad[2]) < 0) {
      quad = [quad[0], quad[3], quad[2], quad[1]];
    }

    // Verify quad convexity & closeness to hull
    const maxLen = Math.max(
      Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]),
      Math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]),
      Math.hypot(quad[3][0] - quad[2][0], quad[3][1] - quad[2][1]),
      Math.hypot(quad[0][0] - quad[3][0], quad[0][1] - quad[3][1])
    );
    if (maxLen < 12) return null;
    for (const hp of hull) {
      const d = Math.min(
        pointLineDist(hp, quad[0], quad[1]),
        pointLineDist(hp, quad[1], quad[2]),
        pointLineDist(hp, quad[2], quad[3]),
        pointLineDist(hp, quad[3], quad[0])
      );
      if (d > Math.max(4.0, 0.08 * maxLen)) return null;
    }

    // Refine corner positions via least-squares edge lines fit to boundary (or hull) points
    const fitPts = boundary && boundary.length >= 12 ? boundary : hull;
    const edgeBins = [[], [], [], []];
    for (const bp of fitPts) {
      let bestE = 0, bestD = Infinity, bestT = 0;
      for (let e = 0; e < 4; e++) {
        const a = quad[e], b = quad[(e + 1) % 4];
        const d = pointLineDist(bp, a, b);
        if (d < bestD) {
          bestD = d;
          bestE = e;
          const dx = b[0] - a[0], dy = b[1] - a[1];
          const len2 = dx * dx + dy * dy;
          bestT = len2 > 1e-6 ? ((bp[0] - a[0]) * dx + (bp[1] - a[1]) * dy) / len2 : 0.5;
        }
      }
      if (bestD <= 2.2 && bestT >= 0.08 && bestT <= 0.92) {
        edgeBins[bestE].push(bp);
      }
    }
    function fitLine(pts, p0, p1) {
      if (pts.length < 3) {
        const nx0 = p1[1] - p0[1];
        const ny0 = -(p1[0] - p0[0]);
        const nL = Math.hypot(nx0, ny0);
        if (nL < 1e-9) return [0, 1, -p0[1]];
        const ux0 = nx0 / nL, uy0 = ny0 / nL;
        return [ux0, uy0, -(ux0 * p0[0] + uy0 * p0[1])];
      }
      let sx = 0, sy = 0;
      for (const p of pts) { sx += p[0]; sy += p[1]; }
      const ux = sx / pts.length, uy = sy / pts.length;
      let sxx = 0, syy = 0, sxy = 0;
      for (const p of pts) {
        const dx = p[0] - ux, dy = p[1] - uy;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
      }
      const trace = sxx + syy;
      const det = sxx * syy - sxy * sxy;
      const lamMin = 0.5 * (trace - Math.sqrt(Math.max(0, trace * trace - 4 * det)));
      // Normal vector of line is eigenvector for minimum variance eigenvalue (lamMin):
      // Nullspace of [[sxx - lamMin, sxy], [sxy, syy - lamMin]] => [-sxy, sxx - lamMin] or [syy - lamMin, -sxy]
      const c1 = [-sxy, sxx - lamMin];
      const c2 = [syy - lamMin, -sxy];
      const n1 = Math.hypot(c1[0], c1[1]);
      const n2 = Math.hypot(c2[0], c2[1]);
      let nx, ny;
      if (n1 >= n2 && n1 > 1e-8) {
        nx = c1[0] / n1;
        ny = c1[1] / n1;
      } else if (n2 > 1e-8) {
        nx = c2[0] / n2;
        ny = c2[1] / n2;
      } else {
        const tx = p1[0] - p0[0], ty = p1[1] - p0[1];
        const tl = Math.max(1e-9, Math.hypot(tx, ty));
        nx = ty / tl;
        ny = -tx / tl;
      }
      return [nx, ny, -(nx * ux + ny * uy)];
    }
    const lines = [0, 1, 2, 3].map((e) => fitLine(edgeBins[e], quad[e], quad[(e + 1) % 4]));
    const refined = [];
    for (let k = 0; k < 4; k++) {
      const L1 = lines[(k + 3) % 4];
      const L2 = lines[k];
      const det = L1[0] * L2[1] - L2[0] * L1[1];
      if (Math.abs(det) < 1e-6) return quad;
      const ix = (L1[1] * L2[2] - L2[1] * L1[2]) / det;
      const iy = (L2[0] * L1[2] - L1[0] * L2[2]) / det;
      if (Math.hypot(ix - quad[k][0], iy - quad[k][1]) > 8.0) return quad;
      refined.push([ix, iy]);
    }
    return refined;
  }

  function decodeQuadMarker(gray, w, h, quad) {
    const H = computeHomography(
      [
        [0, 0],
        [6, 0],
        [6, 6],
        [0, 6],
      ],
      quad
    );
    if (!H) return null;

    const borderVals = [];
    const innerVals = [];
    const sub = [0.35, 0.5, 0.65];
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        let sum = 0, cnt = 0;
        for (const dy of sub) {
          for (const dx of sub) {
            const gx = c + dx, gy = r + dy;
            const z = H[2][0] * gx + H[2][1] * gy + H[2][2];
            if (Math.abs(z) < 1e-8) continue;
            const px = Math.round((H[0][0] * gx + H[0][1] * gy + H[0][2]) / z);
            const py = Math.round((H[1][0] * gx + H[1][1] * gy + H[1][2]) / z);
            if (px >= 0 && px < w && py >= 0 && py < h) {
              sum += gray[py * w + px];
              cnt++;
            }
          }
        }
        if (cnt === 0) return null;
        const val = sum / cnt;
        if (r === 0 || r === 5 || c === 0 || c === 5) borderVals.push(val);
        else innerVals.push(val);
      }
    }

    const minV = Math.min(...borderVals, ...innerVals);
    const maxV = Math.max(...borderVals, ...innerVals);
    if (maxV - minV < 25) return null;
    const borderMean = borderVals.reduce((a, b) => a + b, 0) / borderVals.length;
    const thresh = 0.5 * (Math.min(...innerVals) + Math.max(...innerVals));
    // Border must be mostly darker than threshold
    const darkBorderCnt = borderVals.filter((v) => v < thresh + 10).length;
    if (darkBorderCnt < 18 || borderMean > thresh) return null;

    const obsBits = innerVals.map((v) => (v > thresh ? 1 : 0));
    let bestMatch = null;
    let bestDist = 99;
    let secondDist = 99;
    for (const entry of PRECOMPUTED_ROTATIONS) {
      let dist = 0;
      for (let i = 0; i < 16; i++) {
        if (obsBits[i] !== entry.bits[i]) dist++;
      }
      if (dist < bestDist) {
        secondDist = bestDist;
        bestDist = dist;
        bestMatch = entry;
      } else if (dist < secondDist) {
        secondDist = dist;
      }
    }
    if (!bestMatch || bestDist > 1 || secondDist === bestDist) return null;

    // Align quad corners so index 0 matches canonical TL corner of the marker.
    // Because rotateBitsCCW shifts canonical indices forward by `rot` (cw corner rot -> canonical 0),
    // canonical TL sits at quad[(0 - rot + 4) % 4].
    const rot = bestMatch.rot;
    const aligned = [
      quad[(0 - rot + 4) % 4],
      quad[(1 - rot + 4) % 4],
      quad[(2 - rot + 4) % 4],
      quad[(3 - rot + 4) % 4],
    ];
    return { id: bestMatch.id, corners: aligned, hammingDist: bestDist };
  }

  function detectArucoMarkers(rgba, width, height) {
    const n = width * height;
    const gray = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const off = i * 4;
      gray[i] = Math.round(0.299 * rgba[off] + 0.587 * rgba[off + 1] + 0.114 * rgba[off + 2]);
    }

    // Integral image for fast O(N) adaptive box thresholding
    const stride = width + 1;
    const integ = new Int32Array((height + 1) * stride);
    for (let y = 0; y < height; y++) {
      let rowSum = 0;
      const inOff = y * width;
      const outOff = (y + 1) * stride;
      const prevOff = y * stride;
      for (let x = 0; x < width; x++) {
        rowSum += gray[inOff + x];
        integ[outOff + x + 1] = integ[prevOff + x + 1] + rowSum;
      }
    }

    const rBox = Math.max(9, Math.round(Math.min(width, height) / 28));
    const bin = new Uint8Array(n);
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - rBox);
      const y1 = Math.min(height - 1, y + rBox);
      const ry0 = y0 * stride;
      const ry1 = (y1 + 1) * stride;
      for (let x = 0; x < width; x++) {
        const x0 = Math.max(0, x - rBox);
        const x1 = Math.min(width - 1, x + rBox);
        const area = (y1 - y0 + 1) * (x1 - x0 + 1);
        const sum = integ[ry1 + x1 + 1] - integ[ry0 + x1 + 1] - integ[ry1 + x0] + integ[ry0 + x0];
        if (gray[y * width + x] * area < sum - 8 * area) {
          bin[y * width + x] = 1;
        }
      }
    }

    const visited = new Uint8Array(n);
    const queue = new Int32Array(n);
    const detectedById = new Map();
    const minArea = Math.max(160, Math.round(0.0005 * n));
    const maxArea = Math.round(0.35 * n);

    for (let idx = 0; idx < n; idx++) {
      if (bin[idx] === 0 || visited[idx]) continue;
      let head = 0, tail = 0;
      queue[tail++] = idx;
      visited[idx] = 1;
      const boundary = [];

      while (head < tail) {
        const cur = queue[head++];
        const cx = cur % width;
        const cy = (cur - cx) / width;
        let isEdge = cx === 0 || cx === width - 1 || cy === 0 || cy === height - 1;
        const nbrs = [
          cx > 0 ? cur - 1 : -1,
          cx + 1 < width ? cur + 1 : -1,
          cy > 0 ? cur - width : -1,
          cy + 1 < height ? cur + width : -1,
        ];
        for (const nb of nbrs) {
          if (nb < 0) continue;
          if (bin[nb] === 0) {
            isEdge = true;
          } else if (!visited[nb]) {
            visited[nb] = 1;
            queue[tail++] = nb;
          }
        }
        if (isEdge) boundary.push([cx, cy]);
      }

      if (tail < minArea || tail > maxArea || boundary.length < 16) continue;
      const hull = convexHull(boundary);
      const quad = hullToQuad(hull, boundary);
      if (!quad) continue;
      const res = decodeQuadMarker(gray, width, height, quad);
      if (!res) continue;
      if (!detectedById.has(res.id) || res.hammingDist < detectedById.get(res.id).hammingDist) {
        detectedById.set(res.id, res);
      }
    }

    return Array.from(detectedById.values()).sort((a, b) => a.id - b.id);
  }

  // ---- Planar Homography PnP Decomposition + Damped Gauss-Newton Refinement ----

  function rodriguesToMat(w) {
    const theta = Math.hypot(w[0], w[1], w[2]);
    if (theta < 1e-10) {
      return [
        [1, -w[2], w[1]],
        [w[2], 1, -w[0]],
        [-w[1], w[0], 1],
      ];
    }
    const kx = w[0] / theta, ky = w[1] / theta, kz = w[2] / theta;
    const c = Math.cos(theta), s = Math.sin(theta), v = 1 - c;
    return [
      [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
      [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
      [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
    ];
  }

  function matToRodrigues(R) {
    const tr = Math.max(-1, Math.min(3, R[0][0] + R[1][1] + R[2][2]));
    const theta = Math.acos(Math.max(-1, Math.min(1, 0.5 * (tr - 1))));
    if (theta < 1e-7) {
      return [
        0.5 * (R[2][1] - R[1][2]),
        0.5 * (R[0][2] - R[2][0]),
        0.5 * (R[1][0] - R[0][1]),
      ];
    }
    const s = 0.5 * theta / Math.sin(theta);
    return [
      s * (R[2][1] - R[1][2]),
      s * (R[0][2] - R[2][0]),
      s * (R[1][0] - R[0][1]),
    ];
  }

  // Intel RealSense D435i 出厂标定（本机实测，rs-enumerate-devices -c / SDK get_intrinsics）。
  // 每个档位单独记录：640x480 与 848x480 是 4:3 裁剪，焦距与 16:9 档位不同，
  // 不能按分辨率从单一档位缩放得到。fx/fy 单位像素，cx/cy 为像素坐标。
  // distortion 全为 0：本机出厂标定没有非零畸变系数，inverse_brown_conrady 退化为恒等映射。
  const D435I_CALIBRATION = {
    source: "rs-enumerate-devices -c @ 2026-12-08, Intel RealSense D435I",
    distortionModel: "inverse_brown_conrady",
    distortionCoeffs: [0.0, 0.0, 0.0, 0.0, 0.0],
    modes: {
      "1920x1080": { fx: 1359.6998, fy: 1358.3455, cx: 971.5905, cy: 550.6702 },
      "1280x720": { fx: 906.4666, fy: 905.5637, cx: 647.727, cy: 367.1134 },
      "960x540": { fx: 679.8499, fy: 679.1727, cx: 485.7952, cy: 275.3351 },
      "848x480": { fx: 604.311, fy: 603.7091, cx: 429.1513, cy: 244.7423 },
      "640x480": { fx: 604.311, fy: 603.7091, cx: 325.1513, cy: 244.7423 },
      "640x360": { fx: 604.311, fy: 603.7091, cx: 325.1513, cy: 183.5567 },
      "424x240": { fx: 604.311, fy: 603.7091, cx: 214.5756, cy: 122.3711 },
      "320x240": { fx: 302.1555, fy: 301.8546, cx: 162.5756, cy: 122.3711 },
      "320x180": { fx: 302.1555, fy: 301.8546, cx: 162.5756, cy: 91.7783 },
    },
  };

  /**
   * 取 D435i 的出厂内参；没有该档位时按宽高比例从最近档位缩放（会有误差，会打警告）。
   * 用途：把"猜 fovy"换成本机真实内参。
   */
  function d435iIntrinsics(width, height) {
    const key = `${Math.round(width)}x${Math.round(height)}`;
    const modes = D435I_CALIBRATION.modes;
    if (modes[key]) return { ...modes[key], width, height, source: key };
    const ref = modes["1280x720"];
    const sx = width / 1280.0;
    const sy = height / 720.0;
    return {
      fx: ref.fx * sx,
      fy: ref.fy * sy,
      cx: ref.cx * sx,
      cy: ref.cy * sy,
      width,
      height,
      source: `scaled_from_1280x720(scale=${sx.toFixed(4)},${sy.toFixed(4)})`,
      warning: "该分辨率无实测内参，按比例缩放，误差未知",
    };
  }

  /**
   * 内参工厂。第三参数可传：
   *   - 数字 = 垂轴 FOV（度），旧行为，兼容保留；
   *   - 对象 = { fx, fy, cx, cy } 直接使用，可选 width/height 做重采样。
   * 传对象是正确用法：D435i 的 fovy 只有 43.36°，按 50° 猜会让 fx 偏小 14.8%。
   */
  function makeIntrinsics(width, height, fovyDegOrCalib = 50.0) {
    if (fovyDegOrCalib && typeof fovyDegOrCalib === "object") {
      const c = fovyDegOrCalib;
      if (!(c.fx > 0) || !(c.fy > 0)) {
        throw new Error("makeIntrinsics: calib.fx / calib.fy 必须为正");
      }
      const cw = c.width || width;
      const ch = c.height || height;
      const sx = width / cw;
      const sy = height / ch;
      return {
        fx: c.fx * sx,
        fy: c.fy * sy,
        cx: (c.cx === undefined ? cw / 2.0 : c.cx) * sx,
        cy: (c.cy === undefined ? ch / 2.0 : c.cy) * sy,
      };
    }
    const fovyRad = (fovyDegOrCalib * Math.PI) / 180.0;
    const fy = (height / 2.0) / Math.tan(fovyRad / 2.0);
    return { fx: fy, fy, cx: width / 2.0, cy: height / 2.0 };
  }

  function solvePlanarPnP(detections, width, height, fovyDegOrCalib = 50.0) {
    if (!detections || detections.length < 1) return null;
    const K = makeIntrinsics(width, height, fovyDegOrCalib);
    const obj2d = [];
    const obj3d = [];
    const img2d = [];
    for (const det of detections) {
      const wc = getMarkerWorldCorners(det.id);
      if (!wc) continue;
      for (let k = 0; k < 4; k++) {
        obj2d.push([wc[k][0], wc[k][1]]);
        obj3d.push(wc[k]);
        img2d.push(det.corners[k]);
      }
    }
    if (obj2d.length < 4) return null;

    const H = computeHomography(obj2d, img2d);
    if (!H) return null;

    const Kinv = [
      [1.0 / K.fx, 0, -K.cx / K.fx],
      [0, 1.0 / K.fy, -K.cy / K.fy],
      [0, 0, 1],
    ];
    let B = mat3Mul(Kinv, H);
    if (B[2][2] < 0) {
      B = B.map((row) => row.map((v) => -v));
    }
    const c1 = [B[0][0], B[1][0], B[2][0]];
    const c2 = [B[0][1], B[1][1], B[2][1]];
    const n1 = Math.hypot(c1[0], c1[1], c1[2]);
    const n2 = Math.hypot(c2[0], c2[1], c2[2]);
    const lam = 2.0 / Math.max(1e-9, n1 + n2);

    let r1 = c1.map((v) => v / Math.max(1e-9, n1));
    const dot12 = r1[0] * c2[0] + r1[1] * c2[1] + r1[2] * c2[2];
    let r2 = [c2[0] - dot12 * r1[0], c2[1] - dot12 * r1[1], c2[2] - dot12 * r1[2]];
    const nr2 = Math.hypot(r2[0], r2[1], r2[2]);
    if (nr2 < 1e-6) return null;
    r2 = r2.map((v) => v / nr2);
    const r3 = [
      r1[1] * r2[2] - r1[2] * r2[1],
      r1[2] * r2[0] - r1[0] * r2[2],
      r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let R0 = [
      [r1[0], r2[0], r3[0]],
      [r1[1], r2[1], r3[1]],
      [r1[2], r2[2], r3[2]],
    ];
    let t = [lam * B[0][2], lam * B[1][2], lam * B[2][2]];
    let stateVec = [...matToRodrigues(R0), t[0], t[1], t[2]];

    function evalReproj(sv) {
      const R = rodriguesToMat(sv.slice(0, 3));
      const tv = sv.slice(3, 6);
      const res = [];
      let sqSum = 0;
      for (let i = 0; i < obj3d.length; i++) {
        const P = obj3d[i];
        const Xc = R[0][0] * P[0] + R[0][1] * P[1] + R[0][2] * P[2] + tv[0];
        const Yc = R[1][0] * P[0] + R[1][1] * P[1] + R[1][2] * P[2] + tv[1];
        const Zc = R[2][0] * P[0] + R[2][1] * P[1] + R[2][2] * P[2] + tv[2];
        const zSafe = Math.max(1.0, Zc);
        const du = K.fx * (Xc / zSafe) + K.cx - img2d[i][0];
        const dv = K.fy * (Yc / zSafe) + K.cy - img2d[i][1];
        res.push(du, dv);
        sqSum += du * du + dv * dv;
      }
      return { res, sqSum, R, tv };
    }

    // 20 iterations of Levenberg-Marquardt numeric-Jacobian refinement
    let damp = 1e-3;
    let cur = evalReproj(stateVec);
    const eps = 1e-5;
    for (let it = 0; it < 20; it++) {
      const m = cur.res.length;
      const J = Array.from({ length: m }, () => new Array(6).fill(0));
      for (let j = 0; j < 6; j++) {
        const svp = stateVec.slice();
        svp[j] += eps;
        const epEval = evalReproj(svp);
        for (let i = 0; i < m; i++) {
          J[i][j] = (epEval.res[i] - cur.res[i]) / eps;
        }
      }
      const JTJ = Array.from({ length: 6 }, () => new Array(6).fill(0));
      const JTr = new Array(6).fill(0);
      for (let i = 0; i < m; i++) {
        for (let r = 0; r < 6; r++) {
          JTr[r] += J[i][r] * cur.res[i];
          for (let c = 0; c < 6; c++) JTJ[r][c] += J[i][r] * J[i][c];
        }
      }
      for (let d = 0; d < 6; d++) JTJ[d][d] += damp * (1.0 + JTJ[d][d]);
      const delta = solveLinear(JTJ, JTr.map((v) => -v));
      if (!delta) break;
      const cand = stateVec.map((v, k) => v + delta[k]);
      const candEval = evalReproj(cand);
      if (candEval.sqSum < cur.sqSum) {
        stateVec = cand;
        cur = candEval;
        damp = Math.max(1e-6, damp * 0.4);
        if (Math.hypot(...delta) < 1e-6) break;
      } else {
        damp *= 5.0;
      }
    }

    const nPts = obj3d.length;
    const reprojRmsPx = Math.sqrt(cur.sqSum / nPts);
    const R = cur.R;
    const tv = cur.tv;
    // Camera world center C_w = -R^T * t
    const camWorld = [
      -(R[0][0] * tv[0] + R[1][0] * tv[1] + R[2][0] * tv[2]),
      -(R[0][1] * tv[0] + R[1][1] * tv[1] + R[2][1] * tv[2]),
      -(R[0][2] * tv[0] + R[1][2] * tv[1] + R[2][2] * tv[2]),
    ];
    const elevDeg =
      (Math.atan2(Math.abs(camWorld[2]), Math.hypot(camWorld[0], camWorld[1])) * 180.0) / Math.PI;

    return {
      R,
      t: tv,
      K,
      camWorldMm: camWorld,
      elevDeg: Number(elevDeg.toFixed(2)),
      reprojRmsPx: Number(reprojRmsPx.toFixed(4)),
      markerCount: detections.length,
    };
  }

  function projectWorldPoint(pose, pw) {
    const R = pose.R, t = pose.t, K = pose.K;
    const Xc = R[0][0] * pw[0] + R[0][1] * pw[1] + R[0][2] * pw[2] + t[0];
    const Yc = R[1][0] * pw[0] + R[1][1] * pw[1] + R[1][2] * pw[2] + t[1];
    const Zc = R[2][0] * pw[0] + R[2][1] * pw[1] + R[2][2] * pw[2] + t[2];
    if (Zc <= 1e-3) return null;
    return [K.fx * (Xc / Zc) + K.cx, K.fy * (Yc / Zc) + K.cy];
  }

  function holdoutMarkerResidual(detections, width, height, fovyDegOrCalib) {
    const holdout = detections.find(marker => marker.id === 3);
    if (!holdout || detections.length < 3) return null;
    const fitted = solvePlanarPnP(detections.filter(marker => marker.id !== 3), width, height, fovyDegOrCalib);
    if (!fitted) return null;
    const projected = getMarkerWorldCorners(3).map(corner => projectWorldPoint(fitted, corner));
    if (projected.some(corner => !corner)) return null;
    const rms = Math.sqrt(projected.reduce((total, [u, v], index) => {
      const [observedU, observedV] = holdout.corners[index];
      return total + (u - observedU) ** 2 + (v - observedV) ** 2;
    }, 0) / projected.length);
    return Number.isFinite(rms) ? { marker_id: 3, rms_px: rms } : null;
  }

  function projectClickToTubeHeight(pose, uPx, vPx, tubeRadiusMm = 14.0) {
    if (!pose) return null;
    const K = pose.K, R = pose.R, C = pose.camWorldMm;
    const dCam = [(uPx - K.cx) / K.fx, (vPx - K.cy) / K.fy, 1.0];
    // d_world = R^T * d_cam
    const dw = [
      R[0][0] * dCam[0] + R[1][0] * dCam[1] + R[2][0] * dCam[2],
      R[0][1] * dCam[0] + R[1][1] * dCam[1] + R[2][1] * dCam[2],
      R[0][2] * dCam[0] + R[1][2] * dCam[1] + R[2][2] * dCam[2],
    ];
    const a = dw[0] * dw[0] + dw[1] * dw[1];
    if (a < 1e-10) return null;

    const sAxis = -(C[0] * dw[0] + C[1] * dw[1]) / a;
    const axisHeightMm = C[2] + sAxis * dw[2];

    const b = 2.0 * (C[0] * dw[0] + C[1] * dw[1]);
    const c = C[0] * C[0] + C[1] * C[1] - tubeRadiusMm * tubeRadiusMm;
    const disc = b * b - 4.0 * a * c;
    let cylinderHeightMm = axisHeightMm;
    let hitCylinder = false;
    if (disc >= 0) {
      const sCyl = (-b - Math.sqrt(disc)) / (2.0 * a);
      if (sCyl > 0) {
        cylinderHeightMm = C[2] + sCyl * dw[2];
        hitCylinder = true;
      }
    }

    return {
      cylinderMm: Number(cylinderHeightMm.toFixed(2)),
      planarAxisMm: Number(axisHeightMm.toFixed(2)),
      parallaxDiffMm: Number((axisHeightMm - cylinderHeightMm).toFixed(2)),
      hitCylinder,
    };
  }

  return {
    DICT_4X4_50_TOP4,
    BOARD_MARKER_CENTERS,
    MARKER_HALF_MM,
    D435I_CALIBRATION,
    d435iIntrinsics,
    getMarkerWorldCorners,
    makeIntrinsics,
    detectArucoMarkers,
    solvePlanarPnP,
    projectWorldPoint,
    holdoutMarkerResidual,
    projectClickToTubeHeight,
  };
});
