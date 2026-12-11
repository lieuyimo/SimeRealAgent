(function () {
  "use strict";

  const ANCHORS = {
    tubeRadiusMm: 14.0,
    capHeightMm: 119.65,
    vanillaHeightMm: 114.65,
    rackDividerMm: 54.0,
    feasibleMinMm: 65.0,
    feasibleMaxMm: 130.0,
    robustMinMm: 85.0,
    robustMaxMm: 130.0,
    edgeCliffMm: 2.5,
    elevDeg: 29.87,
  };

  const state = {
    interfaceMode: "embedded_webar", // "embedded_webar" | "separated_view"
    cameraSource: "synthetic_front", // "synthetic_front" | "live_webcam"
    projectionMode: "cylinder_aware", // "cylinder_aware" | "planar_raycast"
    trueHeightMm: 105.0,
    estHeightMm: null,
    planarEstMm: null,
    cylinderEstMm: null,
    lastClickNorm: null, // {x, y} in [0..1]
    timerStartMs: performance.now(),
    elapsedSec: 0.0,
    clickCount: 0,
    webcamStream: null,
    realignStep: 0, // 0 = inactive, 1 = waiting 0mm click, 2 = waiting 100mm click
    calibZeroY: null, // canvas px
    calib100Y: null, // canvas px
    calibAppliedOffsetMm: 0.0,
    pnpFovyDeg: 50.0,       // 仅作降级：拿不到实机内参时才按 FOV 猜
    pnpCalib: null,         // D435i 出厂内参（{fx,fy,cx,cy,width,height}），按实际流分辨率取
    lastArucoDetections: [],
    lastPnpPose: null,
    lastDetectMs: 0,
    lastClickPx: null,
    routeAClick: null,
    routeASaving: false,
    sessionTrials: [],
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const canvas = $("webarCanvas");
  const ctx = canvas.getContext("2d");
  const video = $("webcamVideo");
  const measurementCanvas = document.createElement("canvas");
  const measurementContext = measurementCanvas.getContext("2d", {willReadFrequently:true});
  let displayedFrame = null;

  function hasRulerReading() {
    const ruler = $("physHTrueInput");
    return ruler.value.trim() !== "" && ruler.checkValidity();
  }

  function syntheticGeometry() {
    // Tube base at y=435 px, 150 mm top at y=115 px => 320 px per 150 mm (approx 2.1333 px/mm)
    const baseY = 435.0;
    const topY = 115.0;
    const pxPerMm = (baseY - topY) / 150.0;
    const centerX = 420.0;
    return { baseY, topY, pxPerMm, centerX };
  }

  function getDriftOffsetMm() {
    const preset = $("driftPreset").value;
    if (state.cameraSource === "live_webcam" && state.calibZeroY !== null && state.calib100Y !== null) {
      return 0.0;
    }
    if (state.calibAppliedOffsetMm !== null && preset === "off") return 0.0;
    if (preset === "upper_10") return 11.0 + state.calibAppliedOffsetMm;
    if (preset === "lower_9") return -9.0 + state.calibAppliedOffsetMm;
    return 0.0;
  }

  function mmToCanvasY(heightMm) {
    const g = syntheticGeometry();
    if (state.cameraSource === "live_webcam" && state.calibZeroY !== null && state.calib100Y !== null) {
      const slope = (state.calib100Y - state.calibZeroY) / 100.0;
      return state.calibZeroY + heightMm * slope;
    }
    return g.baseY - heightMm * g.pxPerMm;
  }

  function canvasYToRawHeightMm(canvasY) {
    const g = syntheticGeometry();
    if (state.cameraSource === "live_webcam" && state.calibZeroY !== null && state.calib100Y !== null) {
      const denom = state.calibZeroY - state.calib100Y;
      if (Math.abs(denom) < 2) return 0.0;
      return ((state.calibZeroY - canvasY) / denom) * 100.0;
    }
    return (g.baseY - canvasY) / g.pxPerMm;
  }

  function computeBothProjections(canvasX, canvasY) {
    // At 29.87 deg oblique view, planar raycast to tube axis omits front surface radius offset:
    // delta_parallax = R * cot(elev) ~ 14 * tan/cos geometry -> calibrated ~ 7.8 mm across AutoBio bench
    const rawMm = Math.max(0.0, Math.min(155.0, canvasYToRawHeightMm(canvasY)));
    const driftMm = getDriftOffsetMm();
    const cylMm = rawMm + driftMm;
    const g = syntheticGeometry();
    const radialFrac = Math.max(0.0, 1.0 - Math.min(1.0, Math.abs(canvasX - g.centerX) / 48.0));
    const parallaxBiasMm = 7.8 * Math.cos((ANCHORS.elevDeg * Math.PI) / 180.0) * (0.65 + 0.35 * radialFrac);
    const planarMm = cylMm + parallaxBiasMm;
    return {
      cylinderMm: Number(cylMm.toFixed(2)),
      planarMm: Number(planarMm.toFixed(2)),
      parallaxBiasMm: Number(parallaxBiasMm.toFixed(2)),
    };
  }

  function updateRouteAButtonState() {
    const isLive = state.cameraSource === "live_webcam" && state.webcamStream !== null;
    const confirmed = $("confirmPhysicalProp").checked;
    const hasMeasurement = state.routeAClick !== null;
    const failed = Boolean(state.routeAClick?.failure_reason);
    const btn = $("btnSaveRouteACam");
    btn.textContent = failed ? "Save failed capture attempt" : "Save camera measurement";
    btn.disabled = state.routeASaving || !(isLive && confirmed && hasMeasurement && (failed || hasRulerReading()));
  }

  function updatePnpReadouts() {
    const dets = state.lastArucoDetections || [];
    const pose = state.lastPnpPose;
    $("outArucoCount").textContent = dets.length > 0 ? `${dets.length}/4 [${dets.map((d) => d.id).join(",")}]` : "0 / 4";
    $("outPnpReproj").textContent = pose ? `${pose.reprojRmsPx.toFixed(2)} px` : "-- px";
    $("outElevDeg").textContent = pose ? `${pose.elevDeg.toFixed(1)} deg` : "-- deg";
    updateRouteAButtonState();
  }

  function updateHonestyBanner() {
    const isLive = state.cameraSource === "live_webcam" && state.webcamStream !== null;
    const confirmed = $("confirmPhysicalProp").checked;
    const pill = $("honestyPill");
    const lbl = $("statLogTarget");
    if (isLive && confirmed) {
      pill.classList.remove("warning");
      pill.classList.add("live-armed");
      lbl.textContent = "LIVE PROP ARMED -> Route A camera_oblique";
    } else {
      pill.classList.remove("live-armed");
      pill.classList.add("warning");
      lbl.textContent = "DEMO -> webar_ui_demo_trials.jsonl";
    }
    updateRouteAButtonState();
  }

  function updateReadouts() {
    $("valTrueHeight").textContent = state.trueHeightMm.toFixed(1);
    if (state.cameraSource === "live_webcam" && $("confirmPhysicalProp").checked) {
      const reference = hasRulerReading() ? Number($("physHTrueInput").value) : null;
      const signed = state.estHeightMm !== null && reference !== null ? state.estHeightMm - reference : null;
      const estimatedText = state.estHeightMm === null ? "-- mm" : `${state.estHeightMm.toFixed(2)} mm`;
      $("outTrueHeight").textContent = reference === null ? "-- mm" : `${reference.toFixed(1)} mm`;
      $("outEstHeight").textContent = estimatedText;
      $("outRouteASys").textContent = estimatedText;
      $("outSignedErr").textContent = signed === null ? "-- mm" : `${signed.toFixed(2)} mm`;
      $("outRouteADelta").textContent = $("outSignedErr").textContent;
      $("outAbsErr").textContent = signed === null ? "-- mm" : `${Math.abs(signed).toFixed(2)} mm`;
      $("cliffAlert").classList.add("hidden");
      updateRouteAButtonState();
      return;
    }
    $("outTrueHeight").textContent = `${state.trueHeightMm.toFixed(1)} mm`;
    if (state.estHeightMm === null) {
      $("outEstHeight").textContent = "-- mm";
      $("outSignedErr").textContent = "-- mm";
      $("outAbsErr").textContent = "-- mm";
      $("outRouteASys").textContent = "-- mm";
      $("outRouteADelta").textContent = "-- mm";
      $("cliffAlert").classList.add("hidden");
      updateRouteAButtonState();
      return;
    }

    const signed = state.estHeightMm - state.trueHeightMm;
    const absErr = Math.abs(signed);
    $("outEstHeight").textContent = `${state.estHeightMm.toFixed(2)} mm`;
    $("outSignedErr").textContent = `${signed >= 0 ? "+" : ""}${signed.toFixed(2)} mm`;
    $("outAbsErr").textContent = `${absErr.toFixed(2)} mm`;
    $("outRouteASys").textContent = `${state.estHeightMm.toFixed(2)} mm`;
    $("outRouteADelta").textContent = `${signed >= 0 ? "+" : ""}${signed.toFixed(2)} mm`;
    updateRouteAButtonState();

    const alertEl = $("cliffAlert");
    alertEl.classList.remove("hidden", "danger", "safe");
    const h = state.estHeightMm;
    if (h > ANCHORS.feasibleMaxMm || h < ANCHORS.feasibleMinMm) {
      alertEl.classList.add("danger");
      alertEl.textContent =
        h > ANCHORS.feasibleMaxMm
          ? `CLIFF ALERT: ${h.toFixed(1)} mm exceeds 130.0 mm ceiling (+2.5 mm cliff causes cap miss / drop). Trigger repick or realign!`
          : `CLIFF ALERT: ${h.toFixed(1)} mm enters rack-divider / slip danger zone (< 65.0 mm). Expect approach/transport failure!`;
    } else if (Math.abs(h - ANCHORS.feasibleMaxMm) <= 2.5 || h < ANCHORS.robustMinMm || absErr > 2.5) {
      alertEl.classList.add("danger");
      alertEl.textContent =
        `SENSITIVITY WARNING: |delta_click| = ${absErr.toFixed(2)} mm or target near 2.5 mm edge cliff / non-monotonic [65, 85] mm band. Recommend realign/repick!`;
    } else {
      alertEl.classList.add("safe");
      alertEl.textContent =
        `ROBUST CORRIDOR [85, 130] mm: Est ${h.toFixed(1)} mm inside flat AutoBio plateau (|delta_click| = ${absErr.toFixed(2)} mm).`;
    }
  }

  function drawSyntheticObliqueScene() {
    const w = canvas.width;
    const h = canvas.height;
    const g = syntheticGeometry();

    // Background laboratory benchtop + oblique perspective chessboard
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#0f172a");
    grad.addColorStop(0.55, "#1e293b");
    grad.addColorStop(1, "#334155");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Perspective chessboard on benchtop plane below y=390
    ctx.save();
    for (let r = 0; r < 6; r++) {
      const y0 = 395 + r * 21;
      const y1 = y0 + 21;
      const topHalf = 180 + r * 26;
      const botHalf = 180 + (r + 1) * 26;
      for (let c = 0; c < 8; c++) {
        const f0 = (c - 4) / 4;
        const f1 = (c + 1 - 4) / 4;
        ctx.beginPath();
        ctx.moveTo(g.centerX + f0 * topHalf, y0);
        ctx.lineTo(g.centerX + f1 * topHalf, y0);
        ctx.lineTo(g.centerX + f1 * botHalf, y1);
        ctx.lineTo(g.centerX + f0 * botHalf, y1);
        ctx.closePath();
        ctx.fillStyle = (r + c) % 2 === 0 ? "rgba(241,245,249,0.22)" : "rgba(15,23,42,0.55)";
        ctx.fill();
      }
    }
    ctx.restore();

    // Separated-view watermark if Condition B is active
    if (state.interfaceMode === "separated_view") {
      ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
      ctx.fillRect(14, 14, 290, 42);
      ctx.strokeStyle = "#38bdf8";
      ctx.strokeRect(14, 14, 290, 42);
      ctx.fillStyle = "#e0f2fe";
      ctx.font = "bold 12px sans-serif";
      ctx.fillText("SEPARATED-VIEW 2D SCHEMATIC MODE", 24, 32);
      ctx.font = "11px sans-serif";
      ctx.fillText("Adjust grasp height via sidebar slider controls", 24, 48);
    }

    // Rack divider (54 mm)
    const dividerY = mmToCanvasY(ANCHORS.rackDividerMm);
    ctx.fillStyle = "rgba(220, 38, 38, 0.22)";
    ctx.fillRect(g.centerX - 110, dividerY, 220, g.baseY - dividerY);
    ctx.strokeStyle = "#f87171";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(g.centerX - 135, dividerY);
    ctx.lineTo(g.centerX + 135, dividerY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#fecaca";
    ctx.font = "11px monospace";
    ctx.fillText("54.0 mm Rack Divider Limit", g.centerX - 245, dividerY + 4);

    // Robust corridor [85, 130] mm & Margin band [65, 85] mm beside tube
    const y130 = mmToCanvasY(130.0);
    const y85 = mmToCanvasY(85.0);
    const y65 = mmToCanvasY(65.0);
    ctx.fillStyle = "rgba(34, 197, 94, 0.16)";
    ctx.fillRect(g.centerX + 46, y130, 88, y85 - y130);
    ctx.fillStyle = "rgba(250, 204, 21, 0.16)";
    ctx.fillRect(g.centerX + 46, y85, 88, y65 - y85);

    ctx.fillStyle = "#86efac";
    ctx.fillText("Robust [85, 130] mm", g.centerX + 52, y130 + 16);
    ctx.fillStyle = "#fde047";
    ctx.fillText("Margin [65, 85] mm", g.centerX + 52, y85 + 16);

    // Translucent 50 mL Centrifuge Tube Cylinder (R=14mm)
    const tubeTopY = mmToCanvasY(ANCHORS.vanillaHeightMm);
    const capTopY = mmToCanvasY(ANCHORS.capHeightMm);
    ctx.fillStyle = "rgba(186, 230, 253, 0.28)";
    ctx.strokeStyle = "#7dd3fc";
    ctx.lineWidth = 2;
    ctx.fillRect(g.centerX - 30, tubeTopY, 60, g.baseY - tubeTopY);
    ctx.strokeRect(g.centerX - 30, tubeTopY, 60, g.baseY - tubeTopY);

    // Screw cap
    ctx.fillStyle = "#2563eb";
    ctx.fillRect(g.centerX - 33, capTopY, 66, tubeTopY - capTopY);
    ctx.fillStyle = "#dbeafe";
    ctx.font = "11px monospace";
    ctx.fillText("119.65 mm Screw Cap", g.centerX - 235, capTopY + 5);

    // Integrated vertical mm ruler (0..150 mm) left of tube
    const rulerX = g.centerX - 58;
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(rulerX, g.baseY);
    ctx.lineTo(rulerX, g.topY);
    ctx.stroke();
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10.5px monospace";
    for (let mm = 0; mm <= 150; mm += 10) {
      const y = mmToCanvasY(mm);
      ctx.beginPath();
      ctx.moveTo(rulerX - 7, y);
      ctx.lineTo(rulerX, y);
      ctx.stroke();
      if (mm % 20 === 0 || mm === 100 || mm === 130) {
        ctx.fillText(`${mm}`, rulerX - 33, y + 3);
      }
    }
  }

  function drawOverlayMarkers() {
    const g = syntheticGeometry();
    // True reference target line
    const trueY = mmToCanvasY(state.trueHeightMm);
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(g.centerX - 80, trueY);
    ctx.lineTo(g.centerX + 80, trueY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#4ade80";
    ctx.font = "bold 11.5px sans-serif";
    ctx.fillText(`True Target: ${state.trueHeightMm.toFixed(1)} mm`, g.centerX + 54, trueY - 5);

    // Realignment calibration markers (0mm & 100mm)
    if (state.calibZeroY !== null) {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(g.centerX - 58, state.calibZeroY, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText("Cal 0 mm", g.centerX - 118, state.calibZeroY + 4);
    }
    if (state.calib100Y !== null) {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(g.centerX - 58, state.calib100Y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillText("Cal 100 mm", g.centerX - 125, state.calib100Y + 4);
    }

    // Clicked estimate & planar vs cylinder visualization
    if (state.estHeightMm !== null) {
      const estY = mmToCanvasY(state.estHeightMm);
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(g.centerX - 48, estY);
      ctx.lineTo(g.centerX + 48, estY);
      ctx.stroke();

      ctx.fillStyle = "#fda4af";
      ctx.beginPath();
      ctx.arc(g.centerX, estY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffe4e6";
      ctx.fillText(`Est: ${state.estHeightMm.toFixed(2)} mm`, g.centerX - 170, estY - 6);

      if (state.projectionMode === "planar_raycast" && state.cylinderEstMm !== null) {
        const cylY = mmToCanvasY(state.cylinderEstMm);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(g.centerX + 18, cylY);
        ctx.lineTo(g.centerX + 18, estY);
        ctx.stroke();
        ctx.fillStyle = "#bae6fd";
        ctx.fillText(
          `Parallax Bias ${(state.estHeightMm - state.cylinderEstMm).toFixed(2)} mm`,
          g.centerX + 54,
          (cylY + estY) / 2
        );
      }
    }
  }

  function drawLiveArucoAndTubeOverlay() {
    const dets = state.lastArucoDetections || [];
    for (const det of dets) {
      const c = det.corners;
      ctx.save();
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(c[0][0], c[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(c[i][0], c[i][1]);
      ctx.closePath();
      ctx.stroke();

      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(c[0][0], c[0][1], 4, 0, Math.PI * 2);
      ctx.fill();

      const cxm = (c[0][0] + c[1][0] + c[2][0] + c[3][0]) * 0.25;
      const cym = (c[0][1] + c[1][1] + c[2][1] + c[3][1]) * 0.25;
      ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
      ctx.fillRect(cxm - 22, cym - 10, 44, 18);
      ctx.fillStyle = "#4ade80";
      ctx.font = "bold 11px monospace";
      ctx.fillText(`ID ${det.id}`, cxm - 17, cym + 3);
      ctx.restore();
    }

    const pose = state.lastPnpPose;
    if (!pose || typeof WebARArucoPnP === "undefined") {
      ctx.save();
      ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
      ctx.fillRect(14, 14, 420, 32);
      ctx.strokeStyle = "#f59e0b";
      ctx.strokeRect(14, 14, 420, 32);
      ctx.fillStyle = "#fde68a";
      ctx.font = "bold 12px sans-serif";
      ctx.fillText("Searching printed A4 ArUco markers (IDs 0-3)...", 24, 34);
      ctx.restore();
      return;
    }

    const p0 = WebARArucoPnP.projectWorldPoint(pose, [0, 0, 0]);
    const pTop = WebARArucoPnP.projectWorldPoint(pose, [0, 0, 150]);
    if (p0 && pTop) {
      ctx.save();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(pTop[0], pTop[1]);
      ctx.stroke();
      ctx.setLineDash([]);

      for (let mm = 0; mm <= 150; mm += 10) {
        const pa = WebARArucoPnP.projectWorldPoint(pose, [-18, 0, mm]);
        const pb = WebARArucoPnP.projectWorldPoint(pose, [0, 0, mm]);
        if (pa && pb) {
          ctx.strokeStyle = mm === 100 || mm === 0 ? "#facc15" : "#bae6fd";
          ctx.lineWidth = mm % 20 === 0 ? 1.8 : 1.0;
          ctx.beginPath();
          ctx.moveTo(pa[0], pa[1]);
          ctx.lineTo(pb[0], pb[1]);
          ctx.stroke();
          if (mm % 20 === 0 || mm === 100) {
            ctx.fillStyle = "#f8fafc";
            ctx.font = "bold 10.5px monospace";
            ctx.fillText(`${mm}`, pa[0] - 26, pa[1] + 3);
          }
        }
      }

      const tl = WebARArucoPnP.projectWorldPoint(pose, [-22, 0, state.trueHeightMm]);
      const tr = WebARArucoPnP.projectWorldPoint(pose, [22, 0, state.trueHeightMm]);
      if (tl && tr && !$("confirmPhysicalProp").checked) {
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(tl[0], tl[1]);
        ctx.lineTo(tr[0], tr[1]);
        ctx.stroke();
        ctx.fillStyle = "#4ade80";
        ctx.font = "bold 11.5px sans-serif";
        ctx.fillText(`h_true ${state.trueHeightMm.toFixed(1)}mm`, tr[0] + 6, tr[1] + 4);
      }

      if (state.estHeightMm !== null) {
        const el = WebARArucoPnP.projectWorldPoint(pose, [-22, 0, state.estHeightMm]);
        const er = WebARArucoPnP.projectWorldPoint(pose, [22, 0, state.estHeightMm]);
        if (el && er) {
          ctx.strokeStyle = "#f43f5e";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(el[0], el[1]);
          ctx.lineTo(er[0], er[1]);
          ctx.stroke();
          ctx.fillStyle = "#ffe4e6";
          ctx.fillText(`h_sys ${state.estHeightMm.toFixed(2)}mm`, er[0] + 6, er[1] - 4);
        }
      }

      if (state.lastClickPx) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(state.lastClickPx[0], state.lastClickPx[1], 6, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  /**
   * 交给 WebARArucoPnP 的内参参数：有实机内参就传对象（会按画布分辨率自动缩放），
   * 否则退回 pnpFovyDeg。D435i 的 vfov 是 43.36°，按默认 50° 猜会让 fx 偏小 14.8%。
   */
  function pnpIntrinsicsArg() {
    return state.pnpCalib || state.pnpFovyDeg;
  }

  function renderFrame() {
    displayedFrame = null;
    const isLiveWebcam = state.cameraSource === "live_webcam" && state.webcamStream !== null;
    if (isLiveWebcam) {
      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
        const targetH = Math.max(360, Math.round((840 * video.videoHeight) / video.videoWidth));
        if (canvas.width !== 840 || canvas.height !== targetH) {
          canvas.width = 840;
          canvas.height = targetH;
        }
        if (measurementCanvas.width !== canvas.width || measurementCanvas.height !== canvas.height) {
          measurementCanvas.width = canvas.width;
          measurementCanvas.height = canvas.height;
        }
        measurementContext.drawImage(video, 0, 0, canvas.width, canvas.height);
        ctx.drawImage(measurementCanvas, 0, 0);
        displayedFrame = {
          timestamp: new Date().toISOString(),
          frame_size_px: [canvas.width, canvas.height],
          source_size_px: [video.videoWidth, video.videoHeight],
        };

        const nowMs = performance.now();
        if (typeof WebARArucoPnP !== "undefined" && nowMs - state.lastDetectMs >= 115) {
          state.lastDetectMs = nowMs;
          const imgData = measurementContext.getImageData(0, 0, canvas.width, canvas.height);
          const dets = WebARArucoPnP.detectArucoMarkers(imgData.data, canvas.width, canvas.height);
          state.lastArucoDetections = dets;
          state.lastPnpPose =
            dets.length >= 1
              ? WebARArucoPnP.solvePlanarPnP(dets, canvas.width, canvas.height, pnpIntrinsicsArg())
              : null;
          if (state.lastPnpPose) {
            $("calibStatusBadge").textContent = `ArUco PnP (${state.lastPnpPose.markerCount}/4, err=${state.lastPnpPose.reprojRmsPx.toFixed(2)}px)`;
            $("calibStatusBadge").className = state.lastPnpPose.reprojRmsPx <= 2.5 ? "badge badge-ok" : "badge badge-warn";
          } else {
            $("calibStatusBadge").textContent = "Searching ArUco 0..3";
            $("calibStatusBadge").className = "badge badge-warn";
          }
          updatePnpReadouts();
        }
        drawLiveArucoAndTubeOverlay();
        if (!state.lastPnpPose && !$("confirmPhysicalProp").checked) {
          drawOverlayMarkers();
        }
      } else {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "bold 14px sans-serif";
        ctx.fillText("Waiting for webcam frames...", 28, 40);
      }
    } else {
      if (canvas.width !== 840 || canvas.height !== 540) {
        canvas.width = 840;
        canvas.height = 540;
      }
      drawSyntheticObliqueScene();
      drawOverlayMarkers();
    }

    state.elapsedSec = (performance.now() - state.timerStartMs) / 1000.0;
    $("timerDisplay").textContent = `${state.elapsedSec.toFixed(2)} s`;
    requestAnimationFrame(renderFrame);
  }

  function handleCanvasClick(evt) {
    if (state.routeASaving) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const cx = (evt.clientX - rect.left) * scaleX;
    const cy = (evt.clientY - rect.top) * scaleY;

    if (state.realignStep === 1) {
      state.calibZeroY = cy;
      state.realignStep = 2;
      $("realignHint").textContent = "Step 2/2: Now click the 100 mm mark on the strip!";
      return;
    }
    if (state.realignStep === 2) {
      state.calib100Y = cy;
      state.realignStep = 0;
      state.calibAppliedOffsetMm = 0.0;
      $("driftPreset").value = "off";
      $("actionSelect").value = "realign";
      $("calibStatusBadge").textContent = "2-Pt Realigned";
      $("calibStatusBadge").className = "badge badge-ok";
      $("realignHint").textContent = "Realignment complete: 0 mm -> 100 mm pixel scale locked.";
      return;
    }

    if (state.interfaceMode === "separated_view") {
      // Condition B enforces slider input rather than direct video overlay clicking
      return;
    }

    state.clickCount += 1;
    $("clickDisplay").textContent = String(state.clickCount);
    state.lastClickPx = [cx, cy];

    state.routeAClick = null;
    if (
      state.cameraSource === "live_webcam" && state.webcamStream !== null &&
      displayedFrame && typeof WebARArucoPnP !== "undefined"
    ) {
      const image = measurementContext.getImageData(0, 0, canvas.width, canvas.height);
      const markers = WebARArucoPnP.detectArucoMarkers(image.data, canvas.width, canvas.height);
      const pose = markers.length ? WebARArucoPnP.solvePlanarPnP(markers, canvas.width, canvas.height, pnpIntrinsicsArg()) : null;
      const projection = pose && WebARArucoPnP.projectClickToTubeHeight(pose, cx, cy, ANCHORS.tubeRadiusMm);
      state.lastPnpPose = pose;
      state.lastArucoDetections = markers;
      const hit = projection?.hitCylinder && Number.isFinite(projection.cylinderMm) && Number.isFinite(projection.planarAxisMm);
      const failureReason = !markers.length ? "no_markers" : !pose ? "pose_unavailable" : !hit ? "no_tube_intersection" : null;
      state.routeAClick = {
        ...displayedFrame,
        capture_id: crypto.randomUUID(),
        click_px: [cx, cy],
        fovy_deg: state.pnpFovyDeg,
        marker_id_count: markers.length,
        markers,
        pose: pose && { R: pose.R, t_mm: pose.t, K: pose.K, camera_world_mm: pose.camWorldMm },
        holdout_marker: pose && WebARArucoPnP.holdoutMarkerResidual(markers, canvas.width, canvas.height, pnpIntrinsicsArg()),
        pnp_reproj_err_px: pose?.reprojRmsPx ?? null,
        elev_deg: pose?.elevDeg ?? null,
        failure_reason: failureReason,
      };
      if (hit) {
        state.cylinderEstMm = projection.cylinderMm;
        state.planarEstMm = projection.planarAxisMm;
        state.estHeightMm = state.projectionMode === "planar_raycast" ? state.planarEstMm : state.cylinderEstMm;
        state.routeAClick.cylinder_mm = state.cylinderEstMm;
        state.routeAClick.planar_mm = state.planarEstMm;
        $("sepGrasp").value = String(Math.max(45, Math.min(135, state.estHeightMm)));
        $("valSepGrasp").textContent = Number($("sepGrasp").value).toFixed(1);
        updateReadouts();
      }
      updatePnpReadouts();
      if (hit && !$("confirmPhysicalProp").checked) return;
    }
    if (state.cameraSource === "live_webcam" && $("confirmPhysicalProp").checked) {
      const failureReason = state.routeAClick?.failure_reason;
      $("routeAFeedback").className = "feedback-msg";
      $("routeAFeedback").textContent = !state.routeAClick ? "Wait for a live frame before clicking."
        : failureReason ? `Capture failed (${failureReason.replaceAll("_", " ")}). Save the attempt before retrying.`
        : "Capture ready. Enter the independent ruler reading and save.";
      if (!state.routeAClick || failureReason) {
        state.estHeightMm = state.cylinderEstMm = state.planarEstMm = null;
        updateReadouts();
      }
      return;
    }
    updateRouteAButtonState();

    const proj = computeBothProjections(cx, cy);
    state.cylinderEstMm = proj.cylinderMm;
    state.planarEstMm = proj.planarMm;
    state.estHeightMm = state.projectionMode === "planar_raycast" ? proj.planarMm : proj.cylinderMm;
    $("sepGrasp").value = String(Math.max(45, Math.min(135, state.estHeightMm)));
    $("valSepGrasp").textContent = Number($("sepGrasp").value).toFixed(1);
    updateReadouts();
  }

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/status");
      const data = await resp.json();
      const c = data.frozen_counts || {};
      $("statRollouts").textContent = String(c.total_mujoco_rollouts ?? "--");
      $("statProj").textContent = String(c.open_source_projections_n ?? "--");
      $("statCamOblique").textContent = `${c.camera_oblique_count ?? 0} pending prop`;
      $("statDemoCount").textContent = String(c.demo_trials_count ?? 0);
    } catch (err) {
      console.warn("Could not fetch /api/status:", err);
    }
  }

  async function loadDemoTrials() {
    try {
      const resp = await fetch("/api/demo-trials");
      const data = await resp.json();
      state.sessionTrials = data.trials || [];
      renderSessionTable();
    } catch (err) {
      console.warn("Could not load demo trials:", err);
    }
  }

  function renderSessionTable() {
    $("sessionCount").textContent = String(state.sessionTrials.length);
    const tbody = $("sessionTable").querySelector("tbody");
    tbody.innerHTML = "";
    const recent = state.sessionTrials.slice(-12).reverse();
    for (const r of recent) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td>${r.interface_mode === "separated_view" ? "Sep" : "WebAR"}</td>` +
        `<td>${r.action_taken}</td>` +
        `<td>${Number(r.system_est_height_mm).toFixed(1)}</td>` +
        `<td>${Number(r.abs_error_mm).toFixed(2)}</td>` +
        `<td>${Number(r.human_time_sec).toFixed(1)}</td>` +
        `<td>${r.source_backend}</td>`;
      tbody.appendChild(tr);
    }
  }

  async function submitTrial() {
    const fb = $("submitFeedback");
    fb.className = "feedback-msg";
    if (state.cameraSource === "live_webcam" && $("confirmPhysicalProp").checked) {
      fb.textContent = "Use the Route A camera controls to save the physical measurement.";
      return;
    }
    if (state.estHeightMm === null) {
      fb.className = "feedback-msg error";
      fb.textContent = "Click a height on the tube (or apply Separated-View sliders) first.";
      return;
    }

    const isLive = state.cameraSource === "live_webcam" && state.webcamStream !== null;
    const confirmed = $("confirmPhysicalProp").checked;
    const payload = {
      is_live_webcam: isLive,
      confirm_physical_prop: confirmed,
      interface_mode: state.interfaceMode,
      projection_mode: state.projectionMode,
      action_taken: $("actionSelect").value,
      true_height_mm: Number(state.trueHeightMm.toFixed(4)),
      system_est_height_mm: Number(state.estHeightMm.toFixed(4)),
      grasp_height_mm: Number(state.estHeightMm.toFixed(4)),
      human_time_sec: Number(state.elapsedSec.toFixed(3)),
      click_count: state.clickCount,
      notes: $("trialNotes").value.trim(),
      nasa_tlx: {
        mental: Number($("tlxMental").value),
        physical: Number($("tlxPhysical").value),
        temporal: Number($("tlxTemporal").value),
        performance: Number($("tlxPerf").value),
        effort: Number($("tlxEffort").value),
        frustration: Number($("tlxFrust").value),
      },
    };

    try {
      const resp = await fetch("/api/trial", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        fb.className = "feedback-msg error";
        fb.textContent = data.error || "Failed to record trial";
        return;
      }
      fb.textContent = `Saved ${data.record.trial_id} -> ${data.stored_target} (|delta|=${data.record.abs_error_mm ?? "?"} mm)`;
      await refreshStatus();
      await loadDemoTrials();
    } catch (err) {
      fb.className = "feedback-msg error";
      fb.textContent = `Server error: ${err}`;
    }
  }

  async function refreshRouteACam() {
    try {
      const resp = await fetch("/api/route-a/camera-oblique");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const el = $("statRouteACamCount");
      if (el) el.textContent = `${data.count} measured, ${data.failed_count} failed`;
      return data;
    } catch (err) {
      console.warn("Could not fetch /api/route-a/camera-oblique:", err);
    }
  }

  function getSelectedViewTag() {
    const sel = $("viewTagSelect").value;
    if (sel === "custom") {
      return ($("viewTagCustom").value || "").trim() || "oblique_custom";
    }
    return sel;
  }

  async function saveRouteACamRecord() {
    if (state.routeASaving) return;
    const fb = $("routeAFeedback");
    fb.className = "feedback-msg";
    const isLive = state.cameraSource === "live_webcam" && state.webcamStream !== null;
    if (!isLive || !$("confirmPhysicalProp").checked) {
      fb.className = "feedback-msg error";
      fb.textContent = "Activate live webcam and check physical A4 + tube confirmation first.";
      return;
    }
    const measurement = state.routeAClick;
    if (!measurement) {
      fb.className = "feedback-msg error";
      fb.textContent = "Click the tube with ArUco markers visible to record a paired pose and height.";
      return;
    }
    const ruler = $("physHTrueInput");
    if (!measurement.failure_reason && !hasRulerReading()) {
      fb.className = "feedback-msg error";
      fb.textContent = "Enter the height measured with the independent ruler.";
      return;
    }

    const payload = {
      ...measurement,
      is_live_webcam: true,
      view_tag: getSelectedViewTag(),
      projection_mode: state.projectionMode,
      notes: $("trialNotes").value.trim(),
    };
    if (!measurement.failure_reason) {
      payload.h_true_mm = Number(ruler.value);
      payload.h_sys_mm = state.projectionMode === "planar_raycast" ? measurement.planar_mm : measurement.cylinder_mm;
    }

    state.routeASaving = true;
    updateRouteAButtonState();
    try {
      const resp = await fetch("/api/route-a/camera-oblique", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        fb.className = "feedback-msg error";
        fb.textContent = data.error || "Failed to save camera capture.";
        return;
      }
      const r = data.record;
      state.routeAClick = null;
      ruler.value = "";
      updateReadouts();
      fb.textContent = r.failure_reason ? `Saved failed capture [${r.view_tag}]: ${r.failure_reason.replaceAll("_", " ")}.`
        : `Saved [${r.view_tag}] | height=${r.h_sys_mm.toFixed(2)} mm, ruler=${r.h_true_mm.toFixed(1)} mm, ` +
          `error=${r.delta_click_mm.toFixed(2)} mm, PnP=${r.pnp_reproj_err_px.toFixed(2)} px`;
      refreshRouteACam();
    } catch (err) {
      fb.className = "feedback-msg error";
      fb.textContent = `Server error: ${err}`;
    } finally {
      state.routeASaving = false;
      updateRouteAButtonState();
    }
  }

  async function exportRouteACamJsonl(failures) {
    const data = await refreshRouteACam();
    if (!data) {
      $("routeAFeedback").textContent = "Could not load captures for export.";
      return;
    }
    const rows = failures ? data.failed_attempts : data.trials;
    const lines = rows.map((r) => JSON.stringify(r) + "\n").join("");
    const blob = new Blob([lines], { type: "application/x-ndjson" });
    const a = document.createElement("a");
    const url = URL.createObjectURL(blob);
    a.href = url;
    a.download = failures ? "camera_oblique_failed_attempts.jsonl" : "camera_oblique_trials.jsonl";
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // Event bindings
  $("tabEmbedded").addEventListener("click", () => {
    state.interfaceMode = "embedded_webar";
    $("tabEmbedded").classList.add("active");
    $("tabSeparated").classList.remove("active");
    $("embeddedControls").classList.remove("hidden");
    $("separatedControls").classList.add("hidden");
  });

  $("tabSeparated").addEventListener("click", () => {
    state.interfaceMode = "separated_view";
    $("tabSeparated").classList.add("active");
    $("tabEmbedded").classList.remove("active");
    $("separatedControls").classList.remove("hidden");
    $("embeddedControls").classList.add("hidden");
  });

  $("cameraSource").addEventListener("change", () => {
    state.cameraSource = $("cameraSource").value;
    const isWebcam = state.cameraSource === "live_webcam";
    $("btnStartWebcam").disabled = !isWebcam;
    $("btnStopWebcam").disabled = !isWebcam;
    if (!isWebcam && state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
      state.lastArucoDetections = [];
      state.lastPnpPose = null;
      state.routeAClick = null;
      video.classList.add("hidden");
      video.classList.remove("video-bg-stream");
    }
    state.estHeightMm = state.cylinderEstMm = state.planarEstMm = null;
    $("physHTrueInput").value = "";
    updatePnpReadouts();
    updateHonestyBanner();
    updateReadouts();
  });

  $("confirmPhysicalProp").addEventListener("change", () => {
    state.routeAClick = null;
    state.estHeightMm = state.cylinderEstMm = state.planarEstMm = null;
    $("physHTrueInput").value = "";
    updateHonestyBanner();
    updateReadouts();
  });
  $("physHTrueInput").addEventListener("input", updateReadouts);

  $("btnStartWebcam").addEventListener("click", async () => {
    try {
      // 1920x1080 / 1280x720 / 960x540 / 848x480 / 640x480 是 D435i 的 UVC 档位。
      // 补充3 要求与 AutoBio+ 官方一致：640x480 4:3、30 fps。
      // 注意 640x480 是 4:3 裁剪（hfov 55.8°），与 1280x720 的 70.4° 不是同一视场，
      // 所以内参必须按实际档位查表，不能从别的档位缩放。
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      });
      state.webcamStream?.getTracks().forEach(track => track.stop());
      state.webcamStream = stream;

      const track = stream.getVideoTracks()[0];
      const settings = track.getSettings();
      const sw = Math.round(settings.width || 0);
      const sh = Math.round(settings.height || 0);
      if (sw > 0 && sh > 0 && typeof WebARArucoPnP !== "undefined") {
        state.pnpCalib = WebARArucoPnP.d435iIntrinsics(sw, sh);
      } else {
        state.pnpCalib = null;
      }

      state.routeAClick = null;
      video.srcObject = stream;
      video.classList.remove("hidden");
      video.classList.add("video-bg-stream");
      updatePnpReadouts();
      updateHonestyBanner();

      const calibNote = state.pnpCalib
        ? `内参 ${state.pnpCalib.source}${state.pnpCalib.warning ? "（缩放，误差未知）" : "（出厂标定）"}`
        : "内参退化为 fovy 猜测";
      $("submitFeedback").className = "feedback-msg";
      $("submitFeedback").textContent =
        `Webcam ${sw}x${sh} @ ${(settings.frameRate || 0).toFixed(0)}fps (${track.label || "unknown"}); ${calibNote}.`;
    } catch (err) {
      $("submitFeedback").className = "feedback-msg error";
      $("submitFeedback").textContent = `Webcam unavailable (${err.message}); staying in safe synthetic mode.`;
    }
  });

  $("btnStopWebcam").addEventListener("click", () => {
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
      state.lastArucoDetections = [];
      state.lastPnpPose = null;
      state.pnpCalib = null;
      state.routeAClick = null;
      video.classList.add("hidden");
      video.classList.remove("video-bg-stream");
    }
    $("physHTrueInput").value = "";
    state.estHeightMm = state.cylinderEstMm = state.planarEstMm = null;
    updatePnpReadouts();
    updateHonestyBanner();
    updateReadouts();
  });

  $("projectionMode").addEventListener("change", () => {
    state.projectionMode = $("projectionMode").value;
    if (state.cylinderEstMm !== null && state.planarEstMm !== null) {
      state.estHeightMm = state.projectionMode === "planar_raycast" ? state.planarEstMm : state.cylinderEstMm;
      updateReadouts();
    }
  });

  $("driftPreset").addEventListener("change", () => {
    const val = $("driftPreset").value;
    if (val === "off") {
      $("calibStatusBadge").textContent = "Calibrated";
      $("calibStatusBadge").className = "badge badge-ok";
    } else {
      $("calibStatusBadge").textContent = "Oblique Drift Uncalibrated";
      $("calibStatusBadge").className = "badge badge-warn";
    }
  });

  $("trueHeightSlider").addEventListener("input", () => {
    state.trueHeightMm = Number($("trueHeightSlider").value);
    updateReadouts();
  });

  $("viewTagSelect").addEventListener("change", () => {
    if ($("viewTagSelect").value === "custom") {
      $("viewTagCustom").classList.remove("hidden");
    } else {
      $("viewTagCustom").classList.add("hidden");
    }
  });

  $("webcamFovyInput").addEventListener("input", () => {
    state.routeAClick = null;
    updateRouteAButtonState();
    const v = Number($("webcamFovyInput").value);
    if (Number.isFinite(v) && v >= 20 && v <= 110) {
      state.pnpFovyDeg = v;
    }
  });

  $("btnRandomTarget").addEventListener("click", () => {
    state.trueHeightMm = Number((75 + Math.random() * 50).toFixed(1));
    $("trueHeightSlider").value = String(state.trueHeightMm);
    state.estHeightMm = null;
    state.lastClickPx = null;
    state.routeAClick = null;
    updateRouteAButtonState();
    state.clickCount = 0;
    $("clickDisplay").textContent = "0";
    state.timerStartMs = performance.now();
    updateReadouts();
  });

  $("btnStartTimer").addEventListener("click", () => {
    state.timerStartMs = performance.now();
    state.clickCount = 0;
    state.estHeightMm = null;
    state.lastClickPx = null;
    state.routeAClick = null;
    updateRouteAButtonState();
    $("clickDisplay").textContent = "0";
    updateReadouts();
  });

  $("btnStartRealign").addEventListener("click", () => {
    state.realignStep = 1;
    state.routeAClick = null;
    updateRouteAButtonState();
    state.calibZeroY = null;
    state.calib100Y = null;
    $("realignHint").textContent = "Step 1/2: Click the 0 mm tick on the vertical ruler!";
  });

  ["sepGrasp", "sepPrePlace", "sepGrip", "sepInsert"].forEach((id) => {
    $(id).addEventListener("input", () => {
      $("valSepGrasp").textContent = Number($("sepGrasp").value).toFixed(1);
      $("valSepPrePlace").textContent = Number($("sepPrePlace").value).toFixed(3);
      $("valSepGrip").textContent = Number($("sepGrip").value).toFixed(2);
      $("valSepInsert").textContent = Number($("sepInsert").value).toFixed(3);
    });
  });

  $("btnApplySeparated").addEventListener("click", () => {
    state.clickCount += 1;
    $("clickDisplay").textContent = String(state.clickCount);
    state.estHeightMm = Number($("sepGrasp").value);
    state.cylinderEstMm = state.estHeightMm;
    updateReadouts();
  });

  canvas.addEventListener("click", handleCanvasClick);
  $("btnSubmitTrial").addEventListener("click", submitTrial);
  $("btnSaveRouteACam").addEventListener("click", saveRouteACamRecord);
  $("btnExportRouteACam").addEventListener("click", () => exportRouteACamJsonl(false));
  $("btnExportRouteAFailures").addEventListener("click", () => exportRouteACamJsonl(true));

  $("btnExportJson").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.sessionTrials, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "webar_ui_session_trials.json";
    a.click();
  });

  updatePnpReadouts();
  updateHonestyBanner();
  updateReadouts();
  refreshStatus();
  refreshRouteACam();
  loadDemoTrials();
  requestAnimationFrame(renderFrame);
})();
