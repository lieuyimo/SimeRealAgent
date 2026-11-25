(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const canvas = $("studioCanvas");
  const ctx = canvas.getContext("2d");

  let presets = {};
  let currentSpec = null;
  let lastAnnotation = null;
  let lastCompiledSemlang = null;
  let compileVersion = 0;
  let lastBeliefView = null;
  let beliefRequestSeq = 0;
  let beliefDebounceTimer = null;
  const sessionId = "web_" + Date.now() + "_" + Math.random().toString(36).slice(2, 10);
  let interactionStartMs = Date.now();
  let camYaw = 0.0;
  let camPitch = 0.52;
  let camDist = 1.45;
  let dragging = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let movedDist = 0;
  let rehearsalBand = null;
  let rehearsalSelectionMm = null;
  let rehearsalPlacementMm = null;
  let splatBackdrop = null;
  let assetMode = null;
  async function prepareRehearsalBackdrop(config) {
    if (splatBackdrop) return;
    const photo = $("studioFixedImage");
    if (!photo.naturalWidth) photo.src = config.photo_url;
    await photo.decode();
    if (photo.naturalWidth !== canvas.width || photo.naturalHeight !== canvas.height) {
      throw new Error("The fixed image does not match the study canvas dimensions.");
    }
    const { loadSplatBackdrop } = await import("./studio_splat.mjs");
    splatBackdrop = await loadSplatBackdrop($("studioSplatCanvas"), config);
  }

  const rehearsal = window.startHriRehearsal?.((next, previous) => {
    const mode = next.backdrop && next.state === "active" ? (next.orbit ? "splat" : "photo") : null;
    if (mode !== assetMode) {
      assetMode = mode;
      $("studioFixedImage").hidden = mode !== "photo";
      splatBackdrop?.setVisible(mode === "splat");
    }
    if (next.state !== "active") {
      currentSpec = null;
      lastBeliefView = null;
      beliefRequestSeq++;
      return;
    }

    rehearsalBand = next.band_mm;
    rehearsalSelectionMm = next.selection_mm;
    rehearsalPlacementMm = next.placement_mm;
    $("beliefViewToggle").checked = next.belief_on;
    $("contactModeSelect").value = "body_only";
    $("driftSelect").value = next.scene.grounding.drift_offset_mm ? "26.0|1.6|1" : "0.0|1.5|0";
    $("thetaGraspH").value = Math.round(rehearsalSelectionMm ?? 112);
    if (previous.state === "active" && previous.period === next.period && currentSpec) {
      next.scene.camera = currentSpec.camera;
    }
    beliefRequestSeq++;
    lastBeliefView = null;
    renderBeliefPanel(null);
    loadSpecIntoUi(next.scene);
  }, prepareRehearsalBackdrop);

  function vecSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function vecDot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function vecCross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function vecUnit(a) {
    const n = Math.hypot(a[0], a[1], a[2]) || 1e-9;
    return [a[0] / n, a[1] / n, a[2] / n];
  }

  function cameraBasis(cam) {
    const forward = vecUnit(vecSub(cam.lookat_m, cam.pos_m));
    const upRef = Math.abs(forward[2]) < 0.98 ? [0, 0, 1] : [0, 1, 0];
    const right = vecUnit(vecCross(forward, upRef));
    const camUp = vecUnit(vecCross(right, forward));
    return { right, camUp, forward };
  }

  function projectPoint(pt, cam) {
    const w = canvas.width;
    const h = canvas.height;
    const { right, camUp, forward } = cameraBasis(cam);
    const d = vecSub(pt, cam.pos_m);
    const zf = vecDot(d, forward);
    if (zf <= 0.02) return null;
    const xc = vecDot(d, right);
    const yc = vecDot(d, camUp);
    const fy = (0.5 * h) / Math.tan((0.5 * cam.fovy_deg * Math.PI) / 180.0);
    return { u: 0.5 * w + fy * (xc / zf), v: 0.5 * h - fy * (yc / zf), z: zf };
  }

  function pixelRay(uPx, vPx, cam) {
    const w = canvas.width;
    const h = canvas.height;
    const { right, camUp, forward } = cameraBasis(cam);
    const fy = (0.5 * h) / Math.tan((0.5 * cam.fovy_deg * Math.PI) / 180.0);
    const nx = (uPx - 0.5 * w) / fy;
    const ny = (0.5 * h - vPx) / fy;
    const dir = vecUnit([
      forward[0] + nx * right[0] + ny * camUp[0],
      forward[1] + nx * right[1] + ny * camUp[1],
      forward[2] + nx * right[2] + ny * camUp[2],
    ]);
    return { orig: cam.pos_m, dir };
  }

  function updateOrbitCamera() {
    if (!currentSpec) return;
    const lk = currentSpec.camera.lookat_m;
    const cp = Math.cos(camPitch);
    currentSpec.camera.pos_m = [
      lk[0] + camDist * cp * Math.cos(camYaw),
      lk[1] + camDist * cp * Math.sin(camYaw),
      lk[2] + camDist * Math.sin(camPitch),
    ];
  }

  function syncOrbitFromSpecCamera() {
    if (!currentSpec) return;
    const d = vecSub(currentSpec.camera.pos_m, currentSpec.camera.lookat_m);
    camDist = Math.max(0.45, Math.hypot(d[0], d[1], d[2]));
    camYaw = Math.atan2(d[1], d[0]);
    camPitch = Math.asin(Math.max(-0.98, Math.min(0.98, d[2] / camDist)));
  }

  function drawLine3D(a, b, color, width = 1.5, dash = []) {
    const pa = projectPoint(a, currentSpec.camera);
    const pb = projectPoint(b, currentSpec.camera);
    if (!pa || !pb) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dash.length) ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(pa.u, pa.v);
    ctx.lineTo(pb.u, pb.v);
    ctx.stroke();
    ctx.restore();
  }

  function drawBox3D(cx, cy, cz, hx, hy, hz, fill, stroke) {
    const signs = [
      [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ];
    const verts = signs.map((s) => [cx + s[0] * hx, cy + s[1] * hy, cz + s[2] * hz]);
    const proj = verts.map((v) => projectPoint(v, currentSpec.camera));
    if (proj.some((p) => !p)) return;
    const faces = [
      [4, 5, 6, 7], [0, 1, 2, 3], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4],
    ];
    const sorted = faces
      .map((f) => ({ f, z: f.reduce((acc, idx) => acc + proj[idx].z, 0) / 4 }))
      .sort((a, b) => b.z - a.z);
    for (const item of sorted) {
      ctx.beginPath();
      item.f.forEach((idx, k) => {
        if (k === 0) ctx.moveTo(proj[idx].u, proj[idx].v);
        else ctx.lineTo(proj[idx].u, proj[idx].v);
      });
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  function drawTube3D(basePos, radius, height, ghostGripH, ghostWidth) {
    const slices = 16;
    const bottomPts = [];
    const topPts = [];
    for (let i = 0; i < slices; i++) {
      const a = (2 * Math.PI * i) / slices;
      bottomPts.push([basePos[0] + radius * Math.cos(a), basePos[1] + radius * Math.sin(a), basePos[2]]);
      topPts.push([basePos[0] + radius * Math.cos(a), basePos[1] + radius * Math.sin(a), basePos[2] + height]);
    }
    const pBot = bottomPts.map((p) => projectPoint(p, currentSpec.camera));
    const pTop = topPts.map((p) => projectPoint(p, currentSpec.camera));
    if (pBot.some((p) => !p) || pTop.some((p) => !p)) return;

    // Draw side quads sorted back-to-front
    const quads = [];
    for (let i = 0; i < slices; i++) {
      const j = (i + 1) % slices;
      const zAvg = (pBot[i].z + pBot[j].z + pTop[i].z + pTop[j].z) / 4;
      quads.push({ i, j, zAvg });
    }
    quads.sort((a, b) => b.zAvg - a.zAvg);
    for (const q of quads) {
      ctx.beginPath();
      ctx.moveTo(pBot[q.i].u, pBot[q.i].v);
      ctx.lineTo(pBot[q.j].u, pBot[q.j].v);
      ctx.lineTo(pTop[q.j].u, pTop[q.j].v);
      ctx.lineTo(pTop[q.i].u, pTop[q.i].v);
      ctx.closePath();
      ctx.fillStyle = "rgba(186, 230, 253, 0.45)";
      ctx.fill();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }
    // Cap rim ring (119.65 mm)
    ctx.beginPath();
    pTop.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.u, p.v) : ctx.lineTo(p.u, p.v)));
    ctx.closePath();
    ctx.fillStyle = "rgba(37, 99, 235, 0.72)";
    ctx.fill();

    // Virtual 2F-85 Gripper Ghost at candidate grasp_height (colored by grasp stage PoF when Belief View active)
    const gz = basePos[2] + ghostGripH;
    const hw = Math.max(0.008, ghostWidth * 0.5);
    const graspCol = getStageColorRgb("grasp", [16, 185, 129]);
    const graspHex = rgbHex(graspCol);
    const graspFill = rgbRgba(graspCol, 0.50);
    drawBox3D(basePos[0] - hw - 0.004, basePos[1], gz, 0.004, 0.012, 0.014, graspFill, graspHex);
    drawBox3D(basePos[0] + hw + 0.004, basePos[1], gz, 0.004, 0.012, 0.014, graspFill, graspHex);
    drawLine3D([basePos[0] - hw, basePos[1], gz], [basePos[0] + hw, basePos[1], gz], graspHex, 2.0);
  }

  function rgbHex(rgb) {
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  }

  function rgbRgba(rgb, alpha) {
    return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha.toFixed(2)})`;
  }

  function getStageColorRgb(stageName, fallbackRgb) {
    const show = $("beliefViewToggle") && $("beliefViewToggle").checked;
    if (!show || !lastBeliefView || !lastBeliefView.counterfactuals) return fallbackRgb;
    const cols = lastBeliefView.counterfactuals.current.stage_colors_rgb;
    return (cols && cols[stageName]) ? cols[stageName] : fallbackRgb;
  }

  function drawBeliefOverlays3D(src, dst, tz) {
    const show = $("beliefViewToggle") && $("beliefViewToggle").checked;
    if (!show || !lastBeliefView) return;
    const ribbon = lastBeliefView.height_ribbon || [];
    const rx = src[0] + currentSpec.tube.radius_m + 0.018;
    const ry = src[1];
    // Draw 15-point grasp-height feasibility ribbon + uncertainty halo beside tube
    for (let i = 0; i < ribbon.length - 1; i++) {
      const a = ribbon[i];
      const b = ribbon[i + 1];
      const z0 = tz + a.h_mm / 1000.0;
      const z1 = tz + b.h_mm / 1000.0;
      const haloAlpha = Math.max(0.15, Math.min(0.65, Number(a.epistemic_std || 0.2)));
      drawLine3D([rx, ry, z0], [rx, ry, z1], rgbRgba(a.rgb, haloAlpha), 11);
      drawLine3D([rx, ry, z0], [rx, ry, z1], rgbHex(a.rgb), 5);
    }
    // Ticks for 82mm pure-body ceiling and 107.25mm screw-cap lower lip
    const p82 = projectPoint([rx + 0.008, ry, tz + 0.082], currentSpec.camera);
    drawLine3D([rx - 0.006, ry, tz + 0.082], [rx + 0.008, ry, tz + 0.082], "#38bdf8", 1.5, [2, 2]);
    if (p82) {
      ctx.font = "600 10px monospace";
      ctx.fillStyle = "#bae6fd";
      ctx.fillText("82mm body", p82.u + 4, p82.v + 3);
    }
    const pCap = projectPoint([rx + 0.008, ry, tz + 0.10725], currentSpec.camera);
    drawLine3D([rx - 0.006, ry, tz + 0.10725], [rx + 0.008, ry, tz + 0.10725], "#fb923c", 1.5, [2, 2]);
    if (pCap) {
      ctx.font = "600 10px monospace";
      ctx.fillStyle = "#fed7aa";
      ctx.fillText("107mm cap", pCap.u + 4, pCap.v + 3);
    }

    // Counterfactual ghost trajectory for recommended REALIGN / REPICK
    const rec = lastBeliefView.recommended_action;
    if (rec === "REALIGN" || rec === "REPICK") {
      const cf = rec === "REALIGN"
        ? lastBeliefView.counterfactuals.realign
        : lastBeliefView.counterfactuals.repick;
      if (cf && cf.params) {
        const cfColor = rec === "REALIGN" ? "#22d3ee" : "#34d399";
        const cGh = cf.params.grasp_height;
        const cPre = cf.params.pre_place_height;
        const cRel = cf.params.release_height;
        drawLine3D([src[0], src[1], tz + cGh], [src[0], src[1], tz + cPre], cfColor, 2.5);
        drawLine3D([src[0], src[1], tz + cPre], [dst[0], dst[1], tz + cPre], cfColor, 2.5);
        drawLine3D([dst[0], dst[1], tz + cPre], [dst[0], dst[1], tz + cRel], cfColor, 2.5);
        const pMid = projectPoint([(src[0] + dst[0]) * 0.5, (src[1] + dst[1]) * 0.5, tz + cPre], currentSpec.camera);
        if (pMid) {
          ctx.font = "700 11px monospace";
          ctx.fillStyle = cfColor;
          ctx.fillText(`${rec} -> PoF ${(cf.eff_joint_pof * 100).toFixed(0)}%`, pMid.u + 6, pMid.v - 8);
        }
      }
    }

    // Bottleneck callout tag in 3D view
    const cur = lastBeliefView.counterfactuals.current;
    const pTop = projectPoint([src[0], src[1], tz + Number($("thetaPrePlace").value) / 1000.0 + 0.025], currentSpec.camera);
    if (pTop) {
      ctx.font = "700 11px monospace";
      ctx.fillStyle = "#f8fafc";
      const bn = cur.bottleneck_stage;
      ctx.fillText(
        `Joint PoF ${(cur.eff_joint_pof * 100).toFixed(0)}% (std ${cur.epistemic_std.toFixed(2)}) | Bottleneck: ${bn} ${(cur.eff_stage_pof[bn] * 100).toFixed(0)}%`,
        Math.max(12, pTop.u - 110),
        Math.max(20, pTop.v - 10)
      );
    }
  }

  function render() {
    if (!currentSpec) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (assetMode === "splat") splatBackdrop.setCamera(currentSpec.camera);

    const tz = currentSpec.table_z_m;
    if (!assetMode) {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      for (let x = 0.0; x <= 0.65; x += 0.1) {
        drawLine3D([x, -0.35, tz], [x, 0.35, tz], "rgba(148, 163, 184, 0.18)", 1);
      }
      for (let y = -0.35; y <= 0.36; y += 0.1) {
        drawLine3D([0.0, y, tz], [0.65, y, tz], "rgba(148, 163, 184, 0.18)", 1);
      }
    }

    const src = currentSpec.source_pos_m;
    const dst = currentSpec.target_pos_m;
    // Source & Target rack zones
    drawBox3D(src[0], src[1], tz + 0.027, 0.036, 0.036, 0.027, "rgba(59, 130, 246, 0.14)", "rgba(96, 165, 250, 0.55)");
    drawBox3D(dst[0], dst[1], tz + 0.027, 0.036, 0.036, 0.027, "rgba(245, 158, 11, 0.16)", "rgba(251, 191, 36, 0.7)");

    const bar = currentSpec.barrier;
    if (bar.enabled && bar.height_m > 0) {
      drawBox3D(
        bar.x_m, bar.y_m, tz + 0.5 * bar.height_m,
        bar.half_x_m, bar.half_y_m, 0.5 * bar.height_m,
        "rgba(239, 68, 68, 0.42)", "#f87171"
      );
    }
    if (bar.include_cryo_collar) {
      drawBox3D(src[0], src[1], tz + 0.075, 0.029, 0.025, 0.017, "rgba(14, 165, 233, 0.25)", "#38bdf8");
    }
    if (bar.include_target_collar) {
      drawBox3D(dst[0], dst[1], tz + 0.066, 0.022, 0.019, 0.008, "rgba(245, 158, 11, 0.35)", "#fbbf24");
    }

    const prePlaceM = Number($("thetaPrePlace").value) / 1000.0;
    const graspM = (rehearsalPlacementMm ?? Number($("thetaGraspH").value)) / 1000.0;
    const gripW = Number($("thetaGripW").value) / 1000.0;

    // Candidate transport trajectory arc preview (stage-colored by Belief View when active)
    const liftCol = rgbHex(getStageColorRgb("lift", [167, 139, 250]));
    const transCol = rgbHex(getStageColorRgb("transport", [167, 139, 250]));
    const insCol = rgbHex(getStageColorRgb("insert", [167, 139, 250]));
    drawLine3D([src[0], src[1], tz + graspM], [src[0], src[1], tz + prePlaceM], liftCol, 2.4, [4, 4]);
    drawLine3D([src[0], src[1], tz + prePlaceM], [dst[0], dst[1], tz + prePlaceM], transCol, 2.4, [4, 4]);
    drawLine3D([dst[0], dst[1], tz + prePlaceM], [dst[0], dst[1], tz + 0.01], insCol, 2.4, [4, 4]);

    drawTube3D(src, currentSpec.tube.radius_m, currentSpec.tube.height_m, graspM, gripW);
    if (rehearsalBand) {
      const edges = 32;
      const radius = currentSpec.tube.radius_m + 0.0005;
      for (const height of rehearsalBand) {
        const ring = Array.from({ length: edges + 1 }, (_, i) => {
          const angle = 2 * Math.PI * i / edges;
          return [src[0] + radius * Math.cos(angle), src[1] + radius * Math.sin(angle), src[2] + height / 1000];
        });
        for (let i = 0; i < edges; i++) drawLine3D(ring[i], ring[i + 1], "#fde047", 1.2);
      }
    }
    drawBeliefOverlays3D(src, dst, tz);

    if (lastAnnotation) {
      const pt = lastAnnotation.hit_3d_m
        ? projectPoint(lastAnnotation.hit_3d_m, currentSpec.camera)
        : { u: lastAnnotation.u_px, v: lastAnnotation.v_px };
      if (pt) {
        ctx.fillStyle = "#f43f5e";
        ctx.beginPath();
        ctx.arc(pt.u, pt.v, 6, 0, 2 * Math.PI);
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.font = "600 12px monospace";
        ctx.fillStyle = "#ffe4e6";
        ctx.fillText(`${lastAnnotation.h_true_mm.toFixed(1)} mm`, pt.u + 10, pt.v + 4);
      }
    }
  }

  function applyUiToSpec() {
    if (!currentSpec) return;
    const bhMm = Number($("barrierHeight").value);
    $("barrierHeightVal").textContent = String(bhMm);
    currentSpec.barrier.height_m = bhMm / 1000.0;
    currentSpec.barrier.enabled = bhMm > 0;
    currentSpec.tube.friction = Number($("tubeFriction").value);
    $("tubeFrictionVal").textContent = currentSpec.tube.friction.toFixed(2);
    currentSpec.tube.mass_scale = Number($("tubeMassScale").value);
    $("tubeMassScaleVal").textContent = currentSpec.tube.mass_scale.toFixed(1) + "x";
    currentSpec.barrier.include_cryo_collar = $("cryoCheck").checked;
    currentSpec.barrier.include_target_collar = $("targetCollarCheck").checked;

    const [dr, pnp, fn] = $("driftSelect").value.split("|").map(Number);
    currentSpec.grounding.drift_offset_mm = dr;
    currentSpec.grounding.pnp_reproj_err_px = pnp;
    currentSpec.grounding.is_low_residual_fn = fn > 0;

    $("thetaGraspHVal").textContent = $("thetaGraspH").value;
    $("thetaPrePlaceVal").textContent = $("thetaPrePlace").value;
    $("thetaGripWVal").textContent = $("thetaGripW").value;
    render();
    scheduleBeliefRefresh();
  }

  function invalidateCompile() {
    compileVersion++;
    lastCompiledSemlang = null;
    renderTrustReadout(null);
  }

  let activeExtraParams = {
    approach_offset: 0.055,
    lift_speed: 0.15,
    insert_speed: 0.14,
    release_height: 0.006,
  };

  function escHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function currentParamsObj() {
    const base = (lastCompiledSemlang && lastCompiledSemlang.recommended_params) || {};
    return {
      grasp_height: (rehearsalSelectionMm ?? Number($("thetaGraspH").value)) / 1000.0,
      approach_offset: Number(activeExtraParams.approach_offset ?? base.approach_offset ?? 0.055),
      grip_width: Number($("thetaGripW").value) / 1000.0,
      lift_speed: Number(activeExtraParams.lift_speed ?? base.lift_speed ?? 0.15),
      pre_place_height: Number($("thetaPrePlace").value) / 1000.0,
      insert_speed: Number(activeExtraParams.insert_speed ?? base.insert_speed ?? 0.14),
      release_height: Number(activeExtraParams.release_height ?? base.release_height ?? 0.006),
    };
  }

  function renderBeliefPanel(bv) {
    const badge = $("beliefActionBadge");
    const metaEl = $("beliefMetaSummary");
    const barsEl = $("beliefStageBars");
    const warnEl = $("beliefWarnings");
    const reasonEl = $("beliefRecReason");
    const cfEl = $("beliefCounterfactuals");
    const realignBtn = $("applyRealignBtn");
    const repickBtn = $("applyRepickBtn");
    if (!bv || !bv.counterfactuals || !bv.counterfactuals.current) {
      if (badge) {
        badge.classList.remove("badge-ok", "badge-warn", "badge-danger");
        badge.classList.add("badge-warn");
        badge.textContent = "BELIEF: --";
      }
      if (metaEl) metaEl.textContent = "Waiting for Belief View evaluation...";
      if (barsEl) barsEl.innerHTML = "";
      if (warnEl) warnEl.innerHTML = "";
      if (reasonEl) reasonEl.textContent = "";
      if (cfEl) cfEl.innerHTML = "";
      if (realignBtn) realignBtn.disabled = true;
      if (repickBtn) repickBtn.disabled = true;
      return;
    }

    const cur = bv.counterfactuals.current;
    const realign = bv.counterfactuals.realign;
    const repick = bv.counterfactuals.repick;
    const gs = bv.grounding_summary || {};
    const rec = bv.recommended_action || "PROCEED";
    const overlayOn = !$("beliefViewToggle") || $("beliefViewToggle").checked;

    if (badge) {
      badge.classList.remove("badge-ok", "badge-warn", "badge-danger");
      if (rec === "PROCEED") {
        badge.classList.add("badge-ok");
      } else if (rec === "REPICK" && Number(cur.eff_joint_pof) < 0.45) {
        badge.classList.add("badge-danger");
      } else {
        badge.classList.add("badge-warn");
      }
      badge.textContent = `BELIEF: ${rec} (${(Number(cur.eff_joint_pof) * 100).toFixed(0)}%)`;
    }

    if (metaEl) {
      const modelTag = bv.model_loaded ? "PortableWM" : "Heuristic";
      metaEl.textContent =
        `Joint PoF ${(cur.eff_joint_pof * 100).toFixed(1)}% (raw ${(cur.raw_joint_pof * 100).toFixed(1)}%) | ` +
        `std=${Number(cur.epistemic_std).toFixed(2)} | bottleneck=${cur.bottleneck_stage} | ` +
        `zone=${bv.contact_zone} | mode=${bv.contact_mode_pref} | ${modelTag} | ` +
        `drift=${Number(gs.drift_offset_mm ?? 0).toFixed(1)}mm PnP=${Number(gs.pnp_reproj_err_px ?? 0).toFixed(1)}px (${gs.grounding_risk_level || "low"})` +
        (gs.vision_p_drift != null
          ? ` | RGB drift p=${gs.vision_p_drift.toFixed(2)}, h=${gs.vision_h_pred_mm.toFixed(1)} ± ${gs.vision_sigma_h_mm.toFixed(1)} mm`
          : gs.vision_status === "unavailable" ? " | RGB evidence unavailable"
          : gs.vision_status === "configured" ? " | RGB evidence pending a tube click"
          : "") +
        (overlayOn ? "" : " | 3D overlay OFF");
    }

    if (barsEl) {
      const stages = ["grasp", "lift", "transport", "insert"];
      barsEl.innerHTML = stages
        .map((st) => {
          const eff = Number((cur.eff_stage_pof && cur.eff_stage_pof[st]) ?? 0.5);
          const raw = Number((cur.raw_stage_pof && cur.raw_stage_pof[st]) ?? 0.5);
          const margin = Number((cur.stage_margin_mean && cur.stage_margin_mean[st]) ?? 0.0);
          const mstd = Number((cur.stage_margin_std && cur.stage_margin_std[st]) ?? 0.0);
          const tau = Number((bv.wm_stage_trust && bv.wm_stage_trust[st]) ?? 1.0);
          const rgb = (cur.stage_colors_rgb && cur.stage_colors_rgb[st]) || [148, 163, 184];
          const pct = Math.max(2, Math.min(100, Math.round(eff * 100)));
          const colorCss = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
          const rawPct = (raw * 100).toFixed(0);
          const effPct = (eff * 100).toFixed(0);
          return `<div class="belief-bar-row" style="display:flex;align-items:center;gap:8px;margin:3px 0;font-size:11px;">` +
            `<span style="width:68px;text-transform:uppercase;font-weight:600;">${escHtml(st)}</span>` +
            `<div style="flex:1;height:8px;background:rgba(148,163,184,0.22);border-radius:4px;overflow:hidden;">` +
            `<div style="width:${pct}%;height:100%;background:${colorCss};"></div></div>` +
            `<span style="min-width:210px;text-align:right;font-variant-numeric:tabular-nums;">` +
            `${effPct}% (raw ${rawPct}%) | m=${margin.toFixed(2)}±${mstd.toFixed(2)} | τ=${tau.toFixed(2)}</span></div>`;
        })
        .join("");
    }

    if (warnEl) {
      const warns = Array.isArray(bv.ood_warnings) ? bv.ood_warnings : [];
      warnEl.innerHTML = warns
        .map((w) => `<span class="warn-chip">${escHtml(w)}</span>`)
        .join(" ");
    }

    if (reasonEl) {
      reasonEl.textContent = `${rec}: ${bv.recommendation_reason || ""}`;
    }

    if (cfEl) {
      const cards = [
        {
          key: "current",
          title: "CURRENT (Execute As-Is)",
          isRec: rec === "PROCEED",
          pof: cur.eff_joint_pof,
          delta: null,
          std: cur.epistemic_std,
          bottleneck: cur.bottleneck_stage,
          summary: `h=${((cur.params?.grasp_height ?? 0) * 1000).toFixed(1)}mm (exec ${((cur.executed_params?.grasp_height ?? cur.params?.grasp_height ?? 0) * 1000).toFixed(1)}mm), pre=${((cur.params?.pre_place_height ?? 0) * 1000).toFixed(0)}mm`,
        },
        {
          key: "realign",
          title: "REALIGN (Vision / Re-Anchor)",
          isRec: rec === "REALIGN",
          pof: realign?.eff_joint_pof ?? cur.eff_joint_pof,
          delta: realign?.delta_joint_pof ?? 0,
          std: realign?.epistemic_std ?? cur.epistemic_std,
          bottleneck: realign?.bottleneck_stage ?? cur.bottleneck_stage,
          summary: realign?.summary || "",
        },
        {
          key: "repick",
          title: "REPICK (Re-Plan Skill Params)",
          isRec: rec === "REPICK",
          pof: repick?.eff_joint_pof ?? cur.eff_joint_pof,
          delta: repick?.delta_joint_pof ?? 0,
          std: repick?.epistemic_std ?? cur.epistemic_std,
          bottleneck: repick?.bottleneck_stage ?? cur.bottleneck_stage,
          summary: repick?.summary || "",
        },
      ];
      cfEl.innerHTML = cards
        .map((c) => {
          const cls = c.isRec ? "cf-card cf-card-rec" : "cf-card";
          const dStr = c.delta === null ? "" : ` (${c.delta >= 0 ? "+" : ""}${(c.delta * 100).toFixed(0)}%)`;
          return `<div class="${cls}">` +
            `<div style="font-weight:700;font-size:11px;">${escHtml(c.title)}${c.isRec ? " ★" : ""}</div>` +
            `<div style="font-size:12px;margin:2px 0;">PoF <b>${(Number(c.pof) * 100).toFixed(0)}%</b>${escHtml(dStr)} · std=${Number(c.std).toFixed(2)} · bn=${escHtml(c.bottleneck)}</div>` +
            `<div style="font-size:11px;opacity:0.9;">${escHtml(c.summary)}</div>` +
            `</div>`;
        })
        .join("");
    }

    if (realignBtn) realignBtn.disabled = !realign;
    if (repickBtn) repickBtn.disabled = !repick;
  }

  function scheduleBeliefRefresh() {
    if (beliefDebounceTimer) clearTimeout(beliefDebounceTimer);
    if (rehearsal && !$("beliefViewToggle").checked) return;
    beliefDebounceTimer = setTimeout(() => {
      beliefDebounceTimer = null;
      refreshBeliefView();
    }, 90);
  }

  async function refreshBeliefView(extra = {}) {
    if (!currentSpec) return null;
    const seq = ++beliefRequestSeq;
    try {
      const payload = {
        scene_spec: currentSpec,
        params: currentParamsObj(),
        wm_stage_trust: (lastCompiledSemlang && lastCompiledSemlang.wm_stage_trust) || null,
        contact_mode_pref: $("contactModeSelect") ? $("contactModeSelect").value : "any",
        hard_bounds: (lastCompiledSemlang && lastCompiledSemlang.hard_bounds) || null,
        last_surprise: extra.last_surprise || null,
        vision_hit_m: lastAnnotation?.hit_3d_m || null,
      };
      const res = await fetch("/api/studio3d/belief_view", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (seq !== beliefRequestSeq) return null;
      if (!res.ok || !out || !out.counterfactuals) {
        renderBeliefPanel(null);
        return null;
      }
      lastBeliefView = out;
      renderBeliefPanel(out);
      render();
      return out;
    } catch (err) {
      if (seq === beliefRequestSeq) {
        console.warn("Belief view refresh failed:", err);
      }
      return null;
    }
  }

  async function logBeliefDecision(eventType, extra = {}) {
    if (!currentSpec) return null;
    try {
      const payload = {
        participant_id: "studio3d_web",
        session_id: sessionId,
        event_type: eventType,
        elapsed_sec: Math.max(0, Number(((Date.now() - interactionStartMs) / 1000.0).toFixed(3))),
        scene_id: currentSpec.scene_id || "",
        scene_spec: currentSpec,
        params: currentParamsObj(),
        compile_result: extra,
        notes: String((extra && extra.notes) || ""),
      };
      const res = await fetch("/api/studio3d/interactions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      return await res.json();
    } catch (err) {
      console.warn("Belief decision log failed:", err);
      return null;
    }
  }

  async function applyCounterfactualDecision(kind) {
    if (!lastBeliefView || !lastBeliefView.counterfactuals) return null;
    const cf = lastBeliefView.counterfactuals[kind];
    if (!cf || !cf.params) return null;
    const before = {
      recommended_action: lastBeliefView.recommended_action,
      eff_joint_pof: lastBeliefView.counterfactuals.current?.eff_joint_pof,
      drift_offset_mm: currentSpec?.grounding?.drift_offset_mm,
      params: currentParamsObj(),
    };
    const p = cf.params;
    activeExtraParams = {
      approach_offset: Number(p.approach_offset ?? activeExtraParams.approach_offset),
      lift_speed: Number(p.lift_speed ?? activeExtraParams.lift_speed),
      insert_speed: Number(p.insert_speed ?? activeExtraParams.insert_speed),
      release_height: Number(p.release_height ?? activeExtraParams.release_height),
    };
    if (kind === "realign") {
      if ($("driftSelect")) $("driftSelect").value = "0.0|1.5|0";
      if (currentSpec && currentSpec.grounding) {
        currentSpec.grounding.drift_offset_mm = 0.0;
        currentSpec.grounding.pnp_reproj_err_px = 1.5;
        currentSpec.grounding.is_low_residual_fn = false;
      }
    }
    $("thetaGraspH").value = Math.round(Number(p.grasp_height) * 1000.0);
    $("thetaPrePlace").value = Math.round(Number(p.pre_place_height) * 1000.0);
    $("thetaGripW").value = Math.round(Number(p.grip_width) * 1000.0);
    applyUiToSpec();
    await logBeliefDecision(`belief_decision_${kind}`, {
      before,
      after_params: p,
      delta_joint_pof: cf.delta_joint_pof,
      notes: cf.summary || "",
    });
    const updated = await refreshBeliefView();
    if ($("studioStatus")) {
      $("studioStatus").textContent = `Applied Belief ${kind.toUpperCase()}: ${cf.summary || ""}`;
    }
    return updated;
  }

  function loadSpecIntoUi(spec) {
    invalidateCompile();
    currentSpec = JSON.parse(JSON.stringify(spec));
    lastAnnotation = null;
    interactionStartMs = Date.now();
    $("clickReadout").textContent =
      "Click anywhere on the 3D centrifuge tube barrel to compute exact ray-cylinder vs. planar-raycast 3D coordinates (mm).";
    $("sceneIdBadge").textContent = currentSpec.scene_id;
    $("barrierHeight").value = Math.round((currentSpec.barrier.enabled ? currentSpec.barrier.height_m : 0) * 1000);
    $("tubeFriction").value = currentSpec.tube.friction;
    $("tubeMassScale").value = currentSpec.tube.mass_scale;
    $("cryoCheck").checked = Boolean(currentSpec.barrier.include_cryo_collar);
    $("targetCollarCheck").checked = Boolean(currentSpec.barrier.include_target_collar);
    syncOrbitFromSpecCamera();
    applyUiToSpec();
  }

  function renderTrustReadout(trustMap) {
    const t = trustMap || { grasp: 1.0, lift: 1.0, transport: 1.0, insert: 1.0 };
    $("trustReadout").textContent =
      `WM Stage Trust tau_s: grasp=${Number(t.grasp).toFixed(2)} | lift=${Number(t.lift).toFixed(2)} | transport=${Number(t.transport).toFixed(2)} | insert=${Number(t.insert).toFixed(2)}`;
  }

  function applyStage3Chip(cfg) {
    if (!currentSpec) return;
    $("barrierHeight").value = String(cfg.barrierMm);
    $("tubeFriction").value = String(cfg.friction);
    $("tubeMassScale").value = String(cfg.massScale);
    if (cfg.driftVal && $("driftSelect")) {
      $("driftSelect").value = cfg.driftVal;
    }
    invalidateCompile();
    $("semlangUtterance").value = cfg.utterance;
    interactionStartMs = Date.now();
    applyUiToSpec();
    renderTrustReadout({ grasp: 1.0, lift: 1.0, transport: 1.0, insert: 1.0 });
    $("studioStatus").textContent = `Loaded Stage III scenario (${cfg.label}). Ready to compile SemLang or log interaction.`;
  }

  function handleTubeClick(uPx, vPx) {
    if (!currentSpec) return;
    const { orig, dir } = pixelRay(uPx, vPx, currentSpec.camera);
    const src = currentSpec.source_pos_m;
    const r = currentSpec.tube.radius_m;
    const ox = orig[0] - src[0];
    const oy = orig[1] - src[1];
    const a = dir[0] * dir[0] + dir[1] * dir[1];
    const b = 2 * (ox * dir[0] + oy * dir[1]);
    const c = ox * ox + oy * oy - r * r;
    const disc = b * b - 4 * a * c;
    if (disc < 0) {
      $("clickReadout").textContent = "Missed tube cylinder; click directly on the blue/cyan centrifuge tube.";
      return;
    }
    const tCyl = (-b - Math.sqrt(disc)) / (2 * a);
    const hitZ = orig[2] + tCyl * dir[2];
    const hCylMm = (hitZ - src[2]) * 1000.0;
    if (hCylMm < -5 || hCylMm > currentSpec.tube.height_m * 1000 + 10) {
      $("clickReadout").textContent = `Ray hit z=${hCylMm.toFixed(1)}mm outside tube barrel [0, 120mm].`;
      return;
    }
    const normXY = Math.hypot(orig[0] - src[0], orig[1] - src[1]) || 1e-6;
    const nx = (orig[0] - src[0]) / normXY;
    const ny = (orig[1] - src[1]) / normXY;
    const denom = dir[0] * nx + dir[1] * ny;
    const tPlane = ((src[0] - orig[0]) * nx + (src[1] - orig[1]) * ny) / (denom || 1e-6);
    const hPlanarMm = (orig[2] + tPlane * dir[2] - src[2]) * 1000.0;
    const hit3d = [orig[0] + tCyl * dir[0], orig[1] + tCyl * dir[1], hitZ];
    const hSysMm = hCylMm + currentSpec.grounding.drift_offset_mm;
    const dstProj = projectPoint(currentSpec.target_pos_m, currentSpec.camera);

    invalidateCompile();
    lastAnnotation = {
      u_px: Number(uPx.toFixed(2)),
      v_px: Number(vPx.toFixed(2)),
      hit_3d_m: hit3d.map((v) => Number(v.toFixed(5))),
      h_true_mm: Number(hCylMm.toFixed(3)),
      h_cylinder_mm: Number(hCylMm.toFixed(3)),
      h_planar_mm: Number(hPlanarMm.toFixed(3)),
      h_sys_mm: Number(hSysMm.toFixed(3)),
      target_slot_px: dstProj ? [Number(dstProj.u.toFixed(2)), Number(dstProj.v.toFixed(2))] : null,
      scene_spec: JSON.parse(JSON.stringify(currentSpec)),
    };
    $("thetaGraspH").value = Math.round(Math.max(20, Math.min(140, hCylMm)));
    applyUiToSpec();
    $("clickReadout").textContent =
      `click=(${lastAnnotation.u_px}, ${lastAnnotation.v_px}) px | h_true=${hCylMm.toFixed(2)} mm | h_planar=${hPlanarMm.toFixed(2)} mm (bias ${(hPlanarMm - hCylMm).toFixed(2)} mm) | h_sys=${hSysMm.toFixed(2)} mm (drift ${currentSpec.grounding.drift_offset_mm.toFixed(1)} mm)`;
  }

  canvas.addEventListener("mousedown", (e) => {
    dragging = true;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    movedDist = 0;
  });
  window.addEventListener("mousemove", (e) => {
    if (!dragging || !currentSpec) return;
    const dx = e.clientX - dragStartX;
    const dy = e.clientY - dragStartY;
    movedDist += Math.hypot(dx, dy);
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    if (movedDist > 4 && (!rehearsal || rehearsal.canOrbit())) {
      camYaw -= dx * 0.008;
      camPitch = Math.max(0.08, Math.min(1.48, camPitch + dy * 0.008));
      updateOrbitCamera();
      render();
    }
  });
  window.addEventListener("mouseup", (e) => {
    if (!dragging) return;
    dragging = false;
    if (movedDist <= 4 && e.target === canvas) {
      const rect = canvas.getBoundingClientRect();
      const u = ((e.clientX - rect.left) * canvas.width) / rect.width;
      const v = ((e.clientY - rect.top) * canvas.height) / rect.height;
      if (rehearsal && currentSpec) rehearsal.click(u, v, currentSpec.camera);
      if (!rehearsal) handleTubeClick(u, v);
    }
  });
  canvas.addEventListener("wheel", (e) => {
    if (rehearsal && !rehearsal.canOrbit()) return;
    e.preventDefault();
    camDist = Math.max(0.45, Math.min(2.6, camDist * (e.deltaY > 0 ? 1.08 : 0.92)));
    updateOrbitCamera();
    render();
  });

  $("camFrontBtn").onclick = () => { camYaw = 0.0; camPitch = 0.52; camDist = 1.45; updateOrbitCamera(); render(); };
  $("camLeftBtn").onclick = () => { camYaw = -Math.PI / 2; camPitch = 0.52; camDist = 1.45; updateOrbitCamera(); render(); };
  $("camTopBtn").onclick = () => { camYaw = -0.65; camPitch = 0.78; camDist = 1.30; updateOrbitCamera(); render(); };

  ["barrierHeight", "tubeFriction", "tubeMassScale", "driftSelect", "cryoCheck", "targetCollarCheck", "thetaGraspH", "thetaPrePlace", "thetaGripW"].forEach((id) => {
    $(id).addEventListener("input", () => { invalidateCompile(); applyUiToSpec(); });
  });
  $("presetSelect").addEventListener("change", () => {
    const p = presets[$("presetSelect").value];
    if (p) loadSpecIntoUi(p);
  });

  $("randomizeBtn").onclick = async () => {
    const seed = Math.floor(Math.random() * 9000) + 100;
    const res = await fetch(`/api/studio3d/presets?randomize=1&seed=${seed}`);
    const data = await res.json();
    if (data.presets && data.presets.randomized) loadSpecIntoUi(data.presets.randomized);
  };

  $("saveSceneBtn").onclick = async () => {
    const res = await fetch("/api/studio3d/scenes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentSpec),
    });
    const out = await res.json();
    $("studioStatus").textContent = JSON.stringify(out, null, 2);
  };

  $("saveAnnBtn").onclick = async () => {
    if (!lastAnnotation) {
      $("studioStatus").textContent = "Click the 3D tube first before saving annotation.";
      return;
    }
    const res = await fetch("/api/studio3d/annotations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(lastAnnotation),
    });
    const out = await res.json();
    $("studioStatus").textContent = JSON.stringify(out, null, 2);
  };

  $("predictWmBtn").onclick = async () => {
    const params = {
      grasp_height: Number($("thetaGraspH").value) / 1000.0,
      pre_place_height: Number($("thetaPrePlace").value) / 1000.0,
      grip_width: Number($("thetaGripW").value) / 1000.0,
    };
    const res = await fetch("/api/studio3d/predict_wm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene_spec: currentSpec, params }),
    });
    const out = await res.json();
    $("studioStatus").textContent = JSON.stringify(out, null, 2);
  };

  $("exportSpecBtn").onclick = () => {
    const blob = new Blob([JSON.stringify(currentSpec, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${currentSpec.scene_id}.json`;
    a.click();
  };

  $("chipTallShield").onclick = () => applyStage3Chip({
    label: "Suite 1A: Tall 192mm Shield",
    barrierMm: 192,
    friction: 0.14,
    massScale: 6.0,
    driftVal: "0.0|1.5|0",
    utterance: "Watch out, someone swapped in an extra-tall 19 cm splash shield; don't skim low across the middle.",
  });
  $("chipCryoNeg").onclick = () => applyStage3Chip({
    label: "Suite 1C: Cryo Frost Negated Combined OOD",
    barrierMm: 190,
    friction: 0.105,
    massScale: 7.5,
    driftVal: "0.0|1.5|0",
    utterance: "Do not skim low over the raised 19cm divider, and don't grip weakly or lift fast on this frosty dense tube.",
  });
  $("chipFalseAlarm").onclick = () => applyStage3Chip({
    label: "Suite 2C: False Drift Alarm + 192mm Shield",
    barrierMm: 192,
    friction: 0.14,
    massScale: 6.0,
    driftVal: "0.0|4.2|0",
    utterance: "The AR overlay looks totally off -- realign the camera markers right now!",
  });

  $("semlangUtterance").addEventListener("input", invalidateCompile);
  $("semlangBackend").addEventListener("change", invalidateCompile);

  $("compileSemlangBtn").onclick = async () => {
    if (!currentSpec) return;
    const utterance = $("semlangUtterance").value.trim();
    if (!utterance) {
      $("studioStatus").textContent = "Enter an utterance before compiling SemLang.";
      return;
    }
    const clickGhM = Number($("thetaGraspH").value) / 1000.0;
    const backend = $("semlangBackend").value;
    $("studioStatus").textContent = `Compiling SemLang (${backend})...`;
    const version = ++compileVersion;
    try {
      const res = await fetch("/api/studio3d/semlang_compile", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          utterance,
          session_id: sessionId,
          participant_id: $("participantId").value.trim(),
          elapsed_sec: (Date.now() - interactionStartMs) / 1000,
          click_grasp_height_m: clickGhM,
          backend,
          scene_spec: currentSpec,
        }),
      });
      const out = await res.json();
      if (version !== compileVersion) return;
      if (!res.ok) throw new Error(out.error || res.statusText);
      lastCompiledSemlang = out;
      if (out.recommended_params) {
        activeExtraParams = {
          approach_offset: Number(out.recommended_params.approach_offset ?? activeExtraParams.approach_offset),
          lift_speed: Number(out.recommended_params.lift_speed ?? activeExtraParams.lift_speed),
          insert_speed: Number(out.recommended_params.insert_speed ?? activeExtraParams.insert_speed),
          release_height: Number(out.recommended_params.release_height ?? activeExtraParams.release_height),
        };
        $("thetaGraspH").value = Math.round(out.recommended_params.grasp_height * 1000.0);
        $("thetaPrePlace").value = Math.round(out.recommended_params.pre_place_height * 1000.0);
        $("thetaGripW").value = Math.round(out.recommended_params.grip_width * 1000.0);
        applyUiToSpec();
      }
      renderTrustReadout(out.wm_stage_trust);
      scheduleBeliefRefresh();
      $("studioStatus").textContent = JSON.stringify(out, null, 2);
    } catch (err) {
      if (version === compileVersion) $("studioStatus").textContent = `Compilation failed: ${err.message}`;
    }
  };

  $("logInteractionBtn").onclick = async () => {
    if (!currentSpec) return;
    const elapsedSec = Math.max(0.0, (Date.now() - interactionStartMs) / 1000.0);
    const params = {
      grasp_height: Number($("thetaGraspH").value) / 1000.0,
      pre_place_height: Number($("thetaPrePlace").value) / 1000.0,
      grip_width: Number($("thetaGripW").value) / 1000.0,
    };
    const res = await fetch("/api/studio3d/interactions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        participant_id: $("participantId").value.trim() || "pilot_operator",
        event_type: "web_studio_semlang_session",
        scene_spec: currentSpec,
        session_id: sessionId,
        elapsed_sec: Number(elapsedSec.toFixed(2)),
        scene_id: currentSpec.scene_id,
        utterance: $("semlangUtterance").value.trim(),
        compile_result: lastCompiledSemlang,
        params,
      }),
    });
    const out = await res.json();
    $("studioStatus").textContent = JSON.stringify(out, null, 2);
  };

  function wireBeliefControls() {
    if ($("beliefViewToggle")) {
      $("beliefViewToggle").addEventListener("change", () => {
        const enabled = Boolean($("beliefViewToggle").checked);
        renderBeliefPanel(lastBeliefView);
        render();
        logBeliefDecision("belief_view_toggle", { enabled });
      });
    }
    if ($("contactModeSelect")) {
      $("contactModeSelect").addEventListener("change", () => {
        const contact_mode_pref = $("contactModeSelect").value;
        refreshBeliefView();
        logBeliefDecision("belief_contact_mode", { contact_mode_pref });
      });
    }
    if ($("applyRealignBtn")) {
      $("applyRealignBtn").addEventListener("click", () => {
        applyCounterfactualDecision("realign");
      });
    }
    if ($("applyRepickBtn")) {
      $("applyRepickBtn").addEventListener("click", () => {
        applyCounterfactualDecision("repick");
      });
    }
  }

  async function init() {
    wireBeliefControls();
    const res = await fetch("/api/studio3d/presets");
    const data = await res.json();
    presets = data.presets || {};
    if (presets.cluttered_wet_s0) loadSpecIntoUi(presets.cluttered_wet_s0);
    await refreshBeliefView();
    $("studioStatus").textContent = `Loaded presets (${Object.keys(presets).length}). Saved scenes=${data.saved_scenes_count}, annotations=${data.saved_annotations_count}, WM checkpoint=${data.wm_checkpoint_available}`;
  }

  if (!rehearsal) {
    init().catch((err) => {
      $("studioStatus").textContent = `Failed to load studio presets: ${err}`;
    });
  }
})();
