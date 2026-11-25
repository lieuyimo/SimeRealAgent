(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const canvas = $("roboCanvas");
  const ctx = canvas.getContext("2d");
  const chestVideo = $("chestVideo");
  const headVideo = $("headVideo");
  const chestImg = $("chestImg");
  const headImg = $("headImg");

  const state = {
    activeSplit: "formal10", // "formal10" | "demo5"
    manifest: null,
    episodes: [],
    currentEp: null,
    displayMode: "keyframe", // "keyframe" | "video"
    moment: "pre_grasp", // Default to arm-free Pre-Grasp tabletop WebAR view
    refMode: "post_place", // "post_place" | "head" | "approach_chest"
    frameIndex: 0,
    activeTool: "barrel_top",
    points: {
      barrel_top: null,
      barrel_bottom: null,
      grasp_point: null,
      target_slot: null,
    },
    clickCount: 0,
    timerStartMs: performance.now(),
    elapsedSec: 0.0,
    annotations: [],
  };

  function mediaUrl(relPath) {
    return `/robocoin-media/${state.activeSplit}/${relPath}`;
  }

  function normHeightInfo() {
    const top = state.points.barrel_top;
    const bot = state.points.barrel_bottom;
    const grasp = state.points.grasp_point;
    if (!top || !bot || !grasp) return null;
    const dx = top[0] - bot[0];
    const dy = top[1] - bot[1];
    const lenSq = dx * dx + dy * dy;
    if (lenSq < 1e-6) return null;
    const raw = ((grasp[0] - bot[0]) * dx + (grasp[1] - bot[1]) * dy) / lenSq;
    const clamped = Math.max(0.0, Math.min(1.0, raw));
    const simPreviewMm = clamped * 119.65;
    return { raw, clamped, simPreviewMm };
  }

  function updateReadouts() {
    const nh = normHeightInfo();
    $("outNormHeight").textContent = nh ? `${nh.clamped.toFixed(3)} (原始 ${nh.raw.toFixed(3)})` : "--";
    $("outSimPreviewMm").textContent = nh ? `~${nh.simPreviewMm.toFixed(1)} mm` : "-- mm";
    $("outGraspPx").textContent = state.points.grasp_point
      ? `(${state.points.grasp_point[0].toFixed(0)}, ${state.points.grasp_point[1].toFixed(0)})`
      : "--";
    $("outSlotPx").textContent = state.points.target_slot
      ? `(${state.points.target_slot[0].toFixed(0)}, ${state.points.target_slot[1].toFixed(0)})`
      : "--";
  }

  function drawOverlay() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const { barrel_top: top, barrel_bottom: bot, grasp_point: grasp, target_slot: slot } = state.points;

    if (bot && top) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(bot[0], bot[1]);
      ctx.lineTo(top[0], top[1]);
      ctx.stroke();
      ctx.setLineDash([]);

      const vx = top[0] - bot[0];
      const vy = top[1] - bot[1];
      const len = Math.hypot(vx, vy) || 1;
      const nx = -vy / len;
      const ny = vx / len;
      ctx.strokeStyle = "#bae6fd";
      ctx.lineWidth = 1.5;
      for (const f of [0.25, 0.5, 0.75]) {
        const px = bot[0] + f * vx;
        const py = bot[1] + f * vy;
        ctx.beginPath();
        ctx.moveTo(px - 6 * nx, py - 6 * ny);
        ctx.lineTo(px + 6 * nx, py + 6 * ny);
        ctx.stroke();
      }
    }

    const drawMarker = (pt, color, label) => {
      if (!pt) return;
      ctx.fillStyle = color;
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = "bold 12px monospace";
      const textW = ctx.measureText(label).width + 8;
      ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
      ctx.fillRect(pt[0] + 8, pt[1] - 11, textW, 18);
      ctx.fillStyle = color;
      ctx.fillText(label, pt[0] + 12, pt[1] + 2);
    };

    drawMarker(top, "#60a5fa", "上端(1.0)");
    drawMarker(bot, "#34d399", "下端(0.0)");
    if (grasp) {
      const nh = normHeightInfo();
      drawMarker(grasp, "#f43f5e", nh ? `抓点 h=${nh.clamped.toFixed(2)}` : "抓点");
    }
    if (slot) {
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(slot[0], slot[1], 11, 0, Math.PI * 2);
      ctx.stroke();
      drawMarker(slot, "#facc15", "目标孔");
    }
  }

  function updateFrameBanner() {
    if (!state.currentEp) return;
    const fps = state.currentEp.fps || 30;
    const sec = state.frameIndex / fps;
    $("frameDisplay").textContent = `${state.frameIndex} / ${state.currentEp.nb_frames - 1}`;
    $("timeSecDisplay").textContent = `${sec.toFixed(2)} s`;
    $("frameScrubber").value = String(state.frameIndex);
  }

  function updateRefViewImage() {
    if (!state.currentEp) return;
    const kfs = state.currentEp.keyframes;
    if (state.refMode === "post_place") {
      headImg.src = mediaUrl(kfs.post_place.chest);
      $("refViewCaption").innerHTML = "<strong>参考对照：</strong> <code>Post-Place（放置后确认实际目标孔）</code>";
    } else if (state.refMode === "head") {
      const mk = kfs[state.moment] ? state.moment : "pre_grasp";
      headImg.src = mediaUrl(kfs[mk].head);
      $("refViewCaption").innerHTML = `<strong>参考对照：</strong> <code>Head 高视角（${mk} 同帧核对）</code>`;
    } else {
      headImg.src = mediaUrl(kfs.approach_grasp.chest);
      $("refViewCaption").innerHTML = "<strong>参考对照：</strong> <code>Approach/Grasp（真机抓点对比）</code>";
    }
    $("btnRefPost").className = state.refMode === "post_place" ? "btn btn-primary" : "btn btn-outline";
    $("btnRefHead").className = state.refMode === "head" ? "btn btn-primary" : "btn btn-outline";
    $("btnRefApproach").className = state.refMode === "approach_chest" ? "btn btn-primary" : "btn btn-outline";
  }

  function applyMoment(momentKey) {
    if (!state.currentEp) return;
    state.moment = momentKey;
    const kf = state.currentEp.keyframes[momentKey];
    if (!kf) return;
    state.frameIndex = kf.frame;
    updateFrameBanner();

    chestImg.src = mediaUrl(kf.chest);
    updateRefViewImage();

    $("btnMomentPre").className = momentKey === "pre_grasp" ? "btn btn-secondary" : "btn btn-outline";
    $("btnMomentApproach").className = momentKey === "approach_grasp" ? "btn btn-secondary" : "btn btn-outline";
    $("btnMomentPost").className = momentKey === "post_place" ? "btn btn-secondary" : "btn btn-outline";

    if (state.displayMode === "video") {
      chestVideo.currentTime = kf.time_sec;
      headVideo.currentTime = kf.time_sec;
    }
  }

  function selectEpisode(epId) {
    const ep = state.episodes.find((e) => e.episode_id === epId) || state.episodes[0];
    if (!ep) return;
    state.currentEp = ep;
    $("episodeSelect").value = ep.episode_id;
    $("lightingBadge").textContent = ep.lighting_regime === "dark_curtain" ? "黑幕布暗场" : "浅墙面亮场";
    $("lightingBadge").className = ep.lighting_regime === "dark_curtain" ? "badge badge-ok" : "badge badge-warn";
    $("frameScrubber").max = String(Math.max(1, ep.nb_frames - 1));

    chestVideo.pause();
    headVideo.pause();
    $("btnPlayPause").textContent = "播放";
    chestVideo.src = mediaUrl(ep.videos.chest);
    headVideo.src = mediaUrl(ep.videos.head);

    clearPointsOnly();
    selectTool("barrel_top");
    applyMoment("pre_grasp");
    state.timerStartMs = performance.now();
    state.clickCount = 0;
    $("annotClickDisplay").textContent = "0";
  }

  function setDisplayMode(mode) {
    state.displayMode = mode;
    const isVideo = mode === "video";
    chestVideo.classList.toggle("hidden", !isVideo);
    headVideo.classList.toggle("hidden", !isVideo);
    chestImg.classList.toggle("hidden", isVideo);
    headImg.classList.toggle("hidden", isVideo);
    $("btnPlayPause").disabled = !isVideo;
    $("rateSelect").disabled = !isVideo;
    if (isVideo && state.currentEp) {
      const t = state.frameIndex / (state.currentEp.fps || 30);
      chestVideo.currentTime = t;
      headVideo.currentTime = t;
    } else if (!isVideo) {
      chestVideo.pause();
      headVideo.pause();
      $("btnPlayPause").textContent = "播放";
    }
  }

  function clearPointsOnly() {
    state.points = { barrel_top: null, barrel_bottom: null, grasp_point: null, target_slot: null };
    updateReadouts();
    drawOverlay();
  }

  function selectTool(toolName) {
    state.activeTool = toolName;
    document.querySelectorAll("#toolGroup .tool-pill").forEach((pill) => {
      const radio = pill.querySelector("input");
      const active = radio && radio.value === toolName;
      pill.classList.toggle("active", active);
      if (active) radio.checked = true;
    });
  }

  function handleCanvasClick(evt) {
    const rect = canvas.getBoundingClientRect();
    const x = ((evt.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((evt.clientY - rect.top) / rect.height) * canvas.height;
    state.points[state.activeTool] = [Number(x.toFixed(1)), Number(y.toFixed(1))];
    state.clickCount += 1;
    $("annotClickDisplay").textContent = String(state.clickCount);
    updateReadouts();
    drawOverlay();

    const order = ["barrel_top", "barrel_bottom", "grasp_point", "target_slot"];
    const idx = order.indexOf(state.activeTool);
    if (idx >= 0 && idx + 1 < order.length && !state.points[order[idx + 1]]) {
      selectTool(order[idx + 1]);
    }
  }

  function renderAnnotationsTable() {
    $("roboListCount").textContent = String(state.annotations.length);
    const tbody = $("roboTable").querySelector("tbody");
    tbody.innerHTML = "";
    for (const r of state.annotations.slice(-15).reverse()) {
      const tr = document.createElement("tr");
      const hTxt = r.normalized_barrel_height !== null && r.normalized_barrel_height !== undefined
        ? Number(r.normalized_barrel_height).toFixed(3)
        : "--";
      tr.innerHTML =
        `<td>${r.episode_id}</td>` +
        `<td>${r.moment} (f${r.frame_index})</td>` +
        `<td>${hTxt}</td>` +
        `<td>${r.verifiability_status}</td>` +
        `<td>${r.occlusion_flag}</td>`;
      tbody.appendChild(tr);
    }
  }

  async function loadSplit(splitName, preferredEpId = null) {
    state.activeSplit = splitName;
    $("splitSelect").value = splitName;
    const [mResp, aResp] = await Promise.all([
      fetch(`/api/robocoin/manifest?split=${splitName}`),
      fetch(`/api/robocoin/annotations?split=${splitName}`),
    ]);
    let manifest = await mResp.json();
    // Auto-fallback cleanly to demo5 if formal10 hasn't been downloaded yet
    if (!manifest.available && splitName === "formal10") {
      return loadSplit("demo5", preferredEpId);
    }
    const annData = await aResp.json();
    state.manifest = manifest;
    state.episodes = manifest.episodes || [];
    state.annotations = annData.annotations || [];

    const summary = manifest.annotation_summary || {};
    $("roboSplitCount").textContent =
      splitName === "formal10" ? `正式未查看 10 段` : `演示试标 5 段`;
    $("roboTotalAnn").textContent = String(summary.total_annotations ?? state.annotations.length);
    $("roboCovEp").textContent = `${summary.annotated_episodes_count ?? 0} / ${state.episodes.length}`;
    $("roboVerifOcc").textContent = `${summary.verifiable_count ?? 0} / ${summary.occlusion_count ?? 0}`;
    $("activeLogTarget").textContent = `${manifest.annotations_file}（绝不改动冻结日志）`;
    if (manifest.panel_image) {
      $("panelLink").href = mediaUrl(manifest.panel_image);
    }
    renderAnnotationsTable();

    const sel = $("episodeSelect");
    sel.innerHTML = "";
    const annotatedSet = new Set(summary.annotated_episodes || []);
    for (const ep of state.episodes) {
      const opt = document.createElement("option");
      opt.value = ep.episode_id;
      const doneTag = annotatedSet.has(ep.episode_id) ? "[已标] " : "[待标] ";
      opt.textContent = `${doneTag}${ep.episode_id} | ${ep.lighting_regime} | ${ep.nb_frames}f`;
      sel.appendChild(opt);
    }
    if (state.episodes.length > 0) {
      const targetEp =
        (preferredEpId && state.episodes.find((e) => e.episode_id === preferredEpId)?.episode_id) ||
        state.episodes.find((e) => !annotatedSet.has(e.episode_id))?.episode_id ||
        state.episodes[0].episode_id;
      selectEpisode(targetEp);
    }
  }

  async function saveAnnotation(advanceNext) {
    const fb = $("roboFeedback");
    fb.className = "feedback-msg";
    if (!state.currentEp) return;
    const prevEpId = state.currentEp.episode_id;
    const fps = state.currentEp.fps || 30;
    const payload = {
      split: state.activeSplit,
      episode_id: prevEpId,
      view: "chest",
      moment: state.moment,
      frame_index: state.frameIndex,
      time_sec: Number((state.frameIndex / fps).toFixed(4)),
      tube_id: $("tubeIdInput").value.trim(),
      source_slot_id: $("srcSlotInput").value.trim(),
      target_slot_id: $("dstSlotInput").value.trim(),
      barrel_top_px: state.points.barrel_top,
      barrel_bottom_px: state.points.barrel_bottom,
      grasp_point_px: state.points.grasp_point,
      target_slot_px: state.points.target_slot,
      occlusion_flag: $("occlusionSelect").value,
      verifiability_status: $("verifSelect").value,
      head_view_verified: $("headVerifiedChk").checked,
      human_time_sec: Number(state.elapsedSec.toFixed(3)),
      click_count: state.clickCount,
      notes: $("roboNotes").value.trim(),
    };

    try {
      const resp = await fetch(`/api/robocoin/annotations?split=${state.activeSplit}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        fb.className = "feedback-msg error";
        fb.textContent = data.error || "保存失败";
        return;
      }
      const nh = data.record.normalized_barrel_height;
      fb.textContent = `已保存 ${data.record.episode_id} (h_norm=${nh !== null ? nh : "--"}) -> ${data.stored_target}`;

      let nextId = prevEpId;
      if (advanceNext) {
        const curIdx = state.episodes.findIndex((e) => e.episode_id === prevEpId);
        const annotatedSet = new Set(state.manifest?.annotation_summary?.annotated_episodes || []);
        annotatedSet.add(prevEpId);
        const unannotated = state.episodes.find((e) => !annotatedSet.has(e.episode_id));
        if (unannotated) {
          nextId = unannotated.episode_id;
        } else if (curIdx >= 0 && curIdx + 1 < state.episodes.length) {
          nextId = state.episodes[curIdx + 1].episode_id;
        }
      }
      await loadSplit(state.activeSplit, nextId);
      $("roboNotes").value = "";
    } catch (err) {
      fb.className = "feedback-msg error";
      fb.textContent = `服务异常: ${err}`;
    }
  }

  $("splitSelect").addEventListener("change", () => loadSplit($("splitSelect").value));
  $("episodeSelect").addEventListener("change", () => selectEpisode($("episodeSelect").value));
  $("displaySourceMode").addEventListener("change", () => setDisplayMode($("displaySourceMode").value));
  $("btnMomentPre").addEventListener("click", () => applyMoment("pre_grasp"));
  $("btnMomentApproach").addEventListener("click", () => applyMoment("approach_grasp"));
  $("btnMomentPost").addEventListener("click", () => applyMoment("post_place"));

  $("btnRefPost").addEventListener("click", () => { state.refMode = "post_place"; updateRefViewImage(); });
  $("btnRefHead").addEventListener("click", () => { state.refMode = "head"; updateRefViewImage(); });
  $("btnRefApproach").addEventListener("click", () => { state.refMode = "approach_chest"; updateRefViewImage(); });

  document.querySelectorAll("#toolGroup input[name='clickTool']").forEach((radio) => {
    radio.addEventListener("change", () => selectTool(radio.value));
  });

  $("btnClearPoints").addEventListener("click", () => {
    clearPointsOnly();
    selectTool("barrel_top");
  });
  $("btnResetTimer").addEventListener("click", () => {
    state.timerStartMs = performance.now();
    state.clickCount = 0;
    $("annotClickDisplay").textContent = "0";
  });

  $("btnPlayPause").addEventListener("click", () => {
    if (chestVideo.paused) {
      const rate = Number($("rateSelect").value);
      chestVideo.playbackRate = rate;
      headVideo.playbackRate = rate;
      headVideo.currentTime = chestVideo.currentTime;
      chestVideo.play();
      headVideo.play();
      $("btnPlayPause").textContent = "暂停";
    } else {
      chestVideo.pause();
      headVideo.pause();
      $("btnPlayPause").textContent = "播放";
    }
  });

  $("rateSelect").addEventListener("change", () => {
    const rate = Number($("rateSelect").value);
    chestVideo.playbackRate = rate;
    headVideo.playbackRate = rate;
  });

  function stepFrames(delta) {
    if (!state.currentEp) return;
    if (state.displayMode !== "video") {
      setDisplayMode("video");
      $("displaySourceMode").value = "video";
    }
    chestVideo.pause();
    headVideo.pause();
    $("btnPlayPause").textContent = "播放";
    const maxF = Math.max(0, state.currentEp.nb_frames - 1);
    state.frameIndex = Math.max(0, Math.min(maxF, state.frameIndex + delta));
    state.moment = "custom";
    const t = state.frameIndex / (state.currentEp.fps || 30);
    chestVideo.currentTime = t;
    headVideo.currentTime = t;
    updateFrameBanner();
  }

  $("btnStepBack").addEventListener("click", () => stepFrames(-1));
  $("btnStepFwd").addEventListener("click", () => stepFrames(1));

  $("frameScrubber").addEventListener("input", () => {
    if (!state.currentEp) return;
    if (state.displayMode !== "video") {
      setDisplayMode("video");
      $("displaySourceMode").value = "video";
    }
    state.frameIndex = Number($("frameScrubber").value);
    state.moment = "custom";
    const t = state.frameIndex / (state.currentEp.fps || 30);
    chestVideo.currentTime = t;
    headVideo.currentTime = t;
    updateFrameBanner();
  });

  chestVideo.addEventListener("timeupdate", () => {
    if (!state.currentEp || state.displayMode !== "video" || chestVideo.paused) return;
    state.frameIndex = Math.round(chestVideo.currentTime * (state.currentEp.fps || 30));
    updateFrameBanner();
  });

  canvas.addEventListener("click", handleCanvasClick);
  $("btnSaveAnnotation").addEventListener("click", () => saveAnnotation(false));
  $("btnSaveAndNext").addEventListener("click", () => saveAnnotation(true));

  $("btnExportRoboJson").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.annotations, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `robocoin_${state.activeSplit}_annotations.json`;
    a.click();
  });

  $("btnExportRoboCsv").addEventListener("click", () => {
    const cols = [
      "annotation_id", "split_role", "episode_id", "view", "moment", "frame_index", "time_sec",
      "tube_id", "source_slot_id", "target_slot_id", "normalized_barrel_height",
      "occlusion_flag", "verifiability_status", "head_view_verified", "human_time_sec", "click_count", "notes",
    ];
    const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [cols.join(",")].concat(
      state.annotations.map((row) => cols.map((c) => esc(row[c])).join(","))
    );
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `robocoin_${state.activeSplit}_annotations.csv`;
    a.click();
  });

  function tickTimer() {
    state.elapsedSec = (performance.now() - state.timerStartMs) / 1000.0;
    $("annotTimerDisplay").textContent = `${state.elapsedSec.toFixed(2)} s`;
    requestAnimationFrame(tickTimer);
  }

  loadSplit("formal10");
  requestAnimationFrame(tickTimer);
})();
