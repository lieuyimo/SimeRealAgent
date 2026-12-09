import * as THREE from "./vendor/three.module.min.js";

const els = {
  sceneSelect: document.getElementById("sceneSelect"),
  condSelect: document.getElementById("condSelect"),
  stageSelect: document.getElementById("stageSelect"),
  cMoveInput: document.getElementById("cMoveInput"),
  debugViewSelect: document.getElementById("debugViewSelect"),
  auxPipSelect: document.getElementById("auxPipSelect"),
  btnResetPlane: document.getElementById("btnResetPlane"),
  cameraFeed: document.getElementById("cameraFeed"),
  threeCanvas: document.getElementById("threeCanvas"),
  arStage: document.getElementById("arStage"),
  arBanner: document.getElementById("arBanner"),
  wristPip: document.getElementById("wristPip"),
  wristFeed: document.getElementById("wristFeed"),
  pipTitle: document.getElementById("pipTitle"),
  pipBudget: document.getElementById("pipBudget"),
  pipFooter: document.getElementById("pipFooter"),
  pipMoving: document.getElementById("pipMoving"),
  pipMovingLabel: document.getElementById("pipMovingLabel"),
  pipProgressBar: document.getElementById("pipProgressBar"),
  pillMode: document.getElementById("pillMode"),
  pillRealSense: document.getElementById("pillRealSense"),
  pillAuxCam: document.getElementById("pillAuxCam"),
  pillFps: document.getElementById("pillFps"),
  pillReproj: document.getElementById("pillReproj"),
  kpiTarget: document.getElementById("kpiTarget"),
  kpiRnow: document.getElementById("kpiRnow"),
  kpiEvoi: document.getElementById("kpiEvoi"),
  kpiEntropy: document.getElementById("kpiEntropy"),
  dispAction: document.getElementById("dispAction"),
  dispReason: document.getElementById("dispReason"),
  slotTableBody: document.getElementById("slotTableBody"),
  tPose: document.getElementById("tPose"),
  tEvoi: document.getElementById("tEvoi"),
  tTotal: document.getElementById("tTotal"),
  btnQuest: document.getElementById("btnQuest"),
  questDialog: document.getElementById("questDialog"),
  questForm: document.getElementById("questForm"),
  btnSaveQuest: document.getElementById("btnSaveQuest"),
  modalCond: document.getElementById("modalCond"),
};

const params = new URLSearchParams(window.location.search);
if (params.has("scene")) els.sceneSelect.value = params.get("scene");
if (params.has("condition")) els.condSelect.value = params.get("condition");
if (params.has("stage") && els.stageSelect) els.stageSelect.value = params.get("stage");
if (params.has("c_move")) els.cMoveInput.value = params.get("c_move");
if (params.has("debug_view")) els.debugViewSelect.value = params.get("debug_view");
if (params.has("aux_pip") && els.auxPipSelect) els.auxPipSelect.value = params.get("aux_pip");
let selectedTarget = params.get("target") || null;

// Three.js WebGL 3D scene setup
const renderer = new THREE.WebGLRenderer({
  canvas: els.threeCanvas,
  alpha: true,
  antialias: true,
  preserveDrawingBuffer: true,
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 640 / 480, 0.05, 10.0);
const rackGroup = new THREE.Group();
scene.add(rackGroup);

const ambLight = new THREE.AmbientLight(0xffffff, 0.9);
const dirLight = new THREE.DirectionalLight(0xffffff, 0.7);
dirLight.position.set(0.3, 0.5, 0.8);
scene.add(ambLight, dirLight);

// 3D CAD Rack Wireframe Box (hugging 5x2 36 mm hole grid: 82 x 186 x 46 mm)
const rackBoxGeo = new THREE.BoxGeometry(0.082, 0.186, 0.046);
const rackEdges = new THREE.EdgesGeometry(rackBoxGeo);
const rackWire = new THREE.LineSegments(
  rackEdges,
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })
);
rackWire.position.set(0.018, 0.072, 0.023);
rackGroup.add(rackWire);

const holeMeshes = [];
const holeRings = [];
const cylGeo = new THREE.CylinderGeometry(0.0135, 0.0135, 0.012, 24);
cylGeo.rotateX(Math.PI / 2); // Align cylinder along rack +Z axis
const ringGeo = new THREE.RingGeometry(0.0155, 0.0195, 28);

for (let i = 0; i < 10; i++) {
  const r = Math.floor(i / 2);
  const c = i % 2;
  const mat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.45,
  });
  const mesh = new THREE.Mesh(cylGeo, mat);
  mesh.position.set(c * 0.036, r * 0.036, 0.048);
  mesh.userData = { index: i, rc: `${r}_${c}`, label: `R${r + 1}C${c + 1}` };
  rackGroup.add(mesh);
  holeMeshes.push(mesh);

  const rMat = new THREE.MeshBasicMaterial({
    color: 0xf59e0b,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.0,
  });
  const ring = new THREE.Mesh(ringGeo, rMat);
  ring.position.set(c * 0.036, r * 0.036, 0.050);
  rackGroup.add(ring);
  holeRings.push(ring);
}

// Ordered target reticle ring
const tgtReticle = new THREE.Mesh(
  new THREE.RingGeometry(0.0205, 0.0245, 32),
  new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide })
);
tgtReticle.position.set(0, 0, 0.051);
rackGroup.add(tgtReticle);

let currentData = null;
let liveStarted = false;
let livePollTimer = null;
let isFetching = false;
let trialStartTs = performance.now();

// ---------------------------------------------------------------------------
// Relook interruption cost.
//
// The workbench used to reveal the wrist PiP synchronously (0 ms local fetch),
// which made "always relook" literally free for the operator and destroyed the
// contrast with the EVOI policy. Every agent-triggered relook now charges a
// visible acquisition delay with progress feedback; this delay is the
// operational form of c_move and is written into every trial record.
//
// A continuous dual-camera monitor (aux_pip=always, no agent trigger) is NOT an
// interruption and therefore is never delayed.
// ---------------------------------------------------------------------------
const RELOOK_DELAY_RAW = Number(params.get("relook_delay"));
const RELOOK_DELAY_MS =
  Number.isFinite(RELOOK_DELAY_RAW) && RELOOK_DELAY_RAW >= 0
    ? Math.min(10000, Math.round(RELOOK_DELAY_RAW))
    : 2600;

const relookState = { key: null, done: false, timer: null, waitedMs: 0 };
let lastEpisodeKey = null;

function relookKey(data) {
  return [data.episode_id, data.condition, data.target_label].join("|");
}

function setOperatorControlsEnabled(on) {
  document.querySelectorAll("[data-op]").forEach((b) => {
    b.disabled = !on;
    b.style.opacity = on ? "" : "0.45";
    b.style.cursor = on ? "" : "not-allowed";
  });
}

function hideRelookOverlay() {
  if (els.pipMoving) els.pipMoving.classList.add("hidden");
  els.wristFeed.style.visibility = "";
}

function cancelRelook() {
  if (relookState.timer) clearInterval(relookState.timer);
  relookState.timer = null;
  relookState.key = null;
  relookState.done = false;
  relookState.waitedMs = 0;
  hideRelookOverlay();
  setOperatorControlsEnabled(true);
}

// Reveal the wrist view, charging RELOOK_DELAY_MS once per (episode, condition, target).
function revealWristCharged(data, title, budget, footer) {
  const key = relookKey(data);
  els.wristPip.classList.remove("hidden");

  if (relookState.key !== key) {
    if (relookState.timer) clearInterval(relookState.timer);
    relookState.timer = null;
    relookState.key = key;
    relookState.done = false;
    relookState.waitedMs = 0;
  }

  const applyNow = () => {
    els.pipTitle.textContent = title;
    els.pipBudget.textContent = budget;
    els.pipFooter.textContent = footer;
    hideRelookOverlay();
  };

  if (relookState.done) {
    els.wristFeed.src = data.back_img_url;
    applyNow();
    return;
  }
  if (relookState.timer) return; // countdown already running; do not restart it

  // Start the charged acquisition.
  els.wristFeed.style.visibility = "hidden";
  if (els.pipMoving) els.pipMoving.classList.remove("hidden");
  els.pipTitle.textContent = "WRIST CAMERA — MOVING";
  els.pipBudget.textContent = budget;
  els.pipFooter.textContent = "Acquiring new viewpoint…";
  setOperatorControlsEnabled(false);

  const t0 = performance.now();
  relookState.timer = setInterval(() => {
    const frac = RELOOK_DELAY_MS <= 0 ? 1 : Math.min(1, (performance.now() - t0) / RELOOK_DELAY_MS);
    if (els.pipMovingLabel) {
      els.pipMovingLabel.textContent = `Wrist camera moving… ${Math.round(frac * 100)}%`;
    }
    if (els.pipProgressBar) els.pipProgressBar.style.width = `${(frac * 100).toFixed(1)}%`;
    if (frac >= 1) {
      clearInterval(relookState.timer);
      relookState.timer = null;
      relookState.done = true;
      relookState.waitedMs = Math.round(performance.now() - t0);
      els.wristFeed.src = data.back_img_url;
      applyNow();
      setOperatorControlsEnabled(true);
    }
  }, 50);
}

// Apply URL query parameters cleanly (?scene=...&condition=...&target=...)

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

function syncProjectionFromCv(K, imgW, imgH) {
  const rect = els.arStage.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (els.threeCanvas.width !== w || els.threeCanvas.height !== h) {
    renderer.setSize(w, h, false);
  }
  const [fx, fy, cx, cy] = K;
  const fovRad = 2 * Math.atan(imgH / (2 * fy));
  camera.fov = (fovRad * 180) / Math.PI;
  camera.aspect = imgW / imgH;
  // Principal point offset via view offset
  camera.setViewOffset(imgW, imgH, (imgW / 2 - cx), (imgH / 2 - cy), imgW, imgH);
  camera.updateProjectionMatrix();
}

function updateSceneData(data) {
  currentData = data;
  trialStartTs = performance.now();
  if (els.cameraFeed.getAttribute("src") !== data.front_img_url) {
    els.cameraFeed.src = data.front_img_url;
  }

  const show3dOverlay = data.condition !== "separated_2d";
  rackGroup.visible = show3dOverlay && data.rack_detected !== false;

  // Apply solved 3D OpenGL camera-frame pose to Three.js rackGroup
  const R = data.pose_gl.R;
  const t = data.pose_gl.t;
  const mat4 = new THREE.Matrix4().set(
    R[0][0], R[0][1], R[0][2], t[0],
    R[1][0], R[1][1], R[1][2], t[1],
    R[2][0], R[2][1], R[2][2], t[2],
    0, 0, 0, 1
  );
  rackGroup.matrixAutoUpdate = false;
  rackGroup.matrix.copy(mat4);

  syncProjectionFromCv(data.intrinsics_cv, data.image_size[0], data.image_size[1]);

  // Update hole beliefs & uncertainty colors
  data.holes.forEach((h, i) => {
    const mesh = holeMeshes[i];
    const ring = holeRings[i];
    if (h.front_class === "occupied") {
      mesh.material.color.setHex(0x10b981);
      mesh.material.opacity = 0.72;
      ring.material.opacity = 0.0;
    } else if (h.front_class === "occluded") {
      if (data.condition === "naive_entropy") {
        // C2 Naive Binary collapses occluded -> ambiguous red/slate without UNKNOWN ring
        mesh.material.color.setHex(0x64748b);
        ring.material.opacity = 0.0;
      } else {
        mesh.material.color.setHex(0xf59e0b);
        mesh.material.opacity = 0.65;
        ring.material.color.setHex(0xf59e0b);
        ring.material.opacity = 0.85;
      }
    } else {
      mesh.material.color.setHex(0x38bdf8);
      mesh.material.opacity = 0.42;
      ring.material.opacity = 0.0;
    }

    if (h.is_target) {
      tgtReticle.position.set(mesh.position.x, mesh.position.y, 0.052);
    }
  });

  // Update KPI & Inspector
  const m = data.metrics;
  els.kpiTarget.textContent = data.target_label;
  els.kpiRnow.textContent = m.r_now.toFixed(4);
  els.kpiEvoi.textContent = (m.evoi_net_gain >= 0 ? "+" : "") + m.evoi_net_gain.toFixed(4);
  els.kpiEntropy.textContent = `${m.entropy_bits.toFixed(2)} / ${m.norm_entropy.toFixed(2)}`;
  els.dispAction.textContent = m.final_action.toUpperCase();
  els.dispAction.style.color = m.final_action === "accept_complete" ? "#10b981" : m.final_action === "handoff_human" ? "#ef4444" : "#f59e0b";
  els.dispReason.textContent = `Pre-reveal: ${m.reason} → Final: ${m.final_action.toUpperCase()}`;

  els.pillReproj.textContent = `PnP Sync: ${data.reprojection_err_px.toFixed(2)} px`;
  els.tPose.textContent = data.timing_ms.pose_solve_ms.toFixed(2);
  els.tEvoi.textContent = data.timing_ms.evoi_gateway_ms.toFixed(2);
  els.tTotal.textContent = data.timing_ms.api_total_ms.toFixed(2);

  // EVOI-Gated Wrist PiP & Interruption-Suppression Banner
  els.arBanner.className = "ar-banner hidden";
  if (data.mode === "realsense_live") {
    const camOk = data.camera_connected !== false;
    const auxOk = Boolean(data.aux_connected && data.back_img_url);
    els.pillRealSense.textContent = camOk
      ? `RealSense: Ready (${data.realsense_msg || "D435i"})`
      : "RealSense: Reconnecting...";
    if (els.pillAuxCam) {
      els.pillAuxCam.textContent = auxOk ? `Aux Cam: ${data.aux_msg || "USB HD"}` : "Aux Cam: Unplugged";
      els.pillAuxCam.className = auxOk ? "pill pill-ok" : "pill pill-muted";
    }
    els.pillMode.textContent = camOk ? "Mode: Live RealSense" : "Mode: Waiting for RealSense";
    const inlPct = ((data.table_inlier_ratio || 0) * 100).toFixed(1);
    if (!camOk) {
      rackGroup.visible = false;
      els.arBanner.className = "ar-banner warn";
      els.arBanner.textContent = "RealSense D435i disconnected — plug USB back in to auto-reconnect...";
    } else if (!data.rack_detected) {
      els.arBanner.className = "ar-banner";
      els.arBanner.textContent = `RealSense D435i Live — Waiting for blue 10-slot rack (Table inliers: ${inlPct}%)`;
    } else if (data.temporal_gate_active) {
      els.arBanner.className = "ar-banner warn";
      els.arBanner.textContent = `Temporal Gate LOCKED (occlusion) — holding rack pose (${data.res_mm} mm) → ${m.final_action.toUpperCase()}`;
    } else {
      els.arBanner.className = m.should_relook ? "ar-banner warn" : "ar-banner";
      els.arBanner.textContent = `RealSense D435i Live — Rack locked (ICP res=${data.res_mm} mm) → ${m.final_action.toUpperCase()}`;
    }
    const wantPip = auxOk && data.condition !== "separated_2d" && ((els.auxPipSelect && els.auxPipSelect.value === "always") || m.should_relook);
    if (wantPip) {
      if (m.should_relook) {
        revealWristCharged(
          data,
          data.condition === "always_relook" ? "WRIST CAM (UNIFORM)" : "AUX WRIST CAM (EVOI > 0)",
          "Budget 1→0",
          data.aux_msg || "USB HD Camera",
        );
      } else {
        // Continuous dual-camera monitor: not an interruption, so no charge.
        els.wristPip.classList.remove("hidden");
        hideRelookOverlay();
        els.wristFeed.src = data.back_img_url;
        els.pipTitle.textContent = "AUX USB CAM (DUAL LIVE)";
        els.pipBudget.textContent = "Live Monitor";
        els.pipFooter.textContent = data.aux_msg || "USB HD Camera";
      }
    } else {
      els.wristPip.classList.add("hidden");
    }
  } else if (m.should_relook && data.back_img_url && data.condition !== "separated_2d") {
    revealWristCharged(
      data,
      data.condition === "naive_entropy"
        ? "WRIST VIEW (ENTROPY)"
        : data.condition === "always_relook"
          ? "WRIST CAM (UNIFORM)"
          : "WRIST CAMERA (EVOI > 0)",
      `Budget 1→${m.budget_after}`,
      `Resolved: ${data.target_label} → ${m.final_action.toUpperCase()}`,
    );
    const tgtHole = data.holes.find((h) => h.is_target);
    const stateDesc = tgtHole && tgtHole.front_class === "occluded" ? "occluded" : "uncertain";
    els.arBanner.className = "ar-banner warn";
    els.arBanner.textContent = `Target ${data.target_label} ${stateDesc} (R_now=${m.r_now.toFixed(3)}) → Wrist view revealed (EVOI=${m.evoi_net_gain.toFixed(3)})`;
  } else {
    els.wristPip.classList.add("hidden");
    if (m.suppressed_nontarget_occl) {
      els.arBanner.className = "ar-banner";
      els.arBanner.textContent = `Non-target occlusion (H=${m.entropy_bits.toFixed(2)}), ${data.target_label} visible → Wrist relook suppressed (0 interruption)`;
    } else if (data.scene_key === "clear") {
      els.arBanner.className = "ar-banner";
      els.arBanner.textContent = `Clear shifted view: ${data.target_label} visible → EVOI skips wrist motion (0 interruption)`;
    } else if (data.condition === "separated_2d") {
      els.arBanner.className = "ar-banner warn";
      els.arBanner.textContent = "Separated 2D Condition: Spatial WebAR overlay disabled";
    }
  }

  // ---- PRE_GRASP checkpoint -------------------------------------------------
  // The pre-grasp decision is fully determined by pure RGB-D registration
  // metrics, so it can be shown without any camera frame. What does NOT yet
  // exist in this dataset is a pre-grasp *image* (every rendered asset is
  // post-placement), so the wrist relook cannot be visually presented at this
  // checkpoint yet. We say so explicitly instead of reusing the post-release
  // frame, which would silently corrupt the study.
  if (data.stage === "pre") {
    els.wristPip.classList.add("hidden");
    setOperatorControlsEnabled(true);
    const pre = data.pre;
    if (!pre || pre.available !== true) {
      els.arBanner.className = "ar-banner warn";
      els.arBanner.textContent =
        "PRE_GRASP — no pre-grasp metadata for this episode; checkpoint unavailable.";
      els.dispReason.textContent = "PRE_GRASP: metadata missing";
      els.dispAction.textContent = "N/A";
    } else {
      els.kpiRnow.textContent = pre.r_now.toFixed(4);
      els.kpiEvoi.textContent =
        pre.evoi_net_gain === null || Number.isNaN(pre.evoi_net_gain)
          ? "n/a"
          : (pre.evoi_net_gain >= 0 ? "+" : "") + pre.evoi_net_gain.toFixed(4);
      els.dispAction.textContent = pre.final_action.toUpperCase();
      els.dispAction.style.color =
        pre.final_action === "proceed_cached" ? "#10b981" : "#f59e0b";
      els.dispReason.textContent =
        `PRE_GRASP: shift=${pre.shift_est_mm.toFixed(1)} mm · vis=${(pre.visible_ratio * 100).toFixed(0)}% · ` +
        `n_sol=${pre.n_sol_mod180} · prior=[${pre.prior.join(", ")}] → ${pre.final_action.toUpperCase()}`;
      els.arBanner.className = "ar-banner warn";
      els.arBanner.textContent =
        `PRE_GRASP (geometry-only — no pre-grasp camera frame rendered yet): ` +
        `shift ${pre.shift_est_mm.toFixed(1)} mm, visible ${(pre.visible_ratio * 100).toFixed(0)}%` +
        `${pre.should_relook ? " → wrist relook requested" : " → relook skipped"} ` +
        `→ ${pre.final_action.toUpperCase()}`;
    }
  }

  // Slot Table
  els.slotTableBody.innerHTML = data.holes
    .map((h) => {
      const clsTag = `<span class="tag tag-${h.front_class}">${h.front_class.toUpperCase()}</span>`;
      const rowStyle = h.is_target ? ' style="background:rgba(239,68,68,0.14);font-weight:700;"' : "";
      return `<tr${rowStyle}><td>${h.label}${h.is_target ? " ★" : ""}</td><td>${clsTag}</td><td>${(h.belief_prob * 100).toFixed(1)}%</td></tr>`;
    })
    .join("");
}

async function fetchFrame() {
  if (isFetching) return;
  if (livePollTimer) {
    clearTimeout(livePollTimer);
    livePollTimer = null;
  }
  isFetching = true;
  try {
    const qs = new URLSearchParams({
      scene: els.sceneSelect.value,
      condition: els.condSelect.value,
      stage: els.stageSelect ? els.stageSelect.value : "post",
      c_move: els.cMoveInput.value || "0.04",
      debug_view: els.debugViewSelect ? els.debugViewSelect.value : "rgb",
    });
    if (selectedTarget) qs.set("target", selectedTarget);
    const resp = await fetch(`/api/frame?${qs.toString()}`);
    const data = await resp.json();
    const epKey = [data.episode_id, data.condition, data.target_label].join("|");
    if (epKey !== lastEpisodeKey) {
      lastEpisodeKey = epKey;
      cancelRelook();
    }
    updateSceneData(data);
  } finally {
    isFetching = false;
    if (liveStarted && els.sceneSelect.value === "live") {
      const delayMs = currentData && currentData.camera_connected === false ? 500 : 33;
      livePollTimer = setTimeout(fetchFrame, delayMs);
    }
  }
}

async function initStatus() {
  const resp = await fetch("/api/status");
  const st = await resp.json();
  liveStarted = Boolean(st.live_started || st.mode === "realsense");
  if (st.mode === "realsense" && !params.has("scene")) {
    els.sceneSelect.value = "live";
  }
  if (st.mode === "realsense" && st.aux_connected && !params.has("aux_pip") && els.auxPipSelect) {
    els.auxPipSelect.value = "always";
  }
  els.pillRealSense.textContent = st.realsense_connected
    ? `RealSense: Ready (${st.realsense_msg})`
    : st.mode === "realsense"
    ? "RealSense: Reconnecting..."
    : "RealSense: Unplugged (Replay Mode)";
  if (els.pillAuxCam) {
    els.pillAuxCam.textContent = st.aux_connected ? `Aux Cam: ${st.aux_msg}` : "Aux Cam: Unplugged";
    els.pillAuxCam.className = st.aux_connected ? "pill pill-ok" : "pill pill-muted";
  }
  els.pillMode.textContent = st.live_connected
    ? "Mode: Live RealSense"
    : st.mode === "realsense"
    ? "Mode: Waiting for RealSense"
    : "Mode: Held-Out Test Replay";
}

// 3D Raycast clicking to dynamically retarget any slot R1C1-R5C2
els.threeCanvas.addEventListener("click", (ev) => {
  if (!currentData || currentData.condition === "separated_2d") return;
  const rect = els.threeCanvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(holeMeshes);
  if (hits.length > 0) {
    selectedTarget = hits[0].object.userData.rc;
    fetchFrame();
  }
});

// Operator disposition logging with real per-trial completion timer
document.querySelectorAll("[data-op]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!currentData) return;
    const trialDurationMs = Math.round(performance.now() - trialStartTs);
    await fetch("/api/trial", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        timestamp: new Date().toISOString(),
        is_demo: !currentData.mode.includes("live"),
        episode_id: currentData.episode_id,
        condition: currentData.condition,
        target_label: currentData.target_label,
        agent_action: currentData.metrics.final_action,
        operator_action: btn.dataset.op,
        trial_duration_ms: trialDurationMs,
        relook_delay_ms: RELOOK_DELAY_MS,
        relook_triggered: Boolean(currentData.metrics && currentData.metrics.should_relook),
        relook_waited_ms: relookState.waitedMs,
        relook_completed: relookState.done,
      }),
    });
    btn.textContent = "Logged ✓";
    setTimeout(() => {
      if (btn.dataset.op === "accept_complete") btn.textContent = "Operator Accept";
      else if (btn.dataset.op === "flag_misplaced") btn.textContent = "Flag Misplaced";
      else btn.textContent = "Human Inspect";
    }, 1000);
  });
});

// Questionnaire modal (Full 6-dim NASA-TLX + 10-item Brooke SUS + 6-item Jian Trust subscale)
els.btnQuest.addEventListener("click", () => {
  els.modalCond.textContent = els.condSelect.value;
  els.questDialog.showModal();
});
els.btnSaveQuest.addEventListener("click", async () => {
  const fd = new FormData(els.questForm);
  const payload = Object.fromEntries(fd.entries());
  const susScores = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((idx) => {
    const v = Number(payload[`sus_${idx}`] || 3);
    return idx % 2 === 1 ? v - 1 : 5 - v;
  });
  payload.sus_score_0_100 = Number((2.5 * susScores.reduce((a, b) => a + b, 0)).toFixed(1));
  const tlxDims = ["tlx_mental", "tlx_physical", "tlx_temporal", "tlx_performance", "tlx_effort", "tlx_frustration"];
  payload.nasa_tlx_raw_mean = Number((tlxDims.reduce((a, k) => a + Number(payload[k] || 0), 0) / tlxDims.length).toFixed(1));
  const tVals = [
    8 - Number(payload.trust_1_rev || 1),
    8 - Number(payload.trust_2_rev || 1),
    Number(payload.trust_3 || 6),
    Number(payload.trust_4 || 6),
    Number(payload.trust_5 || 6),
    Number(payload.trust_6 || 6),
  ];
  payload.jian_trust_subscale_mean = Number((tVals.reduce((a, b) => a + b, 0) / tVals.length).toFixed(2));
  payload.condition = els.condSelect.value;
  payload.is_demo = !currentData || !currentData.mode.includes("live");
  payload.timestamp = new Date().toISOString();
  await fetch("/api/trial", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  els.questDialog.close();
});

if (els.btnResetPlane) {
  els.btnResetPlane.addEventListener("click", async () => {
    await fetch("/api/reset_plane", { method: "POST" });
    fetchFrame();
  });
}

[els.sceneSelect, els.condSelect, els.cMoveInput, els.debugViewSelect, els.auxPipSelect].filter(Boolean).forEach((el) => {
  el.addEventListener("change", () => {
    if (livePollTimer) {
      clearTimeout(livePollTimer);
      livePollTimer = null;
    }
    if (el === els.sceneSelect) selectedTarget = null;
    cancelRelook();
    fetchFrame();
  });
});

// Render animation loop with FPS meter & pulsing UNKNOWN uncertainty ring
let frameCounter = 0;
let lastFpsTs = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const pulse = 0.55 + 0.35 * Math.sin(now * 0.006);
  holeRings.forEach((ring) => {
    if (ring.material.opacity > 0.01) {
      ring.material.opacity = pulse;
      ring.scale.setScalar(0.95 + 0.12 * Math.sin(now * 0.006));
    }
  });
  if (currentData) {
    syncProjectionFromCv(currentData.intrinsics_cv, currentData.image_size[0], currentData.image_size[1]);
  }
  renderer.render(scene, camera);

  frameCounter++;
  if (now - lastFpsTs >= 500) {
    const fps = (frameCounter * 1000) / (now - lastFpsTs);
    els.pillFps.textContent = `FPS: ${fps.toFixed(1)}`;
    frameCounter = 0;
    lastFpsTs = now;
  }
}

(async function boot() {
  await initStatus();
  await fetchFrame();
  requestAnimationFrame(animate);
})();
