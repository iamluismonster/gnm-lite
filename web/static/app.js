const toggleCameraBtn = document.getElementById("toggle-camera-btn");
const resetTrackerBtn = document.getElementById("reset-tracker-btn");
const refineToggle = document.getElementById("refine-toggle");
const pipelineToggle = document.getElementById("pipeline-toggle");
const mirrorToggle = document.getElementById("mirror-toggle");
const resolutionSelect = document.getElementById("resolution-select");
const qualityRange = document.getElementById("quality-range");
const qualityValue = document.getElementById("quality-value");
const fovInput = document.getElementById("fov-input");

const filterEnabledToggle = document.getElementById("filter-enabled");
const filterPoseToggle = document.getElementById("filter-pose");
const highlightCriticalToggle = document.getElementById("highlight-critical");
const filterMinCutoff = document.getElementById("filter-min-cutoff");
const filterMinCutoffVal = document.getElementById("filter-min-cutoff-val");
const filterBeta = document.getElementById("filter-beta");
const filterBetaVal = document.getElementById("filter-beta-val");
const filterDCutoff = document.getElementById("filter-d-cutoff");
const filterDCutoffVal = document.getElementById("filter-d-cutoff-val");
const regionsList = document.getElementById("regions-list");
const criticalCountLabel = document.getElementById("critical-count");
const errorBanner = document.getElementById("error-banner");
const stage = document.getElementById("stage");
const stagePlaceholder = document.getElementById("stage-placeholder");
const video = document.getElementById("webcam-video");
const overlayCanvas = document.getElementById("overlay-canvas");
const overlayCtx = overlayCanvas.getContext("2d");

const hudConnection = document.getElementById("hud-connection");
const hudFace = document.getElementById("hud-face");
const hudFps = document.getElementById("hud-fps");
const hudLatency = document.getElementById("hud-latency");
const hudBackend = document.getElementById("hud-backend");

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

let mediaStream = null;
let socket = null;
let cameraActive = false;
let inFlight = false;
let pendingBlob = null;
let encodingPending = false;
let rafId = null;
let lastResultAt = null;
let smoothedFps = 0;
let criticalIndexSet = new Set();
let lastResultMsg = null;

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.hidden = true;
}

function setConnectionHud(label, state) {
  hudConnection.textContent = label;
  hudConnection.dataset.state = state;
}

function setFaceHud(label, state) {
  hudFace.textContent = label;
  hudFace.dataset.state = state;
}

function resetHudMetrics() {
  lastResultAt = null;
  smoothedFps = 0;
  hudFps.textContent = "\u2014";
  hudLatency.textContent = "\u2014";
  setFaceHud("Idle", "idle");
}

function formatBackendLabel(provider, model) {
  if (!provider && !model) {
    return "\u2014";
  }
  let ep = provider || "Unknown";
  if (ep === "CUDAExecutionProvider") {
    ep = "CUDA";
  } else if (ep === "DmlExecutionProvider") {
    ep = "DirectML";
  } else if (ep === "CPUExecutionProvider") {
    ep = "CPU";
  }
  const precision = model === "landmarks_fp16.onnx" ? "fp16" : "fp32";
  return `${ep} (${precision})`;
}

function getSelectedResolution() {
  const parts = String(resolutionSelect.value || "1280x720").split("x");
  const width = Number(parts[0]) || 1280;
  const height = Number(parts[1]) || 720;
  return { width, height };
}

function getJpegQuality() {
  const raw = Number(qualityRange.value);
  if (!Number.isFinite(raw)) {
    return 0.92;
  }
  return Math.min(0.95, Math.max(0.5, raw));
}

function clearOverlay() {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function getValidatedFov() {
  const raw = Number(fovInput.value);
  if (!Number.isFinite(raw)) {
    return 60;
  }
  const clamped = Math.min(120, Math.max(20, raw));
  if (clamped !== raw) {
    fovInput.value = String(clamped);
  }
  return clamped;
}

function sendJsonCommand(payload) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(payload));
  }
}

function matMul3x3(a, b) {
  const out = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
    }
  }
  return out;
}

function projectCameraPoint(point3d, focal, cx, cy) {
  if (!point3d || point3d[2] <= 0.02) {
    return null;
  }
  return [
    focal * (point3d[0] / point3d[2]) + cx,
    focal * (point3d[1] / point3d[2]) + cy,
  ];
}

function drawHeadPoseAxes(rotmats, translation, width, height, fovDeg) {
  if (!Array.isArray(rotmats) || rotmats.length < 2 || !Array.isArray(translation) || translation.length < 3) {
    return;
  }
  const headRot = matMul3x3(rotmats[0], rotmats[1]);
  const focal = Math.hypot(width, height) / (2 * Math.tan((fovDeg * Math.PI) / 360));
  const cx = width / 2;
  const cy = height / 2;
  const origin = projectCameraPoint(translation, focal, cx, cy);
  if (!origin) {
    return;
  }

  const axisLen = 0.08;
  const axes = [
    { col: 0, color: "#ef4444" },
    { col: 1, color: "#22c55e" },
    { col: 2, color: "#3b82f6" },
  ];

  overlayCtx.save();
  overlayCtx.lineWidth = Math.max(2, width / 240);
  overlayCtx.lineCap = "round";

  for (const axis of axes) {
    const tip3d = [
      translation[0] + axisLen * headRot[0][axis.col],
      translation[1] + axisLen * headRot[1][axis.col],
      translation[2] + axisLen * headRot[2][axis.col],
    ];
    const tip2d = projectCameraPoint(tip3d, focal, cx, cy);
    if (!tip2d) {
      continue;
    }
    overlayCtx.strokeStyle = axis.color;
    overlayCtx.beginPath();
    overlayCtx.moveTo(origin[0], origin[1]);
    overlayCtx.lineTo(tip2d[0], tip2d[1]);
    overlayCtx.stroke();
  }

  overlayCtx.fillStyle = "#f8fafc";
  overlayCtx.beginPath();
  overlayCtx.arc(origin[0], origin[1], Math.max(3, width / 200), 0, Math.PI * 2);
  overlayCtx.fill();
  overlayCtx.restore();
}

function getSelectedRegions() {
  const checked = regionsList.querySelectorAll('input[name="region"]:checked');
  return Array.from(checked, (el) => el.value);
}

function getFilterPayload() {
  return {
    enabled: filterEnabledToggle.checked,
    stabilize_pose: filterPoseToggle.checked,
    min_cutoff: Number(filterMinCutoff.value),
    beta: Number(filterBeta.value),
    d_cutoff: Number(filterDCutoff.value),
    regions: getSelectedRegions(),
  };
}

function sendFilterConfig() {
  sendJsonCommand({ type: "config", filter: getFilterPayload() });
}

function drawLandmarks(points, width) {
  if (!Array.isArray(points) || points.length === 0) {
    return;
  }
  const baseSize = Math.max(2.0, width / 290);
  const baseHalf = baseSize / 2;
  const highlight = highlightCriticalToggle.checked && criticalIndexSet.size > 0;

  overlayCtx.save();
  overlayCtx.fillStyle = "#4ade80";
  overlayCtx.beginPath();
  for (let i = 0; i < points.length; i += 1) {
    if (highlight && criticalIndexSet.has(i)) {
      continue;
    }
    const pt = points[i];
    overlayCtx.rect(pt[0] - baseHalf, pt[1] - baseHalf, baseSize, baseSize);
  }
  overlayCtx.fill();

  if (highlight) {
    const critSize = Math.max(3.4, width / 175);
    const critHalf = critSize / 2;
    overlayCtx.fillStyle = "#f59e0b";
    overlayCtx.beginPath();
    for (const idx of criticalIndexSet) {
      const pt = points[idx];
      if (!pt) {
        continue;
      }
      overlayCtx.rect(pt[0] - critHalf, pt[1] - critHalf, critSize, critSize);
    }
    overlayCtx.fill();
  }
  overlayCtx.restore();
}

function renderResult(msg) {
  lastResultMsg = msg;
  clearOverlay();

  const now = performance.now();
  if (lastResultAt !== null) {
    const dt = (now - lastResultAt) / 1000;
    if (dt > 0) {
      const instantFps = 1 / dt;
      smoothedFps = smoothedFps === 0 ? instantFps : smoothedFps * 0.8 + instantFps * 0.2;
      hudFps.textContent = smoothedFps.toFixed(1);
    }
  }
  lastResultAt = now;

  if (typeof msg.latency_ms === "number") {
    hudLatency.textContent = `${msg.latency_ms.toFixed(1)} ms`;
  }
  if (msg.provider || msg.model) {
    hudBackend.textContent = formatBackendLabel(msg.provider, msg.model);
  }

  if (msg.found) {
    setFaceHud("Detected", "detected");
    drawLandmarks(msg.points, msg.width || overlayCanvas.width);
    drawHeadPoseAxes(
      msg.rotmats,
      msg.translation,
      msg.width || overlayCanvas.width,
      msg.height || overlayCanvas.height,
      typeof msg.fov === "number" ? msg.fov : getValidatedFov()
    );
  } else {
    setFaceHud("Not found", "missing");
  }
}

function scheduleNextFrame() {
  if (!cameraActive || rafId !== null) {
    return;
  }
  rafId = requestAnimationFrame(stepCapture);
}

function sendBlobOrFail(blob) {
  if (!cameraActive || !socket || socket.readyState !== WebSocket.OPEN || !blob) {
    inFlight = false;
    return false;
  }
  inFlight = true;
  try {
    socket.send(blob);
    return true;
  } catch (_err) {
    inFlight = false;
    return false;
  }
}

function stepCapture() {
  rafId = null;
  if (!cameraActive || !socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.videoWidth === 0) {
    scheduleNextFrame();
    return;
  }

  const pipelineEnabled = pipelineToggle.checked;
  if (inFlight && (!pipelineEnabled || pendingBlob !== null || encodingPending)) {
    return;
  }

  if (!inFlight) {
    inFlight = true;
    encodingPending = true;
    captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    captureCanvas.toBlob(
      (blob) => {
        encodingPending = false;
        if (!sendBlobOrFail(blob)) {
          scheduleNextFrame();
          return;
        }
        if (pipelineToggle.checked && pendingBlob === null) {
          scheduleNextFrame();
        }
      },
      "image/jpeg",
      getJpegQuality()
    );
    return;
  }

  // Pipelined 1-frame-ahead capture while the current frame is in flight.
  encodingPending = true;
  captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  captureCanvas.toBlob(
    (blob) => {
      encodingPending = false;
      if (!cameraActive || !socket || socket.readyState !== WebSocket.OPEN || !blob) {
        return;
      }
      if (!inFlight) {
        if (!sendBlobOrFail(blob)) {
          scheduleNextFrame();
        }
      } else {
        pendingBlob = blob;
      }
    },
    "image/jpeg",
    getJpegQuality()
  );
}

function stopCamera(errorMessage = null) {
  cameraActive = false;
  inFlight = false;
  pendingBlob = null;
  encodingPending = false;

  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  if (socket) {
    const closingSocket = socket;
    socket = null;
    closingSocket.onopen = null;
    closingSocket.onmessage = null;
    closingSocket.onerror = null;
    closingSocket.onclose = null;
    if (
      closingSocket.readyState === WebSocket.OPEN ||
      closingSocket.readyState === WebSocket.CONNECTING
    ) {
      closingSocket.close();
    }
  }

  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }

  video.srcObject = null;
  lastResultMsg = null;
  clearOverlay();
  stagePlaceholder.hidden = false;
  toggleCameraBtn.textContent = "Start Camera";
  toggleCameraBtn.setAttribute("aria-pressed", "false");
  resetTrackerBtn.disabled = true;
  setConnectionHud("Disconnected", "disconnected");
  hudBackend.textContent = "\u2014";
  resetHudMetrics();

  if (errorMessage) {
    showError(errorMessage);
  }
}

function openWebSocket() {
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${location.host}/ws/track`;
  setConnectionHud("Connecting...", "connecting");

  const ws = new WebSocket(wsUrl);
  socket = ws;

  ws.onopen = () => {
    if (socket !== ws || !cameraActive) {
      return;
    }
    setConnectionHud("Connected", "connected");
    resetTrackerBtn.disabled = false;
    sendJsonCommand({
      type: "config",
      fov: getValidatedFov(),
      refine: refineToggle.checked,
      filter: getFilterPayload(),
    });
    scheduleNextFrame();
  };

  ws.onmessage = (event) => {
    if (socket !== ws) {
      return;
    }
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch (_err) {
      inFlight = false;
      scheduleNextFrame();
      return;
    }

    if (msg.type === "result") {
      inFlight = false;
      clearError();
      renderResult(msg);
      if (pipelineToggle.checked && pendingBlob) {
        const nextBlob = pendingBlob;
        pendingBlob = null;
        sendBlobOrFail(nextBlob);
      }
      scheduleNextFrame();
    } else if (msg.type === "error") {
      inFlight = false;
      showError(msg.message || "Tracking error");
      if (pipelineToggle.checked && pendingBlob) {
        const nextBlob = pendingBlob;
        pendingBlob = null;
        sendBlobOrFail(nextBlob);
      }
      scheduleNextFrame();
    } else if (msg.type === "reset_ack") {
      pendingBlob = null;
      lastResultMsg = null;
      clearOverlay();
      clearError();
      resetHudMetrics();
    } else if (msg.type === "config_ack") {
      clearError();
      if (msg.provider || msg.model) {
        hudBackend.textContent = formatBackendLabel(msg.provider, msg.model);
      }
      if (Array.isArray(msg.critical_indices)) {
        criticalIndexSet = new Set(msg.critical_indices);
        criticalCountLabel.textContent = String(msg.critical_indices.length);
        if (lastResultMsg && lastResultMsg.found) {
          renderResult(lastResultMsg);
        }
      }
    }
  };

  ws.onerror = () => {
    if (socket !== ws) {
      return;
    }
    showError("WebSocket connection error while communicating with tracker backend.");
  };

  ws.onclose = () => {
    if (socket !== ws) {
      return;
    }
    if (cameraActive) {
      stopCamera("WebSocket connection closed unexpectedly.");
    } else {
      setConnectionHud("Disconnected", "disconnected");
    }
  };
}

async function startCamera() {
  clearError();

  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    const contextHint = window.isSecureContext
      ? "Camera access is unavailable in this browser."
      : "Camera access requires a secure context (use http://localhost:8000, http://127.0.0.1:8000, or HTTPS).";
    stopCamera(contextHint);
    return;
  }

  toggleCameraBtn.disabled = true;
  const { width: idealWidth, height: idealHeight } = getSelectedResolution();
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: idealWidth }, height: { ideal: idealHeight } },
      audio: false,
    });
  } catch (err) {
    const reason = err && err.message ? err.message : "Permission denied or camera unavailable.";
    toggleCameraBtn.disabled = false;
    stopCamera(`Could not access webcam: ${reason}`);
    return;
  }

  video.srcObject = mediaStream;
  try {
    await new Promise((resolve, reject) => {
      if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.videoWidth > 0) {
        resolve();
        return;
      }
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error("Failed to read webcam video metadata."));
      };
      const cleanup = () => {
        video.removeEventListener("loadedmetadata", onLoaded);
        video.removeEventListener("error", onError);
      };
      video.addEventListener("loadedmetadata", onLoaded);
      video.addEventListener("error", onError);
    });
    await video.play();
  } catch (err) {
    const reason = err && err.message ? err.message : "Unable to start video playback.";
    toggleCameraBtn.disabled = false;
    stopCamera(reason);
    return;
  }

  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  overlayCanvas.width = vw;
  overlayCanvas.height = vh;
  captureCanvas.width = vw;
  captureCanvas.height = vh;
  stage.style.aspectRatio = `${vw} / ${vh}`;

  cameraActive = true;
  stagePlaceholder.hidden = true;
  toggleCameraBtn.disabled = false;
  toggleCameraBtn.textContent = "Stop Camera";
  toggleCameraBtn.setAttribute("aria-pressed", "true");

  openWebSocket();
}

toggleCameraBtn.addEventListener("click", () => {
  if (cameraActive) {
    clearError();
    stopCamera();
  } else {
    void startCamera();
  }
});

resetTrackerBtn.addEventListener("click", () => {
  sendJsonCommand({ type: "reset" });
});

refineToggle.addEventListener("change", () => {
  sendJsonCommand({ type: "config", refine: refineToggle.checked });
});

pipelineToggle.addEventListener("change", () => {
  if (!pipelineToggle.checked) {
    pendingBlob = null;
  } else if (cameraActive) {
    scheduleNextFrame();
  }
});

resolutionSelect.addEventListener("change", () => {
  if (cameraActive) {
    stopCamera();
    void startCamera();
  }
});

qualityRange.addEventListener("input", () => {
  qualityValue.textContent = `${Math.round(getJpegQuality() * 100)}%`;
});

mirrorToggle.addEventListener("change", () => {
  stage.dataset.mirrored = String(mirrorToggle.checked);
});

fovInput.addEventListener("change", () => {
  const fov = getValidatedFov();
  sendJsonCommand({ type: "config", fov });
});

filterEnabledToggle.addEventListener("change", () => {
  sendFilterConfig();
});

filterPoseToggle.addEventListener("change", () => {
  sendFilterConfig();
});

highlightCriticalToggle.addEventListener("change", () => {
  if (lastResultMsg && lastResultMsg.found) {
    renderResult(lastResultMsg);
  }
});

filterMinCutoff.addEventListener("input", () => {
  filterMinCutoffVal.textContent = `${Number(filterMinCutoff.value).toFixed(1)} Hz`;
  sendFilterConfig();
});

filterBeta.addEventListener("input", () => {
  filterBetaVal.textContent = Number(filterBeta.value).toFixed(3);
  sendFilterConfig();
});

filterDCutoff.addEventListener("input", () => {
  filterDCutoffVal.textContent = `${Number(filterDCutoff.value).toFixed(1)} Hz`;
  sendFilterConfig();
});

regionsList.addEventListener("change", (event) => {
  if (event.target && event.target.name === "region") {
    sendFilterConfig();
  }
});

window.addEventListener("beforeunload", () => {
  stopCamera();
});
