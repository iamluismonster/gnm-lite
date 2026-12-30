import { KNOWN_ASSET_SIZES } from "./tracker/modelCache";
import { defaultFilterConfig } from "./tracker/stabilizer";
import type {
  ActiveBackend,
  BackendPreference,
  DownloadProgress,
  FilterConfig,
  LandmarkModelName,
  RegionId,
  RegionMeta,
  TrackingResult,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from "./tracker/types";

const errorBanner = document.getElementById("error-banner") as HTMLDivElement;
const modelProgress = document.getElementById("model-progress") as HTMLProgressElement;
const progressPercent = document.getElementById("progress-percent") as HTMLSpanElement;
const progressStatus = document.getElementById("progress-status") as HTMLParagraphElement;
const backendSelect = document.getElementById("backend-select") as HTMLSelectElement;
const clearCacheBtn = document.getElementById("clear-cache-btn") as HTMLButtonElement;

const toggleCameraBtn = document.getElementById("toggle-camera-btn") as HTMLButtonElement;
const resetTrackerBtn = document.getElementById("reset-tracker-btn") as HTMLButtonElement;
const refineToggle = document.getElementById("refine-toggle") as HTMLInputElement;
const pipelineToggle = document.getElementById("pipeline-toggle") as HTMLInputElement;
const mirrorToggle = document.getElementById("mirror-toggle") as HTMLInputElement;
const resolutionSelect = document.getElementById("resolution-select") as HTMLSelectElement;
const fovInput = document.getElementById("fov-input") as HTMLInputElement;

const filterEnabledToggle = document.getElementById("filter-enabled") as HTMLInputElement;
const filterPoseToggle = document.getElementById("filter-pose") as HTMLInputElement;
const highlightCriticalToggle = document.getElementById("highlight-critical") as HTMLInputElement;
const filterMinCutoff = document.getElementById("filter-min-cutoff") as HTMLInputElement;
const filterMinCutoffVal = document.getElementById("filter-min-cutoff-val") as HTMLSpanElement;
const filterBeta = document.getElementById("filter-beta") as HTMLInputElement;
const filterBetaVal = document.getElementById("filter-beta-val") as HTMLSpanElement;
const filterDCutoff = document.getElementById("filter-d-cutoff") as HTMLInputElement;
const filterDCutoffVal = document.getElementById("filter-d-cutoff-val") as HTMLSpanElement;
const regionsList = document.getElementById("regions-list") as HTMLDivElement;
const criticalCountLabel = document.getElementById("critical-count") as HTMLSpanElement;

const stage = document.getElementById("stage") as HTMLDivElement;
const stagePlaceholder = document.getElementById("stage-placeholder") as HTMLDivElement;
const video = document.getElementById("webcam-video") as HTMLVideoElement;
const overlayCanvas = document.getElementById("overlay-canvas") as HTMLCanvasElement;
const overlayCtx = overlayCanvas.getContext("2d")!;

const hudStatus = document.getElementById("hud-status") as HTMLElement;
const hudFace = document.getElementById("hud-face") as HTMLElement;
const hudFps = document.getElementById("hud-fps") as HTMLElement;
const hudLatency = document.getElementById("hud-latency") as HTMLElement;
const hudBackend = document.getElementById("hud-backend") as HTMLElement;

const ortBaseUrl = new URL(`${import.meta.env.BASE_URL}ort/`, document.baseURI).href;
const modelsBaseUrl = new URL(`${import.meta.env.BASE_URL}models/`, document.baseURI).href;

let worker: Worker | null = null;
let workerReady = false;
let mediaStream: MediaStream | null = null;
let cameraActive = false;
let inFlight = false;
let pendingBitmap: ImageBitmap | null = null;
let stagingBitmap = false;
let rafId: number | null = null;
let lastResultAt: number | null = null;
let smoothedFps = 0;
let lastLiveStatusText = "";
let lastResult: TrackingResult | null = null;

const fileProgress = new Map<string, { loaded: number; total: number }>();

function showError(message: string): void {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function clearError(): void {
  errorBanner.textContent = "";
  errorBanner.hidden = true;
}

function setStatusHud(label: string, state: "loading" | "ready" | "error"): void {
  hudStatus.textContent = label;
  hudStatus.dataset.state = state;
}

function setFaceHud(label: string, state: "idle" | "detected" | "missing"): void {
  hudFace.textContent = label;
  hudFace.dataset.state = state;
}

function setLiveStatus(text: string): void {
  if (lastLiveStatusText !== text) {
    lastLiveStatusText = text;
    progressStatus.textContent = text;
  }
}

function formatBackendLabel(
  backend: ActiveBackend,
  model: LandmarkModelName
): string {
  const ep = backend === "webgpu" ? "WebGPU" : "WASM";
  const precision = model === "landmarks_fp16.onnx" ? "fp16" : "fp32";
  const threads = self.crossOriginIsolated && backend === "wasm" ? " MT" : "";
  return `${ep}${threads} (${precision})`;
}

function getSelectedResolution(): { width: number; height: number } {
  const parts = String(resolutionSelect.value || "1280x720").split("x");
  const width = Number(parts[0]) || 1280;
  const height = Number(parts[1]) || 720;
  return { width, height };
}

function getValidatedFov(): number {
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

function getSelectedRegions(): RegionId[] {
  const checked = regionsList.querySelectorAll<HTMLInputElement>(
    'input[name="region"]:checked'
  );
  return Array.from(checked, (el) => el.value as RegionId);
}

function getFilterPayload(): FilterConfig {
  return {
    enabled: filterEnabledToggle.checked,
    stabilize_pose: filterPoseToggle.checked,
    min_cutoff: Number(filterMinCutoff.value),
    beta: Number(filterBeta.value),
    d_cutoff: Number(filterDCutoff.value),
    regions: getSelectedRegions(),
  };
}

function updateSliderReadouts(): void {
  filterMinCutoffVal.textContent = `${Number(filterMinCutoff.value).toFixed(2)} Hz`;
  filterBetaVal.textContent = Number(filterBeta.value).toFixed(3);
  filterDCutoffVal.textContent = `${Number(filterDCutoff.value).toFixed(1)} Hz`;
}

function updateRegionCounts(regions: RegionMeta[]): void {
  for (const r of regions) {
    const input = regionsList.querySelector<HTMLInputElement>(
      `input[name="region"][value="${r.id}"]`
    );
    const labelSpan = input?.parentElement?.querySelector("span");
    if (labelSpan) {
      labelSpan.textContent = r.label;
    }
  }
}

function postToWorker(msg: WorkerInboundMessage, transfer?: Transferable[]): void {
  if (!worker) {
    return;
  }
  if (transfer && transfer.length > 0) {
    worker.postMessage(msg, transfer);
  } else {
    worker.postMessage(msg);
  }
}

function handleProgress(progress: DownloadProgress): void {
  const fallbackTotal = KNOWN_ASSET_SIZES[progress.file] ?? 1;
  const total = progress.total ?? fallbackTotal;
  fileProgress.set(progress.file, {
    loaded: Math.min(progress.loaded, total),
    total,
  });

  let sumLoaded = 0;
  let sumTotal = 0;
  for (const entry of fileProgress.values()) {
    sumLoaded += entry.loaded;
    sumTotal += entry.total;
  }

  if (progress.total === null && progress.stage === "downloading") {
    modelProgress.removeAttribute("value");
    progressPercent.textContent = "…";
  } else {
    const pct = sumTotal > 0 ? Math.min(100, Math.round((sumLoaded / sumTotal) * 100)) : 0;
    modelProgress.value = pct;
    progressPercent.textContent = `${pct}%`;
  }

  if (progress.stage === "downloading") {
    setLiveStatus(`Downloading ${progress.file}…`);
  } else if (progress.stage === "cached") {
    setLiveStatus(`Loaded ${progress.file} from browser cache.`);
  } else {
    setLiveStatus(`Initializing ${progress.file}…`);
  }
}

function clearOverlay(): void {
  overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
}

function drawLandmarks(
  points: Float32Array,
  criticalMask: Uint8Array | null,
  width: number
): void {
  const count = Math.floor(points.length / 2);
  if (count === 0) {
    return;
  }
  const baseSize = Math.max(2.0, width / 290);
  const baseHalf = baseSize / 2;
  const highlight = highlightCriticalToggle.checked && criticalMask !== null;

  overlayCtx.save();
  overlayCtx.fillStyle = "#4ade80";
  overlayCtx.beginPath();
  for (let i = 0; i < count; i += 1) {
    if (highlight && criticalMask![i]) {
      continue;
    }
    const x = points[i * 2];
    const y = points[i * 2 + 1];
    overlayCtx.rect(x - baseHalf, y - baseHalf, baseSize, baseSize);
  }
  overlayCtx.fill();

  if (highlight && criticalMask) {
    const critSize = Math.max(3.4, width / 175);
    const critHalf = critSize / 2;
    overlayCtx.fillStyle = "#f59e0b";
    overlayCtx.beginPath();
    for (let i = 0; i < count; i += 1) {
      if (!criticalMask[i]) {
        continue;
      }
      const x = points[i * 2];
      const y = points[i * 2 + 1];
      overlayCtx.rect(x - critHalf, y - critHalf, critSize, critSize);
    }
    overlayCtx.fill();
  }
  overlayCtx.restore();
}

function projectCameraPoint(
  px: number,
  py: number,
  pz: number,
  focal: number,
  cx: number,
  cy: number
): [number, number] | null {
  if (pz <= 0.02) {
    return null;
  }
  return [focal * (px / pz) + cx, focal * (py / pz) + cy];
}

function drawHeadPoseAxes(
  rotmats: Float32Array,
  translation: Float32Array,
  width: number,
  height: number,
  fovDeg: number
): void {
  if (rotmats.length < 18 || translation.length < 3) {
    return;
  }

  // headRot = rotmats[0] @ rotmats[1]
  const headRot = new Float32Array(9);
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      headRot[r * 3 + c] =
        rotmats[r * 3 + 0] * rotmats[9 + 0 * 3 + c] +
        rotmats[r * 3 + 1] * rotmats[9 + 1 * 3 + c] +
        rotmats[r * 3 + 2] * rotmats[9 + 2 * 3 + c];
    }
  }

  const focal =
    Math.hypot(width, height) / (2 * Math.tan((fovDeg * Math.PI) / 360));
  const cx = width / 2;
  const cy = height / 2;
  const origin = projectCameraPoint(
    translation[0],
    translation[1],
    translation[2],
    focal,
    cx,
    cy
  );
  if (!origin) {
    return;
  }

  const axisLen = 0.08;
  const axes = [
    { col: 0, color: "#ef4444" },
    { col: 1, color: "#22c55e" },
    { col: 2, color: "#3b82f6" },
  ] as const;

  overlayCtx.save();
  overlayCtx.lineWidth = Math.max(2, width / 240);
  overlayCtx.lineCap = "round";

  for (const axis of axes) {
    const tip2d = projectCameraPoint(
      translation[0] + axisLen * headRot[0 * 3 + axis.col],
      translation[1] + axisLen * headRot[1 * 3 + axis.col],
      translation[2] + axisLen * headRot[2 * 3 + axis.col],
      focal,
      cx,
      cy
    );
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

function renderResult(res: TrackingResult): void {
  lastResult = res;
  if (
    overlayCanvas.width !== res.width ||
    overlayCanvas.height !== res.height
  ) {
    overlayCanvas.width = res.width;
    overlayCanvas.height = res.height;
  }
  clearOverlay();

  const now = performance.now();
  if (lastResultAt !== null) {
    const dt = (now - lastResultAt) / 1000;
    if (dt > 0) {
      const instantFps = 1 / dt;
      smoothedFps =
        smoothedFps === 0 ? instantFps : smoothedFps * 0.8 + instantFps * 0.2;
      hudFps.textContent = smoothedFps.toFixed(1);
    }
  }
  lastResultAt = now;

  hudLatency.textContent = `${res.latencyMs.toFixed(1)} ms`;
  hudBackend.textContent = formatBackendLabel(res.backend, res.model);

  if (res.found && res.points && res.rotmats && res.translation) {
    setFaceHud("Detected", "detected");
    drawLandmarks(res.points, res.criticalMask, res.width);
    drawHeadPoseAxes(res.rotmats, res.translation, res.width, res.height, res.fov);
  } else {
    setFaceHud("Not found", "missing");
  }
}

function sendFrameBitmap(bitmap: ImageBitmap): void {
  if (!cameraActive || !workerReady || !worker) {
    bitmap.close();
    inFlight = false;
    return;
  }
  inFlight = true;
  postToWorker(
    {
      type: "frame",
      bitmap,
      fov: getValidatedFov(),
      ts: performance.now(),
    },
    [bitmap]
  );
}

function scheduleNextFrame(): void {
  if (!cameraActive || rafId !== null) {
    return;
  }
  rafId = requestAnimationFrame(() => {
    void stepCapture();
  });
}

async function stepCapture(): Promise<void> {
  rafId = null;
  if (!cameraActive || !workerReady) {
    return;
  }
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.videoWidth === 0) {
    scheduleNextFrame();
    return;
  }

  const pipelineEnabled = pipelineToggle.checked;
  if (inFlight && (!pipelineEnabled || pendingBitmap !== null || stagingBitmap)) {
    return;
  }

  if (!inFlight) {
    inFlight = true;
    stagingBitmap = true;
    try {
      const bitmap = await createImageBitmap(video);
      stagingBitmap = false;
      if (!cameraActive) {
        bitmap.close();
        inFlight = false;
        return;
      }
      sendFrameBitmap(bitmap);
      if (pipelineToggle.checked && pendingBitmap === null) {
        scheduleNextFrame();
      }
    } catch {
      stagingBitmap = false;
      inFlight = false;
      scheduleNextFrame();
    }
    return;
  }

  stagingBitmap = true;
  try {
    const bitmap = await createImageBitmap(video);
    stagingBitmap = false;
    if (!cameraActive) {
      bitmap.close();
      return;
    }
    if (!inFlight) {
      sendFrameBitmap(bitmap);
      if (pipelineToggle.checked) {
        scheduleNextFrame();
      }
    } else {
      if (pendingBitmap) {
        pendingBitmap.close();
      }
      pendingBitmap = bitmap;
    }
  } catch {
    stagingBitmap = false;
  }
}

function resetCameraControlsToStopped(): void {
  cameraActive = false;
  inFlight = false;
  stagingBitmap = false;
  if (pendingBitmap) {
    pendingBitmap.close();
    pendingBitmap = null;
  }
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }
  video.srcObject = null;
  stagePlaceholder.hidden = false;
  clearOverlay();
  lastResultAt = null;
  smoothedFps = 0;
  hudFps.textContent = "\u2014";
  hudLatency.textContent = "\u2014";
  setFaceHud("Idle", "idle");

  toggleCameraBtn.textContent = "Start Camera";
  toggleCameraBtn.setAttribute("aria-pressed", "false");
  toggleCameraBtn.disabled = !workerReady;
  resetTrackerBtn.disabled = true;
  resolutionSelect.disabled = false;
}

async function startCamera(): Promise<void> {
  clearError();
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    showError(
      "Camera API is unavailable. Serve over http://localhost, http://127.0.0.1, or https://."
    );
    resetCameraControlsToStopped();
    return;
  }

  const { width, height } = getSelectedResolution();
  toggleCameraBtn.disabled = true;
  resolutionSelect.disabled = true;

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: width },
        height: { ideal: height },
        facingMode: "user",
      },
      audio: false,
    });
    video.srcObject = mediaStream;
    await video.play();

    const actualW = video.videoWidth || width;
    const actualH = video.videoHeight || height;
    overlayCanvas.width = actualW;
    overlayCanvas.height = actualH;
    stage.style.aspectRatio = `${actualW} / ${actualH}`;

    cameraActive = true;
    stagePlaceholder.hidden = true;
    toggleCameraBtn.textContent = "Stop Camera";
    toggleCameraBtn.setAttribute("aria-pressed", "true");
    toggleCameraBtn.disabled = false;
    resetTrackerBtn.disabled = false;
    scheduleNextFrame();
  } catch (err) {
    const msg =
      err instanceof Error
        ? err.message
        : "Unable to access camera device or permission denied.";
    showError(`Camera error: ${msg}`);
    resetCameraControlsToStopped();
  }
}

function initWorker(): void {
  if (worker) {
    worker.terminate();
  }
  workerReady = false;
  fileProgress.clear();
  modelProgress.value = 0;
  progressPercent.textContent = "0%";
  setStatusHud("Loading", "loading");
  setLiveStatus("Loading models into browser cache…");
  toggleCameraBtn.disabled = true;

  worker = new Worker(new URL("./tracker/worker.ts", import.meta.url), {
    type: "module",
  });

  worker.addEventListener("message", (event: MessageEvent<WorkerOutboundMessage>) => {
    const msg = event.data;
    switch (msg.type) {
      case "progress": {
        handleProgress(msg.progress);
        break;
      }
      case "ready": {
        workerReady = true;
        modelProgress.value = 100;
        progressPercent.textContent = "100%";
        setLiveStatus(
          `Ready (${formatBackendLabel(msg.backend, msg.model)}).`
        );
        setStatusHud("Ready", "ready");
        hudBackend.textContent = formatBackendLabel(msg.backend, msg.model);
        updateRegionCounts(msg.regions);
        criticalCountLabel.textContent = String(msg.criticalIndices.length);
        toggleCameraBtn.disabled = false;
        if (cameraActive) {
          scheduleNextFrame();
        }
        break;
      }
      case "result": {
        inFlight = false;
        renderResult(msg.result);
        if (cameraActive) {
          if (pendingBitmap) {
            const next = pendingBitmap;
            pendingBitmap = null;
            sendFrameBitmap(next);
          }
          scheduleNextFrame();
        }
        break;
      }
      case "config_ack": {
        criticalCountLabel.textContent = String(msg.criticalIndices.length);
        hudBackend.textContent = formatBackendLabel(msg.backend, msg.model);
        break;
      }
      case "reset_ack": {
        clearOverlay();
        setFaceHud("Idle", "idle");
        break;
      }
      case "cache_cleared": {
        setLiveStatus("Model cache cleared. Reload or switch backend to re-download.");
        break;
      }
      case "error": {
        showError(msg.message);
        if (msg.fatal) {
          setStatusHud("Error", "error");
          setLiveStatus("Initialization failed.");
          resetCameraControlsToStopped();
        } else {
          inFlight = false;
          if (cameraActive) {
            scheduleNextFrame();
          }
        }
        break;
      }
    }
  });

  worker.addEventListener("error", (event) => {
    showError(`Worker error: ${event.message || "Unexpected worker failure"}`);
    setStatusHud("Error", "error");
    resetCameraControlsToStopped();
  });

  const filter = defaultFilterConfig();
  postToWorker({
    type: "init",
    backend: backendSelect.value as BackendPreference,
    ortBaseUrl,
    modelsBaseUrl,
    fov: getValidatedFov(),
    refine: refineToggle.checked,
    filter,
  });
}

toggleCameraBtn.addEventListener("click", () => {
  if (cameraActive) {
    resetCameraControlsToStopped();
  } else {
    void startCamera();
  }
});

resetTrackerBtn.addEventListener("click", () => {
  postToWorker({ type: "reset" });
});

clearCacheBtn.addEventListener("click", () => {
  clearError();
  postToWorker({ type: "clear_cache" });
});

backendSelect.addEventListener("change", () => {
  clearError();
  setLiveStatus("Switching inference backend…");
  postToWorker({
    type: "config",
    backend: backendSelect.value as BackendPreference,
  });
});

refineToggle.addEventListener("change", () => {
  postToWorker({ type: "config", refine: refineToggle.checked });
});

fovInput.addEventListener("change", () => {
  postToWorker({ type: "config", fov: getValidatedFov() });
});

mirrorToggle.addEventListener("change", () => {
  stage.dataset.mirrored = mirrorToggle.checked ? "true" : "false";
});

highlightCriticalToggle.addEventListener("change", () => {
  if (!cameraActive && lastResult) {
    renderResult(lastResult);
  }
});

function sendFilterConfig(): void {
  postToWorker({ type: "config", filter: getFilterPayload() });
}

for (const input of [
  filterEnabledToggle,
  filterPoseToggle,
  filterMinCutoff,
  filterBeta,
  filterDCutoff,
]) {
  input.addEventListener("input", () => {
    updateSliderReadouts();
    sendFilterConfig();
  });
  input.addEventListener("change", () => {
    updateSliderReadouts();
    sendFilterConfig();
  });
}

regionsList.addEventListener("change", (event) => {
  const target = event.target as HTMLElement | null;
  if (target && target instanceof HTMLInputElement && target.name === "region") {
    sendFilterConfig();
  }
});

updateSliderReadouts();
initWorker();
