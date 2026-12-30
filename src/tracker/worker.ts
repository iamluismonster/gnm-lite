import * as ort from "onnxruntime-web";
import {
  cameraMatrix,
  cropFrameToRgb448,
  evaluateLandmarkQuality,
  inverseMapLandmarks,
  LANDMARK_CROP_SIZE,
} from "./landmarks";
import { clearModelCache, fetchModelAsset } from "./modelCache";
import { loadGeometryFromNpz } from "./npzLoader";
import { Refiner, type RawParamsEstimate } from "./refiner";
import { defaultFilterConfig, LandmarkStabilizer } from "./stabilizer";
import type {
  ActiveBackend,
  BackendPreference,
  FilterConfig,
  LandmarkModelName,
  TrackingResult,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from "./types";
import {
  computeYunetLetterbox,
  postprocessYunet,
  rgbaToBgrNchw640,
  YUNET_INPUT_SIZE,
  type FaceArea,
  type YunetOutputs,
} from "./yunet";

interface WorkerScope {
  crossOriginIsolated?: boolean;
  postMessage(message: WorkerOutboundMessage, transfer?: Transferable[]): void;
  addEventListener(
    type: "message",
    listener: (event: MessageEvent<WorkerInboundMessage>) => void
  ): void;
}

const workerSelf = globalThis as unknown as WorkerScope;

let detectorSession: ort.InferenceSession | null = null;
let landmarkSession: ort.InferenceSession | null = null;
let paramsSession: ort.InferenceSession | null = null;

let activeBackend: ActiveBackend = "wasm";
let activeModel: LandmarkModelName = "landmarks.onnx";
let backendPreference: BackendPreference = "auto";
let modelsBaseUrl = "";
let currentFov = 60;
let refineEnabled = true;
let currentFilter: FilterConfig = defaultFilterConfig();

let refiner: Refiner | null = null;
let stabilizer: LandmarkStabilizer | null = null;
let prevPoints: Float32Array | null = null;
let isReady = false;

let processingFrame = false;
let pendingFrame: { bitmap: ImageBitmap; fov: number; ts: number } | null = null;

const yunetCanvas = new OffscreenCanvas(YUNET_INPUT_SIZE, YUNET_INPUT_SIZE);
const yunetCtx = yunetCanvas.getContext("2d", { willReadFrequently: true });
const cropCanvas = new OffscreenCanvas(LANDMARK_CROP_SIZE, LANDMARK_CROP_SIZE);
const cropCtx = cropCanvas.getContext("2d", { willReadFrequently: true });
const downscaleCanvas = new OffscreenCanvas(1, 1);

const yunetInputBuffer = new Float32Array(
  3 * YUNET_INPUT_SIZE * YUNET_INPUT_SIZE
);
const cropRgbBuffer = new Uint8Array(
  LANDMARK_CROP_SIZE * LANDMARK_CROP_SIZE * 3
);

function postMsg(
  msg: WorkerOutboundMessage,
  transfer?: Transferable[]
): void {
  workerSelf.postMessage(msg, transfer);
}

function emitProgress(
  file: string,
  loaded: number,
  total: number | null,
  stage: "downloading" | "cached" | "initializing"
): void {
  postMsg({
    type: "progress",
    progress: { file, loaded, total, stage },
  });
}

async function probeWebGpuAdapter(): Promise<boolean> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return false;
  }
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown | null> } }).gpu;
  if (!gpu) {
    return false;
  }
  try {
    const adapter = await gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

function disposeTensorRecord(record: Record<string, ort.Tensor>): void {
  for (const tensor of Object.values(record)) {
    try {
      tensor.dispose();
    } catch {
      // Ignore disposal errors on CPU tensors.
    }
  }
}

async function initLandmarkSession(
  preference: BackendPreference
): Promise<{
  session: ort.InferenceSession;
  backend: ActiveBackend;
  model: LandmarkModelName;
}> {
  if (preference === "auto" || preference === "webgpu") {
    const hasGpu = await probeWebGpuAdapter();
    if (hasGpu) {
      let candidate: ort.InferenceSession | null = null;
      try {
        const fp16Bytes = await fetchModelAsset("landmarks_fp16.onnx", {
          modelsBaseUrl,
          onProgress: (p) => postMsg({ type: "progress", progress: p }),
        });
        emitProgress("landmarks_fp16.onnx", fp16Bytes.byteLength, fp16Bytes.byteLength, "initializing");
        candidate = await ort.InferenceSession.create(fp16Bytes, {
          executionProviders: ["webgpu"],
        });
        const warmupInput = new ort.Tensor(
          "uint8",
          new Uint8Array(LANDMARK_CROP_SIZE * LANDMARK_CROP_SIZE * 3),
          [1, LANDMARK_CROP_SIZE, LANDMARK_CROP_SIZE, 3]
        );
        const warmupOut = await candidate.run({ image: warmupInput });
        warmupInput.dispose();
        disposeTensorRecord(warmupOut);
        return {
          session: candidate,
          backend: "webgpu",
          model: "landmarks_fp16.onnx",
        };
      } catch (err) {
        if (candidate) {
          try {
            await candidate.release();
          } catch {
            // Ignore cleanup errors.
          }
        }
        if (preference === "webgpu") {
          const reason = err instanceof Error ? err.message : String(err);
          postMsg({
            type: "error",
            message: `WebGPU landmark initialization failed (${reason}); falling back to WASM FP32.`,
            fatal: false,
          });
        }
      }
    } else if (preference === "webgpu") {
      postMsg({
        type: "error",
        message: "WebGPU adapter is unavailable in this browser; falling back to WASM FP32.",
        fatal: false,
      });
    }
  }

  const fp32Bytes = await fetchModelAsset("landmarks.onnx", {
    modelsBaseUrl,
    onProgress: (p) => postMsg({ type: "progress", progress: p }),
  });
  emitProgress("landmarks.onnx", fp32Bytes.byteLength, fp32Bytes.byteLength, "initializing");
  const wasmSession = await ort.InferenceSession.create(fp32Bytes, {
    executionProviders: ["wasm"],
  });
  return {
    session: wasmSession,
    backend: "wasm",
    model: "landmarks.onnx",
  };
}

async function initializePipeline(msg: Extract<WorkerInboundMessage, { type: "init" }>): Promise<void> {
  isReady = false;
  prevPoints = null;
  backendPreference = msg.backend;
  modelsBaseUrl = msg.modelsBaseUrl;
  currentFov = msg.fov;
  refineEnabled = msg.refine;
  currentFilter = msg.filter;

  ort.env.wasm.wasmPaths = msg.ortBaseUrl;
  ort.env.wasm.numThreads = workerSelf.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 2)
    : 1;
  ort.env.wasm.proxy = false;

  const progressOpt = {
    modelsBaseUrl,
    onProgress: (p: { file: string; loaded: number; total: number | null; stage: "downloading" | "cached" | "initializing" }) =>
      postMsg({ type: "progress", progress: p }),
  };

  const [detectorBytes, paramsBytes, npzBytes] = await Promise.all([
    fetchModelAsset("face_detector.onnx", progressOpt),
    fetchModelAsset("params.onnx", progressOpt),
    fetchModelAsset("geometry.npz", progressOpt),
  ]);

  emitProgress("geometry.npz", npzBytes.byteLength, npzBytes.byteLength, "initializing");
  const geometry = await loadGeometryFromNpz(npzBytes);
  refiner = new Refiner(geometry);
  stabilizer = new LandmarkStabilizer(geometry.trust, currentFilter);

  emitProgress("face_detector.onnx", detectorBytes.byteLength, detectorBytes.byteLength, "initializing");
  detectorSession = await ort.InferenceSession.create(detectorBytes, {
    executionProviders: ["wasm"],
  });

  emitProgress("params.onnx", paramsBytes.byteLength, paramsBytes.byteLength, "initializing");
  paramsSession = await ort.InferenceSession.create(paramsBytes, {
    executionProviders: ["wasm"],
  });

  const lm = await initLandmarkSession(backendPreference);
  landmarkSession = lm.session;
  activeBackend = lm.backend;
  activeModel = lm.model;
  isReady = true;

  postMsg({
    type: "ready",
    backend: activeBackend,
    model: activeModel,
    regions: stabilizer.getRegionMetadata(),
    criticalIndices: [...stabilizer.criticalIndices],
  });
}

async function detectFace(
  bitmap: ImageBitmap,
  width: number,
  height: number
): Promise<FaceArea | null> {
  if (!detectorSession || !yunetCtx) {
    return null;
  }
  const { scale, nw, nh } = computeYunetLetterbox(width, height);
  yunetCtx.setTransform(1, 0, 0, 1, 0, 0);
  yunetCtx.clearRect(0, 0, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE);
  yunetCtx.imageSmoothingEnabled = true;
  yunetCtx.imageSmoothingQuality = "high";
  yunetCtx.drawImage(bitmap, 0, 0, nw, nh);

  const imgData = yunetCtx.getImageData(0, 0, nw, nh);
  rgbaToBgrNchw640(imgData.data, nw, nh, nw, yunetInputBuffer);

  const inputTensor = new ort.Tensor("float32", yunetInputBuffer, [
    1,
    3,
    YUNET_INPUT_SIZE,
    YUNET_INPUT_SIZE,
  ]);
  const outputs = await detectorSession.run({ input: inputTensor });
  inputTensor.dispose();

  try {
    const yunetOutputs: YunetOutputs = {
      cls_8: outputs.cls_8.data as Float32Array,
      cls_16: outputs.cls_16.data as Float32Array,
      cls_32: outputs.cls_32.data as Float32Array,
      obj_8: outputs.obj_8.data as Float32Array,
      obj_16: outputs.obj_16.data as Float32Array,
      obj_32: outputs.obj_32.data as Float32Array,
      bbox_8: outputs.bbox_8.data as Float32Array,
      bbox_16: outputs.bbox_16.data as Float32Array,
      bbox_32: outputs.bbox_32.data as Float32Array,
    };
    return postprocessYunet(yunetOutputs, scale);
  } finally {
    disposeTensorRecord(outputs);
  }
}

async function runLandmarks(
  bitmap: ImageBitmap,
  width: number,
  height: number,
  areaOrPoints: FaceArea | Float32Array
): Promise<{ points: Float32Array; sigma: Float32Array }> {
  if (!landmarkSession || !cropCtx) {
    throw new Error("Landmark session is not initialized");
  }
  const { rgb, transform } = cropFrameToRgb448(
    bitmap,
    width,
    height,
    cropCtx,
    areaOrPoints,
    downscaleCanvas,
    cropRgbBuffer
  );

  const inputTensor = new ort.Tensor("uint8", rgb, [
    1,
    LANDMARK_CROP_SIZE,
    LANDMARK_CROP_SIZE,
    3,
  ]);
  const outputs = await landmarkSession.run({ image: inputTensor });
  inputTensor.dispose();

  try {
    const lmPixelTensor = outputs.landmarks_pixel;
    const lmVarTensor = outputs.landmarks_variances;
    const lmPixel =
      lmPixelTensor.location === "cpu"
        ? (lmPixelTensor.data as Float32Array)
        : ((await lmPixelTensor.getData()) as Float32Array);
    const lmVar =
      lmVarTensor.location === "cpu"
        ? (lmVarTensor.data as Float32Array)
        : ((await lmVarTensor.getData()) as Float32Array);
    return inverseMapLandmarks(lmPixel, lmVar, transform);
  } finally {
    disposeTensorRecord(outputs);
  }
}

function emptyResult(
  width: number,
  height: number,
  fov: number,
  latencyMs: number
): TrackingResult {
  return {
    found: false,
    width,
    height,
    fov,
    refine: refineEnabled,
    backend: activeBackend,
    model: activeModel,
    latencyMs,
    points: null,
    criticalMask: null,
    rotmats: null,
    translation: null,
  };
}

async function processFrame(
  bitmap: ImageBitmap,
  frameFov: number,
  ts: number
): Promise<void> {
  const startMs = performance.now();
  const width = bitmap.width;
  const height = bitmap.height;
  let bitmapClosed = false;
  const closeBitmap = (): void => {
    if (!bitmapClosed) {
      bitmapClosed = true;
      bitmap.close();
    }
  };

  try {
    if (!isReady || !paramsSession || !landmarkSession || !detectorSession) {
      closeBitmap();
      return;
    }

    let area: FaceArea | Float32Array | null = prevPoints;
    if (area === null) {
      const box = await detectFace(bitmap, width, height);
      if (box === null) {
        closeBitmap();
        prevPoints = null;
        postMsg({
          type: "result",
          result: emptyResult(width, height, frameFov, performance.now() - startMs),
        });
        return;
      }
      const pass1 = await runLandmarks(bitmap, width, height, box);
      area = pass1.points;
    }

    const { points, sigma } = await runLandmarks(bitmap, width, height, area);
    // All Canvas draws from this ImageBitmap are complete — close immediately.
    closeBitmap();

    prevPoints = null;
    const quality = evaluateLandmarkQuality(points, sigma, width, height);
    if (!quality.ok) {
      postMsg({
        type: "result",
        result: emptyResult(width, height, frameFov, performance.now() - startMs),
      });
      return;
    }

    const camMat = cameraMatrix(width, height, frameFov);
    const ptsTensor = new ort.Tensor("float32", points, [1, 729, 2]);
    const camTensor = new ort.Tensor("float32", camMat, [1, 3, 3]);
    const paramsOut = await paramsSession.run({
      points: ptsTensor,
      camera_to_image: camTensor,
    });
    ptsTensor.dispose();
    camTensor.dispose();

    let valid = false;
    let rawEstimate: RawParamsEstimate;
    try {
      const validData = paramsOut.valid.data as Uint8Array;
      valid = Boolean(validData[0]);
      if (!valid) {
        postMsg({
          type: "result",
          result: emptyResult(width, height, frameFov, performance.now() - startMs),
        });
        return;
      }
      rawEstimate = {
        expression: new Float32Array(
          paramsOut["expression.coefficients"].data as Float32Array
        ),
        identity: new Float32Array(
          paramsOut["identity.coefficients"].data as Float32Array
        ),
        rotations: new Float32Array(
          paramsOut["rotations.rotmats"].data as Float32Array
        ),
        translation: new Float32Array(
          paramsOut["translation.camera"].data as Float32Array
        ),
      };
    } finally {
      disposeTensorRecord(paramsOut);
    }

    let finalEstimate: RawParamsEstimate = rawEstimate;
    if (refineEnabled && refiner) {
      const refined = refiner.refine(
        rawEstimate,
        points,
        sigma,
        quality.inside,
        camMat
      );
      if (refined === null) {
        postMsg({
          type: "result",
          result: emptyResult(width, height, frameFov, performance.now() - startMs),
        });
        return;
      }
      finalEstimate = refined;
    }

    prevPoints = new Float32Array(points);

    let outPoints: Float32Array = new Float32Array(points);
    let outRotmats: Float32Array = new Float32Array(finalEstimate.rotations);
    let outTranslation: Float32Array = new Float32Array(finalEstimate.translation);
    const outMask = stabilizer
      ? new Uint8Array(stabilizer.mask)
      : new Uint8Array(729);

    if (stabilizer) {
      const stabilized = stabilizer.apply(
        outPoints,
        outRotmats,
        outTranslation,
        ts / 1000
      );
      outPoints = stabilized.points;
      outRotmats = stabilized.rotmats;
      outTranslation = stabilized.translation;
    }

    const result: TrackingResult = {
      found: true,
      width,
      height,
      fov: frameFov,
      refine: refineEnabled,
      backend: activeBackend,
      model: activeModel,
      latencyMs: performance.now() - startMs,
      points: outPoints,
      criticalMask: outMask,
      rotmats: outRotmats,
      translation: outTranslation,
    };

    postMsg(
      { type: "result", result },
      [
        outPoints.buffer as ArrayBuffer,
        outMask.buffer as ArrayBuffer,
        outRotmats.buffer as ArrayBuffer,
        outTranslation.buffer as ArrayBuffer,
      ]
    );
  } finally {
    closeBitmap();
  }
}

async function drainFrameQueue(
  firstBitmap: ImageBitmap,
  firstFov: number,
  firstTs: number
): Promise<void> {
  processingFrame = true;
  try {
    let next: { bitmap: ImageBitmap; fov: number; ts: number } | null = {
      bitmap: firstBitmap,
      fov: firstFov,
      ts: firstTs,
    };
    while (next !== null) {
      await processFrame(next.bitmap, next.fov, next.ts);
      next = pendingFrame;
      pendingFrame = null;
    }
  } finally {
    processingFrame = false;
  }
}

async function handleMessage(msg: WorkerInboundMessage): Promise<void> {
  switch (msg.type) {
    case "init": {
      await initializePipeline(msg);
      break;
    }
    case "frame": {
      if (!isReady) {
        msg.bitmap.close();
        return;
      }
      if (processingFrame) {
        if (pendingFrame) {
          pendingFrame.bitmap.close();
        }
        pendingFrame = { bitmap: msg.bitmap, fov: msg.fov, ts: msg.ts };
        return;
      }
      await drainFrameQueue(msg.bitmap, msg.fov, msg.ts);
      break;
    }
    case "reset": {
      prevPoints = null;
      refiner?.reset();
      stabilizer?.reset();
      postMsg({ type: "reset_ack" });
      break;
    }
    case "config": {
      if (msg.fov !== undefined) {
        currentFov = Math.min(120, Math.max(20, msg.fov));
      }
      if (msg.refine !== undefined) {
        const nextRefine = Boolean(msg.refine);
        if (nextRefine && !refineEnabled) {
          refiner?.reset();
        }
        refineEnabled = nextRefine;
      }
      if (msg.filter && stabilizer) {
        stabilizer.configure(msg.filter);
        currentFilter = stabilizer.toConfig();
      }
      if (msg.backend !== undefined && msg.backend !== backendPreference) {
        backendPreference = msg.backend;
        if (isReady) {
          const oldSession = landmarkSession;
          const lm = await initLandmarkSession(backendPreference);
          landmarkSession = lm.session;
          activeBackend = lm.backend;
          activeModel = lm.model;
          prevPoints = null;
          if (oldSession) {
            try {
              await oldSession.release();
            } catch {
              // Ignore release errors.
            }
          }
        }
      }
      postMsg({
        type: "config_ack",
        fov: currentFov,
        refine: refineEnabled,
        backend: activeBackend,
        model: activeModel,
        filter: stabilizer ? stabilizer.toConfig() : currentFilter,
        criticalIndices: stabilizer ? [...stabilizer.criticalIndices] : [],
      });
      break;
    }
    case "clear_cache": {
      await clearModelCache();
      postMsg({ type: "cache_cleared" });
      break;
    }
  }
}

workerSelf.addEventListener("message", (event) => {
  handleMessage(event.data).catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    postMsg({
      type: "error",
      message,
      fatal: !isReady,
    });
  });
});
