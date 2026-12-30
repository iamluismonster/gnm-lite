import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NUM_LANDMARKS } from "../src/tracker/landmarks";
import { REGION_SPECS } from "../src/tracker/stabilizer";
import type {
  GeometryData,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from "../src/tracker/types";

function makeTestGeometry(): GeometryData {
  const counts: Record<string, number> = {
    eyes: 34,
    iris: 16,
    lips_inner: 26,
    lips_outer: 46,
    eye_surround: 86,
    mouth_inner: 66,
    ears: 30,
    face_base: 425,
  };
  const trust = new Float32Array(NUM_LANDMARKS);
  let cursor = 0;
  for (const spec of REGION_SPECS) {
    for (let i = 0; i < counts[spec.id]; i += 1) {
      trust[cursor] = spec.trustValue;
      cursor += 1;
    }
  }
  return {
    landmark_indices: new Int32Array(NUM_LANDMARKS),
    trust,
    template: new Float32Array(NUM_LANDMARKS * 3),
    joints: new Float32Array(4 * 3),
    joint_basis: new Float32Array(253 * 12),
    weights: new Float32Array(NUM_LANDMARKS * 4),
    identity_basis: new Float32Array(253 * 2187),
    expression_basis: new Float32Array(383 * 2187),
  };
}

function makeYunetEmptyTensorMap(): Record<
  string,
  { location: string; data: Float32Array; dispose: () => void }
> {
  return {
    cls_8: { location: "cpu", data: new Float32Array(6400), dispose: vi.fn() },
    cls_16: { location: "cpu", data: new Float32Array(1600), dispose: vi.fn() },
    cls_32: { location: "cpu", data: new Float32Array(400), dispose: vi.fn() },
    obj_8: { location: "cpu", data: new Float32Array(6400), dispose: vi.fn() },
    obj_16: { location: "cpu", data: new Float32Array(1600), dispose: vi.fn() },
    obj_32: { location: "cpu", data: new Float32Array(400), dispose: vi.fn() },
    bbox_8: { location: "cpu", data: new Float32Array(6400 * 4), dispose: vi.fn() },
    bbox_16: { location: "cpu", data: new Float32Array(1600 * 4), dispose: vi.fn() },
    bbox_32: { location: "cpu", data: new Float32Array(400 * 4), dispose: vi.fn() },
  };
}

function makeYunetFaceTensorMap(): Record<
  string,
  { location: string; data: Float32Array; dispose: () => void }
> {
  const map = makeYunetEmptyTensorMap();
  const idx = 10 * 40 + 10;
  map.cls_16.data[idx] = 0.95;
  map.obj_16.data[idx] = 0.95;
  map.bbox_16.data[idx * 4 + 0] = 0.0;
  map.bbox_16.data[idx * 4 + 1] = 0.0;
  map.bbox_16.data[idx * 4 + 2] = Math.log(12); // bw = 192
  map.bbox_16.data[idx * 4 + 3] = Math.log(14); // bh = 224
  return map;
}

function makeLandmarkOutputMap(
  badVariance = false
): Record<string, { location: string; data: Float32Array; dispose: () => void }> {
  const px = new Float32Array(NUM_LANDMARKS * 2);
  for (let i = 0; i < NUM_LANDMARKS; i += 1) {
    px[i * 2] = 100 + (i % 27) * 9;
    px[i * 2 + 1] = 100 + Math.floor(i / 27) * 9;
  }
  const variances = new Float32Array(NUM_LANDMARKS).fill(badVariance ? 400.0 : 1.0);
  return {
    landmarks_pixel: { location: "cpu", data: px, dispose: vi.fn() },
    landmarks_variances: { location: "cpu", data: variances, dispose: vi.fn() },
  };
}

function makeParamsOutputMap(): Record<
  string,
  { location: string; data: Float32Array | Uint8Array; dispose: () => void }
> {
  const rotmats = new Float32Array(36);
  for (let j = 0; j < 4; j += 1) {
    rotmats[j * 9 + 0] = 1;
    rotmats[j * 9 + 4] = 1;
    rotmats[j * 9 + 8] = 1;
  }
  return {
    valid: { location: "cpu", data: new Uint8Array([1]), dispose: vi.fn() },
    "expression.coefficients": {
      location: "cpu",
      data: new Float32Array(383),
      dispose: vi.fn(),
    },
    "identity.coefficients": {
      location: "cpu",
      data: new Float32Array(253),
      dispose: vi.fn(),
    },
    "rotations.rotmats": {
      location: "cpu",
      data: rotmats,
      dispose: vi.fn(),
    },
    "translation.camera": {
      location: "cpu",
      data: new Float32Array([0, 0, 0.5]),
      dispose: vi.fn(),
    },
  };
}

function makeMockBitmap(width = 1280, height = 720): ImageBitmap & { close: ReturnType<typeof vi.fn> } {
  return {
    width,
    height,
    close: vi.fn(),
  } as unknown as ImageBitmap & { close: ReturnType<typeof vi.fn> };
}

class MockOffscreenCanvas {
  width: number;
  height: number;
  constructor(width: number, height: number) {
    this.width = width;
    this.height = height;
  }
  getContext(): OffscreenCanvasRenderingContext2D {
    return {
      fillStyle: "",
      imageSmoothingEnabled: true,
      imageSmoothingQuality: "high",
      setTransform: vi.fn(),
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      drawImage: vi.fn(),
      getImageData: vi.fn(
        (_x: number, _y: number, w: number, h: number) =>
          ({ data: new Uint8ClampedArray(w * h * 4) } as ImageData)
      ),
    } as unknown as OffscreenCanvasRenderingContext2D;
  }
}

async function waitForMessage(
  messages: WorkerOutboundMessage[],
  predicate: (msg: WorkerOutboundMessage) => boolean
): Promise<WorkerOutboundMessage> {
  const deadline = Date.now() + 3000;
  while (Date.now() < deadline) {
    const found = messages.find(predicate);
    if (found) return found;
    await new Promise((r) => setTimeout(r, 5));
  }
  throw new Error(`Timed out waiting for worker message; received: ${JSON.stringify(messages)}`);
}

describe("tracker worker", () => {
  let fetchedAssets: string[];
  let postedMessages: WorkerOutboundMessage[];
  let messageListener: ((ev: MessageEvent<WorkerInboundMessage>) => void) | null;
  let detectorHandler: (feeds: unknown) => Promise<Record<string, unknown>>;
  let landmarkWebGpuHandler: (feeds: unknown) => Promise<Record<string, unknown>>;
  let landmarkWasmHandler: (feeds: unknown) => Promise<Record<string, unknown>>;
  let paramsHandler: (feeds: unknown) => Promise<Record<string, unknown>>;
  let webGpuWarmupShouldThrow: boolean;
  let requestAdapterResult: unknown | null;

  beforeEach(() => {
    vi.resetModules();
    fetchedAssets = [];
    postedMessages = [];
    messageListener = null;
    webGpuWarmupShouldThrow = false;
    requestAdapterResult = {};

    detectorHandler = vi.fn(async () => makeYunetEmptyTensorMap());
    landmarkWebGpuHandler = vi.fn(async () => makeLandmarkOutputMap(false));
    landmarkWasmHandler = vi.fn(async () => makeLandmarkOutputMap(false));
    paramsHandler = vi.fn(async () => makeParamsOutputMap());

    vi.stubGlobal("OffscreenCanvas", MockOffscreenCanvas);
    vi.stubGlobal("postMessage", (msg: WorkerOutboundMessage) => {
      postedMessages.push(msg);
    });
    vi.stubGlobal(
      "addEventListener",
      (type: string, cb: (ev: MessageEvent<WorkerInboundMessage>) => void) => {
        if (type === "message") {
          messageListener = cb;
        }
      }
    );
    vi.stubGlobal("navigator", {
      hardwareConcurrency: 4,
      gpu: {
        requestAdapter: vi.fn(async () => requestAdapterResult),
      },
    });

    vi.doMock("../src/tracker/modelCache", () => ({
      fetchModelAsset: vi.fn(async (fileName: string) => {
        fetchedAssets.push(fileName);
        return new Uint8Array([1, 2, 3, 4]);
      }),
      clearModelCache: vi.fn(async () => true),
      KNOWN_ASSET_SIZES: {},
    }));

    vi.doMock("../src/tracker/npzLoader", () => ({
      loadGeometryFromNpz: vi.fn(async () => makeTestGeometry()),
    }));

    vi.doMock("onnxruntime-web", () => {
      class MockTensor {
        type: string;
        data: unknown;
        dims: number[];
        location = "cpu";
        dispose = vi.fn();
        constructor(type: string, data: unknown, dims: number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
      }
      return {
        env: { wasm: { wasmPaths: "", numThreads: 1, proxy: false } },
        Tensor: MockTensor,
        InferenceSession: {
          create: vi.fn(
            async (_bytes: Uint8Array, opts: { executionProviders: string[] }) => {
              const ep = opts.executionProviders[0];
              if (fetchedAssets.includes("landmarks_fp16.onnx") && ep === "webgpu") {
                return {
                  run: vi.fn(async (feeds: unknown) => {
                    if (webGpuWarmupShouldThrow) {
                      throw new Error("shader-f16 unsupported");
                    }
                    return landmarkWebGpuHandler(feeds);
                  }),
                  release: vi.fn(async () => {}),
                };
              }
              if (fetchedAssets.includes("landmarks.onnx") && ep === "wasm") {
                return {
                  run: vi.fn(async (feeds: unknown) => landmarkWasmHandler(feeds)),
                  release: vi.fn(async () => {}),
                };
              }
              // Distinguishing detector vs params by order (detector first, params second)
              const isDetector = !fetchedAssets.includes("landmarks_fp16.onnx") &&
                !fetchedAssets.includes("landmarks.onnx");
              if (isDetector) {
                // First create call in Promise.all order: detector, then params
                if ((createCalls += 1) === 1) {
                  return {
                    run: vi.fn(async (feeds: unknown) => detectorHandler(feeds)),
                    release: vi.fn(async () => {}),
                  };
                }
                return {
                  run: vi.fn(async (feeds: unknown) => paramsHandler(feeds)),
                  release: vi.fn(async () => {}),
                };
              }
              return {
                run: vi.fn(async () => ({})),
                release: vi.fn(async () => {}),
              };
            }
          ),
        },
      };
    });
  });

  let createCalls = 0;
  beforeEach(() => {
    createCalls = 0;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  function dispatchToWorker(msg: WorkerInboundMessage): void {
    messageListener!({ data: msg } as unknown as MessageEvent<WorkerInboundMessage>);
  }

  async function bootWorker(backend: "auto" | "webgpu" | "wasm" = "auto"): Promise<void> {
    await import("../src/tracker/worker");
    expect(messageListener).not.toBeNull();
    dispatchToWorker({
      type: "init",
      backend,
      ortBaseUrl: "http://127.0.0.1:5173/ort/",
      modelsBaseUrl: "http://127.0.0.1:5173/models/",
      fov: 60,
      refine: false,
      filter: {
        enabled: true,
        min_cutoff: 1.5,
        beta: 0.02,
        d_cutoff: 1.0,
        stabilize_pose: true,
        regions: ["eyes", "iris", "lips_inner", "lips_outer"],
      },
    });
    await waitForMessage(postedMessages, (m) => m.type === "ready");
  }

  it("uses WebGPU landmarks_fp16.onnx without fetching landmarks.onnx when warmup succeeds", async () => {
    await bootWorker("auto");
    const readyMsg = postedMessages.find((m) => m.type === "ready");
    expect(readyMsg).toMatchObject({
      type: "ready",
      backend: "webgpu",
      model: "landmarks_fp16.onnx",
    });
    expect(fetchedAssets).toContain("landmarks_fp16.onnx");
    expect(fetchedAssets).not.toContain("landmarks.onnx");
  });

  it("catches WebGPU warmup failure in auto mode, lazy-fetches landmarks.onnx, and reports wasm", async () => {
    webGpuWarmupShouldThrow = true;
    await bootWorker("auto");

    const readyMsg = postedMessages.find((m) => m.type === "ready");
    expect(readyMsg).toMatchObject({
      type: "ready",
      backend: "wasm",
      model: "landmarks.onnx",
    });
    expect(fetchedAssets).toContain("landmarks_fp16.onnx");
    expect(fetchedAssets).toContain("landmarks.onnx");
  });

  it("short-circuits when face detector finds no face (score < 0.7) without calling landmarks or params", async () => {
    requestAdapterResult = null; // use deterministic wasm path
    await bootWorker("auto");

    const bitmap = makeMockBitmap();
    dispatchToWorker({ type: "frame", bitmap, fov: 60, ts: 10 });

    const resMsg = await waitForMessage(postedMessages, (m) => m.type === "result");
    expect(resMsg.type === "result" && resMsg.result.found).toBe(false);
    expect(bitmap.close).toHaveBeenCalledTimes(1);
    expect(landmarkWasmHandler).not.toHaveBeenCalled();
    expect(paramsHandler).not.toHaveBeenCalled();
  });

  it("runs 2-pass initial acquisition and resets prevPoints on quality gate rejection", async () => {
    requestAdapterResult = null;
    detectorHandler = vi.fn(async () => makeYunetFaceTensorMap());
    let landmarkCall = 0;
    landmarkWasmHandler = vi.fn(async () => {
      landmarkCall += 1;
      // Call 1 & 2 (Frame 1 pass 1 + pass 2): good variance
      // Call 3 (Frame 2): bad variance (> 0.018 median sigma) -> quality gate fail!
      // Call 4 & 5 (Frame 3): re-acquires via detector + 2 passes
      return makeLandmarkOutputMap(landmarkCall === 3);
    });

    await bootWorker("auto");

    // Frame 1: prevPoints is null -> detector (1) + 2 landmark passes (calls 1, 2) + params (1)
    const bmp1 = makeMockBitmap();
    dispatchToWorker({ type: "frame", bitmap: bmp1, fov: 60, ts: 10 });
    await waitForMessage(postedMessages, (m) => m.type === "result");
    expect(detectorHandler).toHaveBeenCalledTimes(1);
    expect(landmarkWasmHandler).toHaveBeenCalledTimes(2);
    expect(paramsHandler).toHaveBeenCalledTimes(1);
    expect(bmp1.close).toHaveBeenCalledTimes(1);

    // Frame 2: uses prevPoints (no detector call), fails quality gate -> resets prevPoints = null
    postedMessages.length = 0;
    const bmp2 = makeMockBitmap();
    dispatchToWorker({ type: "frame", bitmap: bmp2, fov: 60, ts: 43 });
    const res2 = await waitForMessage(postedMessages, (m) => m.type === "result");
    expect(res2.type === "result" && res2.result.found).toBe(false);
    expect(detectorHandler).toHaveBeenCalledTimes(1);
    expect(landmarkWasmHandler).toHaveBeenCalledTimes(3);
    expect(bmp2.close).toHaveBeenCalledTimes(1);

    // Frame 3: prevPoints was reset -> must re-run detector + 2 landmark passes
    postedMessages.length = 0;
    const bmp3 = makeMockBitmap();
    dispatchToWorker({ type: "frame", bitmap: bmp3, fov: 60, ts: 76 });
    const res3 = await waitForMessage(postedMessages, (m) => m.type === "result");
    expect(res3.type === "result" && res3.result.found).toBe(true);
    expect(detectorHandler).toHaveBeenCalledTimes(2);
    expect(landmarkWasmHandler).toHaveBeenCalledTimes(5);
    expect(bmp3.close).toHaveBeenCalledTimes(1);
  });

  it("conflates queued frames to latest-only and closes superseded and drawn ImageBitmaps", async () => {
    requestAdapterResult = null;
    let releaseFirstDetector!: () => void;
    let callNum = 0;
    detectorHandler = vi.fn(async () => {
      callNum += 1;
      if (callNum === 1) {
        await new Promise<void>((resolve) => {
          releaseFirstDetector = resolve;
        });
      }
      return makeYunetEmptyTensorMap();
    });

    await bootWorker("auto");

    const bmpA = makeMockBitmap();
    const bmpB = makeMockBitmap();
    const bmpC = makeMockBitmap();

    dispatchToWorker({ type: "frame", bitmap: bmpA, fov: 60, ts: 10 });
    // Wait a tick so frame A enters detectorHandler
    await new Promise((r) => setTimeout(r, 10));

    dispatchToWorker({ type: "frame", bitmap: bmpB, fov: 60, ts: 20 });
    dispatchToWorker({ type: "frame", bitmap: bmpC, fov: 60, ts: 30 });

    // Superseded frame B must be closed immediately when frame C arrives
    expect(bmpB.close).toHaveBeenCalledTimes(1);
    expect(bmpC.close).not.toHaveBeenCalled();

    // Release frame A -> worker drains pending frame C (skipping B)
    releaseFirstDetector();
    await new Promise<void>((resolve) => {
      const check = () => {
        const results = postedMessages.filter((m) => m.type === "result");
        if (results.length >= 2) {
          resolve();
        } else {
          setTimeout(check, 5);
        }
      };
      check();
    });

    const results = postedMessages.filter((m) => m.type === "result");
    expect(results.length).toBe(2);
    expect(bmpA.close).toHaveBeenCalledTimes(1);
    expect(bmpB.close).toHaveBeenCalledTimes(1);
    expect(bmpC.close).toHaveBeenCalledTimes(1);
  });
});
