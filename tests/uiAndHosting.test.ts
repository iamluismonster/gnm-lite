import fs from "node:fs";
import path from "node:path";
import { Window } from "happy-dom";
import { preview } from "vite";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { WorkerInboundMessage, WorkerOutboundMessage } from "../src/tracker/types";

describe("UI controls, getUserMedia recovery, and Vite preview headers", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.resetModules();
  });

  it("renders all required controls, defaults to 1280x720, and recovers cleanly on getUserMedia rejection", async () => {
    const html = fs.readFileSync(path.resolve(process.cwd(), "index.html"), "utf8");
    const win = new Window({ url: "http://127.0.0.1:5173/" });
    win.document.write(html);

    // Mock 2D canvas context on happy-dom canvas elements
    const mockCtx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      rect: vi.fn(),
      fill: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      arc: vi.fn(),
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
      lineCap: "butt",
    };
    const origGetElementById = win.document.getElementById.bind(win.document);
    vi.spyOn(win.document, "getElementById").mockImplementation((id: string) => {
      const el = origGetElementById(id);
      if (id === "overlay-canvas" && el) {
        (el as unknown as { getContext: unknown }).getContext = vi.fn(() => mockCtx);
      }
      return el;
    });

    const getUserMediaMock = vi.fn(async () => {
      throw new Error("Permission denied by user");
    });

    let workerInstance: {
      listeners: Array<(ev: MessageEvent<WorkerOutboundMessage>) => void>;
      posted: WorkerInboundMessage[];
      postMessage: ReturnType<typeof vi.fn>;
      addEventListener: ReturnType<typeof vi.fn>;
      terminate: ReturnType<typeof vi.fn>;
    } | null = null;

    class MockWorker {
      listeners: Array<(ev: MessageEvent<WorkerOutboundMessage>) => void> = [];
      posted: WorkerInboundMessage[] = [];
      postMessage = vi.fn((msg: WorkerInboundMessage) => {
        this.posted.push(msg);
      });
      addEventListener = vi.fn(
        (type: string, cb: (ev: MessageEvent<WorkerOutboundMessage>) => void) => {
          if (type === "message") {
            this.listeners.push(cb);
          }
        }
      );
      terminate = vi.fn();
      constructor() {
        workerInstance = this;
      }
    }

    vi.stubGlobal("window", win);
    vi.stubGlobal("document", win.document);
    vi.stubGlobal("self", { crossOriginIsolated: false });
    vi.stubGlobal("HTMLMediaElement", win.HTMLMediaElement);
    vi.stubGlobal("HTMLInputElement", win.HTMLInputElement);
    vi.stubGlobal("requestAnimationFrame", vi.fn(() => 1));
    vi.stubGlobal("cancelAnimationFrame", vi.fn());
    vi.stubGlobal("Worker", MockWorker);
    vi.stubGlobal("navigator", {
      mediaDevices: {
        getUserMedia: getUserMediaMock,
      },
    });

    await import("../src/main");

    const byId = <T>(id: string): T =>
      win.document.getElementById(id) as unknown as T;

    // Verify all required controls exist
    const resolutionSelect = byId<HTMLSelectElement>("resolution-select");
    const toggleCameraBtn = byId<HTMLButtonElement>("toggle-camera-btn");
    const resetBtn = byId<HTMLButtonElement>("reset-tracker-btn");
    const refineToggle = byId<HTMLInputElement>("refine-toggle");
    const pipelineToggle = byId<HTMLInputElement>("pipeline-toggle");
    const mirrorToggle = byId<HTMLInputElement>("mirror-toggle");
    const fovInput = byId<HTMLInputElement>("fov-input");
    const backendSelect = byId<HTMLSelectElement>("backend-select");
    const clearCacheBtn = byId<HTMLButtonElement>("clear-cache-btn");
    const progressEl = byId<HTMLProgressElement>("model-progress");
    const errorBanner = byId<HTMLDivElement>("error-banner");
    const regionCheckboxes = win.document.querySelectorAll('input[name="region"]');

    expect(resolutionSelect.value).toBe("1280x720");
    expect(refineToggle.checked).toBe(true);
    expect(pipelineToggle.checked).toBe(true);
    expect(mirrorToggle.checked).toBe(true);
    expect(fovInput.value).toBe("60");
    expect(backendSelect.value).toBe("auto");
    expect(clearCacheBtn).not.toBeNull();
    expect(progressEl.tagName.toLowerCase()).toBe("progress");
    expect(regionCheckboxes.length).toBe(8);
    expect(win.document.getElementById("filter-min-cutoff")).not.toBeNull();
    expect(win.document.getElementById("filter-beta")).not.toBeNull();
    expect(win.document.getElementById("filter-d-cutoff")).not.toBeNull();
    expect(win.document.getElementById("filter-pose")).not.toBeNull();
    expect(win.document.getElementById("hud-status")).not.toBeNull();
    expect(win.document.getElementById("hud-face")).not.toBeNull();
    expect(win.document.getElementById("hud-fps")).not.toBeNull();
    expect(win.document.getElementById("hud-latency")).not.toBeNull();
    expect(win.document.getElementById("hud-backend")).not.toBeNull();

    // Verify worker init received resolved ortBaseUrl & modelsBaseUrl
    expect(workerInstance).not.toBeNull();
    expect(workerInstance!.posted[0]).toMatchObject({
      type: "init",
      ortBaseUrl: "http://127.0.0.1:5173/ort/",
      modelsBaseUrl: "http://127.0.0.1:5173/models/",
    });

    // Simulate worker ready so Start Camera becomes enabled
    for (const cb of workerInstance!.listeners) {
      cb({
        data: {
          type: "ready",
          backend: "webgpu",
          model: "landmarks_fp16.onnx",
          regions: [],
          criticalIndices: [0, 1, 2],
        },
      } as unknown as MessageEvent<WorkerOutboundMessage>);
    }
    expect(toggleCameraBtn.disabled).toBe(false);

    // Click Start Camera -> getUserMedia rejects -> error banner shown & controls reset
    toggleCameraBtn.click();
    await new Promise((r) => setTimeout(r, 20));

    expect(getUserMediaMock).toHaveBeenCalledTimes(1);
    expect(errorBanner.hidden).toBe(false);
    expect(errorBanner.textContent).toContain("Permission denied by user");
    expect(toggleCameraBtn.textContent?.trim()).toBe("Start Camera");
    expect(toggleCameraBtn.getAttribute("aria-pressed")).toBe("false");
    expect(toggleCameraBtn.disabled).toBe(false);
    expect(resetBtn.disabled).toBe(true);
    expect(resolutionSelect.disabled).toBe(false);

    await win.close();
  });

  const distIndexPath = path.resolve(process.cwd(), "dist/index.html");
  const maybeDistIt = fs.existsSync(distIndexPath) ? it : it.skip;

  maybeDistIt("serves dist/ and /ort/* via vite preview with COOP same-origin and COEP credentialless (never require-corp)", async () => {
    const server = await preview({
      preview: {
        host: "127.0.0.1",
        port: 0,
      },
    });
    try {
      const baseUrl = server.resolvedUrls?.local[0];
      expect(baseUrl).toBeTruthy();

      const htmlRes = await fetch(baseUrl!);
      expect(htmlRes.status).toBe(200);
      expect(htmlRes.headers.get("cross-origin-opener-policy")).toBe("same-origin");
      expect(htmlRes.headers.get("cross-origin-embedder-policy")).toBe("credentialless");
      expect(htmlRes.headers.get("cross-origin-embedder-policy")).not.toBe("require-corp");

      const ortRes = await fetch(new URL("ort/ort-wasm-simd-threaded.mjs", baseUrl!).href);
      expect(ortRes.status).toBe(200);
      expect(ortRes.headers.get("content-type")).toContain("javascript");
    } finally {
      await server.httpServer.close();
    }
  });
});
