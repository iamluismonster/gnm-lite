import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearModelCache,
  fetchModelAsset,
  HF_BASE_URL,
  MODEL_CACHE_NAME,
} from "../src/tracker/modelCache";
import type { DownloadProgress } from "../src/tracker/types";

class MockCache {
  private readonly store = new Map<string, Response>();

  async match(request: RequestInfo | URL): Promise<Response | undefined> {
    const key = typeof request === "string" ? request : request.toString();
    const hit = this.store.get(key);
    return hit ? hit.clone() : undefined;
  }

  async put(request: RequestInfo | URL, response: Response): Promise<void> {
    const key = typeof request === "string" ? request : request.toString();
    this.store.set(key, response.clone());
  }

  has(url: string): boolean {
    return this.store.has(url);
  }
}

class MockCacheStorage {
  readonly cachesMap = new Map<string, MockCache>();

  async open(cacheName: string): Promise<Cache> {
    let cache = this.cachesMap.get(cacheName);
    if (!cache) {
      cache = new MockCache();
      this.cachesMap.set(cacheName, cache);
    }
    return cache as unknown as Cache;
  }

  async delete(cacheName: string): Promise<boolean> {
    return this.cachesMap.delete(cacheName);
  }
}

function makeStreamingResponse(
  chunks: Uint8Array[],
  headers: Record<string, string>
): Response {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(chunk);
      }
      controller.close();
    },
  });
  return new Response(stream, { status: 200, headers });
}

describe("modelCache", () => {
  let cacheStorage: MockCacheStorage;

  beforeEach(() => {
    cacheStorage = new MockCacheStorage();
    vi.stubGlobal("caches", cacheStorage);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("streams chunks with Content-Length progress on cache miss and persists in gnm-v4-lite-v1", async () => {
    const chunk1 = new Uint8Array([1, 2, 3, 4]);
    const chunk2 = new Uint8Array([5, 6, 7, 8, 9]);
    const totalBytes = chunk1.length + chunk2.length;

    const fetchMock = vi.fn(async () =>
      makeStreamingResponse([chunk1, chunk2], {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(totalBytes),
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    const events: DownloadProgress[] = [];
    const data = await fetchModelAsset("face_detector.onnx", {
      onProgress: (p) => events.push({ ...p }),
    });

    expect(Array.from(data)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(
      `${HF_BASE_URL}face_detector.onnx`,
      expect.objectContaining({ mode: "cors", credentials: "omit" })
    );

    expect(events.length).toBeGreaterThanOrEqual(1);
    expect(events.some((e) => e.stage === "downloading" && e.total === totalBytes)).toBe(true);
    const lastEvent = events[events.length - 1];
    expect(lastEvent.loaded).toBe(totalBytes);
    expect(lastEvent.total).toBe(totalBytes);

    const internalCache = cacheStorage.cachesMap.get(MODEL_CACHE_NAME);
    expect(internalCache?.has(`${HF_BASE_URL}face_detector.onnx`)).toBe(true);
  });

  it("skips network fetch on cache hit and clears gnm-v4-lite-v1 via clearModelCache()", async () => {
    const cachedBytes = new Uint8Array([11, 22, 33, 44]);
    const fetchMock = vi.fn(async () =>
      makeStreamingResponse([cachedBytes], {
        "Content-Type": "application/octet-stream",
        "Content-Length": String(cachedBytes.length),
      })
    );
    vi.stubGlobal("fetch", fetchMock);

    // First fetch populates cache
    await fetchModelAsset("params.onnx");
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Second fetch hits Cache API and skips network
    const hitEvents: DownloadProgress[] = [];
    const fromCache = await fetchModelAsset("params.onnx", {
      onProgress: (p) => hitEvents.push({ ...p }),
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(Array.from(fromCache)).toEqual([11, 22, 33, 44]);
    expect(hitEvents).toEqual([
      {
        file: "params.onnx",
        loaded: 4,
        total: 4,
        stage: "cached",
      },
    ]);

    // clearModelCache deletes gnm-v4-lite-v1
    const deleted = await clearModelCache();
    expect(deleted).toBe(true);
    expect(cacheStorage.cachesMap.has(MODEL_CACHE_NAME)).toBe(false);

    // Subsequent fetch hits network again
    await fetchModelAsset("params.onnx");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("uses /models/ override when present and ignores SPA HTML fallback responses", async () => {
    const localModel = new Uint8Array([0x50, 0x4b, 0x03, 0x04]); // ZIP magic
    const remoteModel = new Uint8Array([0x08, 0x09, 0x0a]);

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "http://localhost:5173/models/geometry.npz") {
        return new Response(localModel, {
          status: 200,
          headers: { "Content-Type": "application/octet-stream" },
        });
      }
      if (url === "http://localhost:5173/models/params.onnx") {
        // Simulate Vite SPA HTML fallback returning 200 text/html
        return new Response("<!doctype html><html></html>", {
          status: 200,
          headers: { "Content-Type": "text/html; charset=utf-8" },
        });
      }
      if (url === `${HF_BASE_URL}params.onnx`) {
        return makeStreamingResponse([remoteModel], {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(remoteModel.length),
        });
      }
      return new Response("Not Found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    // Local override wins over HF CDN
    const localData = await fetchModelAsset("geometry.npz", {
      modelsBaseUrl: "http://localhost:5173/models/",
    });
    expect(Array.from(localData)).toEqual(Array.from(localModel));
    expect(fetchMock).not.toHaveBeenCalledWith(
      `${HF_BASE_URL}geometry.npz`,
      expect.anything()
    );

    // HTML SPA fallback is rejected and falls through to HF CDN
    const remoteData = await fetchModelAsset("params.onnx", {
      modelsBaseUrl: "http://localhost:5173/models/",
    });
    expect(Array.from(remoteData)).toEqual(Array.from(remoteModel));
    expect(fetchMock).toHaveBeenCalledWith(
      `${HF_BASE_URL}params.onnx`,
      expect.anything()
    );
  });
});
