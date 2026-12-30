import type { DownloadProgress } from "./types";

export const HF_BASE_URL =
  "https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/main/";
export const MODEL_CACHE_NAME = "gnm-v4-lite-v1";

export const KNOWN_ASSET_SIZES: Record<string, number> = {
  "face_detector.onnx": 232_589,
  "landmarks_fp16.onnx": 17_140_706,
  "landmarks.onnx": 33_320_555,
  "params.onnx": 1_867_024,
  "geometry.npz": 2_477_974,
};

export type ProgressCallback = (progress: DownloadProgress) => void;

function looksLikeHtmlFallback(
  contentType: string | null,
  firstBytes: Uint8Array
): boolean {
  if (contentType && contentType.toLowerCase().includes("text/html")) {
    return true;
  }
  if (firstBytes.length === 0) {
    return false;
  }
  // Ignore leading whitespace, then check for '<' (HTML/XML SPA fallback).
  let idx = 0;
  while (idx < firstBytes.length && firstBytes[idx] <= 0x20) {
    idx += 1;
  }
  return idx < firstBytes.length && firstBytes[idx] === 0x3c;
}

async function readStreamWithProgress(
  response: Response,
  fileName: string,
  stage: "downloading" | "cached",
  onProgress?: ProgressCallback
): Promise<Uint8Array> {
  const headerLen = response.headers.get("Content-Length");
  const parsedLen = headerLen ? Number(headerLen) : NaN;
  const total =
    Number.isFinite(parsedLen) && parsedLen > 0
      ? parsedLen
      : (KNOWN_ASSET_SIZES[fileName] ?? null);

  if (!response.body) {
    const buf = new Uint8Array(await response.arrayBuffer());
    onProgress?.({
      file: fileName,
      loaded: buf.byteLength,
      total: buf.byteLength,
      stage,
    });
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let lastEmitAt = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    if (value && value.byteLength > 0) {
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastEmitAt >= 60 || (total !== null && loaded >= total)) {
        lastEmitAt = now;
        onProgress?.({
          file: fileName,
          loaded,
          total,
          stage,
        });
      }
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  onProgress?.({
    file: fileName,
    loaded: merged.byteLength,
    total: total ?? merged.byteLength,
    stage,
  });

  return merged;
}

async function tryFetchLocalOverride(
  fileName: string,
  modelsBaseUrl: string | undefined,
  onProgress?: ProgressCallback
): Promise<Uint8Array | null> {
  if (!modelsBaseUrl) {
    return null;
  }
  const localUrl = new URL(fileName, modelsBaseUrl).href;
  try {
    const res = await fetch(localUrl, { cache: "no-store" });
    if (!res.ok) {
      return null;
    }
    const contentType = res.headers.get("Content-Type");
    if (contentType && contentType.toLowerCase().includes("text/html")) {
      await res.body?.cancel();
      return null;
    }
    const bytes = await readStreamWithProgress(res, fileName, "cached", onProgress);
    if (bytes.byteLength === 0 || looksLikeHtmlFallback(contentType, bytes.subarray(0, 32))) {
      return null;
    }
    return bytes;
  } catch {
    return null;
  }
}

export async function fetchModelAsset(
  fileName: string,
  options: {
    modelsBaseUrl?: string;
    onProgress?: ProgressCallback;
  } = {}
): Promise<Uint8Array> {
  const localBytes = await tryFetchLocalOverride(
    fileName,
    options.modelsBaseUrl,
    options.onProgress
  );
  if (localBytes !== null) {
    return localBytes;
  }

  const remoteUrl = new URL(fileName, HF_BASE_URL).href;
  const cache =
    typeof caches !== "undefined" ? await caches.open(MODEL_CACHE_NAME) : null;

  if (cache) {
    const cached = await cache.match(remoteUrl);
    if (cached) {
      const bytes = new Uint8Array(await cached.arrayBuffer());
      options.onProgress?.({
        file: fileName,
        loaded: bytes.byteLength,
        total: bytes.byteLength,
        stage: "cached",
      });
      return bytes;
    }
  }

  const response = await fetch(remoteUrl, { mode: "cors", credentials: "omit" });
  if (!response.ok) {
    throw new Error(
      `Failed to download ${fileName} from Hugging Face (${response.status} ${response.statusText})`
    );
  }

  const bytes = await readStreamWithProgress(
    response,
    fileName,
    "downloading",
    options.onProgress
  );

  if (cache) {
    try {
      const cacheCopy = new Uint8Array(bytes.byteLength);
      cacheCopy.set(bytes);
      const cacheResponse = new Response(cacheCopy, {
        status: 200,
        headers: {
          "Content-Type":
            response.headers.get("Content-Type") || "application/octet-stream",
          "Content-Length": String(bytes.byteLength),
        },
      });
      await cache.put(remoteUrl, cacheResponse);
    } catch {
      // Ignore quota or private-browsing Cache API write failures; return bytes anyway.
    }
  }

  return bytes;
}

export async function clearModelCache(): Promise<boolean> {
  if (typeof caches === "undefined") {
    return false;
  }
  return caches.delete(MODEL_CACHE_NAME);
}
