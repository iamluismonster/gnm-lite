# Browser Webcam Tracker Architecture (`gnm-lite` on `main`)

This document describes the 100% client-side Vite + TypeScript + `onnxruntime-web` architecture implemented on `main` (deployable to static hosting such as GitHub Pages with zero backend and zero Git LFS). For the Python FastAPI + WebSocket server, see the [`python-backend`](https://github.com/iamluismonster/gnm-lite/tree/python-backend) branch.

---

## System Overview

```mermaid
sequenceDiagram
    participant UI as src/main.ts (Video + Canvas + HUD)
    participant W as src/tracker/worker.ts
    participant C as src/tracker/modelCache.ts
    participant ORT as ONNX + Refiner + Stabilizer

    UI->>W: init { backend, ortBaseUrl, modelsBaseUrl, fov, refine, filter }
    W->>C: fetch/cache face_detector.onnx, params.onnx, geometry.npz
    C-->>UI: progress { file, loaded, total, stage }
    W->>C: probe navigator.gpu -> landmarks_fp16.onnx (else landmarks.onnx)
    W-->>UI: ready { backend, model, regions, criticalIndices }

    loop Camera active (1-slot ImageBitmap conflation)
        UI->>W: frame { bitmap, fov, ts } [transferable]
        Note over W: Busy? superseded.close(), keep latest
        W->>ORT: OffscreenCanvas draw -> bitmap.close()
        ORT->>ORT: YuNet 640x640 -> 448x448 crop -> params -> Refiner -> One-Euro
        W-->>UI: result { found, points, criticalMask, rotmats, translation, latencyMs } [transfer]
        UI->>UI: batched Canvas draw + 3D axes + HUD
    end
```

---

## Root Project Layout

- `index.html`, `src/styles.css`, `src/main.ts` — Accessible dark-mode UI (`color-scheme: dark`, `accent-color`, `:focus-visible`, `>=24px` interactive targets, native `<progress>`, `aria-live="polite"` status banner, batched `<canvas>` landmark + `#f59e0b` critical-point overlay, 3D head-pose axes, and HUD).
- `src/tracker/types.ts` — Typed worker protocol (`init`, `frame`, `reset`, `config`, `clear_cache`, `progress`, `ready`, `result`, `config_ack`, `reset_ack`, `cache_cleared`, `error`).
- `src/tracker/modelCache.ts` — Local `/models/` override probe (guarding against SPA HTML fallback) followed by Hugging Face CDN streaming fetch (`https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/main/`) persisted in Cache API `gnm-v4-lite-v1`.
- `src/tracker/npzLoader.ts` — Zero-dependency ZIP directory + `DecompressionStream("deflate-raw")` + `.npy` v1.0 parser with 4-byte aligned buffer copy into `GeometryData`.
- `src/tracker/yunet.ts` — `640x640` letterbox BGR NCHW `[1, 3, 640, 640]` `float32` (`0..255`), stride `{8, 16, 32}` decode, `score >= 0.7`, IoU `0.3` greedy NMS, and `bh * 0.12` top expansion.
- `src/tracker/landmarks.ts` — `448x448` `uint8` NHWC RGB affine crop (with 2-step pre-downscale when `scale < 0.5`), 2-pass initial acquisition, quality gate (`size >= 48`, `median(sigma) <= 0.018`, `insideRatio >= 0.35`), and pinhole `cameraMatrix`.
- `src/tracker/refiner.ts` — Full TypeScript port of `refine.py` (`ACTIVE_MODES` 100, `updateIdentity`, `skin`, 2-pass `106x106` `Float64Array` IRLS normal-equation solver, Rodrigues `3x3`, iris `aim()`).
- `src/tracker/stabilizer.ts` — `OneEuroFilter` + `LandmarkStabilizer` over the 8 `trust` anatomical masks (`34+16+26+46+86+66+30+425 = 729`), `dt` clamped to `[1e-4, 1.0]`, and 15-sweep `3x3` Jacobi SVD `SO(3)` projection.
- `src/tracker/worker.ts` — Dedicated module Web Worker managing ORT sessions, WebGPU warmup fallback, and 1-slot `ImageBitmap` conflation.
- `vite.config.ts` — Bundles `node_modules/onnxruntime-web/dist/ort-wasm-*.{wasm,mjs}` into `dist/ort/` via a built-in Vite plugin and serves `/ort/*` in dev/preview.

---

## Asset Loading, WebGPU & Fallback Strategy

| Asset | Size | Execution Provider | Acquisition Rule |
|---|---|---|---|
| `face_detector.onnx` | 232,589 B | `wasm` | Fetched/cached on init |
| `params.onnx` | 1,867,024 B | `wasm` | Fetched/cached on init (small, avoids GPU/CPU readback) |
| `geometry.npz` | 2,477,974 B | JS (`DecompressionStream`) | Fetched/cached on init |
| `landmarks_fp16.onnx` | 17,140,706 B | `webgpu` (primary) | Fetched when `backend !== "wasm"` and `navigator.gpu` adapter exists |
| `landmarks.onnx` | 33,320,555 B | `wasm` (fallback) | **Lazy-fetched only** if `backend === "wasm"`, WebGPU is unavailable, or warmup `run()` fails |

### Why No Production `coi-serviceworker`

1. GitHub Pages does not allow custom `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` HTTP headers.
2. Hugging Face CDN serves `Access-Control-Allow-Origin: *` **without** `Cross-Origin-Resource-Policy: cross-origin`. Sending `COEP: require-corp` would block HF model downloads; `COEP: credentialless` is unsupported in Safari.
3. Consequently, production runs WebGPU (`landmarks_fp16.onnx`) without needing `SharedArrayBuffer`, and gracefully falls back to single-threaded WASM (`numThreads = 1`) when `self.crossOriginIsolated` is `false`.
4. Local `vite dev` and `vite preview` set `COOP: same-origin` + `COEP: credentialless`, enabling multi-threaded WASM (`Math.min(4, hardwareConcurrency)`) locally without blocking HF CDN.
5. `src/main.ts` computes `ortBaseUrl = new URL(\`\${import.meta.env.BASE_URL}ort/\`, document.baseURI).href` on the main thread and passes it into the worker `init` message so bundled `dist/assets/worker-*.js` always resolves `dist/ort/` accurately under both `./` and `/gnm-lite/`.
