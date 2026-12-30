# Design: Browser Client-Side Tracker

## Technical Approach

100% client-side Vite + TypeScript tracker on `main` running `onnxruntime-web` in a module Web Worker. `main.ts` stages webcam `ImageBitmap`s (`Pipeline capture ahead` into a 1-slot buffer) and renders 729-point landmarks, gold critical points (`#f59e0b`), 3D axes, and HUD metrics. The worker caches Hugging Face assets (`gnm-v4-lite-v1`), probes WebGPU (`landmarks_fp16.onnx`) with WASM fallback (`landmarks.onnx`), and executes YuNet, Landmarks, `params.onnx`, `Refiner`, and `LandmarkStabilizer`.

## Architecture Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Worker & conflation | Module Web Worker + 1-slot pending `ImageBitmap` (`superseded.close()` on replace, `bitmap.close()` after draw) | Zero-copy transfer, no UI jank, drops stale frames cleanly. |
| WebGPU lazy-loading | Probe `navigator.gpu` + warmup `landmarks_fp16.onnx` (17.1 MB); fetch `landmarks.onnx` (33.3 MB) only on fail/WASM | Skips 33 MB download on WebGPU; handles missing `shader-f16`/`uint8` kernels. |
| Hosting & COOP/COEP | No prod `coi-serviceworker`; `numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency \|\| 2) : 1`; Vite dev/preview `COOP: same-origin`, `COEP: credentialless` (never `require-corp`) | GitHub Pages lacks custom headers; `require-corp` blocks HF CDN; `credentialless` breaks Safari. |
| ORT WASM bundling | Built-in Vite plugin copies ORT `.wasm`/`.mjs` to `dist/ort/` | Avoids `vite-plugin-static-copy` and CDN drift. |
| `.npz` parsing | ZIP headers + `DecompressionStream("deflate-raw")` + `.npy` v1.0 (copy unaligned slices) | Zero deps; works in Workers and Node 24 Vitest. |
| Linear math | `Float64Array` `106×106` Gaussian elimination (partial pivoting) + 10-iter `3×3` Jacobi SVD `SO(3)` | Exact `refine.py` / `web/stabilizer.py` parity. |
| Accessible dark UI | `<meta name="color-scheme" content="dark">`, `:root { color-scheme: dark }`, `accent-color`, `:focus-visible`, `>=24px` targets, `<progress>` + `aria-live="polite"` | Prevents FOUC, ensures a11y, avoids download live-region spam (Modern Web Guidance). |

## Data Flow

```mermaid
sequenceDiagram
    participant UI as main.ts (Video + Canvas + HUD)
    participant W as tracker/worker.ts
    participant C as modelCache.ts
    participant O as ORT + Refiner + Stabilizer

    UI->>W: init { backend: 'auto' | 'webgpu' | 'wasm' }
    W->>C: fetch/cache face_detector, params, geometry.npz
    C-->>UI: progress { file, loaded, total }
    W->>C: probe WebGPU -> landmarks_fp16.onnx (else landmarks.onnx)
    W-->>UI: ready { backend, model }

    loop Camera active (1-slot conflation)
        UI->>W: frame { bitmap, fov, ts } [transfer]
        Note over W: Busy? superseded.close(), keep latest
        W->>O: draw OffscreenCanvas, bitmap.close()
        O->>O: YuNet -> 448x448 -> params -> Refiner -> One-Euro (gate fail -> points=null)
        W-->>UI: result { found, points, criticalMask, pose, latencyMs, backend }
        UI->>UI: draw canvas + update HUD
    end

    UI->>W: reset | config { fov, refine, filter }
```

## File Changes & Interfaces

- **Root & CI**: `package.json` (`onnxruntime-web`, `vite`, `typescript`, `vitest`), `tsconfig.json`, `vite.config.ts` (built-in ORT copy plugin to `dist/ort/`, `base: './'`, dev/preview `COOP: same-origin` + `COEP: credentialless`, never `require-corp`), `index.html`, `run_browser.bat`, `.github/workflows/pages.yml`.
- **Tracker (`src/tracker/`)**:
  - `types.ts`: Worker messages (`init`, `frame`, `reset`, `config`, `progress`, `ready`, `result`, `error`), `FilterConfig`, `TrackingResult`.
  - `modelCache.ts`: Local `/models/` override then HF CDN (`https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/main/`) via `ReadableStream` progress, persisted in Cache API `gnm-v4-lite-v1`; `clearModelCache()`.
  - `npzLoader.ts`: Parses ZIP local/central headers, inflates `compress_type === 8` asynchronously via `DecompressionStream("deflate-raw")`, parses `.npy` v1.0, and copies unaligned slices before `Int32Array`/`Float32Array` (`GeometryData`).
  - `yunet.ts`: `640×640` letterbox BGR `float32` `[1,3,640,640]`, stride `{8,16,32}` decode, `score >= 0.7`, IoU `0.3` NMS, expanded `find_face` box.
  - `landmarks.ts`: `448×448` affine crop (`uint8` RGB), 2-pass init, quality gate (`size >= 48`, `median(sigma) <= 0.018`, `inside >= 0.35`; on rejection resets `points = null`, returns `found: false`), `params.onnx` intrinsics.
  - `refiner.ts` & `stabilizer.ts`: `refine.py` + `web/stabilizer.py` parity (`ACTIVE` 100 modes, 2-pass IRLS, `106×106` solve, iris `aim()`, 8 `trust` masks, `OneEuroFilter`, `SO(3)` Jacobi).
  - `worker.ts`: Sets `ort.env.wasm.wasmPaths = new URL('./ort/', new URL(import.meta.env.BASE_URL, location.href)).href` and dynamic `numThreads`; 1-slot pending `ImageBitmap` (`superseded.close()` on replace, `bitmap.close()` after draw).
- **UI (`src/`)**: `styles.css`, `main.ts` — `<progress>`, `Clear Cache`, `Backend` (`auto`/`webgpu`/`wasm`), `Start/Stop Camera`, `Reset`, `Refine`, `Pipeline capture ahead` (1-frame `createImageBitmap` staging), `Mirror`, `Capture Resolution` (`1280x720` default), `FoV`, One-Euro sliders + 8 critical-point checkboxes (`#f59e0b`), batched `<canvas>`, HUD (`Status`, `Face`, `FPS`, `Latency`, `Backend`), and `getUserMedia` rejection recovery (visible `aria-live="polite"` error banner + reset camera controls to stopped state).
- **Docs**: `README.md` (browser quickstart, `main` vs `python-backend` guide, GitHub Pages `https://iamluismonster.github.io/gnm-lite/`), `docs/webcam-web-architecture.md`.

## Testing Strategy

- **Parity & Unit (`tests/`)**: `tests/fixtures/golden_example.json`; `npx vitest run`:
  - `npzLoader.test.ts`: All 8 `.npy` shapes/dtypes from `geometry.npz` + unaligned `.npy` offset slice copy.
  - `yunet.test.ts`: Stride decode, NMS, `640×640` box parity.
  - `refiner.test.ts`: `golden_example.json` parity (`< 1e-4`), `2.75` temporal damping, `min(verts[:, 2]) < 0.03` / `after > 0.055 * max(ptp)` null rejection.
  - `stabilizer.test.ts`: 8 `trust` counts (729 total), non-critical bit-for-bit passthrough, `dt` `[1e-4, 1.0]` clamping, `OneEuroFilter` monotonicity, `SO(3)` (`RᵀR = I`, `det = +1`).
- **Build & Smoke**: `npx tsc --noEmit`, `npm run build` (`dist/ort/`), `vite preview` webcam smoke test.

## Migration / Rollout

Deploy `dist/` via `.github/workflows/pages.yml` on `main`; keep `python-backend` intact and linked in `README.md`. Rollback: `git revert` on `main` and disable GitHub Pages.
