# Tasks: Browser Client-Side Tracker

## Review Workload Forecast

| Field | Value |
|-------|-------|
| Estimated changed lines | ~2,500 |
| 400-line budget risk | High |
| Chained PRs recommended | Yes |
| Suggested split | Single PR (`size:exception`), or 3 chained PRs (Scaffolding, Math, UI/Tests) |
| Delivery strategy | exception-ok |
| Chain strategy | size-exception |

Decision needed before apply: No
Chained PRs recommended: Yes
Chain strategy: size-exception
400-line budget risk: High

### Suggested Work Units

| Unit | Goal | Likely PR | Notes |
|------|------|-----------|-------|
| 1 | Vite app, ONNX worker, Refiner/Stabilizer, UI, docs, tests | PR 1 (`size:exception`) | Verified by `tsc`, `vitest`, `npm run build` |

## Phase 1: Project Scaffolding & Hosting

- [x] 1.1 Create `package.json`, `tsconfig.json`, and `vite.config.ts` (`base: './'`, built-in ORT WASM copy plugin to `dist/ort/`, dev/preview `COOP: same-origin` / `COEP: credentialless`, never `require-corp`).
- [x] 1.2 Create `run_browser.bat` and `.github/workflows/pages.yml` deploying `dist/` to Pages.
- [x] 1.3 Run `npm install` (`onnxruntime-web`, `vite`, `typescript`, `vitest`).

## Phase 2: Browser ONNX & Math Modules

- [x] 2.1 Create `src/tracker/types.ts` with worker messages, `FilterConfig`, `GeometryData`, and `TrackingResult`.
- [x] 2.2 Create `src/tracker/modelCache.ts` (`/models/` override, HF streaming progress, Cache API `gnm-v4-lite-v1`, `clearModelCache()`, lazy `landmarks.onnx`).
- [x] 2.3 Create `src/tracker/npzLoader.ts` using `DecompressionStream("deflate-raw")` and `.npy` v1.0 parsing with aligned copies.
- [x] 2.4 Create `src/tracker/yunet.ts` (`640x640` BGR NCHW `[1,3,640,640]`, stride `{8,16,32}` decode, `score >= 0.7`, IoU `0.3` NMS, `bh * 0.12` expansion).
- [x] 2.5 Create `src/tracker/landmarks.ts` (`448x448` `uint8` RGB affine crop, 2-pass init, quality gate resetting `points = null`, `params.onnx` intrinsics).
- [x] 2.6 Create `src/tracker/refiner.ts` (`ACTIVE` 100 modes, `updateIdentity`, `skin`, 2-pass `106x106` `Float64Array` IRLS, Rodrigues `3x3`, iris `aim()`).
- [x] 2.7 Create `src/tracker/stabilizer.ts` (`OneEuroFilter`, `LandmarkStabilizer`, 8 `trust` masks = 729, `dt` `[1e-4, 1.0]` clamp, `SO(3)` Jacobi projection).
- [x] 2.8 Create `src/tracker/worker.ts` (`wasmPaths` `./ort/`, dynamic `numThreads`, 1-slot `ImageBitmap` conflation with `close()`, WebGPU warmup fallback).

## Phase 3: Accessible Browser UI & Docs

- [x] 3.1 Create `index.html` and `src/styles.css` (dark `color-scheme`, `accent-color`, `:focus-visible`, `>=24px` targets, `<progress>`, `aria-live="polite"`).
- [x] 3.2 Create `src/main.ts` (cache/backend/camera controls, `1280x720` default, `Pipeline capture ahead`, One-Euro sliders, 8 checkboxes, `#f59e0b` highlights, batched `<canvas>`, HUD, `getUserMedia` recovery).
- [x] 3.3 Update `README.md` (browser quickstart, `python-backend` link, Pages URL) and `docs/webcam-web-architecture.md`.

## Phase 4: Parity Tests & Build Verification

- [x] 4.1 Copy `golden_example.json` to `tests/fixtures/golden_example.json`.
- [x] 4.2 Write `tests/npzLoader.test.ts` (8 `.npy` shapes/dtypes + unaligned copy).
- [x] 4.3 Write `tests/yunet.test.ts` (stride decode, NMS, `640x640` box parity).
- [x] 4.4 Write `tests/refiner.test.ts` (`golden_example.json` `< 1e-4` parity, `2.75` damping, `min(verts[:,2]) < 0.03` & `0.055 * max(ptp)` rejection).
- [x] 4.5 Write `tests/stabilizer.test.ts` (8 `trust` counts=729, non-critical passthrough, `dt` clamp, `OneEuroFilter` monotonicity, `SO(3)` `R^T R = I` / `det = +1`).
- [x] 4.6 Run `npx tsc --noEmit`, `npx vitest run`, `npm run build`; verify `dist/ort/` and zero committed `.onnx`/`.npz` binaries or Git LFS.
