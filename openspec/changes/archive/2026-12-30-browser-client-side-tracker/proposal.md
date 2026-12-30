# Proposal: Client-Side Browser Tracker

## Intent

Deliver the 100% client-side in-browser webcam tracker on `main` (zero backend, GitHub Pages deployable, zero Git LFS) with full parity to `sayakaaiart/gnm-v4-lite` (`Refiner` + One-Euro low-pass filter), linking `python-backend` in `README.md`.

## Scope

### In Scope
- Root Vite + TypeScript app (`package.json`, `tsconfig.json`, `vite.config.ts`, `index.html`, `src/`, `tests/`).
- Web Worker ONNX pipeline, HF CDN + Cache API loader, `geometry.npz` parser, TypeScript `Refiner`, and `OneEuroFilter` + `LandmarkStabilizer`.
- Dark-mode UI, `run_browser.bat`, `.github/workflows/pages.yml`, updated `README.md` & `docs/webcam-web-architecture.md`, and Vitest parity suite.

### Out of Scope
- Python/FastAPI backend (preserved on `python-backend`).
- Production `coi-serviceworker` COOP/COEP header injection.
- 3D avatar rigging or WebRTC streaming.

## Capabilities

### New Capabilities
- `browser-onnx-pipeline`: Browser ONNX Runtime Web inference pipeline (`face_detector.onnx` `[1, 3, 640, 640]` YuNet decode/NMS, Canvas `448x448` affine crop, `landmarks_fp16.onnx` WebGPU / `landmarks.onnx` WASM fallback, `params.onnx`, Web Worker scheduling, HF CDN + Cache API model loader).
- `browser-refiner-and-stabilizer`: `geometry.npz` browser decompression/`.npy` parser, full TypeScript `Refiner` port (`update_identity`, `skin`, 2-pass IRLS, `106x106` linear solve, iris `aim()`), and `OneEuroFilter` + `LandmarkStabilizer` over the 8 `trust` anatomical regions with `SO(3)` projection.
- `browser-static-ui-and-hosting`: Accessible dark-mode Vite + TS UI (download progress, WebGPU/WASM selector, camera/pipeline/resolution/quality/FoV controls, One-Euro filter sliders & gold critical-point highlighting, `<canvas>` overlay, HUD), `run_browser.bat`, GitHub Pages workflow (`.github/workflows/pages.yml`), updated `README.md` & `docs/webcam-web-architecture.md`, and Vitest parity suite.

### Modified Capabilities
None.

## Approach

Place Vite + TypeScript at repo root for GitHub Pages. Run ONNX Runtime Web, `.npz` parsing, `Refiner`, and `LandmarkStabilizer` in a module Web Worker with transferable `ImageBitmap` and 1-deep conflation. Probe WebGPU (`landmarks_fp16.onnx`) with warmup fallback to single-threaded WASM (`landmarks.onnx`) without COOP/COEP.

## Affected Areas

- `package.json`, `vite.config.ts`, `tsconfig.json`, `index.html`, `src/`: Root Vite + TS app, worker, ONNX, Refiner, Stabilizer, UI (New)
- `tests/`: Vitest unit & `golden_example.json` parity suite (New)
- `.github/workflows/pages.yml`, `run_browser.bat`: GitHub Pages workflow & Windows launcher (New)
- `README.md`, `docs/webcam-web-architecture.md`: Browser quickstart, `python-backend` link, architecture docs (Modified)

## Risks

- **WebGPU FP16/`uint8` unsupported** (Med): Adapter probe + warmup fallback to WASM `landmarks.onnx`.
- **Single-threaded WASM latency** (Med): Backend HUD, resolution selector, Refiner toggle.
- **`640x640` vs `320x320` box offset** (Low): 2-pass crop converges `<0.5 px` mean error.

## Rollback Plan

Revert `main` commits (`git revert`) and disable GitHub Pages; `python-backend` stays untouched.

## Dependencies

- `onnxruntime-web`, `vite`, `typescript`, `vitest`, `vite-plugin-static-copy`.
- Public CORS access to `huggingface.co/sayakaaiart/gnm-v4-lite`.

## Success Criteria

- [ ] `npm run build` and `npm test` pass with `golden_example.json` parity.
- [ ] Client-side tracking works on `localhost` and GitHub Pages with Cache API persistence.
- [ ] `README.md` links `python-backend` and `docs/webcam-web-architecture.md` reflects root architecture.
