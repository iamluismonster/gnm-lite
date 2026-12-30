# GNM v4 Lite — Browser Webcam Tracker (`main`)

100% client-side, zero-backend **729-point facial landmark**, **3D head/eye pose**, and **GNM Head v4** tracking running directly in your browser using **ONNX Runtime Web** (`WebGPU` FP16 with automatic `WASM` FP32 fallback), a TypeScript port of **`Refiner`**, and a configurable **One-Euro adaptive low-pass stabilizer**.

- **Live GitHub Pages Demo**: <https://iamluismonster.github.io/gnm-lite/>
- **Python Backend Branch**: Looking for the local FastAPI + CUDA / DirectML server? See the [`python-backend`](https://github.com/iamluismonster/gnm-lite/tree/python-backend) branch.

## Features

- **100% Client-Side & Zero Git LFS**: Camera frames never leave your browser. All 5 upstream assets from [`sayakaaiart/gnm-v4-lite`](https://huggingface.co/sayakaaiart/gnm-v4-lite) (`face_detector.onnx`, `landmarks_fp16.onnx`, `params.onnx`, `geometry.npz`, and lazy `landmarks.onnx` only when WASM is needed) are streamed directly from Hugging Face CDN with byte-level progress and persisted in the browser **Cache API** (`gnm-v4-lite-v1`).
- **Dedicated Web Worker + 1-Slot Frame Conflation**: Inference (`face_detector` -> `448x448` affine crop -> `landmarks` -> `params` -> `Refiner` -> `LandmarkStabilizer`) executes off the UI thread using transferable `ImageBitmap`s with immediate `.close()` cleanup.
- **WebGPU Primary + WASM Fallback**: Probes `navigator.gpu` and warms up `landmarks_fp16.onnx` (`17.1 MB`) on `webgpu`, falling back seamlessly to `landmarks.onnx` (`33.3 MB`) on `wasm` when WebGPU or FP16/`uint8` kernels are unsupported.
- **Full `Refiner` + One-Euro Stabilizer Parity**: Ports `refine.py` (`ACTIVE` 100 modes, `updateIdentity`, `skin`, 2-pass `106x106` `Float64Array` IRLS, Rodrigues `3x3`, iris `aim()`) and `LandmarkStabilizer` over the 8 `geometry.npz` `trust` anatomical groups (`eyes`, `iris`, `lips_inner`, `lips_outer`, `eye_surround`, `mouth_inner`, `ears`, `face_base`) with `SO(3)` Jacobi projection and gold `#f59e0b` highlighting.
- **Local `/models/` Override**: Optionally place local `.onnx` / `geometry.npz` files under `public/models/` (gitignored) to bypass remote fetches during local development.

## Quick Start (Browser App)

**Prerequisites**: Node.js 20+ and npm.

### Windows One-Click Launcher

```bat
run_browser.bat
```

### Manual Setup (Any OS)

```powershell
npm install
npm run dev
```

Open **`http://127.0.0.1:5173/`** (or `http://localhost:5173/`), wait for model initialization to reach `100%`, and click **Start Camera**.

> **Secure Context Note**: Browsers restrict `navigator.mediaDevices.getUserMedia` to `https://`, `http://localhost`, and `http://127.0.0.1`. Plain LAN HTTP IP addresses are blocked by browsers.

## Build, Test & Deployment

```powershell
npx tsc --noEmit   # TypeScript strict typecheck
npm test           # Vitest unit & golden_example.json parity suite
npm run build      # Builds dist/ with bundled onnxruntime-web WASM/MJS in dist/ort/
npm run preview    # Local production preview with COOP/COEP credentialless headers
```

Pushes to `main` automatically run typechecks, Vitest tests, and `VITE_BASE_PATH="/gnm-lite/" npm run build`, deploying `dist/` to GitHub Pages via [.github/workflows/pages.yml](.github/workflows/pages.yml).

## Architecture Documentation

- [docs/webcam-web-architecture.md](docs/webcam-web-architecture.md) — Root Vite + TypeScript Web Worker pipeline, Cache API loader, WebGPU/WASM fallback, COOP/COEP analysis, and `Refiner` / `LandmarkStabilizer` parity details.
- [`python-backend` branch](https://github.com/iamluismonster/gnm-lite/tree/python-backend) — Local Python FastAPI + WebSocket server (`CUDAExecutionProvider` / `DmlExecutionProvider` / CPU).

## License & Attribution

- Browser app, Web Worker pipeline, `Refiner`, and `LandmarkStabilizer` TypeScript ports are licensed under **Apache-2.0** (see [LICENSE](LICENSE)).
- Core tracking models come from [`sayakaaiart/gnm-v4-lite`](https://huggingface.co/sayakaaiart/gnm-v4-lite) (Apache-2.0), built around Google's [GNM Head v4 / GLR v4 / GMR v4](https://huggingface.co/google/gnm-v4) and YuNet (`face_detector.onnx`). Model binaries are never committed to Git or Git LFS.
