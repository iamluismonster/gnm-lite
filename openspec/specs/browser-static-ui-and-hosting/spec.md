# browser-static-ui-and-hosting Specification

## Purpose

Deliver an accessible dark-mode browser UI, self-contained Vite + GitHub Pages static build and hosting workflow without committed binaries or Git LFS, and updated branch architecture documentation.

## Requirements

### Requirement: Accessible Dark-Mode Browser UI and Controls

`index.html`, `src/styles.css`, and `src/main.ts` MUST provide accessible dark-mode controls for model cache management, backend selection, webcam lifecycle, tracker configuration, One-Euro stabilization, batched canvas rendering, and telemetry.

#### Scenario: Core controls, filter masks, and canvas overlay operate

- GIVEN the app loads in a modern desktop or mobile browser
- WHEN models initialize and the user starts tracking
- THEN the UI MUST display streaming download progress, Clear Cache, Backend selector (`Auto` / `WebGPU` / `WASM`), Start/Stop Camera, Reset Tracker, Refine and Mirror toggles, Resolution selector (`1280x720` default), and FoV control
- AND it MUST provide One-Euro filter sliders (`min_cutoff`, `beta`, `d_cutoff`, `stabilize_pose`) and 8 critical-point checkboxes highlighting enabled landmarks in gold `#f59e0b` on a batched `<canvas>` overlay alongside 3D head-pose axes and a live Telemetry HUD.

#### Scenario: Camera permission or device failure recovers cleanly

- GIVEN `navigator.mediaDevices.getUserMedia` rejects or no camera is available
- WHEN the user clicks Start Camera
- THEN the UI MUST display a visible accessible error banner and reset camera controls to the stopped state without crashing.

### Requirement: Self-Contained Vite Build and GitHub Pages Hosting

`vite.config.ts`, `.github/workflows/pages.yml`, and `run_browser.bat` MUST produce a self-contained static bundle deployable to GitHub Pages with zero Git LFS and zero committed model binaries.

#### Scenario: Bundled ORT WASM assets and GitHub Pages base resolution

- GIVEN `npm run build` executes via `vite.config.ts` (relative/env `base`)
- WHEN inspecting `dist/` and `.github/workflows/pages.yml`
- THEN `onnxruntime-web` WASM/MJS artifacts MUST be bundled under `dist/ort/` for subpath resolution, `.github/workflows/pages.yml` MUST build and deploy `dist/` to Pages, and no `.onnx` or `.npz` binaries SHALL be committed or tracked by Git LFS.

#### Scenario: Local dev headers avoid blocking Hugging Face CDN

- GIVEN local Vite dev/preview via `npm run dev` or `run_browser.bat`
- WHEN serving the app locally
- THEN local dev headers MAY set `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`, and MUST NOT send `COEP: require-corp` in dev or production (which blocks Hugging Face CDN fetches lacking `CORP`).

### Requirement: Branch and Architecture Documentation

`README.md` and `docs/webcam-web-architecture.md` MUST document the 100% browser `main` architecture, link the `python-backend` branch, and reflect the root Vite + TypeScript structure.

#### Scenario: Documentation reflects main browser app and python-backend link

- GIVEN a developer reads `README.md` and `docs/webcam-web-architecture.md` on `main`
- WHEN inspecting setup, worker/EP behavior, and hosting constraints
- THEN `README.md` MUST document the browser-only quickstart and link the `python-backend` branch, and `docs/webcam-web-architecture.md` MUST document the root Vite + TypeScript worker pipeline, Cache API, and WebGPU/WASM fallback architecture.
