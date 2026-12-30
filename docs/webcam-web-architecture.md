# Webcam Web Interface Architecture (`gnm-lite`)

This document describes the implemented **Option 1 (Local FastAPI + WebSocket)** architecture for live webcam tracking over `sayakaaiart/gnm-v4-lite`, alongside the alternative **Option 2 (100% Client-Side ONNX Runtime Web)** architecture, runtime constraints, and engineering tradeoffs.

---

## Option 1: Local FastAPI + WebSocket Backend (Implemented)

Option 1 keeps all model execution in Python using the unmodified `predict.Estimator` and `refine.Refiner` implementations, streaming JPEG frames from the browser over a single WebSocket connection.

### Architecture Overview

```mermaid
sequenceDiagram
    participant UI as Browser (video + canvas)
    participant WS as FastAPI WS /ws/track
    participant Est as Estimator + Refiner (Thread)

    UI->>WS: Connect WebSocket
    WS->>Est: Init Estimator(refine=True), cache refiner
    loop While camera active and !inFlight
        UI->>UI: inFlight = true; encode JPEG (q=0.75)
        UI->>WS: Binary JPEG frame
        WS->>WS: Acquire per-connection asyncio.Lock
        WS->>Est: to_thread(imdecode + estimator(bgr, camera_matrix(w, h, fov)))
        alt Invalid image bytes
            WS-->>UI: {"type": "error", "message": "Invalid image frame"}
        else Decoded frame
            Est-->>WS: result dict or None
            WS-->>UI: {"type": "result", "found": bool, ...}
        end
        UI->>UI: inFlight = false; draw landmarks + 3D axes + HUD
    end
    UI->>WS: {"type": "reset"} or {"type": "config", "fov", "refine"}
    WS->>WS: Acquire Lock -> reset() or swap/reset cached_refiner
    WS-->>UI: {"type": "reset_ack"} or {"type": "config_ack", "fov", "refine"}
```

### Running Locally (Windows PowerShell / Terminal)

Use the automated configurator to download upstream `sayakaaiart/gnm-v4-lite` models/scripts and provision `.venv` (supports CUDA GPU, DirectML GPU, or CPU):

```powershell
.\configure.bat
```

Or run non-interactively (e.g., `.\configure.bat --cuda --no-launch`), then start the FastAPI server via [run_webcam.bat](../run_webcam.bat) or directly:

```powershell
.\run_webcam.bat
# or: .venv\Scripts\uvicorn.exe web.server:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` (or `http://localhost:8000`) in a modern browser.

### Minimal Shareable Distribution (`configure.bat`)

Because [.gitignore](../.gitignore) excludes `.venv/`, caches, `.atl/`, and the ~55 MB of upstream Hugging Face weights/scripts, the repository can be shared as a minimal Git repo or bundle:

- [README.md](../README.md), [LICENSE](../LICENSE), [.gitignore](../.gitignore), and [.gitattributes](../.gitattributes)
- [configure.bat](../configure.bat) and [run_webcam.bat](../run_webcam.bat)
- [requirements-web.txt](../requirements-web.txt) and [requirements-gpu.txt](../requirements-gpu.txt)
- `web/` (`server.py`, `fast_estimator.py`, `stabilizer.py`, `static/`)
- Optional: `docs/`, `tests/`, `openspec/`

On a fresh Windows machine (with Python 3.11+ or `uv`), running `configure.bat`:
1. Creates `.venv` (preferring `uv`, falling back to `py -3.11 -m venv` / `python -m venv`).
2. Installs `huggingface_hub` inside `.venv` and downloads `sayakaaiart/gnm-v4-lite` using `ignore_patterns` to protect repository-owned files (`README.md`, `.gitattributes`, `LICENSE`, `preview.jpg`, plus `landmarks_fp16.onnx` in `--cpu` mode).
3. Installs `requirements.txt`, `requirements-web.txt`, and the selected ONNX Runtime backend (`onnxruntime-gpu[cuda,cudnn]`, `onnxruntime-directml`, or `onnxruntime`).
4. Saves `GNM_DEVICE` and `GNM_PORT` to `webcam_config.bat`, verifies `FastEstimator`, and optionally launches `run_webcam.bat`.
5. Supports `configure.bat --check` to verify all dependencies, model sizes, and active GPU/CPU provider without modifying files.

### HTTP & WebSocket Endpoints

| Endpoint | Method / Protocol | Purpose |
|---|---|---|
| `/` | HTTP `GET` | Serves `web/static/index.html` (`text/html`). |
| `/static/*` | HTTP `GET` | Serves `web/static/styles.css` and `web/static/app.js`. |
| `/health` | HTTP `GET` | Liveness probe returning `{"status": "ok"}`. |
| `/ws/track` | WebSocket | Bidirectional tracking stream (binary JPEG frames + JSON control/result messages). |

### `WS /ws/track` Message Schemas

#### Client -> Server

1. **Binary JPEG frame**: Raw `image/jpeg` bytes encoded from the browser `<video>` onto an offscreen canvas (default `1280x720`, `quality = 0.92`, configurable in UI).
2. **Reset command** (JSON text):
   ```json
   { "type": "reset" }
   ```
3. **Config command** (JSON text, all fields optional):
   ```json
   {
     "type": "config",
     "fov": 60,
     "refine": true,
     "filter": {
       "enabled": true,
       "min_cutoff": 1.5,
       "beta": 0.02,
       "d_cutoff": 1.0,
       "stabilize_pose": true,
       "regions": ["eyes", "iris", "lips_inner", "lips_outer"]
     }
   }
   ```

#### Server -> Client (JSON text)

1. **Tracking result**:
   ```json
   {
     "type": "result",
     "found": true,
     "width": 1280,
     "height": 720,
     "fov": 60.0,
     "refine": true,
     "provider": "CUDAExecutionProvider",
     "model": "landmarks_fp16.onnx",
     "latency_ms": 6.4,
     "points": [[x0, y0], ...],
     "rotmats": [[[...], [...], [...]], ...],
     "translation": [tx, ty, tz]
   }
   ```
   - When `found` is `false`, `points`, `rotmats`, and `translation` are omitted.
   - When `found` is `true`, `points` has shape `[729][2]`, `rotmats` has shape `[4][3][3]` (neck, head, left eye, right eye), and `translation` has shape `[3]`.
2. **Reset acknowledgement**:
   ```json
   { "type": "reset_ack" }
   ```
3. **Config acknowledgement**:
   ```json
   {
     "type": "config_ack",
     "fov": 60.0,
     "refine": true,
     "provider": "CUDAExecutionProvider",
     "model": "landmarks_fp16.onnx",
     "filter": {
       "enabled": true,
       "min_cutoff": 1.5,
       "beta": 0.02,
       "d_cutoff": 1.0,
       "stabilize_pose": true,
       "regions": ["eyes", "iris", "lips_inner", "lips_outer"]
     },
     "critical_indices": [170, 171, ...]
   }
   ```
4. **Recoverable error** (socket stays open):
   ```json
   { "type": "error", "message": "Invalid image frame" }
   ```

### GPU Acceleration (`FastEstimator` + `landmarks_fp16.onnx`) & Quality Controls

- **`web/fast_estimator.py` (`FastEstimator`)**: Subclasses `predict.Estimator` without modifying `predict.py` or `refine.py`. When `GNM_DEVICE=auto` (default), it preloads CUDA/cuDNN DLLs (`onnxruntime.preload_dlls`) and runs `landmarks_fp16.onnx` on `CUDAExecutionProvider` (or `DmlExecutionProvider` if DirectML is installed), falling back cleanly to FP32 `landmarks.onnx` on `CPUExecutionProvider` (`GNM_DEVICE=cpu` forces CPU FP32). `params.onnx` stays on `CPUExecutionProvider` (`threads=1`) to avoid host/device copy overhead.
- **Configurable Best-Quality Defaults**: The browser UI defaults to **1280×720** capture resolution, **92%** JPEG quality, **Refiner enabled**, **1-frame-ahead pipelined capture** (encodes the next frame while the current frame runs inference, bounded by `inFlight` + 1-slot buffer), and batched `<canvas>` landmark drawing (`beginPath()` + `rect()` + single `fill()`). Users can trade quality for higher FPS directly in the sidebar.
- **Critical-Point Low-Pass Stabilization (`web/stabilizer.py`)**: A per-connection `LandmarkStabilizer` applies a vectorized **One-Euro adaptive low-pass filter** (`min_cutoff`, `beta`, `d_cutoff`; setting `beta = 0` yields a pure fixed-cutoff first-order low-pass filter) selectively to anatomical region masks derived from `geometry.npz` (`trust` tiers: `eyes` 34, `iris` 16, `lips_inner` 26, `lips_outer` 46, `eye_surround` 86, `mouth_inner` 66, `ears` 30, `face_base` 425). Filtered `rotmats` are re-projected onto `SO(3)` via SVD, non-critical points pass through untouched, and the UI highlights critical points in gold (`#f59e0b`) for interactive tuning.

### Concurrency, Backpressure, and State Control

- **Lockstep client backpressure (`inFlight` gating)**: `web/static/app.js` maintains an `inFlight` flag. It encodes and sends the next JPEG frame only after the server responds with `result` or `error`. This prevents frame queueing, keeps end-to-end latency bounded to the current inference step (~34–82 ms on CPU), and automatically adapts frame rate to available CPU capacity.
- **Per-connection `Estimator` isolation & lock**: `WS /ws/track` constructs one `Estimator(refine=True)` per WebSocket connection so temporal tracking (`self.points`) and identity averaging (`self.refiner`) remain isolated across sessions. A per-connection `asyncio.Lock` serializes `asyncio.to_thread` inference calls and control commands (`reset`, `config`) so mutable estimator/refiner state is never accessed concurrently.
- **Dynamic `refine` and `fov` updates**: `ws_track` caches `cached_refiner = estimator.refiner` at connect time. Disabling `refine` sets `estimator.refiner = None` without dropping the ONNX sessions; re-enabling calls `cached_refiner.reset()` before restoring `estimator.refiner = cached_refiner`, avoiding ~90 MB of duplicate session allocation and preventing stale identity/damping state from prior segments. `fov` is stored per connection and passed to `camera_matrix(width, height, fov)` on each frame.

### Secure Context (`getUserMedia`) Deployment Notes

Browser `navigator.mediaDevices.getUserMedia` requires a **Secure Context**:

- **Local development**: `http://localhost` and `http://127.0.0.1` are treated as trustworthy origins by modern browsers, so `uvicorn --host 127.0.0.1 --port 8000` works over plain HTTP.
- **Non-local origins (LAN IP or remote host)**: Plain `http://192.168.x.x` or `http://example.com` is **not** a secure context, and `navigator.mediaDevices` will be `undefined` or reject. Remote access requires **HTTPS** (e.g., reverse-proxy TLS termination with `wss://` WebSocket upgrade).

---

## Option 2: 100% Client-Side Inference (`onnxruntime-web`)

Option 2 eliminates the Python backend for inference by loading the ONNX models directly in the browser via `onnxruntime-web` (WASM and/or WebGPU execution providers) and serving static files.

### Model Assets and Input Constraints

| Asset | Size | Execution Role | Exact Input / Output Contract |
|---|---|---|---|
| `face_detector.onnx` | ~0.2 MB | YuNet face detector (first frame / re-acquisition) | Input `'input'`: fixed **`[1, 3, 640, 640]`** `float32`. Outputs 12 tensors (`cls_{8,16,32}`, `obj_{8,16,32}`, `bbox_{8,16,32}`, `kps_{8,16,32}`). |
| `landmarks.onnx` | ~33 MB | FP32 GLR v4 729-point landmark model (CPU/WASM) | Input `'image'`: `[1, 448, 448, 3]` `uint8`. Outputs `'landmarks_pixel'` `[1, 729, 2]` (`float32`), `'landmarks_variances'` `[1, 729, 1]` (`float32`). |
| `landmarks_fp16.onnx` | ~17 MB | FP16 GLR v4 landmark model (WebGPU) | Input `'image'`: `[1, 448, 448, 3]` `uint8`. Outputs `'landmarks_pixel'` `[1, 729, 2]` (`float32`), `'landmarks_variances'` `[1, 729, 1]` (`float32`). |
| `params.onnx` | ~1.9 MB | Landmarks + intrinsics to GNM v4 parameters | Inputs `'points'` `[N, 729, 2]` (`float32`), `'camera_to_image'` `[N, 3, 3]` (`float32`). Outputs `expression.coefficients` `[N, 383]`, `identity.coefficients` `[N, 253]`, `rotations.rotmats` `[N, 4, 3, 3]`, `translation.camera` `[N, 3]`, `valid` `[N]` (`bool`). |
| `geometry.npz` | ~2.5 MB | Reduced GNM head templates/bases for `Refiner` | Required only if porting `refine.py` to JS/TS (must be parsed or converted to binary/JSON for browser fetch). |

**Critical `face_detector.onnx` constraint**: Unlike OpenCV's `cv2.FaceDetectorYN` in `predict.py` (which sets a dynamic `(320, 320)` input), raw `face_detector.onnx` exported for ONNX Runtime has a **fixed `[1, 3, 640, 640]` input shape**. Running it directly in `onnxruntime-web` requires **letterboxed `640x640` preprocessing** (aspect-preserving resize + zero padding to `640x640`, BGR/channel layout matching YuNet) plus JS/TS anchor decoding and NMS across strides `8`, `16`, and `32`.

### Required JS/TS Porting Surface

To match `predict.py` and `refine.py` in the browser, the client must implement:

1. **Canvas `448x448` affine crop transformation** (`predict.py:find_landmarks`):
   - Compute bounding box `side = max(dx, dy) * 1.2` centered on the face/landmarks.
   - Render the scaled, translated region into a `448x448` `<canvas>` (with black fill outside image bounds and anti-aliased downscaling when `scale < 0.5`).
   - Extract RGB `uint8` pixels (`[1, 448, 448, 3]`) and map output `landmarks_pixel` back to full-frame coordinates (`points / scale + [x, y]`).
2. **`refine.py` temporal smoothing & nonlinear/linearized fitting**:
   - Port `Refiner` (`update_identity`, `skin`, 2-pass outlier-weighted linear least squares solve, Rodrigues `3x3` rotation conversion, and iris gaze `aim`) plus loading `geometry.npz` arrays (`template`, `identity_basis`, `expression_basis`, `joints`, `joint_basis`, `weights`, `trust`).
   - Without porting `refine.py`, the browser only obtains raw `params.onnx` outputs (usable for expressions, though with higher landmark-to-mesh error and no temporal identity averaging or iris refinement).

### WASM Multi-Threading vs. WebGPU Execution

- **Multi-threaded WASM (`SharedArrayBuffer`)**:
  - `onnxruntime-web` WASM multi-threading (`ort.env.wasm.numThreads > 1`) relies on Web Workers sharing memory via `SharedArrayBuffer`.
  - Browsers disable `SharedArrayBuffer` unless the static host serves **cross-origin isolation** HTTP headers on the document (and compatible CORP headers on cross-origin resources):
    ```http
    Cross-Origin-Opener-Policy: same-origin
    Cross-Origin-Embedder-Policy: require-corp
    ```
  - Without COOP/COEP headers, WASM silently degrades to single-threaded execution, significantly increasing CPU inference time for the 33 MB `landmarks.onnx` model.
- **WebGPU (`landmarks_fp16.onnx`)**:
  - Executing `landmarks_fp16.onnx` (17 MB) on the `webgpu` execution provider avoids the 33 MB FP32 download and runs landmark inference on the client GPU without requiring COOP/COEP `SharedArrayBuffer` headers.
  - Tradeoffs: WebGPU requires modern GPU/browser support (and careful `uint8` tensor / FP16 kernel compatibility validation), whereas WASM provides universal fallback across browsers and devices; `params.onnx` (~1.9 MB) is small enough to stay on WASM/CPU in both configurations.

---

## Option 1 vs. Option 2 Comparison

| Dimension | Option 1: FastAPI + WebSocket (Implemented) | Option 2: Client-Side `onnxruntime-web` |
|---|---|---|
| **Latency** | Low on loopback (~34–82 ms CPU inference + <2 ms local JPEG/WS round-trip); adds network RTT if hosted remotely. | Zero network round-trip per frame once models (~19–35 MB) are downloaded and cached; GPU-accelerated with WebGPU (`landmarks_fp16.onnx`), or slower on single-threaded WASM if COOP/COEP is absent. |
| **Parity** | **100% behavioral & numerical parity** with `predict.py` and `refine.py` (exact `cv2.FaceDetectorYN`, `cv2.warpAffine`, `onnxruntime`, and `Refiner` outputs). | Requires reimplementing `640x640` YuNet decoding, Canvas `448x448` affine crop, and `refine.py` + `geometry.npz` linear algebra in JS/TS; subtle floating-point or resampling differences can affect landmark/refiner parity. |
| **Scaling** | Server-bound: ~90 MB RAM and multi-core CPU inference per active WebSocket session; horizontal scaling needs backend workers. | Scales linearly on user devices at near-zero server compute cost (static CDN hosting only), at the cost of client memory/battery and initial model download. |
| **Privacy** | Frames stay on the user's machine when run on `localhost`/`127.0.0.1`, but **leave the browser** over WebSocket if deployed to a remote server. | **100% on-device**: camera frames never leave the browser tab under any hosting topology. |
| **Effort** | **Low**: thin FastAPI wrapper around unmodified `Estimator`, simple browser canvas/WebSocket UI, easy Python `TestClient` coverage. | **High**: requires JS/TS YuNet post-processing, Canvas affine pipeline, `geometry.npz` loader, `refine.py` linear solver port, COOP/COEP deployment headers, and browser WebGPU/WASM testing. |
