# Exploration: `webcam-web-interface`

**Date**: 2026-12-29  
**Workspace**: `D:\AICode\LuisMonster\gnm-lite`  
**Artifact Store**: `openspec`

---

## 1. Current Workspace & Constraints

Inspected files:
- `openspec/config.yaml` — Python 3.11.4, `uv`, `pytest` via `.venv\Scripts\pytest.exe -v`, Windows PowerShell 5.1 target.
- `openspec/specs/gnm-v4-lite-testing/spec.md` — **Critical constraint**: *"The workspace MUST contain unmodified `sayakaaiart/gnm-v4-lite` scripts, configuration, sample image, and binary ONNX weights without Git LFS pointer stubs."* (`predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, and `.onnx` files MUST remain unmodified.)
- `requirements.txt` — Minimal runtime dependencies: `numpy>=1.24`, `opencv-python>=4.8`, `onnxruntime>=1.17`. No web framework (`fastapi`, `uvicorn`, `websockets`) is currently listed.
- `config.json` & `README.md` — Declares the 5 binary assets (~37.90 MB total on disk):
  - `landmarks.onnx` (33.32 MB) — FP32 CPU model
  - `landmarks_fp16.onnx` (17.14 MB) — FP16 GPU model (unused by `predict.py`)
  - `geometry.npz` (2.48 MB compressed) — 729-vertex GNM Head basis/skinning data
  - `params.onnx` (1.87 MB) — 729 landmarks + camera matrix to GNM parameters
  - `face_detector.onnx` (0.23 MB) — YuNet 2023mar

Measured baseline latency on this host (`.venv\Scripts\python.exe` against `example.jpg`):
- Cold first frame (face detect + 2× landmark pass + params + refine): **142.9 ms**
- Warm tracked frame (1× landmark pass + params + refine): **81.9 ms** (~12 FPS on this CPU; `README.md` reports ~34 ms median / ~30 FPS on Ryzen 9 9900X with 4 threads).

---

## 2. Option 1: Server-Side Python WebSocket Service (`predict.Estimator` + `refine.Refiner`)

### 2.1 Per-Connection State & Lifecycle

`predict.Estimator` (`predict.py`) and `refine.Refiner` (`refine.py`) are stateful, single-face video trackers:

| Component | Mutable Field | Shape / Type | Purpose & Mutation Behavior |
|---|---|---|---|
| `Estimator` | `self.points` | `None` or `(729, 2)` `float32` (~5.8 KB) | Seed region for next frame. When `None`, calls `find_face()` (`FaceDetectorYN`) + extra `find_landmarks()` pass. Cleared to `None` before validation in `__call__` (`predict.py:86`) and restored only on valid output (`predict.py:100`), so failed frames auto-trigger face re-detection on the next frame. |
| `Refiner` | `self.identity` | `None` or `(253,)` `float32` (~1.0 KB) | Running identity average: `old + max(1/count, 0.0025) * (identity - old)`. Updated only when `self.identity is None or inside.mean() >= 0.9` (`refine.py:39`). |
| `Refiner` | `self.count` | `int` (starts at `0`) | Number of identity updates; step weight floors at `0.0025` after 400 updates. |
| `Refiner` | `self.neutral` | `(729, 3)` `float32` (~8.7 KB) | Cached neutral head vertices derived from `self.identity`. |
| `Refiner` | `self.joints` | `(4, 3)` `float32` (48 B) | Cached neck/head/left-eye/right-eye joint positions derived from `self.identity`. |
| `Refiner` | `self.previous` | `None` or `(100,)` `float32` (400 B) | Previous frame's `expression[ACTIVE]` (`100` modes), used for temporal jitter damping (`pull[:100] = 2.75 * (self.previous - expression[ACTIVE])`, `refine.py:92`). |

**Total mutable per-connection state**: **~16 KB**.

### 2.2 Memory Footprint: Per-Instance vs. Shared Sessions

Empirically measured Windows process WorkingSet (`RSS`) delta in `.venv`:
- Python + imports baseline: `52.6 MB`
- 1st `Estimator(refine=True)`: **+96.4 MB** (`149.0 MB` total)
- 2nd `Estimator(refine=True)`: **+87.4 MB** (`236.4 MB` total)
- 3rd `Estimator(refine=False)`: **+77.5 MB** (`313.9 MB` total)

Although the `.onnx` + `.npz` files total **~37.9 MB on disk**, each `Estimator()` allocates **~87–96 MB of RAM** due to unpacked FP32 weights, ONNX Runtime memory arenas/thread pools (`intra_op_num_threads=4` for `landmarks.onnx`, `1` for `params.onnx`), `cv2.FaceDetectorYN` buffers, and `geometry.npz` uncompressed arrays (~6.4 MB).

**Scaling strategies (while keeping `predict.py` and `refine.py` unmodified)**:
1. **Per-connection `Estimator`**: Simplest; zero divergence from `predict.py`. ~90 MB RAM per active WebSocket connection (acceptable for 1–8 concurrent users; ~4.5 GB at 50 connections).
2. **Shared read-only sessions + per-connection 16 KB state**: `ort.InferenceSession.run()` is thread-safe across concurrent callers with distinct input buffers, and `Refiner.geometry` / `basis` / `stiffness` are read-only after load. `cv2.FaceDetectorYN` (`cv2.dnn.Net`) is stateful in C++ and MUST either be guarded by a `threading.Lock` (only needed on frame 1 or after tracking loss) or instantiated cheaply (~0.23 MB model) per connection. Implementing a thin wrapper in a separate server module avoids duplicating `Estimator` per user while keeping `predict.py` and `refine.py` untouched.

### 2.3 Thread Safety with `asyncio.to_thread(...)`

`Estimator.__call__` is **NOT thread-safe** on a shared `Estimator` instance (or shared per-connection state) because it reads and mutates `self.points`, `self.refiner.identity`, `self.refiner.previous`, `self.refiner.count`, `self.refiner.neutral`, and `self.refiner.joints` in place.
- If a WebSocket receive loop naively calls `asyncio.create_task(asyncio.to_thread(estimator, frame, cam))` on every incoming frame while inference takes 34–82 ms, concurrent threads will race on state and return out-of-order landmarks.
- **Required pattern**: Use a per-connection **latest-frame conflation slot** (1-slot buffer + single worker task or `asyncio.Lock`) so at most one `to_thread` inference executes per connection at a time, and frames arriving while inference is busy overwrite the pending slot instead of queuing unbounded latency.
- `reset()`, `refine` toggles, and connection teardown MUST synchronize on the same per-connection lock/worker so an in-flight `to_thread` call cannot overwrite a `reset()`.

### 2.4 Dynamic Control: `fov`, `refine`, and `estimator.reset()`

- **Dynamic `fov`**: Already stateless per frame (`predict.camera_matrix(w, h, fov)` passed as `estimator(bgr, camera)`). Changing `fov` takes effect immediately on the next frame with zero re-initialization.
- **Dynamic `estimator.reset()`**: Clears `self.points = None` and `self.refiner.reset()` (`identity = None`, `previous = None`, `count = 0`). Sub-millisecond; safe when serialized with inference.
- **Dynamic `refine=True` / `refine=False`**: `Estimator.__init__` only constructs `self.refiner` when `refine=True` (`predict.py:39`), and `Estimator` has no `set_refine()` method. To toggle refinement dynamically without reallocating the ~90 MB `Estimator`:
  - Initialize `Estimator(refine=True)` (or own a cached `Refiner`), and toggle via a server wrapper: when disabling, hold the `Refiner` reference aside and set `estimator.refiner = None`; when re-enabling, call `cached_refiner.reset()` before restoring `estimator.refiner = cached_refiner` so stale `identity` and `previous` damping from before the pause do not corrupt new frames.

### 2.5 Frame Decode, Camera Matrix, and JSON Serialization

- **Ingest**: Browser captures `<video>` onto an offscreen `<canvas>` and sends binary WebSocket frames (`canvas.toBlob(..., "image/jpeg", quality)` or `image/webp`). Server decodes via `cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)`. Must guard against `image is None` or empty dimensions before calling `camera_matrix(w, h, fov)`.
- **Serialization**:
  - Minimal tracking/overlay payload (`points` `(729, 2)`, `rotations.rotmats` `(4, 3, 3)`, `translation.camera` `(3,)`) = **1,497 floats** (~20–25 KB/frame as JSON, or **6.0 KB/frame** as raw `Float32Array` binary).
  - Full payload (adding `expression.coefficients` `(383,)`, `identity.coefficients` `(253,)`, `sigma` `(729,)`) = **2,862 floats** (~40–55 KB/frame JSON, or **11.5 KB/frame** binary).
  - Returning `None` from `Estimator` (no face / invalid face) should serialize as a compact status message (`{"detected": false}`) so the client clears stale overlays cleanly.

---

## 3. Option 2: 100% Client-Side ONNX Runtime Web (`onnxruntime-web`)

### 3.1 ONNX Graph & Asset Porting Surface

Direct inspection of the workspace's ONNX models and `geometry.npz` reveals critical schema details:

| Asset | Size | Exact Inputs | Exact Outputs | Porting Requirements |
|---|---|---|---|---|
| `face_detector.onnx` | 0.23 MB | `input`: `[1, 3, 640, 640]` `float32` | 12 tensors: `cls_{8,16,32}`, `obj_{8,16,32}`, `bbox_{8,16,32}`, `kps_{8,16,32}` | **Gotcha**: Input dims `[1, 3, 640, 640]` are **fixed** in the ONNX graph (`INVALID_ARGUMENT` if passed `320×320` directly in ORT). OpenCV `FaceDetectorYN` overrides input size to `320×320` and runs YuNet decoding + NMS in C++. Client JS must either pad/resize to `640×640` BGR `float32` NCHW and implement YuNet anchor-stride (`8/16/32`) decode + NMS (~70 LOC TS), or substitute a lightweight JS face detector for the frame-1 seed box. |
| `landmarks.onnx` / `landmarks_fp16.onnx` | 33.32 MB / 17.14 MB | `image`: `[1, 448, 448, 3]` `uint8` (NHWC RGB) | `landmarks_pixel`: `[1, 729, 2]` `float32`, `landmarks_variances`: `[1, 729, 1]` `float32` | Port affine crop (`side = max(high - low) * 1.2`, centered, black fill outside bounds, `scale = 448 / side`) via `<canvas>` 2D `drawImage` + `getImageData` (stripping alpha RGBA → RGB `Uint8Array`). Needs parity check vs. OpenCV `INTER_AREA` + `warpAffine` bilinear sampling. |
| `params.onnx` | 1.87 MB | `points`: `['N', 729, 2]` `float32`, `camera_to_image`: `['N', 3, 3]` `float32` | `expression.coefficients` `['N', 383]`, `identity.coefficients` `['N', 253]`, `rotations.rotmats` `['N', 4, 3, 3]`, `translation.camera` `['N', 3]`, `valid` `['N']` `bool` | Direct 1:1 execution in `onnxruntime-web`; negligible compute cost. |
| `geometry.npz` + `refine.py` | 2.48 MB (6.4 MB raw) | 8 arrays (`int32`/`float32`) | Corrected `expression`, `identity`, `rotations`, `translation` | Browser needs zip + `.npy` parser (e.g., `fflate` + ~50 LOC `.npy` header reader) to load `geometry.npz` unmodified, plus ~250–300 LOC TypeScript porting `Refiner` (`update_identity`, `skin`, 2-iteration IRLS Jacobian, `106×106` linear solver via Cholesky/Gaussian elimination in `Float64Array`, 15-LOC `Rodrigues`, and 2×2 iris `aim()`). No OpenCV.js needed. |

### 3.2 Browser Runtime Constraints

1. **WebGPU vs. WASM Execution Providers**:
   - **WASM multi-threading** (`ort.env.wasm.numThreads > 1`) relies on `SharedArrayBuffer`, which browsers block unless the page is served with **COOP/COEP headers**:
     - `Cross-Origin-Opener-Policy: same-origin`
     - `Cross-Origin-Embedder-Policy: require-corp`
   - Without COOP/COEP, WASM falls back to single-threaded execution, substantially increasing latency for the 33.3 MB `landmarks.onnx`.
   - **WebGPU EP** (`landmarks_fp16.onnx`, 17.1 MB) avoids `SharedArrayBuffer` / COOP-COEP and halves download size, **but** requires browser WebGPU + `shader-f16` support and must be empirically tested against `landmarks_fp16.onnx` (in particular `uint8` NHWC input handling and whether any LiteRT-converted operators fall back to CPU/WASM with GPU↔CPU copy overhead).
2. **Initial Asset Transfer & Caching**: First load fetches ~19.5 MB (with `landmarks_fp16.onnx`) to ~35.7 MB (with `landmarks.onnx`), requiring browser Cache API / IndexedDB caching and download progress UI.
3. **Webcam Secure Context**: `navigator.mediaDevices.getUserMedia` requires `https://` or `http://localhost` / `127.0.0.1` (non-localhost LAN HTTP origins are blocked by browsers).

---

## 4. Comparison: Option 1 vs. Option 2

| Dimension | Option 1: Server-Side WebSocket (`Estimator`) | Option 2: Client-Side (`onnxruntime-web`) |
|---|---|---|
| **Parity with `predict.py` / `refine.py`** | Exact (100% same Python/OpenCV/NumPy/ORT codepath) | Approximate until verified (Canvas crop vs `INTER_AREA`/`warpAffine`, YuNet 640×640 decode, TS `106×106` solver) |
| **Client Download & Browser Requirements** | Thin HTML/JS/Canvas (~KB); any modern browser with WebSocket + `getUserMedia` | 20–36 MB ONNX/NPZ download; COOP/COEP for threaded WASM or WebGPU (`shader-f16`) + WASM fallback |
| **Server Compute & Scaling** | ~90 MB/instance (or ~16 KB/conn with shared sessions) + ~34–82 ms CPU per active stream | Zero server inference CPU/RAM; scales to arbitrary users via static hosting |
| **Network Latency & Privacy** | Uploads every frame over WS (LAN/local is <2 ms; WAN adds RTT + JPEG encode/decode overhead) | 100% local in-browser; video never leaves the device |
| **Implementation Effort** | Low–Medium (FastAPI/WebSocket server + latest-frame worker + thin web UI) | High (YuNet 640×640 post-processing, Canvas affine crop, `.npz`/`.npy` parser, full `Refiner` TS port, WebGPU/WASM parity tests) |
| **Compliance with `gnm-v4-lite-testing`** | High — `predict.py`, `refine.py`, and models stay unmodified | High — models stay unmodified, though `face_detector.onnx` fixed 640×640 input adds client complexity |

---

## 5. Risks & Open Questions for `sdd-propose`

### Risks
- **Modified upstream files breaking `gnm-v4-lite-testing`**: Editing `predict.py`, `refine.py`, `config.json`, or `requirements.txt` violates `openspec/specs/gnm-v4-lite-testing/spec.md`. Any new server dependencies or tracking wrappers must live in separate files (e.g., `web/` or `server.py` + `requirements-web.txt` / `pyproject.toml` extras).
- **WebSocket frame buildup / state race (Option 1)**: Concurrent `asyncio.to_thread` calls on one `Estimator` will corrupt `self.points` and `Refiner` state; unbounded frame queuing will cause multi-second lag. Must enforce per-connection serialization + latest-frame drop-stale policy.
- **YuNet 640×640 fixed input & WebGPU op support (Option 2)**: `face_detector.onnx` rejects `320×320` in raw ORT, and `landmarks_fp16.onnx` operator support under `onnxruntime-web` WebGPU EP is unverified on target browsers.
- **Secure context for webcam**: Browser `getUserMedia` will fail over plain `http://<lan-ip>` (requires `localhost` or HTTPS).

### Product Questions to Clarify Before `sdd-propose`
1. **Deployment target & architecture choice**: Is this primarily a **local/LAN real-time tool** (favoring **Option 1** server-side Python WebSocket with exact parity) or a **public/zero-backend static web app** (favoring **Option 2** client-side ONNX Runtime Web, or Option 1 first with Option 2 deferred)?
2. **Visualization & UI controls**: Should the web UI render only the **729 2D landmarks overlay** on the webcam feed, or also **3D head pose axes / expression blendshape readouts / 3D mesh**?
3. **Output contract**: Does the client only need `points`, `rotations.rotmats`, and `translation.camera`, or also `expression.coefficients` (383) and `identity.coefficients` (253) (and JSON vs. binary WebSocket frames)?
4. **Concurrency target (if Option 1)**: Single local user / small concurrency (per-connection `Estimator` is fine) vs. multi-user shared server (shared ONNX/geometry + per-connection 16 KB state)?
