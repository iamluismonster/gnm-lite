# Exploration: 100% Client-Side Browser Tracker (`browser-client-side-tracker`)

**Target Branch**: `main` (`D:\AICode\LuisMonster\gnm-lite`)  
**Upstream Model Source**: `https://huggingface.co/sayakaaiart/gnm-v4-lite`  
**Golden Parity Fixture**: `D:\Users\Kento\.gemini\antigravity-cli\brain\715b4a8f-c26b-413c-aae1-38b8e9b376c1\scratch\golden_example.json`

---

## 1. Current Repository State & Tooling Baseline

- `main` currently contains upstream model/script specs (`config.json`, `predict.py`, `refine.py`, `requirements.txt`, `docs/webcam-web-architecture.md`, `openspec/`), while `python-backend` holds the FastAPI + WebSocket implementation (`web/stabilizer.py`, `web/static/app.js`, etc.; currently unstaged-deleted in the `main` working tree).
- Local gitignored runtime artifacts on disk: `face_detector.onnx`, `landmarks.onnx`, `landmarks_fp16.onnx`, `params.onnx`, `geometry.npz`, `example.jpg`, `.venv/`.
- Local JS/TS toolchain available: `node v24.22.1`, `npm 12.2.1`.

---

## 2. ONNX Model & Asset Contracts in Browser

All 5 assets are published on Hugging Face (`sayakaaiart/gnm-v4-lite/resolve/main/<file>`), verified via `HEAD` requests on both `huggingface.co` and the Xet/CDN redirect (`us.aws.cdn.hf.co/xet-bridge-us/...`):

| Asset | Exact Size (bytes) | Role & EP | Input Contract | Output Contract |
|---|---|---|---|---|
| `face_detector.onnx` | `232,589` | YuNet face detector (WASM) | `input`: `[1, 3, 640, 640]` `float32` | 12 tensors: `cls_{8,16,32}`, `obj_{8,16,32}` (`[1, K, 1]`), `bbox_{8,16,32}` (`[1, K, 4]`), `kps_{8,16,32}` (`[1, K, 10]`) where `K ∈ {6400, 1600, 400}` |
| `landmarks_fp16.onnx` | `17,140,706` | FP16 729-pt landmarks (WebGPU primary) | `image`: `[1, 448, 448, 3]` `uint8` | `landmarks_pixel` `[1, 729, 2]` `float32`, `landmarks_variances` `[1, 729, 1]` `float32` |
| `landmarks.onnx` | `33,320,555` | FP32 729-pt landmarks (WASM fallback) | `image`: `[1, 448, 448, 3]` `uint8` | `landmarks_pixel` `[1, 729, 2]` `float32`, `landmarks_variances` `[1, 729, 1]` `float32` |
| `params.onnx` | `1,867,024` | 729 pts + intrinsics -> GNM v4 params (WASM) | `points`: `[N, 729, 2]` `float32`, `camera_to_image`: `[N, 3, 3]` `float32` | `expression.coefficients` `[N, 383]` `float32`, `identity.coefficients` `[N, 253]` `float32`, `rotations.rotmats` `[N, 4, 3, 3]` `float32`, `translation.camera` `[N, 3]` `float32`, `valid` `[N]` `bool` |
| `geometry.npz` | `2,477,974` | ZIP of 8 `.npy` v1.0 C-order arrays (`Refiner` + `trust` masks) | — | See Section 2.4 |

### 2.1 `face_detector.onnx` Preprocessing, YuNet Decode & NMS

- **Letterbox scaling**:
  - `scale = 640 / max(w, h)`, `nw = max(1, round(w * scale))`, `nh = max(1, round(h * scale))`.
  - Resize frame to `(nw, nh)` and place top-left at `(0, 0)` into a zero-filled `640 × 640` canvas.
  - **CRITICAL**: Tensor layout is **`[1, 3, 640, 640]` `float32` NCHW in BGR order (`0..255` unnormalized)** — NOT RGB and NOT `[0, 1]`. Note that browser `ImageData`/`Canvas` pixels are RGBA, so channel extraction must map `(R, G, B)` -> `(plane 2 = R, plane 1 = G, plane 0 = B)` with float values in `0..255`.
- **Verified YuNet decoding math** (verified against `cv2.FaceDetectorYN` on `example.jpg` `384×480`):
  - For each stride `s ∈ {8, 16, 32}`, grid size `cols = rows = 640 / s` (`80×80=6400`, `40×40=1600`, `20×20=400`), cell `(r, c)` where `r = Math.floor(idx / cols)`, `c = idx % cols`:
    - `cScore = clamp(cls[idx], 0, 1)`, `oScore = clamp(obj[idx], 0, 1)`
    - `score = Math.sqrt(cScore * oScore)` (filter `score >= 0.7`)
    - `[dx, dy, dw, dh] = bbox[idx]`
    - `cx = (c + dx) * s`, `cy = (r + dy) * s`
    - `bw = Math.exp(dw) * s`, `bh = Math.exp(dh) * s`
    - `x1 = cx - bw / 2`, `y1 = cy - bh / 2`
  - **NMS**: Greedy score-descending IoU suppression with `score_threshold = 0.7`, `nms_threshold = 0.3`.
  - **Largest face selection & box expansion** (`predict.py:find_face`):
    - Select detection maximizing `bw * bh * score`.
    - Return `area = [[x1, y1 - bh * 0.12], [x1 + bw, y1 + bh]] / scale`.
- **Golden Fixture Verification (`golden_example.json`)**:
  - `golden_example.json` records `find_face_box = [[82.6624, 34.1460], [311.3963, 410.5331]]` because `predict.py` configures `cv2.FaceDetectorYN` at `(320, 320)`.
  - Running raw `face_detector.onnx` at fixed `[1, 3, 640, 640]` on `example.jpg` yields `score = 0.913614` and `area = [[90.3859, 74.0494], [315.0869, 386.5603]]`, matching `cv2.FaceDetectorYN(..., (640, 640), 0.7)` to `0.00008 px`.
  - After the 2-pass crop refinement in `Estimator.__call__`, pass-2 landmarks converge closely to `golden_example.json["points"]` (`mean abs diff = 0.474 px`, `max abs diff = 4.416 px` in `384×480`). Unit parity tests against `golden_example.json` should test both (a) exact 640×640 detector output and (b) seeded landmark/params/refiner parity using `golden_example.json["find_face_box"]` and `golden_example.json["points"]`.

### 2.2 `landmarks_fp16.onnx` (WebGPU) vs. `landmarks.onnx` (WASM)

- **448×448 Affine Crop (`predict.py:find_landmarks`)**:
  - `low = min_axis0(area)`, `high = max_axis0(area)` -> `side = max(high[0] - low[0], high[1] - low[1]) * 1.2`.
  - Top-left of crop in source image coordinates: `x = (low[0] + high[0]) / 2 - side / 2`, `y = (low[1] + high[1]) / 2 - side / 2`, `scale = 448 / side`.
  - Draw source frame onto a black-cleared `448 × 448` offscreen canvas using `ctx.setTransform(scale, 0, 0, scale, -x * scale, -y * scale)` (matching `cv2.warpAffine` with zero/black border).
  - Note anti-aliasing parity: when `scale < 0.5`, `predict.py` pre-downscales by `2 * scale` with `INTER_AREA`; in Canvas 2D, `imageSmoothingEnabled = true` + `imageSmoothingQuality = "high"` (or a 2-step downscale when `scale < 0.5`) avoids aliasing on large faces.
  - Extract `ImageData` (`448 × 448 × 4` RGBA) and pack tightly into `Uint8Array(448 * 448 * 3)` RGB (`[1, 448, 448, 3]` `uint8`).
- **Inverse Mapping & Uncertainty**:
  - `points[i] = [landmarks_pixel[i, 0] / scale + x, landmarks_pixel[i, 1] / scale + y]`
  - `sigma[i] = Math.sqrt(Math.max(landmarks_variances[i], 0)) / 448`
  - **2-pass first-frame framing (`predict.py:Estimator.__call__`)**: On initial acquisition (`this.points === null`), run `find_landmarks(frame, faceBox)` to get pass-1 landmarks, then run `find_landmarks(frame, pass1Points)` so the crop matches video-frame framing.
  - **Quality gate (`predict.py`)**: Reject frame (`return null`, clear `this.points`) if `!Number.isFinite(size)` or `size < 48` or `median(sigma) > 0.018` or `insideRatio < 0.35`, where `size = max(ptp_x(points), ptp_y(points))` and `inside[i] = (0 <= x < w && 0 <= y < h)`.
- **WebGPU / WASM Gotchas**:
  - On CPU comparison on `example.jpg`, `landmarks_fp16.onnx` vs `landmarks.onnx` matches within `0.359 px` (in `448×448` crop) on `landmarks_pixel` and `0.149` on `landmarks_variances`.
  - WebGPU requires checking `navigator.gpu` + `await navigator.gpu.requestAdapter()` and wrapping `InferenceSession.create(..., { executionProviders: ["webgpu"] })` **and** an initial warmup `session.run` in `try/catch`: some browsers/GPUs lack `shader-f16` or reject `uint8` tensor inputs / FP16 kernels in `onnxruntime-web` WebGPU, in which case the worker MUST fall back cleanly to downloading/running `landmarks.onnx` (33 MB) on `wasm`.
  - To avoid downloading 33 MB unnecessarily on WebGPU-capable devices, lazy-fetch `landmarks_fp16.onnx` first when WebGPU probes true, and only fetch `landmarks.onnx` if WebGPU session init or warmup fails (or when WebGPU is absent).

### 2.3 `params.onnx`

- Pinhole intrinsics (`predict.py:camera_matrix`):
  - `f = Math.hypot(width, height) / (2 * Math.tan((fov * Math.PI) / 360))`
  - `camera_to_image = [[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]` (`[1, 3, 3]` `float32`).
- Keep `params.onnx` on **`wasm` EP** even when `landmarks_fp16.onnx` runs on `webgpu`: it is tiny (1.87 MB), inputs (`points` `[1, 729, 2]`, `camera_to_image` `[1, 3, 3]`) and outputs (`expression` 383, `identity` 253, `rotmats` `4×3×3`, `translation` 3, `valid` `bool`) live directly in CPU JS/WASM memory for `Refiner`, avoiding GPU upload/readback and WebGPU `bool` output quirks.

### 2.4 `geometry.npz` Binary Format & Contents

Verified via `zipfile` + `np.load`: `geometry.npz` is a standard ZIP archive using DEFLATE (`compress_type = 8`), containing 8 `.npy` v1.0 (`fortran_order: False`, little-endian) entries:

| Entry | Compressed (B) | Uncompressed (B) | Shape | Dtype | Role |
|---|---|---|---|---|---|
| `landmark_indices.npy` | `1,598` | `3,044` | `(729,)` | `<i4` (`Int32Array`) | Canonical mesh vertex indices |
| `trust.npy` | `177` | `3,044` | `(729,)` | `<f4` (`Float32Array`) | Per-landmark trust weights (`8` tiers) |
| `template.npy` | `8,145` | `8,876` | `(729, 3)` | `<f4` (`Float32Array`) | Neutral mean head template (m) |
| `joints.npy` | `121` | `176` | `(4, 3)` | `<f4` (`Float32Array`) | Neutral joint positions (neck, head, L eye, R eye) |
| `joint_basis.npy` | `7,869` | `12,272` | `(253, 12)` | `<f4` (`Float32Array`) | Identity-to-joint offsets (`4×3`) |
| `weights.npy` | `1,781` | `11,792` | `(729, 4)` | `<f4` (`Float32Array`) | Linear blend skinning weights |
| `identity_basis.npy` | `1,387,307` | `2,213,372` | `(253, 2187)` | `<f4` (`Float32Array`) | Identity blendshape basis (`729×3` flattened) |
| `expression_basis.npy` | `1,069,956` | `3,350,612` | `(383, 2187)` | `<f4` (`Float32Array`) | Expression blendshape basis (`729×3` flattened) |

- **Zero-dependency browser parsing**: Parse ZIP local/central directory headers in ~60 lines of TypeScript and inflate `compress_type === 8` entries via `new DecompressionStream("deflate-raw")` (supported in Chrome, Edge, Firefox, Safari; works inside Web Workers), then parse the `.npy` v1.0 header (`\x93NUMPY`, `major=1, minor=0`, `uint16` header length, `descr`, `shape`) into `Int32Array` / `Float32Array` views (handling unaligned byte offsets via copy if `dataOffset % 4 !== 0`).

---

## 3. TypeScript `Refiner` & `LandmarkStabilizer` Porting Surface

### 3.1 `Refiner` (`refine.py`) Exact Math & Memory Layout

- **Constants**:
  - `ACTIVE` (`100` modes): `[0..19, 100..119, 200..251, 350..357]`.
  - `IRIS`: `left = [291..298]`, `right = [647..654]` (8 vertices per eye).
  - Precomputed `basis`: `expression_basis[ACTIVE]` transposed/reshaped to `(729, 3, 100)` **multiplied by `1000.0`** (millimetres) and stored contiguously for fast `729 × 3 × 100` inner loops.
  - `stiffness` (`106` floats): `[9.0 × 100, 6, 6, 1, 2, 2, 2]` (100 expression modes, 3 shift mm, 3 turn `0.01 rad`).
- **`update_identity(identity, whole)`** (`whole = insideMean >= 0.9`):
  - If `this.identity !== null && !whole`, skip update.
  - Normalize if RMS exceeds `1.5`: `rms = Math.sqrt(mean(identity^2))`; `id = identity / Math.max(1.0, rms / 1.5)`.
  - Running average: `count += 1`, `share = Math.max(1 / count, 0.0025)`, `this.identity += share * (id - this.identity)`.
  - Recompute `neutral = template + identity @ identity_basis` `(729, 3)` and `joints = g.joints + identity @ joint_basis` `(4, 3)`.
- **`skin(expression, rotations, translation)`**:
  - `local = neutral + expression @ expression_basis` `(729, 3)` (all `383` modes).
  - Forward kinematics over `((1, 0), (2, 1), (3, 1))`: `pose[j] = pose[p] @ pose[j]`, `world[j] = world[p] + pose[p] @ (joints[j] - joints[p])` starting from `world[0] = joints[0] + translation`.
  - `shift[j] = world[j] - pose[j] @ joints[j]`.
  - `turn[n] = sum_j weights[n, j] * pose[j]` (`729 × 3 × 3`), `points[n] = turn[n] @ local[n] + sum_j weights[n, j] * shift[j]`.
- **2-Iteration IRLS & `106 × 106` Linear Solve**:
  - Reject if `min(verts[:, 2]) < 0.03`.
  - Anchor head joint to raw network's shape placement: `own = g.joints + rawIdentity @ joint_basis`, `centre = own[0] + rawTrans + rawRot[0] @ (own[1] - own[0])`, `translation = centre - rawRot[0] @ (joints[1] - joints[0]) - joints[0]`.
  - Build `729 × 2 × 106` `design` matrix (`project @ turn @ basis` for cols `0..99`, `project @ rigid` for cols `100..105`, where `(x, y, z) = (verts - centre) * 10`).
  - `target = error * (verts[:, 2] * (1000 / f))` (`729 × 2`), `scale = max(median(sigma[inside]), 1e-6)`, `weight[n] = inside[n] ? trust[n] * 2 / (1 + (sigma[n]/scale)^2) : 0`.
  - Temporal damping `pull[:100] = 2.75 * (previous - expression[ACTIVE])` when `previous !== null`.
  - 2 IRLS iterations: `w = weight * min(1, 3 / max(hypot(rest_x, rest_y), 1e-3))`; accumulate normal equations `system` (`106 × 106` in **`Float64Array`** for numerical conditioning!) + `rhs` (`106` in `Float64Array`), add `stiffness` to diagonal, solve via **Gaussian elimination with partial pivoting** (`Float64Array`, ~0.2 ms in JS), update `rest = target - design @ step`.
  - Clamp `step[0..99] ∈ [-1.8, 1.8]`, `step[100..102] ∈ [-80, 80]`, `step[103..105] ∈ [-14, 14]`.
  - **Rodrigues `3×3`**: exact closed-form `I + sin(θ)K + (1 - cos(θ))K²` (with small-angle `θ < 1e-8` fallback `I + K`).
  - Accept update only if `after <= before` (median pixel residual on `inside`); fail (`return null`) if `after > 0.055 * max(ptp(points))`.
- **Iris Gaze `aim()` (`2 × 2` solve per eye)**:
  - For each eye (`left` `j=2`, `right` `j=3`), skip if `min(weight[index]) <= 0`.
  - Build `16 × 2` `design`, `2 × 2` `system` with `0.1 * trace(system) + 1e-5` diagonal damping, solve `2 × 2` directly via determinant, clamp norm to `0.21 rad`, apply `Rodrigues([sx, sy, 0]) @ rotations[j]`.

### 3.2 `OneEuroFilter` & `LandmarkStabilizer` (`web/stabilizer.py` in `python-backend`)

- **8 `trust` tier masks** (verified exact counts in `geometry.npz`):
  1. `eyes`: `trust ≈ 5.0` (34 pts, default ON)
  2. `iris`: `trust ≈ 0.15` (16 pts, default ON)
  3. `lips_inner`: `trust ≈ 4.0` (26 pts, default ON)
  4. `lips_outer`: `trust ≈ 2.1` (46 pts, default ON)
  5. `eye_surround`: `trust ≈ 3.0` (86 pts)
  6. `mouth_inner`: `trust ≈ 0.28` (66 pts)
  7. `ears`: `trust ≈ 0.4` (30 pts)
  8. `face_base`: `trust ≈ 1.0` (425 pts)
  - Total: `34 + 16 + 26 + 46 + 86 + 66 + 30 + 425 = 729`. Match with `Math.abs(trust[i] - val) <= 1e-3`.
- **`OneEuroFilter`**:
  - Defaults: `min_cutoff = 1.5` (`[0.05, 30.0]`), `beta = 0.02` (`[0.0, 1.0]`), `d_cutoff = 1.0` (`[0.1, 20.0]`), `stabilize_pose = true`.
  - Clamp `dt ∈ [1e-4, 1.0]` seconds (initial `dt = 1/30`). Maintain state in `Float64Array` (`tau = 1 / (2 * π * cutoff)`, `alpha = 1 / (1 + tau / dt)`).
- **`3×3` `SO(3)` projection**:
  - Needed for each of the 4 filtered `3×3` `rotmats` (`neck`, `head`, `leftEye`, `rightEye`).
  - Rather than porting a full general `SVD`, a 3×3 polar decomposition / Jacobi SVD (or Gram-Schmidt + cross-product sign check `det(R) > 0`, or 10-iteration `3×3` symmetric Jacobi SVD `U Σ Vᵀ` with `det < 0` last-column flip) takes <1 µs per matrix and reproduces `np.linalg.svd` `SO(3)` projection to `< 1e-7`.

---

## 4. Hosting, Caching, Web Worker & GitHub Pages Constraints

### 4.1 Hugging Face CDN CORS & Cache API Persistence

- Verified via `HEAD` on all 5 URLs under `https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/main/`:
  - Redirects cleanly to `https://us.aws.cdn.hf.co/xet-bridge-us/...` with `Access-Control-Allow-Origin: *`, `Access-Control-Expose-Headers: *`, and accurate `Content-Length`.
  - **No** `Cross-Origin-Resource-Policy` header is returned by HF CDN.
- **Caching & Progress Streaming**:
  - Stream `response.body.getReader()` against `Content-Length` to emit byte-level download progress (`loaded / total`) to the UI during first-time model initialization (~21.7 MB for WebGPU path: `face_detector` + `landmarks_fp16` + `params` + `geometry`; ~37.9 MB for WASM-only path).
  - Persist responses in the browser **Cache API** (`caches.open("gnm-v4-lite-v1")`) keyed by canonical HF URL (constructing a fresh `new Response(uint8Buffer, { headers: ... })` from the streamed chunks so both progress tracking and `cache.put()` work cleanly). Add a "Clear Model Cache" action in the UI for recovery.

### 4.2 Dedicated Web Worker & Frame Scheduling

- Run all ONNX Runtime Web sessions (`face_detector`, `landmarks`/`landmarks_fp16`, `params`), `geometry.npz` loading, `Refiner`, and `LandmarkStabilizer` inside a **dedicated Web Worker** (`type: "module"`).
- **Zero-copy frame transfer & latest-frame conflation**:
  - Main thread captures `await createImageBitmap(video)` (when camera active and worker ready) or passes `ImageBitmap` via `worker.postMessage({ type: "frame", bitmap, fov, ts }, [bitmap])` (transferable ownership, zero pixel copy) and calls `bitmap.close()` inside the worker immediately after drawing onto `OffscreenCanvas` (`640×640` / `448×448`).
  - Use a 1-deep `inFlight` / latest-frame slot so inference never builds a backlog when GPU/CPU is busy.
  - Note: verify `OffscreenCanvas` + `getContext("2d", { willReadFrequently: true })` inside the worker (supported in all modern desktop/mobile browsers; main-thread fallback only needed if legacy WebKit lacked worker 2D canvas, though Safari 16.4+ supports `OffscreenCanvas` 2D).

### 4.3 GitHub Pages Static Deployment & COOP/COEP Analysis

- Remote origin is `https://github.com/iamluismonster/gnm-lite.git` -> GitHub Pages URL `https://iamluismonster.github.io/gnm-lite/`.
- **Vite build configuration**:
  - Use relative or env-configured `base` (e.g., `base: "./"` or `VITE_BASE_PATH="/gnm-lite/"`) so both local `vite preview` and GitHub Pages subpath `/gnm-lite/` resolve assets and ONNX Runtime WASM `.wasm`/`.mjs` files cleanly.
  - Bundle/copy `onnxruntime-web` WASM artifacts into `dist/` (via `vite-plugin-static-copy` or `public/`) with `ort.env.wasm.wasmPaths` pointing to `${import.meta.env.BASE_URL}ort/` so offline/CORS-free WASM loading works on GitHub Pages without relying on unpinned third-party JSDelivr CDNs.
- **COOP / COEP vs. GitHub Pages Evaluation**:
  - **Finding**: GitHub Pages does **not** allow custom HTTP response headers (`Cross-Origin-Opener-Policy`, `Cross-Origin-Embedder-Policy`).
  - **Impact**: `SharedArrayBuffer` is disabled on GitHub Pages by default, meaning `ort.env.wasm.numThreads` is restricted to `1` unless a service-worker header injector (`coi-serviceworker`) is used.
  - **Header incompatibility risk**: HF CDN does **not** send `Cross-Origin-Resource-Policy: cross-origin`. Therefore `COEP: require-corp` would **block** Hugging Face model fetches! Only `COEP: credentialless` permits CORS `fetch()` without `CORP`, and **Safari does not support `COEP: credentialless`**. Additionally, `coi-serviceworker` forces an automatic reload on first visit and complicates `Cache API` / worker lifecycle.
  - **Recommended Architecture**:
    1. **Do NOT inject `coi-serviceworker` in production** (or keep it off by default): primary path uses **WebGPU (`landmarks_fp16.onnx`)**, which runs GPU-accelerated without `SharedArrayBuffer` or COOP/COEP!
    2. When WebGPU is unavailable or rejects `landmarks_fp16.onnx`, gracefully fall back to **single-threaded WASM (`numThreads = 1`)** (`landmarks.onnx`), which works reliably across Chrome, Firefox, and Safari on GitHub Pages with zero reload/header hacks.
    3. In local Vite dev/preview (`vite.config.ts`), optionally enable `Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: credentialless` if multi-threaded WASM benchmarking is desired locally (checking `self.crossOriginIsolated` dynamically to set `ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1`).

---

## 5. Recommended Next Steps & Risks

- **Approach**: Build a clean Vite + TypeScript + `onnxruntime-web` static app in `browser/` (or root frontend package if replacing/coexisting cleanly with `main` — clarify target directory layout during `sdd-propose`), keeping Python test fixtures/parity scripts runnable via `.venv` and adding Vitest unit tests (including `golden_example.json` numerical parity tests for YuNet decode, `Refiner`, `OneEuroFilter`/`LandmarkStabilizer`, and `.npz` parsing).
- **Key Risks**:
  1. **WebGPU `landmarks_fp16.onnx` operator/dtype support**: Some GPU drivers or browsers without `shader-f16` (or `onnxruntime-web` WebGPU EP `uint8` input handling) may fail at session creation or first inference — mitigated by probing + warmup + automatic fallback to `landmarks.onnx` on WASM.
  2. **320×320 vs 640×640 YuNet parity**: Initial detector bounding box differs slightly from `predict.py`'s `cv2.FaceDetectorYN` `(320, 320)`, though pass-2 landmarks converge within `<0.5 px` mean error.
  3. **Single-threaded WASM latency on non-WebGPU devices**: Without COOP/COEP on GitHub Pages, FP32 `landmarks.onnx` (33 MB) on `numThreads=1` will be substantially slower (~150–400 ms/frame depending on CPU); mitigate via clear HUD backend indicator and optional lower resolution / refiner toggle.
