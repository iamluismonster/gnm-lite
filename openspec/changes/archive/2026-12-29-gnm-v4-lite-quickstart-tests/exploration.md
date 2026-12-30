# Exploration: `sayakaaiart/gnm-v4-lite` Setup and Quick Start Test Suite

## 1. Context & Current Workspace State

- **Workspace**: `D:\AICode\LuisMonster\gnm-lite` (non-empty: contains `.atl/skill-registry.md` and `openspec/`). Not currently a git repository (`Test-Path .git == False`).
- **OpenSpec Config** (`openspec/config.yaml`):
  - `schema: spec-driven`, `strict_tdd: false`.
  - Detected toolchain: Python `3.11.4`, `uv 0.10.12`, `hf 1.33.0` (`git 2.45.1.windows.1`, `git-lfs 3.5.1` also available).
  - Planned test command: `.venv\Scripts\pytest.exe -v`.
  - Apply rule requires verifying commands in **Windows PowerShell 5.1**.
- **Main Specs** (`openspec/specs/`): Empty (`.gitkeep` only). No pre-existing domain specs.

---

## 2. Remote Repository Inspection (`sayakaaiart/gnm-v4-lite`)

Inspected via Hugging Face API (`https://huggingface.co/api/models/sayakaaiart/gnm-v4-lite?blobs=true`) and raw endpoints without downloading binary model weights.

- **Repo Metadata**: `id: sayakaaiart/gnm-v4-lite`, `private: false`, `gated: false`, `pipeline_tag: image-to-3d`, `library_name: onnx`, license `apache-2.0`.
- **File Inventory (18 files, 55,313,809 bytes total; 38,173,103 bytes excluding `landmarks_fp16.onnx`)**:

| Category | File | Size (bytes) | LFS | Notes |
| --- | --- | ---: | --- | --- |
| Code | `predict.py` | 6,952 | No | Estimator class + CLI entrypoint |
| Code | `refine.py` | 8,112 | No | `Refiner` class (NumPy + OpenCV least-squares fit) |
| Config/Deps | `config.json` | 549 | No | Schema metadata for GNM v4.0 head & `params.onnx` I/O |
| Config/Deps | `requirements.txt` | 49 | No | `numpy>=1.24`, `opencv-python>=4.8`, `onnxruntime>=1.17` |
| Docs/Legal | `README.md`, `README.ja.md`, `LICENSE`, `NOTICE`, `licenses/*`, `.gitattributes` | 39,737 | No | Documentation and third-party notices (GNM, YuNet) |
| Sample Media | `example.jpg` | 36,374 | No | Single sample face photo (no sample video in repo) |
| Sample Media | `preview.jpg` | 181,106 | Yes | Mesh preview graphic used in README |
| Model Binary | `face_detector.onnx` | 232,589 | Yes | YuNet 2023mar face detector |
| Model Binary | `geometry.npz` | 2,477,974 | Yes | GNM Head basis/joints/weights/trust reduced to 729 vertices |
| Model Binary | `params.onnx` | 1,867,024 | Yes | 729 landmarks + camera matrix -> GNM parameters + `valid` |
| Model Binary | `landmarks.onnx` | 33,320,555 | Yes | FP32 GLR v4 (448x448 RGB -> 729 landmarks + variances) |
| Model Binary | `landmarks_fp16.onnx` | 17,140,706 | Yes | FP16 GPU variant; **unused** by `predict.py` |

**Key observation**: `README.md` Quick Start references `python predict.py clip.mp4 --output clip.npz`, but **`clip.mp4` does not exist in the remote repository**.

---

## 3. Setup Approach Comparisons

### 3.1 Repository Download: `hf download` vs `git clone` (with `git-lfs`)

| Criterion | `hf download sayakaaiart/gnm-v4-lite --local-dir .` | `git clone` + `git lfs` |
| --- | --- | --- |
| Non-empty target dir | Works directly in `D:\AICode\LuisMonster\gnm-lite` alongside `openspec/` | `git clone ... .` fails on non-empty dir; requires subfolder or moving files |
| Storage overhead | ~55.3 MB (or ~38.2 MB with `--exclude "landmarks_fp16.onnx"`) + small `.cache/huggingface/` metadata | ~55 MB working tree + ~55 MB `.git/lfs/` duplicate objects |
| Upstream git entanglement | Clean files, no nested `.git` conflict if workspace becomes a git repo | Introduces Hugging Face `.git` history mixed with local SDD/test artifacts |
| Tool availability | `hf 1.33.0` installed locally | `git 2.45.1` + `git-lfs 3.5.1` installed locally |

**Recommendation**: Use `hf download sayakaaiart/gnm-v4-lite --local-dir .`. Excluding `landmarks_fp16.onnx` saves 17.1 MB without affecting `predict.py`, though downloading all files keeps full parity with the HF repo (`config.json` lists `landmarks_fp16.onnx`).

### 3.2 Python Environment: `uv` vs `python -m venv` + `pip`

| Criterion | `uv venv .venv` + `uv pip install` | `python -m venv .venv` + `pip install` |
| --- | --- | --- |
| Speed | Fast Rust resolver/installer (`uv 0.10.12` available) | Slower resolver/installer |
| PowerShell 5.1 activation | Avoid `Activate.ps1` ExecutionPolicy issues by calling `.venv\Scripts\python.exe` / `.venv\Scripts\pytest.exe` directly | Same direct executable pattern, or subject to `Activate.ps1` policy |
| Config alignment | Matches `openspec/config.yaml` (`uv 0.10.12`, `.venv\Scripts\pytest.exe -v`) | Matches `.venv` layout only |

**Recommendation**: Create `.venv` via `uv venv .venv --python 3.11` (or `uv venv .venv`) and install `requirements.txt` plus `pytest` via `uv pip install --python .venv\Scripts\python.exe -r requirements.txt pytest`.

### 3.3 Video Test Asset: Deterministic Generation from `example.jpg` vs External Download

| Criterion | Generate `clip.mp4` from `example.jpg` (`cv2.VideoWriter`) | Download external video |
| --- | --- | --- |
| Determinism & offline safety | 100% deterministic, zero network dependency at test time | Flaky, external URL/license dependency, slower |
| Multi-frame behavior coverage | Can apply slight pan/zoom/shift across ~10–12 frames so frames differ slightly while face stays centered (`inside.mean() >= 0.9`) | Real motion, but uncontrolled frame count/duration |
| Runtime | ~10 frames × ~34 ms/frame ≈ <1 s per CLI/video test | Unbounded depending on clip length/resolution |

**Recommendation**: Deterministically synthesize a short `clip.mp4` (e.g., 10–12 frames at 15–30 fps, `cv2.VideoWriter_fourcc(*"mp4v")`) from `example.jpg` inside a pytest fixture (`tmp_path`) with subtle pan/zoom (1–2 px/frame or 1–2% crop variation). Assert `writer.isOpened()` and release before reading.

---

## 4. Exact Interfaces, Shapes, Edge Cases, and Risks

### 4.1 `predict.py` Interfaces & Data Contracts

- **Constants**:
  - `IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}`
  - `SIZE = 448`
- **Functions**:
  - `session(name: str, threads: int) -> ort.InferenceSession`: Reads `(HERE / name).read_bytes()` (non-ASCII path safe) and initializes `CPUExecutionProvider`.
  - `camera_matrix(width: int, height: int, fov: float = 60.0) -> np.ndarray`: Returns `(3, 3)` `np.float32` intrinsics using diagonal FoV.
  - `frames(path: Path)`: Yields `np.ndarray` BGR frames. Single image via `cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)` (raises `SystemExit` if unreadable); video via `cv2.VideoCapture(str(path))` (raises `SystemExit` if `!isOpened()`).
- **`Estimator(refine: bool = True, threads: int = 4)`**:
  - Loads `landmarks.onnx` (`threads`), `params.onnx` (`1`), `Refiner()` if `refine` else `None`, and `face_detector.onnx` (`cv2.FaceDetectorYN.create(..., (320, 320), 0.7)`).
  - `reset()`: Sets `self.points = None` and calls `self.refiner.reset()` when `self.refiner` is not `None`.
  - `__call__(bgr: np.ndarray, camera: np.ndarray | None = None) -> dict[str, np.ndarray] | None`:
    - First call (or after `reset()` / after any `None` return): runs `find_face(bgr)` -> `find_landmarks` pass 1 -> `find_landmarks` pass 2.
    - Subsequent consecutive valid calls: skips `find_face` and uses `self.points` as `area` for a single `find_landmarks` pass.
    - **Returns `None`** if any gate fails:
      1. `find_face(bgr)` finds no face (e.g., blank black image).
      2. `!np.isfinite(size)` or `size < 48` (`size = np.ptp(points, axis=0).max()`).
      3. `np.median(sigma) > 0.018`.
      4. `inside.mean() < 0.35`.
      5. `params.onnx` returns `valid == False`.
      6. `Refiner.__call__` returns `None` (`verts[:, 2].min() < 0.03` or `after > 0.055 * np.ptp(points, axis=0).max()`).
    - **Returned dict keys & shapes (unbatched `float32`)**:
      - `expression.coefficients`: `(383,)`
      - `identity.coefficients`: `(253,)`
      - `rotations.rotmats`: `(4, 3, 3)` (neck, head, left eye, right eye)
      - `translation.camera`: `(3,)`
      - `points`: `(729, 2)`
      - `sigma`: `(729,)`
      - `camera_to_image`: `(3, 3)`
- **CLI (`main()`)**:
  - Positional `source: Path`; optional `--output Path` (default `source.with_suffix(".npz")`), `--preview Path` (annotated first valid frame only), `--fov float` (default `60`), `--no-refine` (`store_true`).
  - Saves compressed `.npz` with `frame` shape `(M,)` and each of the 7 output keys stacked along axis 0: `(M, 383)`, `(M, 253)`, `(M, 4, 3, 3)`, `(M, 3)`, `(M, 729, 2)`, `(M, 729)`, `(M, 3, 3)` where `M` is the number of valid frames (`1 <= M <= total`).
  - Exits with `SystemExit("No face found.")` (exit code `1`) when `rows` is empty; `argparse` exits with code `2` if `source` is missing.

### 4.2 `refine.py` Interfaces & Behavioral Nuances

- **`ACTIVE`**: 98 indices (`np.r_[0:20, 100:120, 200:252, 350:358]`); the remaining 285 expression coefficients pass through unchanged from `params.onnx`.
- **`Refiner(refine=True)` statefulness**:
  - `update_identity(identity, whole)` computes an online running mean (`share = max(1 / self.count, 0.0025)`) only when `self.identity is None` or `whole` (`inside.mean() >= 0.9`).
  - `self.previous` stores `expression[ACTIVE]` from the prior valid frame to apply temporal damping (`pull[:98] = 2.75 * (self.previous - expression[ACTIVE])`).
  - Therefore, calling `estimator(img)` twice without `reset()` produces slightly different outputs on call #2 (and skips `find_face`), whereas calling `estimator.reset()` between runs restores exact initial state (`self.points = None`, `identity = None`, `previous = None`, `count = 0`).
- **`Estimator(refine=False)`**:
  - Disables `Refiner`: `identity.coefficients` is not averaged across frames, no temporal damping or iris `aim()` refinement is applied, and the returned dict contains the same 7 keys/shapes from `params.onnx` + landmarks.
  - Note: `self.points` tracking across frames still remains active until `reset()` is called.

### 4.3 Risks & Windows PowerShell 5.1 Edge Cases

1. **`pytest` `sys.path` resolution**: Running `.venv\Scripts\pytest.exe` directly on Windows may not include the workspace root (`.`) on `sys.path` unless `pyproject.toml`/`pytest.ini` sets `pythonpath = ["."]` (pytest >= 7), `tests/conftest.py` adds the repo root to `sys.path`, or tests run via `.venv\Scripts\python.exe -m pytest -v`. Using `conftest.py` (or `pyproject.toml`) ensures both `.venv\Scripts\pytest.exe -v` (from `openspec/config.yaml`) and `python -m pytest` resolve `import predict` and `import refine`.
2. **PowerShell 5.1 syntax & execution policy**: Do not use `&&`/`||` chaining or assume `.venv\Scripts\Activate.ps1` can run under `Restricted` policy. Invoke `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe` directly.
3. **`cv2.VideoWriter` codec & Windows file locking**: `cv2.VideoWriter_fourcc(*"mp4v")` works with bundled `opencv-python>=4.8` wheels without external OpenH264 DLLs, but tests must assert `writer.isOpened()`, call `writer.release()` before reopening, and run inside `tmp_path` to avoid polluting the repo root or hitting Windows file-lock errors.
4. **Upstream code immutability**: `predict.py` and `refine.py` are downloaded from Hugging Face; tests should validate them as-is without modifying upstream inference code.
5. **CLI side effects**: Running `python predict.py example.jpg` without `--output` creates `example.npz` beside `example.jpg`. CLI tests should pass explicit `--output` and `--preview` paths in `tmp_path` (or copy inputs to `tmp_path`) so workspace root stays clean.
6. **Model load time**: Each `Estimator()` loads ~38 MB of ONNX models (~0.2–1 s). Sharing module/session-scoped `Estimator` fixtures (calling `reset()` before each test) keeps suite execution fast while testing both `refine=True` and `refine=False`.
