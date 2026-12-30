# Design: `gnm-v4-lite-quickstart-tests`

## Technical Approach

Download `sayakaaiart/gnm-v4-lite` into `D:\AICode\LuisMonster\gnm-lite` alongside `openspec/` without modifying upstream `predict.py`, `refine.py`, `config.json`, or weights. Provision an isolated Python 3.11 `.venv` via `uv`, then add `tests/conftest.py` and `tests/test_quickstart.py` to verify downloaded assets, dependency versions, Python `Estimator` API contracts, `reset()` determinism, `refine=False` / `--no-refine`, image and synthesized-video CLI workflows, and negative edge cases under Windows PowerShell 5.1.

## Architecture Decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| Repo acquisition | `hf download sayakaaiart/gnm-v4-lite --local-dir .` | Works in non-empty workspace (`openspec/`) without `.git` conflicts or duplicate `.git/lfs` objects. |
| Python environment | `uv venv .venv --python 3.11` + `uv pip install --python .venv\Scripts\python.exe -r requirements.txt pytest` | Aligns with `openspec/config.yaml`; invoking `.venv\Scripts\*.exe` directly avoids `Activate.ps1` policy errors. |
| Import path | Prepend workspace root to `sys.path` in `tests/conftest.py` | Ensures `.venv\Scripts\pytest.exe -v` and `python -m pytest` resolve `predict` and `refine` cleanly. |
| Video test input | Synthesize `M`-frame `clip.mp4` from `example.jpg` in `tmp_path` (`mp4v`) | Repo lacks `clip.mp4`; slight per-frame pan/crop tests multi-frame tracking deterministically offline. |
| Fixture scoping | Module-scoped `Estimator(refine=True)` & `Estimator(refine=False)` calling `reset()` | Avoids reloading ONNX weights per test while restoring clean initial state before each test. |
| Workspace isolation | Isolate all test & Quick Start CLI outputs in `tmp_path` / `$env:TEMP` | Keeps workspace root aligned with `proposal.md` with no stray `.png` or `.npz` artifacts. |

## Data Flow

```mermaid
sequenceDiagram
    participant T as pytest (tests/test_quickstart.py)
    participant F as Fixtures (tests/conftest.py)
    participant P as predict.py (Estimator / CLI)
    participant FS as tmp_path / Workspace

    T->>FS: Verify assets exist & binaries lack Git LFS pointer header
    T->>T: Verify numpy>=1.24, cv2>=4.8, onnxruntime>=1.17
    F->>FS: Write M-frame clip.mp4 via cv2.VideoWriter("mp4v")
    T->>F: Request estimator / estimator_no_refine (calls reset())
    F->>P: estimator.reset()
    T->>P: estimator(example_bgr)
    P-->>T: Dict of 7 finite arrays (shapes & SO(3) checks)
    T->>P: CLI subprocess (image --preview/--output, --no-refine, clip.mp4 --output)
    P->>FS: Write preview PNG + compressed .npz in tmp_path
    T->>FS: Assert decoded PNG & .npz keys/shapes (M, ...)
    T->>P: Negative API (blank image) -> returns None
    T->>P: Negative CLI (blank image path & missing path) -> returncode != 0
```

## File Changes

| Path | Action | Purpose |
| --- | --- | --- |
| `predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, `.onnx` / `.npz` weights | Downloaded (unmodified) | Upstream `sayakaaiart/gnm-v4-lite` scripts, media, and binary model weights. |
| `.venv/` | Created | Isolated Python 3.11 runtime with `requirements.txt` dependencies and `pytest`. |
| `tests/conftest.py` | Created | `sys.path` root setup, `Estimator` fixtures with `reset()`, deterministic `clip.mp4` fixture in `tmp_path`. |
| `tests/test_quickstart.py` | Created | Asset, dependency, Python API, CLI Quick Start, `--no-refine`, `reset()`, and negative tests. |

## Interfaces & Contracts

- **Asset Gate**: `predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, and binary weights (`face_detector.onnx`, `geometry.npz`, `params.onnx`, `landmarks.onnx`) MUST exist with non-trivial size (`> 100_000` bytes for binaries), and binaries MUST NOT start with `version https://git-lfs.github.com/spec/v1`.
- **Dependency Gate**: `numpy>=1.24`, `cv2` (`opencv-python>=4.8`), and `onnxruntime>=1.17` MUST be importable and satisfy minimum versions.
- **`Estimator(refine=True|False)` Output Contract**: Returns `dict` with 7 finite NumPy arrays:
  - `expression.coefficients`: `(383,)`, `identity.coefficients`: `(253,)`
  - `rotations.rotmats`: `(4, 3, 3)` (`R.T @ R ≈ I`, `det(R) ≈ 1`), `translation.camera`: `(3,)`
  - `points`: `(729, 2)`, `sigma`: `(729,)`, `camera_to_image`: `(3, 3)`
- **CLI `.npz` Contract**: Contains `frame` `(M,)` plus the 7 output keys stacked as `(M, ...)` (`M == 1` for `example.jpg`, `M >= 1` for `clip.mp4`).
- **Negative Gate**: Blank `(480, 640, 3)` zero array returns `None` from `Estimator.__call__`; CLI invocations on a blank image path or a missing file path (`predict.py <missing_path>`) MUST exit with `returncode != 0`.

## Testing Strategy

1. **Automated Suite (`.venv\Scripts\pytest.exe -v`)**:
   - **Assets & Dependencies**: Verify all required files, non-LFS-pointer binary weights, and `numpy`/`cv2`/`onnxruntime` importability with minimum versions.
   - **Python API**: Assert all 7 keys, shapes, finite values, rotation orthonormality (`atol=1e-4`), `reset()` deterministic repeatability against a fresh `Estimator()`, and `Estimator(refine=False)` valid output.
   - **CLI (`subprocess.run` via `sys.executable`)**: Test `example.jpg --preview <tmp>/landmarks.png --output <tmp>/example.npz`, `--no-refine`, synthesized `M`-frame `clip.mp4 --output <tmp>/clip.npz`, blank-image `returncode != 0`, and missing-source `returncode != 0`.
2. **Optional Direct Quick Start Check (PowerShell 5.1)**:
   - Chain with `;` and check `$LASTEXITCODE`, writing outputs (`landmarks.png`, `clip.mp4`, `clip.npz`) to `$env:TEMP` so the workspace remains clean.

## Rollback & Workspace Hygiene

All `pytest` generated files remain under `tmp_path`, with `VideoWriter.release()` called before reopening to prevent Windows file locks. To roll back, delete `.venv/`, `tests/`, and downloaded Hugging Face files while preserving `.atl/` and `openspec/`.
