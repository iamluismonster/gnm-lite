# Tasks: gnm-v4-lite-quickstart-tests

## Review Workload Forecast

| Field | Value |
| --- | --- |
| Estimated changed lines | ~150-220 (`tests/conftest.py`, `tests/test_quickstart.py`) |
| 400-line budget risk | Low |
| Chained PRs recommended | No |
| Suggested split | Single PR |
| Delivery strategy | exception-ok |
| Chain strategy | size-exception |

Decision needed before apply: No
Chained PRs recommended: No
Chain strategy: size-exception
400-line budget risk: Low

## Phase 1: Acquisition & Environment

- [x] 1.1 Download `sayakaaiart/gnm-v4-lite` via `hf download sayakaaiart/gnm-v4-lite --local-dir .` into workspace root without modifying upstream files.
- [x] 1.2 Verify `predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, and binary weights (`face_detector.onnx`, `geometry.npz`, `params.onnx`, `landmarks.onnx`) exist (>100 KB, no Git LFS pointer header).
- [x] 1.3 Create `.venv` via `uv venv .venv --python 3.11` and install dependencies via `uv pip install --python .venv\Scripts\python.exe -r requirements.txt pytest`.

## Phase 2: Test Infrastructure

- [x] 2.1 Create `tests/conftest.py` prepending workspace root to `sys.path` and providing an `example_bgr` fixture loaded from `example.jpg`.
- [x] 2.2 Add module-scoped `Estimator(refine=True)` and `Estimator(refine=False)` fixtures wrapped by function-scoped fixtures calling `estimator.reset()`.
- [x] 2.3 Add deterministic `clip_mp4` fixture in `tmp_path` using `cv2.VideoWriter` (`mp4v`) with slight per-frame pan/crop from `example.jpg` and calling `writer.release()` before returning path.

## Phase 3: Test Suite Implementation

- [x] 3.1 Add asset and dependency tests in `tests/test_quickstart.py` verifying required files, non-LFS binary weights, and `numpy>=1.24`, `cv2>=4.8`, `onnxruntime>=1.17` versions.
- [x] 3.2 Add Python `Estimator` API test asserting `dict` with all 7 finite arrays at exact shapes and valid `SO(3)` rotation matrices (`R.T @ R ≈ I`, `det(R) ≈ 1`).
- [x] 3.3 Add `estimator.reset()` determinism test against a fresh `Estimator()(image)` call and `Estimator(refine=False)` unrefined output test.
- [x] 3.4 Add CLI `predict.py` tests via `subprocess.run` for `example.jpg` (`--preview`, `--output`), `--no-refine`, and `clip.mp4` (`--output`), validating decoded PNG and `(M, ...)` compressed `.npz` outputs in `tmp_path`.
- [x] 3.5 Add negative tests verifying blank `(480, 640, 3)` image returns `None` from `Estimator`, and blank image path / missing source path exit non-zero from `predict.py`.

## Phase 4: Execution & Verification

- [x] 4.1 Execute `.venv\Scripts\pytest.exe -v` in Windows PowerShell 5.1 and confirm all tests pass (`$LASTEXITCODE -eq 0`).
- [x] 4.2 Run direct Quick Start CLI sanity check outputting `landmarks.png` and `clip.npz` to `$env:TEMP` (`$LASTEXITCODE -eq 0`) so workspace root stays clean.
