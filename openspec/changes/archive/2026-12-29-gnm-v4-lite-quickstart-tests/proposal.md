# Proposal: `gnm-v4-lite-quickstart-tests`

## Intent
Download `sayakaaiart/gnm-v4-lite`, provision an isolated `.venv` via `uv`, and verify the full Quick Start workflow (CLI image/video inference, preview output, `--no-refine`, Python `Estimator` API, `reset()`, and negative no-face handling) via an automated `pytest` suite.

## Scope
### In Scope
- Download `sayakaaiart/gnm-v4-lite` files into `D:\AICode\LuisMonster\gnm-lite` via `hf`.
- Provision `.venv` via `uv` with `requirements.txt` and `pytest`.
- Implement a `pytest` suite covering CLI inference (`example.jpg`, synthesized `clip.mp4`, `--preview`, `--no-refine`, `--output`), Python `Estimator` API contracts, `reset()` determinism, and negative no-face handling.
- Ensure `.venv\Scripts\pytest.exe -v` runs cleanly in Windows PowerShell 5.1.

### Out of Scope
- Modifying upstream `predict.py`, `refine.py`, `config.json`, or model weights.
- GPU/DirectML providers or `landmarks_fp16.onnx` benchmarking.
- CI/CD workflows or committing binary model weights to git.

## Capabilities
### New Capabilities
- `gnm-v4-lite-testing`: End-to-end Quick Start verification for `sayakaaiart/gnm-v4-lite` covering model/asset acquisition, `.venv` setup, CLI image/video inference, Python `Estimator` API contracts, `reset()`, `--no-refine`, and negative no-face handling.

### Modified Capabilities
- None

## Approach
1. Run `hf download sayakaaiart/gnm-v4-lite --local-dir .` to place model assets and scripts in the workspace root.
2. Create `.venv` with `uv venv .venv --python 3.11` and install `requirements.txt` plus `pytest` using `uv pip install`.
3. Add `tests/conftest.py` (repo-root `sys.path` setup, shared `Estimator` fixtures, deterministic `clip.mp4` fixture in `tmp_path`) and `tests/test_quickstart.py`.
4. Verify all tests pass via `.venv\Scripts\pytest.exe -v`.

## Affected Areas
- Workspace root: downloaded `sayakaaiart/gnm-v4-lite` files and `.venv/`.
- New test suite: `tests/conftest.py`, `tests/test_quickstart.py`.

## Risks
- **Missing upstream `clip.mp4`**: Synthesize a deterministic multi-frame MP4 from `example.jpg` in `tmp_path` via `cv2.VideoWriter`.
- **Windows path/file-lock quirks**: Configure `sys.path` in `conftest.py`, release `VideoWriter` handles before reading, and isolate CLI outputs in `tmp_path`.
- **PowerShell 5.1 policy**: Invoke `.venv\Scripts\python.exe` and `.venv\Scripts\pytest.exe` directly instead of `Activate.ps1`.

## Rollback Plan
Delete `.venv/`, `tests/`, and downloaded Hugging Face files while preserving `.atl/` and `openspec/` to restore the clean workspace.

## Dependencies
- Network access to Hugging Face (`hf download`) and PyPI (`uv pip install`).
- Local toolchain: `hf` 1.33.0, `uv` 0.10.12, Python 3.11.4.

## Success Criteria
- Upstream files and `.venv` are provisioned without altering `predict.py` or `refine.py`.
- `.venv\Scripts\pytest.exe -v` passes all CLI, Python API, `reset()`, `--no-refine`, and no-face negative tests in Windows PowerShell 5.1.
