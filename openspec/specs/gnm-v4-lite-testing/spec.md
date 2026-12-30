# gnm-v4-lite-testing Specification

## Purpose

Verify the end-to-end Quick Start workflow for `sayakaaiart/gnm-v4-lite` on Windows PowerShell 5.1, covering asset acquisition, `.venv` setup, CLI and Python `Estimator` inference, unrefined mode, video/reset behavior, and negative edge cases.

## Requirements

### Requirement: Model and Asset Acquisition

The workspace MUST contain unmodified `sayakaaiart/gnm-v4-lite` scripts, configuration, sample image, and binary ONNX weights without Git LFS pointer stubs.

#### Scenario: Core assets and real binary weights are present

- GIVEN `sayakaaiart/gnm-v4-lite` is downloaded into the workspace root
- WHEN inspecting `predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, and `.onnx` model files
- THEN all files MUST exist, upstream scripts MUST remain unmodified, and binary weights MUST NOT start with `version https://git-lfs.github.com/spec/v1`.

### Requirement: Virtual Environment and Dependency Provisioning

An isolated `.venv` SHALL include `numpy>=1.24`, `opencv-python>=4.8`, `onnxruntime>=1.17`, and `pytest`, runnable directly via `.venv\Scripts\pytest.exe -v` in Windows PowerShell 5.1.

#### Scenario: Direct pytest invocation and dependency versions

- GIVEN `.venv` is provisioned from `requirements.txt` plus `pytest`
- WHEN executing `.venv\Scripts\pytest.exe -v` from the workspace root
- THEN `pytest` MUST exit 0 and verify `numpy>=1.24`, `opencv-python>=4.8`, and `onnxruntime>=1.17` are importable.

### Requirement: CLI Image Prediction

`predict.py` MUST run single-image inference with `--preview` and `--output`, exiting 0 and writing a valid preview PNG and compressed `.npz` containing `frame` and all 7 result arrays.

#### Scenario: Single-image CLI inference writes preview and compressed npz

- GIVEN `example.jpg` and a temporary output directory
- WHEN running `.venv\Scripts\python.exe predict.py example.jpg --preview <preview.png> --output <out.npz>`
- THEN the command MUST exit 0, `<preview.png>` MUST decode as a non-empty PNG, and compressed `<out.npz>` MUST contain `frame` and all 7 finite result arrays.

### Requirement: Python Estimator API Contract

`Estimator()(image)` on a valid face image MUST return a dict with all 7 finite arrays at exact shapes and valid rotation matrices (`R^T R ≈ I`, `det(R) ≈ 1`).

#### Scenario: Estimator returns valid structured outputs

- GIVEN an initialized `Estimator()` and `example.jpg` loaded as an image array
- WHEN calling `estimator(image)`
- THEN the result MUST be a `dict` with finite arrays: `expression.coefficients` `(383,)`, `identity.coefficients` `(253,)`, `rotations.rotmats` `(4, 3, 3)`, `translation.camera` `(3,)`, `points` `(729, 2)`, `sigma` `(729,)`, and `camera_to_image` `(3, 3)`
- AND every rotation matrix `R` in `rotations.rotmats` MUST satisfy `R^T R ≈ I` and `det(R) ≈ 1`.

### Requirement: Unrefined Inference Mode

`Estimator(refine=False)` and CLI `--no-refine` MUST execute without refiner state and produce valid finite outputs with expected shapes.

#### Scenario: Python and CLI unrefined inference

- GIVEN `example.jpg`
- WHEN calling `Estimator(refine=False)(image)` and running `predict.py example.jpg --no-refine --output <out.npz>`
- THEN both MUST succeed without refiner state and emit all 7 finite arrays with expected shapes.

### Requirement: Video Clip CLI Prediction and State Reset

`predict.py` MUST process a synthesized multi-frame MP4 into stacked `(M, ...)` arrays, and `estimator.reset()` MUST clear tracking and refiner state for reproducible repeated inference.

#### Scenario: Multi-frame video CLI prediction

- GIVEN a synthesized `M`-frame MP4 `clip.mp4`
- WHEN running `predict.py clip.mp4 --output clip.npz`
- THEN it MUST exit 0 and `clip.npz` MUST contain `frame` and all 7 result arrays with leading dimension `M`.

#### Scenario: Estimator reset restores initial inference state

- GIVEN an `Estimator` instance run on `example.jpg`
- WHEN calling `estimator.reset()` and re-running `estimator(image)`
- THEN the post-reset outputs MUST deterministically match a fresh `Estimator()(image)` call.

### Requirement: Negative and Edge-Case Handling

`Estimator` and `predict.py` MUST reject blank or missing inputs safely rather than returning fabricated predictions.

#### Scenario: Blank image in Python API returns None

- GIVEN a blank image containing no face
- WHEN calling `estimator(blank_image)`
- THEN it MUST return `None`.

#### Scenario: CLI fails on blank image or missing source

- GIVEN a blank image path and a missing file path
- WHEN running `predict.py` on each path
- THEN both invocations MUST exit with a non-zero status code.
