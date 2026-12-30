# browser-onnx-pipeline Specification

## Purpose

Run client-side face detection, 729-point landmarks, and GNM v4 parameter inference in a dedicated Web Worker using ONNX Runtime Web, Hugging Face CDN assets, and Cache API persistence.

## Requirements

### Requirement: Model Acquisition and Cache API Persistence

`modelCache.ts` MUST fetch assets from `https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/main/` with streaming progress, cache them in `gnm-v4-lite-v1`, honor optional `/models/` overrides, and lazy-fetch `landmarks.onnx` only when WASM is needed.

#### Scenario: Cache miss streams progress and stores in Cache API

- GIVEN `gnm-v4-lite-v1` lacks an asset and no `/models/` override exists
- WHEN fetching `face_detector.onnx`, `landmarks_fp16.onnx`, `params.onnx`, or `geometry.npz`
- THEN `modelCache.ts` MUST stream chunks against `Content-Length` for progress events and persist the `Response` in `gnm-v4-lite-v1`.

#### Scenario: Cache hit, cache clear, and local override

- GIVEN cached entries in `gnm-v4-lite-v1` or local files under `/models/`
- WHEN loading assets or clicking Clear Cache
- THEN `/models/` MUST override remote fetches when present, cache hits MUST skip network requests, and Clear Cache MUST delete `gnm-v4-lite-v1`.

#### Scenario: Lazy-fetch of FP32 landmarks

- GIVEN WebGPU passes warmup using `landmarks_fp16.onnx`
- WHEN running in `Auto` or `WebGPU` mode
- THEN `landmarks.onnx` MUST NOT be fetched unless WebGPU is unavailable, warmup fails, or `WASM` is selected.

### Requirement: YuNet 640x640 Face Detection and NMS

The detector MUST letterbox frames to `640x640` NCHW `float32` BGR (`0..255`), decode strides `8/16/32`, apply NMS (`score >= 0.7`, `nms = 0.3`), and expand the top box edge by `bh * 0.12`.

#### Scenario: Face detection and box expansion

- GIVEN a frame with a detectable face
- WHEN running `face_detector.onnx` at `[1, 3, 640, 640]`
- THEN preprocessing MUST place the scaled frame top-left in zero-padded `640x640` BGR `0..255` float planes
- AND stride `8/16/32` decode + NMS (`score >= 0.7`, `nms = 0.3`) MUST pick `max(bw * bh * score)` and expand top `y1` by `bh * 0.12`.

#### Scenario: No face meets threshold

- GIVEN a frame where all decoded scores are `< 0.7`
- WHEN detection completes
- THEN the pipeline MUST return `null` without running landmark or parameter models.

### Requirement: 448x448 Landmark Extraction, Quality Gate, and Params WASM

The pipeline MUST extract `448x448` affine crops (`side = max(high - low) * 1.2`) as `uint8` NHWC RGB, inverse-map coordinates, enforce 2-pass initial acquisition and quality gating, and run `params.onnx` on WASM.

#### Scenario: Two-pass acquisition and valid parameter inference

- GIVEN `points === null` and a valid face box
- WHEN extracting landmarks and running `params.onnx` on WASM with `camera_to_image`
- THEN pass 1 MUST crop from the detector box and pass 2 MUST re-crop from pass-1 points, inverse-mapping via `p / scale + origin`
- AND when `size >= 48`, `median(sigma) <= 0.018`, and `inside >= 0.35`, `params.onnx` MUST emit finite outputs.

#### Scenario: Quality gate rejection

- GIVEN inverse-mapped points failing `size >= 48`, `median(sigma) <= 0.018`, or `inside >= 0.35`
- WHEN evaluating quality
- THEN the frame MUST be rejected (`found: false`) and `points` reset to `null`.

### Requirement: WebGPU Probe, Warmup, and WASM Fallback

The pipeline MUST probe `navigator.gpu` and run a warmup on `landmarks_fp16.onnx` (`webgpu`), falling back automatically to `landmarks.onnx` (`wasm`) on failure.

#### Scenario: WebGPU failure falls back to WASM

- GIVEN `Auto` mode where `navigator.gpu`, `landmarks_fp16.onnx` session init, or warmup `run()` fails
- WHEN initializing landmarks
- THEN the worker MUST catch the error, lazy-fetch `landmarks.onnx`, initialize `wasm`, and report backend `wasm`.

### Requirement: Dedicated Web Worker Scheduling and Conflation

Inference MUST run in a module Web Worker accepting transferable `ImageBitmap` frames, closing bitmaps after draw, and conflating queued frames to latest-only.

#### Scenario: Latest-frame conflation and bitmap cleanup

- GIVEN an inference run is already in-flight
- WHEN newer `ImageBitmap` frames arrive
- THEN at most one pending frame MUST be kept (closing superseded `ImageBitmap`s via `bitmap.close()`), and each drawn `ImageBitmap` MUST be closed immediately.
