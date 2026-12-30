# webcam-architecture-docs Specification

## Purpose

Document the implemented Option 1 (FastAPI + WebSocket) architecture and the alternative Option 2 (100% client-side ONNX Runtime Web) architecture, runtime constraints, and engineering tradeoffs in `docs/webcam-web-architecture.md`.

## Requirements

### Requirement: Option 1 Architecture Documentation

`docs/webcam-web-architecture.md` MUST completely document the Option 1 FastAPI + WebSocket design and operating behavior.

#### Scenario: Option 1 server, protocol, and concurrency details are documented

- GIVEN a developer reads `docs/webcam-web-architecture.md`
- WHEN inspecting the Option 1 section
- THEN it MUST specify the Windows PowerShell run command for `web.server:app`, the `/health` and `WS /ws/track` endpoints, and the binary JPEG plus JSON (`result`, `reset`, `reset_ack`, `config`, `config_ack`, `error`) message schemas
- AND it MUST explain client-side lockstep backpressure (`inFlight` gating), per-connection `Estimator` isolation with serialized `asyncio.to_thread` execution, and dynamic `refine` / `fov` updates.

#### Scenario: Localhost secure-context constraint is noted

- GIVEN browser `getUserMedia` requires a secure context
- WHEN consulting the Option 1 deployment notes
- THEN the document SHOULD note `localhost` / `127.0.0.1` local usage and HTTPS requirements for non-local origins.

### Requirement: Option 2 Architecture Documentation

`docs/webcam-web-architecture.md` MUST document the 100% client-side `onnxruntime-web` architecture, model constraints, and browser runtime requirements without requiring Option 2 implementation.

#### Scenario: Model constraints and porting surface are specified

- GIVEN a developer evaluates migrating inference to the browser
- WHEN inspecting the Option 2 section
- THEN it MUST map all ONNX model assets (`face_detector.onnx`, `landmarks.onnx`, `landmarks_fp16.onnx`, `params.onnx`) and explicitly state `face_detector.onnx` has a fixed `[1, 3, 640, 640]` input constraint requiring letterboxed 640x640 preprocessing
- AND it MUST identify the Canvas `448x448` affine crop transformation and the `refine.py` temporal smoothing/filtering logic as the required JS/TS porting surface.

#### Scenario: WASM threading and WebGPU execution tradeoffs are documented

- GIVEN browser execution backend choices in `onnxruntime-web`
- WHEN reading the runtime requirements for Option 2
- THEN the document MUST explain why multi-threaded WASM requires `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers (`SharedArrayBuffer`)
- AND it MUST contrast WASM execution with WebGPU execution using `landmarks_fp16.onnx`.

### Requirement: Side-by-Side Option Comparison Table

`docs/webcam-web-architecture.md` MUST include a structured comparison table contrasting Option 1 and Option 2 across key architectural criteria.

#### Scenario: Comparison table covers all required dimensions

- GIVEN the Option 1 vs Option 2 comparison section in `docs/webcam-web-architecture.md`
- WHEN reviewing the Markdown table
- THEN it MUST compare Option 1 and Option 2 side by side across `latency`, `parity` (numerical/behavioral fidelity to `predict.py`/`refine.py`), `scaling`, `privacy`, and implementation `effort`.
