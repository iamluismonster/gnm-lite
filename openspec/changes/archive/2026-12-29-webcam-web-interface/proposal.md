# Proposal: `webcam-web-interface`

## Intent
Provide a live browser webcam tracking interface over `sayakaaiart/gnm-v4-lite` using a local FastAPI + WebSocket backend (Option 1), while documenting both Option 1 and Option 2 (100% client-side ONNX Runtime Web) architectures and tradeoffs.

## Scope
- **In Scope**:
  - `requirements-web.txt` (`fastapi`, `uvicorn[standard]`, `httpx`).
  - `web/server.py`: FastAPI static serving, `/health`, `WS /ws/track` with per-connection `Estimator`, serialized inference, dynamic `refine` toggle, `reset()`, and `fov` config.
  - `web/static/{index.html,styles.css,app.js}`: `getUserMedia` capture, lockstep JPEG WebSocket streaming, `<canvas>` landmark and 3D head-pose axis overlay, Start/Stop, Reset, Refine & Mirror toggles, live FPS/latency/status HUD.
  - `docs/webcam-web-architecture.md`: architecture, protocol, runtime constraints, and comparison for Option 1 and Option 2.
  - `tests/test_web_interface.py`: automated FastAPI `TestClient` suite.
- **Out of Scope**:
  - Implementing Option 2 client-side JS/WASM/WebGPU inference.
  - Modifying upstream `predict.py`, `refine.py`, `requirements.txt`, `config.json`, or model binaries.
  - WAN/HTTPS deployment or full 3D mesh rendering.

## Capabilities
- **New Capabilities**:
  - `webcam-web-interface`: Local FastAPI + WebSocket webcam tracking backend, browser UI overlay/controls, and `TestClient` suite.
  - `webcam-architecture-docs`: Architecture, protocol, runtime constraints, and comparison docs for Option 1 (FastAPI + WebSocket) and Option 2 (client-side ONNX Runtime Web).
- **Modified Capabilities**: None.

## Approach
`web/server.py` serves static assets and `WS /ws/track` using `predict.Estimator` without modifying upstream files. Each connection isolates one `Estimator(refine=True)`, serializes `asyncio.to_thread` calls with control commands, swaps/resets `estimator.refiner` on dynamic `refine` toggles, supports `reset()`, and updates `fov`. The client sends lockstep JPEG frames (`inFlight` gating) and renders 729 landmarks plus 3D head-pose axes on `<canvas>`.

## Affected Areas
- Added: `requirements-web.txt`, `web/server.py`, `web/static/index.html`, `web/static/styles.css`, `web/static/app.js`, `docs/webcam-web-architecture.md`, `tests/test_web_interface.py`.
- Unchanged: `predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, model binaries, existing `tests/`.

## Risks
- `Estimator` state corruption from concurrent calls — mitigated by per-connection serialization and lockstep streaming.
- `getUserMedia` blocked on non-localhost HTTP — documented for `localhost`/`127.0.0.1` usage.
- ~90 MB RAM per connection — acceptable for local sessions.

## Rollback Plan
Remove `requirements-web.txt`, `web/`, `docs/webcam-web-architecture.md`, and `tests/test_web_interface.py`; upstream files and `.venv` tests stay intact.

## Dependencies
Existing `.venv` (`numpy>=1.24`, `opencv-python>=4.8`, `onnxruntime>=1.17`, `pytest`) plus `requirements-web.txt` (`fastapi`, `uvicorn[standard]`, `httpx`).

## Success Criteria
- `web.server:app` serves the UI and tracks webcam frames with Start/Stop, Reset, Refine, Mirror, and HUD metrics.
- `.venv\Scripts\pytest.exe -v` passes existing tests and `tests/test_web_interface.py`.
- `docs/webcam-web-architecture.md` covers Option 1, Option 2, and tradeoffs.
