# Tasks: Webcam Web Interface (`webcam-web-interface`)

## Review Workload Forecast

| Field | Value |
|-------|-------|
| Estimated changed lines | ~500–650 lines (`web/`, `docs/`, `tests/`, `requirements-web.txt`) |
| 400-line budget risk | High |
| Chained PRs recommended | Yes |
| Suggested split | PR 1: `requirements-web.txt` + `web/server.py` + tests; PR 2: `web/static/*`; PR 3: `docs/webcam-web-architecture.md` |
| Delivery strategy | exception-ok |
| Chain strategy | size-exception |

Decision needed before apply: No
Chained PRs recommended: Yes
Chain strategy: size-exception
400-line budget risk: High

### Suggested Work Units

| Unit | Goal | Likely PR | Notes |
|------|------|-----------|-------|
| 1 | Backend + tests | PR 1 | `requirements-web.txt`, `web/server.py`, `tests/test_web_interface.py` |
| 2 | Browser frontend | PR 2 | `web/static/{index.html,styles.css,app.js}` (depends on PR 1) |
| 3 | Architecture docs | PR 3 | `docs/webcam-web-architecture.md` (independent) |

## Phase 1: Dependencies & Backend

- [x] 1.1 Create `requirements-web.txt` (`fastapi>=0.115`, `uvicorn[standard]>=0.30`, `httpx>=0.27`) and install into `.venv` via `uv pip install --python .venv\Scripts\python.exe -r requirements-web.txt`.
- [x] 1.2 Create `web/server.py` serving `GET /` (`web/static/index.html`), `/static`, and `GET /health` (`{"status": "ok"}`).
- [x] 1.3 Implement `WS /ws/track` in `web/server.py` with per-connection `Estimator(refine=True)`, `cached_refiner`, `asyncio.Lock` over `asyncio.to_thread`, `reset_ack`, `config_ack` (`fov`, `refine`), and `error` JSON on invalid image bytes while keeping the socket open.

## Phase 2: Browser Frontend

- [x] 2.1 Create `web/static/index.html` with semantic `<video>`/`<canvas>` stage, `Start/Stop Camera`, `Reset Tracker`, `Refine`, `Mirror`, `FoV` controls, `FPS`/`latency`/`face`/`connection` HUD, and `aria-live="polite"` error banner.
- [x] 2.2 Create `web/static/styles.css` with responsive dark mode (`color-scheme: dark`), `:focus-visible` rings, `>=24px` interactive targets, and mirror transform styling.
- [x] 2.3 Create `web/static/app.js` implementing `getUserMedia` capture with rejection recovery, lockstep `inFlight` JPEG streaming (`0.75`), 729-point and 3D head-pose axis `<canvas>` overlay, and live HUD updates.

## Phase 3: Architecture Documentation

- [x] 3.1 Create `docs/webcam-web-architecture.md` documenting Option 1 (PowerShell run command, `/health`, `WS /ws/track` schemas, `inFlight` gating, per-connection `Estimator` lock, `localhost`/`127.0.0.1` vs HTTPS).
- [x] 3.2 Document Option 2 (`onnxruntime-web`, `face_detector.onnx` `[1, 3, 640, 640]` letterbox, Canvas `448x448` affine crop, `refine.py` TS port, COOP/COEP `SharedArrayBuffer` headers vs WebGPU `landmarks_fp16.onnx`, `params.onnx`) and a 5-dimension comparison table (`latency`, `parity`, `scaling`, `privacy`, `effort`).

## Phase 4: Testing & Verification

- [x] 4.1 Create `tests/test_web_interface.py` using FastAPI `TestClient` to verify `GET /`, `GET /health`, valid `example.jpg` tracking payload, `reset`/`config` (`refine: false`/`true`, `fov: 50`), blank frame `found: false`, and corrupt bytes `error` resilience.
- [x] 4.2 Verify upstream files (`predict.py`, `refine.py`, `requirements.txt`, `config.json`, model binaries) are unmodified and run `.venv\Scripts\pytest.exe -v` confirming `tests/test_quickstart.py` and `tests/test_web_interface.py` pass.
