# Technical Design: `webcam-web-interface`

## 1. Technical Approach
Implement Option 1 (FastAPI + WebSocket) over unmodified `predict.Estimator` and `refine.Refiner`, paired with an accessible dark-mode HTML/CSS/JS `<video>` + `<canvas>` UI and architecture docs covering Option 1 and Option 2 (`onnxruntime-web`). Per-connection `asyncio.Lock` serializes `asyncio.to_thread` inference and commands; client `inFlight` lockstep prevents frame queueing.

## 2. Architecture Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Dependency isolation | `requirements-web.txt` (`fastapi>=0.115`, `uvicorn[standard]>=0.30`, `httpx>=0.27`) installed into `.venv` via `uv pip install` | Keeps upstream `requirements.txt` and `gnm-v4-lite-testing` intact. |
| State & thread safety | Per-connection `Estimator(refine=True)` + `asyncio.Lock` around `asyncio.to_thread` and commands | Prevents races on mutable `Estimator`/`Refiner` state without editing `predict.py`. |
| Dynamic `refine` toggle | Cache `cached_refiner = estimator.refiner`; set `None` on disable, `cached_refiner.reset()` before restore | Avoids ~90 MB ONNX reallocation and stale identity/damping state. |
| Backpressure | Client `inFlight` flag sends JPEG (`0.75`) only after prior `result` or `error` | Prevents server queues and lag on ~82 ms CPU inference. |
| Accessible UI | Semantic `<main>`, `<button type="button">`, `<label for>`, `aria-live="polite"` banner, `color-scheme: dark`, `:focus-visible`, `>=24px` targets | Ensures keyboard/screen-reader accessibility and dark-mode fidelity. |

## 3. Data Flow

```mermaid
sequenceDiagram
    participant UI as Browser (video + canvas)
    participant WS as FastAPI WS /ws/track
    participant Est as Estimator + Refiner (Thread)

    UI->>WS: Connect WebSocket
    WS->>Est: Init Estimator(refine=True), cache refiner
    loop While camera active and !inFlight
        UI->>UI: inFlight = true; encode JPEG (q=0.75)
        UI->>WS: Binary JPEG frame
        WS->>WS: Acquire per-connection asyncio.Lock
        WS->>Est: to_thread(imdecode + estimator(bgr, camera_matrix(w, h, fov)))
        alt Invalid image bytes
            WS-->>UI: {"type": "error", "message": "Invalid image frame"}
        else Decoded frame
            Est-->>WS: result dict or None
            WS-->>UI: {"type": "result", "found": bool, ...}
        end
        UI->>UI: inFlight = false; draw landmarks + 3D axes + HUD
    end
    UI->>WS: {"type": "reset"} or {"type": "config", "fov", "refine"}
    WS->>WS: Acquire Lock -> reset() or swap/reset cached_refiner
    WS-->>UI: {"type": "reset_ack"} or {"type": "config_ack", "fov", "refine"}
```

## 4. File Changes

| File | Action | Purpose |
|---|---|---|
| `requirements-web.txt` | Create | `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `httpx>=0.27`. |
| `web/server.py` | Create | FastAPI app (`GET /`, `/static`, `GET /health`, `WS /ws/track`). |
| `web/static/index.html` | Create | Semantic layout, `<video>`/`<canvas>`, controls, `aria-live="polite"` HUD. |
| `web/static/styles.css` | Create | Responsive dark UI (`color-scheme: dark`), focus rings, mirror CSS. |
| `web/static/app.js` | Create | `getUserMedia`, lockstep JPEG loop, 729-point & 3D pose (`rotmats[0] @ rotmats[1]` + `translation`). |
| `docs/webcam-web-architecture.md` | Create | Option 1 & Option 2 design, constraints, comparison table. |
| `tests/test_web_interface.py` | Create | FastAPI `TestClient` HTTP + WebSocket suite. |

Upstream `predict.py`, `refine.py`, `config.json`, `requirements.txt`, `example.jpg`, binaries, and `tests/test_quickstart.py` stay untouched.

## 5. Interfaces & Contracts

- **HTTP & WebSocket (`web/server.py`)**:
  - `GET /` -> `web/static/index.html`; `GET /static/*` -> static files; `GET /health` -> `{"status": "ok"}`.
  - `WS /ws/track` Client -> Server: binary JPEG; `{"type": "reset"}`; `{"type": "config", "fov"?: number, "refine"?: boolean}`.
  - `WS /ws/track` Server -> Client:
    - `{"type": "result", "found": bool, "width": int, "height": int, "fov": float, "refine": bool, "latency_ms": float, "points"?: float[729][2], "rotmats"?: float[4][3][3], "translation"?: float[3]}`
    - `{"type": "reset_ack"}`
    - `{"type": "config_ack", "fov": float, "refine": bool}`
    - `{"type": "error", "message": string}` (keeps socket open).
- **UI Controls & HUD (`web/static/*`)**:
  - Controls: `Start/Stop Camera`, `Reset Tracker`, `Refine` toggle, `Mirror` toggle, `FoV` input.
  - HUD: `FPS`, `latency`, `face`, `connection`.
  - `getUserMedia` rejection/missing camera: resets controls to stopped state and shows a visible `aria-live="polite"` error banner.
- **Documentation (`docs/webcam-web-architecture.md`)**:
  - **Option 1**: PowerShell run command, `/health`, `WS /ws/track`, binary JPEG + JSON (`result`, `reset`, `reset_ack`, `config`, `config_ack`, `error`) schemas, `inFlight` lockstep backpressure, per-connection `Estimator` serialization, dynamic `refine`/`fov`, and `localhost`/`127.0.0.1` vs HTTPS secure-context notes.
  - **Option 2**: `face_detector.onnx` (`[1, 3, 640, 640]` letterbox), `landmarks.onnx`, `landmarks_fp16.onnx` (WebGPU), `params.onnx`, Canvas `448x448` affine crop, `refine.py` JS/TS porting surface, `Cross-Origin-Opener-Policy: same-origin` & `Cross-Origin-Embedder-Policy: require-corp` (`SharedArrayBuffer`) for multi-threaded WASM vs WebGPU.
  - **Comparison Table**: Side-by-side across `latency`, `parity`, `scaling`, `privacy`, and `effort`.

## 6. Testing Strategy

- **`tests/test_web_interface.py` (`TestClient`)**:
  1. `GET /` (`200` HTML) and `GET /health` (`{"status": "ok"}`).
  2. `WS /ws/track` on `example.jpg`: `type == "result"`, `found is True`, positive `width`/`height`, `latency_ms >= 0`, boolean `refine`, 729 `points`, `(4, 3, 3)` `rotmats`, 3-element `translation`.
  3. `{"type": "reset"}` -> `{"type": "reset_ack"}`; `{"type": "config", "refine": false, "fov": 50}` -> `{"type": "config_ack", "fov": 50.0, "refine": false}`; verify `refine is False` on subsequent frame, then re-enable `refine: true` -> `config_ack` and valid `refine is True` frame.
  4. Blank black JPEG -> `found is False`.
  5. Corrupt bytes -> `{"type": "error", "message": "Invalid image frame"}` with socket remaining open for a valid `example.jpg` follow-up.
- **Regression**: `.venv\Scripts\pytest.exe -v` runs `tests/test_quickstart.py` and `tests/test_web_interface.py`.

## 7. Migration & Rollout

Install deps via `uv pip install --python .venv\Scripts\python.exe -r requirements-web.txt` and start `.venv\Scripts\uvicorn.exe web.server:app --host 127.0.0.1 --port 8000`. Rollback deletes the 7 added files without affecting upstream files.
