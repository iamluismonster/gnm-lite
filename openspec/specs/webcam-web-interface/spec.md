# webcam-web-interface Specification

## Purpose

Provide a local FastAPI + WebSocket webcam tracking server and browser UI over `predict.Estimator` without altering upstream `sayakaaiart/gnm-v4-lite` files, verified via `TestClient`.

## Requirements

### Requirement: HTTP Static UI and Health Endpoint

`web/server.py` MUST serve the UI at `/` and a liveness probe at `/health`.

#### Scenario: Root returns HTML UI and health returns ok

- GIVEN `web.server:app` is running
- WHEN a client requests `GET /` and `GET /health`
- THEN `GET /` MUST return HTTP `200` `text/html` referencing the static UI
- AND `GET /health` MUST return HTTP `200` JSON `{"status": "ok"}`.

### Requirement: WebSocket Face Tracking

`WS /ws/track` SHALL isolate one `Estimator` per connection, serialize inference and control calls, and emit tracking JSON for valid JPEGs.

#### Scenario: Binary JPEG with a valid face returns tracking result

- GIVEN an active `WS /ws/track` connection
- WHEN the client sends a binary JPEG containing a face (e.g., `example.jpg`)
- THEN the server MUST return JSON with `type: "result"`, `found: true`, positive `width` and `height`, `latency_ms >= 0`, boolean `refine`, 729 2D `points`, `(4, 3, 3)` `rotmats`, and 3-element `translation`.

### Requirement: WebSocket Control Commands

`WS /ws/track` MUST support runtime `reset` and `config` JSON commands serialized with inference without dropping the session.

#### Scenario: Reset command clears estimator state

- GIVEN an active `WS /ws/track` connection after tracking frames
- WHEN the client sends `{"type": "reset"}`
- THEN the server MUST call `estimator.reset()` and reply with `{"type": "reset_ack"}`.

#### Scenario: Config command toggles refine and FoV dynamically

- GIVEN an active `WS /ws/track` connection
- WHEN the client sends `{"type": "config", "refine": false, "fov": 50}` then a valid JPEG
- THEN the server MUST reply with `{"type": "config_ack", ...}` reflecting `refine: false` and `fov: 50`
- AND subsequent frames MUST run without crashing and report `refine: false` (re-enabling `refine: true` SHALL restore refinement cleanly).

### Requirement: No-Face and Invalid-Bytes Resilience

`WS /ws/track` MUST handle blank frames and corrupt payloads gracefully while keeping the connection open.

#### Scenario: Blank JPEG returns found false

- GIVEN an active `WS /ws/track` connection
- WHEN the client sends a blank JPEG with no face
- THEN the server MUST return JSON with `type: "result"` and `found: false`.

#### Scenario: Corrupt bytes emit error and preserve session

- GIVEN an active `WS /ws/track` connection
- WHEN the client sends corrupt binary bytes followed by a valid face JPEG
- THEN the server MUST emit `{"type": "error", ...}` without closing the socket
- AND MUST return `type: "result"` for the subsequent valid JPEG.

### Requirement: Frontend Webcam UI and Lockstep Overlay

`web/static/index.html`, `styles.css`, and `app.js` MUST provide webcam capture, lockstep streaming, `<canvas>` overlay rendering, controls, and error reporting.

#### Scenario: Controls, HUD, and lockstep streaming operate cleanly

- GIVEN `/` is opened on `localhost` or `127.0.0.1`
- WHEN the user starts the camera and `getUserMedia` succeeds
- THEN the UI MUST provide Start/Stop Camera, Reset Tracker, Refine and Mirror toggles, and live FPS, latency, face, and connection HUD indicators
- AND `app.js` MUST gate frames in lockstep (`inFlight`) and draw 729 landmarks and 3D head-pose axes on `<canvas>`.

#### Scenario: Camera permission or device failure shows error banner

- GIVEN `navigator.mediaDevices.getUserMedia` rejects
- WHEN the user clicks Start Camera
- THEN the UI MUST show a visible error banner and reset controls to stopped.

### Requirement: Upstream Immutability and Regression Compatibility

Adding the web interface MUST NOT modify upstream files, and Quick Start tests MUST stay green.

#### Scenario: Upstream files stay intact and pytest passes

- GIVEN `requirements-web.txt`, `web/`, and `tests/test_web_interface.py` exist
- WHEN verifying `predict.py`, `refine.py`, `requirements.txt`, `config.json`, and model binaries and running `.venv\Scripts\pytest.exe -v`
- THEN upstream files MUST remain unchanged and both `tests/test_quickstart.py` and `tests/test_web_interface.py` MUST exit `0`.
