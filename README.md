# GNM v4 Lite — Live Webcam Tracker

Real-time **729-point facial landmark**, **3D head/eye pose**, and **GNM Head v4** tracking over a live webcam feed in your browser, powered by [`sayakaaiart/gnm-v4-lite`](https://huggingface.co/sayakaaiart/gnm-v4-lite) with **CUDA / DirectML FP16 GPU acceleration**, **configurable One-Euro low-pass stabilization**, and a **~67 KB shareable repository** that downloads required model weights on demand.

## Features

- **GPU-Accelerated Inference (`landmarks_fp16.onnx`)**: Automatically runs `landmarks_fp16.onnx` via `CUDAExecutionProvider` (NVIDIA) or `DmlExecutionProvider` (AMD / Intel / NVIDIA) with clean fallback to FP32 `landmarks.onnx` on CPU, leaving upstream `predict.py` and `refine.py` untouched.
- **Browser Webcam UI & 3D Overlay**: Captures webcam video via `getUserMedia`, streams frames over a serialized FastAPI WebSocket (`/ws/track`) with 1-frame-ahead pipelining, and renders batched 729-point landmarks plus 3D head-pose axes.
- **Configurable Best-Quality Defaults**: Defaults to `1280x720`, `92%` JPEG quality, Refiner enabled, and pipelined capture, with live resolution/quality sliders in the sidebar.
- **Selective One-Euro Low-Pass Filter**: Stabilizes critical anatomical landmark groups (`eyes`, `iris`, `lips_inner`, `lips_outer` by default — 122 pts) and SVD-projected `SO(3)` head/eye rotations, with live cutoff/`beta` sliders (`beta = 0` for pure fixed low-pass) and gold highlighting for interactive tuning.
- **Turnkey Windows Configurator (`configure.bat`)**: Provisions `.venv`, installs dependencies, and downloads `sayakaaiart/gnm-v4-lite` directly from Hugging Face — no global `git`, `git-lfs`, or `hf` CLI needed.

## Benchmark (20 Warm Frames, `example.jpg`, Refiner Enabled)

| Backend | Provider | Landmark Model | Median Latency | Throughput |
|---|---|---|---|---|
| CPU | `CPUExecutionProvider` | `landmarks.onnx` (FP32) | 97.70 ms | 10.2 FPS |
| NVIDIA RTX 3060 | `CUDAExecutionProvider` | `landmarks_fp16.onnx` (FP16) | **17.64 ms** | **56.7 FPS** (~5.5x faster) |

## Quick Start (Windows)

**Prerequisites**: Python 3.11+ (or [`uv`](https://docs.astral.sh/uv/)).

1. **Configure & download model assets** (interactive wizard — auto-detects NVIDIA GPUs):
   ```powershell
   .\configure.bat
   ```
   Or configure non-interactively:
   ```powershell
   .\configure.bat --cuda --no-launch   # NVIDIA CUDA GPU (onnxruntime-gpu + cuDNN)
   .\configure.bat --dml  --no-launch   # Windows DirectML GPU (AMD / Intel / NVIDIA)
   .\configure.bat --cpu  --no-launch   # CPU-only (smallest download)
   .\configure.bat --check              # Verify existing setup, models, and backend
   ```
2. **Launch the webcam server**:
   ```powershell
   .\run_webcam.bat
   ```
   Pass a custom port if needed (e.g., `.\run_webcam.bat 8080`).
3. Open **`http://127.0.0.1:8000`** (or `http://localhost:8000`) and click **Start Camera**.

> **Note**: Browsers restrict `navigator.mediaDevices.getUserMedia` to secure contexts (`http://localhost`, `http://127.0.0.1`, or `https://`). Plain LAN HTTP IPs are blocked by browsers.

## UI Controls & Low-Pass Stabilization

- **Camera & Pipeline**: `Start/Stop Camera`, `Reset Tracker`, `Refine pose & identity`, `Pipeline capture ahead`, `Mirror preview`, `Capture Resolution` (`1280x720`, `640x480`, `480x360`, `320x240`), `JPEG Quality` (`50%`–`95%`), and `Diagonal FoV` (`20°`–`120°`).
- **Stabilization (One-Euro Filter)**:
  - `Min Cutoff (Hz)`: stillness smoothing (`0.2`–`10.0 Hz`, default `1.5 Hz`).
  - `Speed Slope (Beta)`: velocity adaptation (`0.000` = fixed first-order low-pass; default `0.020`).
  - `Deriv. Cutoff (Hz)`: derivative smoothing (`0.5`–`5.0 Hz`, default `1.0 Hz`).
  - **Critical Point Groups**: `eyes` (34), `iris` (16), `lips_inner` (26), `lips_outer` (46), `eye_surround` (86), `mouth_inner` (66), `ears` (30), `face_base` (425) partitioned from `geometry.npz` `trust` tiers.

## Running Tests & Upstream CLI

```powershell
# Run full test suite (Quick Start + WebSocket + GPU fallback + stabilizer)
.\.venv\Scripts\pytest.exe -v

# Upstream single-image / video CLI (downloaded by configure.bat)
.\.venv\Scripts\python.exe predict.py example.jpg --preview landmarks.png
```

## Architecture & Documentation

- [docs/webcam-web-architecture.md](docs/webcam-web-architecture.md) — Detailed documentation of **Option 1** (implemented FastAPI + WebSocket + `FastEstimator` + `LandmarkStabilizer`), **Option 2** (reference 100% client-side `onnxruntime-web` architecture & `face_detector.onnx` `[1, 3, 640, 640]` constraints), and a side-by-side comparison.
- `openspec/` — Spec-Driven Development (`OpenSpec`) specs and archived change records.

## License & Attribution

- Repository wrapper, web interface, and stabilizer code are licensed under **Apache-2.0** (see [LICENSE](LICENSE)).
- Core tracking models and inference scripts come from [`sayakaaiart/gnm-v4-lite`](https://huggingface.co/sayakaaiart/gnm-v4-lite) (Apache-2.0), built around Google's [GNM Head v4 / GLR v4 / GMR v4](https://huggingface.co/google/gnm-v4) and YuNet (`face_detector.onnx`). Model weights and upstream notices are fetched at setup time by `configure.bat` and excluded from Git via [.gitignore](.gitignore).
