"""FastAPI and WebSocket server for live webcam tracking with gnm-v4-lite."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from predict import camera_matrix  # noqa: E402
from web.fast_estimator import FastEstimator  # noqa: E402
from web.stabilizer import REGION_METADATA, LandmarkStabilizer  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_FOV = 60.0

app = FastAPI(title="GNM v4 Lite Webcam Tracker")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")


def _process_frame(
    estimator: FastEstimator, stabilizer: LandmarkStabilizer, payload: bytes, fov: float
) -> dict[str, Any]:
    """Decode JPEG bytes, run FastEstimator, and apply critical-point stabilization."""
    if not payload:
        return {"type": "error", "message": "Invalid image frame"}

    arr = np.frombuffer(payload, dtype=np.uint8)
    try:
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error:
        return {"type": "error", "message": "Invalid image frame"}

    if bgr is None or bgr.size == 0:
        return {"type": "error", "message": "Invalid image frame"}

    h, w = bgr.shape[:2]
    started = time.perf_counter()
    camera = camera_matrix(w, h, fov)
    result = estimator(bgr, camera)
    if result is None:
        stabilizer.reset()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "type": "result",
            "found": False,
            "width": int(w),
            "height": int(h),
            "fov": float(fov),
            "refine": estimator.refiner is not None,
            "provider": estimator.active_provider,
            "model": estimator.landmark_model,
            "filter_enabled": stabilizer.enabled,
            "latency_ms": latency_ms,
        }

    points, rotmats, translation = stabilizer.apply(
        result["points"], result["rotations.rotmats"], result["translation.camera"]
    )
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    return {
        "type": "result",
        "found": True,
        "width": int(w),
        "height": int(h),
        "fov": float(fov),
        "refine": estimator.refiner is not None,
        "provider": estimator.active_provider,
        "model": estimator.landmark_model,
        "filter_enabled": stabilizer.enabled,
        "latency_ms": latency_ms,
        "points": points.tolist(),
        "rotmats": rotmats.tolist(),
        "translation": translation.tolist(),
    }


def _reset_estimator(estimator: FastEstimator, stabilizer: LandmarkStabilizer) -> None:
    """Reset tracking, refiner, and temporal filter state synchronously."""
    estimator.reset()
    stabilizer.reset()


def _apply_config(
    estimator: FastEstimator,
    cached_refiner: Any,
    stabilizer: LandmarkStabilizer,
    new_refine: bool | None,
    filter_cfg: dict[str, Any] | None,
) -> None:
    """Update refiner and stabilizer configuration synchronously under the connection lock."""
    if new_refine is not None:
        if new_refine:
            if estimator.refiner is None:
                cached_refiner.reset()
                estimator.refiner = cached_refiner
        else:
            estimator.refiner = None
    if filter_cfg is not None:
        stabilizer.configure(
            enabled=filter_cfg.get("enabled"),
            min_cutoff=filter_cfg.get("min_cutoff"),
            beta=filter_cfg.get("beta"),
            d_cutoff=filter_cfg.get("d_cutoff"),
            regions=filter_cfg.get("regions"),
            stabilize_pose=filter_cfg.get("stabilize_pose"),
        )


@app.get("/")
async def index() -> FileResponse:
    """Serve the webcam tracking web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {"status": "ok"}


@app.websocket("/ws/track")
async def ws_track(websocket: WebSocket) -> None:
    """Stream binary JPEG frames and JSON control commands over a single session."""
    await websocket.accept()
    device = os.getenv("GNM_DEVICE", "auto")
    estimator = await asyncio.to_thread(FastEstimator, True, device)
    cached_refiner = estimator.refiner
    stabilizer = await asyncio.to_thread(LandmarkStabilizer)
    lock = asyncio.Lock()
    fov = DEFAULT_FOV

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            frame_bytes = message.get("bytes")
            if frame_bytes is not None:
                async with lock:
                    response = await asyncio.to_thread(
                        _process_frame, estimator, stabilizer, frame_bytes, fov
                    )
                await websocket.send_json(response)
                continue

            text_payload = message.get("text")
            if text_payload is None:
                continue

            try:
                data = json.loads(text_payload)
            except (json.JSONDecodeError, TypeError):
                await websocket.send_json(
                    {"type": "error", "message": "Invalid JSON message"}
                )
                continue

            if not isinstance(data, dict):
                await websocket.send_json(
                    {"type": "error", "message": "Command payload must be a JSON object"}
                )
                continue

            cmd_type = data.get("type")
            if cmd_type == "reset":
                async with lock:
                    await asyncio.to_thread(_reset_estimator, estimator, stabilizer)
                await websocket.send_json({"type": "reset_ack"})
            elif cmd_type == "config":
                next_fov = fov
                if "fov" in data and data["fov"] is not None:
                    raw_fov = data["fov"]
                    if isinstance(raw_fov, bool) or not isinstance(raw_fov, (int, float)):
                        await websocket.send_json(
                            {"type": "error", "message": "Invalid fov value"}
                        )
                        continue
                    candidate_fov = float(raw_fov)
                    if not math.isfinite(candidate_fov) or not (1.0 <= candidate_fov < 180.0):
                        await websocket.send_json(
                            {"type": "error", "message": "fov must be between 1 and 180"}
                        )
                        continue
                    next_fov = candidate_fov

                next_refine: bool | None = None
                if "refine" in data and data["refine"] is not None:
                    if not isinstance(data["refine"], bool):
                        await websocket.send_json(
                            {"type": "error", "message": "Invalid refine value"}
                        )
                        continue
                    next_refine = data["refine"]

                filter_cfg: dict[str, Any] | None = None
                if "filter" in data and data["filter"] is not None:
                    if not isinstance(data["filter"], dict):
                        await websocket.send_json(
                            {"type": "error", "message": "filter must be a JSON object"}
                        )
                        continue
                    filter_cfg = data["filter"]

                try:
                    async with lock:
                        await asyncio.to_thread(
                            _apply_config,
                            estimator,
                            cached_refiner,
                            stabilizer,
                            next_refine,
                            filter_cfg,
                        )
                        fov = next_fov
                        active_refine = estimator.refiner is not None
                        active_fov = float(fov)
                        filter_snapshot = stabilizer.to_dict()
                        critical_indices = list(stabilizer.critical_indices)
                except ValueError as exc:
                    await websocket.send_json({"type": "error", "message": str(exc)})
                    continue

                await websocket.send_json(
                    {
                        "type": "config_ack",
                        "fov": active_fov,
                        "refine": active_refine,
                        "provider": estimator.active_provider,
                        "model": estimator.landmark_model,
                        "filter": filter_snapshot,
                        "critical_indices": critical_indices,
                        "available_regions": list(REGION_METADATA),
                    }
                )
            else:
                await websocket.send_json(
                    {"type": "error", "message": f"Unknown command: {cmd_type}"}
                )
    except WebSocketDisconnect:
        return
