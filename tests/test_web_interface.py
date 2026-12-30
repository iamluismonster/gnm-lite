"""FastAPI TestClient suite for the webcam web interface."""

from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np

from web.fast_estimator import FastEstimator
from web.server import app
from web.stabilizer import LandmarkStabilizer

client = TestClient(app)


def _assert_so3_and_contract(result: dict) -> None:
    """Assert 7-key Estimator output contract and SO(3) rotation matrices."""
    expected_shapes = {
        "expression.coefficients": (383,),
        "identity.coefficients": (253,),
        "rotations.rotmats": (4, 3, 3),
        "translation.camera": (3,),
        "points": (729, 2),
        "sigma": (729,),
        "camera_to_image": (3, 3),
    }
    assert isinstance(result, dict)
    for key, shape in expected_shapes.items():
        arr = result[key]
        assert arr.shape == shape
        assert np.all(np.isfinite(arr))

    eye = np.eye(3, dtype=np.float32)
    for rot in result["rotations.rotmats"]:
        assert np.allclose(rot.T @ rot, eye, atol=1e-4)
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-4)


def test_fast_estimator_gpu_and_cpu_fallback(repo_root: Path) -> None:
    """FastEstimator activates GPU FP16 on auto and falls back to CPU FP32 on cpu."""
    bgr = cv2.imdecode(np.fromfile(repo_root / "example.jpg", np.uint8), cv2.IMREAD_COLOR)
    assert bgr is not None

    gpu_est = FastEstimator(refine=True, device="auto")
    assert gpu_est.active_provider in {"CUDAExecutionProvider", "DmlExecutionProvider"}
    assert gpu_est.landmark_model == "landmarks_fp16.onnx"
    gpu_res = gpu_est(bgr)
    assert gpu_res is not None
    _assert_so3_and_contract(gpu_res)

    cpu_est = FastEstimator(refine=True, device="cpu")
    assert cpu_est.active_provider == "CPUExecutionProvider"
    assert cpu_est.landmark_model == "landmarks.onnx"
    cpu_res = cpu_est(bgr)
    assert cpu_res is not None
    _assert_so3_and_contract(cpu_res)


def test_stabilizer_reduces_jitter_only_on_critical_points() -> None:
    """One-Euro filter attenuates jitter on selected critical points & preserves SO(3)."""
    stabilizer = LandmarkStabilizer(
        enabled=True,
        min_cutoff=1.0,
        beta=0.0,
        d_cutoff=1.0,
        regions=("eyes", "lips_inner"),
        stabilize_pose=True,
    )
    assert len(stabilizer.critical_indices) == 60  # 34 eyes + 26 inner lips
    non_critical = ~stabilizer.mask

    rng = np.random.default_rng(42)
    base_points = np.linspace(100.0, 300.0, 729 * 2, dtype=np.float32).reshape(729, 2)
    base_rot = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy()
    base_trans = np.array([0.0, 0.0, 0.6], dtype=np.float32)

    raw_crit_series = []
    filt_crit_series = []
    for step in range(30):
        noisy_pts = base_points + rng.normal(0.0, 2.0, size=(729, 2)).astype(np.float32)
        noisy_rot = base_rot + rng.normal(0.0, 0.02, size=(4, 3, 3)).astype(np.float32)
        noisy_trans = base_trans + rng.normal(0.0, 0.005, size=(3,)).astype(np.float32)

        pts_out, rot_out, trans_out = stabilizer.apply(
            noisy_pts, noisy_rot, noisy_trans, timestamp=step / 30.0
        )

        # Non-critical landmarks must pass through unmodified.
        np.testing.assert_array_equal(pts_out[non_critical], noisy_pts[non_critical])

        # Filtered rotation matrices must remain valid SO(3).
        eye = np.eye(3, dtype=np.float32)
        for rot in rot_out:
            assert np.allclose(rot.T @ rot, eye, atol=1e-4)
            assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-4)
        assert np.all(np.isfinite(trans_out))

        if step >= 5:
            raw_crit_series.append(noisy_pts[stabilizer.mask] - base_points[stabilizer.mask])
            filt_crit_series.append(pts_out[stabilizer.mask] - base_points[stabilizer.mask])

    raw_rms = float(np.sqrt(np.mean(np.square(raw_crit_series))))
    filt_rms = float(np.sqrt(np.mean(np.square(filt_crit_series))))
    assert filt_rms < raw_rms * 0.5


def test_ws_track_filter_config_and_resilience(repo_root: Path) -> None:
    """WS /ws/track supports runtime filter config, critical_indices, and error resilience."""
    example_bytes = (repo_root / "example.jpg").read_bytes()

    with client.websocket_connect("/ws/track") as ws:
        ws.send_json(
            {
                "type": "config",
                "filter": {
                    "enabled": True,
                    "min_cutoff": 1.0,
                    "beta": 0.0,
                    "d_cutoff": 1.0,
                    "stabilize_pose": True,
                    "regions": ["eyes", "iris"],
                },
            }
        )
        ack = ws.receive_json()
        assert ack["type"] == "config_ack"
        assert ack["filter"]["enabled"] is True
        assert ack["filter"]["min_cutoff"] == 1.0
        assert ack["filter"]["beta"] == 0.0
        assert ack["filter"]["regions"] == ["eyes", "iris"]
        assert len(ack["critical_indices"]) == 50  # 34 eyes + 16 iris

        ws.send_json({"type": "config", "filter": {"regions": ["invalid_region"]}})
        err = ws.receive_json()
        assert err["type"] == "error"

        ws.send_json({"type": "config", "filter": {"enabled": False}})
        off_ack = ws.receive_json()
        assert off_ack["type"] == "config_ack"
        assert off_ack["filter"]["enabled"] is False

        ws.send_bytes(example_bytes)
        res = ws.receive_json()
        assert res["type"] == "result"
        assert res["found"] is True
        assert res["filter_enabled"] is False
        assert len(res["points"]) == 729


def _blank_jpeg_bytes(width: int = 640, height: int = 480) -> bytes:
    """Encode a solid black BGR frame as JPEG bytes."""
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank)
    assert ok
    return encoded.tobytes()


def test_http_ui_static_and_health() -> None:
    """GET / serves the HTML UI, static assets resolve, and /health returns ok."""
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "/static/app.js" in root_resp.text
    assert "/static/styles.css" in root_resp.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}


def test_ws_track_example_reset_and_config(repo_root: Path) -> None:
    """WS /ws/track tracks example.jpg and supports reset and dynamic config."""
    example_bytes = (repo_root / "example.jpg").read_bytes()

    with client.websocket_connect("/ws/track") as ws:
        ws.send_bytes(example_bytes)
        res = ws.receive_json()

        assert res["type"] == "result"
        assert res["found"] is True
        assert res["width"] == 384
        assert res["height"] == 480
        assert res["fov"] == 60.0
        assert res["refine"] is True
        assert res["provider"] in {
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        }
        assert res["model"] in {"landmarks_fp16.onnx", "landmarks.onnx"}
        assert isinstance(res["latency_ms"], (int, float)) and res["latency_ms"] >= 0

        points = np.asarray(res["points"], dtype=np.float32)
        rotmats = np.asarray(res["rotmats"], dtype=np.float32)
        translation = np.asarray(res["translation"], dtype=np.float32)
        assert points.shape == (729, 2)
        assert rotmats.shape == (4, 3, 3)
        assert translation.shape == (3,)
        assert np.all(np.isfinite(points))
        assert np.all(np.isfinite(rotmats))
        assert np.all(np.isfinite(translation))

        ws.send_json({"type": "reset"})
        assert ws.receive_json() == {"type": "reset_ack"}

        ws.send_json({"type": "config", "refine": False, "fov": 50})
        cfg_ack = ws.receive_json()
        assert cfg_ack["type"] == "config_ack"
        assert cfg_ack["fov"] == 50.0
        assert cfg_ack["refine"] is False
        assert cfg_ack["provider"] == res["provider"]
        assert cfg_ack["model"] == res["model"]

        ws.send_bytes(example_bytes)
        unrefined = ws.receive_json()
        assert unrefined["type"] == "result"
        assert unrefined["found"] is True
        assert unrefined["refine"] is False
        assert unrefined["fov"] == 50.0
        assert len(unrefined["points"]) == 729

        ws.send_json({"type": "config", "refine": True})
        reenable_ack = ws.receive_json()
        assert reenable_ack["type"] == "config_ack"
        assert reenable_ack["fov"] == 50.0
        assert reenable_ack["refine"] is True

        ws.send_bytes(example_bytes)
        refined_again = ws.receive_json()
        assert refined_again["type"] == "result"
        assert refined_again["found"] is True
        assert refined_again["refine"] is True
        assert refined_again["fov"] == 50.0
        assert len(refined_again["points"]) == 729


def test_ws_track_blank_frame_and_corrupt_bytes_resilience(repo_root: Path) -> None:
    """Blank frames emit found=false and corrupt/invalid payloads keep the socket open."""
    example_bytes = (repo_root / "example.jpg").read_bytes()
    blank_bytes = _blank_jpeg_bytes()

    with client.websocket_connect("/ws/track") as ws:
        ws.send_bytes(blank_bytes)
        blank_res = ws.receive_json()
        assert blank_res["type"] == "result"
        assert blank_res["found"] is False
        assert blank_res["width"] == 640
        assert blank_res["height"] == 480

        ws.send_bytes(b"corrupt-not-a-jpeg")
        err_res = ws.receive_json()
        assert err_res == {"type": "error", "message": "Invalid image frame"}

        ws.send_text("{not-valid-json")
        json_err = ws.receive_json()
        assert json_err["type"] == "error"

        ws.send_bytes(example_bytes)
        recovered = ws.receive_json()
        assert recovered["type"] == "result"
        assert recovered["found"] is True
        assert len(recovered["points"]) == 729
