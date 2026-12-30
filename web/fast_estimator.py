"""GPU-accelerated Estimator wrapper using landmarks_fp16.onnx when available."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from predict import Estimator  # noqa: E402
from refine import Refiner  # noqa: E402

_DLLS_PRELOADED = False


def _ensure_gpu_dlls() -> None:
    """Preload CUDA and cuDNN DLLs from installed NVIDIA wheels once per process."""
    global _DLLS_PRELOADED
    if _DLLS_PRELOADED:
        return
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload(cuda=True, cudnn=True)
        except Exception:
            pass
    _DLLS_PRELOADED = True


def _build_session(
    model_path: Path,
    providers: Sequence[str],
    threads: int,
    optimize_all: bool = True,
) -> ort.InferenceSession:
    """Create an ONNX Runtime session from model bytes (safe on non-ASCII paths)."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    if optimize_all:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model_path.read_bytes(), options, providers=list(providers))


class FastEstimator(Estimator):
    """Estimator subclass that runs landmarks_fp16.onnx on CUDA/DirectML when available."""

    def __init__(self, refine: bool = True, device: str = "auto", threads: int = 4) -> None:
        normalized = device.lower().strip()
        if normalized not in {"auto", "cuda", "dml", "cpu"}:
            raise ValueError(f"Unsupported device {device!r}; expected auto, cuda, dml, or cpu")

        self.landmarks, self.active_provider, self.landmark_model = self._create_landmark_session(
            normalized, threads
        )
        self.params = _build_session(
            REPO_ROOT / "params.onnx", ["CPUExecutionProvider"], threads=1, optimize_all=True
        )
        self.refiner = Refiner() if refine else None
        detector_bytes = np.frombuffer((REPO_ROOT / "face_detector.onnx").read_bytes(), np.uint8)
        self.detector = cv2.FaceDetectorYN.create(
            "onnx", detector_bytes, np.empty(0, np.uint8), (320, 320), 0.7
        )
        self.reset()

    @staticmethod
    def _create_landmark_session(
        device: str, threads: int
    ) -> tuple[ort.InferenceSession, str, str]:
        """Select GPU FP16 session if a requested GPU EP activates, else CPU FP32."""
        if device != "cpu":
            _ensure_gpu_dlls()
            candidates: list[str]
            if device == "auto":
                candidates = ["CUDAExecutionProvider", "DmlExecutionProvider"]
            elif device == "cuda":
                candidates = ["CUDAExecutionProvider"]
            else:
                candidates = ["DmlExecutionProvider"]

            available = set(ort.get_available_providers())
            fp16_path = REPO_ROOT / "landmarks_fp16.onnx"
            if fp16_path.is_file():
                for provider in candidates:
                    if provider not in available:
                        continue
                    try:
                        sess = _build_session(
                            fp16_path,
                            [provider, "CPUExecutionProvider"],
                            threads=1,
                            optimize_all=True,
                        )
                        if provider in sess.get_providers():
                            return sess, provider, "landmarks_fp16.onnx"
                    except Exception:
                        continue

        cpu_sess = _build_session(
            REPO_ROOT / "landmarks.onnx",
            ["CPUExecutionProvider"],
            threads=threads,
            optimize_all=True,
        )
        return cpu_sess, "CPUExecutionProvider", "landmarks.onnx"
