"""Shared pytest fixtures for sayakaaiart/gnm-v4-lite Quick Start tests."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from predict import Estimator  # noqa: E402

CLIP_FRAME_COUNT = 6


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the workspace root directory containing predict.py and model assets."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def _example_bgr_raw(repo_root: Path) -> np.ndarray:
    """Load example.jpg once per session."""
    image_path = repo_root / "example.jpg"
    image = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.size > 0, f"Failed to load {image_path}"
    return image


@pytest.fixture
def example_bgr(_example_bgr_raw: np.ndarray) -> np.ndarray:
    """Return a fresh copy of example.jpg in BGR format."""
    return _example_bgr_raw.copy()


@pytest.fixture(scope="module")
def _estimator_refined() -> Estimator:
    """Module-scoped Estimator with refinement enabled."""
    return Estimator(refine=True)


@pytest.fixture(scope="module")
def _estimator_no_refine() -> Estimator:
    """Module-scoped Estimator with refinement disabled."""
    return Estimator(refine=False)


@pytest.fixture
def estimator(_estimator_refined: Estimator) -> Estimator:
    """Function-scoped Estimator(refine=True) reset before each test."""
    _estimator_refined.reset()
    return _estimator_refined


@pytest.fixture
def estimator_no_refine(_estimator_no_refine: Estimator) -> Estimator:
    """Function-scoped Estimator(refine=False) reset before each test."""
    _estimator_no_refine.reset()
    return _estimator_no_refine


@pytest.fixture
def clip_mp4(tmp_path: Path, _example_bgr_raw: np.ndarray) -> tuple[Path, int]:
    """Synthesize a deterministic M-frame MP4 from example.jpg with slight pan/crop."""
    h, w = _example_bgr_raw.shape[:2]
    margin_x = max(2, w // 40)
    margin_y = max(2, h // 40)
    frame_w = w - margin_x
    frame_h = h - margin_y

    clip_path = tmp_path / "clip.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(clip_path), fourcc, 15.0, (frame_w, frame_h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {clip_path}"
    try:
        for i in range(CLIP_FRAME_COUNT):
            dx = (i * margin_x) // max(1, CLIP_FRAME_COUNT - 1)
            dy = (i * margin_y) // max(1, CLIP_FRAME_COUNT - 1)
            crop = _example_bgr_raw[dy : dy + frame_h, dx : dx + frame_w]
            writer.write(crop)
    finally:
        writer.release()

    assert clip_path.is_file() and clip_path.stat().st_size > 0
    return clip_path, CLIP_FRAME_COUNT
