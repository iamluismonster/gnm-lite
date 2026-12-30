"""Automated Quick Start test suite for sayakaaiart/gnm-v4-lite."""

import json
from pathlib import Path
import subprocess
import sys
import zipfile

import cv2
import numpy as np
import onnxruntime as ort
from packaging.version import Version
import pytest

from predict import Estimator

LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"

EXPECTED_SHAPES = {
    "expression.coefficients": (383,),
    "identity.coefficients": (253,),
    "rotations.rotmats": (4, 3, 3),
    "translation.camera": (3,),
    "points": (729, 2),
    "sigma": (729,),
    "camera_to_image": (3, 3),
}

REQUIRED_TEXT_FILES = (
    "predict.py",
    "refine.py",
    "config.json",
    "requirements.txt",
    "example.jpg",
)

REQUIRED_BINARY_FILES = (
    "face_detector.onnx",
    "geometry.npz",
    "params.onnx",
    "landmarks.onnx",
)


def _assert_estimator_output(result: dict) -> None:
    """Assert that a single-frame Estimator result matches the output contract."""
    assert isinstance(result, dict)
    assert set(EXPECTED_SHAPES).issubset(result.keys())
    for key, shape in EXPECTED_SHAPES.items():
        arr = result[key]
        assert isinstance(arr, np.ndarray), f"{key} is not an ndarray"
        assert arr.shape == shape, f"{key} shape {arr.shape} != {shape}"
        assert np.all(np.isfinite(arr)), f"{key} contains non-finite values"

    eye = np.eye(3, dtype=np.float32)
    for idx, rot in enumerate(result["rotations.rotmats"]):
        assert np.allclose(rot.T @ rot, eye, atol=1e-4), f"rotmat[{idx}] is not orthonormal"
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-4), f"rotmat[{idx}] det != 1"


def _assert_npz_output(npz_path: Path, expected_frames: int) -> None:
    """Assert compressed .npz output contains frame and all 7 stacked arrays."""
    assert npz_path.is_file()
    with zipfile.ZipFile(npz_path, "r") as zf:
        infos = zf.infolist()
        assert infos, f"{npz_path} archive is empty"
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in infos)

    with np.load(npz_path) as data:
        assert "frame" in data.files
        assert data["frame"].shape == (expected_frames,)
        assert np.array_equal(data["frame"], np.arange(expected_frames))
        for key, shape in EXPECTED_SHAPES.items():
            assert key in data.files, f"Missing {key} in {npz_path}"
            arr = data[key]
            assert arr.shape == (expected_frames, *shape), (
                f"{key} shape {arr.shape} != {(expected_frames, *shape)}"
            )
            assert np.all(np.isfinite(arr)), f"{key} contains non-finite values"


def test_required_assets_and_real_binaries(repo_root: Path) -> None:
    """Core scripts, sample image, config, and real binary weights are present."""
    for rel_path in REQUIRED_TEXT_FILES:
        target = repo_root / rel_path
        assert target.is_file(), f"Missing required file: {target}"
        assert target.stat().st_size > 0, f"Empty required file: {target}"

    config = json.loads((repo_root / "config.json").read_text(encoding="utf-8"))
    assert config.get("gnm_version") == "4.0"

    for rel_path in REQUIRED_BINARY_FILES:
        target = repo_root / rel_path
        assert target.is_file(), f"Missing binary weight: {target}"
        assert target.stat().st_size > 100_000, f"Binary weight too small: {target}"
        header = target.read_bytes()[: len(LFS_POINTER_HEADER)]
        assert header != LFS_POINTER_HEADER, f"{target} is a Git LFS pointer stub"


def test_dependency_versions() -> None:
    """Required runtime packages satisfy minimum versions from requirements.txt."""
    assert Version(np.__version__) >= Version("1.24")
    cv2_ver = cv2.__version__.split("-")[0]
    assert Version(cv2_ver) >= Version("4.8")
    assert Version(ort.__version__) >= Version("1.17")


def test_estimator_api_contract(estimator: Estimator, example_bgr: np.ndarray) -> None:
    """Estimator()(image) returns all 7 finite arrays with valid SO(3) rotations."""
    result = estimator(example_bgr)
    assert result is not None
    _assert_estimator_output(result)


def test_estimator_reset_determinism(
    estimator: Estimator, example_bgr: np.ndarray
) -> None:
    """estimator.reset() restores initial state matching a fresh Estimator()."""
    # Mutate tracking/refiner state on a shifted crop before resetting.
    h, w = example_bgr.shape[:2]
    shifted = example_bgr[4 : h - 4, 4 : w - 4]
    warm_up = estimator(shifted)
    assert warm_up is not None

    estimator.reset()
    after_reset = estimator(example_bgr)
    assert after_reset is not None
    _assert_estimator_output(after_reset)

    fresh = Estimator()(example_bgr)
    assert fresh is not None
    for key in EXPECTED_SHAPES:
        np.testing.assert_allclose(after_reset[key], fresh[key], rtol=1e-5, atol=1e-6)


def test_estimator_no_refine(
    estimator_no_refine: Estimator, example_bgr: np.ndarray
) -> None:
    """Estimator(refine=False) runs without refiner state and matches output contract."""
    assert estimator_no_refine.refiner is None
    result = estimator_no_refine(example_bgr)
    assert result is not None
    _assert_estimator_output(result)


def test_cli_image_preview_and_output(
    repo_root: Path, tmp_path: Path, example_bgr: np.ndarray
) -> None:
    """predict.py example.jpg --preview --output writes valid PNG and compressed .npz."""
    preview_path = tmp_path / "landmarks.png"
    out_npz = tmp_path / "example.npz"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "predict.py"),
            str(repo_root / "example.jpg"),
            "--preview",
            str(preview_path),
            "--output",
            str(out_npz),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert preview_path.is_file() and preview_path.stat().st_size > 0

    decoded = cv2.imdecode(np.fromfile(preview_path, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.size > 0
    assert decoded.shape == example_bgr.shape

    _assert_npz_output(out_npz, expected_frames=1)


def test_cli_no_refine(repo_root: Path, tmp_path: Path) -> None:
    """predict.py example.jpg --no-refine --output emits valid compressed .npz."""
    out_npz = tmp_path / "no_refine.npz"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "predict.py"),
            str(repo_root / "example.jpg"),
            "--no-refine",
            "--output",
            str(out_npz),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    _assert_npz_output(out_npz, expected_frames=1)


def test_cli_video_clip_prediction(
    repo_root: Path, tmp_path: Path, clip_mp4: tuple[Path, int]
) -> None:
    """predict.py clip.mp4 --output writes stacked (M, ...) arrays for all M frames."""
    clip_path, frame_count = clip_mp4
    out_npz = tmp_path / "clip.npz"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "predict.py"),
            str(clip_path),
            "--output",
            str(out_npz),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    _assert_npz_output(out_npz, expected_frames=frame_count)


def test_negative_blank_image_returns_none(estimator: Estimator) -> None:
    """Estimator returns None on a blank image containing no face."""
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert estimator(blank) is None


@pytest.mark.parametrize("case", ["blank_image", "missing_path"])
def test_negative_cli_failures(repo_root: Path, tmp_path: Path, case: str) -> None:
    """predict.py exits non-zero on a blank image or missing source path."""
    if case == "blank_image":
        source = tmp_path / "blank.png"
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", blank)
        assert ok
        encoded.tofile(source)
    else:
        source = tmp_path / "does_not_exist.jpg"

    out_npz = tmp_path / f"{case}.npz"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "predict.py"),
            str(source),
            "--output",
            str(out_npz),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert not out_npz.exists()
