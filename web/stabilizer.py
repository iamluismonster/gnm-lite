"""Configurable One-Euro adaptive low-pass filter for critical landmarks and pose."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
NUM_LANDMARKS = 729

REGION_SPECS: tuple[tuple[str, str, float], ...] = (
    ("eyes", "Eyes (34)", 5.0),
    ("iris", "Iris (16)", 0.15),
    ("lips_inner", "Inner Lips (26)", 4.0),
    ("lips_outer", "Outer Lips (46)", 2.1),
    ("eye_surround", "Eye Surround & Brows (86)", 3.0),
    ("mouth_inner", "Inner Mouth / Tongue (66)", 0.28),
    ("ears", "Ears / Side Contour (30)", 0.4),
    ("face_base", "Cheeks, Nose & Jaw (425)", 1.0),
)

REGION_ORDER: tuple[str, ...] = tuple(name for name, _, _ in REGION_SPECS)
DEFAULT_CRITICAL_REGIONS: tuple[str, ...] = ("eyes", "iris", "lips_inner", "lips_outer")


@lru_cache(maxsize=4)
def load_region_masks(geometry_path: Path | None = None) -> dict[str, np.ndarray]:
    """Load boolean (729,) masks partitioned by anatomical trust tiers in geometry.npz."""
    target = geometry_path or (REPO_ROOT / "geometry.npz")
    with np.load(target) as data:
        trust = data["trust"].astype(np.float32)

    masks: dict[str, np.ndarray] = {}
    for name, _, trust_val in REGION_SPECS:
        mask = np.isclose(trust, trust_val, atol=1e-3)
        masks[name] = mask
    return masks


REGION_METADATA: tuple[dict[str, Any], ...] = tuple(
    {
        "id": name,
        "label": label,
        "count": int(load_region_masks()[name].sum()),
        "default": name in DEFAULT_CRITICAL_REGIONS,
    }
    for name, label, _ in REGION_SPECS
)


def _smoothing_factor(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
    """Compute first-order exponential smoothing factor alpha for cutoff Hz and dt."""
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _project_so3(rotmats: np.ndarray) -> np.ndarray:
    """Project (..., 3, 3) filtered matrices back onto SO(3) via SVD."""
    projected = np.empty_like(rotmats, dtype=np.float32)
    for idx in range(rotmats.shape[0]):
        u, _, vt = np.linalg.svd(rotmats[idx].astype(np.float64))
        r = u @ vt
        if np.linalg.det(r) < 0.0:
            u[:, -1] *= -1.0
            r = u @ vt
        projected[idx] = r.astype(np.float32)
    return projected


class OneEuroFilter:
    """Vectorized One-Euro adaptive low-pass filter (reduces to fixed low-pass at beta=0)."""

    def __init__(
        self, min_cutoff: float = 1.5, beta: float = 0.02, d_cutoff: float = 1.0
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def reset(self) -> None:
        """Clear filter state so the next frame initializes cleanly."""
        self._x_prev = None
        self._dx_prev = None

    def set_params(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        """Update filter cutoff/slope parameters without discarding filter history."""
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    def filter(self, x: np.ndarray, dt: float) -> np.ndarray:
        """Filter an arbitrary-shape float array with frame delta dt (seconds)."""
        x_f64 = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._x_prev.shape != x_f64.shape:
            self._x_prev = x_f64.copy()
            self._dx_prev = np.zeros_like(x_f64)
            return x_f64.astype(x.dtype, copy=True)

        clamped_dt = min(1.0, max(1e-4, float(dt)))
        dx = (x_f64 - self._x_prev) / clamped_dt
        alpha_d = _smoothing_factor(self.d_cutoff, clamped_dt)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = _smoothing_factor(cutoff, clamped_dt)
        x_hat = alpha * x_f64 + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.astype(x.dtype, copy=False)


class LandmarkStabilizer:
    """Applies configurable One-Euro low-pass filtering to selected critical landmarks & pose."""

    def __init__(
        self,
        enabled: bool = True,
        min_cutoff: float = 1.5,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
        regions: Iterable[str] = DEFAULT_CRITICAL_REGIONS,
        stabilize_pose: bool = True,
        geometry_path: Path | None = None,
    ) -> None:
        self._region_masks = load_region_masks(geometry_path)
        self.enabled = bool(enabled)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.stabilize_pose = bool(stabilize_pose)
        self.regions: tuple[str, ...] = ()
        self.mask = np.zeros(NUM_LANDMARKS, dtype=bool)
        self.critical_indices: list[int] = []

        self._points_filter = OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
        self._rot_filter = OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
        self._trans_filter = OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff)
        self._last_ts: float | None = None

        self._update_regions(regions)

    def _update_regions(self, regions: Iterable[str]) -> bool:
        """Validate region names and rebuild mask; returns True if the set changed."""
        if isinstance(regions, str) or not isinstance(regions, Iterable):
            raise ValueError("regions must be a list of region identifiers")
        seen: list[str] = []
        for item in regions:
            if not isinstance(item, str) or item not in self._region_masks:
                raise ValueError(f"Unknown landmark region: {item!r}")
            if item not in seen:
                seen.append(item)
        ordered = tuple(name for name in REGION_ORDER if name in seen)
        changed = ordered != self.regions
        self.regions = ordered
        mask = np.zeros(NUM_LANDMARKS, dtype=bool)
        for name in ordered:
            mask |= self._region_masks[name]
        self.mask = mask
        self.critical_indices = np.flatnonzero(mask).astype(int).tolist()
        return changed

    def reset(self) -> None:
        """Reset all temporal filter histories."""
        self._points_filter.reset()
        self._rot_filter.reset()
        self._trans_filter.reset()
        self._last_ts = None

    def configure(
        self,
        *,
        enabled: Any = None,
        min_cutoff: Any = None,
        beta: Any = None,
        d_cutoff: Any = None,
        regions: Any = None,
        stabilize_pose: Any = None,
    ) -> None:
        """Validate and update filter settings; resets history on region changes or re-enable."""
        next_enabled = self.enabled
        if enabled is not None:
            if not isinstance(enabled, bool):
                raise ValueError("filter.enabled must be a boolean")
            next_enabled = enabled

        next_pose = self.stabilize_pose
        if stabilize_pose is not None:
            if not isinstance(stabilize_pose, bool):
                raise ValueError("filter.stabilize_pose must be a boolean")
            next_pose = stabilize_pose

        next_min_cutoff = self.min_cutoff
        if min_cutoff is not None:
            if isinstance(min_cutoff, bool) or not isinstance(min_cutoff, (int, float)):
                raise ValueError("filter.min_cutoff must be a number")
            val = float(min_cutoff)
            if not np.isfinite(val) or not (0.05 <= val <= 30.0):
                raise ValueError("filter.min_cutoff must be between 0.05 and 30.0")
            next_min_cutoff = val

        next_beta = self.beta
        if beta is not None:
            if isinstance(beta, bool) or not isinstance(beta, (int, float)):
                raise ValueError("filter.beta must be a number")
            val = float(beta)
            if not np.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError("filter.beta must be between 0.0 and 1.0")
            next_beta = val

        next_d_cutoff = self.d_cutoff
        if d_cutoff is not None:
            if isinstance(d_cutoff, bool) or not isinstance(d_cutoff, (int, float)):
                raise ValueError("filter.d_cutoff must be a number")
            val = float(d_cutoff)
            if not np.isfinite(val) or not (0.1 <= val <= 20.0):
                raise ValueError("filter.d_cutoff must be between 0.1 and 20.0")
            next_d_cutoff = val

        regions_changed = False
        if regions is not None:
            regions_changed = self._update_regions(regions)

        re_enabled = next_enabled and not self.enabled
        pose_re_enabled = next_pose and not self.stabilize_pose

        self.enabled = next_enabled
        self.stabilize_pose = next_pose
        self.min_cutoff = next_min_cutoff
        self.beta = next_beta
        self.d_cutoff = next_d_cutoff

        self._points_filter.set_params(next_min_cutoff, next_beta, next_d_cutoff)
        self._rot_filter.set_params(next_min_cutoff, next_beta, next_d_cutoff)
        self._trans_filter.set_params(next_min_cutoff, next_beta, next_d_cutoff)

        if not self.enabled or re_enabled:
            self.reset()
        elif regions_changed:
            self._points_filter.reset()
        if not self.stabilize_pose or pose_re_enabled:
            self._rot_filter.reset()
            self._trans_filter.reset()

    def apply(
        self,
        points: np.ndarray,
        rotmats: np.ndarray,
        translation: np.ndarray,
        timestamp: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stabilize critical landmark points (and optionally 3D pose) for one frame."""
        pts_out = np.array(points, dtype=np.float32, copy=True)
        rot_out = np.array(rotmats, dtype=np.float32, copy=True)
        trans_out = np.array(translation, dtype=np.float32, copy=True)

        if not self.enabled:
            return pts_out, rot_out, trans_out

        now = time.perf_counter() if timestamp is None else float(timestamp)
        dt = 1.0 / 30.0 if self._last_ts is None else (now - self._last_ts)
        self._last_ts = now

        if self.mask.any():
            pts_out[self.mask] = self._points_filter.filter(pts_out[self.mask], dt)

        if self.stabilize_pose:
            trans_out = self._trans_filter.filter(trans_out, dt)
            rot_out = _project_so3(self._rot_filter.filter(rot_out, dt))

        return pts_out, rot_out, trans_out

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable filter configuration and critical point metadata."""
        return {
            "enabled": self.enabled,
            "min_cutoff": self.min_cutoff,
            "beta": self.beta,
            "d_cutoff": self.d_cutoff,
            "stabilize_pose": self.stabilize_pose,
            "regions": list(self.regions),
        }
