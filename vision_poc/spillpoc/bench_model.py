"""The empty-bench model: where the bench top is, and what "nothing on it" looks like in depth.

Calibrated once from ~30 frames of the bench (ideally empty; equipment on it is tolerated):

  1. Per-pixel median depth and its frame-to-frame spread (the sensor's noise at that pixel).
  2. A RANSAC plane through the back-projected 3D points: the bench top. This works for any
     camera tilt, so the camera does not have to look straight down.
  3. Every pixel then gets a HEIGHT above that plane, in metres, positive toward the camera:
         height(u, v) = depth(u, v) * (n . ray(u, v)) + d
     A beaker reads ~+0.10, a puddle ~+0.002, the bench 0 +/- noise.
  4. baseline_height / baseline_std per pixel: the bench is never perfectly flat (warping,
     tape, a mat), so a spill is measured against the bench's own calibrated height at that
     pixel, not against the ideal plane.
  5. bench_region: the bench-top pixels (largest plane-inlier component with holes filled,
     so things that were standing on the bench during calibration still count as bench).

Everything is saved to one .npz so calibration survives restarts. Re-calibrate if the
camera or the bench moves.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .rgbd import Intrinsics


def fit_plane_ransac(points: np.ndarray, inlier_tol: float = 0.004, iters: int = 400,
                     seed: int = 0) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane n.P + d = 0 through Nx3 points. Returns (unit normal, d, inlier mask).

    The normal is oriented so the camera (origin) is on the positive side, i.e. d > 0 and
    "height above the bench" is positive toward the camera.
    """
    if len(points) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    rng = np.random.default_rng(seed)
    best_inliers, best_count = None, -1
    n_pts = len(points)
    for _ in range(iters):
        p = points[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        d = -float(n @ p[0])
        inl = np.abs(points @ n + d) < inlier_tol
        c = int(inl.sum())
        if c > best_count:
            best_count, best_inliers = c, inl
    if best_inliers is None:
        raise RuntimeError("plane fit failed: points are degenerate")
    # Least-squares refinement on the inliers (smallest singular vector of centred points).
    P = points[best_inliers]
    centroid = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - centroid, full_matrices=False)
    n = vt[-1]
    d = -float(n @ centroid)
    if d < 0:
        n, d = -n, -d
    inliers = np.abs(points @ n + d) < inlier_tol
    return n.astype(np.float64), d, inliers


def nan_box(values: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Mean of `values` over a (2k+1)^2 window, using only pixels where `mask` is true.

    NaN where the window holds no usable pixel. Averaging only over masked (e.g. free bench)
    pixels keeps the height of a beaker next door from leaking into the bench around it.
    """
    if k <= 0:
        return np.where(mask, values, np.nan).astype(np.float32)
    w = mask & np.isfinite(values)
    v = np.where(w, values, 0).astype(np.float32)
    size = (2 * k + 1, 2 * k + 1)
    num = cv2.boxFilter(v, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    den = cv2.boxFilter(w.astype(np.float32), -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 0.25 * size[0] * size[1]] = np.nan        # under a quarter of the window usable
    return out.astype(np.float32)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes of a 0/255 mask (flood the background from the border)."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


@dataclass
class BenchModel:
    intrinsics: Intrinsics
    normal: np.ndarray                   # (3,) unit, camera side positive
    d: float                             # plane offset: n.P + d = 0 on the bench
    baseline_height: np.ndarray          # HxW float32, metres above plane (0 where unknown)
    baseline_std: np.ndarray             # HxW float32, per-pixel height noise (metres)
    baseline_valid: np.ndarray           # HxW bool, depth was reliably measured at calibration
    bench_region: np.ndarray             # HxW uint8 0/255, the bench top
    color_baseline: dict[str, np.ndarray] = field(default_factory=dict)  # material -> 0/255
    smooth_px: int = 0                   # neighbourhood radius used for smooth_std (0 = off)
    smooth_std: np.ndarray | None = None # HxW noise of the neighbourhood-averaged height
    _ndotr: np.ndarray | None = field(default=None, repr=False)

    # ---- geometry ------------------------------------------------------------
    @property
    def ndotr(self) -> np.ndarray:
        """n . ray for every pixel (cached). height = depth * ndotr + d."""
        if self._ndotr is None:
            self._ndotr = (self.intrinsics.rays() @ self.normal.astype(np.float32)).astype(np.float32)
        return self._ndotr

    def height(self, depth: np.ndarray) -> np.ndarray:
        """Height above the bench plane (metres) for a depth image; NaN where depth is 0."""
        h = depth * self.ndotr + np.float32(self.d)
        return np.where(depth > 0, h, np.nan).astype(np.float32)

    def delta(self, depth: np.ndarray) -> np.ndarray:
        """Height above the bench's own calibrated surface (metres); NaN where depth is 0."""
        return self.height(depth) - self.baseline_height

    def depth_at_height(self, height: float | np.ndarray) -> np.ndarray:
        """Depth that a ray must travel to reach `height` above the plane (for synthesis/tests)."""
        return ((np.asarray(height, np.float32) - np.float32(self.d)) / self.ndotr).astype(np.float32)

    @property
    def tilt_deg(self) -> float:
        """Angle between the camera's optical axis and the bench normal (0 = looking straight down)."""
        return float(np.degrees(np.arccos(min(1.0, abs(self.normal[2])))))

    @property
    def camera_height_m(self) -> float:
        return float(self.d)

    @property
    def noise_floor_m(self) -> float:
        """Median per-pixel height noise on the bench: the smallest spill depth can hope to see."""
        m = (self.bench_region > 0) & self.baseline_valid
        return float(np.median(self.baseline_std[m])) if m.any() else float("nan")

    @property
    def smooth_noise_floor_m(self) -> float:
        """Like noise_floor_m, but for the neighbourhood-averaged height the raised cue uses."""
        if self.smooth_std is None:
            return self.noise_floor_m
        m = (self.bench_region > 0) & self.baseline_valid
        return float(np.median(self.smooth_std[m])) if m.any() else float("nan")

    # ---- calibration ---------------------------------------------------------
    @classmethod
    def calibrate(cls, depths: list[np.ndarray], intrinsics: Intrinsics,
                  roi: np.ndarray | None = None, inlier_tol: float = 0.004,
                  min_valid_fraction: float = 0.8, sample_stride: int = 4,
                  ransac_iters: int = 400, smooth_px: int = 0,
                  ema_alpha: float = 1.0) -> "BenchModel":
        """Build the model from a list of HxW depth images (metres) of the bench.

        roi: optional 0/255 mask restricting where the bench may be (e.g. drawn by hand to
        exclude a wall or the floor beside the bench).
        smooth_px: also measure the noise of the height averaged over a (2k+1)^2 window. This is
        measured, not assumed: real stereo noise is spatially correlated, so averaging N pixels
        gains less than sqrt(N), and only calibration on the real camera can say how much.
        ema_alpha: the detector's temporal smoothing; the measured noise includes it, so the
        threshold is set on exactly the statistic the detector looks at.
        """
        stack = np.stack(depths).astype(np.float32)
        stack[stack <= 0] = np.nan
        valid_frac = np.mean(np.isfinite(stack), axis=0)
        baseline_valid = valid_frac >= min_valid_fraction
        with np.errstate(all="ignore"):
            med = np.nanmedian(stack, axis=0)
        med = np.where(baseline_valid, med, 0).astype(np.float32)

        # Plane fit on a subsample of the median cloud.
        rays = intrinsics.rays()
        use = baseline_valid.copy()
        if roi is not None:
            use &= roi > 0
        sub = np.zeros_like(use)
        sub[::sample_stride, ::sample_stride] = True
        use &= sub
        pts = rays[use] * med[use][:, None]
        n, d, _ = fit_plane_ransac(pts, inlier_tol=inlier_tol, iters=ransac_iters)

        model = cls(intrinsics, n, d,
                    baseline_height=np.zeros(med.shape, np.float32),
                    baseline_std=np.zeros(med.shape, np.float32),
                    baseline_valid=baseline_valid,
                    bench_region=np.zeros(med.shape, np.uint8))

        # Per-pixel height statistics over all frames.
        heights = stack * model.ndotr[None] + np.float32(d)
        with np.errstate(all="ignore"):
            base_h = np.nanmedian(heights, axis=0)
            base_sd = np.nanstd(heights, axis=0)
        on_plane = baseline_valid & (np.abs(base_h) < inlier_tol)
        if roi is not None:
            on_plane &= roi > 0

        # Bench = biggest connected on-plane region, with enclosed holes filled.
        m = on_plane.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n_lab <= 1:
            raise RuntimeError("no bench plane found: is the bench in view and within depth range?")
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bench = _fill_holes(np.where(labels == biggest, 255, 0).astype(np.uint8))
        if roi is not None:
            bench = cv2.bitwise_and(bench, roi)

        # Where the bench was measured cleanly, use its own height; elsewhere (under equipment
        # at calibration time, or holes) fall back to the ideal plane and the typical noise.
        clean = on_plane & np.isfinite(base_h)
        typical_sd = float(np.nanmedian(base_sd[clean])) if clean.any() else 0.001
        model.baseline_height = np.where(clean, base_h, 0).astype(np.float32)
        model.baseline_std = np.where(clean, np.nan_to_num(base_sd, nan=typical_sd),
                                      typical_sd).astype(np.float32)
        model.baseline_valid = clean
        model.bench_region = bench

        if smooth_px > 0:
            # Std over frames of the neighbourhood-averaged height, on clean bench only.
            sm = [nan_box(h, clean, smooth_px) for h in heights]
            a = np.float32(min(1.0, max(0.01, ema_alpha)))
            ema, series = sm[0].copy(), []
            for i, x in enumerate(sm[1:], 1):
                ema = np.where(np.isfinite(ema) & np.isfinite(x), a * x + (1 - a) * ema, x)
                if i >= min(5, len(sm) // 3):                # skip the EMA's warm-up
                    series.append(ema.copy())
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)    # all-NaN under equipment
                ssd = np.nanstd(np.stack(series or sm), axis=0)
            typical_ssd = float(np.nanmedian(ssd[clean])) if clean.any() else typical_sd
            model.smooth_px = int(smooth_px)
            model.smooth_std = np.where(clean & np.isfinite(ssd), ssd, typical_ssd).astype(np.float32)
        return model

    def set_color_baseline(self, masks_per_frame: list[dict[str, np.ndarray]]):
        """Bench colours that already match a material (tape, a stain): never call them spills."""
        if not masks_per_frame:
            return
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        half = max(1, len(masks_per_frame) // 2)
        for name in masks_per_frame[0]:
            acc = np.sum([(m[name] > 0) for m in masks_per_frame], axis=0)
            self.color_baseline[name] = cv2.dilate(np.where(acc >= half, 255, 0).astype(np.uint8), k)

    # ---- persistence ---------------------------------------------------------
    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {f"color_{k}": v for k, v in self.color_baseline.items()}
        i = self.intrinsics
        np.savez_compressed(path, intrinsics=np.array([i.fx, i.fy, i.cx, i.cy, i.width, i.height]),
                            normal=self.normal, d=np.array(self.d),
                            baseline_height=self.baseline_height, baseline_std=self.baseline_std,
                            baseline_valid=self.baseline_valid, bench_region=self.bench_region,
                            smooth_px=np.array(self.smooth_px),
                            **({"smooth_std": self.smooth_std} if self.smooth_std is not None else {}),
                            **extra)

    @classmethod
    def load(cls, path: str | Path) -> "BenchModel":
        z = np.load(path)
        fx, fy, cx, cy, w, h = z["intrinsics"]
        intr = Intrinsics(float(fx), float(fy), float(cx), float(cy), int(w), int(h))
        colors = {k[len("color_"):]: z[k] for k in z.files if k.startswith("color_")}
        return cls(intr, z["normal"], float(z["d"]), z["baseline_height"], z["baseline_std"],
                   z["baseline_valid"].astype(bool), z["bench_region"], colors,
                   int(z["smooth_px"]) if "smooth_px" in z.files else 0,
                   z["smooth_std"] if "smooth_std" in z.files else None)
