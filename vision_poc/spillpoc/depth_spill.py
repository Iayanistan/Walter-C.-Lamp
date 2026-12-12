"""Depth + colour spill detection, restricted to free bench (see free_space.py).

Per-pixel evidence, only inside FreeSpace.free:

  colour   the HSV material masks (material_segmenter.py), minus bench colours seen at
           calibration. Strong for dyed liquids and coloured solids; blind to clear water.
  raised   height above the calibrated bench in [min, occupied_height): a puddle, film or
           grains. Threshold per pixel = max(raised_min_m, k_sigma * that pixel's noise).
           With depth.calibration.smooth_px > 0 the height is first averaged over free-bench
           neighbours and compared with the calibrated noise of that average.
  hole     the pixel returned depth at calibration and now returns none: shiny or clear
           liquid scatters the camera's IR pattern. The main depth cue for clear liquids.
  sunk     the pixel reads clearly BELOW the bench: a mirror-like liquid surface reflects the
           room, so depth "sees" through the bench. Also a clear-liquid cue.

The depth cues are smoothed over time (EMA) before thresholding, and blobs are scored:

    score = colour_area / colour_min_area + depth_area / depth_min_area

  fusion "sum"  (default) a blob is a spill when score >= 1: either cue alone at full
                strength, or both at partial strength (e.g. a faint dye stain that is
                also slightly raised).
  fusion "both" each cue must reach half its threshold: fewest false alarms, but clear
                liquids (no colour) can no longer trigger.

Confirmation (persist_frames) and clearing (clear_frames) work like spill_detector.py, and
the output is a SpillReport, so the protocol, overlay and event log need no changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .bench_model import BenchModel, nan_box
from .free_space import FreeSpace
from .spill_detector import SpillBlob, SpillReport

CUES = ("raised", "hole", "sunk")


@dataclass
class DepthSpillBlob(SpillBlob):
    color_area: int = 0
    depth_area: int = 0
    cue_areas: dict[str, int] = field(default_factory=dict)
    score: float = 0.0
    label: int = 0            # component id in this frame's label image


@dataclass
class DepthSpillReport(SpillReport):
    free_mask: np.ndarray | None = None
    cue_masks: dict[str, np.ndarray] = field(default_factory=dict)   # raised / hole / sunk / color
    candidates: list[DepthSpillBlob] = field(default_factory=list)   # all blobs, incl. sub-threshold


def _open(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return mask
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


class DepthSpillDetector:
    def __init__(self, bench: BenchModel, cfg: dict):
        c = cfg.get("depth", {}).get("spill", {})
        fs = cfg.get("depth", {}).get("free_space", {})
        s = cfg.get("spill", {})
        self.bench = bench
        self.occupied_height = float(fs.get("occupied_height_m", 0.010))
        self.raised_min = float(c.get("raised_min_m", 0.0015))
        self.sunk_min = float(c.get("sunk_min_m", 0.004))
        self.k_sigma = float(c.get("k_sigma", 4.0))
        self.ema_alpha = float(c.get("ema_alpha", 0.4))
        self.use_cues = set(c.get("cues", list(CUES)))
        self.open_k = int(c.get("open_kernel", 3))
        self.blob_join_px = int(c.get("blob_join_px", 5))
        self.color_min_area = int(c.get("color_min_area", s.get("min_spill_area", 250)))
        self.depth_min_area = int(c.get("depth_min_area", 400))
        self.fusion = str(c.get("fusion", "sum"))
        self.persist_frames = int(s.get("persist_frames", 5))
        self.clear_frames = int(s.get("clear_frames", 15))
        self._ema: np.ndarray | None = None
        self._hit_streak = self._miss_streak = 0
        self.active = False

    def reset(self):
        self._hit_streak = self._miss_streak = 0
        self.active = False

    def reset_smoothing(self):
        self._ema = None

    # ---- evidence ----------------------------------------------------------------
    def _smoothed_delta(self, delta: np.ndarray) -> np.ndarray:
        """EMA of height over valid pixels; a pixel that loses depth restarts its average."""
        if self._ema is None or self._ema.shape != delta.shape:
            self._ema = delta.copy()
        else:
            a = np.float32(self.ema_alpha)
            prev_ok = np.isfinite(self._ema)
            self._ema = np.where(prev_ok & np.isfinite(delta), a * delta + (1 - a) * self._ema, delta)
        return self._ema

    def depth_cues(self, fs: FreeSpace) -> dict[str, np.ndarray]:
        b = self.bench
        free = fs.free > 0
        if self._ema is not None:
            # Restart the average wherever the bench is not free, so an arm that just left
            # doesn't leave a slowly fading "raised" ghost behind.
            self._ema[~free] = np.nan
        d = self._smoothed_delta(fs.delta)
        std = b.baseline_std
        if b.smooth_px > 0 and b.smooth_std is not None:
            # Average over the free-bench neighbourhood, judged against the noise of that same
            # average as measured at calibration. Needed when per-pixel noise is ~mm (camera far
            # away): a puddle covers hundreds of pixels even if each one alone is too noisy.
            d = nan_box(d, free, b.smooth_px)
            std = b.smooth_std
        valid = np.isfinite(d)
        thr_up = np.maximum(self.raised_min, self.k_sigma * std)
        thr_dn = np.maximum(self.sunk_min, self.k_sigma * std)
        with np.errstate(invalid="ignore"):
            raised = free & valid & (d > thr_up) & (d < self.occupied_height)
            sunk = free & valid & (d < -thr_dn)
        hole = free & ~np.isfinite(fs.delta) & b.baseline_valid
        out = {}
        for name, m in (("raised", raised), ("hole", hole), ("sunk", sunk)):
            u8 = np.where(m, 255, 0).astype(np.uint8) if name in self.use_cues else np.zeros(free.shape, np.uint8)
            out[name] = _open(u8, self.open_k)
        return out

    # ---- per frame ---------------------------------------------------------------
    def update(self, fs: FreeSpace, color_masks: dict[str, np.ndarray] | None = None) -> DepthSpillReport:
        report = DepthSpillReport(free_mask=fs.free)
        free = fs.free
        cues = self.depth_cues(fs)
        depth_any = np.zeros_like(free)
        for m in cues.values():
            depth_any = cv2.bitwise_or(depth_any, m)

        color_in_free: dict[str, np.ndarray] = {}
        color_any = np.zeros_like(free)
        for name, mask in (color_masks or {}).items():
            m = cv2.bitwise_and(mask, free)
            if name in self.bench.color_baseline:
                m = cv2.bitwise_and(m, cv2.bitwise_not(self.bench.color_baseline[name]))
            color_in_free[name] = m
            color_any = cv2.bitwise_or(color_any, m)

        report.cue_masks = dict(cues) | {"color": color_any}
        for name in color_in_free:
            report.allowed_masks[name] = free          # 'a' key in the demo shows free bench

        # Blobs over the union; join nearby fragments (depth and colour edges don't align exactly).
        evidence = cv2.bitwise_or(depth_any, color_any)
        joined = cv2.dilate(evidence, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * self.blob_join_px + 1, 2 * self.blob_join_px + 1))) \
            if self.blob_join_px > 0 else evidence
        n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        if n > 1:
            # Per-blob areas in one pass each (bincount over the label image).
            def areas(mask):
                return np.bincount(labels[mask > 0], minlength=n)
            col_areas = {k: areas(v) for k, v in color_in_free.items()}
            cue_areas = {k: areas(v) for k, v in cues.items()}
            col_total = areas(color_any)
            dep_total = areas(depth_any)
            for i in range(1, n):
                ca, da = int(col_total[i]), int(dep_total[i])
                if ca == 0 and da == 0:
                    continue
                cs, ds = ca / max(1, self.color_min_area), da / max(1, self.depth_min_area)
                score = cs + ds
                if self.fusion == "both":
                    is_spill = cs >= 0.5 and ds >= 0.5
                else:
                    is_spill = score >= 1.0
                ca_by = {k: int(v[i]) for k, v in col_areas.items()}
                cu_by = {k: int(v[i]) for k, v in cue_areas.items()}
                if ca > 0:
                    material = max(ca_by, key=ca_by.get)
                else:
                    top = max(cu_by, key=cu_by.get)
                    material = "clear_liquid" if top in ("hole", "sunk") else "residue"
                x, y, bw, bh = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                                int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
                blob = DepthSpillBlob(material, (x, y, x + bw, y + bh), ca + da, ca, da, cu_by,
                                      score, label=i)
                report.candidates.append(blob)
                if is_spill:
                    report.blobs.append(blob)

            for mat in {bl.material for bl in report.blobs}:
                ids = [bl.label for bl in report.blobs if bl.material == mat]
                report.spill_masks[mat] = np.where(np.isin(labels, ids) & (evidence > 0),
                                                   255, 0).astype(np.uint8)

        self._debounce(report)
        return report

    def _debounce(self, report: SpillReport):
        if report.blobs:
            self._hit_streak += 1
            self._miss_streak = 0
        else:
            self._miss_streak += 1
            self._hit_streak = 0
        was = self.active
        if not self.active and self._hit_streak >= self.persist_frames:
            self.active = True
        elif self.active and self._miss_streak >= self.clear_frames:
            self.active = False
        report.active = self.active
        report.just_started = self.active and not was
        report.just_cleared = was and not self.active
