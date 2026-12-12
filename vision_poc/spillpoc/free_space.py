"""Free-space model: which pixels are open bench right now, i.e. valid places for a spill.

A spill can only lie on bench that is (a) bench and (b) not covered by equipment, the arm or
a hand. Everything else (the inside of a beaker, the scale pan, the robot) is excluded
before the spill cues are even looked at, which is what keeps false alarms down.

Evidence that a pixel is OCCUPIED (any one is enough):

  tall      depth says something stands > occupied_height_m above the calibrated bench
            (height averaged over tall_smooth_px first, so noise on a puddle stays a puddle).
            Spills are a few mm thick, so the threshold (default 10 mm) sits well above them.
  boxes     the YOLO vessel detector saw a vessel there (dilated by box_margin_px). Glass is
            often see-through to a depth camera, so this catches what depth misses.
  glass     missing depth within glass_reach_px of a tall object or vessel box: the walls of
            transparent glassware usually return no depth. Missing depth further out on open
            bench is NOT occupied: that is a spill cue (see depth_spill.py), including liquid
            that overflowed and is pooling round a vessel's base.

Then:
  occupied  = dilate(tall | boxes | glass, edge_margin_px)  # depth edges "fly"; keep clear
  free_now  = bench_region & ~occupied
  free      = free_now held for settle_frames in a row     # a hand that just left, or an
                                                           # arm passing by, leaves noise
  occupied is also remembered for hold_frames after it disappears (same reason).

The model is geometric plus the existing detector, so it needs no training data. Its output
masks are also the labels you would want if you later train a segmentation net for this
(see scripts/export_free_space_labels.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .bench_model import BenchModel, nan_box
from .scene import Detection


@dataclass
class FreeSpace:
    free: np.ndarray          # 0/255: open bench, valid spill location (settled)
    free_now: np.ndarray      # 0/255: open bench this frame (before settling)
    occupied: np.ndarray      # 0/255: equipment / arm / hand / glass + margins
    tall: np.ndarray          # 0/255: depth-tall pixels (before margins)
    glass: np.ndarray         # 0/255: depth holes attributed to equipment
    delta: np.ndarray         # HxW float32 height above calibrated bench (NaN = no depth)

    @property
    def free_fraction(self) -> float:
        return float(np.count_nonzero(self.free)) / max(1, self.free.size)


def _ellipse(k: int) -> np.ndarray:
    k = max(1, int(k))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


class FreeSpaceModel:
    def __init__(self, bench: BenchModel, cfg: dict | None = None):
        c = (cfg or {}).get("depth", {}).get("free_space", {})
        self.bench = bench
        self.occupied_height = float(c.get("occupied_height_m", 0.010))
        self.box_margin = int(c.get("box_margin_px", 12))
        self.edge_margin = int(c.get("edge_margin_px", 6))
        self.glass_reach = int(c.get("glass_reach_px", 8))
        self.min_tall_area = int(c.get("min_tall_area", 80))
        self.tall_smooth = int(c.get("tall_smooth_px", 2))
        self.tall_confirm = int(c.get("tall_confirm_frames", 2))
        self.instant_tall = float(c.get("instant_tall_m", 0.020))
        self.settle_frames = int(c.get("settle_frames", 5))
        self.hold_frames = int(c.get("hold_frames", 5))
        self.use_boxes = bool(c.get("use_detector_boxes", True))
        self.bench_erode = int(c.get("bench_erode_px", 4))
        self._bench = cv2.erode(bench.bench_region, _ellipse(self.bench_erode)) \
            if self.bench_erode > 0 else bench.bench_region.copy()
        self.reset()

    def reset(self):
        shape = self.bench.bench_region.shape
        self._free_count = np.zeros(shape, np.int16)
        self._occ_age = np.full(shape, 10_000, np.int16)   # frames since last occupied
        self._tall_streak = np.zeros(shape, np.int16)

    def update(self, depth: np.ndarray, detections: list[Detection] | None = None) -> FreeSpace:
        delta = self.bench.delta(depth)
        valid = np.isfinite(delta)

        # Judge "tall" on a locally averaged height: with mm-level noise, single pixels of a
        # thick puddle poke above the cutoff and would turn the puddle into "equipment".
        h_tall = nan_box(delta, valid, self.tall_smooth) if self.tall_smooth > 0 else delta
        with np.errstate(invalid="ignore"):
            tall_now = np.isfinite(h_tall) & (h_tall > self.occupied_height)
        # Equipment is tall frame after frame; noise is not. No lag when an object leaves.
        self._tall_streak = np.where(tall_now, np.minimum(self._tall_streak + 1, 10_000), 0).astype(np.int16)
        # ...but anything clearly tall (a hand, the arm) is occupied at once: otherwise the
        # leading edge of a moving hand is "free" for a frame and reads as a raised ring.
        with np.errstate(invalid="ignore"):
            instant = np.isfinite(h_tall) & (h_tall > self.instant_tall)
        tall = np.where((self._tall_streak >= self.tall_confirm) | instant, 255, 0).astype(np.uint8)
        tall = cv2.morphologyEx(tall, cv2.MORPH_OPEN, _ellipse(1))
        if self.min_tall_area > 0:
            n, lab, st, _ = cv2.connectedComponentsWithStats(tall, connectivity=8)
            keep = np.zeros(n, bool)
            keep[1:] = st[1:, cv2.CC_STAT_AREA] >= self.min_tall_area
            tall = np.where(keep[lab], 255, 0).astype(np.uint8)

        boxes = np.zeros_like(tall)
        if self.use_boxes and detections:
            m = self.box_margin
            for det in detections:
                x1, y1, x2, y2 = det.xyxy
                cv2.rectangle(boxes, (x1 - m, y1 - m), (x2 + m, y2 + m), 255, -1)

        # Depth holes right next to equipment are glass walls, not spill. Only the part within
        # glass_reach_px counts: an overflow pooling round a beaker's base runs further out,
        # and that part must stay visible to the spill detector.
        holes = np.where(~valid & (self.bench.bench_region > 0), 255, 0).astype(np.uint8)
        glass = np.zeros_like(tall)
        if holes.any():
            near = cv2.dilate(cv2.bitwise_or(tall, boxes), _ellipse(self.glass_reach))
            glass = cv2.bitwise_and(holes, near)

        occ_now = cv2.bitwise_or(cv2.bitwise_or(tall, boxes), glass)
        if self.edge_margin > 0:
            occ_now = cv2.dilate(occ_now, _ellipse(self.edge_margin))

        # Hold occupancy for a few frames after it vanishes.
        self._occ_age = np.where(occ_now > 0, 0, np.minimum(self._occ_age + 1, 10_000)).astype(np.int16)
        occupied = np.where(self._occ_age <= self.hold_frames, 255, 0).astype(np.uint8)

        free_now = cv2.bitwise_and(self._bench, cv2.bitwise_not(occupied))
        self._free_count = np.where(free_now > 0, np.minimum(self._free_count + 1, 10_000),
                                    0).astype(np.int16)
        free = np.where(self._free_count >= self.settle_frames, 255, 0).astype(np.uint8)
        return FreeSpace(free, free_now, occupied, tall, glass, delta)
