"""Synthetic RGB-D bench scenes: tests and a hardware-free demo of the depth pipeline.

A tilted camera looks at a flat bench. You place boxes (equipment) and spills on it in
pixel coordinates and the scene renders a colour image plus a noisy depth image by
intersecting each pixel's ray with "bench plane raised by h".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .rgbd import Intrinsics, RGBDFrame


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


@dataclass
class Item:
    kind: str                         # "box" | "spill"
    rect: tuple[int, int, int, int]   # x1, y1, x2, y2 in pixels (spills: ellipse bounds)
    height_m: float = 0.0             # box height, or spill thickness
    color_bgr: tuple[int, int, int] = (60, 60, 60)
    depth_mode: str = "raised"        # spills: "raised" | "hole" (clear/specular) | "sunk" | "none"
    glass: bool = False               # boxes: return no depth on the outline (glass walls)


@dataclass
class SyntheticBench:
    width: int = 640
    height: int = 480
    fx: float = 600.0
    camera_height_m: float = 0.55     # distance from camera to bench along the bench normal
    tilt_deg: float = 25.0
    noise_m: float = 0.0004           # depth noise std (D405-ish at this range)
    noise_corr_px: float = 0.0        # spatial correlation of the noise (stereo matching
                                      # windows make neighbours err together); 0 = independent
    bench_bgr: tuple[int, int, int] = (190, 190, 185)
    seed: int = 0
    items: list[Item] = field(default_factory=list)

    def __post_init__(self):
        self.intr = Intrinsics(self.fx, self.fx, self.width / 2, self.height / 2, self.width, self.height)
        # Bench normal in camera coordinates: (0, 0, -1) when looking straight down, then tilted.
        self.normal = _rot_x(self.tilt_deg) @ np.array([0.0, 0.0, -1.0])
        self.d = self.camera_height_m
        self._ndotr = (self.intr.rays() @ self.normal).astype(np.float32)
        self.rng = np.random.default_rng(self.seed)
        self._i = 0

    def add_box(self, rect, height_m=0.08, color=(40, 90, 160), glass=False):
        self.items.append(Item("box", rect, height_m, color, glass=glass))
        return self

    def add_spill(self, rect, thickness_m=0.003, color=(170, 110, 30), depth_mode="raised"):
        self.items.append(Item("spill", rect, thickness_m, color, depth_mode))
        return self

    def clear(self):
        self.items.clear()
        return self

    def render(self) -> RGBDFrame:
        H, W = self.height, self.width
        h_map = np.zeros((H, W), np.float32)
        color = np.full((H, W, 3), self.bench_bgr, np.uint8)
        hole = np.zeros((H, W), bool)
        sunk = np.zeros((H, W), bool)
        for it in self.items:
            x1, y1, x2, y2 = it.rect
            m = np.zeros((H, W), np.uint8)
            if it.kind == "box":
                cv2.rectangle(m, (x1, y1), (x2, y2), 255, -1)
                h_map[m > 0] = np.maximum(h_map[m > 0], it.height_m)
                color[m > 0] = it.color_bgr
                if it.glass:
                    outline = np.zeros_like(m)
                    cv2.rectangle(outline, (x1, y1), (x2, y2), 255, 5)
                    hole |= outline > 0
            else:
                cv2.ellipse(m, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2),
                            0, 0, 360, 255, -1)
                sel = (m > 0) & (h_map < 0.005)
                color[sel] = it.color_bgr
                if it.depth_mode == "raised":
                    h_map[sel] = np.maximum(h_map[sel], it.height_m)
                elif it.depth_mode == "hole":
                    hole |= sel
                elif it.depth_mode == "sunk":
                    sunk |= sel
        h_map[sunk] = -0.03                 # mirror: looks 3 cm below the bench
        depth = ((h_map - self.d) / self._ndotr).astype(np.float32)
        noise = self.rng.normal(0, 1, depth.shape).astype(np.float32)
        if self.noise_corr_px > 0:
            noise = cv2.GaussianBlur(noise, (0, 0), self.noise_corr_px)
            noise /= max(1e-9, float(noise.std()))
        depth += noise * np.float32(self.noise_m)
        depth[hole] = 0
        noisy_color = np.clip(color.astype(np.int16) + self.rng.integers(-4, 5, color.shape), 0, 255)
        self._i += 1
        return RGBDFrame(self._i, self._i / 30.0, noisy_color.astype(np.uint8), depth, self.intr)


class ScriptedDemoSource:
    """A 10 s bench story for the hardware-free demo (`run_depth_demo.py --source synthetic`).

      0-1.3 s   empty bench (the demo calibrates on these frames)
      1.3 s     beaker, scale and a clear glass dish appear
      2.7-4 s   a hand sweeps across the bench          -> must NOT alarm
      5 s+      blue liquid spreads beside the beaker   -> colour + depth
      6 s+      a clear-water puddle appears             -> depth only (no colour)
    """

    def __init__(self, n_frames: int = 300, **bench_kwargs):
        self.sb = SyntheticBench(**bench_kwargs)
        self.intrinsics = self.sb.intr
        self.n = n_frames
        self.fps = 30.0
        self.is_file = True
        self._k = 0

    def read(self) -> RGBDFrame | None:
        if self._k >= self.n:
            return None
        k = self._k
        self._k += 1
        sb = self.sb.clear()
        if k >= 40:
            sb.add_box((80, 60, 180, 200), 0.10, (40, 90, 160))           # beaker
            sb.add_box((440, 70, 600, 170), 0.04, (70, 70, 70))           # scale
            sb.add_box((470, 280, 590, 380), 0.015, (200, 200, 200), True)  # glass dish, 15 mm rim
        if 80 <= k < 120:
            x = 40 + (k - 80) * 14
            sb.add_box((x, 220, x + 120, 300), 0.12, (120, 160, 210))     # hand
        if k >= 150:
            r = min(60, (k - 150) * 2)
            sb.add_spill((200 - r, 190 - r // 2, 200 + r, 190 + r // 2), 0.003, (170, 110, 30))
        if k >= 180:
            r = min(50, (k - 180) * 2)
            sb.add_spill((330 - r, 380 - r // 2, 330 + r, 380 + r // 2), 0.0, sb.bench_bgr, "hole")
        return sb.render()

    def frames(self):
        while (f := self.read()) is not None:
            yield f

    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
