"""RGB-D frame sources: an Intel RealSense camera, or a folder of recorded frames.

Every source yields RGBDFrame objects whose depth is already aligned to the colour image,
so pixel (v, u) in `color` and `depth` look at the same point on the bench. Depth is in
metres (float32); 0 means "no depth" (the camera could not measure that pixel), which
matters here: clear liquids and glass often show up as exactly that.

Recorded layout (written by scripts/record_rgbd.py):
    <dir>/intrinsics.json          {"fx", "fy", "cx", "cy", "width", "height"}
    <dir>/frame_000001.npz         color (HxWx3 uint8 BGR), depth_m (HxW float32, metres), t
                                   (depth_mm as uint16 millimetres is also accepted)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def rays(self) -> np.ndarray:
        """HxWx3 camera rays (x/z, y/z, 1) for every pixel: point = depth * ray."""
        u = (np.arange(self.width, dtype=np.float32) - self.cx) / self.fx
        v = (np.arange(self.height, dtype=np.float32) - self.cy) / self.fy
        uu, vv = np.meshgrid(u, v)
        return np.dstack([uu, vv, np.ones_like(uu)])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        return cls(float(d["fx"]), float(d["fy"]), float(d["cx"]), float(d["cy"]),
                   int(d["width"]), int(d["height"]))


@dataclass
class RGBDFrame:
    idx: int
    timestamp: float
    color: np.ndarray        # HxWx3 uint8, BGR
    depth: np.ndarray        # HxW float32, metres, 0 = invalid
    intrinsics: Intrinsics

    @property
    def valid(self) -> np.ndarray:
        return self.depth > 0


class RealSenseSource:
    """Intel RealSense D4xx (D405 for <0.5 m working distance, D435/D455 further away).

    Hole filling is deliberately OFF: a patch of bench that suddenly stops returning depth
    is one of our spill cues, so we must not paint over it.
    """

    def __init__(self, width: int = 848, height: int = 480, fps: int = 30,
                 serial: str | None = None, spatial_filter: bool = True,
                 temporal_filter: bool = True, emitter: bool = True):
        import pyrealsense2 as rs  # local import: only needed with a real camera

        self.rs = rs
        self.pipe = rs.pipeline()
        conf = rs.config()
        if serial:
            conf.enable_device(serial)
        conf.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        conf.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipe.start(conf)
        dev = profile.get_device()
        depth_sensor = dev.first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)

        self.align = rs.align(rs.stream.color)
        self.filters = []
        if spatial_filter:
            self.filters.append(rs.spatial_filter())
        if temporal_filter:
            t = rs.temporal_filter()
            if t.supports(rs.option.holes_fill):
                t.set_option(rs.option.holes_fill, 0)   # "disabled": keep holes as holes
            self.filters.append(t)

        cs = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = Intrinsics(cs.fx, cs.fy, cs.ppx, cs.ppy, cs.width, cs.height)
        self.fps = float(fps)
        self.is_file = False
        self._idx = 0
        self._t0 = time.time()
        # Auto-exposure needs a moment; throw the first frames away.
        for _ in range(15):
            self.pipe.wait_for_frames()

    def read(self) -> RGBDFrame | None:
        frames = self.align.process(self.pipe.wait_for_frames())
        d, c = frames.get_depth_frame(), frames.get_color_frame()
        if not d or not c:
            return None
        for f in self.filters:
            d = f.process(d)
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        color = np.asanyarray(c.get_data()).copy()
        self._idx += 1
        return RGBDFrame(self._idx, time.time() - self._t0, color, depth, self.intrinsics)

    def frames(self):
        while True:
            f = self.read()
            if f is None:
                return
            yield f

    def release(self):
        self.pipe.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class RecordedRGBDSource:
    """Replays a folder written by scripts/record_rgbd.py (or by hand / by a simulator)."""

    def __init__(self, folder: str | Path, loop: bool = False):
        self.folder = Path(folder)
        self.files = sorted(self.folder.glob("frame_*.npz"))
        if not self.files:
            raise RuntimeError(f"No frame_*.npz files in {self.folder}")
        with open(self.folder / "intrinsics.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.intrinsics = Intrinsics.from_dict(meta)
        self.fps = float(meta.get("fps", 30.0))
        self.loop = loop
        self.is_file = True
        self._i = 0

    def read(self) -> RGBDFrame | None:
        if self._i >= len(self.files):
            if not self.loop:
                return None
            self._i = 0
        z = np.load(self.files[self._i])
        self._i += 1
        if "depth_m" in z:
            depth = z["depth_m"].astype(np.float32)
        else:
            depth = z["depth_mm"].astype(np.float32) / 1000.0
        t = float(z["t"]) if "t" in z else self._i / self.fps
        return RGBDFrame(self._i, t, z["color"], depth, self.intrinsics)

    def frames(self):
        while True:
            f = self.read()
            if f is None:
                return
            yield f

    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class RGBDRecorder:
    """Writes frames in the layout RecordedRGBDSource reads."""

    def __init__(self, folder: str | Path, intrinsics: Intrinsics, fps: float = 30.0):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = intrinsics.to_dict() | {"fps": fps}
        with open(self.folder / "intrinsics.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        self.n = 0

    def write(self, frame: RGBDFrame):
        self.n += 1
        # float32 metres, not uint16 mm: a D405 resolves ~0.1 mm and spills are 1-3 mm thick.
        np.savez_compressed(self.folder / f"frame_{self.n:06d}.npz",
                            color=frame.color, depth_m=frame.depth.astype(np.float32),
                            t=frame.timestamp)


def open_rgbd_source(cfg: dict, override: str | None = None):
    """`override` (or depth.source in config): "realsense" or a recorded folder path."""
    d = cfg.get("depth", {})
    source = override if override is not None else d.get("source", "realsense")
    if str(source).lower() == "realsense":
        rs_cfg = d.get("realsense", {})
        return RealSenseSource(rs_cfg.get("width", 848), rs_cfg.get("height", 480),
                               rs_cfg.get("fps", 30), rs_cfg.get("serial"),
                               rs_cfg.get("spatial_filter", True),
                               rs_cfg.get("temporal_filter", True),
                               rs_cfg.get("emitter", True))
    return RecordedRGBDSource(source)
