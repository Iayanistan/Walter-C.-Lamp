"""Live depth + colour spill demo (RGB-D camera).

    python scripts/run_depth_demo.py                           # RealSense, models/bench.npz
    python scripts/run_depth_demo.py --source synthetic        # no hardware: scripted bench story
    python scripts/run_depth_demo.py --source data/rgbd/spill_01 --record out.mp4
    python scripts/run_depth_demo.py --no-detector             # skip YOLO (depth + colour only)

If the bench file is missing (or --calibrate), the first depth.calibration.frames frames
are used to calibrate, so start with the bench clear.

Keys: q quit | r reset protocol | b re-calibrate bench (clear it first) | c acknowledge spill
      f toggle free-space layer | d toggle depth heat map | s snapshot
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillpoc import load_config, resolve  # noqa: E402
from spillpoc.bench_model import BenchModel  # noqa: E402
from spillpoc.depth_spill import DepthSpillDetector, DepthSpillReport  # noqa: E402
from spillpoc.events import EventLog  # noqa: E402
from spillpoc.free_space import FreeSpaceModel  # noqa: E402
from spillpoc.material_segmenter import MaterialSegmenter  # noqa: E402
from spillpoc.overlay import depth_inset, draw_free_space, draw_panel, draw_scene  # noqa: E402
from spillpoc.protocol import Protocol  # noqa: E402
from spillpoc.rgbd import RGBDFrame, open_rgbd_source  # noqa: E402
from spillpoc.scene import SceneState  # noqa: E402
from spillpoc.synthetic import ScriptedDemoSource  # noqa: E402


class DepthPipeline:
    """RGB-D frame in -> free space, spill report, protocol events. Shared with evaluation."""

    def __init__(self, cfg: dict, log: EventLog | None = None, use_detector: bool = True,
                 bench: BenchModel | None = None):
        self.cfg = cfg
        self.log = log
        self.detector = None
        if use_detector:
            from spillpoc.vessel_detector import VesselDetector  # needs ultralytics
            self.detector = VesselDetector(cfg)
        self.segmenter = MaterialSegmenter(cfg)
        self.protocol = Protocol(cfg)
        self.cal_frames = int(cfg.get("depth", {}).get("calibration", {}).get("frames", 30))
        self._cal: list[tuple[np.ndarray, dict]] = []
        self.bench: BenchModel | None = None
        self.show_free, self.show_depth = True, False
        self._fps_t, self._fps = time.time(), 0.0
        self.last_fs = None
        if bench is not None:
            self._use_bench(bench)

    def _use_bench(self, bench: BenchModel):
        self.bench = bench
        self.free_space = FreeSpaceModel(bench, self.cfg)
        self.spills = DepthSpillDetector(bench, self.cfg)

    def _emit(self, events, frame):
        for kind, fields in events:
            if self.log:
                self.log.log(kind, **fields)
                if kind == "spill_halt" and self.cfg["output"].get("save_spill_snapshots", True):
                    self.log.snapshot(frame, "spill")

    def process(self, f: RGBDFrame) -> tuple[SceneState, DepthSpillReport]:
        dets = self.detector.detect(f.color) if self.detector else []
        masks = self.segmenter.segment(f.color)
        scene = SceneState(f.idx, f.timestamp, f.color, dets, masks)

        if self.bench is None:
            self._cal.append((f.depth, masks))
            if len(self._cal) >= self.cal_frames:
                c = self.cfg.get("depth", {}).get("calibration", {})
                bench = BenchModel.calibrate([d for d, _ in self._cal], f.intrinsics,
                                             inlier_tol=float(c.get("inlier_tol_m", 0.004)),
                                             min_valid_fraction=float(c.get("min_valid_fraction", 0.8)),
                                             smooth_px=int(c.get("smooth_px", 0)),
                                             ema_alpha=float(self.cfg.get("depth", {}).get("spill", {})
                                                             .get("ema_alpha", 1.0)))
                bench.set_color_baseline([m for _, m in self._cal])
                self._cal.clear()
                self._use_bench(bench)
                self._emit([("bench_calibrated", {"tilt_deg": round(bench.tilt_deg, 1),
                                                  "noise_mm": round(bench.noise_floor_m * 1000, 2)})],
                           f.color)
            return scene, DepthSpillReport()

        fs = self.free_space.update(f.depth, dets)
        self.last_fs = fs
        report = self.spills.update(fs, masks)
        events = self.protocol.update(scene, report)
        if report.just_cleared:
            events.append(("spill_cleared", {}))
        self._emit(events, f.color)
        return scene, report

    def status(self) -> str:
        if self.bench is None:
            return f"calibrating {len(self._cal)}/{self.cal_frames}"
        free = self.last_fs.free_fraction if self.last_fs is not None else 0.0
        return f"free {free:.0%}  noise {self.bench.noise_floor_m * 1000:.1f}mm"

    def render(self, scene: SceneState, report: DepthSpillReport) -> np.ndarray:
        now = time.time()
        dt, self._fps_t = now - self._fps_t, now
        self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if dt > 0 else self._fps
        out = scene.frame
        fs = self.last_fs
        if self.show_free and fs is not None:
            out = draw_free_space(out, fs.free, fs.occupied, report.cue_masks)
        scene_for_draw = SceneState(scene.frame_idx, scene.timestamp, out, scene.detections, {})
        out = draw_scene(out, scene_for_draw, report, False)
        if self.show_depth and fs is not None:
            inset = depth_inset(fs.delta, fs.free, width=min(320, out.shape[1] // 3))
            out[-inset.shape[0]:, -inset.shape[1]:] = inset
        label = self.detector.weights_label if self.detector else "no detector (depth+colour)"
        recent = list(self.log.recent) if self.log else []
        return draw_panel(out, self.protocol, report, scene, self._fps, label, recent, self.status(),
                          keys="q quit  r reset  b recalibrate  c ack  f free  d depth  s snap")

    def reset(self, frame):
        self.protocol.reset()
        if self.bench is not None:
            self.spills.reset()
            self.free_space.reset()
        if self.detector:
            self.detector.reset_memory()
        self._emit([("reset", {})], frame)

    def recalibrate(self, frame):
        self.bench = None
        self._cal.clear()
        self.last_fs = None
        self._emit([("bench_recalibrate", {})], frame)

    def acknowledge(self, frame):
        if self.bench is not None:
            self.spills.reset()
        self._emit(self.protocol.acknowledge_spill(), frame)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None, help='"realsense", "synthetic" or a recorded folder')
    ap.add_argument("--calibrate", action="store_true", help="ignore the saved bench file")
    ap.add_argument("--no-detector", action="store_true")
    ap.add_argument("--record", default=None, help="write the annotated output to this mp4")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    synthetic = args.source == "synthetic"
    bench = None
    bench_file = resolve(cfg.get("depth", {}).get("bench_file", "models/bench.npz"))
    if not (args.calibrate or synthetic) and bench_file.exists():
        bench = BenchModel.load(bench_file)
        print(f"bench: {bench_file} (tilt {bench.tilt_deg:.1f} deg)")

    log = EventLog(resolve(cfg["output"]["runs_dir"]))
    print(f"run dir: {log.run_dir}")
    pipe = DepthPipeline(cfg, log, use_detector=not (args.no_detector or synthetic), bench=bench)
    win = cfg["output"].get("window_name", "Spill Detection PoC") + " (depth)"
    writer = None
    if not args.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    src = ScriptedDemoSource() if synthetic else open_rgbd_source(cfg, args.source)
    reason = "end of source"
    try:
        with src:
            for f in src.frames():
                scene, report = pipe.process(f)
                view = pipe.render(scene, report)
                if args.record:
                    if writer is None:
                        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.fps, (view.shape[1], view.shape[0]))
                    writer.write(view)
                if args.no_window:
                    continue
                cv2.imshow(win, view)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    reason = "quit key"
                    break
                elif k == ord("r"):
                    pipe.reset(f.color)
                elif k == ord("b"):
                    pipe.recalibrate(f.color)
                elif k == ord("c"):
                    pipe.acknowledge(f.color)
                elif k == ord("f"):
                    pipe.show_free = not pipe.show_free
                elif k == ord("d"):
                    pipe.show_depth = not pipe.show_depth
                elif k == ord("s"):
                    print("saved", log.snapshot(view, "snap"))
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    reason = "window closed"
                    break
    except KeyboardInterrupt:
        reason = "ctrl-c"
    finally:
        if writer:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        log.log("run_end", state=pipe.protocol.state, reason=reason)
        log.close()
        print(f"stopped ({reason}); events in {log.run_dir}")


if __name__ == "__main__":
    main()
