"""Record aligned colour + depth from the RealSense for offline tuning and evaluation.

    python scripts/record_rgbd.py data/rgbd/empty_bench          # SPACE start/stop, q quit
    python scripts/record_rgbd.py data/rgbd/spill_01 --seconds 20 # record 20 s straight away

The folder can then stand in for the camera anywhere a --source is accepted:
    python scripts/calibrate_bench.py --source data/rgbd/empty_bench --auto
    python scripts/run_depth_demo.py --source data/rgbd/spill_01
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillpoc import load_config  # noqa: E402
from spillpoc.rgbd import RealSenseSource, RGBDRecorder  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seconds", type=float, default=None, help="record this long without a window")
    args = ap.parse_args()

    rs_cfg = load_config(args.config).get("depth", {}).get("realsense", {})
    with RealSenseSource(rs_cfg.get("width", 848), rs_cfg.get("height", 480), rs_cfg.get("fps", 30),
                         rs_cfg.get("serial"), rs_cfg.get("spatial_filter", True),
                         rs_cfg.get("temporal_filter", True), rs_cfg.get("emitter", True)) as src:
        rec = RGBDRecorder(args.out, src.intrinsics, src.fps)
        recording = args.seconds is not None
        t_end = time.time() + args.seconds if args.seconds else None
        win = "record_rgbd: SPACE start/stop, q quit"
        if t_end is None:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        for f in src.frames():
            if recording:
                rec.write(f)
            if t_end is not None:
                if time.time() >= t_end:
                    break
                continue
            dvis = cv2.applyColorMap(cv2.convertScaleAbs(f.depth, alpha=255 / 1.0), cv2.COLORMAP_TURBO)
            view = np.hstack([f.color, dvis])
            cv2.putText(view, f"{'REC' if recording else 'idle'}  {rec.n} frames", (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if recording else (200, 200, 200), 2)
            cv2.imshow(win, view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                recording = not recording
            elif k in (ord("q"), 27):
                break
        cv2.destroyAllWindows()
    print(f"wrote {rec.n} frames to {args.out}")


if __name__ == "__main__":
    main()
