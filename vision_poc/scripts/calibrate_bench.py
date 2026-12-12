"""Calibrate the empty-bench model for depth spill detection -> models/bench.npz.

    python scripts/calibrate_bench.py                       # RealSense, live preview
    python scripts/calibrate_bench.py --roi                 # also click the bench outline
    python scripts/calibrate_bench.py --source data/rgbd/empty_bench --auto

Clear the bench (equipment may stay, but an empty bench gives the best baseline), keep
hands out of view, press SPACE. It captures depth.calibration.frames frames, fits the bench
plane, stores per-pixel height + noise, and the bench colours that already look like a
material. Re-run whenever the camera or bench moves.

With --roi: left-click the corners of the bench top, right-click (or Enter) to finish.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillpoc import load_config, resolve  # noqa: E402
from spillpoc.bench_model import BenchModel  # noqa: E402
from spillpoc.material_segmenter import MaterialSegmenter  # noqa: E402
from spillpoc.overlay import depth_inset  # noqa: E402
from spillpoc.rgbd import open_rgbd_source  # noqa: E402


def pick_roi(frame: np.ndarray) -> np.ndarray | None:
    pts: list[tuple[int, int]] = []
    done = [False]
    win = "click bench corners (right-click / Enter = done)"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            done[0] = True

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while not done[0]:
        view = frame.copy()
        if pts:
            cv2.polylines(view, [np.array(pts)], len(pts) > 2, (0, 255, 0), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10):
            done[0] = True
        elif k == 27:
            pts.clear()
            break
    cv2.destroyWindow(win)
    if len(pts) < 3:
        return None
    roi = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(roi, [np.array(pts)], 255)
    return roi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None, help='"realsense" or a recorded folder')
    ap.add_argument("--out", default=None, help="default: depth.bench_file from config")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--roi", action="store_true", help="click the bench outline first")
    ap.add_argument("--auto", action="store_true", help="no preview; start capturing at once")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc = cfg.get("depth", {})
    cal = dc.get("calibration", {})
    n_frames = args.frames or int(cal.get("frames", 30))
    out = resolve(args.out or dc.get("bench_file", "models/bench.npz"))
    seg = MaterialSegmenter(cfg)

    with open_rgbd_source(cfg, args.source) as src:
        first = src.read()
        if first is None:
            sys.exit("source returned no frames")
        roi = pick_roi(first.color) if args.roi and not args.auto else None

        if not args.auto:
            win = "calibrate bench: clear it, hands out, SPACE to capture, q to quit"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            for f in src.frames():
                valid = f.valid.mean()
                view = f.color.copy()
                cv2.putText(view, f"depth valid {valid:.0%}  -  SPACE captures {n_frames} frames",
                            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow(win, view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord(" "):
                    break
                if k in (ord("q"), 27):
                    return
            cv2.destroyWindow(win)

        depths, masks = [], []
        for f in src.frames():
            depths.append(f.depth)
            masks.append(seg.segment(f.color))
            last = f
            if len(depths) >= n_frames:
                break
    if len(depths) < 3:
        sys.exit(f"only {len(depths)} frames captured; need at least 3")

    bench = BenchModel.calibrate(depths, last.intrinsics, roi=roi,
                                 inlier_tol=float(cal.get("inlier_tol_m", 0.004)),
                                 min_valid_fraction=float(cal.get("min_valid_fraction", 0.8)),
                                 smooth_px=int(cal.get("smooth_px", 0)),
                                 ema_alpha=float(dc.get("spill", {}).get("ema_alpha", 1.0)))
    bench.set_color_baseline(masks)
    bench.save(out)

    sp = dc.get("spill", {})
    k = float(sp.get("k_sigma", 4.0))
    smallest = max(float(sp.get("raised_min_m", 0.0015)), k * bench.smooth_noise_floor_m)
    print(f"saved {out}")
    print(f"  camera {bench.camera_height_m * 100:.1f} cm from bench, tilted {bench.tilt_deg:.1f} deg")
    print(f"  bench covers {np.count_nonzero(bench.bench_region) / bench.bench_region.size:.0%} of the image")
    print(f"  depth noise on bench (median per-pixel std): {bench.noise_floor_m * 1000:.2f} mm")
    if bench.smooth_px:
        print(f"  ...averaged over {2 * bench.smooth_px + 1}px windows and time: "
              f"{bench.smooth_noise_floor_m * 1000:.2f} mm (measured, includes noise correlation)")
    print(f"  smallest raised spill depth can see: ~{smallest * 1000:.1f} mm thick "
          f"(and roughly {2 * bench.smooth_px + 1}px or more across)")
    if smallest > 0.004:
        print("  NOTE: thin puddles will rely on colour and the hole/sunk cues. Move the camera "
              "closer, raise depth.calibration.smooth_px, or confirm close-up with a wrist camera.")
    for name, m in bench.color_baseline.items():
        frac = np.count_nonzero(m & bench.bench_region) / max(1, np.count_nonzero(bench.bench_region))
        if frac > 0.01:
            print(f"  NOTE: {frac:.0%} of the bench already looks like '{name}'; those pixels are ignored.")

    preview = out.with_suffix(".png")
    tint = last.color.copy()
    tint[bench.bench_region == 0] = (tint[bench.bench_region == 0] * 0.3).astype(np.uint8)
    inset = depth_inset(bench.height(depths[-1]), bench.bench_region, 0.02, tint.shape[1])
    cv2.imwrite(str(preview), np.vstack([tint, inset[:, :tint.shape[1]]]))
    print(f"  preview: {preview}")


if __name__ == "__main__":
    main()
