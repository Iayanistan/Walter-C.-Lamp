"""Depth + colour spill pipeline on synthetic RGB-D scenes (no camera, GPU or YOLO needed).

    python -m pytest vision_poc/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spillpoc import load_config  # noqa: E402
from spillpoc.bench_model import BenchModel, fit_plane_ransac  # noqa: E402
from spillpoc.depth_spill import DepthSpillDetector  # noqa: E402
from spillpoc.free_space import FreeSpaceModel  # noqa: E402
from spillpoc.material_segmenter import MaterialSegmenter  # noqa: E402
from spillpoc.rgbd import RecordedRGBDSource, RGBDRecorder  # noqa: E402
from spillpoc.scene import Detection  # noqa: E402
from spillpoc.synthetic import SyntheticBench  # noqa: E402

BLUE_DYE = (170, 110, 30)     # BGR, inside config.yaml's default liquid HSV range
BEAKER = (80, 60, 180, 200)
SPILL = (250, 320, 340, 380)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def calibrated(sb: SyntheticBench, n: int = 25) -> BenchModel:
    return BenchModel.calibrate([sb.render().depth for _ in range(n)], sb.intr)


def run(sb, bench, cfg, frames, detections=None, segment=False, det=None, fsm=None):
    fsm = fsm or FreeSpaceModel(bench, cfg)
    det = det or DepthSpillDetector(bench, cfg)
    seg = MaterialSegmenter(cfg) if segment else None
    reports, fs = [], None
    for _ in range(frames):
        f = sb.render()
        fs = fsm.update(f.depth, detections)
        reports.append(det.update(fs, seg.segment(f.color) if seg else None))
    return reports, fs


# ---- bench model ---------------------------------------------------------------------
@pytest.mark.parametrize("tilt", [0.0, 25.0, 45.0])
def test_plane_fit_recovers_tilted_bench(tilt):
    sb = SyntheticBench(tilt_deg=tilt).add_box(BEAKER, 0.09)   # equipment present at calibration
    bm = calibrated(sb)
    assert abs(bm.tilt_deg - tilt) < 0.2
    assert abs(bm.camera_height_m - sb.camera_height_m) < 0.002
    assert bm.noise_floor_m < 0.001
    # The beaker's footprint still counts as bench (holes filled), with the plane as fallback.
    x1, y1, x2, y2 = BEAKER
    assert (bm.bench_region[y1:y2, x1:x2] > 0).mean() > 0.95
    assert not bm.baseline_valid[(y1 + y2) // 2, (x1 + x2) // 2]


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-0.3, 0.3, (2000, 2))
    pts = np.column_stack([xy, np.full(2000, 0.5)])
    pts[:400, 2] -= rng.uniform(0.02, 0.2, 400)           # 20 % junk above the bench
    n, d, inl = fit_plane_ransac(pts, 0.002)
    assert abs(abs(n[2]) - 1) < 1e-6 and abs(d - 0.5) < 1e-6 and inl.sum() == 1600


def test_bench_model_save_load_roundtrip(tmp_path):
    sb = SyntheticBench()
    bm = calibrated(sb, 10)
    bm.color_baseline["liquid"] = np.zeros((sb.height, sb.width), np.uint8)
    bm.save(tmp_path / "bench.npz")
    bm2 = BenchModel.load(tmp_path / "bench.npz")
    f = sb.render()
    np.testing.assert_allclose(bm.delta(f.depth), bm2.delta(f.depth), atol=1e-6, equal_nan=True)
    assert "liquid" in bm2.color_baseline


def test_recorder_roundtrip_keeps_submillimetre_depth(tmp_path):
    sb = SyntheticBench()
    rec = RGBDRecorder(tmp_path, sb.intr)
    f = sb.render()
    rec.write(f)
    g = RecordedRGBDSource(tmp_path).read()
    np.testing.assert_array_equal(f.depth, g.depth)
    assert g.intrinsics == sb.intr


# ---- free space ------------------------------------------------------------------------
def test_free_space_excludes_equipment_and_keeps_open_bench(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_box(BEAKER, 0.09)
    _, fs = run(sb, bm, cfg, 8)
    x1, y1, x2, y2 = BEAKER
    assert (fs.free[y1:y2, x1:x2] == 0).all()
    assert (fs.free[300:400, 400:600] > 0).all()
    assert 0.8 < fs.free_fraction < 0.95


def test_detector_box_and_glass_walls_are_occupied(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    # A clear beaker: depth sees through it (no height) but its walls return no depth.
    sb.add_box((400, 80, 470, 220), height_m=0.0, glass=True)
    yolo = [Detection("beaker", (400, 80, 470, 220), 0.9)]
    _, fs_no_yolo = run(sb, bm, cfg, 8)
    _, fs_yolo = run(sb, bm, cfg, 8, detections=yolo)
    assert (fs_yolo.free[80:220, 400:470] == 0).all()
    # Without the detector the see-through middle is (wrongly but unavoidably) free bench...
    assert fs_no_yolo.free[150, 435] > 0
    # ...but the no-depth walls are not reported as a clear-liquid spill either way.
    reps, _ = run(sb, bm, cfg, 10, detections=yolo)
    assert not reps[-1].active


def test_free_space_settles_after_a_hand_passes(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    fsm = FreeSpaceModel(bm, cfg)
    det = DepthSpillDetector(bm, cfg)
    run(sb, bm, cfg, 6, fsm=fsm, det=det)
    sb.add_box((200, 200, 360, 300), 0.15)                # hand/arm over the bench
    reps, fs = run(sb, bm, cfg, 5, fsm=fsm, det=det)
    assert fs.free[250, 280] == 0
    sb.clear()
    reps2, fs2 = run(sb, bm, cfg, 1, fsm=fsm, det=det)
    assert fs2.free[250, 280] == 0                         # held + not yet settled
    reps3, fs3 = run(sb, bm, cfg, 15, fsm=fsm, det=det)
    assert fs3.free[250, 280] > 0
    assert not any(r.active for r in reps + reps2 + reps3)


# ---- spill cues ------------------------------------------------------------------------
def test_clean_bench_has_no_false_alarms(cfg):
    sb = SyntheticBench(tilt_deg=35, noise_m=0.0008, seed=3).add_box(BEAKER, 0.09)
    bm = calibrated(sb)
    sb.add_box((420, 60, 520, 160), 0.05)
    reps, _ = run(sb, bm, cfg, 90, segment=True)
    assert not any(r.blobs for r in reps)


def test_raised_spill_detected_by_depth_alone(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_spill(SPILL, 0.003, color=sb.bench_bgr)        # same colour as bench: colour is blind
    reps, _ = run(sb, bm, cfg, 10, segment=True)
    assert reps[-1].active
    b = reps[-1].blobs[0]
    assert b.material == "residue" and b.color_area == 0 and b.cue_areas["raised"] > 0


@pytest.mark.parametrize("mode", ["hole", "sunk"])
def test_clear_liquid_detected_from_depth_dropout(cfg, mode):
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_spill(SPILL, color=sb.bench_bgr, depth_mode=mode)
    reps, _ = run(sb, bm, cfg, 10, segment=True)
    assert reps[-1].active and reps[-1].materials == ["clear_liquid"]


def test_coloured_flat_stain_detected_by_colour_alone(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_spill(SPILL, color=BLUE_DYE, depth_mode="none")
    reps, _ = run(sb, bm, cfg, 10, segment=True)
    assert reps[-1].active and reps[-1].materials == ["liquid"]


def test_fusion_both_needs_colour_and_depth(cfg):
    strict = {**cfg, "depth": {**cfg["depth"], "spill": {**cfg["depth"]["spill"], "fusion": "both"}}}
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_spill(SPILL, color=BLUE_DYE, depth_mode="none")
    reps, _ = run(sb, bm, strict, 10, segment=True)
    assert not reps[-1].active
    sb.clear().add_spill(SPILL, 0.003, color=BLUE_DYE)
    reps, _ = run(sb, bm, strict, 10, segment=True)
    assert reps[-1].active and reps[-1].materials == ["liquid"]


def test_dye_inside_a_vessel_is_not_a_spill(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_box(BEAKER, 0.09, color=BLUE_DYE)               # a beaker full of blue liquid
    reps, _ = run(sb, bm, cfg, 10, segment=True, detections=[Detection("beaker", BEAKER, 0.9)])
    assert not any(r.blobs for r in reps)


def test_overflow_round_a_glass_beaker_is_still_seen(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    sb.add_box((300, 150, 380, 260), 0.0, glass=True)
    sb.add_spill((250, 230, 440, 330), color=sb.bench_bgr, depth_mode="hole")   # pools round its base
    reps, _ = run(sb, bm, cfg, 10, detections=[Detection("beaker", (300, 150, 380, 260), 0.9)])
    assert reps[-1].active and reps[-1].materials == ["clear_liquid"]


def test_spill_needs_persist_frames_to_fire(cfg):
    sb = SyntheticBench()
    bm = calibrated(sb)
    fsm, det = FreeSpaceModel(bm, cfg), DepthSpillDetector(bm, cfg)
    run(sb, bm, cfg, 8, fsm=fsm, det=det)                  # free space settled
    sb.add_spill(SPILL, 0.003)
    reps, _ = run(sb, bm, cfg, det.persist_frames + 2, fsm=fsm, det=det)
    fired = [i for i, r in enumerate(reps) if r.just_started]
    assert fired and fired[0] >= det.persist_frames - 1
    sb.clear()
    reps, _ = run(sb, bm, cfg, det.clear_frames + 2, fsm=fsm, det=det)
    assert any(r.just_cleared for r in reps)


# ---- far overhead camera (Gemini 336L at ~0.86 m, ~3 mm depth noise) ------------------
def overhead(seed=0):
    # Correlated noise: stereo matching makes neighbouring pixels err together, which is
    # what makes spatial averaging gain less than sqrt(N) on a real camera.
    return SyntheticBench(camera_height_m=0.86, tilt_deg=0, noise_m=0.003, noise_corr_px=2, seed=seed)


def test_noisy_thick_puddle_is_not_mistaken_for_equipment(cfg):
    sb = overhead()
    bm = BenchModel.calibrate([sb.render().depth for _ in range(25)], sb.intr)
    sb.add_spill((220, 280, 360, 380), 0.008)
    _, fs = run(sb, bm, cfg, 8)
    assert (fs.free[310:350, 270:310] > 0).mean() > 0.9


def test_overhead_raised_cue_needs_neighbourhood_averaging(cfg):
    sb = overhead()
    depths = [sb.render().depth for _ in range(25)]
    per_pixel = BenchModel.calibrate(depths, sb.intr)
    averaged = BenchModel.calibrate(depths, sb.intr, smooth_px=8, ema_alpha=cfg["depth"]["spill"]["ema_alpha"])
    assert averaged.smooth_noise_floor_m < 0.5 * per_pixel.noise_floor_m
    sb.add_spill((220, 280, 360, 380), 0.008, color=sb.bench_bgr)     # 8 mm, colourless
    reps, _ = run(sb, per_pixel, cfg, 12)
    assert not reps[-1].active                                       # 4 sigma > 10 mm cutoff
    reps, _ = run(sb, averaged, cfg, 12)
    assert reps[-1].active and reps[-1].blobs[0].cue_areas["raised"] > 0


def test_overhead_clean_bench_no_false_alarms_with_averaging(cfg):
    sb = overhead(seed=7).add_box(BEAKER, 0.10).add_box((420, 60, 520, 160), 0.04)
    bm = BenchModel.calibrate([sb.render().depth for _ in range(25)], sb.intr, smooth_px=8,
                              ema_alpha=cfg["depth"]["spill"]["ema_alpha"])
    sb.add_box((470, 280, 590, 380), 0.015)                          # dish added after calibration
    reps, _ = run(sb, bm, cfg, 120, segment=True)
    assert not any(r.blobs for r in reps)


def test_smoothing_survives_save_load(tmp_path):
    sb = overhead()
    bm = BenchModel.calibrate([sb.render().depth for _ in range(10)], sb.intr, smooth_px=4)
    bm.save(tmp_path / "b.npz")
    bm2 = BenchModel.load(tmp_path / "b.npz")
    assert bm2.smooth_px == 4
    np.testing.assert_array_equal(bm.smooth_std, bm2.smooth_std)


@pytest.mark.parametrize("noisy", [False, True])
def test_moving_hand_does_not_leave_a_spill_trail(cfg, noisy):
    sb = overhead() if noisy else SyntheticBench()
    bm = BenchModel.calibrate([sb.render().depth for _ in range(25)], sb.intr, smooth_px=8,
                              ema_alpha=cfg["depth"]["spill"]["ema_alpha"])
    fsm, det = FreeSpaceModel(bm, cfg), DepthSpillDetector(bm, cfg)
    run(sb, bm, cfg, 6, fsm=fsm, det=det)
    reps = []
    for x in range(20, 520, 14):                                     # sweep left to right
        sb.clear().add_box((x, 220, x + 120, 300), 0.12)
        reps += run(sb, bm, cfg, 1, fsm=fsm, det=det)[0]
    sb.clear()
    reps += run(sb, bm, cfg, 20, fsm=fsm, det=det)[0]
    assert not any(r.active for r in reps)
