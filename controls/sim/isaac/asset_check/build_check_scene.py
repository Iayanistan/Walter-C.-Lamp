"""
build_check_scene.py
====================

Put every asset from the "Check pleas" folder into one Isaac Sim scene so you can look at them
side by side (and press Play to watch the physics).

It uses the <name>_sim_ready.usd files that check_pleas_isaac.py writes. If that script has not
been run yet (no _isaac_check/report.json), this one runs it first, without the drop tests.

Layout: one row per role (fixtures at the back, then vessels, then small parts, robot parts,
loose visual meshes), robots/URDFs on their own at the left. Everything sits on a 0.1 m thick
ground slab with a dome + distant light and a physics scene. Each asset is wrapped in an Xform
that holds its position, so the asset's own scale/rotation fixes are left alone.

Output: <input>/_isaac_check/check_scene.usda  (open it later with File > Open)

Run (cmd, Windows):
  cd /d C:\\isaacsim
  python.bat "<path>\\build_check_scene.py" --input "C:\\Users\\<you>\\Downloads\\Check pleas"
It opens the Isaac Sim window with the scene loaded. Press Play to simulate; close the window to exit.
Add --headless to only write the file.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_INPUT = Path.home() / "Downloads" / "Check pleas"

ROW_ORDER = ["fixture", "vessel", "part", "robot_part", "visual"]
GAP = 0.08          # m between assets in a row
ROW_GAP = 0.15      # m between rows
MAX_ROW_WIDTH = 2.0  # m, wrap onto a new row past this


def collect_assets(check_dir: Path) -> list[dict]:
    """[{name, usd, role}] from report.json, or by globbing *_sim_ready.usd."""
    report = check_dir / "report.json"
    assets = []
    if report.exists():
        for r in json.loads(report.read_text()):
            usd = r.get("sim_ready_usd")
            if usd and Path(usd).exists():
                assets.append(dict(name=Path(usd).stem.replace("_sim_ready", ""), usd=Path(usd),
                                   role=r.get("role") or "part", status=r.get("status")))
    if not assets:
        for usd in sorted(check_dir.glob("*/*_sim_ready.usd")):
            assets.append(dict(name=usd.stem.replace("_sim_ready", ""), usd=usd, role="part", status=None))
    return assets


def build_scene(assets: list[dict], out_path: Path) -> dict:
    """Write the scene USD. Pure pxr, so it also runs (and is tested) outside Isaac Sim."""
    from pxr import Gf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(1000.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2500.0)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-45, 0, 30))

    placed, skipped = [], []
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    used_names = set()

    def add(asset):
        name = asset["name"]
        base = Tf.MakeValidIdentifier(name)
        n, i = base, 1
        while n in used_names:
            i += 1
            n = f"{base}_{i}"
        used_names.add(n)
        holder = UsdGeom.Xform.Define(stage, f"/World/Assets/{n}")
        inner = stage.DefinePrim(holder.GetPath().AppendChild("asset"))
        rel = os.path.relpath(asset["usd"], out_path.parent) if _same_drive(asset["usd"], out_path) else str(asset["usd"])
        inner.GetReferences().AddReference(Path(rel).as_posix())
        rng = cache.ComputeWorldBound(inner).ComputeAlignedRange()
        if rng.IsEmpty():
            stage.RemovePrim(holder.GetPath())
            skipped.append(name)
            return None
        return holder, rng

    # robots (URDF/MJCF) go on their own to the left of the grid
    robots = [a for a in assets if a["role"] == "robot"]
    others = [a for a in assets if a["role"] != "robot"]
    others.sort(key=lambda a: (ROW_ORDER.index(a["role"]) if a["role"] in ROW_ORDER else len(ROW_ORDER), a["name"]))

    y_cursor = 0.0  # rows march toward -y (towards the default camera)
    x, row_depth, row_role = 0.0, 0.0, None
    for a in others:
        got = add(a)
        if not got:
            continue
        holder, rng = got
        size = rng.GetMax() - rng.GetMin()
        if (row_role is not None and a["role"] != row_role) or (x > 0 and x + size[0] > MAX_ROW_WIDTH):
            y_cursor -= row_depth + ROW_GAP
            x, row_depth = 0.0, 0.0
        row_role = a["role"]
        lift = 0.002 if a["role"] in ("vessel", "part") else 0.0
        t = Gf.Vec3d(x - rng.GetMin()[0], y_cursor - rng.GetMax()[1], -rng.GetMin()[2] + lift)
        holder.AddTranslateOp().Set(t)
        placed.append(dict(name=a["name"], role=a["role"], position=[round(v, 4) for v in t],
                           size=[round(v, 4) for v in size]))
        x += size[0] + GAP
        row_depth = max(row_depth, size[1])
    grid_min_y = y_cursor - row_depth

    rx = -0.3
    for a in robots:
        got = add(a)
        if not got:
            continue
        holder, rng = got
        size = rng.GetMax() - rng.GetMin()
        t = Gf.Vec3d(rx - rng.GetMax()[0], -rng.GetMin()[1] - size[1] / 2 + grid_min_y / 2, -rng.GetMin()[2])
        holder.AddTranslateOp().Set(t)
        placed.append(dict(name=a["name"], role="robot", position=[round(v, 4) for v in t], size=[round(v, 4) for v in size]))
        rx -= size[0] + 0.3

    # ground slab sized to everything placed
    all_rng = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Assets")).ComputeAlignedRange() if placed else None
    if all_rng and not all_rng.IsEmpty():
        c = (all_rng.GetMin() + all_rng.GetMax()) / 2
        sx = (all_rng.GetMax()[0] - all_rng.GetMin()[0]) + 1.0
        sy = (all_rng.GetMax()[1] - all_rng.GetMin()[1]) + 1.0
    else:
        c, sx, sy = Gf.Vec3d(0, 0, 0), 4.0, 4.0
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    ground.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.57, 0.6)])
    gx = UsdGeom.Xformable(ground)
    gx.AddTranslateOp().Set(Gf.Vec3d(c[0], c[1], -0.05))
    gx.AddScaleOp().Set(Gf.Vec3d(sx, sy, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

    # a camera that frames the whole layout from the front, a bit above
    span = max(sx, sy)
    cam = UsdGeom.Camera.Define(stage, "/World/CheckCamera")
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    eye = Gf.Vec3d(c[0], c[1] - 0.9 * span, 0.6 * span)
    target = Gf.Vec3d(c[0], c[1], 0.1)
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(cam).AddTransformOp().Set(view.GetInverse())

    stage.GetRootLayer().Save()
    return dict(placed=placed, skipped=skipped, path=str(out_path))


def _same_drive(a: Path, b: Path) -> bool:
    return Path(a).anchor.lower() == Path(b).anchor.lower()


async def _ensure_checked(input_dir: Path, check_dir: Path):
    if (check_dir / "report.json").exists():
        return
    print("[check_scene] no _isaac_check/report.json yet: running check_pleas_isaac.py first (no drop tests)")
    os.environ["CHECK_PLEAS_NO_AUTORUN"] = "1"
    sys.path.insert(0, str(HERE))
    import check_pleas_isaac as cp
    await cp.main_async(input_dir, check_dir, run_drop=False)


def main():
    ap = argparse.ArgumentParser(description="Build one Isaac Sim scene with every checked asset")
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--headless", action="store_true", help="only write the scene file")
    args = ap.parse_args()
    input_dir = Path(args.input)
    check_dir = input_dir / "_isaac_check"
    out = check_dir / "check_scene.usda"

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": args.headless})
    try:
        task = asyncio.ensure_future(_ensure_checked(input_dir, check_dir))
        while not task.done():
            app.update()
        task.result()

        assets = collect_assets(check_dir)
        if not assets:
            print(f"[check_scene] no *_sim_ready.usd files under {check_dir}; check report.md for why imports failed")
            return
        res = build_scene(assets, out)
        print(f"[check_scene] placed {len(res['placed'])} asset(s) in {out}")
        for p in res["placed"]:
            print(f"    {p['role']:<10} {p['name']:<40} size {p['size']}")
        if res["skipped"]:
            print(f"[check_scene] skipped (empty bounds): {', '.join(res['skipped'])}")

        if not args.headless:
            import omni.usd
            omni.usd.get_context().open_stage(str(out))
            for _ in range(30):
                app.update()
            try:
                from omni.kit.viewport.utility import get_active_viewport
                get_active_viewport().camera_path = "/World/CheckCamera"
            except Exception:
                pass
            print("[check_scene] scene open. Press Play to simulate; close the window when done.")
            while app.is_running():
                app.update()
    finally:
        app.close()


if __name__ == "__main__" and not os.environ.get("CHECK_SCENE_NO_AUTORUN"):
    main()
