"""
check_pleas_isaac.py
====================

Import every asset in a folder into Isaac Sim, report whether each one imported
cleanly (and why not), and write a simulation-ready USD for each one with:

  * colliders (convex decomposition for vessels, convex hull for small parts,
    exact triangle mesh for static fixtures)
  * a rigid body (graspable things) or a static collider (fixtures)
  * mass and centre of mass computed from the real mesh volume x material density
    (so a hollow Erlenmeyer weighs ~0.1 kg, not the 0.6 kg a filled hull would give)
  * a PhysX friction/restitution material (glass, PP, HDPE, PTFE, aluminium, steel ...)
  * for URDF robots: articulation solver settings, self-collision off, and joint drives
    where the URDF left them empty

Then it drops each asset onto a ground plane for ~3 s of simulation to prove it
behaves (does not fall through, explode or fly away).

Results go to  <input>/_isaac_check/ :
  <name>/<name>_sim_ready.usd   one self-contained, Z-up, metres USD per asset
  report.md / report.json       pass / warn / fail per file with reasons
  classification_used.json      what the script decided per file (copy it to
                                <input>/isaac_overrides.json, edit, re-run)

Supported: .usd .usda .usdc .usdz | .obj .stl .fbx .gltf .glb (+ .dae .ply .3ds
best effort) via omni.kit.asset_converter | .urdf (isaacsim.asset.importer.urdf,
6.x API with 5.x fallback) | MJCF .xml (best effort) | .zip (extracted first).
STEP / IGES / SolidWorks files are reported, not converted (export them to STL/OBJ).

Run it (Windows, Isaac Sim 6.x):
  Standalone:   <isaac-sim>\\python.bat check_pleas_isaac.py --input "%USERPROFILE%\\Downloads\\Check pleas"
                add --gui to watch the drop tests, --no-drop-test to skip them
  Script Editor: Window > Script Editor, open this file, edit INPUT_DIR below, Run.
"""
from __future__ import annotations

import argparse
import asyncio
import fnmatch
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

# --------------------------------------------------------------------------------------
# Settings (Script Editor users: edit these; standalone users: use the CLI flags)
# --------------------------------------------------------------------------------------
INPUT_DIR = Path.home() / "Downloads" / "Check pleas"
OUTPUT_DIR = None            # None -> INPUT_DIR / "_isaac_check"
RUN_DROP_TEST = True         # simulate each asset for a few seconds
FORCE_PHYSICS = False        # True: re-author physics even if a USD already has some
DROP_TEST_SECONDS = 3.0

MESH_EXTS = {".obj", ".stl", ".fbx", ".gltf", ".glb"}
MESH_EXTS_BEST_EFFORT = {".dae", ".ply", ".3ds"}
USD_EXTS = {".usd", ".usda", ".usdc", ".usdz"}
CAD_EXTS = {".step", ".stp", ".iges", ".igs", ".sldprt", ".sldasm", ".x_t", ".x_b", ".ipt", ".iam", ".catpart", ".prt", ".jt", ".3dm"}

# --------------------------------------------------------------------------------------
# Materials. Densities in kg/m^3, friction coefficients are dry values against a
# similar or generic surface, as starting points. PhysX averages the two materials
# in a contact by default, so glass (0.65) on a silicone gripper pad (1.1) -> ~0.9.
# wall_mm is only used for shell-mass estimates when a mesh is not watertight.
# --------------------------------------------------------------------------------------
MATERIALS = {
    "borosilicate_glass": dict(density=2230, static=0.65, dynamic=0.55, restitution=0.05, wall_mm=1.6),
    "polypropylene":      dict(density=905,  static=0.35, dynamic=0.28, restitution=0.20, wall_mm=2.0),
    "hdpe":               dict(density=950,  static=0.30, dynamic=0.25, restitution=0.20, wall_mm=2.0),
    "ptfe":               dict(density=2200, static=0.08, dynamic=0.06, restitution=0.10, wall_mm=2.0),
    "abs_plastic":        dict(density=1050, static=0.50, dynamic=0.40, restitution=0.25, wall_mm=2.5),
    "aluminum":           dict(density=2700, static=0.60, dynamic=0.45, restitution=0.10, wall_mm=3.0),
    "stainless_steel":    dict(density=8000, static=0.60, dynamic=0.45, restitution=0.10, wall_mm=1.5),
    "silicone_rubber":    dict(density=1150, static=1.10, dynamic=0.95, restitution=0.30, wall_mm=3.0),
    "ceramic":            dict(density=2400, static=0.55, dynamic=0.45, restitution=0.05, wall_mm=5.0),
}

# Roles:
#   vessel      dynamic rigid body, convex decomposition (so things can sit inside / pour)
#   part        dynamic rigid body, convex hull
#   fixture     static collider, exact triangle mesh (hot plate, stands, dispensers, table)
#   robot_part  static collider, convex hull (loose robot meshes; import the URDF for joints)
#   visual      no physics at all
# First matching rule wins. Patterns are matched against the lower-case file name.
RULES = [
    (r"finger|fingertip|pad",                                        "robot_part", "silicone_rubber"),
    (r"fr3|fairino|ag[-_ ]?105|ag[-_ ]?145|gripper|base_link|shoulder|upperarm|upper_arm|forearm|wrist|_link|link\d", "robot_part", "aluminum"),
    (r"hot[-_ ]?plate|stirrer|heater|mantle",                        "fixture", "ceramic"),
    (r"stand|rack|clamp|holder|retort|support",                      "fixture", "stainless_steel"),
    (r"dispens|scitus|microlit|dlab|bottle[-_ ]?top|pump",           "fixture", "polypropylene"),
    (r"table|bench|mount|frame|shelf|tray|base|plate",               "fixture", "aluminum"),
    (r"erlenmeyer|flask|beaker|cylinder|graduated|volumetric|vial|test[-_ ]?tube|funnel|burette|buret", "vessel", "borosilicate_glass"),
    (r"bottle|jar|carboy|wash",                                      "vessel", "hdpe"),
    (r"stir[-_ ]?bar|stirbar|magnet",                                "part", "ptfe"),
    (r"cap|lid|stopper|septum|pipette|tip",                          "part", "polypropylene"),
    (r"spatula|tongs|rod|spoon",                                     "part", "stainless_steel"),
]
DEFAULT_ROLE, DEFAULT_MATERIAL = "part", "abs_plastic"

# Joint drive defaults used ONLY when an imported URDF joint has no drive / zero gains.
# USD angular drive gains are per degree. These are placeholders, tune them.
ARM_DRIVE = dict(stiffness=4000.0, damping=400.0)
GRIPPER_DRIVE = dict(stiffness=500.0, damping=50.0)

# --------------------------------------------------------------------------------------
# pxr is only importable after Kit starts when running through python.bat, so load late
# --------------------------------------------------------------------------------------
Usd = UsdGeom = UsdPhysics = UsdShade = Sdf = Gf = PhysxSchema = np = None


def _load_pxr():
    global Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf, PhysxSchema, np
    from pxr import Usd as _Usd, UsdGeom as _UsdGeom, UsdPhysics as _UsdPhysics, UsdShade as _UsdShade, Sdf as _Sdf, Gf as _Gf
    import numpy as _np
    Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf, np = _Usd, _UsdGeom, _UsdPhysics, _UsdShade, _Sdf, _Gf, _np
    try:
        from pxr import PhysxSchema as _PhysxSchema
        PhysxSchema = _PhysxSchema
    except ImportError:  # plain usd-core (tests) has no PhysX schemas
        PhysxSchema = None


def _in_kit() -> bool:
    try:
        import omni.kit.app
        return omni.kit.app.get_app() is not None
    except Exception:
        return False


# ======================================================================================
# Small helpers
# ======================================================================================
def _safe_name(stem: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", stem)
    return s if s and not s[0].isdigit() else "a_" + s


def classify(path: Path, overrides: dict) -> dict:
    """Decide role/material for a file. Overrides (glob on file name) win."""
    name = path.name.lower()
    info = None
    for rx, role, mat in RULES:
        if re.search(rx, name):
            info = dict(role=role, material=mat, guessed=False, rule=rx)
            break
    if info is None:
        info = dict(role=DEFAULT_ROLE, material=DEFAULT_MATERIAL, guessed=True, rule=None)
    for pattern, ov in (overrides or {}).items():
        if fnmatch.fnmatch(path.name.lower(), pattern.lower()):
            info.update(ov)
            info["guessed"] = False
            info["override"] = pattern
    if info["material"] not in MATERIALS:
        raise ValueError(f"unknown material '{info['material']}' for {path.name}; pick one of {sorted(MATERIALS)}")
    return info


def _sniff_mjcf(path: Path) -> bool:
    try:
        head = path.read_text(errors="ignore")[:4000].lower()
        return "<mujoco" in head
    except Exception:
        return False


def _safe_extract(zpath: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                continue  # path traversal, skip
            if m.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            out.append(target)
    return out


# ======================================================================================
# URDF pre-check: find every mesh the URDF needs before the importer silently drops it
# ======================================================================================
def urdf_precheck(urdf: Path, search_root: Path) -> dict:
    import xml.etree.ElementTree as ET
    res = dict(links=0, joints=0, mimic=0, meshes=[], missing=[], robot_name=None, error=None)
    try:
        root = ET.parse(urdf).getroot()
    except Exception as e:
        res["error"] = f"URDF is not valid XML: {e}"
        return res
    res["robot_name"] = root.get("name")
    res["links"] = len(root.findall("link"))
    res["joints"] = len(root.findall("joint"))
    res["mimic"] = len(root.findall("joint/mimic"))
    for m in root.iter("mesh"):
        fn = m.get("filename", "")
        res["meshes"].append(fn)
        if _resolve_urdf_mesh(fn, urdf, search_root) is None:
            res["missing"].append(fn)
    res["meshes"] = sorted(set(res["meshes"]))
    res["missing"] = sorted(set(res["missing"]))
    return res


def _resolve_urdf_mesh(fn: str, urdf: Path, search_root: Path):
    if fn.startswith("file://"):
        p = Path(fn[7:])
        return p if p.exists() else None
    if fn.startswith("package://"):
        pkg, _, rel = fn[len("package://"):].partition("/")
        # look upward from the URDF and through the input folder for a dir named <pkg>
        candidates = [d for d in [urdf.parent, *urdf.parents] if d.name == pkg]
        candidates += [d for d in search_root.rglob(pkg) if d.is_dir()]
        for c in candidates:
            if (c / rel).exists():
                return c / rel
        # common layout: urdf/ and meshes/ next to each other inside the package
        for base in (urdf.parent.parent, urdf.parent):
            if (base / rel).exists():
                return base / rel
        return None
    p = (urdf.parent / fn)
    return p if p.exists() else None


# ======================================================================================
# Mesh analysis (pure numpy on USD points): validity, watertightness, volume, COM
# ======================================================================================
def _mesh_arrays(mesh_prim):
    m = UsdGeom.Mesh(mesh_prim)
    pts = m.GetPointsAttr().Get()
    counts = m.GetFaceVertexCountsAttr().Get()
    idx = m.GetFaceVertexIndicesAttr().Get()
    if pts is None or counts is None or idx is None:
        return None, None, "mesh has no points/faces"
    pts = np.asarray(pts, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    idx = np.asarray(idx, dtype=np.int64)
    if len(pts) == 0 or len(counts) == 0:
        return None, None, "empty mesh"
    if counts.sum() != len(idx):
        return None, None, "faceVertexCounts do not match faceVertexIndices"
    if idx.min() < 0 or idx.max() >= len(pts):
        return None, None, "face index out of range"
    if not np.isfinite(pts).all():
        return None, None, "NaN/Inf in points"
    # fan-triangulate polygons
    tris = []
    start = 0
    for c in counts:
        if c >= 3:
            f = idx[start:start + c]
            tris.append(np.stack([np.full(c - 2, f[0]), f[1:-1], f[2:]], axis=1))
        start += c
    if not tris:
        return None, None, "no polygons with 3+ vertices"
    return pts, np.concatenate(tris), None


def _to_np_matrix(gfm):
    return np.array([[gfm[i][j] for j in range(4)] for i in range(4)], dtype=np.float64)


def analyse_mesh(mesh_prim, to_root):
    """Return dict(volume, com, area, watertight, tris, inverted, error) in root-local units."""
    pts, tris, err = _mesh_arrays(mesh_prim)
    if err:
        return dict(error=err)
    l2w = _to_np_matrix(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    M = l2w @ to_root  # row-vector convention: p' = p @ M
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ M
    p = ph[:, :3]
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    cross = np.cross(b - a, c - a)
    tri_area = 0.5 * np.linalg.norm(cross, axis=1)
    area = float(tri_area.sum())
    degenerate = int((tri_area <= 1e-12 * max(area, 1e-30)).sum())
    signed = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    vol = float(signed.sum())
    com = ((signed[:, None] * (a + b + c) / 4.0).sum(axis=0) / vol) if abs(vol) > 1e-18 else p.mean(axis=0)
    # watertight test after welding duplicate vertices (STL is unwelded)
    ext = float(np.ptp(p, axis=0).max()) or 1.0
    q = np.round(p / (ext * 1e-6)).astype(np.int64)
    _, weld = np.unique(q, axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    t = weld[tris]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    _, cnt = np.unique(e, axis=0, return_counts=True)
    watertight = bool(len(cnt) and (cnt == 2).all())
    return dict(volume=abs(vol), com=com, area=area, watertight=watertight, tris=int(len(tris)),
                inverted=vol < 0, degenerate=degenerate, error=None)


# ======================================================================================
# Physics authoring (works on any pxr stage, so it is testable outside Isaac Sim)
# ======================================================================================
def _ensure_physics_material(stage, root_path, mat_name):
    spec = MATERIALS[mat_name]
    path = root_path.AppendChild("PhysicsMaterials").AppendChild(mat_name)
    if not stage.GetPrimAtPath(path.GetParentPath()):
        UsdGeom.Scope.Define(stage, path.GetParentPath())
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(spec["static"])
    api.CreateDynamicFrictionAttr(spec["dynamic"])
    api.CreateRestitutionAttr(spec["restitution"])
    api.CreateDensityAttr(spec["density"])
    if PhysxSchema is not None:
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr("average")
        px.CreateRestitutionCombineModeAttr("average")
    return mat


def _bind_physics_material(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _apply_collider(prim, approximation, mat, small_object: bool):
    UsdPhysics.CollisionAPI.Apply(prim)
    if prim.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
        if approximation == "convexDecomposition" and PhysxSchema is not None:
            cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            cd.CreateMaxConvexHullsAttr(32)
            cd.CreateHullVertexLimitAttr(64)
            cd.CreateVoxelResolutionAttr(500000)
            cd.CreateErrorPercentageAttr(2.0)
            cd.CreateShrinkWrapAttr(True)
    if PhysxSchema is not None:
        pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        # lab glassware is small: tighter offsets than the 2 cm-ish PhysX default
        pc.CreateContactOffsetAttr(0.002 if small_object else 0.005)
        pc.CreateRestOffsetAttr(0.0)
    _bind_physics_material(prim, mat)


def _existing_physics(stage):
    found = dict(rigid=[], collider=[], articulation=[])
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            found["rigid"].append(str(p.GetPath()))
        if p.HasAPI(UsdPhysics.CollisionAPI):
            found["collider"].append(str(p.GetPath()))
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            found["articulation"].append(str(p.GetPath()))
    return found


def _bbox_m(stage, prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return None, None
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    return np.array(r.GetMin()) * mpu, np.array(r.GetMax()) * mpu


def guess_unit_fix(extent_m: float, role: str) -> tuple[float, str | None]:
    """Most CAD/STL exports are in millimetres with no unit tag -> asset looks 1000x too big."""
    limit = 4.0 if role == "fixture" else 2.0
    if extent_m <= limit:
        if extent_m < 0.005:
            return 1.0, f"asset is only {extent_m*1000:.2f} mm across; check units (use unit_scale override)"
        return 1.0, None
    for fix, unit in ((0.001, "mm"), (0.01, "cm"), (0.0254, "inch")):
        if 0.005 <= extent_m * fix <= limit:
            return fix, f"asset was {extent_m:.1f} m across; assumed {unit} and scaled by {fix} (override with unit_scale)"
    return 1.0, f"asset is {extent_m:.1f} m across and no unit guess fits; set unit_scale in isaac_overrides.json"


def make_sim_ready(base_usd: Path, out_usd: Path, info: dict, rec: dict, force: bool = False, is_robot: bool = False):
    """Open base_usd, author physics in a stronger layer, flatten, save out_usd (Z-up, metres)."""
    base_stage = Usd.Stage.Open(str(base_usd))
    if base_stage is None:
        raise RuntimeError("USD could not be opened")
    root = base_stage.GetDefaultPrim()
    if not root:
        roots = [p for p in base_stage.GetPseudoRoot().GetChildren() if p.IsDefined()]
        if not roots:
            raise RuntimeError("stage has no root prims (nothing imported)")
        root = roots[0]
        rec["warnings"].append(f"no defaultPrim; using {root.GetPath()}")

    # edit in an anonymous layer that sublayers the base so the source file is untouched
    edit_layer = Sdf.Layer.CreateAnonymous("sim_ready.usda")
    edit_layer.subLayerPaths.append(str(base_usd))
    stage = Usd.Stage.Open(edit_layer)
    root = stage.GetPrimAtPath(root.GetPath())
    root_path = root.GetPath()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(root)

    base_mpu = UsdGeom.GetStageMetersPerUnit(base_stage) or 1.0
    base_up = UsdGeom.GetStageUpAxis(base_stage)
    rec["source_units"] = dict(meters_per_unit=base_mpu, up_axis=str(base_up))

    meshes = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    gprims = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Gprim) and not p.IsA(UsdGeom.Mesh)]
    rec["meshes"] = len(meshes)
    if not meshes and not gprims:
        raise RuntimeError("no geometry found under the root prim")

    bmin, bmax = _bbox_m(base_stage, base_stage.GetPrimAtPath(root_path))
    if bmin is None:
        raise RuntimeError("geometry has an empty bounding box")
    extent = float((bmax - bmin).max())
    fix = info.get("unit_scale")
    if fix is None:
        fix, note = (1.0, None) if is_robot else guess_unit_fix(extent, info["role"])
        if note:
            rec["warnings"].append(note)
    k = base_mpu * fix  # base units -> metres

    xf = UsdGeom.Xformable(root)
    if abs(k - 1.0) > 1e-9:
        xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, "unitsToMeters").Set(Gf.Vec3d(k, k, k))
    up = info.get("up_axis") or str(base_up)
    if up.upper() == "Y":
        xf.AddRotateXOp(UsdGeom.XformOp.PrecisionDouble, "yUpToZUp").Set(90.0)
        rec["warnings"].append("source is Y-up; rotated +90 deg about X to Z-up")

    # per-mesh analysis
    to_root = np.linalg.inv(_to_np_matrix(UsdGeom.Xformable(base_stage.GetPrimAtPath(root_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
    total_tris, analyses = 0, []
    for mp in meshes:
        a = analyse_mesh(base_stage.GetPrimAtPath(mp.GetPath()), to_root)
        if a.get("error"):
            rec["warnings"].append(f"{mp.GetPath()}: {a['error']}")
            continue
        if a["inverted"]:
            rec["warnings"].append(f"{mp.GetPath()}: normals point inward (winding flipped)")
        if a["degenerate"]:
            rec["warnings"].append(f"{mp.GetPath()}: {a['degenerate']} zero-area triangles")
        total_tris += a["tris"]
        analyses.append((mp, a))
    rec["triangles"] = total_tris
    if total_tris > 500_000:
        rec["warnings"].append(f"{total_tris:,} triangles: heavy for an 8 GB GPU; decimate before training scenes")

    existing = _existing_physics(stage)
    rec["existing_physics"] = {k_: len(v) for k_, v in existing.items()}
    role, mat_name = info["role"], info["material"]

    if is_robot:
        _robot_physics(stage, rec)
    elif any(existing.values()) and not force:
        rec["warnings"].append("USD already had physics; kept it (set FORCE_PHYSICS / --force to replace)")
    elif role != "visual":
        mat = _ensure_physics_material(stage, root_path, mat_name)
        small = extent * fix < 0.5
        if role == "vessel":
            approx = "convexDecomposition"
        elif role in ("part", "robot_part"):
            approx = "convexHull"
        else:  # fixture
            approx = "none" if total_tris <= 200_000 else "convexDecomposition"
        approx = info.get("approximation", approx)
        for mp, _ in analyses:
            p = stage.GetPrimAtPath(mp.GetPath())
            if p.IsInstanceProxy():
                rec["warnings"].append(f"{p.GetPath()} is an instance proxy; collider not authored")
                continue
            _apply_collider(p, approx, mat, small)
        for gp in gprims:
            _apply_collider(stage.GetPrimAtPath(gp.GetPath()), approx, mat, small)
        rec["collision_approximation"] = approx

        if role in ("vessel", "part"):
            UsdPhysics.RigidBodyAPI.Apply(root)
            if PhysxSchema is not None:
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
                rb.CreateSolverPositionIterationCountAttr(16)
                rb.CreateSolverVelocityIterationCountAttr(1)
                rb.CreateMaxDepenetrationVelocityAttr(1.0)  # stops glass "popping" when spawned overlapping
            bbox_vol_units = float(np.prod(bmax - bmin)) / base_mpu ** 3
            mass, com, how = _mass_from_meshes(analyses, k, mat_name, role, info, bbox_vol_units)
            massapi = UsdPhysics.MassAPI.Apply(root)
            if mass is not None:
                massapi.CreateMassAttr(float(mass))
                massapi.CreateCenterOfMassAttr(Gf.Vec3f(*[float(x) for x in com]))
                rec["mass_kg"] = round(float(mass), 4)
            else:
                massapi.CreateDensityAttr(MATERIALS[mat_name]["density"])
            rec["mass_method"] = how
            lo, hi = (0.005, 2.0) if role == "vessel" else (0.0005, 5.0)
            if mass is not None and not (lo <= mass <= hi):
                rec["warnings"].append(f"mass {mass:.3f} kg looks off for a {role}; set mass_kg override")
        rec["physics"] = f"{role}: {'rigid body' if role in ('vessel', 'part') else 'static collider'}, {approx}, {mat_name}"
    else:
        rec["physics"] = "visual only (no physics)"

    fmin, fmax = _bbox_m(stage, root)
    if fmin is not None:
        rec["extents_m"] = [round(float(v), 4) for v in (fmax - fmin)]

    out_usd.parent.mkdir(parents=True, exist_ok=True)
    flat = stage.Flatten()
    flat.Export(str(out_usd))
    return out_usd


def _mass_from_meshes(analyses, k, mat_name, role, info, bbox_vol_units):
    """Mass in kg and COM in root-local units. Watertight meshes: volume x density.
    Open meshes or solid-looking vessels: surface area x wall thickness x density."""
    if info.get("mass_kg") is not None:
        coms = [a["com"] for _, a in analyses] or [np.zeros(3)]
        return float(info["mass_kg"]), np.mean(coms, axis=0), "override"
    rho = MATERIALS[mat_name]["density"]
    wall_units = MATERIALS[mat_name]["wall_mm"] / 1000.0 / k
    total_m, weighted, methods = 0.0, np.zeros(3), set()
    for _, a in analyses:
        vol_units = a["volume"]
        if a["watertight"] and vol_units > 0:
            vol = vol_units
            # a vessel modelled as one closed outer skin (solid inside) is not a vessel wall
            if role == "vessel" and bbox_vol_units > 0 and vol_units / bbox_vol_units > 0.15:
                vol = a["area"] * wall_units
                methods.add("shell estimate (vessel model is solid)")
            else:
                methods.add("mesh volume x density")
        else:
            vol = a["area"] * wall_units
            methods.add("shell estimate (mesh not watertight)")
        m = vol * k ** 3 * rho
        total_m += m
        weighted += m * a["com"]
    if total_m <= 0:
        return None, None, "density on collider (no usable mesh volume)"
    return total_m, weighted / total_m, ", ".join(sorted(methods))



def _robot_physics(stage, rec):
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not roots:
        rec["errors"].append("URDF imported but no ArticulationRootAPI found; robot will not simulate as an articulation")
        return
    for r in roots:
        if PhysxSchema is not None:
            a = PhysxSchema.PhysxArticulationAPI.Apply(r)
            a.CreateSolverPositionIterationCountAttr(32)
            a.CreateSolverVelocityIterationCountAttr(1)
            a.CreateEnabledSelfCollisionsAttr(False)
    joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)]
    added, mimic = [], 0
    for j in joints:
        schemas = " ".join(j.GetAppliedSchemas())
        if "Mimic" in schemas:
            mimic += 1
            continue
        kind = "angular" if j.IsA(UsdPhysics.RevoluteJoint) else "linear"
        drive = UsdPhysics.DriveAPI(j, kind)
        has = f"PhysicsDriveAPI:{kind}" in schemas
        stiff = drive.GetStiffnessAttr().Get() if has else None
        damp = drive.GetDampingAttr().Get() if has else None
        if not has or (not stiff and not damp):
            name = j.GetName().lower()
            gains = GRIPPER_DRIVE if re.search(r"finger|gripper|knuckle", name) else ARM_DRIVE
            d = UsdPhysics.DriveAPI.Apply(j, kind)
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(gains["stiffness"])
            d.CreateDampingAttr(gains["damping"])
            added.append(j.GetName())
    rec["articulation"] = dict(roots=[str(r.GetPath()) for r in roots], joints=len(joints), mimic_joints=mimic,
                               drives_added=added)
    if added:
        rec["warnings"].append(f"added placeholder drives to {len(added)} joint(s) with none: {', '.join(added[:8])}")
    rec["physics"] = "articulation (solver 32/1, self-collision off)"


# ======================================================================================
# Importers (Kit only)
# ======================================================================================
def _enable_ext(name):
    try:
        import omni.kit.app
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(name, True)
        return True
    except Exception:
        return False


async def convert_mesh(src: Path, dst: Path):
    import omni.kit.asset_converter as ac
    ctx = ac.AssetConverterContext()
    for attr, val in (("ignore_animations", True), ("ignore_camera", True), ("ignore_light", True),
                      ("use_meter_as_world_unit", True), ("merge_all_meshes", False),
                      ("use_double_precision_to_usd_transform_op", True)):
        try:
            setattr(ctx, attr, val)
        except Exception:
            pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    task = ac.get_instance().create_converter_task(str(src), str(dst), None, ctx)
    ok = await task.wait_until_finished()
    if not ok or not dst.exists():
        raise RuntimeError(f"asset converter failed (status {task.get_status()}): {task.get_error_message()}")
    return dst


def import_urdf(src: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:  # Isaac Sim 6.x
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        cfg = URDFImporterConfig()
        cfg.urdf_path = str(src)
        cfg.usd_path = str(out_dir)
        cfg.fix_base = True
        cfg.merge_fixed_joints = False
        cfg.allow_self_collision = False
        return Path(URDFImporter(cfg).import_urdf())
    except ImportError:
        pass
    except AttributeError:
        pass
    import omni.kit.commands  # Isaac Sim 5.x fallback
    ok, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    cfg.fix_base = True
    cfg.merge_fixed_joints = False
    cfg.self_collision = False
    dest = out_dir / (src.stem + ".usd")
    omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=str(src), import_config=cfg, dest_path=str(dest))
    return dest


def import_mjcf(src: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
        cfg = MJCFImporterConfig()
        cfg.mjcf_path = str(src)
        cfg.usd_path = str(out_dir)
        return Path(MJCFImporter(cfg).import_mjcf())
    except (ImportError, AttributeError):
        pass
    import omni.kit.commands
    ok, cfg = omni.kit.commands.execute("MJCFCreateImportConfig")
    dest = out_dir / (src.stem + ".usd")
    omni.kit.commands.execute("MJCFCreateAsset", mjcf_path=str(src), import_config=cfg, prim_path="/" + _safe_name(src.stem), dest_path=str(dest))
    return dest


# ======================================================================================
# Drop test (Kit only)
# ======================================================================================
async def drop_test(sim_usd: Path, role: str, seconds: float) -> dict:
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from omni.physx import get_physx_interface

    app = omni.kit.app.get_app()
    ctx = omni.usd.get_context()
    await ctx.new_stage_async()
    await app.next_update_async()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.CreateSizeAttr(1.0)
    UsdGeom.Xformable(ground).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    UsdGeom.Xformable(ground).AddScaleOp().Set(Gf.Vec3d(4, 4, 0.1))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

    holder = UsdGeom.Xform.Define(stage, "/World/Asset")
    holder.GetPrim().GetReferences().AddReference(str(sim_usd))
    await app.next_update_async()
    bmin, bmax = _bbox_m(stage, holder.GetPrim())
    if bmin is None:
        return dict(ok=False, msg="asset has no bounds in the test stage")
    lift = 0.01 if role in ("vessel", "part") else 0.0
    centre = (bmin + bmax) / 2
    holder.AddTranslateOp().Set(Gf.Vec3d(-centre[0], -centre[1], -bmin[2] + lift))
    height = float(bmax[2] - bmin[2])

    probe_path = None
    if role in ("fixture", "robot_part"):
        probe = UsdGeom.Sphere.Define(stage, "/World/Probe")
        probe.CreateRadiusAttr(0.01)
        probe.AddTranslateOp().Set(Gf.Vec3d(0, 0, height + 0.05))
        UsdPhysics.CollisionAPI.Apply(probe.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(probe.GetPrim())
        UsdPhysics.MassAPI.Apply(probe.GetPrim()).CreateMassAttr(0.02)
        probe_path = "/World/Probe"

    bodies = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) != probe_path]
    physx = get_physx_interface()
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    t0 = time.time()
    start = {}
    frames = max(int(seconds * 60), 60)
    samples = {}
    for i in range(frames):
        await app.next_update_async()
        if i == 2:
            start = {b: _pose(physx, b) for b in bodies}
        if i == frames - 15:
            samples["before"] = {b: _pose(physx, b) for b in bodies + ([probe_path] if probe_path else [])}
    samples["end"] = {b: _pose(physx, b) for b in bodies + ([probe_path] if probe_path else [])}
    timeline.stop()
    await app.next_update_async()

    res = dict(ok=True, frames=frames, wall_s=round(time.time() - t0, 1), notes=[])
    for b, p_end in samples["end"].items():
        if p_end is None:
            continue
        if not all(math.isfinite(v) for v in p_end):
            res["ok"] = False
            res["notes"].append(f"{b}: NaN pose (simulation blew up)")
    if role in ("vessel", "part") and bodies:
        b = bodies[0]
        p0, p1, pe = start.get(b), samples["before"].get(b), samples["end"].get(b)
        if pe is not None and p0 is not None:
            drop = p0[2] - pe[2]
            drift = math.hypot(pe[0] - p0[0], pe[1] - p0[1])
            settle = math.dist(p1, pe) if p1 else 0.0
            if pe[2] < -0.05:
                res["ok"] = False
                res["notes"].append("fell through the ground (collider missing or inverted)")
            if drift > 0.3:
                res["ok"] = False
                res["notes"].append(f"slid/flew {drift:.2f} m sideways (bad collider or interpenetration)")
            if settle > 0.002:
                res["notes"].append(f"still moving at the end ({settle*1000:.1f} mm in last 15 frames); may be rolling or tipping")
            res["notes"].append(f"dropped {drop*1000:.0f} mm and came to rest, {drift*1000:.0f} mm sideways drift")
    if role == "robot":
        drift = [math.dist(start[b][:3], samples["end"][b][:3]) for b in bodies if start.get(b) and samples["end"].get(b)]
        if drift:
            worst = max(drift)
            res["notes"].append(f"{len(drift)} links, worst sag under gravity {worst*1000:.1f} mm")
            if worst > 0.05:
                res["ok"] = False
                res["notes"].append("links moved > 5 cm; drives too weak or base not fixed")
    if probe_path:
        pe = samples["end"].get(probe_path)
        if pe is not None:
            if pe[2] > 0.015:
                res["notes"].append(f"probe ball landed on it at z={pe[2]*1000:.0f} mm (top is {height*1000:.0f} mm): collider works")
            else:
                res["notes"].append("probe ball reached the ground; there may be an opening at the centre, or no collider on top")
    return res


def _pose(physx, path):
    try:
        t = physx.get_rigidbody_transformation(path)
        if not t or not t.get("ret_val", True):
            return None
        p = t["position"]
        return (float(p[0]), float(p[1]), float(p[2]))
    except Exception:
        return None


# ======================================================================================
# Main pipeline
# ======================================================================================
def discover(input_dir: Path, output_dir: Path) -> list[Path]:
    files = []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file() or output_dir in p.parents or p.name.startswith(".") or p.name == "isaac_overrides.json":
            continue
        if p.suffix.lower() == ".zip":
            files += _safe_extract(p, output_dir / "_unzipped" / _safe_name(p.stem))
        else:
            files.append(p)
    return files


async def main_async(input_dir: Path, output_dir: Path | None = None, run_drop: bool = True,
                     force: bool = False, seconds: float = DROP_TEST_SECONDS):
    _load_pxr()
    input_dir = Path(input_dir).expanduser()
    output_dir = Path(output_dir) if output_dir else input_dir / "_isaac_check"
    if not input_dir.is_dir():
        print(f"[check_pleas] input folder not found: {input_dir}")
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("omni.kit.asset_converter", "isaacsim.asset.importer.urdf", "isaacsim.asset.importer.mjcf", "omni.physx"):
        _enable_ext(ext)

    ov_path = input_dir / "isaac_overrides.json"
    overrides = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    files = discover(input_dir, output_dir)

    # meshes referenced by a URDF get an import check only (no physics of their own)
    urdf_covered = {}
    for f in files:
        if f.suffix.lower() == ".urdf":
            pre = urdf_precheck(f, input_dir)
            for fn in pre["meshes"]:
                r = _resolve_urdf_mesh(fn, f, input_dir)
                if r:
                    urdf_covered[r.resolve()] = f.name

    print(f"[check_pleas] {len(files)} file(s) in {input_dir}")
    records = []
    for i, f in enumerate(files, 1):
        rec = dict(file=str(f.relative_to(input_dir) if input_dir in f.parents else f.name), kind=None,
                   status="FAIL", imported=False, errors=[], warnings=[], notes=[])
        print(f"[check_pleas] ({i}/{len(files)}) {rec['file']}")
        ext = f.suffix.lower()
        name = _safe_name(f.stem)
        asset_dir = output_dir / name
        try:
            info = classify(f, overrides)
            rec["role"], rec["material"], rec["guessed"] = info["role"], info["material"], info["guessed"]
            if f.stat().st_size == 0:
                raise RuntimeError("file is empty (0 bytes)")
            is_robot = False
            if ext in USD_EXTS:
                rec["kind"] = "usd"
                base = f
            elif ext in MESH_EXTS or ext in MESH_EXTS_BEST_EFFORT:
                rec["kind"] = "mesh"
                if ext in MESH_EXTS_BEST_EFFORT:
                    rec["warnings"].append(f"{ext} is best-effort in the asset converter; prefer OBJ/STL/glTF")
                base = await convert_mesh(f, asset_dir / f"{name}_converted.usd")
            elif ext == ".urdf":
                rec["kind"] = "urdf"
                pre = urdf_precheck(f, input_dir)
                rec["urdf"] = {k_: pre[k_] for k_ in ("robot_name", "links", "joints", "mimic")}
                if pre["error"]:
                    raise RuntimeError(pre["error"])
                if pre["missing"]:
                    rec["warnings"].append(f"{len(pre['missing'])} mesh file(s) not found next to the URDF: " + ", ".join(pre["missing"][:6]))
                base = import_urdf(f, asset_dir)
                info["role"], rec["role"], is_robot = "robot", "robot", True
            elif ext == ".xml" and _sniff_mjcf(f):
                rec["kind"] = "mjcf"
                base = import_mjcf(f, asset_dir)
                info["role"], rec["role"], is_robot = "robot", "robot", True
            elif ext in CAD_EXTS:
                rec["kind"] = "cad"
                rec["status"] = "SKIPPED"
                rec["notes"].append("native CAD is not imported by this script; export STL/OBJ (mm is fine) or use the CAD Converter extension")
                records.append(rec)
                continue
            else:
                rec["kind"] = "other"
                rec["status"] = "SKIPPED"
                rec["notes"].append("not a 3D asset format Isaac Sim imports")
                records.append(rec)
                continue

            rec["imported"] = True
            if f.resolve() in urdf_covered:
                rec["notes"].append(f"mesh is used by {urdf_covered[f.resolve()]}; import-checked only, physics comes from the URDF")
                info["role"] = rec["role"] = "visual"
            out = make_sim_ready(Path(base), asset_dir / f"{name}_sim_ready.usd", info, rec, force=force, is_robot=is_robot)
            rec["sim_ready_usd"] = str(out)
            if run_drop and info["role"] != "visual" and not rec["errors"]:
                dt = await drop_test(out, info["role"], seconds)
                rec["drop_test"] = dt
                if not dt["ok"]:
                    rec["errors"] += dt["notes"]
            rec["status"] = "FAIL" if rec["errors"] else ("WARN" if rec["warnings"] or rec.get("guessed") else "PASS")
            if rec.get("guessed"):
                rec["warnings"].append(f"no name rule matched; guessed '{info['role']}' / '{info['material']}' (override if wrong)")
        except Exception as e:
            rec["errors"].append(f"{type(e).__name__}: {e}")
            rec["traceback"] = traceback.format_exc(limit=4)
            rec["status"] = "FAIL"
        print(f"[check_pleas]     -> {rec['status']}  " + "; ".join(rec["errors"] + rec["warnings"])[:300])
        records.append(rec)

    write_reports(records, input_dir, output_dir)
    return records


def write_reports(records, input_dir: Path, output_dir: Path):
    (output_dir / "report.json").write_text(json.dumps(records, indent=2, default=str))
    used = {Path(r["file"]).name: {k: r.get(k) for k in ("role", "material")} for r in records if r.get("role") and r["status"] != "SKIPPED"}
    for r in records:
        if r.get("mass_kg") is not None and Path(r["file"]).name in used:
            used[Path(r["file"]).name]["mass_kg"] = r["mass_kg"]
    (output_dir / "classification_used.json").write_text(json.dumps(used, indent=2))
    counts = {s: sum(r["status"] == s for r in records) for s in ("PASS", "WARN", "FAIL", "SKIPPED")}
    lines = [f"# Isaac Sim import check: {input_dir.name}", "",
             f"{len(records)} files: " + ", ".join(f"{v} {k}" for k, v in counts.items()), "",
             "| File | Status | Kind | Role / material | Mass (kg) | Size (m) | Drop test |", "|---|---|---|---|---|---|---|"]
    for r in records:
        dt = r.get("drop_test")
        dts = "-" if not dt else ("ok" if dt["ok"] else "FAILED")
        size = " x ".join(f"{v:.3f}" for v in r["extents_m"]) if r.get("extents_m") else "-"
        lines.append(f"| {r['file']} | {r['status']} | {r.get('kind') or '-'} | {r.get('role', '-')} / {r.get('material', '-')} | "
                     f"{r.get('mass_kg', '-')} | {size} | {dts} |")
    lines.append("")
    for r in records:
        lines.append(f"## {r['file']} : {r['status']}")
        for key, label in (("errors", "Error"), ("warnings", "Warning"), ("notes", "Note")):
            for msg in r.get(key, []):
                lines.append(f"- **{label}:** {msg}")
        if r.get("physics"):
            lines.append(f"- Physics: {r['physics']}" + (f" (mass from {r['mass_method']})" if r.get("mass_method") else ""))
        if r.get("drop_test"):
            for n in r["drop_test"]["notes"]:
                lines.append(f"- Drop test: {n}")
        if r.get("sim_ready_usd"):
            lines.append(f"- Output: `{r['sim_ready_usd']}`")
        lines.append("")
    (output_dir / "report.md").write_text("\n".join(lines))
    print(f"[check_pleas] done: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    print(f"[check_pleas] report: {output_dir / 'report.md'}")


# ======================================================================================
# Entry points
# ======================================================================================
def _run_standalone():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", default=str(INPUT_DIR))
    ap.add_argument("--output", default=None)
    ap.add_argument("--gui", action="store_true", help="show the Isaac Sim window")
    ap.add_argument("--no-drop-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace physics already in USD files")
    ap.add_argument("--seconds", type=float, default=DROP_TEST_SECONDS)
    args = ap.parse_args()

    from isaacsim import SimulationApp
    sim_app = SimulationApp({"headless": not args.gui})
    try:
        coro = main_async(Path(args.input), Path(args.output) if args.output else None,
                          not args.no_drop_test, args.force, args.seconds)
        task = asyncio.ensure_future(coro)
        while not task.done():
            sim_app.update()
        task.result()
    finally:
        sim_app.close()


if not os.environ.get("CHECK_PLEAS_NO_AUTORUN"):
    if _in_kit():  # Script Editor inside a running Isaac Sim
        asyncio.ensure_future(main_async(INPUT_DIR, OUTPUT_DIR, RUN_DROP_TEST, FORCE_PHYSICS, DROP_TEST_SECONDS))
    elif __name__ == "__main__":
        _run_standalone()
