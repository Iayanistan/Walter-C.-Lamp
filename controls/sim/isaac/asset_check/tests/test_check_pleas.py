"""Tests for the pure-USD parts of check_pleas_isaac.py (no Isaac Sim needed: pip install usd-core numpy pytest).

Builds synthetic assets the way the asset converter would hand them over (mm geometry tagged as
metres, Y-up) and checks classification, unit fixing, colliders, rigid bodies and mass."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ["CHECK_PLEAS_NO_AUTORUN"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_pleas_isaac as cp  # noqa: E402

cp._load_pxr()
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

N = 48


def revolve(profile, cap_first=True, cap_last=True):
    """Revolve an open (r, y) polyline about Y. Optional n-gon caps close the end rings."""
    pts, faces, counts = [], [], []
    for r, y in profile:
        for j in range(N):
            a = 2 * math.pi * j / N
            pts.append((r * math.cos(a), y, r * math.sin(a)))
    for i in range(len(profile) - 1):
        for j in range(N):
            a, b = i * N + j, i * N + (j + 1) % N
            c, d = b + N, a + N
            faces += [a, d, c, b]
            counts.append(4)
    last = (len(profile) - 1) * N
    if cap_first:
        faces += list(range(N)); counts.append(N)
    if cap_last:
        faces += list(range(last + N - 1, last - 1, -1)); counts.append(N)
    return pts, counts, faces


def profile_volume(profile):
    poly = [(0.0, profile[0][1])] + list(profile) + [(0.0, profile[-1][1])]
    A = cx = 0.0
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        cr = x0 * y1 - x1 * y0
        A += cr
        cx += (x0 + x1) * cr
    A /= 2
    return abs(2 * math.pi * (cx / (6 * A)) * A)


def write_mesh_usd(path, profile, up="Y", mpu=1.0, caps=(True, True), name="Root"):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, up)
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    pts, counts, idx = revolve(profile, *caps)
    m = UsdGeom.Mesh.Define(stage, f"/{name}/geom")
    m.CreatePointsAttr(pts); m.CreateFaceVertexCountsAttr(counts); m.CreateFaceVertexIndicesAttr(idx)
    stage.GetRootLayer().Save()
    return path


# 250 mL Erlenmeyer in mm: 85 mm base, 145 mm tall, 1.6 mm wall
OUTER = [(42.5, 0), (42.5, 8), (12, 110), (12, 145)]
FLASK = OUTER + [(10.4, 145), (10.4, 110.5), (40.9, 8.5), (40.9, 1.6)]


def rec():
    return dict(errors=[], warnings=[], notes=[])


def test_classify_rules_and_overrides(tmp_path):
    assert cp.classify(Path("Erlenmeyer_250mL.stl"), {})["role"] == "vessel"
    assert cp.classify(Path("hot_plate_IKA.obj"), {})["role"] == "fixture"
    assert cp.classify(Path("funnel_stand.stl"), {})["role"] == "fixture"
    assert cp.classify(Path("AG-105-145_finger.stl"), {})["material"] == "silicone_rubber"
    assert cp.classify(Path("SCITUS_dispenser.glb"), {})["role"] == "fixture"
    g = cp.classify(Path("mystery.obj"), {})
    assert g["guessed"] and g["role"] == "part"
    o = cp.classify(Path("mystery.obj"), {"myst*": {"role": "fixture", "material": "aluminum"}})
    assert o["role"] == "fixture" and not o["guessed"]
    with pytest.raises(ValueError):
        cp.classify(Path("x.obj"), {"x.obj": {"material": "unobtainium"}})


def test_erlenmeyer_mm_yup_gets_fixed_and_realistic_mass(tmp_path):
    src = write_mesh_usd(tmp_path / "erl.usda", FLASK)
    out = tmp_path / "out" / "erl_sim_ready.usd"
    r = rec()
    cp.make_sim_ready(src, out, cp.classify(Path("erlenmeyer_250ml.stl"), {}), r)
    expected = profile_volume(FLASK) * 1e-9 * 2230
    assert r["mass_kg"] == pytest.approx(expected, rel=0.02)
    assert 0.07 < r["mass_kg"] < 0.2, r["mass_kg"]          # real 250 mL flasks are ~0.1-0.13 kg
    assert "mesh volume" in r["mass_method"]
    assert any("assumed mm" in w for w in r["warnings"])
    assert any("Y-up" in w for w in r["warnings"])
    ex = sorted(r["extents_m"])
    assert ex[2] == pytest.approx(0.145, abs=2e-3) and ex[0] == pytest.approx(0.085, abs=2e-3)

    s = Usd.Stage.Open(str(out))
    assert UsdGeom.GetStageUpAxis(s) == "Z" and UsdGeom.GetStageMetersPerUnit(s) == 1.0
    root = s.GetDefaultPrim()
    assert root.HasAPI(UsdPhysics.RigidBodyAPI) and root.HasAPI(UsdPhysics.MassAPI)
    # stands upright on Z after the fix
    rng = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(root).ComputeAlignedRange()
    assert (rng.GetMax() - rng.GetMin())[2] == pytest.approx(0.145, abs=2e-3)
    geom = s.GetPrimAtPath(root.GetPath().AppendChild("geom"))
    assert UsdPhysics.MeshCollisionAPI(geom).GetApproximationAttr().Get() == "convexDecomposition"
    mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial("physics")
    assert mat and UsdPhysics.MaterialAPI(mat.GetPrim()).GetStaticFrictionAttr().Get() == pytest.approx(0.65)
    com = UsdPhysics.MassAPI(root).GetCenterOfMassAttr().Get()
    assert 20 < com[1] < 80  # mm, low in the flask, above the base


def test_solid_flask_and_open_funnel_use_shell_estimate(tmp_path):
    solid = write_mesh_usd(tmp_path / "solid.usda", OUTER)  # closed outer skin only
    r = rec()
    cp.make_sim_ready(solid, tmp_path / "o1.usd", cp.classify(Path("flask_solid.stl"), {}), r)
    assert "solid" in r["mass_method"] and 0.05 < r["mass_kg"] < 0.3

    funnel = [(50, 100), (4, 40), (4, 0)]
    f = write_mesh_usd(tmp_path / "funnel.usda", funnel, caps=(False, False))
    r = rec()
    cp.make_sim_ready(f, tmp_path / "o2.usd", cp.classify(Path("glass_funnel.obj"), {}), r)
    assert "not watertight" in r["mass_method"] and 0.01 < r["mass_kg"] < 0.2


def test_fixture_is_static_triangle_mesh(tmp_path):
    src = write_mesh_usd(tmp_path / "hp.usda", [(90, 0), (90, 100)], up="Z", mpu=0.001)  # already tagged mm
    r = rec()
    out = tmp_path / "hp_sim.usd"
    cp.make_sim_ready(src, out, cp.classify(Path("hotplate.stl"), {}), r)
    s = Usd.Stage.Open(str(out))
    root = s.GetDefaultPrim()
    assert not root.HasAPI(UsdPhysics.RigidBodyAPI)
    geom = s.GetPrimAtPath(root.GetPath().AppendChild("geom"))
    assert geom.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(geom).GetApproximationAttr().Get() == "none"
    assert not any("assumed" in w for w in r["warnings"])  # units were tagged, no guessing
    assert max(r["extents_m"]) == pytest.approx(0.18, abs=2e-3)


def test_existing_physics_kept_unless_forced(tmp_path):
    src = write_mesh_usd(tmp_path / "e.usda", FLASK)
    st = Usd.Stage.Open(str(src)); UsdPhysics.RigidBodyAPI.Apply(st.GetDefaultPrim()); st.Save()
    r = rec()
    cp.make_sim_ready(src, tmp_path / "k.usd", cp.classify(Path("beaker.usd"), {}), r)
    assert any("already had physics" in w for w in r["warnings"]) and "mass_kg" not in r
    r = rec()
    cp.make_sim_ready(src, tmp_path / "f.usd", cp.classify(Path("beaker.usd"), {}), r, force=True)
    assert "mass_kg" in r


def test_robot_articulation_gets_drives(tmp_path):
    p = tmp_path / "robot.usda"
    s = Usd.Stage.CreateNew(str(p)); UsdGeom.SetStageUpAxis(s, "Z")
    root = UsdGeom.Xform.Define(s, "/fr3"); s.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    for n in ("base_link", "link1"):
        UsdGeom.Cube.Define(s, f"/fr3/{n}").CreateSizeAttr(0.1)
    j = UsdPhysics.RevoluteJoint.Define(s, "/fr3/j1")
    f = UsdPhysics.RevoluteJoint.Define(s, "/fr3/finger_joint")
    d = UsdPhysics.DriveAPI.Apply(f.GetPrim(), "angular"); d.CreateStiffnessAttr(100.0)
    s.Save()
    r = rec()
    out = tmp_path / "robot_sim.usd"
    cp.make_sim_ready(p, out, dict(role="robot", material="aluminum"), r, is_robot=True)
    assert r["articulation"]["drives_added"] == ["j1"]
    s2 = Usd.Stage.Open(str(out))
    assert UsdPhysics.DriveAPI(s2.GetPrimAtPath("/fr3/j1"), "angular").GetStiffnessAttr().Get() == cp.ARM_DRIVE["stiffness"]


def test_urdf_precheck_finds_missing_meshes(tmp_path):
    pkg = tmp_path / "fr3wms_ag145_description"
    (pkg / "urdf").mkdir(parents=True); (pkg / "meshes").mkdir()
    (pkg / "meshes" / "base.stl").write_bytes(b"solid x\nendsolid x\n")
    u = pkg / "urdf" / "r.urdf"
    u.write_text("""<robot name="fr3"><link name="a"><visual><geometry>
      <mesh filename="package://fr3wms_ag145_description/meshes/base.stl"/></geometry></visual></link>
      <link name="b"><visual><geometry><mesh filename="package://fr3wms_ag145_description/meshes/gone.stl"/></geometry></visual></link>
      <joint name="j1" type="revolute"><parent link="a"/><child link="b"/></joint>
      <joint name="m" type="revolute"><mimic joint="j1"/><parent link="a"/><child link="b"/></joint></robot>""")
    pre = cp.urdf_precheck(u, tmp_path)
    assert pre["links"] == 2 and pre["joints"] == 2 and pre["mimic"] == 1
    assert pre["missing"] == ["package://fr3wms_ag145_description/meshes/gone.stl"]
    (tmp_path / "bad.urdf").write_text("<robot")
    assert "not valid XML" in cp.urdf_precheck(tmp_path / "bad.urdf", tmp_path)["error"]


def test_unit_guess():
    assert cp.guess_unit_fix(145.0, "vessel")[0] == 0.001
    assert cp.guess_unit_fix(0.145, "vessel")[0] == 1.0
    assert cp.guess_unit_fix(1200.0, "fixture")[0] == 0.001
    fix, note = cp.guess_unit_fix(5e6, "part")
    assert fix == 1.0 and "no unit guess" in note


def test_reports(tmp_path):
    recs = [dict(file="a.stl", status="PASS", kind="mesh", role="vessel", material="borosilicate_glass", mass_kg=0.11,
                 extents_m=[0.085, 0.085, 0.145], errors=[], warnings=[], notes=[], physics="vessel",
                 drop_test=dict(ok=True, notes=["dropped 10 mm"])),
            dict(file="b.pdf", status="SKIPPED", kind="other", errors=[], warnings=[], notes=["not 3D"])]
    cp.write_reports(recs, tmp_path, tmp_path)
    md = (tmp_path / "report.md").read_text()
    assert "1 PASS" in md and "| a.stl | PASS |" in md
    assert json.loads((tmp_path / "classification_used.json").read_text()) == {"a.stl": {"role": "vessel", "material": "borosilicate_glass", "mass_kg": 0.11}}
