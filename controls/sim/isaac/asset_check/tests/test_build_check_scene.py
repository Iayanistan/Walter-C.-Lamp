"""Scene builder test with synthetic sim-ready assets (usd-core only)."""
import json
import os
import sys
from pathlib import Path

os.environ["CHECK_PLEAS_NO_AUTORUN"] = "1"
os.environ["CHECK_SCENE_NO_AUTORUN"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_check_scene as bs  # noqa: E402
import check_pleas_isaac as cp  # noqa: E402
import test_check_pleas as t  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402


def test_scene_layout(tmp_path):
    check = tmp_path / "_isaac_check"
    items = [("erlenmeyer_250ml", t.FLASK, (True, True)), ("Erlenmeyer 500mL", t.FLASK, (True, True)),
             ("hotplate", [(90, 0), (90, 100)], (True, True)), ("glass_funnel", [(50, 100), (4, 40), (4, 0)], (False, False))]
    recs = []
    for name, prof, caps in items:
        src = t.write_mesh_usd(tmp_path / f"{cp._safe_name(name)}.usda", prof, caps=caps)
        info = cp.classify(Path(name + ".stl"), {})
        out = check / cp._safe_name(name) / f"{cp._safe_name(name)}_sim_ready.usd"
        r = t.rec()
        cp.make_sim_ready(src, out, info, r)
        recs.append(dict(file=name + ".stl", status="PASS", role=info["role"], sim_ready_usd=str(out)))
    recs.append(dict(file="notes.pdf", status="SKIPPED"))
    (check / "report.json").write_text(json.dumps(recs))

    assets = bs.collect_assets(check)
    assert len(assets) == 4
    res = bs.build_scene(assets, check / "check_scene.usda")
    assert len(res["placed"]) == 4 and not res["skipped"]

    stage = Usd.Stage.Open(res["path"])
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
    boxes = []
    for p in stage.GetPrimAtPath("/World/Assets").GetChildren():
        r = cache.ComputeWorldBound(p).ComputeAlignedRange()
        assert -1e-6 <= r.GetMin()[2] < 0.01, (p.GetPath(), r)   # sitting on the floor
        boxes.append(r)
        assert p.GetChild("asset").HasAPI(UsdPhysics.RigidBodyAPI) or "hotplate" in p.GetName()
    for i in range(len(boxes)):  # no two assets overlap
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            overlap = all(a.GetMin()[k] < b.GetMax()[k] - 1e-6 and b.GetMin()[k] < a.GetMax()[k] - 1e-6 for k in range(2))
            assert not overlap
    # fixture row is behind (greater y than) the vessel row
    ys = {pl["role"]: pl["position"][1] for pl in res["placed"]}
    assert ys["fixture"] > ys["vessel"]
    assert stage.GetPrimAtPath("/World/Ground").HasAPI(UsdPhysics.CollisionAPI)
    assert stage.GetPrimAtPath("/World/CheckCamera")
