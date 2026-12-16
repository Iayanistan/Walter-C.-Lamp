# Asset check: import + make sim-ready in Isaac Sim

`check_pleas_isaac.py` imports every 3D file in a folder (default `~/Downloads/Check pleas`), reports
whether each imported cleanly and why not, and writes one physics-ready USD per asset.

## Run (Windows, Isaac Sim 6.x)

Standalone, headless (recommended on the 8 GB 2080 Super):

```bat
cd C:\path\to\isaac-sim
python.bat C:\path\to\Walter-C.-Lamp\controls\sim\isaac\asset_check\check_pleas_isaac.py --input "%USERPROFILE%\Downloads\Check pleas"
```

Flags: `--gui` (watch the drop tests), `--no-drop-test`, `--force` (replace physics already in a USD),
`--seconds 3`, `--output <dir>`.

Inside an open Isaac Sim: **Window > Script Editor**, File > Open this script, check `INPUT_DIR` near the top, **Run**.
It runs async so the UI keeps updating; progress prints to the Script Editor / Console.

## Output (`<input>\_isaac_check\`)

| File | What |
|---|---|
| `report.md` / `report.json` | PASS / WARN / FAIL / SKIPPED per file with reasons |
| `<name>\<name>_sim_ready.usd` | Flattened, Z-up, metres, colliders + rigid body + mass + physics material |
| `classification_used.json` | Role/material/mass chosen per file |

To correct a guess, copy `classification_used.json` to `<input>\isaac_overrides.json`, edit, and re-run.
Keys are file-name globs; fields: `role` (vessel, part, fixture, robot_part, visual), `material`
(see `MATERIALS` in the script), `mass_kg`, `unit_scale` (e.g. 0.001 for mm), `approximation`, `up_axis`.

## What it decides

| Role | Physics | Collider |
|---|---|---|
| vessel (flask, beaker, funnel, cylinder, bottle) | rigid body, mass from mesh | convex decomposition |
| part (caps, stir bars, unknown) | rigid body | convex hull |
| fixture (hot plate, stand, dispenser, table) | static | triangle mesh |
| robot_part (loose FR3 / AG-105-145 meshes) | static | convex hull (import the URDF for joints) |
| URDF | articulation, solver 32/1, self-collision off, placeholder drives only where missing | from the importer |

Mass: watertight mesh -> mesh volume x density (a hollow 250 mL Erlenmeyer comes out ~0.09-0.11 kg).
Open mesh, or a vessel modelled as a solid lump -> surface area x wall thickness x density.

Units: unit-less STL/OBJ in mm show up 1000x too big; anything over 2 m (4 m for fixtures) gets the first of
mm / cm / inch that makes it a sane size, with a warning. Y-up sources are rotated to Z-up.

Drop test: each asset is dropped on a ground plane for 3 s. Vessels/parts must not fall through, explode or
slide away; fixtures get a 1 cm probe ball dropped on top; robots must not sag more than 5 cm.

Tests (no Isaac Sim needed): `pip install usd-core numpy pytest && pytest tests`.

## See everything in one scene

`build_check_scene.py` lays every `*_sim_ready.usd` out on one floor (fixtures at the back, vessels, then parts,
robots to the left), adds lights, a physics scene and a camera, saves `_isaac_check\check_scene.usda`, and opens it.
It runs the checker first if there is no report yet. Press Play to watch the physics.

```bat
cd /d C:\isaacsim
python.bat "<repo>\controls\sim\isaac\asset_check\build_check_scene.py" --input "%USERPROFILE%\Downloads\Check pleas"
```
