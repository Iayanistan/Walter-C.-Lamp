# Isaac Sim for the Walter cell

Isaac Sim plays the part of the robot. ros2_control talks to it through
`topic_based_ros2_control`, so MoveIt, the safety filter, the GR00T bridge and the recorder run
exactly as they will on the real IRB 120.

```
ros2_control (TopicBasedSystem) --/isaac_joint_commands-->   Isaac Sim articulation (arm)
                                --/isaac_gripper_commands--> Isaac Sim articulation (gripper)
                                <--/isaac_joint_states-----  Isaac Sim
GR00T bridge / recorder         <--/scene_camera, /wrist_camera image_raw-- Isaac Sim cameras
everything (use_sim_time)       <--/clock------------------  Isaac Sim
```

## Versions

Isaac Sim 5.x on Ubuntu 24.04 with ROS 2 Jazzy (Isaac Sim 5 supports Humble and Jazzy). An RTX
GPU is required. A 24 GB card is comfortable for the sim; GR00T fine-tuning wants a separate
40 GB+ GPU or a cloud node.

## Run on Isaac Sim 6.2 with the FR3 WMS + AG-105-145 (current setup, Windows)

1. Import `controls/fr3wms_ag145_description/urdf/fr3wms_ag145_cell.urdf` once in the GUI (Base Type: Fixed),
   set the joint drives and colliders, and save it next to the `urdf` folder as
   `controls/fr3wms_ag145_description/fr3wms_ag145.usd` (any name works; use yours in the command below).
   The tutorial's Step 1.3 walks through it. The cell URDF bolts the arm to the bench at 0.90 m, yawed 180 deg.
2. Start the scene from the repo root in Command Prompt. On Windows the launcher is `python.bat`
   (`python.sh` is the Linux one); replace `C:\isaacsim` with the folder you unzipped Isaac Sim into:

```bat
C:\isaacsim\python.bat controls\sim\isaac\walter_isaac_scene.py --usd controls\fr3wms_ag145_description\fr3wms_ag145.usd --seed 1
```

The Isaac Sim 6.x importer nests the links under `Geometry/bench_mount`, so if the console says the wrist link is not
found, pass the full path (relative to `/World/fr3`):

```bat
--gripper-link Geometry/bench_mount/base_link/shoulder_Link/upperarm_Link/forearm_Link/wrist1_Link/wrist2_Link/wrist3_Link/gripper_base_link
```

If it says the articulation root is not found, look for the prim with Articulation Root in the Property
panel and pass `--articulation-root /World/fr3/<...>`.

Isaac's `python.bat` ships its own ROS 2 Jazzy libraries, so Windows needs no ROS install. The controls
stack (`bringup.launch.py`) runs on Ubuntu: WSL2 on the same PC (set `networkingMode=mirrored` in
`%UserProfile%\.wslconfig` so ROS 2 topics reach Windows) or a Linux machine on the same network.

Isaac Sim 6 deprecates `isaacsim.core.api/prims/utils` and a few ROS 2 node inputs this script uses
(`targetPrim`, `targetPrims`, `frameSkipCount`). NVIDIA's 6.2 docs still list them as deprecated (removal planned for a later release), so expect deprecation warnings,
not errors. The ROS side still needs the joint-name changes in the tutorial's Step 1.5 (`j1..j6`,
`finger_joint`) before `bringup.launch.py` drives this robot.

## Run (Isaac Sim 5.x, old IRB 120 / placeholder-gripper cell)

```bash
# 1. Expand the cell for Isaac (absolute mesh paths, isaac ros2_control block)
source ~/walter_ws/install/setup.bash
xacro $(ros2 pkg prefix walter_description)/share/walter_description/urdf/walter_cell.urdf.xacro hardware:=isaac \
  | sed "s#package://walter_description#$(ros2 pkg prefix walter_description)/share/walter_description#g" \
  > /tmp/walter_isaac.urdf

# 2. Start the scene (Isaac Sim's python.sh; source ROS 2 Jazzy first or use Isaac's bundled libs)
~/isaacsim/python.sh walter_isaac_scene.py --urdf /tmp/walter_isaac.urdf --gripper-link gripper_body --seed 1

# 3. Bring up the controls stack against the sim
ros2 launch walter_bringup bringup.launch.py hardware:=isaac
```

**FAIRINO FR3** (the final arm): add `robot:=fr3` to the xacro and launch commands, and resolve the
FAIRINO meshes too (needs `fairino_description` from `walter_fr3.repos` built in the workspace):

```bash
xacro $(ros2 pkg prefix walter_description)/share/walter_description/urdf/walter_cell.urdf.xacro robot:=fr3 hardware:=isaac \
  | sed -e "s#package://walter_description#$(ros2 pkg prefix walter_description)/share/walter_description#g" \
        -e "s#package://fairino_description#$(ros2 pkg prefix fairino_description)/share/fairino_description#g" \
  > /tmp/walter_isaac_fr3.urdf
~/isaacsim/python.sh walter_isaac_scene.py --urdf /tmp/walter_isaac_fr3.urdf --gripper-link gripper_body --seed 1
ros2 launch walter_bringup bringup.launch.py robot:=fr3 hardware:=isaac
```

`walter_isaac_scene.py` was written against the Isaac Sim 5.0 API but has not been run yet.
On the first launch, check the console for renamed node types or import-config fields; everything
else in the stack has been run against mock hardware.

## Making training data in sim

1. Start the scene with a new `--seed` per batch, so the flask position changes.
2. `ros2 run walter_control episode_recorder --ros-args -p dataset_dir:=~/walter_data/flask_to_hotplate -p use_sim_time:=true`
3. Drive the skill: a scripted task file run by `task_runner` (cheap, many episodes) or teleop
   through MoveIt Servo with a SpaceMouse (slower, more natural motion). Bracket each demo with
   `~/start` and `~/stop` on the recorder.
4. Mix in real-cell demos later. Sim-only fine-tunes usually need some real data to close the
   visual gap; the scene camera matches the spill-detection webcam view to make that easier.

Domain randomisation worth adding next: flask position (already done), lighting, bench texture,
camera pose jitter of about 1 cm and 2°, and flask fill level.

## Error injection and simulated tags

- `--misplace-mm 20` starts the funnel stand 20 mm off its marks in a random direction (set by `--seed`).
  Use it to record and test GR00T recovery demonstrations.
- The scene publishes ground-truth TF frames `tag_0` (bench reference), `tag_2` (hot plate) and
  `tag_4` (funnel stand), so `ros2 run walter_skills placement_checker --ros-args -p use_sim_time:=true`
  works against the sim without a camera. Teach their expected poses once with
  `ros2 run walter_skills teach --station funnel --tag` while the scene runs with no misplacement.
