# Pika Sense → Piper Teleop Setup Log

**Date:** Sept 3, 2026
**Goal:** Control the Piper arm tonight using Pika Sense (handheld) as a leader device.

## Starting point
- One Piper arm (not Piper-X), stock parallel gripper, no Pika Gripper.
- Two Pika Sense handheld units (only one used tonight).
- Had Vive lighthouse base stations (v2, rounded) but no tripods, no prior Pika setup.

## Decision path
Explored a few options before settling on teleop:
1. Swap a different camera onto the robot + collect with handheld Sense — rejected, too much FOV/extrinsics/gripper-appearance matching work.
2. Mount the spare Sense directly on the arm (no motor, passive) — viable but needs a servo retrofit for the gripper.
3. **Use Sense as a teleop leader, robot follows** — chosen. No embodiment gap: robot's own cameras/gripper used at both collection and execution, and AgileX has an official teleop path for this.

## Base station setup
- Confirmed base stations are IR emitters only — never connect to the PC. Positioning tag (a Vive Tracker 3.0 under the hood) talks to a USB dongle via radio.
- Paired the tag to the dongle via SteamVR — had to install Steam on Ubuntu (broken bootstrap, fixed by wiping `~/.steam/debian-installation` and retrying), then switched to pairing via a Windows laptop instead, which worked cleanly.
- Mounted stations by stacking tables (2.6 m), diagonal placement, angled down at the workspace.
- Calibration (`survive-cli --force-calibrate`) failed repeatedly at first:
  - Tag battery kept dying (green LED = "receiver connected," not "charged" — misleading).
  - Dongle wasn't enumerating on Linux until udev rules were applied *and* the dongle was replugged.
  - Only one lighthouse was ever detected — turned out both stations were on channel 0, colliding. Pressed the channel button on one via the pinhole to separate them.
- Final calibration: **`error failures 0`**, confirmed stable in a moving-tag test at the mounted height.

## Software stack build (`pika_ros`, ROS2/Humble branch)
- Cloned `pika_ros` (`ros2` branch matches Ubuntu 22.04 + Humble exactly).
- Pulled submodules, unzipped the prebuilt `install.zip` (contained `survive-cli`, no libsurvive build needed).
- Missing pieces discovered and fixed one at a time:
  - `LD_LIBRARY_PATH` needed pointing at `install/libsurvive/lib` for `survive-cli` to run at all.
  - `agx_arm_ctrl` package didn't exist in `pika_ros` — it lives in a separate AgileX repo, `agx_arm_ros`, cloned separately into `src/`.
  - Missing Python deps in venv: `empy==3.3.4`, `catkin_pkg`, `lark`, `scipy`.
  - `pinocchio`'s pip package (`pin`) doesn't ship casadi bindings at all — had to install Miniconda and build a dedicated conda env (`pika_pin`) just for `arm_ik_pose_node.py`. First conda attempt failed from an ABI mismatch (pinned incompatible pinocchio/casadi versions); recreated letting conda-forge's solver pick compatible versions.
  - A stray user-site `casadi` install (`~/.local/...`) was shadowing the conda env's version — had to `pip uninstall` and clean it out.
  - Piper's gripper URDF (`piper_with_gripper_description.urdf`) didn't exist — only the `.xacro` source did. Expanded it manually with `xacro ... -o ...` and rebuilt.
  - `pyAgxArm` (AgileX's arm SDK) wasn't installed at all — installed via pip from GitHub.
  - `agx_arm_ctrl_single`'s console-script had a hardcoded `#!/usr/bin/python3` shebang (colcon itself is a system tool, so it always bakes in the system interpreter) — worked around by running the node's `.py` file directly with venv's python instead of via `ros2 run`.

## Getting it live
- CAN interface (`can0`) needed manual bring-up each session: `ip link set can0 type can bitrate 1000000` + `up`.
- Verified arm hardware directly over CAN with a standalone `pyAgxArm` script — got real firmware info back, confirming hardware was fine even while the ROS node was still broken.
- Once `agx_arm_ctrl_single` ran correctly: joints enabled, gripper initialized, `/feedback/tcp_pose` started publishing.
- Called `/teleop_trigger` service manually (physical double-click gesture path never got tested) — returned `success=True`.
- **Arm moved, tracking the Sense's motion.**

## Known issues to fix next
- Motion is jerky; gripper drops out intermittently.
- Root cause found: `arm_ik_pose_node.py` (casadi-based IK) is burning 500%+ CPU on an 8-core machine despite only running at 30 Hz (`/delta_pose` rate) — strongly suggests the casadi `Function`/solver is being rebuilt on every callback instead of once at init.
- Next step: check `arm_ik_pose_node.py` for where the casadi function is constructed; move it out of the per-call path if it's inside the callback.

## End state
Full pipeline working end-to-end: lighthouse tracking → Sense pose/gripper → delta pose → IK → arm control, running across sensor bridge, arm control node, and a conda-isolated IK node. Teleoperation confirmed functional; smoothness is a follow-up tuning task.
