# ur10e_cad_guided_planning

Modular Isaac Lab simulation environment for CAD-guided agentic assembly planning with a UR10e robot.

## Overview

A custom Isaac Lab (v2.3.0) environment running on Isaac Sim 5.1.0 inside Docker. Implements a peg-in-hole assembly task with a UR10e + Robotiq 2F-140 gripper mounted on a table workspace, observed by 3 Intel RealSense D405-matched cameras (top, front, wrist). Designed as the simulation backbone for a 4-tier Neuro-Symbolic architecture: LLM Planner → CAD Goal Generator → Diffusion Controller → Impedance Controller.

**Target platform**: Ubuntu 22.04 (Docker), NVIDIA GPU (driver ≥ 535), Python 3.11.

## Dependencies

| Package    | Version | Source |
|------------|---------|--------|
| Isaac Sim  | 5.1.0   | `pip` (via `uv sync`) |
| Isaac Lab  | 2.3.0   | `git clone --branch v2.3.0` |
| PyTorch    | 2.7.0   | CUDA 12.8 wheel |
| Python     | 3.11    | Container base |
| uv         | latest  | `astral.sh/uv/install.sh` |

System: Docker with NVIDIA Container Toolkit, `isaac-sim-v2` container.

## Installation & Build

```bash
# 1. Clone
git clone https://github.com/rpl-iitb/ur10e_cad_guided_planning.git
cd ur10e_cad_guided_planning

# 2. Enter Docker container
xhost +local:root
# ==========================================
# A. First-Time Setup (Create the Container)
# ==========================================
sudo docker run --name isaac-sim-v2 --gpus all -it -d \
  --entrypoint bash \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v $(pwd):/workspace/my_isaac_project \
  nvcr.io/nvidia/isaac-sim:5.1.0

# ==========================================
# B. Everyday Use (Start Existing Container)
# ==========================================
sudo docker start isaac-sim-v2
sudo docker exec -u root -e DISPLAY=:1 -it isaac-sim-v2 bash

# 3. Inside Docker: setup
cd /workspace/my_isaac_project
git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git IsaacLab
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# Optimize uv for Docker filesystem & bridge to pre-installed NVIDIA libraries
export UV_LINK_MODE=copy
uv venv .venv --python /isaac-sim/kit/python/bin/python3 --system-site-packages
source .venv/bin/activate

uv sync
uv pip install -e .
```

## Usage

```bash
# Activate environment (inside Docker as root)
source .venv/bin/activate
unset PYTHONPATH
export CARB_APP_PATH=.venv/lib/python3.11/site-packages/isaacsim/kit
export ISAAC_PATH=.venv/lib/python3.11/site-packages/isaacsim
export EXP_PATH=.venv/lib/python3.11/site-packages/isaacsim/apps
export LD_LIBRARY_PATH=.venv/lib/python3.11/site-packages/isaacsim/kit

# Run headless with cameras
python scripts/random_agent.py --task=My-Peg-In-Hole-v0 --headless --enable_cameras

# Run with viewport (GUI)
DISPLAY=:1 python scripts/random_agent.py --task=My-Peg-In-Hole-v0 --enable_cameras
```

## Architecture

```
ur10e_cad_guided_planning/
├── config/extension.toml          # Package metadata
├── pyproject.toml                 # uv dependency manifest
├── setup.py                      # Editable install (pip install -e .)
├── scripts/
│   └── random_agent.py            # Entry point (AppLauncher → gym.make → loop)
└── my_lab_env/                    # Importable Python package
    ├── __init__.py                # Metadata + import side-effects
    ├── robots/
    │   ├── robot_bundles.py       # RobotBundle frozen dataclass (one-line swap)
    │   └── camera_cfgs.py         # RealSense D405 pinhole configs
    ├── tasks/
    │   └── direct/
    │       └── peg_in_hole/
    │           ├── __init__.py    # gym.register("My-Peg-In-Hole-v0")
    │           ├── peg_env_cfg.py # DirectRLEnvCfg (table + cameras + robot)
    │           └── peg_env.py     # DirectRLEnv lifecycle methods
    └── assets/                    # USD files (future: peg, hole, CAD models)
```

**Key design pattern**: `RobotBundle` aggregates all robot-specific config (joints, cameras, frames) into a frozen dataclass. Swapping from UR10e to UR7e = changing one line.

## Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| Physics rate | 200 Hz (`sim_dt=0.005`) | `peg_env_cfg.py` |
| Control rate | 20 Hz (`decimation=10`) | `peg_env_cfg.py` |
| Camera resolution | 320×240 | `camera_cfgs.py` |
| Camera FOV | 87° (D405-matched) | `camera_cfgs.py` |
| Table size | 0.8m × 1.2m at 0.75m height | `peg_env_cfg.py` |
| Robot mount | On table surface (z=0.775) | `peg_env_cfg.py` |

## Testing

```bash
# Smoke test: headless run (should print obs/action shapes and run without crash)
python scripts/random_agent.py --task=My-Peg-In-Hole-v0 --headless --enable_cameras

# Expected output:
# [PegInHoleEnv] Arm joints: [0, 1, 2, 3, 4, 5]
# [PegInHoleEnv] Gripper joints: [6]
# [Camera] top_rgb: torch.Size([1, 240, 320, 3])
```

## Known Issues / Limitations

1. **First run is slow** (~5 min) — Vulkan shader compilation. Cached for subsequent runs.
2. **RTX 3060 performance** — 3 cameras at 320×240 cause ~30% FPS drop. Use `--headless` for training.
3. **No physical peg/hole yet** — current task is reach-to-target skeleton. Phase 7 adds assembly objects.
4. **PYTHONPATH pollution** — host container has old Isaac Sim 4.0. Always run `unset PYTHONPATH`.
5. **`wrist_3_link` camera mount** — wrist camera is on `wrist_3_link`, not the gripper body. Slight offset from true EE.

## Maintainer

**Adarsh** — [@AdarshKorde](https://github.com/AdarshKorde)
