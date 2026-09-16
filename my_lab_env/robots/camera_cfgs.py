"""RealSense D405-matched camera configurations.

The Intel RealSense D405 has:
  - 87° × 58° FOV (H × V)
  - Up to 1280×720 resolution
  - 7 cm – 50 cm ideal depth range
  - RGB + stereo depth

We model it as a pinhole camera with matched optics.
The focal_length and horizontal_aperture are derived from:

    FOV = 2 * atan(horizontal_aperture / (2 * focal_length))
    87° ≈ 2 * atan(3.6 / (2 * 1.93))

Three camera placements:
  - TOP:   Fixed overhead, looking straight down at the table
  - FRONT: Fixed in front of the table, slightly elevated
  - WRIST: Mounted on the robot's end-effector, moves with the arm
"""

import math
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg


# --- Shared D405 optical parameters ---
_D405_FOCAL_LENGTH = 1.93
_D405_HORIZONTAL_APERTURE = 3.6
_D405_CLIPPING_RANGE = (0.04, 4.0)  # 4 cm to 2 m (wider than real D405 for sim)
_D405_DATA_TYPES = ["rgb", "distance_to_image_plane"]

# Training resolution (fast on RTX 3060)
_DEFAULT_WIDTH = 320
_DEFAULT_HEIGHT = 240


# --- TOP CAMERA: Fixed overhead ---
REALSENSE_D405_TOP_CFG = CameraCfg(
    prim_path="/World/envs/env_.*/TopCamera",
    update_period=0.0,  # update every render step
    height=_DEFAULT_HEIGHT,
    width=_DEFAULT_WIDTH,
    data_types=_D405_DATA_TYPES,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=_D405_FOCAL_LENGTH,
        focus_distance=1.0,
        horizontal_aperture=_D405_HORIZONTAL_APERTURE,
        clipping_range=_D405_CLIPPING_RANGE,
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.5, 0.18, 1.6),
        # opengl convention: camera looks along -Z. Identity = looking down.
        rot=( 0.707, 0, 0, 0.707 ),
        convention="opengl",
    ),
)


# --- FRONT CAMERA: Fixed in front of table ---
REALSENSE_D405_FRONT_CFG = CameraCfg(
    prim_path="/World/envs/env_.*/FrontCamera",
    update_period=0.0,
    height=_DEFAULT_HEIGHT,
    width=_DEFAULT_WIDTH,
    data_types=_D405_DATA_TYPES,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=_D405_FOCAL_LENGTH,
        focus_distance=1.0,
        horizontal_aperture=_D405_HORIZONTAL_APERTURE,
        clipping_range=_D405_CLIPPING_RANGE,
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(1.3, 0.0, 1.1),
        # Rotate so camera's -Z points toward -X (back at robot)
        # -90° around Y axis: (cos(-45°), 0, sin(-45°), 0)
        rot=( 0.5, 0.5, 0.5, 0.5 ),
        convention="opengl",
    ),
)



# --- WRIST CAMERA: Mounted on robot end-effector ---
REALSENSE_D405_WRIST_CFG = CameraCfg(
    prim_path="/World/envs/env_.*/Robot/wrist_3_link/WristCamera",
    update_period=0.0,
    height=_DEFAULT_HEIGHT,
    width=_DEFAULT_WIDTH,
    data_types=_D405_DATA_TYPES,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=2,
        focus_distance=0.3,
        horizontal_aperture=4.5,
        clipping_range=(0.01,10),
    ),
     offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.08, 0.05),
        rot=(0, 0.0, 1.0,0.0),
        convention="opengl",
    ),
)