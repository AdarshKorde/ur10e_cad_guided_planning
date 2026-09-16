"""Configuration for the peg-in-hole environment."""

from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.envs import DirectRLEnvCfg,ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from isaaclab.sensors import CameraCfg
from isaaclab.controllers import DifferentialIKControllerCfg

from my_lab_env.robots import (
    ACTIVE_ROBOT_BUNDLE,
    REALSENSE_D405_TOP_CFG,
    REALSENSE_D405_FRONT_CFG,
)



@configclass
class PegInHoleEnvCfg(DirectRLEnvCfg):
    """Configuration for the peg-in-hole DirectRLEnv.
    Attributes:
        table_cfg: Rigid cuboid table as the workspace surface.
        top_camera_cfg: Fixed overhead camera (RealSense D405).
        front_camera_cfg: Fixed front-view camera (RealSense D405).
        wrist_camera_cfg: Robot-mounted wrist camera (RealSense D405).
        target_pos_default: Default reach target position above table.
    """

    # --- Simulation parameters ---
    sim_dt = 0.005          # 200 Hz physics (contact-rich needs high rate)
    decimation = 10         # 10 physics steps per env step -> 20 Hz control
    episode_length_s = 10.0

    # --- Spaces ---
    action_space = 7        # 6 arm joints + 1 gripper
    # Note: observation_space is declared as int for DirectRLEnv compatibility, 
    # but _get_observations returns a dict (allowed via disable_env_checker=True)
    observation_space = 26  # 6 pos + 6 vel + 3 EE pos + 3 peg pos + 3 disc pos + 4 disc quat + 1 gripper

    state_space = 0

    # --- Action Mode ---
    action_mode = "joint"   # Can be "joint" or "ee"

    ik_controller_cfg = DifferentialIKControllerCfg(
    command_type="pose",
    use_relative_mode=False,
    ik_method="dls",
    )
    # --- Simulation ---
    sim: SimulationCfg = SimulationCfg(dt=sim_dt, render_interval=decimation)

    # --- Robot (from active bundle) ---
    #robot_bundle: RobotBundle = ACTIVE_ROBOT_BUNDLE
    robot_cfg: ArticulationCfg = ACTIVE_ROBOT_BUNDLE.articulation_cfg.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.775),  # sits on top of table surface
            rot=(1.0, 0.0, 0.0, 0.0),
                 joint_pos={
                "shoulder_pan_joint": 0.0,
                "shoulder_lift_joint": -1.57,  # Stand upright
                "elbow_joint": 2,           # Bend forward over table (Lower arm is now horizontal)
                "wrist_1_joint": 0.5,          # <--- 0.0: Keep the wrist horizontal! (Like a pistol)
                "wrist_2_joint": 1.57,        # Twist wrist to orient camera
                "wrist_3_joint": 0.0,
            }

        ),
    )

    # === TABLE ===
    table_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=(2, 2, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                kinematic_enabled=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.6, 0.4, 0.2),  # wood-brown color
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.75),  # table top surface at z=0.775
        ),
    )

        # === PEG (Rod) ===
    peg_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Peg",
        spawn=sim_utils.CylinderCfg(
            radius=0.02,  # 4cm diameter rod
            height=0.20,  # 20cm tall
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, # Fixed to the table
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)), # Red rod
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.6, 0.0, 0.85), # Fixed position on table
        ),
    )

    # === DISC (with physical hole) ===
    disc_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Disc",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/workspace/my_isaac_project/disc_with_hole.usda",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.4, 0.2, 0.85), # Starts flat on table
        ),
    )


    
    # === CAMERAS (RealSense D405 matched) ===
    top_camera_cfg: CameraCfg = REALSENSE_D405_TOP_CFG
    front_camera_cfg: CameraCfg = REALSENSE_D405_FRONT_CFG
    wrist_camera_cfg: CameraCfg = ACTIVE_ROBOT_BUNDLE.wrist_camera_cfg


    # --- Joint names from bundle ---
    arm_joint_pattern: str = ACTIVE_ROBOT_BUNDLE.arm_joint_pattern
    gripper_joint_pattern: str = ACTIVE_ROBOT_BUNDLE.gripper_joint_pattern
    ee_frame: str = ACTIVE_ROBOT_BUNDLE.end_effector_frame
    num_arm_joints: int = ACTIVE_ROBOT_BUNDLE.num_arm_joints
    num_gripper_joints: int = ACTIVE_ROBOT_BUNDLE.num_gripper_joints

    # --- Target (a simple visual marker for now) ---
    # We'll add a proper RigidObjectCfg for the peg/hole later.
    # For the initial skeleton, the "target" is just a 3D position.
    target_pos = (0.3, 0.0, 1.0) # (x, y, z) in world frame


    # --- Viewport ---
    viewer: ViewerCfg = ViewerCfg(eye=(2.0, 1.5, 1.8), lookat=(0.0, 0.0, 0.8))

    # --- Scene ---
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1,
        env_spacing=4,
        replicate_physics=True,
    )
