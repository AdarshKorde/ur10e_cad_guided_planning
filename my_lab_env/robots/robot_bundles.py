"""Robot-selection bundles.

A RobotBundle groups everything that varies per-robot into one frozen
dataclass so each task env_cfg reads a single source of truth.
Switching robots is a one-line edit of ACTIVE_ROBOT_BUNDLE.
"""

from dataclasses import dataclass

from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import CameraCfg


@dataclass(frozen=True)
class RobotBundle:
    """Per-robot configuration aggregate.

    Attributes:
        name: Human-readable identifier (e.g., ``'ur10e'``).
        articulation_cfg: Isaac Lab articulation config with USD path,
            actuators, and initial joint state.
        arm_joint_pattern: Regex pattern matching arm joint names.
        gripper_joint_pattern: Regex pattern matching gripper joint names.
        end_effector_frame: Body name of the end-effector link.
        num_arm_joints: Number of independently actuated arm joints.
        num_gripper_joints: Number of independently actuated gripper joints.
        wrist_camera_cfg: Camera config for the wrist-mounted RealSense.
    """

    name: str
    articulation_cfg: ArticulationCfg
    arm_joint_pattern: str
    gripper_joint_pattern: str
    end_effector_frame: str
    num_arm_joints: int
    num_gripper_joints: int
    wrist_camera_cfg: CameraCfg


# --- UR10e + Robotiq 2F-140 (stand-in for UR7e) ---
from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG  # noqa: E402

from .camera_cfgs import REALSENSE_D405_WRIST_CFG  # noqa: E402

UR10E_BUNDLE: RobotBundle = RobotBundle(
    name="ur10e",
    articulation_cfg=UR10e_ROBOTIQ_GRIPPER_CFG,
    arm_joint_pattern="shoulder_.*|elbow_joint|wrist_.*",
    gripper_joint_pattern="finger_joint",
    end_effector_frame="robotiq_base_link",
    num_arm_joints=6,
    num_gripper_joints=1,
    wrist_camera_cfg=REALSENSE_D405_WRIST_CFG,
)

ACTIVE_ROBOT_BUNDLE: RobotBundle = UR10E_BUNDLE
