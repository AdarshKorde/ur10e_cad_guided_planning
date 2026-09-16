"""Peg-in-hole environment implementation.
Inherits from DirectRLEnv. Includes:
  - Table as workspace surface
  - 3 cameras (top, front, wrist) matching RealSense D405
  - Robot mounted on the table
"""
from __future__ import annotations

import torch
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation,RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import Camera
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane

from .peg_env_cfg import PegInHoleEnvCfg


class PegInHoleEnv(DirectRLEnv):
    """Peg-in-hole task with table workspace and 3 cameras.
    The robot must move its end-effector to a randomized target
    position above the table. Physical peg and hole objects will
    be added in a later phase.
    """


    cfg: PegInHoleEnvCfg

    def __init__(self, cfg: PegInHoleEnvCfg, render_mode: str | None = None, **kwargs):
        # super().__init__() calls _setup_scene() internally!
        super().__init__(cfg, render_mode, **kwargs)

        # Find joint indices (lists of ints into the joint array)
        self._arm_joint_idx, _ = self.robot.find_joints(self.cfg.arm_joint_pattern)
        self._gripper_joint_idx, _ = self.robot.find_joints(self.cfg.gripper_joint_pattern)
        self._all_joint_idx = self._arm_joint_idx + self._gripper_joint_idx

        # Find end-effector body index for reading EE position
        self._ee_body_idx, _ = self.robot.find_bodies(self.cfg.ee_frame)


        # Check if cameras were spawned
        self._has_cameras = hasattr(self, "top_camera")
        if self._has_cameras:
            print(f"[PegInHoleEnv] Cameras enabled: top, front, wrist")
        else:
            print(f"[PegInHoleEnv] Cameras NOT enabled (use --enable_cameras)")


        # Action buffer
        self._actions = torch.zeros(self.num_envs, self.cfg.action_space, device=self.device)

        print(f"[PegInHoleEnv] Arm joints: {self._arm_joint_idx}")
        print(f"[PegInHoleEnv] Gripper joints: {self._gripper_joint_idx}")
        print(f"[PegInHoleEnv] EE body idx: {self._ee_body_idx}")


        # Setup IK controller if using EE action mode
        self.action_mode = self.cfg.action_mode
        if self.action_mode == "ee":
            from isaaclab.controllers import DifferentialIKController
            self.ik_controller = DifferentialIKController(self.cfg.ik_controller_cfg, num_envs=self.num_envs, device=self.device)
            # Jacobian link index is typically body_idx - 1 for fixed-base robots
            self._jacobi_body_idx = self._ee_body_idx[0] - 1
            print("[PegInHoleEnv] Dual-Mode: Initialized Differential IK Controller for EE actions.")
        else:
            print("[PegInHoleEnv] Dual-Mode: Using standard Joint Position actions.")

    def _setup_scene(self):
        """Instantiate all assets and build the scene. Called once by super().__init__()."""

        # 1. Robot articulation
        self.robot = Articulation(self.cfg.robot_cfg)

        # 2. Ground plane and table
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        
        # --- Table ---
        self.table = RigidObject(self.cfg.table_cfg)

        # --- Physical Props ---
        self.peg = RigidObject(self.cfg.peg_cfg)
        self.disc = RigidObject(self.cfg.disc_cfg)


        # --- Cameras (only if enable_cameras was passed) ---
        # Camera objects are always created so the scene graph is complete.
        # They only produce data when enable_cameras is set at runtime.
        self.top_camera = Camera(self.cfg.top_camera_cfg)
        self.front_camera = Camera(self.cfg.front_camera_cfg)
        self.wrist_camera = Camera(self.cfg.wrist_camera_cfg)


        # 3. Clone environments for vectorized simulation
        self.scene.clone_environments(copy_from_source=False)

        # 4. Filter collisions for CPU simulation
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])

        # 5. Register the robot with the scene
        self.scene.articulations["robot"] = self.robot

        # 6. Lighting
        light_cfg = sim_utils.DomeLightCfg(intensity=1000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Store actions before the physics substep loop begins."""
        self._actions = actions.clone()

    def _apply_action(self) -> None:
        """Apply stored actions as joint position targets. Called every physics substep."""
        # Split actions into arm jointss and gripper actions
        # Note: In EE mode, arm_actions are actually the 6D EE pose [X, Y, Z, Roll, Pitch, Yaw]
        if self.action_mode == "ee":
            # EE pose targets are ALWAYS 6D (XYZ + RPY) regardless of the robot
            ee_actions = self._actions[:, :6]
            gripper_actions = self._actions[:, 6:]
            
            # 1. Set the target EE pose
            ee_pos_target = ee_actions[:, :3]
            import isaaclab.utils.math as math_utils
            ee_quat_target = math_utils.quat_from_euler_xyz(ee_actions[:, 3], ee_actions[:, 4], ee_actions[:, 5])
            ee_pose_command = torch.cat([ee_pos_target, ee_quat_target], dim=1)
            self.ik_controller.set_command(ee_pose_command)
            
            # 2. Get current state to compute IK delta
            ee_pos_curr = self.robot.data.body_pos_w[:, self._ee_body_idx[0], :]
            ee_quat_curr = self.robot.data.body_quat_w[:, self._ee_body_idx[0], :]
            jacobian = self.robot.root_physx_view.get_jacobians()[:, self._jacobi_body_idx, :, self._arm_joint_idx]
            joint_pos_curr = self.robot.data.joint_pos[:, self._arm_joint_idx]
            
            # 3. Compute joint targets
            arm_joint_targets = self.ik_controller.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos_curr)
            
            # Apply IK joint targets
            self.robot.set_joint_position_target(arm_joint_targets, joint_ids=self._arm_joint_idx)
        else:
            arm_actions = self._actions[:, :self.cfg.num_arm_joints]
            gripper_actions = self._actions[:, self.cfg.num_arm_joints:]

            self.robot.set_joint_position_target(arm_actions, joint_ids=self._arm_joint_idx)
            
        self.robot.set_joint_position_target(gripper_actions, joint_ids=self._gripper_joint_idx)


        # Update state of rigid objects from physics engine
        sim_dt = self.sim.get_physics_dt()
        self.table.update(dt=sim_dt)
        self.peg.update(dt=sim_dt)
        self.disc.update(dt=sim_dt)

        # Update cameras each step
        if self._has_cameras:
            self.top_camera.update(dt=sim_dt)
            self.front_camera.update(dt=sim_dt)
            self.wrist_camera.update(dt=sim_dt)

    def _get_observations(self) -> dict:
        
        # --- Proprioception ---
        joint_pos = self.robot.data.joint_pos[:, self._arm_joint_idx]
        joint_vel = self.robot.data.joint_vel[:, self._arm_joint_idx]
        ee_pos = self.robot.data.body_pos_w[:, self._ee_body_idx[0], :3]
        ee_quat = self.robot.data.body_quat_w[:, self._ee_body_idx[0], :]   
        gripper_pos = self.robot.data.joint_pos[:, self._gripper_joint_idx[0]].unsqueeze(-1)
         # --- Object Poses ---
        peg_pos = self.peg.data.root_pos_w
        disc_pos = self.disc.data.root_pos_w
        disc_quat = self.disc.data.root_quat_w

        policy_obs = {
            "arm_joint_pos": joint_pos,
            "arm_joint_vel": joint_vel,
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "peg_pos": peg_pos,
            "disc_pos": disc_pos,
            "disc_quat": disc_quat,
            "gripper_pos": gripper_pos
        }


        # --- Camera observations (when available) ---
        if self._has_cameras:
            policy_obs["top_rgb"] = self.top_camera.data.output["rgb"]
            policy_obs["front_rgb"] = self.front_camera.data.output["rgb"]
            policy_obs["wrist_rgb"] = self.wrist_camera.data.output["rgb"]
            policy_obs["top_depth"] = self.top_camera.data.output["distance_to_image_plane"]
            policy_obs["front_depth"] = self.front_camera.data.output["distance_to_image_plane"]
            policy_obs["wrist_depth"] = self.wrist_camera.data.output["distance_to_image_plane"]
        return {"policy": policy_obs}


    def _get_rewards(self) -> torch.Tensor:
        """Staged reward: reach disc -> place disc on peg."""
        ee_pos_w = self.robot.data.body_pos_w[:, self._ee_body_idx[0], :]
        disc_pos_w = self.disc.data.root_pos_w
        peg_pos_w = self.peg.data.root_pos_w
        
        # 1. Distance from EE to Disc
        ee_to_disc_dist = torch.norm(ee_pos_w - disc_pos_w, dim=-1)
        
        # 2. Distance from Disc to top of Peg
        # (Peg is 0.2m tall, center is at z=0.85, so top is z=0.95)
        peg_top_target = peg_pos_w.clone()
        peg_top_target[:, 2] += 0.10
        disc_to_peg_dist = torch.norm(disc_pos_w - peg_top_target, dim=-1)
        
        # Negative sum of both distances gives staged progression
        reward = -(ee_to_disc_dist + disc_to_peg_dist)
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Check termination (success) and truncation (timeout)."""
        disc_pos_w = self.disc.data.root_pos_w
        peg_pos_w = self.peg.data.root_pos_w
        
        # Disc is at the top of the peg
        peg_top_target = peg_pos_w.clone()
        peg_top_target[:, 2] += 0.10
        distance = torch.norm(disc_pos_w - peg_top_target, dim=-1)

        # We disable auto-termination on success so the dataset captures the full drop
        terminated = torch.zeros_like(distance, dtype=torch.bool)
        # Truncated: episode timed out
        truncated = self.episode_length_buf >= self.max_episode_length - 1

        return terminated, truncated


    def _reset_idx(self, env_ids: Sequence[int] | None):
        """Reset specified environments to initial state."""
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        # Reset robot joints to default positions
        joint_pos = self.robot.data.default_joint_pos[env_ids, :]
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        # Reset robot root pose (on top of table)
        default_root_state = self.robot.data.default_root_state[env_ids]
        default_root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)

        
        # Reset table
        table_state = self.table.data.default_root_state[env_ids]
        table_state[:, :3] += self.scene.env_origins[env_ids]
        self.table.write_root_state_to_sim(table_state, env_ids)

        # === Peg & Disc ===

        # Reset Peg (Fixed)
        peg_state = self.peg.data.default_root_state[env_ids].clone()
        peg_state[:, :3] += self.scene.env_origins[env_ids]
        self.peg.write_root_state_to_sim(peg_state, env_ids)

        # Reset Disc (Randomized on the table)
        disc_state = self.disc.data.default_root_state[env_ids].clone()
        disc_state[:, :3] += self.scene.env_origins[env_ids]
        
        # Randomize X and Y position
        disc_state[:, 0] += torch.rand(len(env_ids), device=self.device) * 0.2 - 0.1
        disc_state[:, 1] += torch.rand(len(env_ids), device=self.device) * 0.4 - 0.2
        self.disc.write_root_state_to_sim(disc_state, env_ids)

