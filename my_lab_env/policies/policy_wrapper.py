"""Abstract policy interface and concrete wrappers.

Design rationale:
  Every policy — random, ACT, diffusion, replay — must satisfy
  the same contract: given joint positions and camera images,
  produce an action tensor. This lets deploy_policy.py treat
  all policies identically (Strategy Pattern).
"""

from __future__ import annotations

import abc
import sys
import torch
from pathlib import Path
from collections import deque
import torch.nn.functional as F

umi_path = Path("/workspace/my_isaac_project/universal_manipulation_interface")
if str(umi_path) not in sys.path:
    sys.path.insert(0, str(umi_path))
class PolicyWrapper(abc.ABC):
    """Abstract base for all policy wrappers.
    
    Why ABC? We want to enforce that every policy implements
    predict() and camera_names. Without this contract, each
    agent script would need policy-specific branching logic,
    violating the Open/Closed Principle.
    """

    @abc.abstractmethod
    def predict(self, obs_dict: dict) -> torch.Tensor:
        """Predict action given current state.
        
        Args:
            obs_dict: Dictionary of observations from the environment.
        
        Returns:
            Action tensor, shape (num_envs, action_dim).
        """
        ...

    @property
    @abc.abstractmethod
    def camera_names(self) -> list[str]:
        """Camera observation keys this policy expects from the env."""
        ...

    @property
    @abc.abstractmethod
    def action_space_type(self) -> str:
        """The type of action space: 'joint' or 'ee'."""
        pass

    @property
    def required_control_frequency(self) -> float | None:
        """Hz the policy was trained at. None = use env default."""
        return None

    def reset(self) -> None:
        """Reset any internal state (e.g., temporal aggregation buffers)."""
        pass


class RandomPolicyWrapper(PolicyWrapper):
    """Policy wrapper that samples uniform random actions in [-1, 1].

    Serves as the baseline smoke-test policy for validating the full
    observation → predict → step pipeline without requiring a trained
    model checkpoint. Useful for verifying environment setup, observation
    shapes, action application, reward computation, and episode resets
    before plugging in a real learned policy.
    """


    def __init__(self, action_dim: int, device: str = "cuda") -> None:
        self._action_dim = action_dim
        self._device = device

    def predict(self, obs_dict: dict) -> torch.Tensor:
        num_envs = obs_dict["arm_joint_pos"].shape[0]
        #return 2 * torch.rand(num_envs, self._action_dim, device=self._device) - 1
        target_pose = torch.tensor([[0.0, -1.57, 2, 0.5, 1.57, 0.0, 0.0]], device=self._device)
        
        return target_pose.repeat(num_envs, 1)
    @property
    def camera_names(self) -> list[str]:
        return ["top_rgb", "front_rgb", "wrist_rgb"]
    
    @property
    def action_space_type(self) -> str:
        return "joint"


from collections import deque

class DiffusionPolicyWrapper(PolicyWrapper):
    """Wrapper for Diffusion Policy (e.g. 3D Diffusion Policy).
    
    Diffusion Policies typically require an observation history (obs_horizon)
    and predict a chunk of future actions (action_horizon). They execute a 
    subset of these actions before re-planning.
    """

    def __init__(self, checkpoint_path: str, action_dim: int = 7, 
                 obs_horizon: int = 2, action_horizon: int = 16, 
                 execution_steps: int = 8, device: str = "cuda") -> None:
        self._action_dim = action_dim
        self._obs_horizon = obs_horizon
        self._action_horizon = action_horizon
        self._execution_steps = execution_steps
        self._device = device
        
        print(f"[INFO] DiffusionPolicyWrapper initialized (SKELETON MODE)")
        print(f"       Target checkpoint: {checkpoint_path}")
        self.model = None  # TODO: Load real diffusion model here
        
        # Buffers for history and execution
        self._obs_history_qpos = deque(maxlen=self._obs_horizon)
        self._obs_history_images = deque(maxlen=self._obs_horizon)
        self._action_queue = deque()

    @property
    def required_control_frequency(self) -> float | None:
        return 10.0  # Diffusion Policy is often trained at 10 Hz

    @property
    def camera_names(self) -> list[str]:
        return ["top_rgb", "front_rgb", "wrist_rgb"]
    
    @property
    def action_space_type(self) -> str:
        return "ee"


    def reset(self) -> None:
        """Clear observation history and action queues on episode reset."""
        self._obs_history_qpos.clear()
        self._obs_history_images.clear()
        self._action_queue.clear()

    def predict(self, joint_pos: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """Buffer observations and predict chunks via diffusion."""
        num_envs = joint_pos.shape[0]
        
        # 1. Update observation history
        self._obs_history_qpos.append(joint_pos)
        self._obs_history_images.append(images)
        
        # Pad history if we just started the episode
        while len(self._obs_history_qpos) < self._obs_horizon:
            self._obs_history_qpos.append(joint_pos)
            self._obs_history_images.append(images)
            
        # 2. If we still have actions in the queue to execute, pop and return
        if len(self._action_queue) > 0:
            return self._action_queue.popleft()
            
        # 3. Otherwise, queue is empty! Time to re-plan (run diffusion)
        # Stack history into tensors: (num_envs, obs_horizon, ...)
        stacked_qpos = torch.stack(list(self._obs_history_qpos), dim=1)
        stacked_images = torch.stack(list(self._obs_history_images), dim=1)
        
        # --- SKELETON MODE: Generate fake action chunk ---
        # In a real model: action_chunk = self.model.conditional_sample(...)
        action_chunk = 2 * torch.rand(num_envs, self._action_horizon, self._action_dim, device=self._device) - 1
        
        # 4. Fill the execution queue with the next N steps
        # We only execute `self._execution_steps` before replanning
        for i in range(self._execution_steps):
            self._action_queue.append(action_chunk[:, i, :])
            
        # Return the first action immediately
        return self._action_queue.popleft()


class UMIPolicyWrapper(PolicyWrapper):
    """Wrapper for Stanford's Universal Manipulation Interface (UMI) policies."""
    def __init__(self, checkpoint_path: str | None, action_dim: int = 7, device: str = "cuda") -> None:
        self._device = device
        self._action_dim = action_dim
        self._action_queue = deque()
        self._obs_horizon = 2
        self._obs_history = deque(maxlen=self._obs_horizon)

        
        ckpt_file = Path(checkpoint_path) if checkpoint_path else None
        
        # If no checkpoint is provided, we run in Skeleton Mode to test the IK pipeline
        if not ckpt_file or not ckpt_file.exists():
            print(f"[WARNING] UMI checkpoint not found at '{checkpoint_path}'. Running in SKELETON mode.")
            self.model = None
            return
            
        print(f"[INFO] Loading UMI Policy from {ckpt_file}")
        import dill
        import hydra
        
        # Load the UMI workspace payload
        with ckpt_file.open('rb') as f:
            payload = torch.load(f, map_location='cpu', pickle_module=dill)
            
        cfg = payload['cfg']
        
        # Instantiate the UMI workspace and load weights
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        
        # Extract the neural network policy
        self.model = workspace.model
        if cfg.training.use_ema:
            self.model = workspace.ema_model
            
        self.model.to(self._device)
        self.model.eval()
        self.model.num_inference_steps = 32  # inference steps for the policy
    @property
    def action_space_type(self) -> str:
        return "ee"  # UMI always outputs EE TCP poses!
    @property
    def required_control_frequency(self) -> float | None:
        return 10.0  # UMI policies are trained at 10 Hz
    @property
    def camera_names(self) -> list[str]:
        return ["top_rgb", "front_rgb", "wrist_rgb"]
    def reset(self) -> None:
        self._action_queue.clear()
        if hasattr(self, '_obs_history'):
            self._obs_history.clear()
        if hasattr(self, 'model') and self.model is not None:
            self.model.reset()
        self._start_rot_inv_cache = None
    def predict(self, obs_dict: dict) -> torch.Tensor:
        num_envs = obs_dict["arm_joint_pos"].shape[0]
        
        if len(self._action_queue) > 0:
            return self._action_queue.popleft()
            
        if self.model is None:
            # SKELETON MODE: Generate a random 6D EE pose + 1D gripper
            action_chunk = 2 * torch.rand(num_envs, 16, self._action_dim, device=self._device) - 1
        else:
            # REAL MODE: Map Isaac observations to UMI format
            import isaaclab.utils.math as math_utils
            
            ee_pos = obs_dict["ee_pos"]  # (num_envs, 3)
            ee_quat_w = obs_dict["ee_quat"] # (num_envs, 4) in w,x,y,z
            
            
            # Convert quaternion to 3x3 rotation matrix, then extract first two rows for 6D representation
            rot_mat = math_utils.matrix_from_quat(ee_quat_w) # (num_envs, 3, 3)
            ee_rot_6d = rot_mat[..., :2, :].reshape(-1, 6) # (num_envs, 6)

            # --- Coordinate System Fix (Start Pose Caching) ---
            if not hasattr(self, '_start_rot_inv_cache') or self._start_rot_inv_cache is None or len(self._obs_history) == 0:
                # Cache the inverse (transpose) of the initial rotation matrix
                self._start_rot_inv_cache = rot_mat.transpose(-2, -1).clone()
                
            # Calculate wrt_start rotation for the observation dict
            rel_rot_mat = torch.matmul(self._start_rot_inv_cache, rot_mat)
            ee_rot_6d_wrt_start = rel_rot_mat[..., :2, :].reshape(-1, 6)
            
            gripper_width = obs_dict["gripper_pos"] # (num_envs, 1)
            
            # Process cameras (UMI expects shape: C, H, W and normalized float32)
            # Map 'camera0_rgb'. 
            camera0_rgb = obs_dict["wrist_rgb"].permute(0, 3, 1, 2)
            if camera0_rgb.dtype == torch.uint8:
                camera0_rgb = camera0_rgb.float() / 255.0
            

            # Resize to 224x224 to match the ViT model's expected input
            camera0_rgb = F.interpolate(camera0_rgb, size=(224, 224), mode='bilinear', align_corners=False)
            # Build the exact dictionary UMI wants
            step_obs = {
                "camera0_rgb": camera0_rgb,
                "robot0_eef_pos": ee_pos,
                "robot0_eef_rot_axis_angle": ee_rot_6d,
                "robot0_eef_rot_axis_angle_wrt_start": ee_rot_6d, 
                "robot0_gripper_width": gripper_width
            }
            
            # 1. Maintain Observation History
            self._obs_history.append(step_obs)
            # Pad history if we just started the episode
            while len(self._obs_history) < self._obs_horizon:
                self._obs_history.append(step_obs)
                
            # Stack history into tensors: (num_envs, obs_horizon, ...)
            stacked_obs = {}
            for key in step_obs.keys():
                stacked_obs[key] = torch.stack([obs[key] for obs in self._obs_history], dim=1)
            
            # The checkpoint config expects horizon=2 for proprioception, but horizon=1 for the camera
            stacked_obs["camera0_rgb"] = stacked_obs["camera0_rgb"][:, -1:]

            # --- MASSIVE FIX: MAKE PROPRIOCEPTION RELATIVE TO THE CURRENT FRAME ---
            # The network expects eef_pos and eef_rot to be relative to the LAST frame in the history!
            # So eef_pos[:, -1] will mathematically become exactly (0,0,0)!
            
            # 1. Get the absolute 4x4 matrix of the CURRENT frame (the last one in the horizon)
            curr_abs_rot = stacked_obs["robot0_eef_rot_axis_angle"][:, -1] # (num_envs, 6)
            curr_abs_pos = stacked_obs["robot0_eef_pos"][:, -1] # (num_envs, 3)
            
            # Convert 6D back to 3x3 for the current frame
            ca1, ca2 = curr_abs_rot[..., :3], curr_abs_rot[..., 3:]
            cb1 = F.normalize(ca1, dim=-1)
            cb2 = ca2 - (cb1 * ca2).sum(-1, keepdim=True) * cb1
            cb2 = F.normalize(cb2, dim=-1)
            cb3 = torch.cross(cb1, cb2, dim=-1)
            curr_rot_mat = torch.stack((cb1, cb2, cb3), dim=-2)
            
            # Construct 4x4 Inverse Matrix for the current frame
            # Inverse of a homogeneous matrix uses R^T and -R^T * p
            curr_inv_mat = torch.eye(4, device=self._device).unsqueeze(0).repeat(num_envs, 1, 1)
            curr_inv_mat[:, :3, :3] = curr_rot_mat.transpose(-2, -1)
            curr_inv_mat[:, :3, 3] = -torch.matmul(curr_rot_mat.transpose(-2, -1), curr_abs_pos.unsqueeze(-1)).squeeze(-1)
            curr_inv_mat = curr_inv_mat.unsqueeze(1) # (num_envs, 1, 4, 4)
            
            # 2. Transform the entire observation horizon!
            obs_horizon = stacked_obs["robot0_eef_pos"].shape[1]
            hist_pos = stacked_obs["robot0_eef_pos"]
            hist_rot = stacked_obs["robot0_eef_rot_axis_angle"]
            
            # Convert history 6D to 3x3
            ha1, ha2 = hist_rot[..., :3], hist_rot[..., 3:]
            hb1 = F.normalize(ha1, dim=-1)
            hb2 = ha2 - (hb1 * ha2).sum(-1, keepdim=True) * hb1
            hb2 = F.normalize(hb2, dim=-1)
            hb3 = torch.cross(hb1, hb2, dim=-1)
            hist_rot_mat = torch.stack((hb1, hb2, hb3), dim=-2)
            
            # Construct history 4x4
            hist_mat = torch.eye(4, device=self._device).unsqueeze(0).unsqueeze(0).repeat(num_envs, obs_horizon, 1, 1)
            hist_mat[..., :3, :3] = hist_rot_mat
            hist_mat[..., :3, 3] = hist_pos
            
            # Relative History = Current_Inverse @ History
            rel_hist_mat = torch.matmul(curr_inv_mat, hist_mat)
            
            # Extract relative pos and rot, and put back into stacked_obs!
            stacked_obs["robot0_eef_pos"] = rel_hist_mat[..., :3, 3]
            rel_hist_rot = rel_hist_mat[..., :3, :3]
            stacked_obs["robot0_eef_rot_axis_angle"] = rel_hist_rot[..., :2, :].reshape(num_envs, obs_horizon, 6)

            # 2. Predict Action Chunk
            # Returns dict with 'action' key of shape (num_envs, action_horizon, 10)
            action_dict = self.model.predict_action(stacked_obs)
            raw_action_chunk = action_dict["action"]

            pos = raw_action_chunk[..., :3]
            rot_6d = raw_action_chunk[..., 3:9]
            gripper = raw_action_chunk[..., 9:]

            # --- NATIVE PYTORCH GRAM-SCHMIDT  ---
            a1, a2 = rot_6d[..., :3], rot_6d[..., 3:]
            b1 = F.normalize(a1, dim=-1)
            b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
            b2 = F.normalize(b2, dim=-1)
            b3 = torch.cross(b1, b2, dim=-1)
            rot_mat_pred = torch.stack((b1, b2, b3), dim=-2)  # (batch, horizon, 3, 3)

            # --- APPLY DELTA TRANSFORMATIONS TO CURRENT POSE ---
            # The network outputs Delta transformations relative to the CURRENT pose!
            #Convert the relative 3D pos and relative 3x3 rot into a 4x4 matrix,
            # then multiply by the CURRENT absolute 4x4 pose matrix.
            action_horizon = pos.shape[1]
            
            # Construct Relative Action 4x4 matrices (Raw from UMI)
            umi_action_mat = torch.eye(4, device=self._device).unsqueeze(0).unsqueeze(0).repeat(num_envs, action_horizon, 1, 1)
            umi_action_mat[..., :3, :3] = rot_mat_pred
            umi_action_mat[..., :3, 3] = pos
            
            # --- MIRROR LEFT/RIGHT & FORWARD/BACK ---
            # If the robot moves left instead of right (Flip X)
            # If it moves forward instead of back (Flip Z)
            T_mirror = torch.tensor([
                [-1.0, 0.0,  0.0, 0.0],  # Flip X
                [ 0.0, 1.0,  0.0, 0.0],
                [ 0.0, 0.0, -1.0, 0.0],  # Flip Z
                [ 0.0, 0.0,  0.0, 1.0]
            ], device=self._device)
            umi_action_mat = torch.matmul(T_mirror, torch.matmul(umi_action_mat, T_mirror))
            
            # --- MATHEMATICALLY PERFECT ALIGNMENT ---
            # We use the exact offset from camera_cfgs.py to map Camera Frame back to Wrist Frame!
            # Offset pos = (0.0, 0.08, 0.05), rot = (0, 0, 1, 0) in w,x,y,z
            import isaaclab.utils.math as math_utils
            cam_offset_pos = torch.tensor([[0.0, 0.08, 0.05]], device=self._device)
            cam_offset_quat = torch.tensor([[0.0, 0.0, 1.0, 0.0]], device=self._device) 
            
            # Convert to 4x4 Transform Matrix
            T_align = torch.eye(4, device=self._device).unsqueeze(0).repeat(num_envs, 1, 1)
            T_align[:, :3, :3] = math_utils.matrix_from_quat(cam_offset_quat)
            T_align[:, :3, 3] = cam_offset_pos
            
            # Expand to match the action horizon shape
            T_align = T_align.unsqueeze(1).repeat(1, action_horizon, 1, 1)
            T_align_inv = torch.inverse(T_align)
            
            # Apply Similarity Transform: Isaac_Action = T_offset * UMI_Action * T_offset_inverse
            rel_action_mat = torch.matmul(T_align, torch.matmul(umi_action_mat, T_align_inv))
            
            # Construct Current Absolute 4x4 matrix (from current observation!)
            current_pose_mat = torch.eye(4, device=self._device).unsqueeze(0).repeat(num_envs, 1, 1)
            current_pose_mat[:, :3, :3] = rot_mat 
            current_pose_mat[:, :3, 3] = ee_pos
            current_pose_mat = current_pose_mat.unsqueeze(1) # (num_envs, 1, 4, 4)
            
            # Absolute Target 4x4 = Current 4x4 @ Relative 4x4
            target_pose_mat = torch.matmul(current_pose_mat, rel_action_mat)
            
            # Extract Absolute Pos and Rot
            abs_pos = target_pose_mat[..., :3, 3]
            abs_rot_mat = target_pose_mat[..., :3, :3]
            # --- CONVERT MATRIX TO EULER XYZ USING SCIPY ---
            from scipy.spatial.transform import Rotation as R
            rot_mat_np = abs_rot_mat.detach().cpu().numpy()
            
            # Scipy expects a flat list of 3x3 matrices
            original_shape = rot_mat_np.shape
            rot_mat_np_flat = rot_mat_np.reshape(-1, 3, 3)
            
            # Convert to Euler angles
            euler_xyz_np = R.from_matrix(rot_mat_np_flat).as_euler('xyz', degrees=False)
            euler_xyz_np = euler_xyz_np.reshape(*original_shape[:-2], 3)
            
            # Send back to GPU
            euler_xyz = torch.tensor(euler_xyz_np, dtype=torch.float32, device=self._device)
            
            # Final 7D Action Chunk
            action_chunk = torch.cat([abs_pos, euler_xyz, gripper], dim=-1)

        # Execute the first 8 steps of the 16-step chunk
        for i in range(8):
            self._action_queue.append(action_chunk[:, i, :])
            
        return self._action_queue.popleft()

class FlowMatchingPolicyWrapper(PolicyWrapper):
    """Wrapper for the Custom Visual Flow Matching Policy."""
    
    def __init__(self, checkpoint_path: str, action_dim: int = 4, num_inference_steps: int = 10, device: str = "cuda") -> None:
        self._action_dim = action_dim
        self._device = device
        self._action_queue = deque()
        self._action_horizon = 16
        self._execution_steps = 8
        self.num_inference_steps = num_inference_steps
        
        import sys
        sys.path.append("/workspace/my_isaac_project/scripts")
        from train_flow_matching import FlowMatchingDiT, VisionEncoder
        import torchvision.transforms as T
        
        print(f"[INFO] Loading Visual DiT Checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Load Vision Encoder
        self.vision_encoder = VisionEncoder(pretrained=False).to(device)
        self.vision_encoder.load_state_dict(checkpoint['vision_state_dict'])
        self.vision_encoder.eval()
        
        # Load DiT
        self.model = FlowMatchingDiT(state_dim=1558, action_dim=action_dim, action_horizon=self._action_horizon).to(device)
        self.model.load_state_dict(checkpoint['dit_state_dict'])
        self.model.eval()
        
        # Load Normalization Stats
        self.proprio_mean = checkpoint['proprio_mean'].to(device)
        self.proprio_std = checkpoint['proprio_std'].to(device)
        self.action_mean = checkpoint['action_mean'].to(device)
        self.action_std = checkpoint['action_std'].to(device)
        
        # ImageNet normalization matching the ResNet training pipeline
        self.img_transform = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    @property
    def action_space_type(self) -> str:
        return "ee" 
        
    @property
    def camera_names(self) -> list[str]:
        return ["top_rgb", "front_rgb", "wrist_rgb"]
        
    def reset(self) -> None:
        self._action_queue.clear()

    def predict(self, obs_dict: dict) -> torch.Tensor:
        num_envs = obs_dict["arm_joint_pos"].shape[0]
        
        if len(self._action_queue) > 0:
            return self._action_queue.popleft()
            
        from train_flow_matching import quat_to_6d
        
        # 1. Process Proprioception (22 Dimensions)
        proprio = torch.cat([
            obs_dict['arm_joint_pos'], obs_dict['arm_joint_vel'], obs_dict['ee_pos'], 
            quat_to_6d(obs_dict['ee_quat']), obs_dict['gripper_pos']
        ], dim=-1)
        proprio_norm = (proprio - self.proprio_mean) / self.proprio_std
        
        # 2. Process Cameras
        def process_cam(cam_tensor):
            # Input shape: (B, 240, 320, 3) uint8
            x = cam_tensor.permute(0, 3, 1, 2).float() / 255.0
            return self.img_transform(x)
            
        with torch.inference_mode():
            feat_top = self.vision_encoder(process_cam(obs_dict["top_rgb"]))
            feat_front = self.vision_encoder(process_cam(obs_dict["front_rgb"]))
            feat_wrist = self.vision_encoder(process_cam(obs_dict["wrist_rgb"]))
            
        # 3. Construct the 1558-dimensional conditioning vector
        state = torch.cat([feat_top, feat_front, feat_wrist, proprio_norm], dim=-1)
        
        # --- Euler ODE Solver ---
        dt = 1.0 / self.num_inference_steps
        # Use RANDN to sample from the prior for true multimodal generation
        temperature = 0.5
        x_t = torch.randn(num_envs, self._action_horizon, self._action_dim, device=self._device) * temperature
        
        for i in range(self.num_inference_steps):
            t_tensor = torch.full((num_envs,), i / self.num_inference_steps, device=self._device)
            with torch.inference_mode():
                x_t = x_t + self.model(x_t, t_tensor, state) * dt
                
        action_chunk_4d = (x_t * self.action_std) + self.action_mean
        
        abs_pos = action_chunk_4d[0, :, :3]
        gripper = action_chunk_4d[0, :, 3:]
        
        # Inject the constant orientation!
        import math
        euler_xyz = torch.tensor([[0.0, math.pi, 0.0]], dtype=torch.float32, device=self._device)
        euler_xyz = euler_xyz.repeat(self._action_horizon, 1) # (H, 3)
        
        # Reconstruct 7D absolute action chunk for Isaac Lab
        action_chunk_7d = torch.cat([abs_pos, euler_xyz, gripper], dim=-1).unsqueeze(0) # (1, H, 7)
        
        for i in range(self._execution_steps):
            self._action_queue.append(action_chunk_7d[:, i, :])
            
        return self._action_queue.popleft()
