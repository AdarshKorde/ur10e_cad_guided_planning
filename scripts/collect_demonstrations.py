"""Script to collect expert demonstrations for Flow Matching."""

import argparse
import time
from pathlib import Path
import h5py
import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Collect expert demonstrations.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="My-Peg-In-Hole-v0", help="Name of the task.")
parser.add_argument("--num_episodes", type=int, default=50, help="Number of episodes to collect.")
parser.add_argument("--output_file", type=str, default="dataset.hdf5", help="Output file path.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import math

import isaaclab_tasks # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import my_lab_env.tasks.direct.peg_in_hole      # noqa: F401


class ExpertStateMachine:
    """Expert that picks up disc, aligns above peg, and drops it.
    
    Physical reference (from joint_info.txt):
      - finger_joint range: [0.0, 0.7854]  (0 = open, 0.78 = closed)
      - EE frame = robotiq_base_link (top of gripper)
      - Fingertips are ~0.16m below robotiq_base_link when pointing down
    """
    
    # Robotiq 2F-140 finger_joint limits (from USD)
    GRIPPER_OPEN = 0.0      # fully open
    GRIPPER_CLOSED = 0.3   # near max (0.7854) for tight grip
    
    # Distance from robotiq_base_link (TCP) to fingertips when pointing down
    TCP_TO_FINGERTIP = 0.13
    
    def __init__(self, device):
        self.state = "SETTLE"
        self.settle_timer = 5
        self.device = device
        self.step_count = 0
        self.grasp_noise_std = 0.01   # 1cm std dev for Gaussian grasping offset
        self.insert_noise_std = 0.015 # 1.5cm std dev for Gaussian insertion offset
        self.fixed_disc_pos = None
        self.grasp_noise = None
        self.insert_noise = None
        
    def reset(self):
        self.state = "SETTLE"
        self.settle_timer = 10
        self.step_count = 0
        self.fixed_disc_pos = None
        self.grasp_noise = None
        self.insert_noise = None
        
    def get_action(self, obs):
        self.step_count += 1
        
        ee_pos = obs["ee_pos"][0]
        disc_pos = obs["disc_pos"][0]
        peg_pos = obs["peg_pos"][0]
        
        target_pos = ee_pos.clone()
        gripper_action = self.GRIPPER_OPEN
        
        if self.state == "SETTLE":
            # Hold current position to let physics settle
            target_pos = ee_pos.clone()
            self.settle_timer -= 1
            if self.settle_timer <= 0:
                self.state = "REACH"
                # Lock the disc position so we never chase it if we bump it!
                self.fixed_disc_pos = disc_pos.clone()
                # Sample Gaussian noise for grasp offset once
                self.grasp_noise = torch.randn(3, device=self.device) * self.grasp_noise_std
                # Scale Z noise down by half (0.5cm std dev) to avoid smashing the table or missing the ring
                self.grasp_noise[2] *= 0.5
                
        elif self.state == "REACH":
            # Move to disc XY, with fingertips ~5cm above disc
            target_pos = self.fixed_disc_pos.clone() + self.grasp_noise
            target_pos[2] += self.TCP_TO_FINGERTIP + 0.1
            if torch.norm(ee_pos - target_pos) < 0.02:
                self.state = "LOWER"
                
        elif self.state == "LOWER":
            # Lower so fingertips are at disc level
            target_pos = self.fixed_disc_pos.clone() + self.grasp_noise
            target_pos[2] += self.TCP_TO_FINGERTIP + 0.08 # Grab near the top of the ring
            if torch.norm(ee_pos - target_pos) < 0.02:
                self.state = "GRASP"
                self.grasp_timer = 20
                
        elif self.state == "GRASP":
            # Hold position and close gripper
            target_pos = self.fixed_disc_pos.clone() + self.grasp_noise
            target_pos[2] += self.TCP_TO_FINGERTIP + 0.07
            gripper_action = self.GRIPPER_CLOSED
            self.grasp_timer -= 1
            if self.grasp_timer <= 0:
                self.state = "LIFT"
                
        elif self.state == "LIFT":
            gripper_action = self.GRIPPER_CLOSED
            # Lift high above the table, keeping XY perfectly fixed
            target_pos = self.fixed_disc_pos.clone() + self.grasp_noise
            target_pos[2] = peg_pos[2] + 0.10 + self.TCP_TO_FINGERTIP + 0.35  # well above peg top
            if ee_pos[2] > peg_pos[2] + 0.45:
                self.state = "ALIGN_HIGH"
                # Sample Gaussian noise for insertion offset once
                self.insert_noise = torch.randn(3, device=self.device) * self.insert_noise_std
                self.insert_noise[2] = 0.0
                
        elif self.state == "ALIGN_HIGH":
            gripper_action = self.GRIPPER_CLOSED
            # Move strictly in XY to be directly over the peg, maintaining the high Z
            target_pos = peg_pos.clone() + self.insert_noise
            target_pos[2] = peg_pos[2] + 0.10 + self.TCP_TO_FINGERTIP + 0.35
            
            xy_dist = torch.norm(ee_pos[:2] - target_pos[:2])
            if xy_dist < 0.03:
                self.state = "ALIGN_LOWER"
                
        elif self.state == "ALIGN_LOWER":
            gripper_action = self.GRIPPER_CLOSED
            # Now come straight down to the peg top
            peg_top_z = peg_pos[2] + 0.18
            target_pos = peg_pos.clone() # Move to the true center, no noise!
            target_pos[2] = peg_top_z + self.TCP_TO_FINGERTIP-0.006   # fingertips 5cm above peg top
            
            # Check if we have lowered far enough
            z_dist = abs(ee_pos[2] - target_pos[2]).item()
            if z_dist < 0.02:
                self.state = "RELEASE"
                self.release_timer = 20  # Wait 20 steps to let ring drop
                
        elif self.state == "RELEASE":
            gripper_action = self.GRIPPER_OPEN
            target_pos = ee_pos.clone()  # stay put while dropping
            self.release_timer -= 1
            if self.release_timer <= 0:
                self.state = "DONE"
                
        elif self.state == "DONE":
            gripper_action = self.GRIPPER_OPEN
            target_pos = ee_pos.clone()

        # Limit movement speed to avoid abrupt jumps
        max_step = 0.025 # 15mm per step (at 20Hz this is 30cm/sec)
        pos_diff = target_pos - ee_pos
        dist = torch.norm(pos_diff)
        if dist > max_step:
            target_pos = ee_pos + (pos_diff / dist) * max_step

        # Action: [X, Y, Z, Roll, Pitch, Yaw, Gripper]
        action = torch.zeros((1, 7), device=self.device)
        action[0, :3] = target_pos
        # Pitch = pi points the UR10e EE straight down
        action[0, 3:6] = torch.tensor([0.0, math.pi, 0.0], device=self.device) 
        action[0, 6] = gripper_action
        
        return action

def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    
    # Enable End-Effector Inverse Kinematics mode for data collection!
    env_cfg.action_mode = "ee"
    env = gym.make(args_cli.task, cfg=env_cfg)
    
    expert = ExpertStateMachine(device=device)
    
    Path(args_cli.output_file).parent.mkdir(parents=True, exist_ok=True)
    f = h5py.File(args_cli.output_file, "w")
    data_group = f.create_group("data")
    
    successful_episodes = 0
    total_attempts = 0
    
    while successful_episodes < args_cli.num_episodes:
        obs, _ = env.reset()
        expert.reset()
        
        ep_obs = {k: [] for k in obs["policy"].keys()}
        ep_actions = []
        
        done = False
        total_attempts += 1
        print(f"Collecting episode {successful_episodes+1}/{args_cli.num_episodes} (Attempt {total_attempts})...")
        
        while not done and expert.step_count < 200:
            for k, v in obs["policy"].items():
                ep_obs[k].append(v.cpu().numpy()[0])
            
            action = expert.get_action(obs["policy"])
            ep_actions.append(action.cpu().numpy()[0])
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            done = terminated.item() or truncated.item() or expert.state == "DONE"
        
        # We must use the last recorded observation, because if the env auto-reset, obs will be the new initial state.
        if expert.state == "DONE":
            # VALIDATION CHECK: Did the ring actually end up on the peg?
            final_disc_pos = ep_obs["disc_pos"][-1]
            final_peg_pos = ep_obs["peg_pos"][-1]
            
            # Check XY distance between disc and peg (should be very small if it's on the peg)
            xy_dist = np.linalg.norm(final_disc_pos[:2] - final_peg_pos[:2])
            
            if xy_dist < 0.05: # 5cm tolerance
                ep_group = data_group.create_group(f"demo_{successful_episodes}")
                obs_group = ep_group.create_group("obs")
                
                # Save to HDF5
                for k, v in ep_obs.items():
                    data_arr = np.array(v)
                    
                    if k.endswith("_rgb"):
                        # Cast images to uint8 and apply chunking per frame (1, H, W, C)
                        # This optimizes I/O throughput during DataLoader fetching by allowing
                        # the HDF5 C-backend to decompress individual frames directly into memory.
                        
                        chunk_shape = (1,) + data_arr.shape[1:]
                        
                        obs_group.create_dataset(
                            k, 
                            data=data_arr.astype(np.uint8), 
                            compression="gzip", 
                            chunks=chunk_shape
                        )
                    elif k.endswith("_depth"):
                        # Store depth arrays as float16 to reduce disk footprint
                        obs_group.create_dataset(k, data=data_arr.astype(np.float16), compression="gzip")
                    else:
                        # Standard continuous state vectors
                        obs_group.create_dataset(k, data=data_arr, compression="gzip")
                ep_group.create_dataset("actions", data=np.array(ep_actions))
                
                print(f"  -> SUCCESS! Saved {len(ep_actions)} steps. (XY error: {xy_dist:.3f}m)")
                successful_episodes += 1
            else:
                print(f"  -> FAILED VALIDATION: Ring missed peg (XY error: {xy_dist:.3f}m).")
                print(f"     Debug: Disc POS = {final_disc_pos}")
                print(f"     Debug: Peg  POS = {final_peg_pos}")
                print(f"     Debug flags: Term={terminated.item()}, Trunc={truncated.item()}")
                print("     Retrying...")
        else:
            print("  -> FAILED. Retrying...")
        
    f.close()
    env.close()
    print(f"\nDataset saved to {args_cli.output_file}")

if __name__ == "__main__":
    main()
    simulation_app.close()
