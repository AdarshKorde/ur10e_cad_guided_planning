"""Script to evaluate a trained policy in the custom Isaac Lab environment."""

import argparse
import time
import numpy as np

from isaaclab.app import AppLauncher

# --- Argparse + AppLauncher MUST come before all other imports ---
parser = argparse.ArgumentParser(description="Evaluate policies in Isaac Lab environments.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="My-Peg-In-Hole-v0", help="Name of the task.")
parser.add_argument("--policy_type", type=str, default="random", choices=["random", "diffusion","umi", "flow_matching"], help="Type of policy to deploy.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to the model checkpoint.")
parser.add_argument("--num_episodes", type=int, default=3, help="Number of episodes to evaluate.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- NOW it's safe to import everything else ---
import gymnasium as gym
import torch

import isaaclab_tasks # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import my_lab_env.tasks.direct.peg_in_hole      # noqa: F401
from my_lab_env.policies import RandomPolicyWrapper, DiffusionPolicyWrapper, UMIPolicyWrapper, FlowMatchingPolicyWrapper


def load_policy(policy_type: str, checkpoint: str | None, device: str):
    """Load the specified policy wrapper."""
    if policy_type == "random":
        print("[INFO] Loading RandomPolicyWrapper (Smoke Test)")
        # 7-DOF action space: 6 arm + 1 gripper
        return RandomPolicyWrapper(action_dim=7, device=device)
    elif policy_type == "diffusion":
        return DiffusionPolicyWrapper(checkpoint_path=checkpoint, action_dim=7, device=device)
    elif policy_type == "umi":
        return UMIPolicyWrapper(checkpoint_path=checkpoint, action_dim=7, device=device)
    elif policy_type == "flow_matching":
        return FlowMatchingPolicyWrapper(checkpoint_path=checkpoint, action_dim=4, num_inference_steps=50, device=device)
    
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")





def run_episode(env, policy_wrapper, episode_idx: int) -> tuple[float, int, bool]:
    """Run a single episode with the given policy."""
    policy_wrapper.reset()
    obs, _ = env.reset()
    
    episode_reward = 0.0
    episode_length = 0
    success = False
    
    print(f"\n{'='*60}")
    print(f"Episode {episode_idx + 1}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    while simulation_app.is_running():
        # Predict action using the raw observation dictionary
        with torch.inference_mode():
            action = policy_wrapper.predict(obs["policy"])
        
        # Apply action
        obs, reward, terminated, truncated, info = env.step(action)
        
        episode_reward += reward.item() if hasattr(reward, 'item') else reward
        episode_length += 1
        
        # Continuously check for success to avoid the auto-reset overriding the final observation
        if not success:
            disc_pos = obs["policy"]["disc_pos"][0, :2]
            peg_pos = obs["policy"]["peg_pos"][0, :2]
            xy_dist = torch.norm(disc_pos - peg_pos).item()
            if xy_dist < 0.05:
                success = True
        
        done = terminated.item() or truncated.item()
        if done:
            break
            
    elapsed = time.time() - start_time
    
    print(f"\n{'-'*60}")
    print(f"Episode {episode_idx + 1} Summary:")
    print(f"  - Duration: {elapsed:.1f}s")
    print(f"  - Steps: {episode_length}")
    print(f"  - Total Reward: {episode_reward:.2f}")
    print(f"  - Success: {success}")
    print(f"  - FPS: {episode_length/elapsed:.1f}")
    print(f"{'-'*60}")
    
    return episode_reward, episode_length, success


def main():
    print("\n" + "="*60)
    print("POLICY DEPLOYMENT HARNESS")
    print("="*60)
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    # 1. Load Policy
    policy_wrapper = load_policy(args_cli.policy_type, args_cli.checkpoint, device=device)
    
    # 2. Setup Env
    env_cfg = parse_env_cfg(args_cli.task, device=device, num_envs=args_cli.num_envs)
    
    # --- INJECT ACTION SPACE SWITCH ---
    print(f"[INFO] Injecting policy action space type: {policy_wrapper.action_space_type}")
    env_cfg.action_mode = policy_wrapper.action_space_type

    # Adapt decimation if policy requires specific frequency
    if policy_wrapper.required_control_frequency is not None:
        required_decimation = int(1.0 / (env_cfg.sim.dt * policy_wrapper.required_control_frequency))
        print(f"[INFO] Adapting decimation from {env_cfg.decimation} to {required_decimation} "
              f"to match policy frequency of {policy_wrapper.required_control_frequency}Hz")
        env_cfg.decimation = required_decimation
        
    env = gym.make(args_cli.task, cfg=env_cfg)
    print(f"[INFO] Environment initialized with {args_cli.num_envs} instance(s)")
    
    # 3. Evaluation Loop
    episode_rewards, episode_lengths, successes = [], [], []
    
    try:
        for i in range(args_cli.num_episodes):
            reward, length, success = run_episode(env, policy_wrapper, i)
            episode_rewards.append(reward)
            episode_lengths.append(length)
            successes.append(success)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")

    # 4. Final Stats
    if episode_rewards:
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"Episodes completed: {len(episode_rewards)}")
        print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Average length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
        print(f"Success rate: {np.mean(successes)*100:.1f}%")
        print("="*60)
        
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
