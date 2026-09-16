"""Script to run the environment with a random action agent."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# --- Argparse + AppLauncher MUST come before all other imports ---
parser = argparse.ArgumentParser(description="Random agent for custom Isaac Lab environments.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="My-Peg-In-Hole-v0", help="Name of the task.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- NOW it's safe to import everything else ---

import gymnasium as gym
import torch

import isaaclab_tasks # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import my_lab_env.tasks.direct.peg_in_hole      # noqa: F401  -- triggers gym.register()


def main():
    """Random actions agent with Isaac Lab environment."""
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
    )
    env = gym.make(args_cli.task, cfg=env_cfg)

    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")

    obs, _ = env.reset()

    printed_camera_info = False
    while simulation_app.is_running():
        with torch.inference_mode():
            actions = 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1

            #actions = 2 * torch.zeros(env.action_space.shape, device=env.unwrapped.device) 
            obs, _, _, _, _ = env.step(actions)

            if not printed_camera_info and args_cli.enable_cameras:
                for key in obs:
                    if key != "policy":
                        print(f"[Camera] {key}: {obs[key].shape}")
                printed_camera_info = True

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
