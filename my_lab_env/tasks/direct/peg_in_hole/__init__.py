"""Peg-in-hole task environment registration."""

import gymnasium as gym

gym.register(
    id="My-Peg-In-Hole-v0",
    entry_point=f"{__name__}.peg_env:PegInHoleEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.peg_env_cfg:PegInHoleEnvCfg",
    },
)
