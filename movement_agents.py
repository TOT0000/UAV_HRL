"""Movement-agent factory shared by training, evaluation, and smoke runs."""

import os

import numpy as np

from centralized_ddpg import CentralizedDDPG, RandomMovementController
from centralized_movement import project_action_domain
from experiment_config import (
    FORMAL_EXPERIMENT_DEFAULTS,
    movement_agent_configuration,
)
from td3 import TD3


def sample_random_joint_action(action_dim, rng=None):
    """Sample the common continuous joint-action domain with the seeded RNG."""

    if rng is None:
        rng = np.random.default_rng(0)
    return project_action_domain(
        rng.uniform(-1.0, 1.0, size=int(action_dim)).astype(np.float32)
    )


def create_movement_agent(
    method_spec, state_dim, action_dim, config, rng_streams=None
):
    hyperparameters = FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]
    effective = movement_agent_configuration(method_spec, config)
    common = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "max_action": hyperparameters["max_action"],
        "gamma": hyperparameters["gamma"],
        "rng_streams": rng_streams,
        "master_seed": getattr(config, "random_seed", 0) or 0,
    }
    if method_spec.agent == "td3":
        td3 = hyperparameters["td3"]
        agent_class = TD3
        if os.environ.get("UAV_VERIFY_MARL") == "matd3":
            # VERIFICATION-ONLY conventional MARL baseline (centralized critic, team reward).
            from factored_td3 import MATD3
            agent_class = MATD3
        elif os.environ.get("UAV_VERIFY_MARL") == "matd3_local":
            # VERIFICATION-ONLY MATD3 baseline with individual rewards and per-UAV centralized critics.
            if os.environ.get("UAV_VERIFY_FACTORED") != "1":
                raise ValueError("UAV_VERIFY_MARL=matd3_local needs UAV_VERIFY_FACTORED=1 (per-UAV rewards)")
            from factored_td3 import LocalRewardMATD3
            agent_class = LocalRewardMATD3
        elif os.environ.get("UAV_VERIFY_MARL") in ("central_td3", "mappo"):
            # VERIFICATION-ONLY architecture baselines on the final version (see verify_baselines.py).
            if os.environ.get("UAV_VERIFY_FACTORED") != "1":
                raise ValueError("UAV_VERIFY_MARL=%s needs UAV_VERIFY_FACTORED=1" % os.environ["UAV_VERIFY_MARL"])
            from verify_baselines import CentralTD3, MAPPO
            agent_class = CentralTD3 if os.environ["UAV_VERIFY_MARL"] == "central_td3" else MAPPO
        elif os.environ.get("UAV_VERIFY_MARL") == "itd3_team":
            # VERIFICATION-ONLY ablation: per-UAV critic trained on the team reward.
            from factored_td3 import IndependentTeamTD3
            agent_class = IndependentTeamTD3
        elif os.environ.get("UAV_VERIFY_FACTORED") == "1":
            # VERIFICATION-ONLY factored-critic prototype.
            from factored_td3 import FactoredTD3
            agent_class = FactoredTD3
        return agent_class(
            **common,
            policy_delay=effective["policy_delay"],
            policy_noise=effective["target_policy_noise"],
            noise_clip=effective["target_noise_clip"],
            tau=hyperparameters["tau"],
            actor_lr=hyperparameters["actor_learning_rate"],
            critic_lr=hyperparameters["critic_learning_rate"],
            critic_action_encoding=effective["movement_critic_action_encoding"],
            movement_control_variant=getattr(config, "movement_control_variant", "legacy"),
            movement_antisat_logit_limit=getattr(config, "movement_antisat_logit_limit", 3.0),
            movement_antisat_beta=getattr(config, "movement_antisat_beta", 0.001),
            movement_command_seconds=1.0,
        )
    if method_spec.agent == "ddpg":
        return CentralizedDDPG(
            **common,
            tau=hyperparameters["tau"],
            actor_lr=hyperparameters["actor_learning_rate"],
            critic_lr=hyperparameters["critic_learning_rate"],
        )
    if method_spec.agent == "random":
        return RandomMovementController(gamma=hyperparameters["gamma"])
    raise ValueError(f"unsupported movement agent: {method_spec.agent}")
