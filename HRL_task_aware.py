import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from routing_modes import (
    DEFAULT_ROUTING_MODE, RANGE_PROGRESS_ROUTING_MODE, normalize_routing_mode,
    resolve_routing_guard, routing_mode_metadata,
)

from Channel_model import (
    S2U_TX_POWER_DBM,
    U2U_U2G_TX_POWER_DBM,
    validate_bandwidth_hz,
    validate_transmit_power_dbm,
)

from visual_sensing import VISUAL_SENSING_CONTRACT_VERSION, visual_sensing_metadata, vs_geometry
from dinkelbach_blocks import (
    DINKELBACH_DENOMINATOR_UNIT,
    DINKELBACH_INITIAL_LAMBDA,
    DINKELBACH_NUMERATOR_UNIT,
    DINKELBACH_UPDATE_INTERVAL_EPISODES,
    DINKELBACH_UPDATE_RULE,
    DinkelbachBlockState,
    dinkelbach_config_metadata,
    validate_dinkelbach_config,
)
from delay_diagnostics import DelayDiagnosticEpisodeCollector
from Packet_scheduler_v1 import (
    EPISODE_INJECTION_CUTOFF_SECONDS,
    PACKET_ENGINE_CHECKPOINT_SCHEMA_VERSION,
    PACKET_DEADLINE_POLICY_CONTINUE,
    PacketEngine,
    TASK_DEADLINE_SECONDS,
)
from Simulator import Simulator
from object import DEFAULT_SR_SPEED_MPS, validate_sr_speed_mps
from sr_speed_diagnostics import (
    build_sr_episode_diagnostics,
    empty_dual_task_accumulator,
    observe_dual_task_service,
    summarize_dual_task_accumulator,
)
from centralized_movement import (
    HOVER_ACTION,
    JOINT_ACTION_DIM,
    MOVEMENT_STATE_DIM,
    apply_joint_movement_proposals,
    build_velocity_substep_proposals,
    decode_joint_velocity_commands,
    executed_joint_action_from_displacement,
    get_global_movement_state,
    movement_mask_from_state,
    movement_constraint_penalties,
    movement_state_feature_schema,
    policy_command_replay_action,
    project_joint_action,
)
from com_capacity_calibration import load_com_capacity_reference
from exploration_schedules import movement_behavior_noise
from evaluation_metrics import safe_energy_efficiency
from evaluation_aggregation import (
    COMPLETE_EE_DEFINITION,
)
from experiment_config import (
    COM_SESSION_LIFECYCLE_VERSION,
    COM_PACKET_SIZE_BITS,
    COM_OFFERED_RATE_BPS,
    DEFAULT_TRAINING_SEED,
    DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    ENVIRONMENT_HEIGHT_M,
    ENVIRONMENT_SIZE_EVALUATION_VALUES_M,
    ENVIRONMENT_WIDTH_M,
    FOV_EMA_LIFECYCLE_VERSION,
    GLOBAL_SEARCH_COMPLETION_THRESHOLD,
    FORMAL_CHECKPOINT_EPISODE,
    FORMAL_EXPERIMENT_DEFAULTS,
    MOVEMENT_EXPLORATION_DECAY_EPISODES,
    MOVEMENT_INTERVAL_SECONDS,
    MOVEMENT_CONSTRAINT_WEIGHT_C9,
    MOVEMENT_CONSTRAINT_WEIGHT_C10,
    MOVEMENT_CONSTRAINT_WEIGHT_COM,
    MOVEMENT_REPLAY_CAPACITY,
    MethodSpec,
    NUM_UAV,
    PRODUCTION_EPISODE_HORIZON_SECONDS,
    ROI_COUNT_MAX,
    ROI_COUNT_MIN,
    ROUTING_EPSILON_DECAY_EPISODES,
    ROUTING_GRADIENT_STEPS_PER_UPDATE,
    ROUTING_REPLAY_CAPACITY,
    ROUTING_SLOT_SECONDS,
    ROUTING_UPDATE_INTERVAL_SLOTS,
    ROUTING_WARMUP_TRANSITIONS,
    SR_ROUTE_LIFECYCLE_VERSION,
    TASK_POTENTIAL_BETA_COM,
    TASK_POTENTIAL_BETA_SEARCH,
    TASK_POTENTIAL_BETA_VS,
    TASK_REASSIGNMENT_TRIGGER_CONTRACT_VERSION,
    TD3_DELAY_COST_CONTRACT_VERSION,
    TD3_DELAY_COST_ETA,
    TD3_DELAY_COST_INITIAL_MU,
    TD3_DELAY_COST_SCALE_PACKETS,
    TD3_DELAY_COST_TARGET_PROBABILITY,
    TOTAL_COMMUNICATION_BANDWIDTH_HZ,
    effective_training_config,
    exploration_schedule_configuration,
    movement_agent_configuration,
    comparison_method_configuration,
    routing_agent_configuration,
    resolve_method_training_config,
    normalize_task_reassignment_interval_seconds,
    normalize_task_reassignment_trigger_mode,
)
from movement_agents import create_movement_agent, sample_random_joint_action
from movement_ablation import resolve_movement_training_timing
from movement_action_encoding import normalize_critic_action_encoding
from movement_control import (
    HEIGHT_FEASIBLE_ANTISAT, normalize_movement_control_config,
    policy_to_feasible_command,
)
from movement_control_diagnostics import (
    HeightControlEpisodeSummary, persist_height_control_summary,
)
from movement_diagnostics import (
    MovementTrainingLifecycle, MovementEpisodeDiagnostics, role_names,
    write_episode_observation,
)
from observation_strategy import (
    ROUTING_STATE_DIM,
    apply_observation_strategy,
    masked_observation_metadata,
)
from packet_outcome_artifacts import (
    MAX_BOUNDED_PACKET_OUTCOME_EPISODES,
    PACKET_OUTCOME_ARTIFACT_MODES,
    PACKET_OUTCOME_ARTIFACT_SCHEMA_VERSION,
    PACKET_OUTCOME_MODE_BOUNDED,
    PACKET_OUTCOME_MODE_DISABLED,
    PACKET_OUTCOME_MODE_STREAMING,
    PACKET_ROUTING_DIAGNOSTIC_CONTRACT_VERSION,
    PACKET_ROUTING_DIAGNOSTIC_DEFINITIONS,
    packet_outcome_episode_record,
)
from routing_q_score_diagnostics import (
    ROUTING_Q_SCORE_DIAGNOSTIC_CONTRACT_VERSION,
    ROUTING_Q_SCORE_DIAGNOSTIC_DEFINITIONS,
    ROUTING_TRAINING_DIAGNOSTIC_CONTRACT_VERSION,
    RoutingQScoreDiagnosticAccumulator,
    RoutingTrainingEpisodeDiagnostics,
)
from routing_agents import create_routing_agent
from episode_rate_global import (
    EpisodeRateLedger, RateContextScales, aggregate_interval,
    append_movement_context, append_routing_context, context_metadata,
)
from routing_lifecycle import RoutingLearnerLifecycle
from routing_transition_ledger import RoutingTransitionLedger
from training_checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    FULL_RESUME_LOGGING_SCHEMA_VERSION,
    checkpoint_artifact_provenance,
    checkpoint_episode_schedule,
    checkpoint_training_provenance,
    checkpoint_run_compatibility_from_metadata,
    load_full_resume_checkpoint,
    load_model_checkpoint,
    save_full_resume_checkpoint,
    save_model_checkpoint,
)
from training_history import (
    TRAINING_HISTORY_COMMIT,
    TRAINING_HISTORY_CSV,
    TRAINING_HISTORY_JSONL,
    build_training_history_row,
    prepare_training_history,
    routing_reward_sum_consistency_tolerance,
    training_history_identity,
    write_training_history,
)
import utils_update_v2
from rng_contract import CHANNEL_RNG_STREAMS, NamedRNGStreams, RNG_CONTRACT_VERSION
from scenario_manifest import validate_manifest_initial_topologies
from search_diagnostics import build_search_diagnostics_record
from replay_auxiliary import capture_replay_snapshot, replay_auxiliary_metadata
from rnd_exploration import RNDConfig, RNDExplorer, is_rnd_method
from llm_runtime import (
    ApprovedDesignRuntime,
    LLMRuntimeError,
    artifact_identity,
    build_online_obs,
    load_approved_design,
    runtime_constants_metadata,
)
from llm_potential import (
    MergeableMoments,
    PotentialRuntime,
    artifact_identity as potential_artifact_identity,
    build_online_obs as build_potential_obs,
    compute_shaping as compute_potential_shaping,
    load_potential_artifact,
    runtime_constants_metadata as potential_constants_metadata,
)
from llm_explorer import (
    FirstGenLLMExplorerConfig,
    LLMExplorerConfig,
    LLMExplorerController,
    FIRST_GEN_ROUTING_PRIOR_WEIGHT,
    build_movement_decision_record,
    build_observable_initial_state,
    environment_constants_and_definitions,
    environment_constants_and_definitions_first_gen,
    environment_constants_and_definitions_first_gen_no_c10,
    explorer_metadata,
    first_gen_prompt_version,
    LLM_EXPLORER_NO_C10_METHOD_ID,
    first_gen_slot_service_record,
    llm_explorer_path_preflight,
)
from llm_explorer_v3 import (
    LLMExplorerV3Config,
    LLMExplorerV3Controller,
    build_observable_initial_state_v3,
    environment_definitions_v3,
    explorer_metadata_v3,
)
from llm_explorer_td3_only import (
    LLMExplorerTD3OnlyConfig,
    LLMExplorerTD3OnlyController,
    build_observable_initial_state_td3_only,
    environment_definitions_td3_only,
    explorer_metadata_td3_only,
)
from llm_state_rule_explorer import (
    LLMStateRuleConfig,
    LLMStateRuleController,
    environment_definitions_state_rule,
    explorer_metadata_state_rule,
    routing_expected_capacity_observation,
    state_rule_slot_service_record,
)


REWARD_STEP_RECORD_SCHEMA_VERSION = (
    "uav-hrl-movement-reward-step-v4-system-deadline-delay-cost"
)
MOVEMENT_CONTROL_INTERVAL = int(round(MOVEMENT_INTERVAL_SECONDS / ROUTING_SLOT_SECONDS))
if not np.isclose(
    MOVEMENT_CONTROL_INTERVAL * ROUTING_SLOT_SECONDS,
    MOVEMENT_INTERVAL_SECONDS,
    rtol=0.0,
    atol=1e-12,
):
    raise RuntimeError("movement interval must contain an integer routing-slot count")
PRODUCTION_WARMUP_TRANSITIONS = FORMAL_EXPERIMENT_DEFAULTS[
    "movement_hyperparameters"
]["warmup_joint_transitions"]
PRODUCTION_BATCH_SIZE = FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"][
    "batch_size"
]
PRODUCTION_POLICY_DELAY = FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"][
    "td3"
]["policy_delay"]
SMOKE_RANDOM_SEED = DEFAULT_TRAINING_SEED


def normalized_remaining_time(episode_horizon_seconds, elapsed_seconds):
    """Return the movement-state time fraction for the active episode horizon."""

    horizon = float(episode_horizon_seconds)
    elapsed = float(elapsed_seconds)
    if horizon <= 0.0:
        raise ValueError("episode horizon must be positive")
    return min(1.0, max(0.0, (horizon - elapsed) / horizon))


def _llm_routing_exploration_prior(method_spec, explorer, guidance):
    """Return a routing prior only when the method contract enables one.

    The explicit TD3-only guard is independent of controller output so a
    contaminated guidance object cannot affect safe-DDQN or its behavior RNG.
    """

    if (
        explorer is None
        or guidance is None
        or method_spec.llm_explorer_movement_only_enabled
        or not guidance.get("enabled", False)
        or guidance.get("routing_fallback", True)
    ):
        return None
    if (
        method_spec.llm_explorer_first_gen_enabled
        and guidance.get("routing_weights") is not None
    ):
        return guidance.get("routing_weights")
    return guidance.get("routing_prior")


def _seed_training_rng(seed):
    """Return the local RNG registry; formal execution never seeds globals."""

    streams = NamedRNGStreams(0 if seed is None else int(seed))
    # Materialization consumes no draws and guarantees full-resume captures
    # both training and evaluation channel generator states explicitly.
    for stream_name in CHANNEL_RNG_STREAMS:
        streams.numpy(stream_name)
    return streams


def _git_commit_sha():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _is_movement_decision(slot, interval=MOVEMENT_CONTROL_INTERVAL):
    return slot % interval == 0


def _is_last_movement_decision(
    slot, total_slots, interval=MOVEMENT_CONTROL_INTERVAL
):
    return _is_movement_decision(slot, interval) and slot + interval >= total_slots


def _is_episode_end(slot, total_slots):
    return slot == total_slots - 1


def _search_transition_done(search_done, movement_episode_end):
    return bool(search_done or movement_episode_end)


def _uses_warmup_random_action(total_joint_transitions, warmup_transitions):
    return int(total_joint_transitions) < int(warmup_transitions)


def _create_active_replay_buffers(
    state_dim, routing_dim, max_size=MOVEMENT_REPLAY_CAPACITY
):
    """Legacy test helper; the active movement path uses ReplayBufferJoint."""
    routing_buffer = utils_update_v2.ReplayBufferDiscrete(
        state_dim,
        action_dim=routing_dim,
        max_size=max_size,
        n_step=1,
        gamma=0.99,
    )
    movement_buffer_search = utils_update_v2.ReplayBufferContinuous(
        state_dim, action_dim=3, max_size=max_size, n_step=1, gamma=0.99
    )
    movement_buffer_fov = utils_update_v2.ReplayBufferContinuous(
        state_dim, action_dim=3, max_size=max_size, n_step=1, gamma=0.99
    )
    return routing_buffer, movement_buffer_search, movement_buffer_fov


@dataclass
class TrainingConfig:
    total_episodes: int
    mode: str = "train"
    episode_seconds: int = int(PRODUCTION_EPISODE_HORIZON_SECONDS)
    routing_slot_seconds: float = ROUTING_SLOT_SECONDS
    warmup_joint_transitions: int = PRODUCTION_WARMUP_TRANSITIONS
    movement_critic_action_encoding: str = "raw_heading"
    movement_critic_start_steps: int | None = None
    movement_actor_start_steps: int | None = None
    movement_behavior_start_steps: int | None = None
    movement_control_variant: str = "legacy"
    movement_antisat_logit_limit: float = 3.0
    movement_antisat_beta: float = 0.001
    record_movement_diagnostics: bool = False
    routing_cost_audit: bool = False
    batch_size: int = PRODUCTION_BATCH_SIZE
    policy_delay: int = PRODUCTION_POLICY_DELAY
    replay_max_size: int = FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"][
        "replay_size"
    ]
    routing_warmup_transitions: int = ROUTING_WARMUP_TRANSITIONS
    routing_update_interval_slots: int = ROUTING_UPDATE_INTERVAL_SLOTS
    routing_gradient_steps_per_update: int = ROUTING_GRADIENT_STEPS_PER_UPDATE
    movement_exploration_decay_episodes: int = (
        MOVEMENT_EXPLORATION_DECAY_EPISODES
    )
    routing_epsilon_decay_episodes: int = ROUTING_EPSILON_DECAY_EPISODES
    beta_search: float = TASK_POTENTIAL_BETA_SEARCH
    beta_vs: float = TASK_POTENTIAL_BETA_VS
    beta_com: float = TASK_POTENTIAL_BETA_COM
    search_coverage_threshold: float = GLOBAL_SEARCH_COMPLETION_THRESHOLD
    dinkelbach_initial_lambda: float = DINKELBACH_INITIAL_LAMBDA
    dinkelbach_update_interval_episodes: int = DINKELBACH_UPDATE_INTERVAL_EPISODES
    dinkelbach_update_rule: str = DINKELBACH_UPDATE_RULE
    dinkelbach_numerator_unit: str = DINKELBACH_NUMERATOR_UNIT
    dinkelbach_denominator_unit: str = DINKELBACH_DENOMINATOR_UNIT
    model_checkpoint_every: int = 50
    full_resume_every: int = 50
    full_resume_keep_last: int = 2
    formal_evaluation_episode: int = FORMAL_CHECKPOINT_EPISODE
    checkpoint_root: str = "checkpoints_centralized_td3"
    resume_dir: str | None = None
    enable_model_checkpoints: bool = True
    enable_full_resume: bool = True
    enable_plots: bool = True
    enable_csv: bool = True
    random_seed: int | None = None
    run_directory: str | None = None
    collect_packet_outcomes: bool = False
    packet_outcome_artifact_mode: str = PACKET_OUTCOME_MODE_DISABLED
    packet_outcome_collection_limit: int = 0
    routing_training_diagnostics: bool = False
    task_reassignment_trigger_mode: str = (
        DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE
    )
    task_reassignment_interval_seconds: int | None = None
    td3_delay_cost_enabled: bool | None = None
    td3_delay_cost_scale_packets: float = TD3_DELAY_COST_SCALE_PACKETS
    td3_delay_cost_eta: float = TD3_DELAY_COST_ETA
    td3_delay_cost_initial_mu: float = TD3_DELAY_COST_INITIAL_MU
    routing_mode: str = DEFAULT_ROUTING_MODE
    delay_constraint_mode: str = "legacy"
    episode_rate_K_move: float | None = None
    episode_rate_K_route: float | None = None
    episode_rate_eta_move: float | None = None
    episode_rate_eta_route: float | None = None
    episode_rate_initial_mu: float | None = None
    episode_rate_initial_lambda: float | None = None
    episode_rate_count_scale: float = 100000.0
    episode_rate_coefficient_scale: float = 10000.0
    episode_rate_lambda_scale: float = 0.001
    episode_rate_diagnostic_episodes: tuple = ()
    episode_rate_diagnostic_max_records: int = 0
    episode_rate_scale_source: str = "unspecified"
    episode_rate_scale_artifact_sha256: str | None = None
    episode_rate_pilot_max_episodes: int | None = None

    def __post_init__(self):
        for key, value in normalize_movement_control_config(self).items():
            setattr(self, key, value)
        if self.delay_constraint_mode not in {"legacy", "episode_rate_global"}:
            raise ValueError("unknown delay_constraint_mode")
        if self.delay_constraint_mode == "episode_rate_global":
            if self.episode_rate_scale_source == "predefined_experimental":
                cap = self.episode_rate_pilot_max_episodes
                if type(cap) is not int or not 1 <= cap <= 40 or not 1 <= self.total_episodes <= cap:
                    raise ValueError("predefined experimental pilot is capped at 40 episodes / 20000 movement steps")
                timing = resolve_movement_training_timing(self)
                if tuple(timing[k] for k in ("movement_critic_start_steps", "movement_actor_start_steps", "movement_behavior_start_steps")) != (2000, 10000, 10000):
                    raise ValueError("pilot requires the formal D start thresholds: 2000/10000/10000")
            for key in ("episode_rate_K_move", "episode_rate_K_route",
                        "episode_rate_count_scale", "episode_rate_coefficient_scale",
                        "episode_rate_lambda_scale"):
                value = getattr(self, key)
                if value is None or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{key} requires a calibrated, finite positive value")
            for key in ("episode_rate_eta_move", "episode_rate_eta_route",
                        "episode_rate_initial_mu", "episode_rate_initial_lambda"):
                value = getattr(self, key)
                if value is None or not np.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be explicitly configured and nonnegative")
            if float(self.episode_seconds) != 500.0 or float(self.routing_slot_seconds) != 0.25:
                raise ValueError("episode_rate_global requires the true 500-second horizon")
            if self.td3_delay_cost_enabled is False:
                raise ValueError("episode_rate_global cannot disable its movement delay cost")
            self.td3_delay_cost_enabled = True
            self.td3_delay_cost_eta = float(self.episode_rate_eta_move)
            self.td3_delay_cost_initial_mu = float(self.episode_rate_initial_mu)
            if self.task_reassignment_trigger_mode != "new_roi_periodic" or self.task_reassignment_interval_seconds != 20:
                raise ValueError("episode_rate_global requires new_roi_periodic / 20 seconds")
            if self.routing_mode != "gs_reachable":
                raise ValueError("episode_rate_global initially supports gs_reachable only")
            detailed = (self.record_movement_diagnostics or self.routing_cost_audit
                        or self.collect_packet_outcomes or self.routing_training_diagnostics)
            if detailed:
                raise ValueError("legacy detailed collectors are not bounded for this mode; use episode-rate diagnostic episode/row limits and --record-reward-steps")
        self.movement_critic_action_encoding = normalize_critic_action_encoding(
            self.movement_critic_action_encoding
        )
        resolve_movement_training_timing(self)
        if type(self.record_movement_diagnostics) is not bool or type(self.routing_cost_audit) is not bool:
            raise TypeError("movement diagnostics and routing cost audit flags must be boolean")
        self.routing_mode = normalize_routing_mode(self.routing_mode)
        if self.mode not in {"smoke", "train", "custom"}:
            raise ValueError(f"unsupported training mode: {self.mode}")
        if self.packet_outcome_artifact_mode not in PACKET_OUTCOME_ARTIFACT_MODES:
            raise ValueError(
                "unsupported packet outcome artifact mode: "
                f"{self.packet_outcome_artifact_mode}"
            )
        if type(self.collect_packet_outcomes) is not bool:
            raise TypeError("collect_packet_outcomes must be boolean")
        if type(self.routing_training_diagnostics) is not bool:
            raise TypeError("routing_training_diagnostics must be boolean")
        if self.td3_delay_cost_enabled is not None and type(
            self.td3_delay_cost_enabled
        ) is not bool:
            raise TypeError("td3_delay_cost_enabled must be boolean or None")
        if (
            not np.isfinite(self.td3_delay_cost_scale_packets)
            or float(self.td3_delay_cost_scale_packets) <= 0.0
        ):
            raise ValueError("td3_delay_cost_scale_packets must be positive")
        if not np.isfinite(self.td3_delay_cost_eta) or float(
            self.td3_delay_cost_eta
        ) < 0.0:
            raise ValueError("td3_delay_cost_eta must be non-negative")
        if not np.isfinite(self.td3_delay_cost_initial_mu) or float(
            self.td3_delay_cost_initial_mu
        ) < 0.0:
            raise ValueError("td3_delay_cost_initial_mu must be non-negative")
        self.task_reassignment_trigger_mode = (
            normalize_task_reassignment_trigger_mode(
                self.task_reassignment_trigger_mode
            )
        )
        self.task_reassignment_interval_seconds = (
            normalize_task_reassignment_interval_seconds(
                self.task_reassignment_interval_seconds,
                mode=self.task_reassignment_trigger_mode,
            )
        )
        bounded = self.packet_outcome_artifact_mode == PACKET_OUTCOME_MODE_BOUNDED
        if self.collect_packet_outcomes != bounded:
            raise ValueError(
                "collect_packet_outcomes is true only for bounded_memory mode"
            )
        if self.mode == "train" and self.packet_outcome_artifact_mode != (
            PACKET_OUTCOME_MODE_DISABLED
        ):
            raise ValueError(
                "formal training requires packet outcome artifact mode disabled"
            )
        if self.resume_dir is not None and self.packet_outcome_artifact_mode != (
            PACKET_OUTCOME_MODE_DISABLED
        ):
            raise ValueError(
                "full-resume training requires packet outcome artifact mode disabled"
            )
        if bounded:
            if not (
                1
                <= int(self.packet_outcome_collection_limit)
                <= MAX_BOUNDED_PACKET_OUTCOME_EPISODES
            ):
                raise ValueError(
                    "bounded packet outcome collection requires a positive limit "
                    f"no greater than {MAX_BOUNDED_PACKET_OUTCOME_EPISODES}"
                )
            if int(self.total_episodes) > int(
                self.packet_outcome_collection_limit
            ):
                raise ValueError(
                    "bounded packet outcome collection limit is below total episodes"
                )
        elif int(self.packet_outcome_collection_limit) != 0:
            raise ValueError(
                "packet outcome collection limit is valid only in bounded_memory mode"
            )
        if not np.isclose(
            float(self.routing_slot_seconds),
            ROUTING_SLOT_SECONDS,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("routing slot duration is fixed at 0.25 seconds")
        slots = MOVEMENT_INTERVAL_SECONDS / float(self.routing_slot_seconds)
        if not np.isclose(slots, MOVEMENT_CONTROL_INTERVAL):
            raise ValueError("movement interval must contain exactly four routing slots")
        if self.episode_seconds <= 0 or self.total_episodes <= 0:
            raise ValueError("episode_seconds and total_episodes must be positive")
        if not np.isclose(float(self.beta_search), 0.0, rtol=0.0, atol=0.0):
            raise ValueError(
                "beta_search is fixed at zero under the external Search controller"
            )
        if not np.isclose(
            float(self.search_coverage_threshold),
            GLOBAL_SEARCH_COMPLETION_THRESHOLD,
            rtol=0.0,
            atol=0.0,
        ):
            raise ValueError("global Search completion threshold is fixed at 0.99")
        if self.warmup_joint_transitions < 0 or self.batch_size <= 0:
            raise ValueError("warmup must be non-negative and batch_size positive")
        if int(self.replay_max_size) <= 0:
            raise ValueError("replay_max_size must be positive")
        if (
            self.mode == "train"
            and int(self.total_episodes) >= int(
                FORMAL_EXPERIMENT_DEFAULTS["training_episodes_per_seed"]
            )
            and (
                int(self.warmup_joint_transitions)
                != PRODUCTION_WARMUP_TRANSITIONS
                or int(self.replay_max_size)
                != FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"][
                    "replay_size"
                ]
            )
        ):
            raise ValueError(
                "formal movement warmup/replay capacity are fixed by contract"
            )
        if (
            self.routing_warmup_transitions <= 0
            or self.routing_update_interval_slots <= 0
            or self.routing_gradient_steps_per_update <= 0
            or self.movement_exploration_decay_episodes <= 0
            or self.routing_epsilon_decay_episodes <= 0
        ):
            raise ValueError("routing lifecycle and exploration horizons must be positive")
        if (
            self.routing_update_interval_slots != ROUTING_UPDATE_INTERVAL_SLOTS
            or self.routing_gradient_steps_per_update
            != ROUTING_GRADIENT_STEPS_PER_UPDATE
            or self.movement_exploration_decay_episodes
            != MOVEMENT_EXPLORATION_DECAY_EPISODES
            or self.routing_epsilon_decay_episodes
            != ROUTING_EPSILON_DECAY_EPISODES
        ):
            raise ValueError(
                "production cadence and exploration horizons are fixed; use "
                "synthetic lifecycle counters for shortened tests"
            )
        if self.full_resume_keep_last <= 0:
            raise ValueError("full_resume_keep_last must be positive")
        if self.formal_evaluation_episode <= 0:
            raise ValueError("formal_evaluation_episode must be positive")
        validate_dinkelbach_config(self)


@dataclass
class TD3DelayCostState:
    """Episode-frozen dual state for the movement system-DVP constraint."""

    enabled: bool
    target_probability: float
    cost_scale_packets: float
    eta_delay: float
    current_mu_delay: float
    update_count: int = 0
    skipped_update_count: int = 0
    last_update_status: str = "initialized"

    @classmethod
    def from_config(cls, config):
        return cls(
            enabled=bool(config.td3_delay_cost_enabled),
            target_probability=float(TD3_DELAY_COST_TARGET_PROBABILITY),
            cost_scale_packets=float(config.td3_delay_cost_scale_packets),
            eta_delay=float(config.td3_delay_cost_eta),
            current_mu_delay=float(config.td3_delay_cost_initial_mu),
        )

    @classmethod
    def from_training_state(cls, payload, config, *, require_state):
        saved = payload.get("td3_delay_cost_state")
        if saved is None:
            if require_state:
                raise RuntimeError(
                    "full-resume checkpoint lacks raw TD3 delay-cost state; "
                    "historical replay cannot be migrated by assuming zero costs"
                )
            state = cls.from_config(config)
            state.last_update_status = "historical_checkpoint_without_delay_cost"
            return state
        expected = {
            "contract_version": TD3_DELAY_COST_CONTRACT_VERSION,
            "enabled": bool(config.td3_delay_cost_enabled),
            "target_probability": float(TD3_DELAY_COST_TARGET_PROBABILITY),
            "cost_scale_packets": float(config.td3_delay_cost_scale_packets),
            "eta_delay": float(config.td3_delay_cost_eta),
        }
        mismatches = {
            key: (saved.get(key), value)
            for key, value in expected.items()
            if saved.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                "checkpoint TD3 delay-cost contract is incompatible: "
                f"{mismatches}"
            )
        current = float(saved.get("current_mu_delay", float("nan")))
        if not np.isfinite(current) or current < 0.0:
            raise RuntimeError("checkpoint TD3 delay-cost multiplier is invalid")
        return cls(
            enabled=bool(saved["enabled"]),
            target_probability=float(saved["target_probability"]),
            cost_scale_packets=float(saved["cost_scale_packets"]),
            eta_delay=float(saved["eta_delay"]),
            current_mu_delay=current,
            update_count=int(saved.get("update_count", 0)),
            skipped_update_count=int(saved.get("skipped_update_count", 0)),
            last_update_status=str(saved.get("last_update_status", "restored")),
        )

    def update_after_episode(self, violated, eligible):
        violated, eligible = int(violated), int(eligible)
        if not self.enabled:
            self.last_update_status = "disabled"
            return float(self.current_mu_delay)
        if eligible <= 0:
            self.skipped_update_count += 1
            self.last_update_status = "skipped_no_eligible_packets"
            return float(self.current_mu_delay)
        probability = violated / float(eligible)
        # VERIFICATION-ONLY (P5): optional movement-dual target override (default: formal 5%).
        verify_target = os.environ.get("UAV_VERIFY_MU_TARGET")
        target = float(verify_target) if verify_target is not None else float(self.target_probability)
        if os.environ.get("UAV_VERIFY_DUAL_RELATIVE") == "1":
            # VERIFICATION-ONLY (P7): relative-error dual step, clipped to [-1, 3].
            relative = float(np.clip((probability - target) / target, -1.0, 3.0))
            self.current_mu_delay = max(
                0.0, float(self.current_mu_delay) + float(self.eta_delay) * relative
            )
        else:
            self.current_mu_delay = max(
                0.0,
                float(self.current_mu_delay)
                + float(self.eta_delay)
                * (probability - target),
            )
        # VERIFICATION-ONLY: optional upper bound on the movement delay dual.
        verify_mu_max = os.environ.get("UAV_VERIFY_MU_MAX")
        if verify_mu_max is not None:
            self.current_mu_delay = min(self.current_mu_delay, float(verify_mu_max))
        self.update_count += 1
        self.last_update_status = "updated"
        return float(self.current_mu_delay)

    def metadata(self):
        return {
            "contract_version": TD3_DELAY_COST_CONTRACT_VERSION,
            "enabled": bool(self.enabled),
            "target_probability": float(self.target_probability),
            "cost_scale_packets": float(self.cost_scale_packets),
            "cost_scale_unit": "first_time_deadline_violations_per_cost_unit",
            "eta_delay": float(self.eta_delay),
            "current_mu_delay": float(self.current_mu_delay),
            "update_count": int(self.update_count),
            "skipped_update_count": int(self.skipped_update_count),
            "last_update_status": str(self.last_update_status),
            "update_scope": "episode_end_system_ratio_of_sums",
            "evaluation_mode": "checkpoint_frozen",
        }


def smoke_training_config():
    return TrainingConfig(
        total_episodes=1,
        mode="smoke",
        episode_seconds=int(PRODUCTION_EPISODE_HORIZON_SECONDS),
        routing_slot_seconds=ROUTING_SLOT_SECONDS,
        warmup_joint_transitions=0,
        routing_warmup_transitions=1,
        batch_size=1,
        policy_delay=2,
        enable_model_checkpoints=False,
        enable_full_resume=False,
        enable_plots=False,
        enable_csv=False,
        random_seed=SMOKE_RANDOM_SEED,
    )


def formal_training_config(total_episodes=None, **overrides):
    if total_episodes is None:
        total_episodes = FORMAL_EXPERIMENT_DEFAULTS["training_episodes_per_seed"]
    values = {
        "total_episodes": int(total_episodes),
        "mode": "train",
        "episode_seconds": FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"],
        "routing_slot_seconds": FORMAL_EXPERIMENT_DEFAULTS["routing_slot_seconds"],
        "warmup_joint_transitions": PRODUCTION_WARMUP_TRANSITIONS,
        "batch_size": PRODUCTION_BATCH_SIZE,
        "policy_delay": PRODUCTION_POLICY_DELAY,
        "dinkelbach_initial_lambda": DINKELBACH_INITIAL_LAMBDA,
        "dinkelbach_update_interval_episodes": DINKELBACH_UPDATE_INTERVAL_EPISODES,
        "dinkelbach_update_rule": DINKELBACH_UPDATE_RULE,
        "dinkelbach_numerator_unit": DINKELBACH_NUMERATOR_UNIT,
        "dinkelbach_denominator_unit": DINKELBACH_DENOMINATOR_UNIT,
        "model_checkpoint_every": FORMAL_EXPERIMENT_DEFAULTS[
            "checkpoint_interval_episodes"
        ],
        "full_resume_every": FORMAL_EXPERIMENT_DEFAULTS[
            "checkpoint_interval_episodes"
        ],
        "full_resume_keep_last": 2,
        "formal_evaluation_episode": FORMAL_CHECKPOINT_EPISODE,
        "random_seed": DEFAULT_TRAINING_SEED,
    }
    values.update(overrides)
    return TrainingConfig(**values)


def _routing_masks(env):
    return {
        uav_id: env.get_routing_action_mask(uav_id).astype(bool)
        for uav_id in range(env.num_UAV)
    }


def _active_backlog(packet_engine):
    return defaultdict(float, packet_engine.backlog_bits)


def _normalize_evaluation_overrides(overrides):
    values = dict(overrides or {})
    environment_size_evaluation = bool(
        {"environment_width_m", "environment_height_m"}.intersection(values)
    )
    allowed = {
        "fov_rate_packets_per_second",
        "com_rate_packets_per_second",
        "fov_deadline_seconds",
        "com_deadline_seconds",
        "packet_injection_cutoff_seconds",
        "environment_width_m",
        "environment_height_m",
        "total_communication_bandwidth_hz",
        "s2u_tx_power_dbm",
        "uav_tx_power_dbm",
        "sr_speed_mps",
    }
    unknown = set(values).difference(allowed)
    if unknown:
        raise ValueError(f"unknown evaluation override fields: {sorted(unknown)}")
    rates = {
        "FOV": values.get("fov_rate_packets_per_second"),
        "COM": values.get("com_rate_packets_per_second"),
    }
    for task_type, value in tuple(rates.items()):
        if value is None:
            continue
        value = float(value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{task_type} packet rate must be finite and non-negative")
        rates[task_type] = value
    deadlines = {
        "FOV": float(
            values.get("fov_deadline_seconds", TASK_DEADLINE_SECONDS["FOV"])
        ),
        "COM": float(
            values.get("com_deadline_seconds", TASK_DEADLINE_SECONDS["COM"])
        ),
    }
    if any(not np.isfinite(value) or value <= 0.0 for value in deadlines.values()):
        raise ValueError("evaluation deadlines must be finite positive seconds")
    injection_cutoff = float(
        values.get(
            "packet_injection_cutoff_seconds",
            EPISODE_INJECTION_CUTOFF_SECONDS,
        )
    )
    if not np.isfinite(injection_cutoff) or injection_cutoff < 0.0:
        raise ValueError("packet injection cutoff must be finite and non-negative")
    environment_width = values.get("environment_width_m", ENVIRONMENT_WIDTH_M)
    environment_height = values.get("environment_height_m", ENVIRONMENT_HEIGHT_M)
    if isinstance(environment_width, bool) or isinstance(environment_height, bool):
        raise ValueError("evaluation environment dimensions must be integer metres")
    try:
        raw_environment_width = float(environment_width)
        raw_environment_height = float(environment_height)
        environment_width = int(environment_width)
        environment_height = int(environment_height)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("evaluation environment dimensions must be integer metres") from exc
    if (
        not np.isfinite(raw_environment_width)
        or not np.isfinite(raw_environment_height)
        or raw_environment_width != environment_width
        or raw_environment_height != environment_height
    ):
        raise ValueError("evaluation environment dimensions must be integer metres")
    if environment_width != environment_height:
        raise ValueError("environment-size evaluation requires a square map")
    if environment_width not in ENVIRONMENT_SIZE_EVALUATION_VALUES_M:
        raise ValueError(
            "evaluation environment size must be one of "
            f"{list(ENVIRONMENT_SIZE_EVALUATION_VALUES_M)} metres"
        )
    total_bandwidth_hz = validate_bandwidth_hz(
        values.get(
            "total_communication_bandwidth_hz",
            TOTAL_COMMUNICATION_BANDWIDTH_HZ,
        )
    )
    s2u_tx_power_dbm = validate_transmit_power_dbm(
        values.get("s2u_tx_power_dbm", S2U_TX_POWER_DBM)
    )
    uav_tx_power_dbm = validate_transmit_power_dbm(
        values.get("uav_tx_power_dbm", U2U_U2G_TX_POWER_DBM)
    )
    sr_speed_value = values.get("sr_speed_mps")
    sr_speed_mps = validate_sr_speed_mps(
        DEFAULT_SR_SPEED_MPS if sr_speed_value is None else sr_speed_value
    )
    return {
        "traffic_rates_packets_per_second": rates,
        "task_deadlines_seconds": deadlines,
        "packet_injection_cutoff_seconds": injection_cutoff,
        "environment_width_m": environment_width,
        "environment_height_m": environment_height,
        "environment_size_evaluation": environment_size_evaluation,
        "total_communication_bandwidth_hz": total_bandwidth_hz,
        "s2u_tx_power_dbm": s2u_tx_power_dbm,
        "uav_tx_power_dbm": uav_tx_power_dbm,
        "sr_speed_mps": sr_speed_mps,
        "units": {
            "traffic_rate": "packets/s",
            "deadline": "seconds",
            "packet_injection_cutoff": "seconds",
            "environment_dimensions": "metres",
            "total_communication_bandwidth": "Hz",
            "transmit_power": "dBm",
            "sr_speed": "m/s",
        },
    }


def _uav_task_phase(env, uav_id):
    tasks = [
        str(task.get("task_type", "Hovering"))
        for task in env.multi_tasks.get(int(uav_id), [])
    ]
    active = [task for task in tasks if task != "Hovering"]
    if "FOV" in active and "COM" in active:
        return "FOV+COM"
    if active:
        return active[0]
    return "Hover"


def _search_footprint_metadata(env, uav_id):
    """Return the exact rectangular footprint used by search coverage."""

    uav = env.uav_dict[int(uav_id)]
    footprint = env.search_footprint(uav_id)
    width, height = footprint.width, footprint.height
    x_min = max(0.0, float(uav.x_u) - float(width) / 2.0)
    x_max = min(float(env.env_width), float(uav.x_u) + float(width) / 2.0)
    y_min = max(0.0, float(uav.y_u) - float(height) / 2.0)
    y_max = min(float(env.env_height), float(uav.y_u) + float(height) / 2.0)
    return {
        "uav_id": int(uav_id),
        "geometry": "axis_aligned_ground_rectangle",
        "center_x": float(uav.x_u),
        "center_y": float(uav.y_u),
        "ground_z": 0.0,
        "width_m": float(width),
        "height_m": float(height),
        "clipped_bounds": {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
        },
        "model": visual_sensing_metadata()["search_camera"],
    }


def _sensing_coverage(env, uav_id):
    """Export the active camera pose, including the actual rotated VS polygon."""
    if uav_id is None:
        return []
    if env.is_search_contributor(uav_id):
        return [_search_footprint_metadata(env, uav_id)]
    records = []
    for task in env.multi_tasks.get(uav_id, ()):
        if task.get("task_type") != "FOV":
            continue
        target = env.gts[int(task["target_obj_id"])]
        geometry = vs_geometry(env.uav_dict[uav_id].get_position(),
                               target.get_position(), target.radius)
        records.append({
            "uav_id": int(uav_id), "target_obj_id": int(target.id),
            "geometry": "oblique_ground_polygon", "ground_z": float(target.z),
            "polygon": [list(point) for point in geometry.polygon],
            "footprint_area_m2": geometry.footprint_area,
            "image_quantity": geometry.image_quantity,
            "coverage_ratio": geometry.coverage_ratio,
            "sensing_valid_now": geometry.sensing_valid_now,
            "diagnostics": geometry.diagnostics,
            "model": visual_sensing_metadata()["vs_camera"],
        })
    return records


def _trajectory_state(
    env, *, actual_time_seconds, target_uav_id=None, active_links=None
):
    target_uav_id = (
        None if target_uav_id is None else int(target_uav_id)
    )
    return {
        "actual_time_seconds": float(actual_time_seconds),
        "target_uav_id": target_uav_id,
        "target_uav_phase": (
            _uav_task_phase(env, target_uav_id)
            if target_uav_id is not None
            else None
        ),
        "uavs": [
            {
                "uav_id": int(uav_id),
                "x": float(uav.x_u),
                "y": float(uav.y_u),
                "z": float(uav.z_u),
                "task_phase": _uav_task_phase(env, uav_id),
                "assigned_tasks": copy.deepcopy(env.multi_tasks.get(uav_id, [])),
            }
            for uav_id, uav in sorted(env.uav_dict.items())
        ],
        "sr_teams": [
            {
                "sr_id": int(sr.id),
                "x": float(sr.x),
                "y": float(sr.y),
                "z": float(sr.z),
                "assigned_gt_id": (
                    int(sr.assigned_gt_id)
                    if sr.assigned_gt_id is not None
                    else None
                ),
                "arrived": bool(sr.arrived),
            }
            for sr in sorted(env.SR_teams, key=lambda item: item.id)
        ],
        "ground_targets": [
            {
                "gt_id": int(gt.id),
                "x": float(gt.x),
                "y": float(gt.y),
                "z": float(gt.z),
                "radius_m": float(gt.radius),
                "detected": bool(gt.is_found),
                "detected_by_uav_id": (
                    int(gt.found_by) if gt.found_by is not None else None
                ),
            }
            for gt in sorted(env.gts, key=lambda item: item.id)
        ],
        "ground_station": {
            "gs_id": int(env.GS_ID),
            "x": float(env.GS_pos[0]),
            "y": float(env.GS_pos[1]),
            "z": float(env.GS_pos[2]),
        },
        "active_links": copy.deepcopy(list(active_links or [])),
        # Keep trajectory samples linear in episode length.  Complete
        # reassignment/performance histories are stored once at artifact level.
        "assignment_metadata": copy.deepcopy(
            env.trajectory_assignment_state()
        ),
        "sensing_coverage": _sensing_coverage(env, target_uav_id),
    }


def _trajectory_reassignment_histories(env):
    """Return each episode-wide reassignment history exactly once."""

    return {
        "performance_interval_history": copy.deepcopy(
            getattr(env, "performance_interval_history", [])
        ),
        "performance_reassignment_history": copy.deepcopy(
            env.performance_reassignment_history
        ),
        "task_assignment_history": copy.deepcopy(env.assignment_history),
        "com_reassignment_history": copy.deepcopy(
            env.com_reassignment_history
        ),
    }


def _routing_transition_done(episode_done, next_hol):
    """All UAVs decide every slot, so only episode termination cuts bootstrap."""

    del next_hol
    return bool(episode_done)


def _finalize_pending_routing_transitions(
    routing_buffer,
    pending_transitions,
    states,
    selection_masks,
    start_of_slot_hol_by_sender,
):
    """Finalize prior-slot transitions at the next real decision snapshot.

    Injection, expiration, HOL eligibility, masks, and observations have already
    been resolved when this function is called.  A sender without a decision is
    truncated according to the existing routing-transition terminal contract.
    """

    if pending_transitions is None:
        return 0
    finalized = 0
    for uid in sorted(tuple(pending_transitions)):
        transition = pending_transitions.pop(uid)
        next_hol = start_of_slot_hol_by_sender.get(uid)
        transition_done = _routing_transition_done(False, next_hol)
        next_state = states.get(uid, transition["state"])
        routing_buffer.add(
            transition["state"],
            transition["action"],
            next_state,
            transition["reward"],
            transition["cost"],
            transition_done,
            tag_gt=transition["tag_gt"],
            agent_id=uid,
            action_mask=transition.get("action_mask"),
            next_action_mask=selection_masks.get(uid),
        )
        finalized += 1
    return finalized


def _run_routing_slot(
    env,
    packet_engine,
    ddqn,
    routing_buffer,
    routing_masks,
    current_time,
    done,
    delay_bound_steps,
    violation_stats,
    epsilon,
    write_replay=True,
    task_observation_mode="full",
    traffic_rate_overrides=None,
    pending_routing_transitions=None,
    routing_transition_ledger=None,
    routing_q_score_accumulator=None,
    routing_q_score_context=None,
    routing_training_diagnostics=None,
    exploration_prior=None,
    exploration_guidance_kind=None,
    exploration_prior_weight=0.8,
    zero_prior_mass_callback=None,
    routing_decision_observer=None,
    routing_slot_observer=None,
    first_gen_slot_service_observer=False,
    record_current_expected_capacities=False,
    stall_diagnostic_context=None,
    routing_loop_diagnostics=None,
    delay_diagnostics=None,
    mutual_next_hop_guard=False,
    episode_rate_ledger=None,
    rate_context_scales=None,
    episode_rate_steps=None,
    routing_action_override=None,
    routing_execution_summary=None,
):
    del routing_masks
    rate_mode = episode_rate_ledger is not None
    mutual_next_hop_guard = resolve_routing_guard(
        getattr(packet_engine, "routing_mode", DEFAULT_ROUTING_MODE),
        mutual_next_hop_guard,
    )
    packet_cost_attribution = (
        routing_transition_ledger is not None
        and getattr(ddqn, "routing_agent_kind", None) == "safe_ddqn"
    )
    if write_replay and int(getattr(routing_buffer, "n_step", -1)) != 1:
        raise ValueError("formal routing replay requires n_step=1")
    step_time = float(packet_engine.step_time)
    env.current_time = float(current_time)
    absolute_slot = int(round(env.current_time / step_time))
    env.prepare_channel_routing_slot(absolute_slot)
    # Future fixed-interval source events remain invisible until the event-time
    # service loop reaches them.
    generation_events = packet_engine.schedule_generation_events(
        env,
        env.current_time,
        step_time=step_time,
        rate_overrides=traffic_rate_overrides,
    )
    pre_slot_violations = packet_engine.expire_packets(
        env.current_time, inclusive=True
    )
    pre_slot_violations.extend(
        packet_engine.drop_expired_packets(env.current_time)
    )
    for violation in pre_slot_violations:
        task_type = violation["task_type"]
        if task_type in violation_stats:
            violation_stats[task_type]["deadline_violated_packets"] += 1
        if write_replay and packet_cost_attribution:
            routing_transition_ledger.finalize_packet(
                violation["packet_id"], violated=True
            )
    if os.environ.get("UAV_VERIFY_LOCK_RELEASE") == "1":
        # Verification option A: unlock HOL packets whose locked receiver is no longer admissible,
        # before this slot's masks, states and backlog snapshot are built.
        packet_engine.verify_release_stale_locks(env)
    backlog_before = _active_backlog(packet_engine)
    routing_decision_uav_ids = list(range(int(env.num_UAV)))
    start_of_slot_hol_by_sender = {
        uid: packet_engine.get_hol_packet(uid)
        for uid in routing_decision_uav_ids
    }
    physical_masks = {
        uid: env.get_routing_action_mask(uid).astype(bool)
        for uid in routing_decision_uav_ids
    }
    effective_masks = packet_engine.get_policy_action_masks(
        env, physical_masks
    )
    physical_states = {
        uid: packet_engine.get_state_ta(
            env,
            uid,
            backlog_bits=backlog_before,
            action_mask=effective_masks[uid],
        )
        for uid in routing_decision_uav_ids
    }
    states = {
        uid: np.asarray(
            apply_observation_strategy(state, task_observation_mode, "routing"),
            dtype=np.float32,
        )
        for uid, state in physical_states.items()
    }
    for uid, state in states.items():
        if state.shape != (ROUTING_STATE_DIM,):
            raise AssertionError(
                f"routing state for UAV {uid} has shape {state.shape}, "
                f"expected ({ROUTING_STATE_DIM},)"
            )

    if rate_mode:
        states = {uid: append_routing_context(
            state, episode_rate_ledger.V, episode_rate_ledger.N,
            ddqn.lambda_cost * ddqn.episode_rate_K_route, rate_context_scales,
            remaining_time=(500.0 - float(current_time)) / 500.0
        ) for uid, state in states.items()}

    next_hops, selection_diagnostics, selection_context = _select_routing_actions(
        ddqn,
        states,
        effective_masks,
        epsilon=epsilon,
        exploration_prior=exploration_prior,
        exploration_guidance_kind=exploration_guidance_kind,
        exploration_prior_weight=exploration_prior_weight,
        zero_prior_mass_callback=zero_prior_mass_callback,
        return_diagnostics=True,
        return_selection_context=True,
        capture_diagnostics=(
            routing_decision_observer is not None
            or routing_training_diagnostics is not None
        ),
        mutual_next_hop_guard=mutual_next_hop_guard,
        slot_index=absolute_slot,
        routing_action_override=routing_action_override,
    )
    applied_effective_masks = selection_context["applied_effective_masks"]
    selection_masks = selection_context["selection_masks"]
    if routing_execution_summary is not None:
        routing_execution_summary.observe_selection(env=env,
            hol_by_sender=start_of_slot_hol_by_sender, actions=next_hops,
            masks=selection_masks, current_time=current_time)
    if write_replay:
        if rate_mode:
            # The successor is the actual next slot decision observation, after
            # mobility/channel/role preparation, rather than a premature copy.
            for uid, previous in list(pending_routing_transitions.items()):
                routing_buffer.add(**previous, next_state=states[uid],
                                   next_action_mask=selection_masks[uid])
            pending_routing_transitions.clear()
        elif routing_transition_ledger is not None:
            routing_transition_ledger.finalize_causality(
                states, start_of_slot_hol_by_sender,
                action_masks=selection_masks,
            )
            routing_transition_ledger.commit_ready(routing_buffer)
        else:
            _finalize_pending_routing_transitions(
                routing_buffer,
                pending_routing_transitions,
                states,
                selection_masks,
                start_of_slot_hol_by_sender,
            )
    if routing_loop_diagnostics is not None:
        routing_loop_diagnostics.observe_slot(
            env=env,
            packet_engine=packet_engine,
            current_time=float(current_time),
            slot_index=int(absolute_slot),
            physical_masks=physical_masks,
            effective_masks=effective_masks,
            applied_effective_masks=applied_effective_masks,
            selection_masks=selection_masks,
            selected_actions=next_hops,
            start_of_slot_hol_by_sender=start_of_slot_hol_by_sender,
            selection_context=selection_context,
        )
    if delay_diagnostics is not None:
        delay_diagnostics.observe_slot_selection(
            env=env,
            packet_engine=packet_engine,
            current_time=float(current_time),
            slot_index=int(absolute_slot),
            physical_masks=physical_masks,
            effective_masks=effective_masks,
            applied_effective_masks=applied_effective_masks,
            selection_masks=selection_masks,
            selected_actions=next_hops,
            selection_context=selection_context,
        )
    if routing_decision_observer is not None:
        for uid in routing_decision_uav_ids:
            hol = start_of_slot_hol_by_sender[uid]
            deadline_abs = None if hol is None else hol.get("deadline_abs")
            remaining_deadline = (
                None
                if deadline_abs is None
                else max(float(deadline_abs) - float(current_time), 0.0)
            )
            legal_actions = np.flatnonzero(selection_masks[uid])
            if record_current_expected_capacities:
                capacity_observation = routing_expected_capacity_observation(
                    env, uid, legal_actions
                )
            else:
                capacity_observation = {
                    "reference_capacity_bps_by_legal_action": {
                        str(action): (
                            0.0
                            if int(action) == int(uid)
                            else float(
                                env.routing_capacity_reference_mbps(uid, action)
                            )
                            * 1e6
                        )
                        for action in legal_actions
                    }
                }
            routing_decision_observer(
                {
                    "time_seconds": float(current_time),
                    "sender_uav_id": int(uid),
                    "selected_action": int(next_hops[uid]),
                    "compact_routing_state": states[uid].astype(float).tolist(),
                    "legal_action_mask": selection_masks[uid].astype(int).tolist(),
                    "original_effective_action_mask": effective_masks[uid].astype(int).tolist(),
                    "applied_effective_action_mask": applied_effective_masks[uid].astype(int).tolist(),
                    **capacity_observation,
                    "sender_total_backlog_bits": float(backlog_before.get(uid, 0.0)),
                    "hol_packet_id": None if hol is None else int(hol["id"]),
                    "hol_task_type": None if hol is None else str(hol.get("task_type")),
                    "hol_remaining_bits": None if hol is None else float(hol.get("rem_bits", 0.0)),
                    "hol_remaining_deadline_seconds": remaining_deadline,
                    "epsilon": float(epsilon),
                    **selection_diagnostics[uid],
                }
            )
    if routing_q_score_accumulator is not None:
        if not np.isclose(float(epsilon), 0.0, rtol=0.0, atol=0.0):
            raise AssertionError(
                "routing Q-score diagnostics require evaluation epsilon=0"
            )
        if getattr(ddqn, "routing_agent_kind", None) != "safe_ddqn":
            raise TypeError("routing Q-score diagnostics require safe-DDQN")
        if routing_q_score_context is None:
            raise ValueError("routing Q-score diagnostics require slot context")
        for uid in routing_decision_uav_ids:
            if start_of_slot_hol_by_sender[uid] is None:
                # Empty-queue actions are real policy decisions but are not
                # packet-HOL Q-score evidence and must not be assigned a fake
                # COM/FOV task class.
                continue
            inspection = ddqn.inspect_action_scores(
                states[uid], applied_effective_masks[uid], uav_id=uid
            )
            routing_q_score_accumulator.add_decision(
                inspection,
                selected_action=next_hops[uid],
                sender_uav_id=uid,
                hol_task_type=(
                    None
                    if start_of_slot_hol_by_sender[uid] is None
                    else start_of_slot_hol_by_sender[uid]["task_type"]
                ),
                scenario_id=routing_q_score_context["scenario_id"],
                episode_index=routing_q_score_context["episode_index"],
                slot_index=routing_q_score_context["slot_index"],
                time_seconds=current_time,
            )
    if routing_training_diagnostics is not None:
        if getattr(ddqn, "routing_agent_kind", None) != "safe_ddqn":
            raise TypeError("training Q diagnostics require safe-DDQN")
        for uid in routing_decision_uav_ids:
            routing_training_diagnostics.add_decision(
                selection_diagnostics[uid],
                selected_action=next_hops[uid],
                sender_uav_id=uid,
                hol_task_type=(
                    None
                    if start_of_slot_hol_by_sender[uid] is None
                    else start_of_slot_hol_by_sender[uid]["task_type"]
                ),
                slot_index=absolute_slot,
            )

    routing_transition_ids = {}
    if write_replay and routing_transition_ledger is not None:
        for uid in routing_decision_uav_ids:
            routing_transition_ids[uid] = routing_transition_ledger.create(
                agent_id=uid,
                state=states[uid],
                action=int(next_hops.get(uid, uid)),
                action_mask=selection_masks[uid],
                tag_gt=int(env.num_GT),
                packet_id=None,
            )
    def observe_hop(event):
        if routing_execution_summary is not None:
            routing_execution_summary.observe_hop(event,packet_engine)
        if routing_loop_diagnostics is not None:
            routing_loop_diagnostics.observe_hop_event(event)
        if delay_diagnostics is not None:
            delay_diagnostics.observe_hop_event(
                event, packet_engine=packet_engine
            )

    def observe_held_action(event):
        if routing_loop_diagnostics is not None:
            routing_loop_diagnostics.observe_held_action_packet(event)
        if delay_diagnostics is not None:
            delay_diagnostics.observe_held_action_packet(
                event, packet_engine=packet_engine, env=env
            )

    slot_result = packet_engine.serve_event_driven_slot(
        env,
        next_hops,
        current_time=env.current_time,
        generation_events=generation_events,
        observed_hol_by_sender=start_of_slot_hol_by_sender,
        observed_backlog_bits_by_sender={
            uid: float(backlog_before.get(uid, 0.0))
            for uid in routing_decision_uav_ids
        },
        routing_transition_ids_by_sender=routing_transition_ids,
        effective_masks_by_sender=applied_effective_masks,
        collect_first_gen_event_diagnostics=(
            first_gen_slot_service_observer
        ),
        stall_diagnostic_context=stall_diagnostic_context,
        uav_hop_observer=(
            observe_hop
            if routing_loop_diagnostics is not None or delay_diagnostics is not None or routing_execution_summary is not None
            else None
        ),
        held_action_packet_observer=(
            observe_held_action
            if routing_loop_diagnostics is not None or delay_diagnostics is not None
            else None
        ),
    )
    if routing_execution_summary is not None:
        routing_execution_summary.observe_slot_result(slot_result)
    if delay_diagnostics is not None:
        delay_diagnostics.observe_slot_result(
            env=env,
            packet_engine=packet_engine,
            slot_result=slot_result,
            end_time=float(current_time) + step_time,
        )
    if routing_slot_observer is not None:
        routing_slot_observer(
            first_gen_slot_service_record(
                slot_result,
                pre_slot_violations=pre_slot_violations,
                current_time=current_time,
                slot_seconds=step_time,
                preselected_actions_by_sender=next_hops,
            )
            if first_gen_slot_service_observer
            else state_rule_slot_service_record(
                slot_result,
                pre_slot_violations=pre_slot_violations,
                current_time=current_time,
            )
        )
    env.current_time = float(current_time) + step_time
    rate_step = None
    if rate_mode:
        counts = packet_engine.deadline_slot_qos_counts(current_time, env.current_time)
        rate_step = episode_rate_ledger.advance(
            absolute_slot, counts["violated_packets"], counts["eligible_packets"], terminal=done)
        if episode_rate_steps is not None:
            episode_rate_steps.append(rate_step)
    if routing_training_diagnostics is not None:
        routing_training_diagnostics.add_slot(
            slot_result["total_all_useful_bits"],
            slot_result["delivery_routing_reward"],
            slot_result["progress_routing_reward"],
            slot_result["total_routing_reward"],
        )
    for outcome in slot_result["outcomes"]:
        task_type = outcome["task_type"]
        if task_type not in violation_stats:
            continue
        if outcome["violated"]:
            violation_stats[task_type]["deadline_violated_packets"] += 1
        else:
            violation_stats[task_type]["timely_delivered_packets"] += 1
    if write_replay and rate_mode:
        for uid in routing_decision_uav_ids:
            row = dict(
                state=states[uid].copy(), action=int(next_hops.get(uid, uid)),
                reward=float(slot_result["total_routing_reward"]), done=bool(done),
                rate_signed_cost=rate_step.signed_c,
                rate_pre_V=rate_step.pre_V, rate_pre_N=rate_step.pre_N,
                rate_post_V=rate_step.post_V, rate_post_N=rate_step.post_N,
                sender_id=uid, slot_index=absolute_slot,
                action_mask=selection_masks[uid].copy(), tag_gt=int(env.num_GT),
                episode_id=int(getattr(packet_engine, "episode_rate_episode_id", -1)),
            )
            if done:
                # The terminal successor is never bootstrapped; its context is
                # nevertheless the observed post-slot count and current dual.
                terminal_state = append_routing_context(
                    states[uid][:-4], rate_step.post_V, rate_step.post_N,
                    ddqn.lambda_cost * ddqn.episode_rate_K_route, rate_context_scales, remaining_time=0.0)
                routing_buffer.add(**row, next_state=terminal_state,
                                   next_action_mask=selection_masks[uid])
            else:
                pending_routing_transitions[uid] = row
    if write_replay and not rate_mode:
        if routing_transition_ledger is not None:
            if packet_cost_attribution:
                for use in slot_result["packet_decision_uses"]:
                    routing_transition_ledger.attribute_packet(
                        use["packet_id"], use["transition_id"]
                    )
                # Outcomes are replayed after attribution so a packet that is
                # first affected and terminates in this same slot receives its
                # one terminal path cost.
                for outcome in slot_result["outcomes"]:
                    routing_transition_ledger.finalize_packet(
                        outcome["packet_id"], violated=outcome["violated"]
                    )
            for uid, transition_id in routing_transition_ids.items():
                routing_transition_ledger.set_reward(
                    transition_id, slot_result["reward_by_sender"][uid]
                )
            if done:
                routing_transition_ledger.finalize_causality(
                    {}, {}, action_masks={}, terminal=True
                )
            routing_transition_ledger.commit_ready(routing_buffer)
            immediate_next_states = None
        else:
            immediate_next_states = {}
            immediate_next_masks = {}
        if routing_transition_ledger is None and pending_routing_transitions is None:
            backlog_after = _active_backlog(packet_engine)
            next_physical_masks = {
                uid: env.get_routing_action_mask(uid).astype(bool)
                for uid in routing_decision_uav_ids
            }
            immediate_next_masks = packet_engine.get_policy_action_masks(
                env, next_physical_masks
            )
            physical_next_states = {
                uid: packet_engine.get_state_ta(
                    env,
                    uid,
                    backlog_bits=backlog_after,
                    action_mask=immediate_next_masks[uid],
                )
                for uid in routing_decision_uav_ids
            }
            immediate_next_states = {
                uid: apply_observation_strategy(
                    state, task_observation_mode, "routing"
                )
                for uid, state in physical_next_states.items()
            }
        for uid in routing_decision_uav_ids if routing_transition_ledger is None else ():
            next_hol = packet_engine.get_hol_packet(uid)
            transition_done = _routing_transition_done(done, next_hol)
            transition = {
                "state": states[uid].copy(),
                "action": int(next_hops.get(uid, uid)),
                "reward": float(slot_result["reward_by_sender"][uid]),
                "cost": float(slot_result["cost_by_sender"][uid]),
                "tag_gt": int(env.num_GT),
                "action_mask": selection_masks[uid].copy(),
            }
            if pending_routing_transitions is not None and not transition_done:
                if uid in pending_routing_transitions:
                    raise AssertionError("routing transition was staged twice")
                pending_routing_transitions[uid] = transition
            else:
                routing_buffer.add(
                    transition["state"],
                    transition["action"],
                    immediate_next_states.get(uid, transition["state"]),
                    transition["reward"],
                    transition["cost"],
                    transition_done,
                    tag_gt=transition["tag_gt"],
                    agent_id=uid,
                    action_mask=transition["action_mask"],
                    next_action_mask=immediate_next_masks.get(
                        uid, transition["action_mask"]
                    ),
                )
    selected_links = list(slot_result.get("active_links", []))
    return (
        # Movement and routing learning both use every complete GS delivery.
        # Deadline violations remain an independent Safe-DDQN cost signal.
        _movement_complete_useful_bits(slot_result),
        float(slot_result["total_routing_reward"]),
        len(next_hops),
        selected_links,
    )


def _movement_complete_useful_bits(slot_result):
    """Validate and return the slot numerator used by movement learning."""

    timely = float(slot_result["total_timely_useful_bits"])
    late = float(slot_result["total_late_useful_bits"])
    complete = float(slot_result["total_all_useful_bits"])
    if not np.isclose(
        complete,
        timely + late,
        rtol=1e-12,
        atol=max(1e-9, 32.0 * np.spacing(max(abs(complete), 1.0))),
    ):
        raise AssertionError("slot complete useful bits diverged from timely plus late")
    return complete


_VERIFY_ROUTING_RULE_RNG = np.random.default_rng(20261223)


def _verify_rule_next_hop(rule, uid, state, mask):
    """VERIFICATION-ONLY fixed next-hop rules over the legal set (action uid = WAIT, used only when forced).
    random   : uniform over legal forwarding actions
    greedy   : the GS when legal, otherwise the legal relay with the largest GS progress (ties: capacity)
    capacity : the legal forwarding action with the largest link capacity
    """
    from experiment_config import (
        ROUTING_ACTION_DIM, ROUTING_ACTION_FEATURE_GROUPS, ROUTING_NON_ACTION_FEATURE_DIM,
    )
    legal = np.asarray(mask, dtype=bool).copy()
    legal[int(uid)] = False
    options = np.flatnonzero(legal)
    if options.size == 0:
        return int(uid)
    if rule == "random":
        return int(_VERIFY_ROUTING_RULE_RNG.choice(options))
    width = ROUTING_ACTION_DIM
    base = ROUTING_NON_ACTION_FEATURE_DIM
    feature = lambda name: np.asarray(state, dtype=np.float64)[
        base + ROUTING_ACTION_FEATURE_GROUPS.index(name) * width:
        base + (ROUTING_ACTION_FEATURE_GROUPS.index(name) + 1) * width]
    capacity = feature("link_capacity")
    if rule == "capacity":
        return int(options[np.argmax(capacity[options])])
    if rule == "greedy":
        if legal[ROUTING_ACTION_DIM - 1]:
            return int(ROUTING_ACTION_DIM - 1)
        progress = feature("gs_progress_norm")
        return int(options[np.lexsort((-capacity[options], -progress[options]))[0]])
    raise ValueError(f"unknown UAV_VERIFY_EVAL_ROUTING rule: {rule}")


def _select_routing_actions(
    ddqn,
    states,
    routing_masks,
    epsilon,
    *,
    exploration_prior=None,
    exploration_guidance_kind=None,
    exploration_prior_weight=0.8,
    zero_prior_mass_callback=None,
    return_diagnostics=False,
    return_selection_context=False,
    capture_diagnostics=False,
    mutual_next_hop_guard=False,
    slot_index=None,
    routing_action_override=None,
):
    """Select one action per UAV, optionally with the evaluation-only guard."""

    from mutual_next_hop_guard import (
        MUTUAL_NEXT_HOP_GUARD_FINGERPRINT,
        MUTUAL_NEXT_HOP_GUARD_VERSION,
        actual_selection_mask,
        assert_no_mutual_next_hops,
        forwarding_candidate_count,
        guarded_effective_mask,
        normalize_mutual_next_hop_guard,
        rotating_priority,
    )

    guard_enabled = normalize_mutual_next_hop_guard(mutual_next_hop_guard)
    uav_ids = tuple(sorted(int(uid) for uid in states))
    if not uav_ids:
        raise ValueError("routing action selection requires at least one UAV")
    if guard_enabled and uav_ids != tuple(range(len(uav_ids))):
        raise ValueError("routing UAV ids must be contiguous from zero")
    if guard_enabled and slot_index is None:
        raise ValueError("mutual next-hop guard requires the simulation slot index")

    original_masks = {
        uid: np.asarray(routing_masks[uid], dtype=bool).copy() for uid in uav_ids
    }
    actions = {}
    diagnostics = {}
    applied_masks = {}
    selection_masks = {}
    per_uav_context = {}
    selection_order = []

    def select_one(uid, mask):
        # VERIFICATION-ONLY (evaluation launcher sets UAV_VERIFY_EVAL_ROUTING): replace the learned next-hop
        # choice by a fixed rule over the same legal set, to measure what the learned routing adds.
        rule = os.environ.get("UAV_VERIFY_EVAL_ROUTING")
        if rule:
            return _verify_rule_next_hop(rule, uid, states[uid], mask), {
                "decision_branch": f"verify_rule_{rule}",
                "zero_legal_prior_mass_fallback": False,
                "exploration_distribution": None,
            }
        if exploration_prior is None:
            selection_kwargs = dict(
                state=states[uid],
                uav_id=uid,
                mask=mask,
                visited_nodes=None,
                epsilon=epsilon,
                logits_noise_std=0.0,
            )
            if capture_diagnostics:
                selection_kwargs["return_diagnostics"] = True
            selected = ddqn.select_action(
                **selection_kwargs
            )
            if capture_diagnostics:
                action, detail = selected
                return int(action), detail
            else:
                return int(selected), {
                    "decision_branch": "unknown_legacy_selection",
                    "zero_legal_prior_mass_fallback": False,
                    "exploration_distribution": None,
                }
        prior_kwargs = dict(
            visited_nodes=None,
            epsilon=epsilon,
            logits_noise_std=0.0,
            exploration_prior=np.asarray(exploration_prior)[uid],
            zero_prior_mass_callback=zero_prior_mass_callback,
            return_diagnostics=True,
        )
        if not np.isclose(float(exploration_prior_weight), 0.8):
            prior_kwargs["exploration_prior_weight"] = float(
                exploration_prior_weight
            )
        action, detail = ddqn.select_action(states[uid], uid, mask, **prior_kwargs)
        if exploration_guidance_kind == "routing_weights":
            raw_row = np.asarray(exploration_prior, dtype=np.float64)[uid]
            whole_zero = not bool(np.any(raw_row > 0.0))
            forwarding_mask = np.asarray(mask, dtype=bool).copy()
            forwarding_mask[int(uid)] = False
            forced_wait = not bool(forwarding_mask.any())
            if forced_wait:
                if int(action) != int(uid):
                    raise AssertionError("forced WAIT must select the sender action")
                detail["decision_branch"] = "forced_wait_no_legal_forwarding_action"
                detail["zero_legal_prior_mass_fallback"] = False
                detail["exploration_distribution"] = None
            zero_legal = bool(
                detail.get("zero_legal_prior_mass_fallback", False)
            ) and not forced_wait
            detail["routing_weights_applied"] = bool(
                not forced_wait
                and not zero_legal
                and detail.get("decision_branch") == "epsilon_exploration"
            )
            detail["routing_weight_row_all_zero"] = whole_zero
            detail["routing_weight_row_positive"] = not whole_zero
            detail["zero_legal_routing_weight_after_mask"] = bool(
                zero_legal and not whole_zero
            )
            detail["routing_weight_uniform_fallback_used"] = zero_legal
            detail["routing_weight_uniform_fallback_reason"] = (
                "all_weights_zero"
                if zero_legal and whole_zero
                else "legal_weights_zero_after_mask"
                if zero_legal
                else None
            )
        return int(action), detail

    remaining = set(uav_ids)
    while remaining:
        candidates = {}
        for uid in remaining:
            if guard_enabled:
                working_mask, excluded = guarded_effective_mask(
                    original_masks[uid], uid, actions
                )
            else:
                working_mask = original_masks[uid].copy()
                excluded = ()
            candidates[uid] = (
                forwarding_candidate_count(working_mask, uid),
                working_mask,
                excluded,
            )

        if guard_enabled:
            uid = min(
                remaining,
                key=lambda value: (
                    candidates[value][0],
                    rotating_priority(value, slot_index, len(uav_ids)),
                ),
            )
        else:
            uid = min(remaining)
        filtered_count, working_mask, excluded = candidates[uid]
        original_count = forwarding_candidate_count(original_masks[uid], uid)
        formal_mask = (
            actual_selection_mask(working_mask, uid)
            if 0 <= int(uid) < len(working_mask) - 1
            else working_mask.copy()
        )
        guard_forced_wait = bool(
            guard_enabled and original_count > 0 and filtered_count == 0
        )
        if guard_enabled and filtered_count == 0:
            action = int(uid)
            detail = {
                "decision_branch": "guard_induced_forced_wait"
                if guard_forced_wait
                else "forced_wait_no_legal_forwarding_action",
                "zero_legal_prior_mass_fallback": False,
                "exploration_distribution": None,
            }
        else:
            action, detail = select_one(uid, working_mask)
        override = routing_action_override or getattr(ddqn, "diagnostic_routing_action_override", None)
        if override is not None:
            replacement = override(uid=uid, slot_index=slot_index,
                                   state=states[uid].copy(), mask=formal_mask.copy(),
                                   selected_action=int(action), selected_prefix=dict(actions))
            if replacement is not None:
                action = int(replacement)
                detail = dict(detail, decision_branch="fixed_calibration_candidate")
        if not bool(formal_mask[int(action)]):
            raise AssertionError(
                f"routing policy selected illegal action {action} for UAV {uid}"
            )

        actions[uid] = int(action)
        diagnostics[uid] = detail
        applied_masks[uid] = working_mask.copy()
        selection_masks[uid] = formal_mask.copy()
        selection_order.append(uid)
        per_uav_context[uid] = {
            "selection_order_index": len(selection_order) - 1,
            "original_non_wait_candidate_count": int(original_count),
            "filtered_non_wait_candidate_count": int(filtered_count),
            "excluded_candidates_by_selected_uav": [int(value) for value in excluded],
            "guard_induced_forced_wait": guard_forced_wait,
            "originally_no_forwarding_candidate": bool(original_count == 0),
        }
        remaining.remove(uid)

    if guard_enabled:
        assert_no_mutual_next_hops(actions, len(uav_ids))
    context = {
        "mutual_next_hop_guard": bool(guard_enabled),
        "strategy_version": MUTUAL_NEXT_HOP_GUARD_VERSION if guard_enabled else None,
        "strategy_fingerprint": (
            MUTUAL_NEXT_HOP_GUARD_FINGERPRINT if guard_enabled else None
        ),
        "rotation_start_uav_id": (
            int(slot_index) % len(uav_ids) if guard_enabled else None
        ),
        "selection_order": [int(uid) for uid in selection_order],
        "per_uav": per_uav_context,
        "applied_effective_masks": applied_masks,
        "selection_masks": selection_masks,
    }
    if return_diagnostics and return_selection_context:
        return actions, diagnostics, context
    if return_diagnostics:
        return actions, diagnostics
    if return_selection_context:
        return actions, context
    return actions


def _mark_search_observations(
    env,
    *,
    search_diagnostics_sink=None,
    search_diagnostics_context=None,
    diagnostics_visited_before=None,
    effective_visit_interval_index=None,
    transition_visited_snapshot=None,
    observation_time_seconds=None,
):
    diagnostics_enabled = search_diagnostics_sink is not None
    if diagnostics_enabled and not isinstance(search_diagnostics_context, dict):
        raise ValueError("Search diagnostics require interval context")

    def emit_diagnostics(visited_before, transitions, search_ids):
        if not diagnostics_enabled:
            return
        final_positions = {
            uav_id: env.uav_dict[uav_id].get_position()
            for uav_id in search_ids
        }
        record = build_search_diagnostics_record(
            method_id=search_diagnostics_context["method_id"],
            scenario_id=search_diagnostics_context["scenario_id"],
            episode_index=search_diagnostics_context["episode_index"],
            interval_index=search_diagnostics_context["interval_index"],
            time_seconds=search_diagnostics_context["time_seconds"],
            visited_before=visited_before,
            visited_after=env.visited_bitmap,
            discovered_roi_ids_before=search_diagnostics_context[
                "discovered_roi_ids_before"
            ],
            discovered_roi_ids_after=(
                int(gt.id) for gt in env.gts if bool(gt.is_found)
            ),
            search_uav_ids=search_ids,
            footprint_transitions=transitions,
            footprint_transition_batches=search_diagnostics_context.get(
                "footprint_transition_batches", ()
            ),
            interval_initial_positions=search_diagnostics_context[
                "interval_initial_positions"
            ],
            interval_final_positions=final_positions,
        )
        search_diagnostics_sink(record)

    if getattr(env, "_search_phase_over", False):
        emit_diagnostics(env.visited_bitmap, (), ())
        return ()
    search_uav_ids = [
        uav_id
        for uav_id in range(env.num_UAV)
        if env.is_search_contributor(uav_id)
    ]
    if not search_uav_ids:
        emit_diagnostics(env.visited_bitmap, (), ())
        return ()
    visited_precommit = env.visited_bitmap.copy()
    footprints = {uid: env.search_footprint(uid) for uid in search_uav_ids}
    # One frozen continuous footprint drives discovery and bitmap sampling.
    for uav_id in search_uav_ids:
        env.update_visited_grid(
            uav_id,
            footprint=footprints[uav_id],
            observation_time_seconds=observation_time_seconds,
        )
    search_uav_ids = frozenset(search_uav_ids)
    # Non-contributors (FOV and FOV+COM) carry an empty Search footprint sample.
    transitions = tuple(
        env.mark_search_coverage(
            uav_id,
            visited_snapshot=(
                visited_precommit
                if transition_visited_snapshot is None
                else transition_visited_snapshot
            ),
            commit=False,
            coverage_contributor=uav_id in search_uav_ids,
            footprint=footprints.get(uav_id),
        )
        for uav_id in range(env.num_UAV)
    )
    if effective_visit_interval_index is not None:
        env.search_path_manager.record_effective_visits(
            transitions,
            visited_precommit,
            effective_visit_interval_index,
        )
    # Atomically commit the Search coverage contributors' union after every
    # participant's raw observation has been frozen.
    committed = env.visited_bitmap.copy()
    for transition in transitions:
        if not transition.coverage_contributor:
            continue
        if transition.current_footprint is None:
            continue
        bx_min, bx_max, by_min, by_max = transition.current_footprint
        committed[bx_min : bx_max + 1, by_min : by_max + 1] = True
    env.visited_bitmap[:, :] = committed
    diagnostics_before = (
        visited_precommit
        if diagnostics_visited_before is None
        else np.asarray(diagnostics_visited_before, dtype=bool)
    )
    emit_diagnostics(diagnostics_before, transitions, search_uav_ids)
    return transitions


def _dinkelbach_update(delivered_mbits, total_energy, previous_lambda):
    delivered_mbits = float(delivered_mbits)
    total_energy = float(total_energy)
    previous_lambda = float(previous_lambda)
    if (
        not np.isfinite(delivered_mbits)
        or not np.isfinite(total_energy)
        or total_energy <= 0.0
    ):
        return float(previous_lambda)
    ratio = delivered_mbits / total_energy
    return float(ratio) if np.isfinite(ratio) else float(previous_lambda)


def terminal_ratio_objective(
    reward_mode,
    done,
    cumulative_delivered_mbits,
    cumulative_energy_j,
):
    """Return the direct-ratio objective only on an episode's terminal step."""

    if reward_mode not in {"dinkelbach", "ratio"}:
        raise ValueError(f"unsupported reward mode: {reward_mode}")
    if reward_mode != "ratio" or not done:
        return 0.0
    # safe_energy_efficiency is an evaluation Mbit/J metric.  The learning
    # objective is explicitly bit/J and therefore converts its numerator.
    return safe_energy_efficiency(
        cumulative_delivered_mbits,
        cumulative_energy_j,
    ) * 1e6


def _interval_reward(
    delivered_mbits,
    energy,
    current_lambda,
    constraint_penalties,
    reward_mode="dinkelbach",
    task_potential_enabled=True,
    c10_penalty_enabled=False,
    ratio_objective_reward=0.0,
    td3_delay_cost_enabled=False,
    deadline_violated_count=0,
    mu_delay=0.0,
    delay_cost_scale_packets=1.0,
    rate_signed_cost=None,
    episode_rate_K=None,
):
    if reward_mode == "dinkelbach":
        objective = float(delivered_mbits) - float(current_lambda) * float(energy)
    elif reward_mode == "ratio":
        objective = float(ratio_objective_reward)
        if not np.isfinite(objective):
            objective = 0.0
    else:
        raise ValueError(f"unsupported reward mode: {reward_mode}")
    penalty = _movement_constraint_penalty_total(
        constraint_penalties,
        task_potential_enabled=task_potential_enabled,
        c10_penalty_enabled=c10_penalty_enabled,
    )
    delay_cost = 0.0
    if rate_signed_cost is not None:
        if episode_rate_K is None or not np.isfinite(episode_rate_K) or episode_rate_K <= 0:
            raise ValueError("episode-rate reward requires positive K")
        if not np.isfinite(rate_signed_cost) or not np.isfinite(mu_delay) or mu_delay < 0:
            raise ValueError("episode-rate reward requires finite signed cost and nonnegative mu")
        delay_cost = float(mu_delay) * float(episode_rate_K) * float(rate_signed_cost)
    elif td3_delay_cost_enabled:
        scale = float(delay_cost_scale_packets)
        multiplier = float(mu_delay)
        violated = int(deadline_violated_count)
        if scale <= 0.0 or not np.isfinite(scale):
            raise ValueError("delay_cost_scale_packets must be positive")
        if multiplier < 0.0 or not np.isfinite(multiplier):
            raise ValueError("mu_delay must be finite and non-negative")
        if violated < 0:
            raise ValueError("deadline_violated_count must be non-negative")
        delay_cost = multiplier * (violated / scale)
    return float(objective - penalty - delay_cost)


def _movement_constraint_penalty_total(
    constraint_penalties,
    *,
    task_potential_enabled=True,
    c10_penalty_enabled=False,
):
    if not task_potential_enabled:
        return 0.0
    total = (
        MOVEMENT_CONSTRAINT_WEIGHT_C9
        * float(constraint_penalties["c9_penalty_mean"])
        + MOVEMENT_CONSTRAINT_WEIGHT_COM
        * float(constraint_penalties["com_range_penalty_mean"])
    )
    if c10_penalty_enabled:
        total += MOVEMENT_CONSTRAINT_WEIGHT_C10 * float(
            constraint_penalties["c10_penalty_mean"]
        )
    return float(total)


def _llm_reward_contribution(llm_extra_reward, llm_runtime):
    """Return the actual beta and weighted LLM reward added to movement reward."""

    if llm_runtime is None:
        return 0.0, 0.0
    beta = float(llm_runtime.beta)
    raw = float(llm_extra_reward)
    weighted = beta * raw
    if not np.isfinite(beta) or not np.isfinite(raw) or not np.isfinite(weighted):
        raise ValueError("LLM reward beta, raw reward, and contribution must be finite")
    return beta, float(weighted)


def _is_checkpoint_episode(completed_episode, total_episodes, every):
    return int(completed_episode) in checkpoint_episode_schedule(
        total_episodes, every
    )


def _append_lambda_history(
    lambda_used_log,
    lambda_after_episode_log,
    *,
    lambda_used,
    lambda_after_episode,
    dinkelbach_active=True,
):
    if dinkelbach_active:
        lambda_used_log.append(float(lambda_used))
        lambda_after_episode_log.append(float(lambda_after_episode))
    else:
        lambda_used_log.append(None)
        lambda_after_episode_log.append(None)


def _inactive_dinkelbach_event(episode):
    """Compatibility row for the legacy history schema; never updates lambda."""

    return {
        "dinkelbach_lambda_used": None,
        "dinkelbach_lambda_after_episode": None,
        "dinkelbach_lambda_updated": False,
        "dinkelbach_update_status": "disabled_for_reward_mode",
        "dinkelbach_block_index": None,
        "dinkelbach_block_episode": None,
        "dinkelbach_block_complete_mbits_so_far": None,
        "dinkelbach_block_energy_joules_so_far": None,
        "dinkelbach_block_completed": False,
    }


def _legacy_training_frame(
    *,
    initial_log_length,
    reward_log,
    delivered_log,
    energy_log,
    lambda_used_log,
    lambda_after_episode_log,
):
    lengths = {
        len(reward_log),
        len(delivered_log),
        len(energy_log),
        len(lambda_used_log),
        len(lambda_after_episode_log),
    }
    if len(lengths) != 1:
        raise RuntimeError("legacy training logs have inconsistent lengths")
    return pd.DataFrame(
        {
            "episode": np.arange(initial_log_length, len(reward_log)),
            "reward": reward_log[initial_log_length:],
            "delivered_mbits": delivered_log[initial_log_length:],
            "mobility_energy": energy_log[initial_log_length:],
            "lambda_used": lambda_used_log[initial_log_length:],
            "lambda_after_episode": lambda_after_episode_log[
                initial_log_length:
            ],
        }
    )


def _full_training_state(
    *,
    episode,
    dinkelbach_state,
    reward_log,
    delivered_log,
    energy_log,
    lambda_used_log,
    lambda_after_episode_log,
    total_joint_transitions,
    routing_slots_executed,
    td3_noise_log,
    routing_epsilon_log,
    warmup_joint_transitions,
    training_history_rows,
    dinkelbach_active=True,
    lambda_cost_used_log=None,
    lambda_cost_after_episode_log=None,
    mu_delay_used_log=None,
    mu_delay_after_episode_log=None,
    td3_delay_cost_state=None,
    fov_ema_state=None,
    sr_route_state=None,
    routing_lifecycle_state=None,
    exploration_state,
    named_rng_state=None,
    channel_lifecycle_state=None,
    routing_transition_state=None,
    packet_engine_state=None,
    llm_explorer_state=None,
    movement_training_lifecycle=None,
    routing_cost_audit_state=None,
    episode_rate_global_state=None,
):
    completed_episode_count = int(episode) + 1
    if lambda_cost_used_log is None:
        lambda_cost_used_log = [0.0] * completed_episode_count
    if lambda_cost_after_episode_log is None:
        lambda_cost_after_episode_log = [0.0] * completed_episode_count
    if mu_delay_used_log is None:
        mu_delay_used_log = [0.0] * completed_episode_count
    if mu_delay_after_episode_log is None:
        mu_delay_after_episode_log = [0.0] * completed_episode_count
    if td3_delay_cost_state is None:
        td3_delay_cost_state = {
            "contract_version": TD3_DELAY_COST_CONTRACT_VERSION,
            "enabled": False,
            "target_probability": TD3_DELAY_COST_TARGET_PROBABILITY,
            "cost_scale_packets": TD3_DELAY_COST_SCALE_PACKETS,
            "eta_delay": TD3_DELAY_COST_ETA,
            "current_mu_delay": 0.0,
            "update_count": 0,
            "skipped_update_count": 0,
            "last_update_status": "disabled_legacy_helper_default",
        }
    if fov_ema_state is None:
        fov_ema_state = {
            "lifecycle_version": FOV_EMA_LIFECYCLE_VERSION,
            "values": {},
            "initialized_uav_ids": [],
            "previous_footprints": {},
            "transition_marker": None,
            "footprint_transition_marker": None,
            "update_count": 0,
        }
    if sr_route_state is None:
        sr_route_state = {
            "lifecycle_version": SR_ROUTE_LIFECYCLE_VERSION,
            "teams": [],
            "trajectory": {},
            "checkpoint_scope": "episode_boundary_terminal_snapshot",
            "mid_episode_checkpoint_supported": False,
        }
    if routing_transition_state is None:
        routing_transition_state = RoutingTransitionLedger().state_dict()
    if packet_engine_state is None:
        packet_engine_state = {
            "schema_version": PACKET_ENGINE_CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_scope": "episode_boundary_terminal_snapshot",
            "mid_episode_checkpoint_supported": False,
            "next_packet_id": 0,
            "active_packets": [],
            "inject_buffer": {},
            "generation_clocks": {},
            "source_buffer": {},
            "uav_queue_packet_ids": {
                str(uid): [] for uid in range(NUM_UAV)
            },
            "sr_queue_packet_ids": {},
            "com_session_state": {
                "lifecycle_version": COM_SESSION_LIFECYCLE_VERSION,
                "sessions": {},
            },
            "generated_packet_counts": {"FOV": 0, "COM": 0},
            "eligible_packet_counts": {"FOV": 0, "COM": 0},
            "raw_final_hop_bits": 0.0,
            "timely_goodput_bits": 0.0,
            "fov_generated_raw_bits": 0.0,
            "fov_timely_delivered_raw_bits": 0.0,
            "fov_timely_useful_bits": 0.0,
            "fov_capture_coverage_sum": 0.0,
            "fov_capture_coverage_count": 0,
            "fov_zero_coverage_packet_count": 0,
            "com_timely_delivered_bits": 0.0,
            "total_timely_useful_bits": 0.0,
            "system_eligible_packets": 0,
            "system_violated_packets": 0,
            "routing_stage_eligible_packet_counts": {"FOV": 0, "COM": 0},
            "routing_stage_violation_counts": {"FOV": 0, "COM": 0},
            "routing_stage_eligible_packets": 0,
            "routing_stage_violated_packets": 0,
            "routing_immediate_cost_sum": 0.0,
            "pre_routing_violation_count": 0,
        }
    movement_post_warmup = max(
        int(total_joint_transitions) - int(warmup_joint_transitions), 0
    )
    return {
        "completed_episode_index": int(episode),
        "next_episode_index": int(episode) + 1,
        "full_resume_logging_schema_version": (
            FULL_RESUME_LOGGING_SCHEMA_VERSION
        ),
        **(
            dinkelbach_state.training_state()
            if dinkelbach_active
            else {"dinkelbach_active": False}
        ),
        "reward_log": list(reward_log),
        "delivered_log": list(delivered_log),
        "energy_log": list(energy_log),
        "lambda_used_log": list(lambda_used_log),
        "lambda_after_episode_log": list(lambda_after_episode_log),
        "total_joint_transitions": int(total_joint_transitions),
        "global_routing_slot": int(routing_slots_executed),
        "td3_post_warmup_transition": movement_post_warmup,
        "movement_post_warmup_transition_count": movement_post_warmup,
        "ddqn_schedule_slot": (
            int(routing_lifecycle_state["routing_global_slot_count"])
            if routing_lifecycle_state is not None
            else 0
        ),
        "routing_lifecycle_state": copy.deepcopy(routing_lifecycle_state),
        **(
            copy.deepcopy(routing_lifecycle_state)
            if routing_lifecycle_state is not None
            else {}
        ),
        **copy.deepcopy(exploration_state),
        "routing_epsilon_decay_start_slot": (
            routing_lifecycle_state["routing_epsilon_decay_start_slot"]
            if routing_lifecycle_state is not None
            else None
        ),
        "td3_noise_log": list(td3_noise_log),
        "movement_noise_log": list(td3_noise_log),
        "routing_epsilon_log": list(routing_epsilon_log),
        "lambda_cost_used_log": list(lambda_cost_used_log),
        "lambda_cost_after_episode_log": list(
            lambda_cost_after_episode_log
        ),
        "mu_delay_used_log": list(mu_delay_used_log),
        "mu_delay_after_episode_log": list(mu_delay_after_episode_log),
        "td3_delay_cost_state": copy.deepcopy(td3_delay_cost_state),
        "fov_ema_state": copy.deepcopy(fov_ema_state),
        "sr_route_state": copy.deepcopy(sr_route_state),
        "training_history_rows": list(training_history_rows),
        "named_rng_state": copy.deepcopy(named_rng_state),
        "channel_lifecycle_state": copy.deepcopy(channel_lifecycle_state),
        "routing_transition_state": copy.deepcopy(routing_transition_state),
        "packet_engine_state": copy.deepcopy(packet_engine_state),
        **({"episode_rate_global_state": copy.deepcopy(episode_rate_global_state)}
           if episode_rate_global_state is not None else {}),
        **({"movement_training_lifecycle": copy.deepcopy(movement_training_lifecycle)}
           if movement_training_lifecycle is not None else {}),
        **({"routing_cost_audit_state": copy.deepcopy(routing_cost_audit_state)}
           if routing_cost_audit_state is not None else {}),
        **(
            {"llm_explorer_state": copy.deepcopy(llm_explorer_state)}
            if llm_explorer_state is not None
            else {}
        ),
    }


def _experiment_identity(
    method_spec,
    scenario_manifest,
    training_seed,
    config,
    *,
    evaluation=False,
    formal_evaluation=False,
    rng_contract_metadata=None,
):
    comparison = comparison_method_configuration(method_spec, config)
    resolved_exploration = exploration_schedule_configuration(config, method_spec)
    return {
        "method_id": method_spec.method_id,
        "method_spec": method_spec.to_dict(),
        "method_spec_fingerprint": method_spec.fingerprint,
        "manifest_hash": (
            scenario_manifest.content_hash
            if scenario_manifest is not None
            else None
        ),
        "manifest_split": (
            scenario_manifest.split if scenario_manifest is not None else None
        ),
        "manifest_generation_profile": (
            scenario_manifest.generation_profile
            if scenario_manifest is not None
            else None
        ),
        "training_seed": (
            int(training_seed) if training_seed is not None else None
        ),
        "training_episode_count": (
            None if evaluation else int(config.total_episodes)
        ),
        "evaluation_episode_count": (
            int(config.total_episodes) if evaluation else None
        ),
        "formal_evaluation": bool(formal_evaluation) if evaluation else False,
        "packet_deadline_policy": PACKET_DEADLINE_POLICY_CONTINUE,
        "primary_energy_efficiency_definition_id": COMPLETE_EE_DEFINITION,
        "episode_horizon_seconds": int(config.episode_seconds),
        "movement_interval_seconds": MOVEMENT_INTERVAL_SECONDS,
        "routing_slot_seconds": float(config.routing_slot_seconds),
        "num_uav": NUM_UAV,
        "collect_packet_outcomes": bool(config.collect_packet_outcomes),
        "packet_outcome_artifact_mode": config.packet_outcome_artifact_mode,
        "packet_outcome_collection_limit": int(
            config.packet_outcome_collection_limit
        ),
        "packet_outcome_artifact_schema_version": (
            PACKET_OUTCOME_ARTIFACT_SCHEMA_VERSION
            if config.packet_outcome_artifact_mode
            != PACKET_OUTCOME_MODE_DISABLED
            else None
        ),
        "packet_routing_diagnostic_contract_version": (
            PACKET_ROUTING_DIAGNOSTIC_CONTRACT_VERSION
            if config.packet_outcome_artifact_mode
            != PACKET_OUTCOME_MODE_DISABLED
            else None
        ),
        **{
            field: (
                definition
                if config.packet_outcome_artifact_mode
                != PACKET_OUTCOME_MODE_DISABLED
                else None
            )
            for field, definition in PACKET_ROUTING_DIAGNOSTIC_DEFINITIONS.items()
        },
        "routing_slots_per_episode": resolved_exploration[
            "routing_slots_per_episode"
        ],
        "git_sha": _git_commit_sha(),
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "rng_contract_version": RNG_CONTRACT_VERSION,
        "rng_contract": copy.deepcopy(rng_contract_metadata),
        "movement_agent": method_spec.agent,
        "movement_state_feature_schema": movement_state_feature_schema(),
        "movement_agent_configuration": movement_agent_configuration(
            method_spec, config
        ),
        "routing_agent_configuration": routing_agent_configuration(
            method_spec, config
        ),
        "exploration_schedule_configuration": resolved_exploration,
        "reward_mode": method_spec.reward_mode,
        "goodput_metric_metadata": {
            "timely_goodput_bits": {
                "unit": "bit",
                "definition": "alias of total_timely_useful_bits",
            },
            "total_timely_useful_bits": {
                "unit": "bit",
                "definition": (
                    "timely FOV physical size times capture-time coverage "
                    "plus timely COM physical size"
                ),
            },
            "total_late_useful_bits": {
                "unit": "bit",
                "definition": "late complete FOV/COM useful bits delivered to GS",
            },
            "total_all_useful_bits": {
                "unit": "bit",
                "definition": "timely plus late complete useful bits delivered to GS",
            },
            "fov_generated_raw_bits": {"unit": "bit"},
            "fov_timely_delivered_raw_bits": {"unit": "bit"},
            "fov_timely_useful_bits": {"unit": "bit"},
            "fov_mean_capture_coverage": {
                "unit": "ratio",
                "missing_when": "no generated FOV packets",
            },
            "fov_zero_coverage_packet_count": {"unit": "packet"},
            "com_timely_delivered_bits": {"unit": "bit"},
            "coverage_snapshot_timing": "FOV packet generation/capture time",
            "physical_packet_service_weighted_by_coverage": False,
        },
        "movement_objective_definition": (
            {
                "objective_unit": "bit_per_j",
                "numerator": "sum of episode complete useful bits",
                "denominator": "sum of episode mobility energy joules",
                "semantics": "terminal-only ratio of sums",
            }
            if method_spec.reward_mode == "ratio"
            else {
                "objective_unit": "Mbit_minus_lambda_Mbit_per_J_times_J",
                "numerator": "complete useful Mbit",
                "semantics": "Dinkelbach residual",
            }
        ),
        "task_potential_enabled": bool(method_spec.task_potential_enabled),
        **comparison,
        "masked_state_fields": (
            masked_observation_metadata()
            if method_spec.task_observation == "masked"
            else None
        ),
        **(
            dinkelbach_config_metadata(config)
            if method_spec.uses_dinkelbach
            else {"dinkelbach_active": False}
        ),
    }


def _evaluation_runtime_provenance(
    method_spec,
    scenario_manifest,
    config,
    resolved_evaluation,
    routing_lifecycle,
    ddqn,
    evaluation_git_sha,
):
    evaluation_width = int(resolved_evaluation["environment_width_m"])
    evaluation_height = int(resolved_evaluation["environment_height_m"])
    zero_shot_environment_shift = (
        evaluation_width != int(ENVIRONMENT_WIDTH_M)
        or evaluation_height != int(ENVIRONMENT_HEIGHT_M)
    )
    training_horizon = int(FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"])
    evaluation_horizon = int(config.episode_seconds)
    zero_shot_horizon_shift = evaluation_horizon != training_horizon
    environment_shift_types = [
        name
        for name, active in (
            ("map_size", zero_shot_environment_shift),
            ("episode_horizon", zero_shot_horizon_shift),
        )
        if active
    ]
    return {
        "evaluation_episode_count": int(config.total_episodes),
        "evaluation_git_sha": str(evaluation_git_sha),
        "resolved_evaluation_config": {
            "method_id": method_spec.method_id,
            "method_spec": method_spec.to_dict(),
            "evaluation_episode_count": int(config.total_episodes),
            "evaluation_seed": (
                int(config.random_seed)
                if config.random_seed is not None
                else None
            ),
            "evaluation_manifest_hash": (
                scenario_manifest.content_hash
                if scenario_manifest is not None
                else None
            ),
            "evaluation_manifest_split": (
                scenario_manifest.split
                if scenario_manifest is not None
                else None
            ),
            "episode_horizon_seconds": float(config.episode_seconds),
            "training_episode_horizon_s": training_horizon,
            "evaluation_episode_horizon_s": evaluation_horizon,
            "zero_shot_horizon_shift": zero_shot_horizon_shift,
            "environment_shift_types": environment_shift_types,
            "remaining_time_normalization_horizon_s": evaluation_horizon,
            "remaining_time_normalization": "current_evaluation_episode_horizon",
            "episode_horizon_seconds_observed_by_policy": bool(
                method_spec.llm_enabled
            ),
            "remaining_time_definition": (
                "(evaluation_horizon_s - elapsed_s) / evaluation_horizon_s"
            ),
            "movement_transition_count": evaluation_horizon,
            "routing_slot_count": evaluation_horizon * MOVEMENT_CONTROL_INTERVAL,
            "movement_interval_seconds": MOVEMENT_INTERVAL_SECONDS,
            "routing_slot_seconds": float(config.routing_slot_seconds),
            "evaluation_overrides": copy.deepcopy(resolved_evaluation),
            "learning_state_frozen": True,
            "training_environment_width_m": int(ENVIRONMENT_WIDTH_M),
            "training_environment_height_m": int(ENVIRONMENT_HEIGHT_M),
            "evaluation_environment_width_m": evaluation_width,
            "evaluation_environment_height_m": evaluation_height,
            "zero_shot_environment_shift": zero_shot_environment_shift,
            "environment_shift_type": (
                environment_shift_types[0] if environment_shift_types else None
            ),
            "new_training_started": False,
            "environment_size_observed_by_policy": bool(method_spec.llm_enabled),
            "coordinate_normalization": "current_environment_width_height",
        },
        "routing_lifecycle": (
            routing_lifecycle.state_dict()
            if routing_lifecycle is not None
            else None
        ),
        "lambda_cost_source": (
            "checkpoint_frozen"
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_constraint_state": (
            ddqn.constraint_state()
            if method_spec.routing == "safe_ddqn"
            else None
        ),
    }


def _evaluation_provenance_aliases(checkpoint_training, evaluation_runtime):
    if not isinstance(evaluation_runtime, dict):
        raise ValueError("evaluation runtime provenance is required")
    lifecycle = (
        checkpoint_training.get("routing_lifecycle")
        if checkpoint_training is not None
        else None
    )
    return {
        "training_episode_count": (
            int(checkpoint_training["training_episode_count"])
            if checkpoint_training is not None
            else None
        ),
        "evaluation_episode_count": int(
            evaluation_runtime["evaluation_episode_count"]
        ),
        "checkpoint_training_episode_count": (
            int(checkpoint_training["training_episode_count"])
            if checkpoint_training is not None
            else None
        ),
        "checkpoint_training_git_sha": (
            checkpoint_training["training_git_sha"]
            if checkpoint_training is not None
            else None
        ),
        "evaluation_git_sha": evaluation_runtime["evaluation_git_sha"],
        "routing_optimizer_update_count": (
            int(lifecycle["routing_optimizer_update_count"])
            if lifecycle is not None
            else 0
        ),
        "routing_target_update_count": (
            int(lifecycle["routing_target_update_count"])
            if lifecycle is not None
            else 0
        ),
        "routing_epsilon_decay_start_slot": (
            lifecycle["routing_epsilon_decay_start_slot"]
            if lifecycle is not None
            else None
        ),
    }


def _evaluation_state_snapshot(
    movement_agent,
    ddqn,
    joint_replay,
    routing_replay,
    dinkelbach_state,
    schedule_counters=None,
):
    """Copy all learning state that evaluation is forbidden to mutate."""

    def replay_snapshot(replay, fields):
        if replay is None:
            return None
        size = int(replay.size)
        if getattr(replay, "delay_cost_mode", None) == "episode_rate_global":
            fields = replay.all_fields
        snapshot = {
            "size": size,
            "ptr": int(replay.ptr),
            "fields": {
                field: np.asarray(getattr(replay, field))[
                    : (
                        int(getattr(replay, "path_cost_size", 0))
                        if field.startswith("path_cost_")
                        else size
                    )
                ].copy()
                for field in fields
            },
        }
        if hasattr(replay, "path_cost_size"):
            snapshot.update(
                path_cost_size=int(replay.path_cost_size),
                path_cost_ptr=int(replay.path_cost_ptr),
                path_cost_total_added=int(replay.path_cost_total_added),
            )
        if hasattr(replay, "n_step_buffer"):
            snapshot["n_step_buffer"] = copy.deepcopy(replay.n_step_buffer)
        return snapshot

    kind = movement_agent.agent_kind
    online = {}
    targets = {}
    optimizers = {}
    if hasattr(ddqn, "q_network"):
        online["q_network"] = ddqn.q_network.state_dict()
        targets["target_q_network"] = ddqn.target_q_network.state_dict()
        optimizers["routing_reward"] = ddqn.optimizer.state_dict()
    if hasattr(ddqn, "cost_network"):
        online["cost_network"] = ddqn.cost_network.state_dict()
        targets["target_cost_network"] = ddqn.target_cost_network.state_dict()
        optimizers["routing_cost"] = ddqn.cost_optimizer.state_dict()
    if kind in {"td3", "ddpg"}:
        online["actor"] = movement_agent.actor.state_dict()
        targets["actor_target"] = movement_agent.actor_target.state_dict()
        optimizers["actor"] = movement_agent.actor_optimizer.state_dict()
    if kind == "td3":
        online.update(
            critic_1=movement_agent.critic_1.state_dict(),
            critic_2=movement_agent.critic_2.state_dict(),
        )
        targets.update(
            critic_1_target=movement_agent.critic_1_target.state_dict(),
            critic_2_target=movement_agent.critic_2_target.state_dict(),
        )
        optimizers.update(
            critic_1=movement_agent.critic_1_optimizer.state_dict(),
            critic_2=movement_agent.critic_2_optimizer.state_dict(),
        )
    elif kind == "ddpg":
        online["critic"] = movement_agent.critic.state_dict()
        targets["critic_target"] = movement_agent.critic_target.state_dict()
        optimizers["critic"] = movement_agent.critic_optimizer.state_dict()
    return {
        "online_networks": copy.deepcopy(online),
        "target_networks": copy.deepcopy(targets),
        "optimizers": copy.deepcopy(optimizers),
        "replays": {
            "joint": replay_snapshot(
                joint_replay,
                (
                    "state",
                    "action",
                    "next_state",
                    "current_movement_mask",
                    "next_movement_mask",
                    "movement_mask_valid",
                    "not_done",
                    "delivered_mbits",
                    "total_mobility_energy",
                    "c9_penalty",
                    "c10_penalty",
                    "com_range_penalty",
                ),
            ),
            "routing": replay_snapshot(
                routing_replay,
                (
                    "state", "action", "action_mask", "next_state",
                    "next_action_mask", "reward", "cost",
                    "not_done", "cost_next_state", "cost_not_done",
                    "cost_ready", "tag_gt", "path_cost_state",
                    "path_cost_action", "path_cost_action_mask",
                    "path_cost_next_state", "path_cost_next_action_mask",
                    "path_cost_value", "path_cost_not_done",
                    "path_cost_tag_gt", "path_cost_transition_id",
                    "path_cost_packet_id",
                ),
            ),
        },
        "update_counters": {
            "movement_agent_kind": kind,
            "movement_critic": int(movement_agent.num_critic_update_iteration),
            "movement_actor": int(movement_agent.num_actor_update_iteration),
            "movement_target_critic": int(getattr(movement_agent, "num_target_critic_update_iteration", movement_agent.num_actor_update_iteration)),
            "movement_target_actor": int(getattr(movement_agent, "num_target_actor_update_iteration", movement_agent.num_actor_update_iteration)),
            "movement_training": int(movement_agent.num_training),
            "ddqn_training": int(ddqn.num_training),
            "ddqn_loss_log": list(ddqn.loss_log),
            "ddqn_cost_loss_log": list(getattr(ddqn, "cost_loss_log", [])),
            "routing_target_updates": int(
                getattr(ddqn, "target_update_count", 0)
            ),
            "routing_agent_kind": str(ddqn.routing_agent_kind),
            "routing_constraint_state": (
                copy.deepcopy(ddqn.constraint_state())
                if ddqn.routing_agent_kind == "safe_ddqn"
                else None
            ),
        },
        "dinkelbach_state": copy.deepcopy(dinkelbach_state.training_state()),
        "schedule_counters": copy.deepcopy(schedule_counters),
    }


def _learning_state_fingerprint(value):
    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(b"tensor")
            update(array)
        elif isinstance(item, np.ndarray):
            contiguous = np.ascontiguousarray(item)
            digest.update(b"array")
            digest.update(contiguous.dtype.str.encode("ascii"))
            digest.update(repr(contiguous.shape).encode("ascii"))
            digest.update(contiguous.tobytes(order="C"))
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=str):
                update(str(key))
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("ascii"))
            for child in item:
                update(child)
        else:
            digest.update(type(item).__name__.encode("ascii"))
            digest.update(repr(item).encode("utf-8"))

    update(value)
    return digest.hexdigest()


def _nested_state_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_nested_state_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)):
        return (
            isinstance(right, type(left))
            and len(left) == len(right)
            and all(_nested_state_equal(a, b) for a, b in zip(left, right))
        )
    return left == right


def _evaluation_invariants(
    before,
    after,
    routing_epsilon_log,
    td3_noise_log,
    *,
    sampling_noise_std=None,
):
    checks = {
        "online_networks_unchanged": _nested_state_equal(
            before["online_networks"], after["online_networks"]
        ),
        "target_networks_unchanged": _nested_state_equal(
            before["target_networks"], after["target_networks"]
        ),
        "optimizer_states_unchanged": _nested_state_equal(
            before["optimizers"], after["optimizers"]
        ),
        "replay_state_unchanged": _nested_state_equal(
            before["replays"], after["replays"]
        ),
        "update_counters_unchanged": _nested_state_equal(
            before["update_counters"], after["update_counters"]
        ),
        "dinkelbach_state_unchanged": _nested_state_equal(
            before["dinkelbach_state"], after["dinkelbach_state"]
        ),
        "schedule_counters_unchanged": _nested_state_equal(
            before["schedule_counters"], after["schedule_counters"]
        ),
    }
    if sampling_noise_std is None:
        checks["exploration_disabled"] = (
            not td3_noise_log
            and all(float(epsilon) == 0.0 for epsilon in routing_epsilon_log)
        )
    else:
        checks["sampling_exploration_fixed"] = (
            bool(td3_noise_log)
            and all(
                np.isclose(float(value), float(sampling_noise_std))
                for value in td3_noise_log
            )
            and all(float(epsilon) == 0.0 for epsilon in routing_epsilon_log)
        )
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise AssertionError(f"evaluation mutated learning state: {failed}")
    return checks


def _evaluate_llm_observation(runtime, obs, config, episode, step, phase, *, state_only=False):
    try:
        return runtime.evaluate_state(obs) if state_only else runtime.evaluate(obs)
    except BaseException as exc:
        root = Path(config.run_directory or ".") / "llm_runtime_failures"
        root.mkdir(parents=True, exist_ok=True)
        stem = f"episode_{int(episode):04d}_step_{int(step):04d}_{phase}"
        np.savez_compressed(root / f"{stem}.npz", **obs)
        (root / f"{stem}.json").write_text(
            json.dumps(
                {
                    "artifact_identity": runtime.identity,
                    "episode": int(episode),
                    "step": int(step),
                    "phase": str(phase),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        runtime.close()
        raise LLMRuntimeError(
            f"LLM candidate failed at episode {episode}, step {step}, {phase}; "
            f"diagnostic saved to {root}"
        ) from exc


def _assert_episode_routing_reward_consistency(
    *,
    episode,
    episode_routing_reward,
    delivery_reward,
    progress_reward,
    positive_progress_reward,
    negative_progress_reward,
    completed_uav_hop_count,
    routing_slot_count,
    routing_mode=DEFAULT_ROUTING_MODE,
):
    """Validate the two independent episode reward accumulation paths."""

    episode_routing_reward = float(episode_routing_reward)
    delivery_reward = float(delivery_reward)
    progress_reward = float(progress_reward)
    positive_progress_reward = float(positive_progress_reward)
    negative_progress_reward = float(negative_progress_reward)
    completed_uav_hop_count = int(completed_uav_hop_count)
    routing_slot_count = int(routing_slot_count)
    with_progress = normalize_routing_mode(routing_mode) == RANGE_PROGRESS_ROUTING_MODE
    expected = delivery_reward + (progress_reward if with_progress else 0.0)
    gross_term_sum = (
        abs(delivery_reward)
        + abs(positive_progress_reward)
        + abs(negative_progress_reward)
    )
    event_term_count = max(completed_uav_hop_count, 1)
    slot_term_count = max(routing_slot_count, 1)
    tolerance = routing_reward_sum_consistency_tolerance(
        absolute_term_sum=gross_term_sum,
        accumulation_term_counts=(
            event_term_count + slot_term_count,
            event_term_count + 1,
        ),
    )
    if not with_progress and not math.isclose(progress_reward, 0.0, rel_tol=0.0, abs_tol=tolerance):
        raise AssertionError(
            "delivery-only routing contract received non-zero progress reward: "
            f"episode={int(episode)}, progress_reward={progress_reward!r}"
        )
    difference = abs(episode_routing_reward - expected)
    if not math.isclose(
        episode_routing_reward,
        expected,
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise AssertionError(
            "episode routing reward diverged from configured contract: "
            f"episode={int(episode)}, "
            f"episode_routing_reward={episode_routing_reward!r}, "
            f"expected_delivery_reward={expected!r}, "
            f"delivery_reward={delivery_reward!r}, "
            f"progress_reward={progress_reward!r}, "
            f"positive_progress_reward={positive_progress_reward!r}, "
            f"negative_progress_reward={negative_progress_reward!r}, "
            f"difference={difference!r}, tolerance={tolerance!r}, "
            f"completed_uav_hop_count={completed_uav_hop_count}, "
            f"routing_slot_count={routing_slot_count}"
        )
    return tolerance


def _verify_pbrs_potential_from_parts(parts):
    """VERIFICATION-ONLY (P3): per-UAV potential Phi_i = a_fov*sensing utility_i + a_com*S2U quality_i."""
    a_fov = float(os.environ.get("UAV_VERIFY_PBRS_FOV_SCALE", "5"))
    a_com = float(os.environ.get("UAV_VERIFY_PBRS_COM_SCALE", "5"))
    a_conn = float(os.environ.get("UAV_VERIFY_PBRS_CONN_SCALE", "5"))
    phi = (
        a_fov * np.asarray(parts["verify_fov_utility_by_uav"], dtype=np.float64)
        + a_com * np.asarray(parts["verify_com_quality_by_uav"], dtype=np.float64)
    )
    if "verify_conn_potential_by_uav" in parts:   # P4 connectivity potential
        phi = phi + a_conn * np.asarray(parts["verify_conn_potential_by_uav"], dtype=np.float64)
    return phi


def _verify_heuristic_joint_action(env, movement_mask, mode):
    """VERIFICATION-ONLY rule-based movement for evaluation.

    hover: every active UAV hovers (speed -1, heading 0, vertical 0).
    goto : every active UAV flies at UAV_VERIFY_HEURISTIC_SPEED m/s (default 5)
           straight toward its own target (FOV -> assigned ROI, else COM -> SR),
           and hovers once the horizontal distance is within
           UAV_VERIFY_HEURISTIC_STOP_M (default 60 m). Altitude command is 0.
    Returns the joint action in the policy's normalized [-1, 1] domain.
    """
    speed_mps = float(os.environ.get("UAV_VERIFY_HEURISTIC_SPEED", "5.0"))
    stop_m = float(os.environ.get("UAV_VERIFY_HEURISTIC_STOP_M", "60.0"))
    action = np.zeros((NUM_UAV, 3), dtype=np.float32)
    action[:, 0] = -1.0
    if mode == "hover":
        return action.reshape(-1)
    distances = []
    for uid in range(NUM_UAV):
        if not bool(movement_mask[uid]):
            continue
        uav = env.uav_dict[uid]
        tasks = env.multi_tasks.get(uid, [])
        target = None
        for task in tasks:
            if task.get("task_type") == "FOV":
                target = tuple(float(v) for v in task["target_pos"])[:2]
                break
        if target is None:
            for task in tasks:
                if task.get("task_type") == "COM":
                    sr_position = env.SR_teams[int(task["target_obj_id"])].get_position()
                    target = tuple(float(v) for v in sr_position)[:2]
                    break
        if target is None:
            continue
        dx, dy = target[0] - float(uav.x_u), target[1] - float(uav.y_u)
        dist = math.hypot(dx, dy)
        distances.append(dist)
        if dist <= stop_m:
            continue
        speed = min(speed_mps, dist - stop_m, 10.0)
        heading = math.atan2(dy, dx) / math.pi
        if heading >= 1.0:
            heading -= 2.0
        action[uid, 0] = speed / 5.0 - 1.0
        action[uid, 1] = heading
    if os.environ.get("UAV_VERIFY_HEURISTIC_DEBUG") == "1" and distances:
        print(f"[verify-heuristic] t={getattr(env, 'current_time', float('nan'))} "
              f"active={len(distances)} mean_target_dist_m={np.mean(distances):.1f}")
    return action.reshape(-1)


def _verify_restore_factored_local(joint_replay, checkpoint_dir, run_directory):
    """VERIFICATION-ONLY (UAV_VERIFY_FACTORED=1): exact resume of the per-UAV local rewards.

    The full checkpoint stores only the shared joint replay. The per-UAV arrays are dumped next to
    it as verify_factored_local_epNNNN.npz; without them every restored transition would silently
    train with zero local reward, so any missing or mismatching dump aborts the resume.
    """
    episode = int(Path(checkpoint_dir).name.split("_")[-1])
    path = Path(run_directory) / f"verify_factored_local_ep{episode:04d}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"factored resume needs the local-reward dump: {path}")
    size = int(joint_replay.size)
    with np.load(path, allow_pickle=False) as arrays:
        for field in ("ptr", "total_added"):
            if int(arrays[field]) != int(getattr(joint_replay, field)):
                raise RuntimeError(f"local-reward dump {field} does not match the checkpoint: {path}")
        names = ("local_bits", "local_com_pen", "local_energy", "local_viol", "phi_pre", "phi_post")
        loaded = {name: np.asarray(arrays[name]) for name in names}
    for name, values in loaded.items():
        if values.shape != (size, NUM_UAV) or not np.isfinite(values).all():
            raise RuntimeError(f"local-reward dump field {name} is invalid: {path}")
    team_energy = joint_replay.total_mobility_energy[:size, 0]
    if not np.allclose(loaded["local_energy"].sum(axis=1), team_energy, rtol=1e-4, atol=1e-2):
        raise RuntimeError(f"local energy does not sum to the replay's team energy: {path}")
    for name, values in loaded.items():
        getattr(joint_replay, f"verify_{name}")[:size] = values
    print(f"[verify-resume] restored per-UAV local rewards: episode={episode} transitions={size} "
          f"from {path.name}", flush=True)


def train(
    config=None,
    *,
    scenario_manifest=None,
    method_spec=None,
    evaluation=False,
    formal_evaluation=False,
    checkpoint_dir=None,
    expected_checkpoint_episodes=None,
    expected_checkpoint_formal_config=None,
    expected_checkpoint_training_manifest=None,
    training_history_manifest_hash=None,
    training_run_provenance=None,
    transition_observer=None,
    episode_observer=None,
    evaluation_overrides=None,
    trajectory_snapshot_times=None,
    trajectory_target_uav_id=None,
    packet_outcome_sink=None,
    collect_routing_q_score_diagnostics=False,
    search_diagnostics_sink=None,
    collect_sr_speed_diagnostics=False,
    sampling_mode=False,
    sampling_noise_std=None,
    sampling_seed=None,
    llm_artifact_dir=None,
    llm_worker_timeout=60.0,
    potential_artifact_dir=None,
    rnd_config=None,
    checkpoint_episodes=None,
    llm_explorer_model="gpt-4o-mini",
    llm_explorer_timeout=60.0,
    llm_explorer_mock=False,
    llm_explorer_client=None,
    llm_explorer_log_mode=None,
    routing_loop_diagnostics=None,
    mutual_next_hop_guard=None,
    reward_step_record_sink=None,
    collect_delay_diagnostics=False,
    delay_diagnostic_sink=None,
    diagnostic_controller=None,
    evaluation_episode_indices=None,
    routing_execution_summary=None,
    runtime_observer=None,
):
    if config is None:
        raise ValueError(
            "training config is required; use smoke_training_config() or "
            "formal_training_config(total_episodes)"
        )
    method_spec = method_spec or MethodSpec()
    if diagnostic_controller is not None and not evaluation:
        raise ValueError("movement diagnosis controls are evaluation-only")
    if evaluation_episode_indices is not None and not evaluation:
        raise ValueError("selected evaluation episodes are evaluation-only")
    formal_evaluation = bool(formal_evaluation)
    collect_delay_diagnostics = bool(collect_delay_diagnostics)
    if collect_delay_diagnostics and not evaluation:
        raise ValueError("delay diagnostics are available only during evaluation")
    if delay_diagnostic_sink is not None and not collect_delay_diagnostics:
        raise ValueError("delay_diagnostic_sink requires collect_delay_diagnostics=True")
    from mutual_next_hop_guard import (
        checkpoint_training_routing_strategy,
        evaluation_routing_strategy_info,
        normalize_mutual_next_hop_guard,
    )

    requested_guard = mutual_next_hop_guard
    if config.routing_mode == RANGE_PROGRESS_ROUTING_MODE:
        requested_guard = resolve_routing_guard(config.routing_mode, requested_guard)
    if config.resume_dir is not None:
        saved_routing_strategy = checkpoint_training_routing_strategy(
            config.resume_dir
        )
        saved_guard = bool(saved_routing_strategy["enabled"])
        if requested_guard is None:
            mutual_next_hop_guard = saved_guard
        else:
            mutual_next_hop_guard = normalize_mutual_next_hop_guard(
                requested_guard
            )
            if mutual_next_hop_guard != saved_guard:
                raise RuntimeError(
                    "resume mutual-next-hop guard conflicts with checkpoint: "
                    f"checkpoint={'on' if saved_guard else 'off'}, "
                    f"requested={'on' if mutual_next_hop_guard else 'off'}"
                )
    else:
        mutual_next_hop_guard = (
            True
            if requested_guard is None
            else normalize_mutual_next_hop_guard(requested_guard)
        )
    evaluation_routing_strategy = evaluation_routing_strategy_info(
        mutual_next_hop_guard
    )
    if formal_evaluation and not evaluation:
        raise ValueError("formal_evaluation requires evaluation=True")
    # Reconstructing validates even subclasses or deserialized specifications.
    MethodSpec(**{
        key: value
        for key, value in method_spec.to_dict().items()
        if key != "method_id"
    })
    config = resolve_method_training_config(config, method_spec)
    if config.movement_control_variant == HEIGHT_FEASIBLE_ANTISAT and not mutual_next_hop_guard:
        raise ValueError("height_feasible_antisat preserves original A's enabled mutual-next-hop guard")
    rate_mode = config.delay_constraint_mode == "episode_rate_global"
    if rate_mode and (method_spec.method_id != "td3_dinkelbach"
                      or method_spec.routing != "safe_ddqn"
                      or method_spec.c10_penalty_enabled):
        raise ValueError("episode_rate_global supports only unshaped A/D td3_dinkelbach + Safe-DDQN")
    rate_scales = RateContextScales(config.episode_rate_count_scale,
                                   config.episode_rate_coefficient_scale,
                                   config.episode_rate_lambda_scale) if rate_mode else None
    routing_state_dim = ROUTING_STATE_DIM + (4 if rate_mode else 0)
    movement_timing = resolve_movement_training_timing(config)
    if not method_spec.llm_explorer_enabled and (
        llm_explorer_mock
        or llm_explorer_client is not None
        or llm_explorer_log_mode is not None
    ):
        raise ValueError(
            "LLM explorer client settings are valid only for "
            "td3_dinkelbach_llm_explorer"
        )
    formal_config = effective_training_config(config, method_spec)
    rnd_enabled = is_rnd_method(method_spec)
    if rnd_enabled:
        resolved_rnd_config = (
            rnd_config
            if isinstance(rnd_config, RNDConfig)
            else RNDConfig.from_dict(rnd_config)
        )
        if (
            not evaluation
            and config.warmup_joint_transitions
            < resolved_rnd_config.minimum_warmup_observations
        ):
            raise ValueError(
                "RND warmup must provide at least "
                f"{resolved_rnd_config.minimum_warmup_observations} chronological observations"
            )
    elif rnd_config is not None:
        raise ValueError("RND configuration is valid only for the RND collection method")
    else:
        resolved_rnd_config = None
    if checkpoint_episodes is not None:
        checkpoint_episodes = tuple(sorted({int(value) for value in checkpoint_episodes}))
        if not checkpoint_episodes or checkpoint_episodes[0] <= 0:
            raise ValueError("checkpoint episodes must contain positive integers")
        if checkpoint_episodes[-1] > int(config.total_episodes):
            raise ValueError("checkpoint episode exceeds the configured training horizon")
    if method_spec.llm_enabled and llm_artifact_dir is None:
        raise ValueError(f"{method_spec.method_id} requires an explicit approved artifact")
    if not method_spec.llm_enabled and llm_artifact_dir is not None:
        raise ValueError("only an LLM-enabled method may load an approved artifact")
    llm_design = (
        load_approved_design(llm_artifact_dir)
        if method_spec.llm_enabled
        else None
    )
    llm_identity = artifact_identity(llm_design) if llm_design is not None else None
    if method_spec.potential_enabled and potential_artifact_dir is None:
        raise ValueError(f"{method_spec.method_id} requires an explicit potential artifact")
    if not method_spec.potential_enabled and potential_artifact_dir is not None:
        raise ValueError("only the LLM potential method may load a potential artifact")
    potential_design = (
        load_potential_artifact(potential_artifact_dir)
        if method_spec.potential_enabled
        else None
    )
    potential_identity = (
        potential_artifact_identity(potential_design)
        if potential_design is not None
        else None
    )
    movement_state_dim = MOVEMENT_STATE_DIM + (4 if rate_mode else 0) + (
        int(llm_identity["feature_count"]) if llm_identity is not None else 0
    )
    llm_checkpoint_artifact = None
    if llm_identity is not None and evaluation and checkpoint_dir is not None:
        llm_checkpoint_artifact = Path(checkpoint_dir) / "llm_artifact"
    elif llm_identity is not None and config.resume_dir is not None:
        llm_checkpoint_artifact = Path(config.resume_dir) / "llm_artifact"
    if llm_checkpoint_artifact is not None:
        embedded_design = load_approved_design(llm_checkpoint_artifact)
        if artifact_identity(embedded_design) != llm_identity:
            raise RuntimeError("checkpoint LLM artifact identity is incompatible")
    potential_checkpoint_artifact = None
    if potential_identity is not None and evaluation and checkpoint_dir is not None:
        potential_checkpoint_artifact = Path(checkpoint_dir) / "potential_artifact"
    elif potential_identity is not None and config.resume_dir is not None:
        potential_checkpoint_artifact = Path(config.resume_dir) / "potential_artifact"
    if potential_checkpoint_artifact is not None:
        embedded = load_potential_artifact(potential_checkpoint_artifact)
        if potential_artifact_identity(embedded) != potential_identity:
            raise RuntimeError("checkpoint potential artifact identity is incompatible")
    resolved_exploration = exploration_schedule_configuration(config, method_spec)
    resolved_routing = routing_agent_configuration(method_spec, config)
    packet_outcome_mode = config.packet_outcome_artifact_mode
    if packet_outcome_mode == PACKET_OUTCOME_MODE_STREAMING:
        if packet_outcome_sink is None or not callable(packet_outcome_sink):
            raise ValueError(
                "stream_jsonl packet outcome mode requires a callable per-episode sink"
            )
    elif packet_outcome_sink is not None:
        raise ValueError(
            "a packet outcome sink is valid only in stream_jsonl mode"
        )
    if search_diagnostics_sink is not None and (
        not evaluation or not callable(search_diagnostics_sink)
    ):
        raise ValueError(
            "Search diagnostics require an evaluation-only callable sink"
        )
    if routing_loop_diagnostics is not None:
        if not evaluation:
            raise ValueError("routing-loop diagnostics are evaluation-only")
        required_methods = (
            "begin_episode",
            "observe_slot",
            "observe_held_action_packet",
            "observe_hop_event",
            "end_episode",
        )
        missing = [
            name
            for name in required_methods
            if not callable(getattr(routing_loop_diagnostics, name, None))
        ]
        if missing:
            raise TypeError(
                "routing-loop diagnostics collector is missing methods: "
                + ", ".join(missing)
            )
    if reward_step_record_sink is not None and not callable(
        reward_step_record_sink
    ):
        raise TypeError("reward_step_record_sink must be callable")
    collect_sr_speed_diagnostics = bool(collect_sr_speed_diagnostics)
    if collect_sr_speed_diagnostics and not evaluation:
        raise ValueError("SR-speed diagnostics are available only during evaluation")
    collect_routing_q_score_diagnostics = bool(
        collect_routing_q_score_diagnostics
    )
    if collect_routing_q_score_diagnostics and (
        not evaluation or method_spec.routing != "safe_ddqn"
    ):
        raise ValueError(
            "routing Q-score diagnostics are evaluation-only and require safe-DDQN"
        )
    if config.routing_training_diagnostics and (
        evaluation or method_spec.routing != "safe_ddqn"
    ):
        raise ValueError(
            "routing training diagnostics require non-evaluation safe-DDQN training"
        )
    if scenario_manifest is not None:
        if scenario_manifest.episode_count < config.total_episodes:
            raise ValueError(
                "scenario manifest has fewer entries than requested episodes"
            )
        if config.mode == "train" and scenario_manifest.split != "train":
            raise ValueError("formal training requires a train scenario manifest")
        if evaluation and scenario_manifest.split not in {"validation", "test"}:
            raise ValueError("evaluation requires validation or test scenarios")
        validate_manifest_initial_topologies(
            scenario_manifest, episode_count=config.total_episodes
        )
    checkpoint_required = bool(
        method_spec.learns_movement or method_spec.learns_routing
    )
    if evaluation and checkpoint_required and checkpoint_dir is None:
        raise ValueError("evaluation requires a model checkpoint")
    if evaluation and not checkpoint_required and checkpoint_dir is not None:
        raise ValueError("pure-random evaluation must not use a model checkpoint")
    if evaluation and config.random_seed is None:
        raise ValueError("evaluation requires the checkpoint training seed")
    if evaluation and config.resume_dir is not None:
        raise ValueError("evaluation cannot load a full-resume training state")
    if transition_observer is not None and not evaluation and runtime_observer is None:
        raise ValueError(
            "training transition observation requires an explicit runtime observer; "
            "standalone transition collection is available only in evaluation"
        )
    sampling_mode = bool(sampling_mode)
    if sampling_mode:
        if not evaluation or transition_observer is None:
            raise ValueError(
                "sampling mode requires evaluation=True and a transition observer"
            )
        if method_spec.agent != "td3" or method_spec.routing != "safe_ddqn":
            raise ValueError(
                "independent sampling supports TD3 with safe-DDQN checkpoints only"
            )
        if sampling_noise_std is None or not np.isfinite(sampling_noise_std):
            raise ValueError("sampling noise standard deviation must be finite")
        if float(sampling_noise_std) < 0.0:
            raise ValueError("sampling noise standard deviation must be non-negative")
        if sampling_seed is None:
            raise ValueError("sampling mode requires an explicit sampling seed")
    elif sampling_noise_std is not None or sampling_seed is not None:
        raise ValueError("sampling-only parameters require sampling_mode=True")
    if not evaluation and (
        evaluation_overrides
        or trajectory_snapshot_times
        or trajectory_target_uav_id is not None
    ):
        raise ValueError("paper evaluation overrides are unavailable during training")
    resolved_evaluation = _normalize_evaluation_overrides(evaluation_overrides)
    latest_injection_time = max(
        0.0,
        float(config.episode_seconds)
        - max(resolved_evaluation["task_deadlines_seconds"].values()),
    )
    resolved_evaluation["packet_injection_cutoff_seconds"] = min(
        float(resolved_evaluation["packet_injection_cutoff_seconds"]),
        latest_injection_time,
    )
    requested_snapshot_times = tuple(
        sorted({float(value) for value in (trajectory_snapshot_times or ())})
    )
    if any(
        not np.isfinite(value) or value < 0.0
        for value in requested_snapshot_times
    ):
        raise ValueError("trajectory snapshot times must be finite and non-negative")
    if requested_snapshot_times and requested_snapshot_times[-1] > float(
        config.episode_seconds
    ):
        raise ValueError("trajectory snapshot time exceeds the evaluation horizon")
    if requested_snapshot_times and trajectory_target_uav_id is None:
        raise ValueError("trajectory snapshots require an explicit target_uav_id")
    if trajectory_target_uav_id is not None and not (
        0 <= int(trajectory_target_uav_id) < NUM_UAV
    ):
        raise ValueError(f"target_uav_id must be in [0, {NUM_UAV - 1}]")
    rng_streams = _seed_training_rng(
        sampling_seed if sampling_mode else config.random_seed
    )

    c_ref_com, calibration = load_com_capacity_reference()
    env = Simulator(
        num_UAV=NUM_UAV,
        rng_streams=rng_streams,
        evaluation=evaluation,
        environment_width_m=resolved_evaluation["environment_width_m"],
        environment_height_m=resolved_evaluation["environment_height_m"],
        total_communication_bandwidth_hz=resolved_evaluation[
            "total_communication_bandwidth_hz"
        ],
        s2u_tx_power_dbm=resolved_evaluation["s2u_tx_power_dbm"],
        uav_tx_power_dbm=resolved_evaluation["uav_tx_power_dbm"],
        sr_speed_mps_override=resolved_evaluation["sr_speed_mps"],
    )
    env.configure_method(
        method_spec,
        task_reassignment_trigger_mode=(
            config.task_reassignment_trigger_mode
        ),
        task_reassignment_interval_seconds=(
            config.task_reassignment_interval_seconds
        ),
    )
    # Formal execution initializes interval zero only after the canonical
    # slot-0 SR boundary movement. Direct Simulator callers retain the eager
    # reset behavior unless they explicitly opt into this two-phase lifecycle.
    env.defer_initial_channel_boundary = True
    packet_engine = PacketEngine(
        num_uav=NUM_UAV,
        step_time=config.routing_slot_seconds,
        task_deadlines_seconds=resolved_evaluation["task_deadlines_seconds"],
        injection_cutoff_seconds=resolved_evaluation[
            "packet_injection_cutoff_seconds"
        ],
        enable_packet_diagnostic_artifacts=(
            packet_outcome_mode != PACKET_OUTCOME_MODE_DISABLED
        ),
        packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE,
        routing_mode=config.routing_mode,
    )
    llm_runtime = None
    if llm_design is not None:
        constants_metadata = runtime_constants_metadata(
            llm_design,
            environment_width_m=env.env_width,
            environment_height_m=env.env_height,
            episode_seconds=config.episode_seconds,
            task_deadlines_seconds=resolved_evaluation["task_deadlines_seconds"],
        )
        llm_runtime = ApprovedDesignRuntime(
            llm_design, constants_metadata, timeout=llm_worker_timeout
        )
    potential_runtime = None
    potential_constants = None
    if potential_design is not None:
        potential_constants = potential_constants_metadata(
            potential_design,
            environment_width_m=env.env_width,
            environment_height_m=env.env_height,
            episode_seconds=config.episode_seconds,
            task_deadlines_seconds=resolved_evaluation["task_deadlines_seconds"],
        )
    movement_agent = create_movement_agent(
        method_spec,
        movement_state_dim,
        JOINT_ACTION_DIM,
        config,
        rng_streams=rng_streams,
    )
    if potential_design is not None:
        if float(potential_identity["gamma"]) != float(movement_agent.gamma):
            raise RuntimeError(
                "potential artifact gamma differs from the TD3 target discount"
            )
        potential_runtime = PotentialRuntime(
            potential_design, potential_constants, timeout=llm_worker_timeout
        )
    ddqn = create_routing_agent(
        method_spec,
        routing_state_dim,
        env.num_UAV + 1,
        rng_streams=rng_streams,
        evaluation=evaluation,
        training_config=config,
    )
    if getattr(ddqn, "routing_agent_kind", None) == "safe_ddqn":
        ddqn.set_training_diagnostics_enabled(
            config.routing_training_diagnostics
        )
    rnd_explorer = (
        RNDExplorer(movement_state_dim, resolved_rnd_config)
        if rnd_enabled
        else None
    )
    joint_replay = (
        utils_update_v2.ReplayBufferJoint(
            movement_state_dim,
            JOINT_ACTION_DIM,
            max_size=config.replay_max_size,
            rng=rng_streams.numpy("movement_replay_sampling"),
            record_auxiliary=not evaluation,
            record_llm_reward=method_spec.llm_enabled,
            record_potential_shaping=method_spec.potential_enabled,
            delay_cost_mode=config.delay_constraint_mode,
            episode_rate_K=config.episode_rate_K_move,
            rate_context_scales=rate_scales,
        )
        if method_spec.learns_movement
        else None
    )
    routing_replay = (
        utils_update_v2.ReplayBufferDiscrete(
            ROUTING_STATE_DIM,
            env.num_UAV + 1,
            # Diagnostic evaluation never inserts or samples learning data.
            # Keep its empty replay small without altering ordinary runs.
            max_size=(1 if diagnostic_controller is not None else ROUTING_REPLAY_CAPACITY),
            n_step=1,
            gamma=0.99,
            rng=rng_streams.numpy(
                "safe_ddqn_replay_sampling"
                if method_spec.routing == "safe_ddqn"
                else "standard_dqn_replay_sampling"
            ),
        )
        if method_spec.learns_routing
        else None
    )
    if rate_mode:
        routing_replay = utils_update_v2.ReplayBufferEpisodeRateRouting(
            routing_state_dim, env.num_UAV + 1,
            max_size=(1 if diagnostic_controller is not None else ROUTING_REPLAY_CAPACITY),
            rng=rng_streams.numpy("safe_ddqn_replay_sampling"),
            episode_rate_K=config.episode_rate_K_route, rate_context_scales=rate_scales,
        )
    routing_lifecycle = (
        RoutingLearnerLifecycle(
            update_interval_slots=config.routing_update_interval_slots,
            gradient_steps_per_update=config.routing_gradient_steps_per_update,
            warmup_transitions=config.routing_warmup_transitions,
        )
        if method_spec.learns_routing
        else None
    )
    routing_transition_ledger = (
        RoutingTransitionLedger() if method_spec.learns_routing and not rate_mode else None
    )
    routing_q_score_accumulator = (
        RoutingQScoreDiagnosticAccumulator()
        if collect_routing_q_score_diagnostics
        else None
    )

    experiment_identity = _experiment_identity(
        method_spec,
        scenario_manifest,
        config.random_seed,
        config,
        evaluation=evaluation,
        formal_evaluation=formal_evaluation,
        rng_contract_metadata=rng_streams.metadata(),
    )
    experiment_identity["evaluation_routing_strategy"] = copy.deepcopy(
        evaluation_routing_strategy
    )
    experiment_identity["mutual_next_hop_guard_enabled"] = bool(
        mutual_next_hop_guard
    )
    experiment_identity["evaluation_routing_strategy_version"] = (
        evaluation_routing_strategy["strategy_version"]
    )
    experiment_identity["evaluation_routing_strategy_fingerprint"] = (
        evaluation_routing_strategy["strategy_fingerprint"]
    )
    experiment_identity["evaluation_routing_strategy_scope"] = (
        evaluation_routing_strategy["scope"]
    )
    llm_explorer_config = (
        (
            LLMStateRuleConfig(
                model=str(llm_explorer_model),
                request_timeout_seconds=float(llm_explorer_timeout),
                episode_joint_transitions=int(config.episode_seconds),
            )
            if method_spec.llm_explorer_state_rule_enabled
            else LLMExplorerTD3OnlyConfig(
                model=str(llm_explorer_model),
                request_timeout_seconds=float(llm_explorer_timeout),
                episode_joint_transitions=int(config.episode_seconds),
            )
            if method_spec.llm_explorer_td3_only_enabled
            else LLMExplorerV3Config(
                model=str(llm_explorer_model),
                request_timeout_seconds=float(llm_explorer_timeout),
                episode_joint_transitions=int(config.episode_seconds),
            )
            if method_spec.llm_explorer_v3_enabled
            else FirstGenLLMExplorerConfig(
                model=str(llm_explorer_model),
                request_timeout_seconds=float(llm_explorer_timeout),
                prompt_version=first_gen_prompt_version(method_spec.method_id),
            )
        )
        if method_spec.llm_explorer_enabled
        else None
    )
    if (
        method_spec.llm_explorer_enabled
        and not evaluation
        and config.run_directory is not None
    ):
        llm_explorer_path_preflight(
            config.run_directory,
            maximum_episode=config.total_episodes,
            artifact_directory=(
                "llm_rule"
                if method_spec.llm_explorer_state_rule_enabled
                else "llm_explorer_td3_only"
                if method_spec.llm_explorer_td3_only_enabled
                else "llm_explorer_v3"
                if method_spec.llm_explorer_v3_enabled
                else "llm_explorer"
            ),
            named_routing=(
                method_spec.llm_explorer_v3_enabled
                or method_spec.method_id == LLM_EXPLORER_NO_C10_METHOD_ID
            ),
            td3_only=method_spec.llm_explorer_td3_only_enabled,
            state_rule=method_spec.llm_explorer_state_rule_enabled,
        )
    llm_explorer = (
        (
            LLMStateRuleController
            if method_spec.llm_explorer_state_rule_enabled
            else LLMExplorerTD3OnlyController
            if method_spec.llm_explorer_td3_only_enabled
            else LLMExplorerV3Controller
            if method_spec.llm_explorer_v3_enabled
            else LLMExplorerController
        )(
            run_directory=config.run_directory,
            run_identity={
                "method_id": method_spec.method_id,
                "training_seed": config.random_seed,
                "run_directory": (
                    str(Path(config.run_directory).resolve())
                    if config.run_directory is not None
                    else None
                ),
                "training_source_git_sha": (
                    (training_run_provenance or {}).get(
                        "initial_training_git_sha"
                    )
                    or experiment_identity.get("git_sha")
                ),
                "training_history_identity_manifest_hash": (
                    (training_run_provenance or {}).get(
                        "training_history_identity_manifest_hash"
                    )
                    or experiment_identity.get("manifest_hash")
                ),
            },
            config=llm_explorer_config,
            client=llm_explorer_client,
            evaluation=evaluation,
            mock=bool(llm_explorer_mock),
            log_mode=(
                method_spec.default_llm_explorer_log_mode
                if llm_explorer_log_mode is None
                else str(llm_explorer_log_mode)
            ),
            rng_seed=(
                (0 if config.random_seed is None else int(config.random_seed))
                ^ 0x4C4C4D45
            ),
        )
        if method_spec.llm_explorer_enabled
        else None
    )
    if (
        llm_explorer is not None
        and method_spec.llm_explorer_first_gen_enabled
    ):
        llm_explorer._configured_training_horizon_episodes = int(
            config.total_episodes
        )
    if llm_explorer_config is not None:
        experiment_identity["llm_explorer"] = (
            explorer_metadata_state_rule(llm_explorer_config)
            if method_spec.llm_explorer_state_rule_enabled
            else explorer_metadata_td3_only(llm_explorer_config)
            if method_spec.llm_explorer_td3_only_enabled
            else explorer_metadata_v3(llm_explorer_config)
            if method_spec.llm_explorer_v3_enabled
            else explorer_metadata(llm_explorer_config, method_spec.method_id)
        )
        experiment_identity["llm_explorer"]["log_mode"] = (
            method_spec.default_llm_explorer_log_mode
            if llm_explorer_log_mode is None
            else str(llm_explorer_log_mode)
        )
        experiment_identity["llm_explorer"]["method_id"] = method_spec.method_id
    if rnd_explorer is not None:
        experiment_identity["rnd"] = rnd_explorer.metadata()
        experiment_identity["rnd"]["checkpoint_episodes"] = (
            list(checkpoint_episodes) if checkpoint_episodes is not None else None
        )
    if llm_identity is not None:
        experiment_identity["llm_artifact_identity"] = copy.deepcopy(llm_identity)
        experiment_identity["movement_state_dimensions"] = {
            "original": MOVEMENT_STATE_DIM,
            "extra": int(llm_identity["feature_count"]),
            "total": movement_state_dim,
        }
    if potential_identity is not None:
        if not np.isclose(
            float(potential_identity["gamma"]), float(movement_agent.gamma),
            rtol=0.0, atol=0.0,
        ):
            raise RuntimeError(
                "potential artifact gamma differs from the TD3 target discount"
            )
        experiment_identity["potential_artifact_identity"] = copy.deepcopy(
            potential_identity
        )
        experiment_identity["movement_state_dimensions"] = {
            "original": MOVEMENT_STATE_DIM,
            "extra": 0,
            "total": movement_state_dim,
        }
    if training_run_provenance is not None:
        if evaluation:
            raise ValueError(
                "training run provenance cannot be supplied during evaluation"
            )
        if not isinstance(training_run_provenance, dict):
            raise TypeError("training run provenance must be an object")
        required_provenance = {
            "training_manifest_segments",
            "training_history_identity_manifest_hash",
            "training_history_manifest_hash",
            "initial_training_git_sha",
            "latest_training_git_sha",
            "git_sha",
        }
        missing_provenance = sorted(
            required_provenance.difference(training_run_provenance)
        )
        if missing_provenance:
            raise ValueError(
                f"training run provenance is incomplete: {missing_provenance}"
            )
        if (
            training_run_provenance["training_history_manifest_hash"]
            != training_run_provenance[
                "training_history_identity_manifest_hash"
            ]
        ):
            raise ValueError(
                "legacy training history manifest hash must alias its stable identity"
            )
        if (
            training_run_provenance["git_sha"]
            != training_run_provenance["latest_training_git_sha"]
        ):
            raise ValueError("legacy training Git SHA must identify the latest invocation")
        experiment_identity.update(copy.deepcopy(training_run_provenance))
    history_identity = None
    training_history_rows = []
    if config.run_directory is not None and not evaluation:
        if scenario_manifest is None or config.random_seed is None:
            raise ValueError(
                "persistent training history requires a manifest and training seed"
            )
        history_identity = training_history_identity(
            method_spec.method_id,
            config.random_seed,
            (
                scenario_manifest.content_hash
                if training_history_manifest_hash is None
                else str(training_history_manifest_hash)
            ),
        )
    loaded_checkpoint_metadata = None
    checkpoint_provenance = {}
    if evaluation and checkpoint_required:
        loaded_checkpoint_metadata = load_model_checkpoint(
            checkpoint_dir,
            movement_agent,
            ddqn,
            movement_state_dim=movement_state_dim,
            joint_action_dim=JOINT_ACTION_DIM,
            routing_state_dim=routing_state_dim,
            calibration=calibration,
            allow_safe_constraint_config_mismatch=True,
            expected_experiment_metadata={
                "method_spec_fingerprint": method_spec.compatible_fingerprints,
                "training_seed": int(config.random_seed),
                **(
                    {"llm_artifact_identity": llm_identity}
                    if llm_identity is not None
                    else {}
                ),
                **(
                    {"potential_artifact_identity": potential_identity}
                    if potential_identity is not None
                    else {}
                ),
            },
            expected_completed_episodes=expected_checkpoint_episodes,
            expected_formal_config=expected_checkpoint_formal_config,
            current_training_manifest=expected_checkpoint_training_manifest,
            rnd_explorer=rnd_explorer,
        )
        checkpoint_experiment = loaded_checkpoint_metadata["experiment"]
        loaded_training_provenance = checkpoint_training_provenance(
            loaded_checkpoint_metadata
        )
        artifact_provenance = checkpoint_artifact_provenance(
            checkpoint_dir, metadata=loaded_checkpoint_metadata
        )
        horizon_compatibility = (
            checkpoint_run_compatibility_from_metadata(
                loaded_checkpoint_metadata,
                expected_checkpoint_formal_config,
                checkpoint_episode=expected_checkpoint_episodes,
                current_training_manifest=expected_checkpoint_training_manifest,
            )
            if expected_checkpoint_formal_config is not None
            else {}
        )
        checkpoint_provenance = {
            "training_manifest_hash": checkpoint_experiment.get("manifest_hash"),
            "evaluation_manifest_hash": (
                scenario_manifest.content_hash
                if scenario_manifest is not None
                else None
            ),
            "checkpoint_completed_episodes": (
                int(loaded_checkpoint_metadata["episode"]) + 1
            ),
            "checkpoint_training_provenance": loaded_training_provenance,
            "checkpoint_training_episode_count": int(
                loaded_training_provenance["training_episode_count"]
            ),
            "checkpoint_training_git_sha": loaded_training_provenance[
                "training_git_sha"
            ],
            **horizon_compatibility,
            "checkpoint_schema_version": loaded_checkpoint_metadata.get(
                "checkpoint_schema_version"
            ),
            "checkpoint_training_exploration_schedule_version": (
                checkpoint_experiment.get("formal_config", {})
                .get("exploration_schedule_configuration", {})
                .get("exploration_schedule_version")
                or "legacy_or_unrecorded"
            ),
            "checkpoint_training_schedule_conforms_to_current": bool(
                loaded_checkpoint_metadata.get("checkpoint_schema_version")
                == CHECKPOINT_SCHEMA_VERSION
                and checkpoint_experiment.get("formal_config", {})
                .get("exploration_schedule_configuration", {})
                .get("exploration_schedule_version")
                == resolved_exploration["exploration_schedule_version"]
            ),
            "checkpoint_training_seed": checkpoint_experiment.get(
                "training_seed"
            ),
            "checkpoint_method_spec_fingerprint": checkpoint_experiment.get(
                "method_spec_fingerprint"
            ),
            "checkpoint_safe_ddqn_training_constraint_configuration": (
                copy.deepcopy(
                    loaded_checkpoint_metadata.get(
                        "routing_agent_configuration"
                    )
                )
                if method_spec.routing == "safe_ddqn"
                else None
            ),
            "checkpoint_metadata_path": os.path.abspath(
                os.path.join(checkpoint_dir, "metadata.json")
            ),
            **artifact_provenance,
            "checkpoint_dinkelbach_config": (
                dinkelbach_config_metadata(checkpoint_experiment["formal_config"])
                if method_spec.uses_dinkelbach
                else None
            ),
            "checkpoint_dinkelbach_state": (
                dict(checkpoint_experiment["dinkelbach_state"])
                if method_spec.uses_dinkelbach
                else None
            ),
        }
    elif evaluation:
        checkpoint_provenance = {
            "training_manifest_hash": None,
            "evaluation_manifest_hash": (
                scenario_manifest.content_hash
                if scenario_manifest is not None
                else None
            ),
            "checkpoint_required": False,
            "checkpoint_completed_episodes": None,
            "checkpoint_training_seed": None,
            "checkpoint_method_spec_fingerprint": None,
            "checkpoint_metadata_path": None,
            "checkpoint_metadata_fingerprint": None,
            "checkpoint_models_sha256": None,
            "checkpoint_artifact_fingerprint": None,
            "checkpoint_training_provenance": None,
            "checkpoint_training_episode_count": None,
            "checkpoint_training_git_sha": None,
            "no_checkpoint_reason": (
                "method learns neither movement nor routing; no neural state exists"
            ),
        }

    dinkelbach_state = DinkelbachBlockState.from_config(config)
    lambda_ee = float(dinkelbach_state.current_lambda)
    td3_delay_cost_state = TD3DelayCostState.from_config(config)
    if loaded_checkpoint_metadata is not None and method_spec.uses_dinkelbach:
        checkpoint_experiment = loaded_checkpoint_metadata["experiment"]
        dinkelbach_state = DinkelbachBlockState.from_training_state(
            checkpoint_experiment.get("dinkelbach_state", {}),
            checkpoint_experiment.get("formal_config", {}),
            expected_completed_episodes=(
                int(loaded_checkpoint_metadata["episode"]) + 1
            ),
        )
        lambda_ee = float(dinkelbach_state.current_lambda)
    if loaded_checkpoint_metadata is not None:
        td3_delay_cost_state = TD3DelayCostState.from_training_state(
            loaded_checkpoint_metadata.get("experiment") or {},
            config,
            require_state=False,
        )
    start_episode = 0
    reward_log = []
    delivered_log = []
    energy_log = []
    lambda_used_log = []
    lambda_after_episode_log = []
    total_joint_transitions = 0
    movement_lifecycle = MovementTrainingLifecycle()
    movement_diagnostic_summaries = []
    movement_diagnostic_paths = []
    routing_cost_audit_summaries = []
    routing_cost_audit_collector = None
    if config.routing_cost_audit:
        from routing_cost_audit import RoutingCostAuditCollector
        routing_cost_audit_collector = RoutingCostAuditCollector()
        routing_cost_audit_collector.attach(
            packet_engine=packet_engine, ledger=routing_transition_ledger, replay=routing_replay
        )
    routing_slots_executed = 0
    td3_noise_log = []
    routing_epsilon_log = []
    lambda_cost_used_log = []
    lambda_cost_after_episode_log = []
    mu_delay_used_log = []
    mu_delay_after_episode_log = []
    episode_metrics = []
    sr_movement_diagnostics = []
    sr_movement_episode_summaries = []
    dual_task_service_diagnostics = []
    trajectory_artifacts = []
    delay_diagnostic_artifacts = []
    packet_outcome_artifacts = (
        [] if packet_outcome_mode == PACKET_OUTCOME_MODE_BOUNDED else None
    )
    packet_outcome_streamed_episode_count = 0
    resume_checkpoint_compatibility = None
    if config.resume_dir is not None:
        if not os.path.isdir(config.resume_dir):
            raise FileNotFoundError(f"centralized checkpoint not found: {config.resume_dir}")
        restored = load_full_resume_checkpoint(
            config.resume_dir,
            td3=movement_agent,
            ddqn=ddqn,
            joint_replay=joint_replay,
            routing_replay=routing_replay,
            movement_state_dim=movement_state_dim,
            joint_action_dim=JOINT_ACTION_DIM,
            routing_state_dim=routing_state_dim,
            calibration=calibration,
            expected_experiment_metadata={
                "method_spec_fingerprint": method_spec.compatible_fingerprints,
                "training_seed": (
                    int(config.random_seed)
                    if config.random_seed is not None
                    else None
                ),
                **(
                    {"manifest_hash": scenario_manifest.content_hash}
                    if scenario_manifest is not None
                    else {}
                ),
                **(
                    {"llm_artifact_identity": llm_identity}
                    if llm_identity is not None
                    else {}
                ),
                **(
                    {"potential_artifact_identity": potential_identity}
                    if potential_identity is not None
                    else {}
                ),
                "evaluation_routing_strategy": evaluation_routing_strategy,
                "mutual_next_hop_guard_enabled": bool(
                    mutual_next_hop_guard
                ),
                "evaluation_routing_strategy_version": (
                    evaluation_routing_strategy["strategy_version"]
                ),
                "evaluation_routing_strategy_fingerprint": (
                    evaluation_routing_strategy["strategy_fingerprint"]
                ),
                "evaluation_routing_strategy_scope": (
                    evaluation_routing_strategy["scope"]
                ),
            },
            expected_formal_config=formal_config,
            current_training_manifest=scenario_manifest,
            current_training_manifest_segments=experiment_identity.get(
                "training_manifest_segments"
            ),
            training_run_directory=config.run_directory,
            rnd_explorer=rnd_explorer,
        )
        if getattr(joint_replay, "verify_factored", False):
            _verify_restore_factored_local(joint_replay, config.resume_dir, config.run_directory)
        training_state = restored["training_state"]
        saved_movement_lifecycle = training_state.get("movement_training_lifecycle")
        if saved_movement_lifecycle is not None:
            movement_lifecycle = MovementTrainingLifecycle(saved_movement_lifecycle)
            if movement_lifecycle.data["movement_environment_steps"] != int(training_state["total_joint_transitions"]):
                raise RuntimeError("movement lifecycle environment-step count conflicts with checkpoint")
        else:
            # Legacy checkpoints did not record first-event timestamps. Preserve
            # the restored counters and explicitly leave those events unknown.
            movement_lifecycle.data.update({
                "movement_environment_steps": int(training_state["total_joint_transitions"]),
                "critic_updates": int(movement_agent.num_critic_update_iteration),
                "actor_updates": int(movement_agent.num_actor_update_iteration),
                "target_critic_updates": int(getattr(movement_agent, "num_target_critic_update_iteration", movement_agent.num_actor_update_iteration)),
                "target_actor_updates": int(getattr(movement_agent, "num_target_actor_update_iteration", movement_agent.num_actor_update_iteration)),
                "first_events_before_resume_unknown": True,
            })
        if routing_cost_audit_collector is not None and training_state.get("routing_cost_audit_state") is not None:
            routing_cost_audit_collector = RoutingCostAuditCollector.from_state_dict(training_state["routing_cost_audit_state"])
            routing_cost_audit_collector.attach(
                packet_engine=packet_engine, ledger=routing_transition_ledger, replay=routing_replay
            )
        if llm_explorer is not None:
            explorer_state = training_state.get("llm_explorer_state")
            if explorer_state is None:
                raise RuntimeError(
                    "LLM explorer resume checkpoint lacks explorer state"
                )
            llm_explorer.load_state_dict(explorer_state)
        if routing_transition_ledger is not None:
            routing_transition_ledger.load_state_dict(
                training_state["routing_transition_state"]
            )
        try:
            rng_streams.load_state_dict(training_state["named_rng_state"])
        except KeyError as exc:
            raise RuntimeError(
                "resume checkpoint lacks named subsystem RNG state"
            ) from exc
        try:
            env.load_channel_state_dict(
                training_state["channel_lifecycle_state"]
            )
        except KeyError as exc:
            raise RuntimeError(
                "resume checkpoint lacks channel lifecycle state"
            ) from exc
        resume_checkpoint_compatibility = restored["horizon_compatibility"]
        start_episode = int(training_state["next_episode_index"])
        if method_spec.uses_dinkelbach:
            dinkelbach_state = DinkelbachBlockState.from_training_state(
                training_state,
                config,
                expected_completed_episodes=start_episode,
            )
            lambda_ee = float(dinkelbach_state.current_lambda)
        reward_log = list(training_state["reward_log"])
        delivered_log = list(training_state["delivered_log"])
        energy_log = list(training_state["energy_log"])
        lambda_used_log = list(training_state["lambda_used_log"])
        lambda_after_episode_log = list(
            training_state["lambda_after_episode_log"]
        )
        td3_delay_cost_state = TD3DelayCostState.from_training_state(
            training_state,
            config,
            require_state=bool(config.td3_delay_cost_enabled),
        )
        mu_delay_used_log = list(
            training_state.get("mu_delay_used_log", [0.0] * start_episode)
        )
        mu_delay_after_episode_log = list(
            training_state.get(
                "mu_delay_after_episode_log", [0.0] * start_episode
            )
        )
        if not (
            len(mu_delay_used_log)
            == len(mu_delay_after_episode_log)
            == start_episode
        ):
            raise RuntimeError(
                "TD3 delay-cost multiplier history is inconsistent with resume episode"
            )
        total_joint_transitions = int(training_state["total_joint_transitions"])
        routing_slots_executed = int(training_state["global_routing_slot"])
        td3_noise_log = list(training_state["td3_noise_log"])
        routing_epsilon_log = list(training_state["routing_epsilon_log"])
        if method_spec.learns_routing:
            routing_lifecycle = RoutingLearnerLifecycle.from_state(
                training_state.get("routing_lifecycle_state"),
                update_interval_slots=config.routing_update_interval_slots,
                gradient_steps_per_update=(
                    config.routing_gradient_steps_per_update
                ),
                warmup_transitions=config.routing_warmup_transitions,
            )
            if routing_lifecycle.global_slot_count != routing_slots_executed:
                raise RuntimeError(
                    "routing lifecycle slot counter is inconsistent with history"
                )
            if (
                routing_lifecycle.optimizer_update_count != ddqn.num_training
                or routing_lifecycle.target_update_count
                != ddqn.target_update_count
            ):
                raise RuntimeError(
                    "routing lifecycle update counters are inconsistent with agent state"
                )
        elif training_state.get("routing_lifecycle_state") is not None:
            raise RuntimeError(
                "random-routing checkpoint must not contain learner lifecycle state"
            )
        try:
            packet_engine.load_fov_ema_state(training_state["fov_ema_state"])
        except KeyError as exc:
            raise RuntimeError(
                "resume checkpoint lacks FOV EMA lifecycle state"
            ) from exc
        try:
            saved_sr_route_state = training_state["sr_route_state"]
        except KeyError as exc:
            raise RuntimeError(
                "resume checkpoint lacks SR route lifecycle state"
            ) from exc
        if (
            saved_sr_route_state.get("lifecycle_version")
            != SR_ROUTE_LIFECYCLE_VERSION
            or saved_sr_route_state.get("checkpoint_scope")
            != "episode_boundary_terminal_snapshot"
            or bool(saved_sr_route_state.get("mid_episode_checkpoint_supported"))
        ):
            raise RuntimeError("resume checkpoint SR route state is incompatible")
        if method_spec.routing == "safe_ddqn":
            try:
                lambda_cost_used_log = list(
                    training_state["lambda_cost_used_log"]
                )
                lambda_cost_after_episode_log = list(
                    training_state["lambda_cost_after_episode_log"]
                )
            except KeyError as exc:
                raise RuntimeError(
                    "safe-DDQN resume checkpoint lacks adaptive multiplier logs"
                ) from exc
            if not (
                len(lambda_cost_used_log)
                == len(lambda_cost_after_episode_log)
                == start_episode
            ):
                raise RuntimeError(
                    "safe-DDQN multiplier history is inconsistent with resume episode"
                )
        if history_identity is not None:
            if "training_history_rows" not in training_state:
                raise RuntimeError(
                    "exact-resume checkpoint has no persistent training history"
                )
            training_history_rows = prepare_training_history(
                config.run_directory,
                history_identity,
                checkpoint_rows=training_state["training_history_rows"],
            )
        expected_post_warmup = max(
            total_joint_transitions - movement_timing["movement_behavior_start_steps"], 0
        )
        if int(training_state["td3_post_warmup_transition"]) != expected_post_warmup:
            raise RuntimeError("TD3 exploration counter is inconsistent with replay history")
        expected_ddqn_slot = (
            routing_lifecycle.global_slot_count
            if routing_lifecycle is not None
            else 0
        )
        if int(training_state["ddqn_schedule_slot"]) != expected_ddqn_slot:
            raise RuntimeError("DDQN exploration counter is inconsistent with slot history")
        expected_exploration_state = {
            key: resolved_exploration[key]
            for key in (
                "exploration_schedule_version",
                "movement_exploration_decay_episodes",
                "routing_epsilon_decay_episodes",
                "resolved_movement_decay_steps",
                "resolved_routing_decay_slots",
                "movement_noise_start",
                "movement_noise_end",
                "routing_epsilon_start",
                "routing_epsilon_end",
            )
        }
        mismatches = {
            key: (training_state.get(key), value)
            for key, value in expected_exploration_state.items()
            if training_state.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                "checkpoint exploration schedule is incompatible: "
                f"{mismatches}"
            )
    elif history_identity is not None:
        training_history_rows = prepare_training_history(
            config.run_directory, history_identity
        )

    if diagnostic_controller is not None:
        diagnostic_controller.configure_models(locals())
        lambda_ee = float(dinkelbach_state.current_lambda)
    if runtime_observer is not None:
        if not callable(runtime_observer):
            raise TypeError("runtime_observer must be callable")
        runtime_observer(dict(movement_agent=movement_agent,ddqn=ddqn,
            joint_replay=joint_replay,routing_replay=routing_replay,config=config,
            movement_lifecycle=movement_lifecycle))

    schedule_counters_before = {
        "movement_post_warmup_transition_count": max(
            total_joint_transitions - movement_timing["movement_behavior_start_steps"], 0
        ),
        "routing_lifecycle_state": (
            routing_lifecycle.state_dict()
            if routing_lifecycle is not None
            else None
        ),
    }
    evaluation_state_before = (
        _evaluation_state_snapshot(
            movement_agent,
            ddqn,
            joint_replay,
            routing_replay,
            dinkelbach_state,
            schedule_counters_before,
        )
        if evaluation
        else None
    )
    rnd_evaluation_fingerprint_before = (
        rnd_explorer.fingerprint()
        if evaluation and rnd_explorer is not None
        else None
    )

    initial_log_length = len(reward_log)
    duplicate_target_assertions = 0
    environment_actor_calls = 0
    proposal_batches = 0
    energy_evaluations = 0
    terminal_joint_transitions = 0
    evaluation_observation_transition_index = 0
    td3_schedule_decay = resolved_exploration[
        "resolved_movement_decay_steps"
    ]
    ddqn_schedule_decay = resolved_exploration["resolved_routing_decay_slots"]
    delay_bound_steps = int(5.0 / config.routing_slot_seconds)

    ddqn_action_selections = 0
    executed_scenario_ids = []
    evaluation_indices = (
        tuple(int(index) for index in evaluation_episode_indices)
        if evaluation_episode_indices is not None else None
    )
    if evaluation_indices is not None and (
        not evaluation_indices or len(set(evaluation_indices)) != len(evaluation_indices)
        or any(index < 0 or index >= config.total_episodes for index in evaluation_indices)
    ):
        raise ValueError("evaluation episode indices must be unique valid scenario indices")
    for episode in (evaluation_indices if evaluation_indices is not None else range(start_episode, config.total_episodes)):
        if scenario_manifest is None:
            env.num_GT = int(
                env.environment_rng.integers(ROI_COUNT_MIN, ROI_COUNT_MAX + 1)
            )
            env.reset_environment()
            scenario_id = None
        else:
            scenario_entry = scenario_manifest.episodes[episode]
            env.apply_scenario_entry(scenario_entry)
            scenario_id = str(scenario_entry["scenario_id"])
        executed_scenario_ids.append(scenario_id)
        env.active_episode_index = int(episode)
        env.prepare_initial_movement_interval()
        if config.movement_control_variant == HEIGHT_FEASIBLE_ANTISAT:
            movement_agent.configure_height_control(
                [[float(env.uav_dict[uid].min_AGL), float(env.uav_dict[uid].max_AGL)]
                 for uid in range(env.num_UAV)],
                command_seconds=MOVEMENT_INTERVAL_SECONDS,
            )
        episode_height_control_summary = (
            HeightControlEpisodeSummary(config.movement_antisat_logit_limit,
                                        MOVEMENT_INTERVAL_SECONDS)
            if config.movement_control_variant == HEIGHT_FEASIBLE_ANTISAT else None
        )
        episode_dual_task_accumulator = (
            empty_dual_task_accumulator() if collect_sr_speed_diagnostics else None
        )
        packet_engine.reset_packet_state()
        if routing_execution_summary is not None:
            routing_execution_summary.begin_episode(episode)
        if routing_cost_audit_collector is not None:
            routing_cost_audit_collector.begin_episode(episode=episode + 1, scenario_id=scenario_id)
        episode_movement_diagnostics = (
            MovementEpisodeDiagnostics(episode, scenario_id, env.num_UAV)
            if config.record_movement_diagnostics else None
        )
        delay_diagnostic_collector = (
            DelayDiagnosticEpisodeCollector(
                scenario_id=scenario_id,
                episode_index=episode,
                routing_mode=config.routing_mode,
                num_uav=env.num_UAV,
            )
            if collect_delay_diagnostics
            else None
        )
        packet_engine.delay_diagnostic_observer = delay_diagnostic_collector
        if routing_loop_diagnostics is not None:
            routing_loop_diagnostics.begin_episode(
                roi_count=int(env.num_GT),
                scenario_id=scenario_id,
                episode_index=int(episode),
            )
        if routing_transition_ledger is not None:
            routing_transition_ledger.begin_episode()
        packet_engine.update_fov_ema(
            env, transition_marker=f"episode={episode},map_reset"
        )
        scenario_entry = (
            scenario_manifest.episodes[episode]
            if scenario_manifest is not None
            else None
        )
        scenario_rates = dict(
            (scenario_entry or {}).get("traffic_primitives", {})
        )
        resolved_episode_rates = {
            "FOV": (
                resolved_evaluation["traffic_rates_packets_per_second"]["FOV"]
                if resolved_evaluation["traffic_rates_packets_per_second"]["FOV"]
                is not None
                else float(scenario_rates.get("base_fov_packets_per_second", 5.0))
            ),
            "COM": (
                resolved_evaluation["traffic_rates_packets_per_second"]["COM"]
                if resolved_evaluation["traffic_rates_packets_per_second"]["COM"]
                is not None
                else float(scenario_rates.get("base_com_packets_per_second", 50.0))
            ),
        }
        episode_guidance = None
        if llm_explorer is not None:
            episode_sigma_start = movement_behavior_noise(
                max(
                    total_joint_transitions - movement_timing["movement_behavior_start_steps"],
                    0,
                ),
                td3_schedule_decay,
                evaluation=evaluation,
            )
            episode_routing_epsilon_start = (
                0.0
                if evaluation
                else routing_lifecycle.epsilon(ddqn_schedule_decay)
            )
            llm_environment_constants = (
                environment_definitions_state_rule
                if method_spec.llm_explorer_state_rule_enabled
                else environment_definitions_td3_only
                if method_spec.llm_explorer_td3_only_enabled
                else environment_definitions_v3
                if method_spec.llm_explorer_v3_enabled
                else environment_constants_and_definitions_first_gen_no_c10
                if method_spec.method_id
                == "td3_dinkelbach_llm_explorer_wo_c10_penalty"
                else environment_constants_and_definitions_first_gen
                if method_spec.llm_explorer_first_gen_enabled
                else environment_constants_and_definitions
            )(
                episode_seconds=config.episode_seconds,
                routing_slot_seconds=config.routing_slot_seconds,
                environment_width_m=env.env_width,
                environment_height_m=env.env_height,
                task_deadlines_seconds=resolved_evaluation[
                    "task_deadlines_seconds"
                ],
                sr_speed_mps=env.sr_speed_mps,
                mutual_next_hop_guard=mutual_next_hop_guard,
            )
            if method_spec.llm_explorer_first_gen_enabled:
                llm_environment_constants[
                    "resolved_traffic_rates_packets_per_second"
                ] = dict(resolved_episode_rates)
            episode_guidance = llm_explorer.begin_episode(
                episode_index=episode,
                total_joint_transitions=total_joint_transitions,
                sigma_episode_start=episode_sigma_start,
                routing_epsilon=episode_routing_epsilon_start,
                current_observable_initial_state=(
                    build_observable_initial_state_td3_only(env, packet_engine)
                    if method_spec.llm_explorer_state_rule_enabled
                    else build_observable_initial_state_td3_only(env, packet_engine)
                    if method_spec.llm_explorer_td3_only_enabled
                    else build_observable_initial_state_v3(env, packet_engine)
                    if method_spec.llm_explorer_v3_enabled
                    else build_observable_initial_state(env, packet_engine)
                ),
                environment_constants=llm_environment_constants,
            )
        env.com_offered_rate_bps = (
            float(resolved_episode_rates["COM"]) * COM_PACKET_SIZE_BITS
        )
        latest_active_links = []
        trajectory_history = [
            _trajectory_state(
                env,
                actual_time_seconds=0.0,
                target_uav_id=trajectory_target_uav_id,
                active_links=latest_active_links,
            )
        ]
        pending_snapshot_times = list(requested_snapshot_times)
        episode_snapshots = []
        first_discovery_time_by_roi_s = {}
        env.lambda_EE_global = float(lambda_ee)
        episode_lambda = float(lambda_ee)
        episode_mu_delay = float(td3_delay_cost_state.current_mu_delay)
        episode_deadline_eligible_count = 0
        episode_deadline_violated_count = 0
        episode_normalized_delay_cost = 0.0
        episode_rate_ledger = EpisodeRateLedger() if rate_mode else None
        episode_rate_interval_total = 0.0
        packet_engine.episode_rate_episode_id = int(episode)
        episode_weighted_delay_cost = 0.0
        episode_delivered_mbits = 0.0
        episode_energy = 0.0
        episode_reward = 0.0
        episode_existing_movement_reward = 0.0
        episode_llm_extra_reward = 0.0
        episode_potential_shaping = 0.0
        episode_raw_reward_stats = (
            MergeableMoments() if potential_runtime is not None else None
        )
        potential_component_stats = (
            [
                {
                    "weighted_potential": MergeableMoments(),
                    "ordinary_shaping": MergeableMoments(),
                    "terminal_shaping": MergeableMoments(),
                }
                for _ in range(potential_runtime.component_count)
            ]
            if potential_runtime is not None
            else None
        )
        episode_actor_updates_before = int(movement_agent.num_actor_update_iteration)
        episode_critic_updates_before = int(movement_agent.num_critic_update_iteration)
        episode_joint_transitions_before = int(total_joint_transitions)
        episode_routing_reward_total_added_before = (
            int(routing_replay.total_added)
            if routing_replay is not None
            else 0
        )
        episode_routing_cost_total_added_before = (
            int(routing_replay.path_cost_total_added)
            if routing_replay is not None
            else 0
        )
        episode_routing_reward_updates_before = int(
            getattr(ddqn, "reward_optimizer_update_count", 0)
        )
        episode_routing_cost_updates_before = int(
            getattr(ddqn, "cost_optimizer_update_count", 0)
        )
        episode_routing_training_diagnostics = (
            RoutingTrainingEpisodeDiagnostics()
            if config.routing_training_diagnostics
            else None
        )
        episode_rnd_raw_errors = []
        episode_rnd_normalized_bonuses = []
        episode_rnd_weighted_bonuses = []
        episode_rnd_predictor_losses = []
        episode_llm_feature_contributions = (
            np.zeros(llm_runtime.feature_count, dtype=np.float64)
            if llm_runtime is not None
            else None
        )
        episode_warmup_random_action_intervals = 0
        episode_behavior_noise_values = []
        episode_routing_slots_executed_before = int(routing_slots_executed)
        episode_routing_reward = 0.0
        episode_c9_penalty_sum = 0.0
        episode_c9_penalty_samples = 0
        episode_c10_penalty_sum = 0.0
        episode_c10_penalty_samples = 0
        episode_com_range_penalty_sum = 0.0
        episode_com_range_penalty_samples = 0
        episode_c9_satisfied_pairs = 0
        episode_c9_violated_pairs = 0
        episode_c10_satisfied_pairs = 0
        episode_c10_violated_pairs = 0
        episode_com_in_range_pairs = 0
        episode_com_out_of_range_pairs = 0
        episode_c9_step_mean_sum = 0.0
        episode_c10_step_mean_sum = 0.0
        episode_com_step_raw_mean_sum = 0.0
        episode_com_step_weighted_penalty_sum = 0.0
        episode_applied_constraint_penalty_sum = 0.0
        episode_base_movement_reward = 0.0
        episode_final_movement_reward = 0.0
        episode_lambda_cost = (
            float(ddqn.lambda_cost)
            if method_spec.routing == "safe_ddqn"
            else None
        )
        violation_stats = {
            "FOV": {
                "timely_delivered_packets": 0,
                "deadline_violated_packets": 0,
            },
            "COM": {
                "timely_delivered_packets": 0,
                "deadline_violated_packets": 0,
            },
        }
        pending_routing_transitions = (
            {} if routing_transition_ledger is None else None
        )
        expected_next_movement_state = None
        expected_next_movement_mask = None

        diagnostic_start_interval = 0
        if diagnostic_controller is not None:
            restored_diagnostic_context = diagnostic_controller.restore_runtime(locals())
            if restored_diagnostic_context is not None:
                # Explicit assignments restore fast locals; locals().update is unsafe.
                ddqn_action_selections = restored_diagnostic_context["ddqn_action_selections"]
                delay_diagnostic_collector = restored_diagnostic_context["delay_diagnostic_collector"]
                energy_evaluations = restored_diagnostic_context["energy_evaluations"]
                env = restored_diagnostic_context["env"]
                environment_actor_calls = restored_diagnostic_context["environment_actor_calls"]
                episode_actor_updates_before = restored_diagnostic_context["episode_actor_updates_before"]
                episode_applied_constraint_penalty_sum = restored_diagnostic_context["episode_applied_constraint_penalty_sum"]
                episode_base_movement_reward = restored_diagnostic_context["episode_base_movement_reward"]
                episode_behavior_noise_values = restored_diagnostic_context["episode_behavior_noise_values"]
                episode_c10_penalty_samples = restored_diagnostic_context["episode_c10_penalty_samples"]
                episode_c10_penalty_sum = restored_diagnostic_context["episode_c10_penalty_sum"]
                episode_c10_satisfied_pairs = restored_diagnostic_context["episode_c10_satisfied_pairs"]
                episode_c10_step_mean_sum = restored_diagnostic_context["episode_c10_step_mean_sum"]
                episode_c10_violated_pairs = restored_diagnostic_context["episode_c10_violated_pairs"]
                episode_c9_penalty_samples = restored_diagnostic_context["episode_c9_penalty_samples"]
                episode_c9_penalty_sum = restored_diagnostic_context["episode_c9_penalty_sum"]
                episode_c9_satisfied_pairs = restored_diagnostic_context["episode_c9_satisfied_pairs"]
                episode_c9_step_mean_sum = restored_diagnostic_context["episode_c9_step_mean_sum"]
                episode_c9_violated_pairs = restored_diagnostic_context["episode_c9_violated_pairs"]
                episode_com_in_range_pairs = restored_diagnostic_context["episode_com_in_range_pairs"]
                episode_com_out_of_range_pairs = restored_diagnostic_context["episode_com_out_of_range_pairs"]
                episode_com_range_penalty_samples = restored_diagnostic_context["episode_com_range_penalty_samples"]
                episode_com_range_penalty_sum = restored_diagnostic_context["episode_com_range_penalty_sum"]
                episode_com_step_raw_mean_sum = restored_diagnostic_context["episode_com_step_raw_mean_sum"]
                episode_com_step_weighted_penalty_sum = restored_diagnostic_context["episode_com_step_weighted_penalty_sum"]
                episode_critic_updates_before = restored_diagnostic_context["episode_critic_updates_before"]
                episode_deadline_eligible_count = restored_diagnostic_context["episode_deadline_eligible_count"]
                episode_deadline_violated_count = restored_diagnostic_context["episode_deadline_violated_count"]
                episode_delivered_mbits = restored_diagnostic_context["episode_delivered_mbits"]
                episode_dual_task_accumulator = restored_diagnostic_context["episode_dual_task_accumulator"]
                episode_energy = restored_diagnostic_context["episode_energy"]
                episode_existing_movement_reward = restored_diagnostic_context["episode_existing_movement_reward"]
                episode_final_movement_reward = restored_diagnostic_context["episode_final_movement_reward"]
                episode_guidance = restored_diagnostic_context["episode_guidance"]
                episode_joint_transitions_before = restored_diagnostic_context["episode_joint_transitions_before"]
                episode_lambda = restored_diagnostic_context["episode_lambda"]
                episode_lambda_cost = restored_diagnostic_context["episode_lambda_cost"]
                episode_llm_extra_reward = restored_diagnostic_context["episode_llm_extra_reward"]
                episode_llm_feature_contributions = restored_diagnostic_context["episode_llm_feature_contributions"]
                episode_movement_diagnostics = restored_diagnostic_context["episode_movement_diagnostics"]
                episode_mu_delay = restored_diagnostic_context["episode_mu_delay"]
                episode_normalized_delay_cost = restored_diagnostic_context["episode_normalized_delay_cost"]
                episode_potential_shaping = restored_diagnostic_context["episode_potential_shaping"]
                episode_raw_reward_stats = restored_diagnostic_context["episode_raw_reward_stats"]
                episode_reward = restored_diagnostic_context["episode_reward"]
                episode_rnd_normalized_bonuses = restored_diagnostic_context["episode_rnd_normalized_bonuses"]
                episode_rnd_predictor_losses = restored_diagnostic_context["episode_rnd_predictor_losses"]
                episode_rnd_raw_errors = restored_diagnostic_context["episode_rnd_raw_errors"]
                episode_rnd_weighted_bonuses = restored_diagnostic_context["episode_rnd_weighted_bonuses"]
                episode_routing_cost_total_added_before = restored_diagnostic_context["episode_routing_cost_total_added_before"]
                episode_routing_cost_updates_before = restored_diagnostic_context["episode_routing_cost_updates_before"]
                episode_routing_reward = restored_diagnostic_context["episode_routing_reward"]
                episode_routing_reward_total_added_before = restored_diagnostic_context["episode_routing_reward_total_added_before"]
                episode_routing_reward_updates_before = restored_diagnostic_context["episode_routing_reward_updates_before"]
                episode_routing_slots_executed_before = restored_diagnostic_context["episode_routing_slots_executed_before"]
                episode_routing_training_diagnostics = restored_diagnostic_context["episode_routing_training_diagnostics"]
                episode_snapshots = restored_diagnostic_context["episode_snapshots"]
                episode_warmup_random_action_intervals = restored_diagnostic_context["episode_warmup_random_action_intervals"]
                episode_weighted_delay_cost = restored_diagnostic_context["episode_weighted_delay_cost"]
                evaluation_observation_transition_index = restored_diagnostic_context["evaluation_observation_transition_index"]
                expected_next_movement_mask = restored_diagnostic_context["expected_next_movement_mask"]
                expected_next_movement_state = restored_diagnostic_context["expected_next_movement_state"]
                first_discovery_time_by_roi_s = restored_diagnostic_context["first_discovery_time_by_roi_s"]
                latest_active_links = restored_diagnostic_context["latest_active_links"]
                movement_lifecycle = restored_diagnostic_context["movement_lifecycle"]
                packet_engine = restored_diagnostic_context["packet_engine"]
                pending_routing_transitions = restored_diagnostic_context["pending_routing_transitions"]
                pending_snapshot_times = restored_diagnostic_context["pending_snapshot_times"]
                potential_component_stats = restored_diagnostic_context["potential_component_stats"]
                proposal_batches = restored_diagnostic_context["proposal_batches"]
                resolved_episode_rates = restored_diagnostic_context["resolved_episode_rates"]
                rng_streams = restored_diagnostic_context["rng_streams"]
                routing_lifecycle = restored_diagnostic_context["routing_lifecycle"]
                routing_slots_executed = restored_diagnostic_context["routing_slots_executed"]
                routing_transition_ledger = restored_diagnostic_context["routing_transition_ledger"]
                scenario_entry = restored_diagnostic_context["scenario_entry"]
                scenario_id = restored_diagnostic_context["scenario_id"]
                scenario_rates = restored_diagnostic_context["scenario_rates"]
                terminal_joint_transitions = restored_diagnostic_context["terminal_joint_transitions"]
                total_joint_transitions = restored_diagnostic_context["total_joint_transitions"]
                trajectory_history = restored_diagnostic_context["trajectory_history"]
                violation_stats = restored_diagnostic_context["violation_stats"]
                diagnostic_start_interval = int(restored_diagnostic_context["interval"])

        for interval in range(diagnostic_start_interval, config.episode_seconds):
            if env.channel.movement_interval_index != interval:
                raise AssertionError(
                    "movement decision does not reuse its boundary-prepared channel state"
                )

            rate_interval_steps = [] if rate_mode else None
            backlog_before = _active_backlog(packet_engine)
            try:
                physical_state = get_global_movement_state(
                    env,
                    packet_engine,
                    backlog_before,
                    c_ref_com,
                    remaining_time=normalized_remaining_time(
                        config.episode_seconds, interval
                    ),
                )
                original_state = apply_observation_strategy(
                    physical_state,
                    method_spec.task_observation,
                    "movement",
                )
                current_movement_mask = movement_mask_from_state(physical_state)
                # VERIFICATION-ONLY (P3): pre-action potential Phi(s) under the current assignment.
                verify_phi_pre = (
                    _verify_pbrs_potential_from_parts(movement_constraint_penalties(env))
                    if os.environ.get("UAV_VERIFY_PBRS") == "1"
                    else None
                )
                diagnostic_roles = (
                    role_names(physical_state, env.num_UAV)
                    if episode_movement_diagnostics is not None else None
                )
                current_auxiliary_snapshot = (
                    capture_replay_snapshot(env, packet_engine, float(interval))
                    if (not evaluation and method_spec.learns_movement)
                    or config.record_movement_diagnostics
                    or transition_observer is not None
                    or method_spec.llm_enabled
                    or method_spec.potential_enabled
                    else None
                )
                llm_extra_reward = 0.0
                llm_features = None
                if llm_runtime is not None:
                    current_obs = build_online_obs(
                        original_state,
                        current_movement_mask,
                        current_auxiliary_snapshot,
                        interface_version=llm_runtime.observation_interface_version,
                    )
                    current_extra, llm_extra_reward = (
                        _evaluate_llm_observation(
                            llm_runtime,
                            current_obs,
                            config,
                            episode,
                            interval,
                            "current",
                        )
                    )
                    llm_features = current_extra
                    state = np.concatenate(
                        (original_state, current_extra), dtype=np.float32
                    )
                else:
                    state = original_state
                if rate_mode:
                    state = append_movement_context(state, episode_rate_ledger.V,
                        episode_rate_ledger.N, episode_mu_delay * config.episode_rate_K_move,
                        episode_lambda, rate_scales)
                current_potential_components = None
                if potential_runtime is not None:
                    current_potential_components = potential_runtime.evaluate(
                        build_potential_obs(
                            original_state,
                            current_movement_mask,
                            current_auxiliary_snapshot,
                            interface_version=potential_runtime.observation_interface_version,
                        )
                    )
            except ValueError as exc:
                if "duplicate" in str(exc):
                    duplicate_target_assertions += 1
                raise
            if expected_next_movement_state is not None:
                if not np.array_equal(state, expected_next_movement_state):
                    raise AssertionError(
                        "movement replay next_state differs from the next policy observation"
                    )
                if not np.array_equal(
                    current_movement_mask, expected_next_movement_mask
                ):
                    raise AssertionError(
                        "movement replay next mask differs from the next policy mask"
                    )
                expected_next_movement_state = None
                expected_next_movement_mask = None

            if diagnostic_controller is not None:
                diagnostic_controller.observe_boundary(locals())

            movement_action_diagnostics = None
            behavior_noise = None
            if diagnostic_controller is not None:
                raw_joint_action = diagnostic_controller.select_action(locals())
                action_source = diagnostic_controller.action_source
                environment_actor_calls += int(diagnostic_controller.actor_used)
            elif method_spec.agent == "random":
                action_source = "random_method"
                raw_joint_action = sample_random_joint_action(
                    JOINT_ACTION_DIM,
                    rng_streams.numpy(
                        "evaluation_random_movement"
                        if evaluation
                        else "random_movement"
                    ),
                )
            elif evaluation and os.environ.get("UAV_VERIFY_EVAL_RANDOM_MOVEMENT") == "1":
                # VERIFICATION-ONLY: checkpoint routing with warmup-style
                # uniform random movement, to isolate the movement policy.
                action_source = "verify_uniform_random_movement"
                raw_joint_action = rng_streams.numpy(
                    "evaluation_random_movement"
                ).uniform(-1.0, 1.0, size=JOINT_ACTION_DIM).astype(np.float32)
            elif evaluation and os.environ.get("UAV_VERIFY_EVAL_HEURISTIC_MOVEMENT") in ("goto", "hover"):
                # VERIFICATION-ONLY: checkpoint routing with rule-based movement.
                heuristic_mode = os.environ["UAV_VERIFY_EVAL_HEURISTIC_MOVEMENT"]
                action_source = f"verify_heuristic_{heuristic_mode}_movement"
                raw_joint_action = _verify_heuristic_joint_action(
                    env, current_movement_mask, heuristic_mode
                )
            elif evaluation:
                action_source = (
                    "evaluation_policy_with_sampling_noise"
                    if sampling_mode
                    else "evaluation_deterministic_policy"
                )
                if (episode_movement_diagnostics is not None or episode_height_control_summary is not None) and method_spec.agent == "td3":
                    raw_joint_action, movement_action_diagnostics = movement_agent.select_action(
                        state, add_noise=sampling_mode,
                        noise_std=(float(sampling_noise_std) if sampling_mode else 0.0),
                        return_diagnostics=True,
                    )
                else:
                    raw_joint_action = movement_agent.select_action(
                        state,
                        add_noise=sampling_mode,
                        noise_std=(float(sampling_noise_std) if sampling_mode else 0.0),
                    )
                if sampling_mode:
                    td3_noise_log.append(float(sampling_noise_std))
                environment_actor_calls += 1
            elif _uses_warmup_random_action(
                total_joint_transitions, movement_timing["movement_behavior_start_steps"]
            ) or os.environ.get("UAV_VERIFY_TRAIN_RANDOM_MOVEMENT") == "1":
                # VERIFICATION-ONLY (UAV_VERIFY_TRAIN_RANDOM_MOVEMENT=1): uniform random movement for the whole
                # training run (the warm-up behaviour, never switched off); the movement learner is not updated.
                action_source = "warmup_random"
                episode_warmup_random_action_intervals += 1
                raw_joint_action = rng_streams.numpy(
                    "movement_exploration"
                ).uniform(-1.0, 1.0, size=JOINT_ACTION_DIM).astype(np.float32)
            else:
                action_source = "actor_plus_gaussian_exploration"
                behavior_noise = movement_behavior_noise(
                    total_joint_transitions - movement_timing["movement_behavior_start_steps"],
                    td3_schedule_decay,
                )
                if llm_explorer is not None:
                    if method_spec.llm_explorer_state_rule_enabled:
                        state_rule_active = bool(
                            episode_guidance["enabled"]
                            and not episode_guidance["td3_fallback"]
                        )
                        if state_rule_active:
                            action_source = (
                                "actor_plus_state_rule_bias_plus_gaussian_exploration"
                            )
                        raw_joint_action, movement_action_diagnostics = (
                            movement_agent.select_action(
                                state,
                                add_noise=True,
                                noise_std=behavior_noise,
                                mean_bias_provider=(
                                    (
                                        lambda actor_action: llm_explorer.evaluate_movement_bias(
                                            env,
                                            current_auxiliary_snapshot,
                                            current_movement_mask,
                                            actor_action,
                                            sigma_episode_start=episode_sigma_start,
                                            episode_seconds=config.episode_seconds,
                                        )
                                    )
                                    if state_rule_active
                                    else None
                                ),
                                mean_bias_bound=(
                                    episode_sigma_start
                                    if state_rule_active
                                    else None
                                ),
                                return_diagnostics=True,
                            )
                        )
                    elif (
                        method_spec.llm_explorer_annealed_enabled
                        and not episode_guidance["enabled"]
                    ):
                        raw_joint_action, movement_action_diagnostics = (
                            movement_agent.select_action(
                                state,
                                add_noise=True,
                                noise_std=behavior_noise,
                                return_diagnostics=True,
                            )
                        )
                    else:
                        applied_bias = (
                            (
                                episode_guidance["td3_bias_effective"].reshape(-1)
                                if method_spec.llm_explorer_annealed_enabled
                                else episode_guidance["td3_bias"].reshape(-1)
                            )
                            if episode_guidance["enabled"]
                            and not episode_guidance["td3_fallback"]
                            else None
                        )
                        if applied_bias is not None:
                            action_source = "actor_plus_llm_bias_plus_gaussian_exploration"
                        raw_joint_action, movement_action_diagnostics = (
                            movement_agent.select_action(
                                state,
                                add_noise=True,
                                noise_std=behavior_noise,
                                mean_bias=applied_bias,
                                mean_bias_bound=episode_sigma_start,
                                return_diagnostics=True,
                            )
                        )
                else:
                    if (episode_movement_diagnostics is not None or episode_height_control_summary is not None) and method_spec.agent == "td3":
                        raw_joint_action, movement_action_diagnostics = movement_agent.select_action(
                            state, add_noise=True, noise_std=behavior_noise,
                            return_diagnostics=True,
                        )
                    else:
                        raw_joint_action = movement_agent.select_action(
                            state, add_noise=True, noise_std=behavior_noise
                        )
                td3_noise_log.append(behavior_noise)
                episode_behavior_noise_values.append(float(behavior_noise))
                environment_actor_calls += 1
            if not evaluation and method_spec.learns_movement:
                movement_lifecycle.observe_control(
                    total_joint_transitions, episode, interval,
                    "random" if action_source == "warmup_random" else "actor",
                    active_uav_count=int(np.count_nonzero(current_movement_mask)),
                )
            projected_action = project_joint_action(
                raw_joint_action, movement_mask=current_movement_mask
            )
            # This policy-to-command conversion is intentionally NOT a replay
            # canonicalizer: it occurs once per one-second held action only.
            if episode_height_control_summary is not None:
                height_policy_parameter = projected_action.copy()
                height_positions = np.asarray(
                    [env.uav_dict[uid].z_u for uid in range(env.num_UAV)], dtype=np.float64
                )
                height_lowers = np.asarray(
                    [env.uav_dict[uid].min_AGL for uid in range(env.num_UAV)], dtype=np.float64
                )
                height_uppers = np.asarray(
                    [env.uav_dict[uid].max_AGL for uid in range(env.num_UAV)], dtype=np.float64
                )
                projected_action = policy_to_feasible_command(
                    projected_action, movement_mask=current_movement_mask,
                    heights=height_positions, lower_bounds=height_lowers,
                    upper_bounds=height_uppers, command_seconds=MOVEMENT_INTERVAL_SECONDS,
                    variant=config.movement_control_variant,
                )
                episode_height_control_summary.observe_command(
                    policy_parameter=height_policy_parameter, feasible_command=projected_action,
                    movement_mask=current_movement_mask, heights=height_positions,
                    lower_bounds=height_lowers, upper_bounds=height_uppers,
                    action_source=action_source, actor_diagnostics=movement_action_diagnostics,
                )
            # Replay stores the final normalized policy command, not a value
            # reconstructed from the physical displacement after constraints.
            # Keep a detached copy before decoding or environment execution.
            replay_policy_command_action = policy_command_replay_action(
                projected_action,
                current_movement_mask,
            )
            movement_explorer_record = None
            if llm_explorer is not None:
                movement_explorer_record = build_movement_decision_record(
                    env,
                    episode_index=episode,
                    interval_index=interval,
                    movement_mask=current_movement_mask,
                    action_source=action_source,
                    policy_projected_action=replay_policy_command_action,
                    actor_action=(
                        movement_action_diagnostics["actor_action"]
                        if movement_action_diagnostics is not None
                        else None
                    ),
                    applied_bias=(
                        movement_action_diagnostics["mean_bias"]
                        if movement_action_diagnostics is not None
                        else None
                    ),
                    td3_guidance_active=(
                        method_spec.llm_explorer_first_gen_enabled
                        and bool(episode_guidance.get("enabled", False))
                        and not bool(episode_guidance.get("td3_fallback", True))
                    ),
                    noise_std=behavior_noise,
                    auxiliary_snapshot=(
                        current_auxiliary_snapshot
                        if method_spec.llm_explorer_first_gen_enabled
                        else None
                    ),
                    action_diagnostics=(
                        movement_action_diagnostics
                        if method_spec.llm_explorer_first_gen_enabled
                        else None
                    ),
                )
                if (
                    method_spec.llm_explorer_state_rule_enabled
                    and not evaluation
                ):
                    llm_explorer.observe_movement_boundary(
                        env,
                        current_auxiliary_snapshot,
                        current_movement_mask,
                        (
                            movement_action_diagnostics["actor_action"]
                            if movement_action_diagnostics is not None
                            else None
                        ),
                        episode_seconds=config.episode_seconds,
                    )
                    runtime_rows = {
                        int(item["uav_id"]): item
                        for item in llm_explorer.consume_last_runtime_rows()
                    }
                    for item in movement_explorer_record["uavs"]:
                        item["state_rule"] = runtime_rows.get(
                            int(item["uav_id"]),
                            {
                                "uav_id": int(item["uav_id"]),
                                "movement_mask": bool(item["movement_mask"]),
                                "raw_bias": [0.0, 0.0, 0.0],
                                "bounded_bias": [0.0, 0.0, 0.0],
                                "effective_bias": [0.0, 0.0, 0.0],
                                "clipped_components": 0,
                                "runtime_failure": None,
                                "evaluation_status": "feature_capture_unavailable",
                                "trace": {
                                    "conditions_evaluated": 0,
                                    "conditions_true": 0,
                                    "short_circuits": 0,
                                },
                                "features": None,
                            },
                        )
            velocity_commands = decode_joint_velocity_commands(
                movement_agent, replay_policy_command_action.copy()
            )
            search_uav_ids = set(env.search_path_manager.active_search_uavs())
            if any(bool(current_movement_mask[uav_id]) for uav_id in search_uav_ids):
                raise RuntimeError(
                    "Search UAV is simultaneously controlled by the movement policy"
                )
            velocity_commands = env.search_path_manager.apply_control(
                velocity_commands, interval
            )
            interval_initial_positions = np.asarray(
                [env.uav_dict[uav_id].get_position() for uav_id in range(env.num_UAV)],
                dtype=np.float64,
            )
            env.update_source_uavs()
            interval_energies = np.zeros(env.num_UAV, dtype=np.float64)
            interval_delivered_bits = 0.0
            interval_visited_before = env.visited_bitmap.copy()
            interval_transition_batches = []
            found_before = {
                int(gt.id) for gt in env.gts if bool(gt.is_found)
            }
            for routing_slot in range(MOVEMENT_CONTROL_INTERVAL):
                absolute_slot = interval * MOVEMENT_CONTROL_INTERVAL + routing_slot
                slot_start_time = (
                    float(absolute_slot) * config.routing_slot_seconds
                )
                # The committed position is used by packet service beginning
                # at this slot boundary, so mobility observation and routing
                # must share the exact same simulation timestamp.
                # All UAV proposals come from one substep snapshot. The same
                # decoded command is held across all four 0.25-second slots.
                proposals = build_velocity_substep_proposals(
                    env, velocity_commands, config.routing_slot_seconds
                )
                if (
                    env.permanent_gs_gateway_uav_id in search_uav_ids
                    and proposals[env.permanent_gs_gateway_uav_id].get(
                        "gateway_projection_applied", False
                    )
                ):
                    raise RuntimeError(
                        "Search Path Manager produced an illegal UAV 0 waypoint; "
                        "silent gateway clipping is forbidden"
                    )
                proposal_batches += 1
                if episode_movement_diagnostics is not None:
                    episode_movement_diagnostics.observe_substep(
                        diagnostic_roles, velocity_commands, proposals,
                        config.routing_slot_seconds,
                    )
                substep_energies = apply_joint_movement_proposals(
                    env,
                    proposals,
                    step_time=config.routing_slot_seconds,
                    observation_time_seconds=slot_start_time,
                )
                interval_energies += substep_energies
                energy_evaluations += int(substep_energies.size)
                # Channel geometry is refreshed after each actual projected
                # displacement and before that substep's routing decision.
                env.update_u2u_channels()
                env.update_u2g_channels()
                diagnostics_this_slot = (
                    search_diagnostics_sink is not None
                    and routing_slot == MOVEMENT_CONTROL_INTERVAL - 1
                )
                fov_transitions = _mark_search_observations(
                    env,
                    search_diagnostics_sink=(
                        search_diagnostics_sink if diagnostics_this_slot else None
                    ),
                    search_diagnostics_context=(
                        {
                            "method_id": method_spec.method_id,
                            "scenario_id": scenario_id,
                            "episode_index": episode,
                            "interval_index": interval,
                            "time_seconds": float(interval + 1),
                            "discovered_roi_ids_before": found_before,
                            "interval_initial_positions": interval_initial_positions,
                            "footprint_transition_batches": tuple(
                                interval_transition_batches
                            ),
                        }
                        if diagnostics_this_slot
                        else None
                    ),
                    diagnostics_visited_before=(
                        interval_visited_before if diagnostics_this_slot else None
                    ),
                    effective_visit_interval_index=interval,
                    transition_visited_snapshot=(
                        interval_visited_before
                        if routing_slot == MOVEMENT_CONTROL_INTERVAL - 1
                        else None
                    ),
                    observation_time_seconds=(
                        float(
                            interval * MOVEMENT_CONTROL_INTERVAL
                            + routing_slot
                            + 1
                        )
                        * config.routing_slot_seconds
                    ),
                )
                if episode_dual_task_accumulator is not None:
                    observe_dual_task_service(
                        env,
                        episode_dual_task_accumulator,
                        config.routing_slot_seconds,
                    )
                if fov_transitions:
                    interval_transition_batches.append(fov_transitions)
                slot_epsilon = (
                    0.0
                    if evaluation or not method_spec.learns_routing
                    else routing_lifecycle.epsilon(ddqn_schedule_decay)
                )
                routing_epsilon_log.append(slot_epsilon)
                final_slot = (
                    interval == config.episode_seconds - 1
                    and routing_slot == MOVEMENT_CONTROL_INTERVAL - 1
                )
                (
                    delivered_bits,
                    routing_reward,
                    action_selections,
                    latest_active_links,
                ) = _run_routing_slot(
                    env,
                    packet_engine,
                    ddqn,
                    routing_replay,
                    None,
                    current_time=slot_start_time,
                    done=final_slot,
                    delay_bound_steps=delay_bound_steps,
                    violation_stats=violation_stats,
                    epsilon=slot_epsilon,
                    write_replay=(not evaluation and method_spec.learns_routing),
                    task_observation_mode=method_spec.task_observation,
                    traffic_rate_overrides=resolved_episode_rates,
                    pending_routing_transitions=pending_routing_transitions,
                    routing_transition_ledger=routing_transition_ledger,
                    episode_rate_ledger=episode_rate_ledger,
                    rate_context_scales=rate_scales,
                    episode_rate_steps=rate_interval_steps,
                    routing_execution_summary=routing_execution_summary,
                    routing_q_score_accumulator=routing_q_score_accumulator,
                    routing_q_score_context=(
                        {
                            "scenario_id": scenario_id,
                            "episode_index": episode,
                            "slot_index": absolute_slot,
                        }
                        if routing_q_score_accumulator is not None
                        else None
                    ),
                    routing_training_diagnostics=(
                        episode_routing_training_diagnostics
                    ),
                    exploration_prior=(
                        _llm_routing_exploration_prior(
                            method_spec, llm_explorer, episode_guidance
                        )
                    ),
                    exploration_guidance_kind=(
                        "routing_weights"
                        if method_spec.llm_explorer_first_gen_enabled
                        and episode_guidance is not None
                        and episode_guidance.get("routing_weights") is not None
                        else None
                    ),
                    exploration_prior_weight=(
                        episode_guidance.get("routing_alpha", 0.0)
                        if method_spec.llm_explorer_v3_enabled
                        and episode_guidance is not None
                        else FIRST_GEN_ROUTING_PRIOR_WEIGHT
                        if method_spec.llm_explorer_first_gen_enabled
                        else 0.8
                    ),
                    zero_prior_mass_callback=(
                        llm_explorer.record_zero_legal_prior_mass
                        if llm_explorer is not None
                        and not method_spec.llm_explorer_movement_only_enabled
                        else None
                    ),
                    routing_decision_observer=(
                        llm_explorer.record_routing
                        if llm_explorer is not None
                        else None
                    ),
                    routing_slot_observer=(
                        llm_explorer.record_slot_service
                        if method_spec.llm_explorer_state_rule_enabled
                        or method_spec.llm_explorer_first_gen_enabled
                        else None
                    ),
                    first_gen_slot_service_observer=(
                        method_spec.llm_explorer_first_gen_enabled
                    ),
                    record_current_expected_capacities=(
                        method_spec.llm_explorer_state_rule_enabled
                        or method_spec.llm_explorer_first_gen_enabled
                    ),
                    stall_diagnostic_context={
                        "episode": episode + 1,
                        "slot_index": absolute_slot,
                    },
                    routing_loop_diagnostics=routing_loop_diagnostics,
                    delay_diagnostics=delay_diagnostic_collector,
                    mutual_next_hop_guard=mutual_next_hop_guard,
                )
                ddqn_action_selections += action_selections
                interval_delivered_bits += delivered_bits
                episode_routing_reward += routing_reward
                routing_slots_executed += 1
                if not evaluation and method_spec.learns_routing:
                    routing_lifecycle.complete_slot(
                        ddqn, routing_replay, config.batch_size
                    )
                    if episode_routing_training_diagnostics is not None:
                        episode_routing_training_diagnostics.add_optimizer_events(
                            ddqn.drain_training_diagnostic_events()
                        )

            if fov_transitions:
                packet_engine.process_fov_transitions(
                    env,
                    transition_marker=f"episode={episode},interval={interval}",
                    footprint_transitions=fov_transitions,
                )

            interval_final_positions = np.asarray(
                [
                    env.uav_dict[uav_id].get_position()
                    for uav_id in range(env.num_UAV)
                ],
                dtype=np.float64,
            )
            actual_displacement_m = (
                interval_final_positions - interval_initial_positions
            )
            actual_all_controller_normalized_action = (
                executed_joint_action_from_displacement(
                    interval_initial_positions,
                    interval_final_positions,
                    MOVEMENT_INTERVAL_SECONDS,
                )
            )
            actual_executed_normalized_action = (
                env.search_path_manager.mask_actual_action_for_policy_diagnostics(
                    actual_all_controller_normalized_action,
                    current_movement_mask,
                    HOVER_ACTION,
                )
            )
            if movement_explorer_record is not None:
                executed_blocks = np.asarray(
                    actual_executed_normalized_action, dtype=float
                ).reshape(
                    NUM_UAV, 3
                )
                for item in movement_explorer_record["uavs"]:
                    uav_id = int(item["uav_id"])
                    item["executed_normalized_action"] = executed_blocks[
                        uav_id
                    ].tolist()
                    item["movement_energy_j"] = float(
                        interval_energies[uav_id]
                    )
                movement_explorer_record["joint_movement_energy_j"] = float(
                    interval_energies.sum()
                )
                llm_explorer.record_movement(movement_explorer_record)
            interval_energy = float(interval_energies.sum())
            if episode_height_control_summary is not None:
                episode_height_control_summary.observe_execution(
                    [env.uav_dict[uid].z_u for uid in range(env.num_UAV)]
                )
            discovery_time_seconds = float(interval + 1)
            for gt in env.gts:
                gt_id = int(gt.id)
                if bool(gt.is_found) and gt_id not in found_before:
                    first_discovery_time_by_roi_s.setdefault(
                        str(gt_id), discovery_time_seconds
                    )
            if (
                not getattr(env, "_search_phase_over", False)
                and float(env.visited_bitmap.mean())
                >= config.search_coverage_threshold
            ):
                env.convert_search_to_hovering(defer_assignment=True)

            interval_delivered_mbits = interval_delivered_bits / 1e6
            backlog_after = _active_backlog(packet_engine)
            if episode_movement_diagnostics is not None:
                episode_movement_diagnostics.observe_interval(
                    completed_before=(evaluation_observation_transition_index if evaluation else total_joint_transitions), interval=interval,
                    roles=diagnostic_roles, mask=current_movement_mask,
                    raw_actor=(movement_action_diagnostics["actor_action"]
                               if movement_action_diagnostics is not None else None),
                    command=replay_policy_command_action, velocity=velocity_commands,
                    behavior_source=action_source,
                    initial=interval_initial_positions,
                    final=np.asarray([env.uav_dict[uid].get_position() for uid in range(env.num_UAV)]),
                    snapshot=current_auxiliary_snapshot,
                )
                if method_spec.agent == "td3" and interval % 100 == 0 and bool(current_movement_mask.any()):
                    from movement_action_encoding import probe_heading_seam
                    moving_candidates = np.flatnonzero(
                        current_movement_mask & (replay_policy_command_action.reshape(-1, 3)[:, 0] > -.5)
                    )
                    probe_uid = int(moving_candidates[0] if len(moving_candidates) else np.flatnonzero(current_movement_mask)[0])
                    probe_device = next(movement_agent.critic_1.parameters()).device
                    probe_state = torch.as_tensor(state.reshape(1, -1), dtype=torch.float32, device=probe_device)
                    probe_action = torch.as_tensor(replay_policy_command_action.reshape(1, -1), dtype=torch.float32, device=probe_device)
                    episode_movement_diagnostics.q_probes.append({
                        "interval": interval, "uav_id": probe_uid,
                        "commanded_horizontal_speed_mps": float(5 * (replay_policy_command_action.reshape(-1, 3)[probe_uid, 0] + 1)),
                        "interpretation": "representation/Q continuity probe; not proof of accurate Q or improved control",
                        "critic_1": probe_heading_seam(movement_agent.critic_1, probe_state, probe_action, uav_indices=probe_uid),
                        "critic_2": probe_heading_seam(movement_agent.critic_2, probe_state, probe_action, uav_indices=probe_uid),
                    })
            done = interval == config.episode_seconds - 1
            deadline_window_counts = packet_engine.deadline_window_qos_counts(
                float(interval), float(interval + 1)
            )
            interval_deadline_eligible = int(
                deadline_window_counts["eligible_packets"]
            )
            interval_deadline_violated = int(
                deadline_window_counts["violated_packets"]
            )
            # VERIFICATION-ONLY (P2): per-UAV delivered-bit and violation shares for this interval.
            verify_attrib_parts = None
            if (
                os.environ.get("UAV_VERIFY_FACTORED_ATTRIB") == "1"
                and getattr(packet_engine, "_verify_attrib", False)
            ):
                verify_sr_to_com = {
                    int(sr.id): packet_engine.assigned_com_uav(env, int(sr.id))
                    for sr in env.SR_teams
                }
                verify_attrib_parts = packet_engine.verify_take_interval_attribution(
                    interval + 1, verify_sr_to_com
                )
            interval_normalized_delay_cost = (
                interval_deadline_violated
                / float(td3_delay_cost_state.cost_scale_packets)
            )
            rate_interval = aggregate_interval(rate_interval_steps) if rate_mode else None
            if rate_mode:
                if (rate_interval.post_V-rate_interval.pre_V, rate_interval.post_N-rate_interval.pre_N) != (interval_deadline_violated, interval_deadline_eligible):
                    raise AssertionError("slot/interval raw deadline-window counts do not conserve")
                interval_normalized_delay_cost = config.episode_rate_K_move * rate_interval.signed_c
                episode_rate_interval_total += rate_interval.signed_c
            interval_weighted_delay_cost = (
                episode_mu_delay * interval_normalized_delay_cost
                if td3_delay_cost_state.enabled
                else 0.0
            )
            episode_deadline_eligible_count += interval_deadline_eligible
            episode_deadline_violated_count += interval_deadline_violated
            episode_normalized_delay_cost += interval_normalized_delay_cost
            episode_weighted_delay_cost += interval_weighted_delay_cost
            env._verify_packet_engine = packet_engine  # VERIFICATION (P7): generated-bits source
            env.record_reassignment_performance_interval(
                start_time_seconds=float(interval),
                end_time_seconds=float(interval + 1),
                delivered_useful_bits=float(interval_delivered_bits),
                mobility_energy_j=float(interval_energy),
                deadline_eligible_packets=interval_deadline_eligible,
                deadline_violated_packets=interval_deadline_violated,
                mu_delay=episode_mu_delay,
                delay_cost_scale_packets=(
                    td3_delay_cost_state.cost_scale_packets
                ),
                td3_delay_cost_enabled=td3_delay_cost_state.enabled,
            )
            if done:
                # Observe the final interval after all of its counters are
                # complete, without advancing geometry/channel state or
                # applying a reassignment beyond the episode horizon.
                env.observe_terminal_reassignment_performance(
                    float(interval + 1)
                )
            else:
                env._assignment_packet_engine = packet_engine
                try:
                    env.prepare_next_movement_interval(interval + 1)
                finally:
                    env.__dict__.pop("_assignment_packet_engine", None)
            env.update_source_uavs()
            actual_time_seconds = float(interval + 1)
            trajectory_history.append(
                _trajectory_state(
                    env,
                    actual_time_seconds=actual_time_seconds,
                    target_uav_id=trajectory_target_uav_id,
                    active_links=latest_active_links,
                )
            )
            while (
                pending_snapshot_times
                and actual_time_seconds >= pending_snapshot_times[0]
            ):
                requested_time = pending_snapshot_times.pop(0)
                episode_snapshots.append(
                    {
                        "requested_time_seconds": requested_time,
                        **copy.deepcopy(trajectory_history[-1]),
                    }
                )
            constraint_penalties = movement_constraint_penalties(env)
            physical_next_state = get_global_movement_state(
                env,
                packet_engine,
                backlog_after,
                c_ref_com,
                remaining_time=normalized_remaining_time(
                    config.episode_seconds, interval + 1
                ),
            )
            original_next_state = apply_observation_strategy(
                physical_next_state,
                method_spec.task_observation,
                "movement",
            )
            next_movement_mask = movement_mask_from_state(physical_next_state)
            next_auxiliary_snapshot = (
                capture_replay_snapshot(env, packet_engine, actual_time_seconds)
                if (not evaluation and method_spec.learns_movement)
                or transition_observer is not None
                or method_spec.llm_enabled
                or method_spec.potential_enabled
                else None
            )
            if llm_runtime is not None:
                next_obs = build_online_obs(
                    original_next_state,
                    next_movement_mask,
                    next_auxiliary_snapshot,
                    interface_version=llm_runtime.observation_interface_version,
                )
                next_extra = _evaluate_llm_observation(
                    llm_runtime,
                    next_obs,
                    config,
                    episode,
                    interval,
                    "next",
                    state_only=True,
                )
                next_state = np.concatenate(
                    (original_next_state, next_extra), dtype=np.float32
                )
            else:
                next_state = original_next_state
            if rate_mode:
                next_state = append_movement_context(next_state, episode_rate_ledger.V,
                    episode_rate_ledger.N, episode_mu_delay * config.episode_rate_K_move,
                    episode_lambda, rate_scales)
            potential_record = None
            potential_shaping = 0.0
            if potential_runtime is not None:
                next_potential_components = potential_runtime.evaluate(
                    build_potential_obs(
                        original_next_state,
                        next_movement_mask,
                        next_auxiliary_snapshot,
                        interface_version=potential_runtime.observation_interface_version,
                    )
                )
                potential_record = compute_potential_shaping(
                    current_potential_components,
                    next_potential_components,
                    potential_runtime.weights,
                    gamma=movement_agent.gamma,
                    beta=potential_runtime.beta,
                    terminated=done,
                    bootstrap_allowed=not done,
                )
                potential_shaping = float(potential_record["shaping"])
            if not done:
                expected_next_movement_state = next_state.copy()
                expected_next_movement_mask = next_movement_mask.copy()
            terminal_joint_transitions += int(done)
            episode_delivered_mbits += interval_delivered_mbits
            episode_energy += interval_energy
            ratio_objective_reward = terminal_ratio_objective(
                method_spec.reward_mode,
                done,
                episode_delivered_mbits,
                episode_energy,
            )
            if not evaluation and method_spec.learns_movement:
                joint_replay.add(
                    state,
                    replay_policy_command_action,
                    next_state,
                    done=done,
                    delivered_mbits=interval_delivered_mbits,
                    total_mobility_energy=interval_energy,
                    ratio_objective_reward=ratio_objective_reward,
                    c9_penalty=constraint_penalties["c9_penalty_mean"],
                    c10_penalty=constraint_penalties["c10_penalty_mean"],
                    com_range_penalty=constraint_penalties[
                        "com_range_penalty_mean"
                    ],
                    current_movement_mask=current_movement_mask,
                    next_movement_mask=next_movement_mask,
                    current_auxiliary_snapshot=current_auxiliary_snapshot,
                    next_auxiliary_snapshot=next_auxiliary_snapshot,
                    episode_id=episode,
                    td3_step=interval,
                    global_transition_id=total_joint_transitions,
                    scenario_index=episode,
                    scenario_id=scenario_id,
                    dinkelbach_lambda=episode_lambda,
                    llm_extra_reward=(
                        llm_extra_reward if method_spec.llm_enabled else None
                    ),
                    potential_shaping=(
                        potential_shaping if method_spec.potential_enabled else None
                    ),
                    deadline_eligible_count=interval_deadline_eligible,
                    **(dict(rate_signed_cost=rate_interval.signed_c,
                            rate_pre_V=rate_interval.pre_V, rate_pre_N=rate_interval.pre_N,
                            rate_post_V=rate_interval.post_V, rate_post_N=rate_interval.post_N)
                       if rate_mode else {}),
                    deadline_violated_count=interval_deadline_violated,
                    # VERIFICATION-ONLY factored prototype: per-UAV local parts.
                    # FOV useful-bit rate = 5 pkt/s * 31600 bit * coverage*clip(I) (Mbit/s).
                    **(dict(
                        verify_local_bits=(5.0 * 31600.0 / 1e6)
                        * np.asarray(constraint_penalties["verify_fov_utility_by_uav"]),
                        verify_local_com_pen=np.asarray(constraint_penalties["verify_com_penalty_by_uav"]),
                        verify_local_energy=np.asarray(interval_energies, dtype=np.float64),
                    ) if os.environ.get("UAV_VERIFY_FACTORED") == "1" and verify_attrib_parts is None else {}),
                    # P2: exact decomposition of the team reward into per-UAV shares.
                    **(dict(
                        verify_local_bits=np.asarray(verify_attrib_parts[0], dtype=np.float64) / 1e6,
                        # P7 (UAV_VERIFY_NO_PENALTY=1): C9 / COM-range penalty shares removed from r_i.
                        verify_local_com_pen=(
                            0.0 if os.environ.get("UAV_VERIFY_NO_PENALTY") == "1" else 1.0
                        ) * np.asarray(constraint_penalties["verify_penalty_share_by_uav"])
                        # Direct connectivity penalty (UAV_VERIFY_CONN_PENALTY=1) is kept even with NO_PENALTY.
                        + np.asarray(constraint_penalties.get("verify_conn_penalty_share_by_uav", 0.0)),
                        verify_local_energy=np.asarray(interval_energies, dtype=np.float64),
                        verify_local_viol=np.asarray(verify_attrib_parts[1], dtype=np.float64),
                    ) if os.environ.get("UAV_VERIFY_FACTORED") == "1" and verify_attrib_parts is not None else {}),
                    # P3: potentials for potential-based shaping (applied in the factored update).
                    **(dict(
                        verify_phi_pre=verify_phi_pre,
                        verify_phi_post=_verify_pbrs_potential_from_parts(constraint_penalties),
                    ) if verify_phi_pre is not None else {}),
                )
            global_transition_index = (
                evaluation_observation_transition_index
                if evaluation
                else total_joint_transitions
            )
            if not evaluation and method_spec.learns_movement:
                total_joint_transitions += 1
            if evaluation:
                evaluation_observation_transition_index += 1
            interval_reward = _interval_reward(
                interval_delivered_mbits,
                interval_energy,
                episode_lambda,
                constraint_penalties,
                reward_mode=method_spec.reward_mode,
                task_potential_enabled=method_spec.task_potential_enabled,
                c10_penalty_enabled=method_spec.c10_penalty_enabled,
                ratio_objective_reward=ratio_objective_reward,
                td3_delay_cost_enabled=td3_delay_cost_state.enabled,
                rate_signed_cost=(rate_interval.signed_c if rate_mode else None),
                episode_rate_K=config.episode_rate_K_move,
                deadline_violated_count=interval_deadline_violated,
                mu_delay=episode_mu_delay,
                delay_cost_scale_packets=(
                    td3_delay_cost_state.cost_scale_packets
                ),
            )
            rnd_record = None
            if rnd_explorer is not None and not evaluation:
                rnd_record = rnd_explorer.observe(
                    next_state,
                    queue_for_predictor=(
                        total_joint_transitions >= config.warmup_joint_transitions
                    ),
                )
                episode_rnd_raw_errors.append(rnd_record["raw_error"])
                episode_rnd_normalized_bonuses.append(
                    rnd_record["normalized_bonus"]
                )
                episode_rnd_weighted_bonuses.append(
                    rnd_record["weighted_bonus"]
                )
            llm_reward_beta, llm_extra_reward_weighted = (
                _llm_reward_contribution(llm_extra_reward, llm_runtime)
            )
            combined_movement_reward = interval_reward + (
                llm_extra_reward_weighted
            ) + (
                potential_shaping if potential_runtime is not None else 0.0
            ) + (
                rnd_record["weighted_bonus"] if rnd_record is not None else 0.0
            )
            applied_penalty = _movement_constraint_penalty_total(
                constraint_penalties,
                task_potential_enabled=method_spec.task_potential_enabled,
                c10_penalty_enabled=method_spec.c10_penalty_enabled,
            )
            base_movement_reward = (
                interval_reward
                + applied_penalty
                + interval_weighted_delay_cost
            )
            if reward_step_record_sink is not None and (not rate_mode or
                    (episode + 1 in config.episode_rate_diagnostic_episodes and interval < config.episode_rate_diagnostic_max_records)):
                reward_step_record_sink(
                    {
                        "schema_version": REWARD_STEP_RECORD_SCHEMA_VERSION,
                        **(dict(delay_constraint_mode="episode_rate_global",
                                rate_interval=rate_interval.as_dict(),
                                episode_rate_K_move=config.episode_rate_K_move)
                           if rate_mode else {}),
                        "episode": int(episode),
                        "episode_index": int(episode),
                        "scenario_id": str(scenario_id),
                        "movement_step": int(interval),
                        "movement_interval_index": int(interval),
                        "simulation_time_seconds": float(interval + 1),
                        "time_seconds": float(interval + 1),
                        "method_id": method_spec.method_id,
                        "evaluation": bool(evaluation),
                        "delivered_complete_useful_mbits": float(
                            interval_delivered_mbits
                        ),
                        "delivered_complete_useful_bits": float(
                            interval_delivered_mbits * 1e6
                        ),
                        "B_Mbit": float(interval_delivered_mbits),
                        "E_move_J": float(interval_energy),
                        "movement_energy_j": float(interval_energy),
                        "lambda_EE": float(episode_lambda),
                        "dinkelbach_lambda_used": float(episode_lambda),
                        "lambda_EE_times_E_move": float(
                            episode_lambda * interval_energy
                        ),
                        "deadline_eligible_count": interval_deadline_eligible,
                        "deadline_violated_count": interval_deadline_violated,
                        "mu_delay": float(episode_mu_delay),
                        "delay_cost_scale_packets": float(
                            td3_delay_cost_state.cost_scale_packets
                        ),
                        "normalized_delay_cost": float(
                            interval_normalized_delay_cost
                        ),
                        "weighted_delay_cost": float(
                            interval_weighted_delay_cost
                        ),
                        "ee_objective_term": float(
                            interval_delivered_mbits
                            - episode_lambda * interval_energy
                        ),
                        "ratio_objective_reward": float(ratio_objective_reward),
                        "reward_before_constraint_penalties": float(
                            base_movement_reward
                        ),
                        "c9_raw_mean": float(
                            constraint_penalties["c9_penalty_mean"]
                        ),
                        "c10_raw_mean": float(
                            constraint_penalties["c10_penalty_mean"]
                        ),
                        "com_raw_mean": float(
                            constraint_penalties["com_range_penalty_mean"]
                        ),
                        "com_weighted_penalty": float(
                            constraint_penalties.get(
                                "com_range_weighted_penalty",
                                MOVEMENT_CONSTRAINT_WEIGHT_COM
                                * constraint_penalties[
                                    "com_range_penalty_mean"
                                ],
                            )
                        ),
                        "com_assigned_pair_count": int(
                            constraint_penalties["com_range_sample_count"]
                        ),
                        "com_distance_min_m": constraint_penalties[
                            "com_distance_min_m"
                        ],
                        "com_distance_mean_m": constraint_penalties[
                            "com_distance_mean_m"
                        ],
                        "com_distance_max_m": constraint_penalties[
                            "com_distance_max_m"
                        ],
                        "penalties": {
                            "c9": {
                                "raw": float(constraint_penalties["c9_penalty_mean"]),
                                "configured_weight": float(MOVEMENT_CONSTRAINT_WEIGHT_C9),
                                "enabled": bool(method_spec.task_potential_enabled),
                                "deduction": float(
                                    MOVEMENT_CONSTRAINT_WEIGHT_C9
                                    * constraint_penalties["c9_penalty_mean"]
                                    if method_spec.task_potential_enabled
                                    else 0.0
                                ),
                            },
                            "c10": {
                                "raw": float(constraint_penalties["c10_penalty_mean"]),
                                "configured_weight": float(MOVEMENT_CONSTRAINT_WEIGHT_C10),
                                "enabled": bool(
                                    method_spec.task_potential_enabled
                                    and method_spec.c10_penalty_enabled
                                ),
                                "deduction": float(
                                    MOVEMENT_CONSTRAINT_WEIGHT_C10
                                    * constraint_penalties["c10_penalty_mean"]
                                    if method_spec.task_potential_enabled
                                    and method_spec.c10_penalty_enabled
                                    else 0.0
                                ),
                            },
                            "com": {
                                "raw": float(constraint_penalties["com_range_penalty_mean"]),
                                "configured_weight": float(MOVEMENT_CONSTRAINT_WEIGHT_COM),
                                "enabled": bool(method_spec.task_potential_enabled),
                                "deduction": float(
                                    MOVEMENT_CONSTRAINT_WEIGHT_COM
                                    * constraint_penalties["com_range_penalty_mean"]
                                    if method_spec.task_potential_enabled
                                    else 0.0
                                ),
                            },
                        },
                        "applied_constraint_penalty": float(applied_penalty),
                        "movement_reward_after_constraints": float(
                            interval_reward
                        ),
                        "llm_extra_reward": float(llm_extra_reward),
                        "llm_extra_reward_semantics": (
                            "raw_unweighted_approved_llm_reward"
                        ),
                        "llm_reward_enabled": bool(llm_runtime is not None),
                        "llm_reward_beta": float(llm_reward_beta),
                        "llm_extra_reward_weighted": float(
                            llm_extra_reward_weighted
                        ),
                        "potential_shaping": float(potential_shaping),
                        "rnd_weighted_bonus": float(
                            0.0
                            if rnd_record is None
                            else rnd_record["weighted_bonus"]
                        ),
                        "final_training_reward": float(
                            combined_movement_reward
                        ),
                        "final_replay_reward": float(
                            combined_movement_reward
                        ),
                        "terminal": bool(done),
                    }
                )
            episode_reward += combined_movement_reward
            episode_existing_movement_reward += interval_reward
            episode_llm_extra_reward += llm_extra_reward
            episode_potential_shaping += potential_shaping
            if episode_raw_reward_stats is not None:
                episode_raw_reward_stats.add(interval_reward)
            if potential_record is not None:
                for index, stats in enumerate(potential_component_stats):
                    stats["weighted_potential"].add(
                        potential_record["weighted_current_components"][index]
                    )
                    target = "terminal_shaping" if done else "ordinary_shaping"
                    stats[target].add(potential_record["component_shaping"][index])
            if llm_runtime is not None:
                episode_llm_feature_contributions += (
                    float(llm_runtime.beta)
                    * np.asarray(llm_runtime.design.weights, dtype=np.float64)
                    * np.asarray(llm_features, dtype=np.float64)
                )
            episode_base_movement_reward += base_movement_reward
            episode_final_movement_reward += combined_movement_reward
            episode_c9_penalty_sum += constraint_penalties["c9_penalty_sum"]
            episode_c9_penalty_samples += constraint_penalties["c9_sample_count"]
            episode_c10_penalty_sum += constraint_penalties["c10_penalty_sum"]
            episode_c10_penalty_samples += constraint_penalties["c10_sample_count"]
            episode_com_range_penalty_sum += constraint_penalties[
                "com_range_penalty_sum"
            ]
            episode_com_range_penalty_samples += constraint_penalties[
                "com_range_sample_count"
            ]
            episode_c9_satisfied_pairs += constraint_penalties[
                "c9_satisfied_pair_count"
            ]
            episode_c9_violated_pairs += constraint_penalties[
                "c9_violated_pair_count"
            ]
            episode_c10_satisfied_pairs += constraint_penalties[
                "c10_satisfied_pair_count"
            ]
            episode_c10_violated_pairs += constraint_penalties[
                "c10_violated_pair_count"
            ]
            episode_com_in_range_pairs += constraint_penalties[
                "com_in_range_pair_count"
            ]
            episode_com_out_of_range_pairs += constraint_penalties[
                "com_out_of_range_pair_count"
            ]
            episode_c9_step_mean_sum += float(
                constraint_penalties["c9_penalty_mean"]
            )
            episode_c10_step_mean_sum += float(
                constraint_penalties["c10_penalty_mean"]
            )
            episode_com_step_raw_mean_sum += float(
                constraint_penalties["com_range_penalty_mean"]
            )
            episode_com_step_weighted_penalty_sum += float(
                constraint_penalties.get(
                    "com_range_weighted_penalty",
                    MOVEMENT_CONSTRAINT_WEIGHT_COM
                    * constraint_penalties["com_range_penalty_mean"],
                )
            )
            episode_applied_constraint_penalty_sum += float(applied_penalty)
            if diagnostic_controller is not None:
                diagnostic_controller.observe_step(locals())
            if transition_observer is not None:
                transition_observer(
                    {
                        "state": state.copy(),
                        "action_source": str(action_source),
                        **(
                            {
                                "movement_control_variant": config.movement_control_variant,
                                "policy_parameter_action": height_policy_parameter.copy(),
                                "policy_heights_m": height_positions.copy(),
                                "policy_height_bounds_m": np.column_stack((height_lowers, height_uppers)),
                                "feasible_command": replay_policy_command_action.copy(),
                            }
                            if episode_height_control_summary is not None else {}
                        ),
                        # Legacy observer name retained as an alias for the final
                        # command; new consumers should use the explicit key.
                        "projected_joint_action": replay_policy_command_action.copy(),
                        "replay_policy_command_action": (
                            replay_policy_command_action.copy()
                        ),
                        # Legacy executed_action remains an actual-motion
                        # diagnostic and is never written to movement replay.
                        "executed_action": (
                            actual_executed_normalized_action.copy()
                        ),
                        "actual_executed_normalized_action": (
                            actual_executed_normalized_action.copy()
                        ),
                        "actual_all_controller_normalized_action": (
                            actual_all_controller_normalized_action.copy()
                        ),
                        "actual_displacement_m": actual_displacement_m.copy(),
                        "current_movement_mask": current_movement_mask.copy(),
                        "next_movement_mask": next_movement_mask.copy(),
                        "next_state": next_state.copy(),
                        "done": done,
                        "not_done": 1.0 - float(done),
                        "delivered_mbits": interval_delivered_mbits,
                        "B_Mbit": interval_delivered_mbits,
                        "total_mobility_energy_j": interval_energy,
                        "energy_J": interval_energy,
                        "lambda_EE": float(episode_lambda),
                        "lambda_EE_times_energy": float(
                            episode_lambda * interval_energy
                        ),
                        "deadline_eligible_count": interval_deadline_eligible,
                        "deadline_violated_count": interval_deadline_violated,
                        "td3_delay_cost_enabled": bool(
                            td3_delay_cost_state.enabled
                        ),
                        "mu_delay": float(episode_mu_delay),
                        "delay_cost_scale_packets": float(
                            td3_delay_cost_state.cost_scale_packets
                        ),
                        "normalized_delay_cost": float(
                            interval_normalized_delay_cost
                        ),
                        "weighted_delay_cost": float(
                            interval_weighted_delay_cost
                        ),
                        "ee_objective_before_constraints": float(
                            base_movement_reward
                        ),
                        "c9_raw_mean": float(
                            constraint_penalties["c9_penalty_mean"]
                        ),
                        "c10_raw_mean": float(
                            constraint_penalties["c10_penalty_mean"]
                        ),
                        "com_raw_mean": float(
                            constraint_penalties["com_range_penalty_mean"]
                        ),
                        "com_weighted_penalty": float(
                            constraint_penalties.get(
                                "com_range_weighted_penalty",
                                MOVEMENT_CONSTRAINT_WEIGHT_COM
                                * constraint_penalties[
                                    "com_range_penalty_mean"
                                ],
                            )
                        ),
                        "ratio_objective_reward": ratio_objective_reward,
                        **constraint_penalties,
                        "base_movement_reward": base_movement_reward,
                        "applied_constraint_penalty": applied_penalty,
                        "final_movement_reward": combined_movement_reward,
                        "movement_gamma": float(movement_agent.gamma),
                        "reward_at_checkpoint_lambda": interval_reward,
                        "existing_movement_reward": interval_reward,
                        "llm_features": (
                            None
                            if llm_features is None
                            else llm_features.copy()
                        ),
                        "llm_extra_reward": float(llm_extra_reward),
                        "llm_reward_beta": (
                            float(llm_runtime.beta)
                            if llm_runtime is not None
                            else 0.0
                        ),
                        "potential": (
                            None
                            if potential_record is None
                            else {
                                "artifact_id": potential_identity[
                                    "artifact_content_sha256"
                                ],
                                "components": potential_record[
                                    "current_components"
                                ].copy(),
                                "effective_next_components": potential_record[
                                    "effective_next_components"
                                ].copy(),
                                "weighted_current_components": potential_record[
                                    "weighted_current_components"
                                ].copy(),
                                "component_shaping": potential_record[
                                    "component_shaping"
                                ].copy(),
                                "phi_current": potential_record[
                                    "current_potential"
                                ],
                                "phi_effective_next": potential_record[
                                    "effective_next_potential"
                                ],
                                "shaping": potential_record["shaping"],
                                "gamma": potential_record["gamma"],
                                "beta": potential_record["beta"],
                                "terminated": potential_record["terminated"],
                                "bootstrap_allowed": potential_record[
                                    "bootstrap_allowed"
                                ],
                            }
                        ),
                        "combined_movement_reward": combined_movement_reward,
                        "rnd": copy.deepcopy(rnd_record),
                        "checkpoint_lambda": (
                            episode_lambda if method_spec.uses_dinkelbach else None
                        ),
                        "episode_index": episode,
                        "movement_step": interval,
                        "global_transition_index": global_transition_index,
                        "scenario_index": episode,
                        "scenario_id": scenario_id,
                        "current_auxiliary_snapshot": current_auxiliary_snapshot,
                        "next_auxiliary_snapshot": next_auxiliary_snapshot,
                        "dinkelbach_lambda": episode_lambda,
                    }
                )

            if (
                not evaluation
                and method_spec.learns_movement
                and total_joint_transitions >= movement_timing["movement_critic_start_steps"]
                and os.environ.get("UAV_VERIFY_TRAIN_RANDOM_MOVEMENT") != "1"
                and joint_replay.size >= config.batch_size
            ):
                update_kwargs = {}
                if method_spec.llm_enabled:
                    update_kwargs["llm_reward_beta"] = llm_runtime.beta
                if method_spec.potential_enabled:
                    update_kwargs["potential_shaping_enabled"] = True
                if rnd_explorer is not None:
                    update_kwargs.update(
                        intrinsic_reward_fn=rnd_explorer.intrinsic_reward,
                        intrinsic_eta=rnd_explorer.config.eta,
                    )
                if method_spec.agent == "td3":
                    update_kwargs.update(
                        actor_enabled=(total_joint_transitions >= movement_timing["movement_actor_start_steps"]),
                        td3_delay_cost_enabled=td3_delay_cost_state.enabled,
                        mu_delay=episode_mu_delay,
                        delay_cost_scale_packets=(
                            td3_delay_cost_state.cost_scale_packets
                        ),
                    )
                movement_agent.update_joint(
                    joint_replay,
                    current_lambda=episode_lambda,
                    batch_size=config.batch_size,
                    beta_search=config.beta_search,
                    beta_vs=config.beta_vs,
                    beta_com=config.beta_com,
                    reward_mode=method_spec.reward_mode,
                    task_potential_enabled=method_spec.task_potential_enabled,
                    c10_penalty_enabled=method_spec.c10_penalty_enabled,
                    **update_kwargs,
                )
                if episode_height_control_summary is not None:
                    episode_height_control_summary.observe_update(
                        movement_agent.last_joint_update
                    )
                if rnd_explorer is not None:
                    episode_rnd_predictor_losses.extend(
                        rnd_explorer.train_pending()
                    )
            if not evaluation and method_spec.learns_movement:
                movement_lifecycle.observe_update(total_joint_transitions, episode, interval, movement_agent)

        if pending_routing_transitions:
            raise AssertionError("terminal routing transitions remained pending")
        terminal_outcome_start = len(packet_engine.packet_outcomes)
        packet_metrics = packet_engine.finalize_episode(
            float(config.episode_seconds)
        )
        if delay_diagnostic_collector is not None:
            delay_payload = delay_diagnostic_collector.finish(
                packet_engine=packet_engine,
                env=env,
                end_time=float(config.episode_seconds),
                packet_metrics=packet_metrics,
            )
            if delay_diagnostic_sink is None:
                delay_diagnostic_artifacts.append(delay_payload)
            else:
                delay_diagnostic_sink(delay_payload)
            packet_engine.delay_diagnostic_observer = None
        if routing_loop_diagnostics is not None:
            routing_loop_diagnostics.end_episode(packet_engine.packet_outcomes)
        if not evaluation and method_spec.learns_routing and routing_transition_ledger is not None:
            if method_spec.routing == "safe_ddqn":
                for outcome in packet_engine.packet_outcomes[terminal_outcome_start:]:
                    if bool(outcome.get("qos_eligible", False)):
                        routing_transition_ledger.finalize_packet(
                            outcome["packet_id"],
                            violated=outcome["outcome"]
                            in {"late_delivered", "expired_dropped"},
                        )
            routing_transition_ledger.finalize_causality(
                {}, {}, terminal=True
            )
            routing_transition_ledger.commit_ready(routing_replay)
            routing_transition_ledger.assert_drained()
            packet_path_diagnostics = routing_transition_ledger.episode_diagnostics()
            packet_engine.routing_immediate_cost_sum = float(
                packet_path_diagnostics["packet_path_terminal_cost_sum"]
            )
        else:
            packet_path_diagnostics = {
                "packet_path_decision_count": 0,
                "packet_path_cost_transition_count": 0,
                "packet_path_terminal_cost_sum": 0.0,
                "pre_routing_terminal_without_decision_count": 0,
            }
        (
            episode_system_violation_count,
            episode_system_eligible_packet_count,
        ) = packet_engine.system_qos_counts()
        if episode_deadline_eligible_count != int(
            episode_system_eligible_packet_count
        ):
            raise AssertionError(
                "movement deadline-window eligible counts do not conserve the "
                "authoritative episode system population"
            )
        if episode_deadline_violated_count != int(
            episode_system_violation_count
        ):
            raise AssertionError(
                "movement deadline-window violations do not conserve the "
                "authoritative episode system violations"
            )
        (
            episode_routing_stage_violation_count,
            episode_routing_eligible_packet_count,
        ) = packet_engine.routing_constraint_counts()
        packet_engine.assert_violation_credit_conservation()
        episode_routing_stage_violation_count = int(
            episode_routing_stage_violation_count
        )
        episode_routing_immediate_cost_sum = float(
            packet_engine.routing_immediate_cost_sum
        )
        if rate_mode:
            if (episode_rate_ledger.V, episode_rate_ledger.N) != (int(episode_system_violation_count), int(episode_system_eligible_packet_count)):
                raise AssertionError("slot ledger does not conserve canonical system V/N")
            if not episode_rate_ledger.terminal or pending_routing_transitions:
                raise AssertionError("global slot cost chain did not close at true episode terminal")
            expected_cost = (episode_rate_ledger.V / episode_rate_ledger.N - .05) if episode_rate_ledger.N else 0.0
            if not np.isclose(episode_rate_ledger.signed_cost_sum, expected_cost, atol=1e-10, rtol=0) or not np.isclose(episode_rate_interval_total, expected_cost, atol=1e-10, rtol=0):
                raise AssertionError("global slot / movement costs do not telescope")
            episode_routing_immediate_cost_sum = config.episode_rate_K_route * episode_rate_ledger.signed_cost_sum
        episode_violation_probability = (
            episode_system_violation_count
            / float(episode_system_eligible_packet_count)
            if episode_system_eligible_packet_count
            else None
        )
        episode_routing_stage_violation_probability = (
            episode_routing_stage_violation_count
            / float(episode_routing_eligible_packet_count)
            if episode_routing_eligible_packet_count
            else None
        )
        lambda_cost_after_episode = episode_lambda_cost
        if method_spec.routing == "safe_ddqn":
            if not evaluation:
                lambda_cost_after_episode = ddqn.update_cost_multiplier(
                    episode_system_violation_count,
                    episode_system_eligible_packet_count,
                )
                if episode_system_eligible_packet_count == 0:
                    print(
                        f"[Episode {episode + 1}] Safe-DDQN lambda update "
                        "skipped: no system-QoS-eligible packets"
                    )
            else:
                lambda_cost_after_episode = float(ddqn.lambda_cost)
            lambda_cost_used_log.append(float(episode_lambda_cost))
            lambda_cost_after_episode_log.append(
                float(lambda_cost_after_episode)
            )
        mu_delay_after_episode = float(episode_mu_delay)
        if not evaluation:
            if getattr(packet_engine, "_verify_viol_bits_mode", False):
                # VERIFICATION-ONLY (P6): movement dual on the bit-weighted violation probability.
                verify_totals = packet_engine.verify_episode_totals
                mu_delay_after_episode = td3_delay_cost_state.update_after_episode(
                    int(round(verify_totals["violated_bits"])),
                    int(round(verify_totals["eligible_bits"])),
                )
            else:
                mu_delay_after_episode = td3_delay_cost_state.update_after_episode(
                    episode_system_violation_count,
                    episode_system_eligible_packet_count,
                )
        else:
            td3_delay_cost_state.last_update_status = "checkpoint_frozen"
        mu_delay_used_log.append(float(episode_mu_delay))
        mu_delay_after_episode_log.append(float(mu_delay_after_episode))
        if packet_outcome_mode != PACKET_OUTCOME_MODE_DISABLED:
            packet_outcome_record = packet_outcome_episode_record(
                scenario_id,
                packet_metrics,
                packet_engine.packet_outcomes,
            )
            if packet_outcome_mode == PACKET_OUTCOME_MODE_BOUNDED:
                packet_outcome_artifacts.append(
                    copy.deepcopy(packet_outcome_record)
                )
            else:
                packet_outcome_sink(packet_outcome_record)
                packet_outcome_streamed_episode_count += 1
        if requested_snapshot_times:
            trajectory_artifacts.append(
                {
                    "schema_version": (
                        "uav-hrl-trajectory-artifact-v5-interval-performance-delay-cost"
                    ),
                    "scenario_id": scenario_id,
                    "environment_width_m": int(env.env_width),
                    "environment_height_m": int(env.env_height),
                    "scenario_manifest_hash": (
                        scenario_manifest.content_hash
                        if scenario_manifest is not None
                        else None
                    ),
                    "requested_times_seconds": list(requested_snapshot_times),
                    "target_uav_id": int(trajectory_target_uav_id),
                    "snapshots": episode_snapshots,
                    "trajectory_history": trajectory_history,
                    **_trajectory_reassignment_histories(env),
                    "uav_paths": {
                        str(uav_id): [
                            {
                                "actual_time_seconds": state["actual_time_seconds"],
                                "x": uav["x"],
                                "y": uav["y"],
                                "z": uav["z"],
                                "task_phase": uav["task_phase"],
                                "assigned_tasks": copy.deepcopy(
                                    uav.get("assigned_tasks", [])
                                ),
                            }
                            for state in trajectory_history
                            for uav in state["uavs"]
                            if uav["uav_id"] == uav_id
                        ]
                        for uav_id in range(env.num_UAV)
                    },
                    "sr_paths": {
                        str(sr_id): [
                            {
                                "actual_time_seconds": state["actual_time_seconds"],
                                "x": sr["x"],
                                "y": sr["y"],
                                "z": sr["z"],
                            }
                            for state in trajectory_history
                            for sr in state["sr_teams"]
                            if sr["sr_id"] == sr_id
                        ]
                        for sr_id in sorted(
                            {sr["sr_id"] for sr in trajectory_history[0]["sr_teams"]}
                        )
                    },
                    "ground_targets": copy.deepcopy(
                        (scenario_entry or {}).get("ground_targets", [])
                    ),
                    "initial_sr_teams": copy.deepcopy(
                        (scenario_entry or {}).get("sr_teams", [])
                    ),
                }
            )
        timely_goodput_mbits = float(packet_engine.timely_goodput_bits) / 1e6
        total_timely_useful_bits = float(
            packet_engine.total_timely_useful_bits
        )
        total_late_useful_bits = float(packet_engine.total_late_useful_bits)
        total_all_useful_bits = float(packet_engine.total_all_useful_bits)
        if not np.isclose(
            total_all_useful_bits,
            total_timely_useful_bits + total_late_useful_bits,
            rtol=1e-12,
            atol=max(1e-9, 32.0 * np.spacing(max(total_all_useful_bits, 1.0))),
        ):
            raise AssertionError("all useful bits diverged from timely plus late bits")
        if not np.isclose(
            packet_engine.timely_goodput_bits,
            total_timely_useful_bits,
            rtol=0.0,
            atol=1e-9,
        ):
            raise AssertionError("timely-goodput alias diverged from useful bits")
        # VERIFICATION: use the configured unit (P7 may set Mbit) instead of a hard-coded 10,000.
        from experiment_config import ROUTING_REWARD_BITS_PER_UNIT as _routing_bits_per_unit
        episode_routing_delivery_reward = total_all_useful_bits / float(_routing_bits_per_unit)
        episode_routing_progress_reward = float(
            packet_engine.routing_progress_reward_total
        )
        episode_routing_slot_count = (
            int(routing_slots_executed)
            - episode_routing_slots_executed_before
        )
        _assert_episode_routing_reward_consistency(
            episode=episode + 1,
            episode_routing_reward=episode_routing_reward,
            delivery_reward=episode_routing_delivery_reward,
            progress_reward=episode_routing_progress_reward,
            positive_progress_reward=(
                packet_engine.routing_positive_progress_reward_total
            ),
            negative_progress_reward=(
                packet_engine.routing_negative_progress_reward_total
            ),
            completed_uav_hop_count=packet_engine.completed_uav_hop_count,
            routing_slot_count=episode_routing_slot_count,
            routing_mode=config.routing_mode,
        )
        routing_training_diagnostic_summary = None
        if episode_movement_diagnostics is not None:
            diagnostic_payload = episode_movement_diagnostics.finish(
                energy=episode_energy,
                complete_mbits=total_all_useful_bits / 1e6,
                eligible=episode_system_eligible_packet_count,
                violated=episode_system_violation_count,
                lifecycle=movement_lifecycle.state_dict(),
            )
            movement_diagnostic_summaries.append(diagnostic_payload["summary"])
            diagnostic_path = write_episode_observation(
                config.run_directory, "movement_diagnostics", episode + 1,
                diagnostic_payload["summary"], diagnostic_payload["rows"],
            )
            if diagnostic_path:
                movement_diagnostic_paths.append(diagnostic_path)
        if routing_cost_audit_collector is not None:
            audit_payload = routing_cost_audit_collector.finish_episode()
            audit_payload["summary"]["learning_costs_observed"] = routing_transition_ledger is not None
            audit_payload["summary"]["operation"] = "evaluation_without_training_cost_ledger" if evaluation else "training"
            routing_cost_audit_summaries.append(audit_payload["summary"])
            write_episode_observation(
                config.run_directory, "routing_cost_audit", episode + 1,
                audit_payload["summary"], audit_payload["packets"],
            )
        if not evaluation:
            write_episode_observation(
                config.run_directory, "movement_training_lifecycle", episode + 1,
                movement_lifecycle.state_dict(),
            )
        if episode_routing_training_diagnostics is not None:
            routing_replay_transitions_added = int(
                routing_replay.total_added
                - episode_routing_reward_total_added_before
            )
            routing_cost_replay_transitions_added = int(
                routing_replay.path_cost_total_added
                - episode_routing_cost_total_added_before
            )
            if routing_replay_transitions_added < 0:
                raise AssertionError(
                    "routing replay cumulative counter moved backwards"
                )
            if routing_cost_replay_transitions_added < 0:
                raise AssertionError(
                    "routing cost replay cumulative counter moved backwards"
                )
            if routing_cost_replay_transitions_added != int(
                packet_path_diagnostics["packet_path_cost_transition_count"]
            ):
                raise AssertionError(
                    "routing cost replay additions diverged from packet-path "
                    "cost closures"
                )
            routing_training_diagnostic_summary = (
                episode_routing_training_diagnostics.summary(
                    episode=int(episode + 1),
                    routing_replay_transition_count=int(routing_replay.size),
                    routing_replay_transitions_added=(
                        routing_replay_transitions_added
                    ),
                    routing_cost_replay_transition_count=int(
                        routing_replay.cost_ready_size
                    ),
                    routing_cost_replay_transitions_added=(
                        routing_cost_replay_transitions_added
                    ),
                    routing_warmup_transition_threshold=int(
                        config.routing_warmup_transitions
                    ),
                    routing_reward_warmup_ready=bool(
                        int(routing_replay.size)
                        >= int(config.routing_warmup_transitions)
                    ),
                    routing_cost_warmup_ready=bool(
                        int(routing_replay.cost_ready_size) > 0
                    ),
                    routing_optimizer_warmup_complete=bool(
                        int(routing_replay.size)
                        >= int(config.routing_warmup_transitions)
                        and int(routing_replay.cost_ready_size) > 0
                    ),
                    routing_reward_optimizer_updates=int(
                        getattr(ddqn, "reward_optimizer_update_count", 0)
                        - episode_routing_reward_updates_before
                    ),
                    routing_cost_optimizer_updates=int(
                        getattr(ddqn, "cost_optimizer_update_count", 0)
                        - episode_routing_cost_updates_before
                    ),
                    joint_transition_count=int(
                        total_joint_transitions - episode_joint_transitions_before
                    ),
                    joint_replay_transition_count=int(joint_replay.size),
                    td3_warmup_transition_threshold=int(
                        config.warmup_joint_transitions
                    ),
                    td3_warmup_complete=bool(
                        int(total_joint_transitions)
                        >= int(config.warmup_joint_transitions)
                    ),
                    td3_actor_updates=int(
                        movement_agent.num_actor_update_iteration
                        - episode_actor_updates_before
                    ),
                    td3_critic_updates=int(
                        movement_agent.num_critic_update_iteration
                        - episode_critic_updates_before
                    ),
                    lambda_cost_used=float(episode_lambda_cost),
                    lambda_cost_after_episode=float(lambda_cost_after_episode),
                    episode_global_routing_reward=float(
                        episode_routing_delivery_reward
                    ),
                    episode_progress_routing_reward=float(
                        episode_routing_progress_reward
                    ),
                    episode_total_routing_reward=float(
                        episode_routing_reward
                    ),
                    episode_complete_useful_bits=total_all_useful_bits,
                    reward_bits_conservation_error=float(
                        episode_routing_delivery_reward * float(_routing_bits_per_unit)
                        - total_all_useful_bits
                    ),
                )
            )
            if config.run_directory is not None:
                diagnostic_path = (
                    Path(config.run_directory)
                    / "routing_training_diagnostics.jsonl"
                )
                with diagnostic_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            routing_training_diagnostic_summary,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
        raw_final_hop_mbits = float(packet_engine.raw_final_hop_bits) / 1e6
        total_late_useful_mbits = total_late_useful_bits / 1e6
        total_all_useful_mbits = total_all_useful_bits / 1e6
        primary_ee_useful_mbits = total_all_useful_mbits
        dinkelbach_event = None
        if not evaluation and method_spec.uses_dinkelbach:
            dinkelbach_event = dinkelbach_state.record_episode(
                total_all_useful_mbits,
                episode_energy,
            )
            lambda_ee = float(dinkelbach_state.current_lambda)
        elif not evaluation:
            dinkelbach_event = _inactive_dinkelbach_event(episode)
        env.lambda_EE_global = lambda_ee
        reward_log.append(episode_reward)
        delivered_log.append(episode_delivered_mbits)
        energy_log.append(episode_energy)
        _append_lambda_history(
            lambda_used_log,
            lambda_after_episode_log,
            lambda_used=episode_lambda,
            lambda_after_episode=lambda_ee,
            dinkelbach_active=method_spec.uses_dinkelbach,
        )
        coverage = float(env.visited_bitmap.mean())
        found_gt_ratio = (
            float(env.count_found_targets()) / float(env.num_GT)
            if int(env.num_GT) > 0
            else 0.0
        )
        discovered_roi_count = int(env.count_found_targets())
        all_rois_discovered = bool(
            int(env.num_GT) > 0 and discovered_roi_count == int(env.num_GT)
        )
        all_rois_discovered_time_s = (
            max(first_discovery_time_by_roi_s.values())
            if all_rois_discovered and first_discovery_time_by_roi_s
            else None
        )
        sr_rows, sr_episode_summary = build_sr_episode_diagnostics(
            env,
            episode_index=episode,
            scenario_id=scenario_id,
            episode_end_s=float(config.episode_seconds),
        )
        dual_episode_rows = None
        if collect_sr_speed_diagnostics:
            dual_episode_rows = summarize_dual_task_accumulator(
                episode_dual_task_accumulator,
                episode_index=episode,
                scenario_id=scenario_id,
            )
            sr_movement_diagnostics.extend(sr_rows)
            sr_movement_episode_summaries.append(sr_episode_summary)
            dual_task_service_diagnostics.extend(dual_episode_rows)
        episode_metrics.append(
            {
                **(dict(routing_execution_summary=routing_execution_summary.summary())
                   if routing_execution_summary is not None else {}),
                **(dict(delay_constraint_mode="episode_rate_global",
                    episode_rate_global=dict(
                        routing_control_contract="legacy-preselection-held-slot-v1",
                        schema="episode-rate-global-v1", ledger=episode_rate_ledger.state_dict(),
                        included_in_episode_mean=bool(episode_system_eligible_packet_count),
                        K_move=config.episode_rate_K_move, K_route=config.episode_rate_K_route,
                        mu_used=episode_mu_delay, mu_after=mu_delay_after_episode,
                        lambda_cost_used=episode_lambda_cost, lambda_cost_after=lambda_cost_after_episode,
                        eta_move=config.episode_rate_eta_move, eta_route=config.episode_rate_eta_route,
                        effective_mu_used=config.episode_rate_K_move*episode_mu_delay,
                        effective_mu_after=config.episode_rate_K_move*mu_delay_after_episode,
                        effective_mu_update=config.episode_rate_K_move*(mu_delay_after_episode-episode_mu_delay),
                        effective_lambda_used=config.episode_rate_K_route*episode_lambda_cost,
                        effective_lambda_after=config.episode_rate_K_route*lambda_cost_after_episode,
                        effective_lambda_update=config.episode_rate_K_route*(lambda_cost_after_episode-episode_lambda_cost),
                        movement_raw_cost_sum=episode_rate_interval_total,
                        routing_raw_cost_sum=episode_rate_ledger.signed_cost_sum,
                        legacy_packet_count_cost_active=False,
                        movement_cost_formula="K_move*sum(delta cumulative DVP - terminal target)",
                        routing_cost_formula="K_route*(delta cumulative DVP - terminal target)",
                        movement_weighted_cost_sum=episode_weighted_delay_cost,
                        routing_scaled_cost_sum=episode_routing_immediate_cost_sum,
                        routing_team_sender_count=env.num_UAV,
                        routing_reward_scope="global_slot_team_complete_useful_bits_div10000",
                        routing_gamma=1.0, movement_gamma=1.0,
                        context=context_metadata(rate_scales),
                        critic_summary=dict(movement_updates=movement_agent.num_critic_update_iteration,
                            actor_updates=movement_agent.num_actor_update_iteration,
                            routing_updates=ddqn.num_training,
                            routing_reward_loss_tail=list(ddqn.loss_log)[-32:],
                            routing_cost_loss_tail=list(ddqn.cost_loss_log)[-32:])))
                   if rate_mode else {}),
                **routing_mode_metadata(config.routing_mode),
                "method_id": method_spec.method_id,
                "delay_diagnostics_enabled": bool(collect_delay_diagnostics),
                **(
                    {
                        "mutual_next_hop_guard_enabled": bool(
                            mutual_next_hop_guard
                        ),
                        "evaluation_routing_strategy_version": (
                            evaluation_routing_strategy["strategy_version"]
                        ),
                        "evaluation_routing_strategy_fingerprint": (
                            evaluation_routing_strategy["strategy_fingerprint"]
                        ),
                        "evaluation_routing_strategy_scope": (
                            evaluation_routing_strategy["scope"]
                        ),
                    }
                    if evaluation
                    else {}
                ),
                "sr_speed_mps": float(env.sr_speed_mps),
                "task_reassignment_trigger_mode": (
                    env.task_reassignment_trigger_mode
                ),
                "task_reassignment_interval_seconds": (
                    env.task_reassignment_interval_seconds
                ),
                "task_reassignment_metadata": copy.deepcopy(
                    env.assignment_metadata()["task_reassignment_trigger"]
                ),
                "task_assignment_history": copy.deepcopy(
                    env.assignment_history
                ),
                "performance_interval_history": copy.deepcopy(
                    env.performance_interval_history
                ),
                "performance_reassignment_history": copy.deepcopy(
                    env.performance_reassignment_history
                ),
                "com_reassignment_history": copy.deepcopy(
                    env.com_reassignment_history
                ),
                "sr_movement_diagnostics": sr_episode_summary,
                "sr_movement_events": copy.deepcopy(env.sr_movement_events),
                "sr_direct_state_history": copy.deepcopy(
                    env.sr_direct_state_history
                ),
                "sr_direct_to_gs_terminal": {
                    str(sr_id): bool(direct)
                    for sr_id, direct in sorted(env.sr_direct_to_gs.items())
                },
                "dual_task_service_diagnostics": dual_episode_rows,
                "routing_reward_total": float(episode_routing_reward),
                "routing_delivery_reward_total": float(
                    episode_routing_delivery_reward
                ),
                "routing_progress_reward_total": float(
                    episode_routing_progress_reward
                ),
                "routing_positive_progress_reward_total": float(
                    packet_engine.routing_positive_progress_reward_total
                ),
                "routing_negative_progress_reward_total": float(
                    packet_engine.routing_negative_progress_reward_total
                ),
                "routing_completed_uav_hop_count": int(
                    packet_engine.completed_uav_hop_count
                ),
                "routing_cross_slot_completed_uav_hop_count": int(
                    packet_engine.cross_slot_completed_uav_hop_count
                ),
                "routing_cross_slot_completed_uav_hop_fraction": (
                    float(packet_engine.cross_slot_completed_uav_hop_count)
                    / float(packet_engine.completed_uav_hop_count)
                    if packet_engine.completed_uav_hop_count
                    else None
                ),
                "routing_training_diagnostics": (
                    routing_training_diagnostic_summary
                ),
                "llm_explorer": (
                    {
                        "applied_guidance": llm_explorer.state_dict()[
                            "active_guidance"
                        ],
                        "statistics": copy.deepcopy(llm_explorer.statistics),
                    }
                    if llm_explorer is not None
                    else None
                ),
                "llm_artifact_id": (
                    llm_identity["artifact_content_sha256"]
                    if llm_identity is not None
                    else None
                ),
                "potential_artifact_id": (
                    potential_identity["artifact_content_sha256"]
                    if potential_identity is not None
                    else None
                ),
                "existing_movement_reward": float(
                    episode_existing_movement_reward
                ),
                "llm_extra_reward": float(episode_llm_extra_reward),
                "potential_shaping_sum": float(episode_potential_shaping),
                "potential_training": (
                    {
                        "schema_version": "uav-hrl-potential-episode-metrics-v1",
                        "candidate_id": potential_identity["candidate_id"],
                        "artifact_content_sha256": potential_identity[
                            "artifact_content_sha256"
                        ],
                        "interface_version": potential_runtime.design.artifact[
                            "potential_interface_version"
                        ],
                        "beta": float(potential_runtime.beta),
                        "gamma": float(potential_runtime.gamma),
                        "component_names": list(
                            potential_identity["component_order"]
                        ),
                        "weights": [
                            float(value) for value in potential_runtime.weights
                        ],
                        "raw_reward_sum": float(
                            episode_existing_movement_reward
                        ),
                        "shaping_sum": float(episode_potential_shaping),
                        "training_reward_sum": float(episode_reward),
                        "raw_step_reward": episode_raw_reward_stats.to_dict(),
                        "actor_updates": int(
                            movement_agent.num_actor_update_iteration
                            - episode_actor_updates_before
                        ),
                        "critic_updates": int(
                            movement_agent.num_critic_update_iteration
                            - episode_critic_updates_before
                        ),
                        "actor_updates_total": int(
                            movement_agent.num_actor_update_iteration
                        ),
                        "critic_updates_total": int(
                            movement_agent.num_critic_update_iteration
                        ),
                        "dinkelbach_lambda_used": float(episode_lambda),
                        "transition_count": int(config.episode_seconds),
                        "terminal_transition_count": 1,
                        "components": [
                            {
                                "index": index,
                                "name": potential_identity[
                                    "component_order"
                                ][index],
                                "weight": float(
                                    potential_runtime.weights[index]
                                ),
                                **{
                                    key: value.to_dict()
                                    for key, value in stats.items()
                                },
                            }
                            for index, stats in enumerate(
                                potential_component_stats
                            )
                        ],
                    }
                    if potential_runtime is not None
                    else None
                ),
                **(
                    {
                        "episode": int(episode + 1),
                        "llm_feature_names": [
                            str(item["name"])
                            for item in llm_runtime.design.candidate["features"]
                        ],
                        "llm_feature_reward_weights": [
                            float(value) for value in llm_runtime.design.weights
                        ],
                        "llm_feature_contribution_sums": [
                            float(value)
                            for value in episode_llm_feature_contributions
                        ],
                        "llm_base_reward_sum": float(
                            episode_existing_movement_reward
                        ),
                        "llm_weighted_extra_reward_sum": float(
                            llm_runtime.beta * episode_llm_extra_reward
                        ),
                        "llm_combined_reward_sum": float(episode_reward),
                        "dinkelbach_lambda_used": (
                            float(episode_lambda)
                            if method_spec.uses_dinkelbach
                            else None
                        ),
                        "movement_exploration": {
                            "warmup_random_action_intervals": int(
                                episode_warmup_random_action_intervals
                            ),
                            "behavior_noise_min": (
                                float(min(episode_behavior_noise_values))
                                if episode_behavior_noise_values
                                else None
                            ),
                            "behavior_noise_max": (
                                float(max(episode_behavior_noise_values))
                                if episode_behavior_noise_values
                                else None
                            ),
                            "sampling_noise_std": (
                                float(sampling_noise_std)
                                if sampling_mode
                                and sampling_noise_std is not None
                                else None
                            ),
                            "evaluation": bool(evaluation),
                        },
                    }
                    if llm_runtime is not None
                    else {}
                ),
                "llm_reward_beta": (
                    float(llm_runtime.beta) if llm_runtime is not None else None
                ),
                "combined_movement_reward": float(episode_reward),
                "rnd": (
                    {
                        "source": "online_pre_predictor_update",
                        "raw_error_mean": float(np.mean(episode_rnd_raw_errors)),
                        "raw_error_max": float(np.max(episode_rnd_raw_errors)),
                        "normalized_bonus_mean": float(
                            np.mean(episode_rnd_normalized_bonuses)
                        ),
                        "normalized_bonus_max": float(
                            np.max(episode_rnd_normalized_bonuses)
                        ),
                        "weighted_bonus_sum": float(
                            np.sum(episode_rnd_weighted_bonuses)
                        ),
                        "weighted_bonus_max": float(
                            np.max(episode_rnd_weighted_bonuses)
                        ),
                        "predictor_loss_mean": (
                            float(np.mean(episode_rnd_predictor_losses))
                            if episode_rnd_predictor_losses
                            else None
                        ),
                        "predictor_loss_last": rnd_explorer.last_predictor_loss,
                        "observation_count": int(rnd_explorer.observation_count),
                        "predictor_update_count": int(
                            rnd_explorer.predictor_update_count
                        ),
                        "actor_update_count": int(
                            movement_agent.num_actor_update_iteration
                        ),
                        "critic_update_count": int(
                            movement_agent.num_critic_update_iteration
                        ),
                        "warmup_phase": bool(
                            movement_agent.num_critic_update_iteration == 0
                        ),
                    }
                    if rnd_explorer is not None and episode_rnd_raw_errors
                    else None
                ),
                "training_seed": (
                    int(config.random_seed)
                    if config.random_seed is not None
                    else None
                ),
                "evaluation_split": (
                    scenario_manifest.split
                    if evaluation and scenario_manifest is not None
                    else None
                ),
                "scenario_id": scenario_id,
                "evaluation_manifest_hash": (
                    scenario_manifest.content_hash
                    if scenario_manifest is not None
                    else None
                ),
                "training_manifest_hash": (
                    checkpoint_provenance.get("training_manifest_hash")
                    if evaluation
                    else (
                        scenario_manifest.content_hash
                        if scenario_manifest is not None
                        else None
                    )
                ),
                "checkpoint_completed_episodes": checkpoint_provenance.get(
                    "checkpoint_completed_episodes"
                ),
                "checkpoint_metadata_fingerprint": checkpoint_provenance.get(
                    "checkpoint_metadata_fingerprint"
                ),
                "packet_deadline_policy": packet_engine.packet_deadline_policy,
                "primary_energy_efficiency_definition_id": COMPLETE_EE_DEFINITION,
                "num_GT": int(env.num_GT),
                "timely_goodput_mbits": timely_goodput_mbits,
                "total_timely_useful_mbits": total_timely_useful_bits / 1e6,
                "total_late_useful_mbits": total_late_useful_mbits,
                "total_all_useful_mbits": total_all_useful_mbits,
                "fov_generated_raw_bits": float(
                    packet_engine.fov_generated_raw_bits
                ),
                "fov_timely_delivered_raw_bits": float(
                    packet_engine.fov_timely_delivered_raw_bits
                ),
                "fov_timely_useful_bits": float(
                    packet_engine.fov_timely_useful_bits
                ),
                "fov_mean_capture_coverage": (
                    float(packet_engine.fov_capture_coverage_sum)
                    / int(packet_engine.fov_capture_coverage_count)
                    if packet_engine.fov_capture_coverage_count
                    else None
                ),
                "fov_zero_coverage_packet_count": int(
                    packet_engine.fov_zero_coverage_packet_count
                ),
                "com_timely_delivered_bits": float(
                    packet_engine.com_timely_delivered_bits
                ),
                "total_timely_useful_bits": total_timely_useful_bits,
                "fov_late_delivered_raw_bits": float(
                    packet_engine.fov_late_delivered_raw_bits
                ),
                "fov_late_useful_bits": float(
                    packet_engine.fov_late_useful_bits
                ),
                "com_late_delivered_bits": float(
                    packet_engine.com_late_delivered_bits
                ),
                "total_late_useful_bits": total_late_useful_bits,
                "total_all_useful_bits": total_all_useful_bits,
                "delivery_path_packet_counts": dict(
                    packet_engine.delivery_path_packet_counts
                ),
                "delivery_path_useful_bits": dict(
                    packet_engine.delivery_path_useful_bits
                ),
                "s2g_completed_packets": int(
                    packet_engine.s2g_completed_packets
                ),
                "s2u_completed_packets": int(
                    packet_engine.s2u_completed_packets
                ),
                "sr_first_hop_switch_count": int(
                    packet_engine.sr_first_hop_switch_count
                ),
                "sr_first_hop_retransmitted_bits": float(
                    packet_engine.sr_first_hop_retransmitted_bits
                ),
                "raw_final_hop_mbits": raw_final_hop_mbits,
                "total_mobility_energy_j": float(episode_energy),
                "energy_efficiency_mbit_per_j": safe_energy_efficiency(
                    primary_ee_useful_mbits, episode_energy
                ),
                "timely_energy_efficiency_mbit_per_j": safe_energy_efficiency(
                    timely_goodput_mbits, episode_energy
                ),
                "all_energy_efficiency_mbit_per_j": safe_energy_efficiency(
                    total_all_useful_mbits, episode_energy
                ),
                "fov_timely_delivered_packets": int(packet_engine.fov_delivered),
                "com_timely_delivered_packets": int(packet_engine.com_delivered),
                "fov_deadline_violations": int(packet_engine.fov_violated),
                "com_deadline_violations": int(packet_engine.com_violated),
                "total_deadline_violations": int(packet_engine.total_violated),
                **{
                    f"{task.lower()}_{field}": value
                    for task, metrics in packet_metrics.items()
                    for field, value in metrics.items()
                },
                "fov_rate_packets_per_second": float(
                    resolved_episode_rates["FOV"]
                ),
                "com_rate_packets_per_second": float(
                    resolved_episode_rates["COM"]
                ),
                "fov_deadline_seconds": float(
                    resolved_evaluation["task_deadlines_seconds"]["FOV"]
                ),
                "com_deadline_seconds": float(
                    resolved_evaluation["task_deadlines_seconds"]["COM"]
                ),
                "packet_injection_cutoff_seconds": float(
                    resolved_evaluation["packet_injection_cutoff_seconds"]
                ),
                "total_communication_bandwidth_hz": float(
                    resolved_evaluation["total_communication_bandwidth_hz"]
                ),
                "total_communication_bandwidth_mhz": float(
                    resolved_evaluation["total_communication_bandwidth_hz"]
                )
                / 1e6,
                "sr_tx_power_dbm": float(
                    resolved_evaluation["s2u_tx_power_dbm"]
                ),
                "uav_tx_power_dbm": float(
                    resolved_evaluation["uav_tx_power_dbm"]
                ),
                "episode_horizon_seconds": float(config.episode_seconds),
                "movement_transition_count": int(config.episode_seconds),
                "routing_slot_count": int(
                    config.episode_seconds * MOVEMENT_CONTROL_INTERVAL
                ),
                "discovered_roi_count": discovered_roi_count,
                "roi_discovery_ratio": found_gt_ratio,
                "all_rois_discovered": all_rois_discovered,
                "all_rois_discovered_time_s": all_rois_discovered_time_s,
                "first_discovery_time_by_roi_s": dict(
                    sorted(first_discovery_time_by_roi_s.items(), key=lambda item: int(item[0]))
                ),
                "terminal_coverage_ratio": coverage,
                "routing_cost_sum": episode_routing_immediate_cost_sum,
                "eligible_packet_count": episode_system_eligible_packet_count,
                "delay_violation_probability": episode_violation_probability,
                "sr_admission_drop_count": int(
                    packet_engine.sr_admission_drop_count
                ),
                "system_qos_violation_count": episode_system_violation_count,
                "system_qos_eligible_packets": (
                    episode_system_eligible_packet_count
                ),
                "system_qos_violation_probability": (
                    episode_violation_probability
                ),
                "system_eligible_packets": (
                    episode_system_eligible_packet_count
                ),
                "system_violated_packets": episode_system_violation_count,
                "system_violation_probability": episode_violation_probability,
                "routing_stage_eligible_packets": (
                    episode_routing_eligible_packet_count
                ),
                "routing_stage_violated_packets": (
                    episode_routing_stage_violation_count
                ),
                "routing_stage_violation_count": (
                    episode_routing_stage_violation_count
                ),
                "routing_stage_violation_probability": (
                    episode_routing_stage_violation_probability
                ),
                "routing_immediate_cost_sum": (
                    episode_routing_immediate_cost_sum
                ),
                **packet_path_diagnostics,
                "pre_routing_violation_count": int(
                    packet_engine.pre_routing_violation_count
                ),
                "lambda_cost_used": episode_lambda_cost,
                "lambda_cost_after_episode": lambda_cost_after_episode,
                "lambda_cost_update_status": (
                    getattr(ddqn, "last_lambda_update_status", None)
                    if method_spec.routing == "safe_ddqn" and not evaluation
                    else "checkpoint_frozen" if method_spec.routing == "safe_ddqn"
                    else None
                ),
                "td3_delay_cost_enabled": bool(
                    td3_delay_cost_state.enabled
                ),
                "td3_delay_cost_contract_version": (
                    TD3_DELAY_COST_CONTRACT_VERSION
                ),
                "mu_delay_used": float(episode_mu_delay),
                "mu_delay_after_episode": float(mu_delay_after_episode),
                "mu_delay_update_status": str(
                    td3_delay_cost_state.last_update_status
                ),
                "td3_delay_cost_scale_packets": float(
                    td3_delay_cost_state.cost_scale_packets
                ),
                "td3_delay_cost_eta": float(td3_delay_cost_state.eta_delay),
                "td3_delay_cost_target_probability": float(
                    td3_delay_cost_state.target_probability
                ),
                "td3_delay_raw_violation_cost_sum": int(
                    episode_deadline_violated_count
                ),
                "td3_delay_normalized_cost_sum": float(
                    episode_normalized_delay_cost
                ),
                "td3_delay_weighted_cost_sum": float(
                    episode_weighted_delay_cost
                ),
                "movement_base_reward_sum": float(
                    episode_base_movement_reward
                ),
                "movement_final_reward_sum": float(
                    episode_final_movement_reward
                ),
                "movement_reward_decomposition": {
                    "B_Mbit": float(episode_delivered_mbits),
                    "energy_J": float(episode_energy),
                    "lambda_EE": float(episode_lambda),
                    "lambda_EE_times_energy": float(
                        episode_lambda * episode_energy
                    ),
                    "ee_objective_before_constraints": float(
                        episode_base_movement_reward
                    ),
                    "c9_step_raw_mean_sum": float(
                        episode_c9_step_mean_sum
                    ),
                    "c10_step_raw_mean_sum": float(
                        episode_c10_step_mean_sum
                    ),
                    "com_step_raw_mean_sum": float(
                        episode_com_step_raw_mean_sum
                    ),
                    "com_step_weighted_penalty_sum": float(
                        episode_com_step_weighted_penalty_sum
                    ),
                    "actual_applied_constraint_penalty_sum": float(
                        episode_applied_constraint_penalty_sum
                    ),
                    "deadline_eligible_count": int(
                        episode_deadline_eligible_count
                    ),
                    "deadline_violated_count": int(
                        episode_deadline_violated_count
                    ),
                    "mu_delay": float(episode_mu_delay),
                    "delay_cost_scale_packets": float(
                        td3_delay_cost_state.cost_scale_packets
                    ),
                    "normalized_delay_cost_sum": float(
                        episode_normalized_delay_cost
                    ),
                    "weighted_delay_cost_sum": float(
                        episode_weighted_delay_cost
                    ),
                    "final_movement_reward_sum": float(
                        episode_final_movement_reward
                    ),
                    "c9_pair_sample_count": int(
                        episode_c9_penalty_samples
                    ),
                    "c10_pair_sample_count": int(
                        episode_c10_penalty_samples
                    ),
                    "com_pair_sample_count": int(
                        episode_com_range_penalty_samples
                    ),
                    "com_out_of_range_pair_observations": int(
                        episode_com_out_of_range_pairs
                    ),
                },
                "c9_step_raw_mean_sum": float(episode_c9_step_mean_sum),
                "c10_step_raw_mean_sum": float(episode_c10_step_mean_sum),
                "com_step_raw_mean_sum": float(
                    episode_com_step_raw_mean_sum
                ),
                "com_step_weighted_penalty_sum": float(
                    episode_com_step_weighted_penalty_sum
                ),
                "actual_applied_constraint_penalty_sum": float(
                    episode_applied_constraint_penalty_sum
                ),
                "c9_penalty_sum": float(episode_c9_penalty_sum),
                "c9_penalty_mean": (
                    episode_c9_penalty_sum / episode_c9_penalty_samples
                    if episode_c9_penalty_samples else 0.0
                ),
                "c9_penalty_sample_count": int(episode_c9_penalty_samples),
                "c10_penalty_sum": float(episode_c10_penalty_sum),
                "c10_penalty_mean": (
                    episode_c10_penalty_sum / episode_c10_penalty_samples
                    if episode_c10_penalty_samples else 0.0
                ),
                "c10_penalty_sample_count": int(episode_c10_penalty_samples),
                "com_range_penalty_sum": float(episode_com_range_penalty_sum),
                "com_range_penalty_mean": (
                    episode_com_range_penalty_sum
                    / episode_com_range_penalty_samples
                    if episode_com_range_penalty_samples else 0.0
                ),
                "com_range_penalty_sample_count": int(
                    episode_com_range_penalty_samples
                ),
                "c9_satisfied_pair_count": int(episode_c9_satisfied_pairs),
                "c9_violated_pair_count": int(episode_c9_violated_pairs),
                "c10_satisfied_pair_count": int(episode_c10_satisfied_pairs),
                "c10_violated_pair_count": int(episode_c10_violated_pairs),
                "com_in_range_assigned_pair_count": int(
                    episode_com_in_range_pairs
                ),
                "com_out_of_range_assigned_pair_count": int(
                    episode_com_out_of_range_pairs
                ),
                "coverage": coverage,
                "found_GT_ratio": found_gt_ratio,
                "routing_wait_count": int(packet_engine.wait_actions),
                "partial_transmission_count": int(
                    packet_engine.partial_transmissions
                ),
                "slot_budget_violation_count": int(
                    packet_engine.link_slot_budget_violations
                ),
            }
        )
        if llm_explorer is not None:
            llm_explorer.complete_episode(
                episode_index=episode,
                metrics={
                    "energy_efficiency_bit_per_j": (
                        total_all_useful_bits / float(episode_energy)
                        if float(episode_energy) > 0.0
                        else 0.0
                    ),
                    "timely_useful_delivery_bits": total_timely_useful_bits,
                    "late_useful_delivery_bits": total_late_useful_bits,
                    "all_complete_useful_delivery_bits": total_all_useful_bits,
                    "movement_energy_j": float(episode_energy),
                    "td3_original_cumulative_reward": float(
                        episode_existing_movement_reward
                    ),
                    "safe_ddqn_original_cumulative_reward": float(
                        episode_routing_reward
                    ),
                    "lambda_EE_Mbit_per_J_used": float(episode_lambda),
                    "lambda_cost_used": episode_lambda_cost,
                    "lambda_cost_after_episode": lambda_cost_after_episode,
                    "system_qos_eligible_packets": int(
                        episode_system_eligible_packet_count
                    ),
                    "system_qos_violation_count": int(
                        episode_system_violation_count
                    ),
                    "system_qos_violation_probability": (
                        episode_violation_probability
                    ),
                    "routing_stage_eligible_packets": int(
                        episode_routing_eligible_packet_count
                    ),
                    "routing_stage_violation_count": int(
                        episode_routing_stage_violation_count
                    ),
                    "routing_immediate_cost_sum": float(
                        episode_routing_immediate_cost_sum
                    ),
                    "c9_penalty_sum": float(episode_c9_penalty_sum),
                    "c9_penalty_sample_count": int(
                        episode_c9_penalty_samples
                    ),
                    "c10_penalty_sum": float(episode_c10_penalty_sum),
                    "c10_penalty_sample_count": int(
                        episode_c10_penalty_samples
                    ),
                    "com_range_penalty_sum": float(
                        episode_com_range_penalty_sum
                    ),
                    "com_range_penalty_sample_count": int(
                        episode_com_range_penalty_samples
                    ),
                    **(
                        {
                            key: episode_metrics[-1].get(key)
                            for key in (
                                "fov_generated_raw_bits",
                                "fov_timely_delivered_raw_bits",
                                "fov_timely_useful_bits",
                                "fov_mean_capture_coverage",
                                "fov_zero_coverage_packet_count",
                                "fov_timely_delivered_packets",
                                "com_timely_delivered_bits",
                                "com_timely_delivered_packets",
                                "fov_on_time_delivered_packets",
                                "fov_late_delivered_packets",
                                "fov_expired_dropped_packets",
                                "fov_sr_admission_drop_packets",
                                "com_on_time_delivered_packets",
                                "com_late_delivered_packets",
                                "com_expired_dropped_packets",
                                "com_sr_admission_drop_packets",
                                "fov_deadline_violations",
                                "com_deadline_violations",
                                "fov_generated_packets",
                                "com_generated_packets",
                                "fov_eligible_packets",
                                "com_eligible_packets",
                                "fov_violated_packets",
                                "com_violated_packets",
                            )
                        }
                        | {
                            "s2u_completed_packets": int(
                                packet_engine.s2u_completed_packets
                            ),
                            "s2u_partial_transmissions": int(
                                packet_engine.s2u_partial_transmissions
                            ),
                        }
                        if method_spec.llm_explorer_state_rule_enabled
                        or method_spec.llm_explorer_first_gen_enabled
                        else {}
                    ),
                },
            )
        if episode_height_control_summary is not None:
            control_summary = episode_height_control_summary.finish()
            episode_metrics[-1]["movement_control_summary"] = control_summary
            if not evaluation:
                persist_height_control_summary(
                    config.run_directory, episode + 1, scenario_id, control_summary
                )
        if rate_mode:
            # Keep per-episode summaries bounded independently of packet count.
            # The environment's within-episode bookkeeping is left intact.
            for key in ("task_assignment_history", "performance_interval_history",
                        "performance_reassignment_history", "com_reassignment_history",
                        "sr_movement_events", "sr_direct_state_history",
                        "dual_task_service_diagnostics"):
                episode_metrics[-1].pop(key, None)
        if episode_observer is not None:
            episode_observer(
                {
                    **episode_metrics[-1],
                    "episode": episode + 1,
                    "reward": float(episode_reward),
                    "delivered_mbits": float(episode_delivered_mbits),
                    "mobility_energy_j": float(episode_energy),
                    "dinkelbach_lambda": (
                        float(lambda_ee) if method_spec.uses_dinkelbach else None
                    ),
                    "reward_mode": method_spec.reward_mode,
                    "task_potential_enabled": bool(
                        method_spec.task_potential_enabled
                    ),
                }
            )
        if history_identity is not None:
            training_history_rows.append(
                build_training_history_row(
                    history_identity,
                    episode=episode + 1,
                    reward=episode_reward,
                    timely_goodput_mbits=timely_goodput_mbits,
                    total_timely_useful_mbits=timely_goodput_mbits,
                    total_late_useful_mbits=total_late_useful_mbits,
                    total_all_useful_mbits=total_all_useful_mbits,
                    mobility_energy_j=episode_energy,
                    eligible_packet_count=episode_system_eligible_packet_count,
                    delay_violation_count=int(episode_system_violation_count),
                    delay_violation_probability=episode_violation_probability,
                    system_eligible_packets=(
                        episode_system_eligible_packet_count
                    ),
                    system_violated_packets=(
                        episode_system_violation_count
                    ),
                    system_violation_probability=(
                        episode_violation_probability
                    ),
                    routing_stage_eligible_packets=(
                        episode_routing_eligible_packet_count
                    ),
                    routing_stage_violated_packets=(
                        episode_routing_stage_violation_count
                    ),
                    routing_stage_violation_probability=(
                        episode_routing_stage_violation_probability
                    ),
                    routing_immediate_cost_sum=(
                        episode_routing_immediate_cost_sum
                    ),
                    lambda_cost_used=episode_lambda_cost,
                    lambda_cost_after_episode=lambda_cost_after_episode,
                    routing_reward_total=episode_routing_reward,
                    routing_delivery_reward_total=(
                        episode_routing_delivery_reward
                    ),
                    routing_progress_reward_total=(
                        episode_routing_progress_reward
                    ),
                    routing_positive_progress_reward_total=(
                        packet_engine.routing_positive_progress_reward_total
                    ),
                    routing_negative_progress_reward_total=(
                        packet_engine.routing_negative_progress_reward_total
                    ),
                    routing_completed_uav_hop_count=(
                        packet_engine.completed_uav_hop_count
                    ),
                    routing_cross_slot_completed_uav_hop_count=(
                        packet_engine.cross_slot_completed_uav_hop_count
                    ),
                    routing_cross_slot_completed_uav_hop_fraction=(
                        float(packet_engine.cross_slot_completed_uav_hop_count)
                        / float(packet_engine.completed_uav_hop_count)
                        if packet_engine.completed_uav_hop_count
                        else None
                    ),
                    **dinkelbach_event,
                )
            )
            training_history_rows = write_training_history(
                config.run_directory,
                training_history_rows,
                history_identity,
            )
        lambda_summary = (
            f"lambda_used={episode_lambda:.9f} lambda_after={lambda_ee:.9f}"
            if method_spec.uses_dinkelbach
            else "dinkelbach=disabled"
        )
        if getattr(packet_engine, "_verify_attrib", False):
            totals = packet_engine.verify_episode_totals
            bits_total = totals["bits_attributed"] + totals["bits_unattributed"]
            viol_total = totals["viol_attributed"] + totals["viol_unattributed"]
            print(
                f"[verify-attrib] episode={episode + 1} attributed_bits_frac="
                f"{totals['bits_attributed'] / max(bits_total, 1e-9):.4f} "
                f"attributed_viol_frac={totals['viol_attributed'] / max(viol_total, 1):.4f} "
                f"attributed_bits_mbit={totals['bits_attributed'] / 1e6:.3f} "
                f"team_delivered_mbit={episode_delivered_mbits:.3f} "
                f"attributed_viol={totals['viol_attributed']} team_violated={episode_deadline_violated_count} "
                f"bit_dvp={totals['violated_bits'] / max(totals['eligible_bits'], 1e-9):.4f}"
            )
        # VERIFICATION-ONLY: dump factored local-reward replay fields every 50 episodes
        # (aligned with the full checkpoint's joint replay of the same episode).
        if (
            os.environ.get("UAV_VERIFY_FACTORED") == "1"
            and not evaluation
            and config.run_directory is not None
            and (episode + 1) % int(os.environ.get("UAV_VERIFY_DUMP_EVERY", "50")) == 0
            and getattr(joint_replay, "verify_factored", False)
        ):
            np.savez_compressed(
                Path(config.run_directory) / f"verify_factored_local_ep{episode + 1:04d}.npz",
                local_bits=joint_replay.verify_local_bits[: joint_replay.size],
                local_com_pen=joint_replay.verify_local_com_pen[: joint_replay.size],
                local_energy=joint_replay.verify_local_energy[: joint_replay.size],
                local_viol=joint_replay.verify_local_viol[: joint_replay.size],
                phi_pre=joint_replay.verify_phi_pre[: joint_replay.size],
                phi_post=joint_replay.verify_phi_post[: joint_replay.size],
                mu_delay=np.asarray(float(td3_delay_cost_state.current_mu_delay)),
                ptr=np.asarray(joint_replay.ptr),
                total_added=np.asarray(joint_replay.total_added),
                lambda_ee=np.asarray(lambda_ee),
            )
        print(
            f"[Episode {episode + 1}] joint_transitions={config.episode_seconds} "
            f"reward={episode_reward:.6f} delivered={episode_delivered_mbits:.6f} Mbit "
            f"energy={episode_energy:.6f} J {lambda_summary} "
            f"routing_reward={episode_routing_reward:.6f} "
            f"raw_final_bits={packet_engine.raw_final_hop_bits:.0f} "
            f"timely_bits={packet_engine.timely_goodput_bits:.0f} "
            f"late_bits={packet_engine.total_late_useful_bits:.0f} "
            f"all_complete_bits={packet_engine.total_all_useful_bits:.0f} "
            f"wait={packet_engine.wait_actions} partial={packet_engine.partial_transmissions} "
            f"deadline_drops={packet_engine.deadline_drops} "
            f"critic_updates={movement_agent.num_critic_update_iteration} "
            f"actor_updates={movement_agent.num_actor_update_iteration}"
            + (
                " routing_diag="
                f"zero={routing_training_diagnostic_summary['slot_zero_reward_fraction']} "
                f"r_updates={routing_training_diagnostic_summary['routing_reward_optimizer_updates']} "
                f"c_updates={routing_training_diagnostic_summary['routing_cost_optimizer_updates']}"
                if routing_training_diagnostic_summary is not None
                else ""
            )
            + (
                f" original_reward={episode_existing_movement_reward:.6f}"
                f" ee={safe_energy_efficiency(total_all_useful_mbits, episode_energy):.9f}"
                f" rnd_bonus_mean={np.mean(episode_rnd_normalized_bonuses):.6f}"
                f" rnd_bonus_max={np.max(episode_rnd_normalized_bonuses):.6f}"
                f" predictor_loss={rnd_explorer.last_predictor_loss}"
                if rnd_explorer is not None and episode_rnd_normalized_bonuses
                else ""
            )
        )
        if dinkelbach_event is not None and dinkelbach_event[
            "dinkelbach_block_completed"
        ]:
            first_episode = (
                (dinkelbach_event["dinkelbach_block_index"] - 1)
                * config.dinkelbach_update_interval_episodes
                + 1
            )
            print(
                f"[Dinkelbach block "
                f"{dinkelbach_event['dinkelbach_block_index']}]\n"
                f"episodes={first_episode}-{episode + 1}\n"
                f"complete_mbits="
                f"{dinkelbach_event['dinkelbach_block_complete_mbits_so_far']:.9f}\n"
                f"mobility_energy_j="
                f"{dinkelbach_event['dinkelbach_block_energy_joules_so_far']:.9f}\n"
                f"lambda_old={dinkelbach_event['dinkelbach_lambda_used']:.12g}\n"
                f"lambda_new="
                f"{dinkelbach_event['dinkelbach_lambda_after_episode']:.12g}\n"
                f"status={dinkelbach_event['dinkelbach_update_status']}"
            )

        if (
            not evaluation
            and
            checkpoint_required
            and
            config.enable_model_checkpoints
            and (
                (episode + 1 in checkpoint_episodes)
                if checkpoint_episodes is not None
                else _is_checkpoint_episode(
                    episode + 1,
                    config.total_episodes,
                    config.model_checkpoint_every,
                )
            )
        ):
            save_model_checkpoint(
                os.path.join(
                    config.checkpoint_root, "models", f"ep_{episode + 1:04d}"
                ),
                episode=episode,
                td3=movement_agent,
                ddqn=ddqn,
                movement_state_dim=movement_state_dim,
                joint_action_dim=JOINT_ACTION_DIM,
                routing_state_dim=routing_state_dim,
                calibration=calibration,
                experiment_metadata={
                    **experiment_identity,
                    "lambda_ee": (
                        float(lambda_ee) if method_spec.uses_dinkelbach else None
                    ),
                    "dinkelbach_state": (
                        dinkelbach_state.training_state()
                        if method_spec.uses_dinkelbach
                        else {"active": False, "update_count": 0}
                    ),
                    "td3_delay_cost_state": td3_delay_cost_state.metadata(),
                    "movement_training_lifecycle": movement_lifecycle.state_dict(),
                    "formal_config": formal_config,
                },
                routing_lifecycle_state=(
                    routing_lifecycle.state_dict()
                    if routing_lifecycle is not None
                    else None
                ),
                llm_artifact_dir=(
                    llm_design.directory if llm_design is not None else None
                ),
                potential_artifact_dir=(
                    potential_design.directory
                    if potential_design is not None
                    else None
                ),
                rnd_explorer=rnd_explorer,
            )
        if (
            not evaluation
            and
            checkpoint_required
            and
            config.enable_full_resume
            and (
                (episode + 1 in checkpoint_episodes)
                if checkpoint_episodes is not None
                else _is_checkpoint_episode(
                    episode + 1,
                    config.total_episodes,
                    config.full_resume_every,
                )
            )
        ):
            save_full_resume_checkpoint(
                os.path.join(
                    config.checkpoint_root, "full", f"ep_{episode + 1:04d}"
                ),
                episode=episode,
                td3=movement_agent,
                ddqn=ddqn,
                joint_replay=joint_replay,
                routing_replay=routing_replay,
                training_state=_full_training_state(
                    episode=episode,
                    dinkelbach_state=dinkelbach_state,
                    reward_log=reward_log,
                    delivered_log=delivered_log,
                    energy_log=energy_log,
                    lambda_used_log=lambda_used_log,
                    lambda_after_episode_log=lambda_after_episode_log,
                    total_joint_transitions=total_joint_transitions,
                    routing_slots_executed=routing_slots_executed,
                    td3_noise_log=td3_noise_log,
                    routing_epsilon_log=routing_epsilon_log,
                    lambda_cost_used_log=lambda_cost_used_log,
                    lambda_cost_after_episode_log=(
                        lambda_cost_after_episode_log
                    ),
                    mu_delay_used_log=mu_delay_used_log,
                    mu_delay_after_episode_log=mu_delay_after_episode_log,
                    td3_delay_cost_state=td3_delay_cost_state.metadata(),
                    fov_ema_state=packet_engine.fov_ema_state(),
                    sr_route_state=env.sr_route_state(),
                    routing_lifecycle_state=(
                        routing_lifecycle.state_dict()
                        if routing_lifecycle is not None
                        else None
                    ),
                    exploration_state={
                        key: resolved_exploration[key]
                        for key in (
                            "exploration_schedule_version",
                            "movement_exploration_decay_episodes",
                            "routing_epsilon_decay_episodes",
                            "resolved_movement_decay_steps",
                            "resolved_routing_decay_slots",
                            "movement_noise_start",
                            "movement_noise_end",
                            "routing_epsilon_start",
                            "routing_epsilon_end",
                        )
                    },
                    warmup_joint_transitions=movement_timing["movement_behavior_start_steps"],
                    training_history_rows=training_history_rows,
                    dinkelbach_active=method_spec.uses_dinkelbach,
                    named_rng_state=rng_streams.state_dict(),
                    channel_lifecycle_state=env.channel_state_dict(),
                    routing_transition_state=(
                        routing_transition_ledger.state_dict()
                        if routing_transition_ledger is not None
                        else RoutingTransitionLedger().state_dict()
                    ),
                    packet_engine_state=packet_engine.checkpoint_state(),
                    llm_explorer_state=(
                        llm_explorer.state_dict()
                        if llm_explorer is not None
                        else None
                    ),
                    movement_training_lifecycle=movement_lifecycle.state_dict(),
                    episode_rate_global_state=(dict(ledger=episode_rate_ledger.state_dict(),
                        routing_pending={}, movement_pending=None) if rate_mode else None),
                    routing_cost_audit_state=(routing_cost_audit_collector.state_dict()
                                              if routing_cost_audit_collector is not None else None),
                ),
                formal_config=formal_config,
                movement_state_dim=movement_state_dim,
                joint_action_dim=JOINT_ACTION_DIM,
                routing_state_dim=routing_state_dim,
                calibration=calibration,
                experiment_metadata={
                    **experiment_identity,
                    "lambda_ee": (
                        float(lambda_ee) if method_spec.uses_dinkelbach else None
                    ),
                    "dinkelbach_state": (
                        dinkelbach_state.training_state()
                        if method_spec.uses_dinkelbach
                        else {"active": False, "update_count": 0}
                    ),
                    "td3_delay_cost_state": td3_delay_cost_state.metadata(),
                    "movement_training_lifecycle": movement_lifecycle.state_dict(),
                    "formal_config": formal_config,
                },
                keep_last=config.full_resume_keep_last,
                llm_artifact_dir=(
                    llm_design.directory if llm_design is not None else None
                ),
                potential_artifact_dir=(
                    potential_design.directory
                    if potential_design is not None
                    else None
                ),
                rnd_explorer=rnd_explorer,
            )

    if config.enable_csv:
        os.makedirs("results", exist_ok=True)
        csv_frame = _legacy_training_frame(
            initial_log_length=initial_log_length,
            reward_log=reward_log,
            delivered_log=delivered_log,
            energy_log=energy_log,
            lambda_used_log=lambda_used_log,
            lambda_after_episode_log=lambda_after_episode_log,
        )
        csv_path = "results/centralized_td3_training.csv"
        append = config.resume_dir is not None and os.path.isfile(csv_path)
        csv_frame.to_csv(
            csv_path,
            mode="a" if append else "w",
            header=not append,
            index=False,
        )
    if config.enable_plots:
        plt.figure(figsize=(8, 6))
        plt.plot(reward_log, label="Centralized TD3 reward")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()

    evaluation_invariants = None
    evaluation_state_fingerprints = None
    if evaluation:
        evaluation_state_after = _evaluation_state_snapshot(
            movement_agent,
            ddqn,
            joint_replay,
            routing_replay,
            dinkelbach_state,
            {
                "movement_post_warmup_transition_count": max(
                    total_joint_transitions - movement_timing["movement_behavior_start_steps"],
                    0,
                ),
                "routing_lifecycle_state": (
                    routing_lifecycle.state_dict()
                    if routing_lifecycle is not None
                    else None
                ),
            },
        )
        evaluation_invariants = _evaluation_invariants(
            evaluation_state_before,
            evaluation_state_after,
            routing_epsilon_log,
            td3_noise_log,
            sampling_noise_std=(
                float(sampling_noise_std) if sampling_mode else None
            ),
        )
        evaluation_state_fingerprints = {
            "before": _learning_state_fingerprint(evaluation_state_before),
            "after": _learning_state_fingerprint(evaluation_state_after),
        }
        if (
            evaluation_state_fingerprints["before"]
            != evaluation_state_fingerprints["after"]
        ):
            raise AssertionError("evaluation learning-state fingerprint changed")

        if (
            rnd_explorer is not None
            and rnd_explorer.fingerprint()
            != rnd_evaluation_fingerprint_before
        ):
            raise AssertionError("evaluation RND network or statistics changed")

    backlog_invariant_passed = None
    deadline_counter_consistent = None
    if config.mode == "smoke":
        backlog_invariant_passed = all(
            np.isclose(
                float(packet_engine.backlog_bits.get(uav_id, 0.0)),
                packet_engine.recompute_backlog_for_assertion(uav_id),
            )
            for uav_id in range(env.num_UAV)
        )
        deadline_counter_consistent = (
            packet_engine.total_violated
            == packet_engine.fov_violated + packet_engine.com_violated
            and 0 <= packet_engine.deadline_drops <= packet_engine.total_violated
        )
        if not backlog_invariant_passed:
            raise AssertionError("incremental backlog invariant failed")
        if not deadline_counter_consistent:
            raise AssertionError("deadline counters are inconsistent")
        print(
            "[Smoke checks] "
            f"backlog_invariant={backlog_invariant_passed} "
            f"deadline_counters={deadline_counter_consistent}"
        )

    checkpoint_training = checkpoint_provenance.get(
        "checkpoint_training_provenance"
    )
    evaluation_runtime = (
        _evaluation_runtime_provenance(
            method_spec,
            scenario_manifest,
            config,
            resolved_evaluation,
            routing_lifecycle,
            ddqn,
            experiment_identity["git_sha"],
        )
        if evaluation
        else None
    )
    evaluation_aliases = (
        _evaluation_provenance_aliases(checkpoint_training, evaluation_runtime)
        if evaluation
        else None
    )
    if llm_runtime is not None:
        llm_runtime.close()
    if potential_runtime is not None:
        potential_runtime.close()

    return {
        "episodes": len(reward_log),
        "episodes_run": len(reward_log) - initial_log_length,
        "joint_transitions": total_joint_transitions,
        "critic_updates": movement_agent.num_critic_update_iteration,
        "actor_updates": movement_agent.num_actor_update_iteration,
        "routing_state_dim": routing_state_dim,
        "movement_state_dim": movement_state_dim,
        "original_movement_state_dim": MOVEMENT_STATE_DIM,
        "rnd": rnd_explorer.metadata() if rnd_explorer is not None else None,
        "rnd_fingerprint": (
            rnd_explorer.fingerprint() if rnd_explorer is not None else None
        ),
        "rnd_evaluation_fingerprint_before": rnd_evaluation_fingerprint_before,
        "llm_artifact_identity": copy.deepcopy(llm_identity),
        "llm_explorer": (
            {
                "configuration": {
                    **(
                        explorer_metadata_state_rule(llm_explorer_config)
                        if method_spec.llm_explorer_state_rule_enabled
                        else explorer_metadata_td3_only(llm_explorer_config)
                        if method_spec.llm_explorer_td3_only_enabled
                        else explorer_metadata_v3(llm_explorer_config)
                        if method_spec.llm_explorer_v3_enabled
                        else explorer_metadata(
                            llm_explorer_config, method_spec.method_id
                        )
                    ),
                    "log_mode": llm_explorer.log_mode,
                    "method_id": method_spec.method_id,
                },
                "statistics": copy.deepcopy(llm_explorer.statistics),
                "state": llm_explorer.state_dict(),
            }
            if llm_explorer is not None
            else None
        ),
        "potential_artifact_identity": copy.deepcopy(potential_identity),
        "joint_action_dim": JOINT_ACTION_DIM,
        "movement_training_lifecycle": movement_lifecycle.state_dict(),
        "movement_training_timing": movement_timing,
        "movement_diagnostics": movement_diagnostic_summaries,
        "movement_diagnostic_paths": movement_diagnostic_paths,
        "routing_cost_audit_summaries": routing_cost_audit_summaries,
        "num_uav": NUM_UAV,
        "reserved_search_uav_ids": list(env.reserved_search_uav_ids),
        "search_release_time_seconds": env.search_release_time,
        "search_release_coverage": env.search_release_coverage,
        "assignment_invocations": int(env.assignment_invocations),
        "movement_agent_kind": movement_agent.agent_kind,
        "movement_agent_gamma": movement_agent.gamma,
        "movement_agent_configuration": movement_agent_configuration(
            method_spec, config
        ),
        **(
            {"centralized_td3_gamma": movement_agent.gamma}
            if movement_agent.agent_kind == "td3"
            else {}
        ),
        "routing_ddqn_gamma": ddqn.gamma,
        "routing_agent_kind": ddqn.routing_agent_kind,
        "routing_policy": method_spec.routing,
        "joint_replay_size": (
            int(joint_replay.size) if joint_replay is not None else 0
        ),
        "joint_replay_diagnostics": (
            joint_replay.diagnostics() if joint_replay is not None else None
        ),
        "rng_contract_version": RNG_CONTRACT_VERSION,
        "rng_contract": rng_streams.metadata(),
        "routing_replay_size": (
            int(routing_replay.size) if routing_replay is not None else 0
        ),
        "lambda": float(lambda_ee) if method_spec.uses_dinkelbach else None,
        "dinkelbach_update_count": (
            int(dinkelbach_state.update_count) if method_spec.uses_dinkelbach else 0
        ),
        "dinkelbach_state": (
            dinkelbach_state.training_state()
            if method_spec.uses_dinkelbach
            else {"active": False, "update_count": 0}
        ),
        "calibration": calibration,
        "duplicate_target_assertions": duplicate_target_assertions,
        "environment_actor_calls": environment_actor_calls,
        "proposal_batches": proposal_batches,
        "energy_evaluations": energy_evaluations,
        "terminal_joint_transitions": terminal_joint_transitions,
        "routing_slots_executed": routing_slots_executed,
        "routing_training_diagnostics_enabled": bool(
            config.routing_training_diagnostics
        ),
        "routing_training_diagnostic_contract_version": (
            ROUTING_TRAINING_DIAGNOSTIC_CONTRACT_VERSION
            if config.routing_training_diagnostics
            else None
        ),
        "routing_training_diagnostics_path": (
            str(
                (
                    Path(config.run_directory)
                    / "routing_training_diagnostics.jsonl"
                ).resolve()
            )
            if config.routing_training_diagnostics
            and config.run_directory is not None
            else None
        ),
        "routing_training_global_slot_count": (
            routing_lifecycle.global_slot_count
            if routing_lifecycle is not None
            else 0
        ),
        "ddqn_action_selections": ddqn_action_selections,
        "ddqn_training_updates": ddqn.num_training,
        "routing_target_update_count": getattr(
            ddqn, "target_update_count", 0
        ),
        "routing_reward_optimizer_update_count": getattr(
            ddqn, "reward_optimizer_update_count", 0
        ),
        "routing_cost_optimizer_update_count": getattr(
            ddqn, "cost_optimizer_update_count", 0
        ),
        "routing_reward_target_update_count": getattr(
            ddqn, "reward_target_update_count", 0
        ),
        "routing_cost_target_update_count": getattr(
            ddqn, "cost_target_update_count", 0
        ),
        "routing_lifecycle_state": (
            routing_lifecycle.state_dict()
            if routing_lifecycle is not None
            else None
        ),
        "exploration_schedule_configuration": resolved_exploration,
        "movement_post_warmup_transition_count": max(
            total_joint_transitions - movement_timing["movement_behavior_start_steps"], 0
        ),
        "lambda_cost": (
            float(ddqn.lambda_cost)
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_constraint_state": (
            ddqn.constraint_state()
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "lambda_cost_used_log": lambda_cost_used_log,
        "lambda_cost_after_episode_log": lambda_cost_after_episode_log,
        "mu_delay_used_log": mu_delay_used_log,
        "mu_delay_after_episode_log": mu_delay_after_episode_log,
        "td3_delay_cost_state": td3_delay_cost_state.metadata(),
        "fov_ema_state": packet_engine.fov_ema_state(),
        "sr_route_state": env.sr_route_state(),
        "channel_lifecycle_state": env.channel_state_dict(),
        "channel_profile_generation_seconds": (
            env.channel.last_profile_generation_seconds
        ),
        "td3_noise_log": td3_noise_log,
        "movement_noise_log": td3_noise_log,
        "routing_epsilon_log": routing_epsilon_log,
        "raw_final_hop_bits": packet_engine.raw_final_hop_bits,
        "timely_goodput_bits": packet_engine.timely_goodput_bits,
        "fov_generated_raw_bits": packet_engine.fov_generated_raw_bits,
        "fov_timely_delivered_raw_bits": (
            packet_engine.fov_timely_delivered_raw_bits
        ),
        "fov_timely_useful_bits": packet_engine.fov_timely_useful_bits,
        "fov_mean_capture_coverage": (
            packet_engine.fov_capture_coverage_sum
            / packet_engine.fov_capture_coverage_count
            if packet_engine.fov_capture_coverage_count
            else None
        ),
        "fov_zero_coverage_packet_count": (
            packet_engine.fov_zero_coverage_packet_count
        ),
        "com_timely_delivered_bits": packet_engine.com_timely_delivered_bits,
        "total_timely_useful_bits": packet_engine.total_timely_useful_bits,
        "fov_late_delivered_raw_bits": packet_engine.fov_late_delivered_raw_bits,
        "fov_late_useful_bits": packet_engine.fov_late_useful_bits,
        "com_late_delivered_bits": packet_engine.com_late_delivered_bits,
        "total_late_useful_bits": packet_engine.total_late_useful_bits,
        "total_all_useful_bits": packet_engine.total_all_useful_bits,
        "timely_delivered_packets": packet_engine.total_delivered,
        "deadline_violated_packets": packet_engine.total_violated,
        "routing_wait_actions": packet_engine.wait_actions,
        "partial_transmissions": packet_engine.partial_transmissions,
        "deadline_drops": packet_engine.deadline_drops,
        "link_slot_budget_violations": packet_engine.link_slot_budget_violations,
        "backlog_invariant_passed": backlog_invariant_passed,
        "deadline_counter_consistent": deadline_counter_consistent,
        "evaluation": bool(evaluation),
        "sampling_mode": sampling_mode,
        "sampling_noise_std": (
            float(sampling_noise_std) if sampling_mode else None
        ),
        "sampling_seed": int(sampling_seed) if sampling_mode else None,
        "replay_auxiliary_schema": replay_auxiliary_metadata(),
        "evaluation_invariants": evaluation_invariants,
        "evaluation_state_fingerprints": evaluation_state_fingerprints,
        "scenario_ids": executed_scenario_ids,
        "episode_metrics": episode_metrics,
        "sr_movement_diagnostics": sr_movement_diagnostics,
        "sr_movement_episode_summaries": sr_movement_episode_summaries,
        "dual_task_service_diagnostics": dual_task_service_diagnostics,
        "packet_outcome_artifacts": packet_outcome_artifacts,
        "packet_outcome_streamed_episode_count": (
            packet_outcome_streamed_episode_count
        ),
        "routing_q_score_diagnostics": (
            routing_q_score_accumulator.summary()
            if routing_q_score_accumulator is not None
            else None
        ),
        "routing_q_score_voluntary_waits": (
            list(routing_q_score_accumulator.voluntary_wait_events)
            if routing_q_score_accumulator is not None
            else None
        ),
        "trajectory_artifacts": [
            {
                **artifact,
                "method_id": method_spec.method_id,
                "method_spec": method_spec.to_dict(),
                "checkpoint_path": (
                    os.path.abspath(checkpoint_dir) if checkpoint_dir else None
                ),
                "checkpoint_required": checkpoint_required,
                "checkpoint_fingerprint": checkpoint_provenance.get(
                    "checkpoint_metadata_fingerprint"
                ),
                "checkpoint_metadata_fingerprint": checkpoint_provenance.get(
                    "checkpoint_metadata_fingerprint"
                ),
                "checkpoint_models_sha256": checkpoint_provenance.get(
                    "checkpoint_models_sha256"
                ),
                "checkpoint_artifact_fingerprint": checkpoint_provenance.get(
                    "checkpoint_artifact_fingerprint"
                ),
                "checkpoint_training_provenance": copy.deepcopy(
                    checkpoint_training
                ),
                "evaluation_runtime_provenance": copy.deepcopy(
                    evaluation_runtime
                ),
            }
            for artifact in trajectory_artifacts
        ],
        "delay_diagnostic_artifacts": delay_diagnostic_artifacts,
        "run_metadata": {
            "delay_diagnostics_enabled": bool(collect_delay_diagnostics),
            "visual_sensing_contract_version": VISUAL_SENSING_CONTRACT_VERSION,
            "visual_sensing_configuration": visual_sensing_metadata(),
            **experiment_identity,
            **checkpoint_provenance,
            "resume_checkpoint_compatibility": resume_checkpoint_compatibility,
            "checkpoint_training_provenance": copy.deepcopy(
                checkpoint_training
            ),
            "evaluation_runtime_provenance": copy.deepcopy(
                evaluation_runtime
            ),
            "training_environment_width_m": int(ENVIRONMENT_WIDTH_M),
            "training_environment_height_m": int(ENVIRONMENT_HEIGHT_M),
            "evaluation_environment_width_m": int(env.env_width),
            "evaluation_environment_height_m": int(env.env_height),
            "scenario_sr_base_speed_mps": float(env.sr_base_speed_mps),
            "effective_sr_speed_mps": float(env.sr_speed_mps),
            "task_reassignment_trigger_mode": (
                env.task_reassignment_trigger_mode
            ),
            "task_reassignment_interval_seconds": (
                env.task_reassignment_interval_seconds
            ),
            "task_reassignment_trigger_metadata": {
                "contract_version": TASK_REASSIGNMENT_TRIGGER_CONTRACT_VERSION,
                "mode": env.task_reassignment_trigger_mode,
                "interval_seconds": env.task_reassignment_interval_seconds,
            },
            "sr_speed_override_mps": resolved_evaluation["sr_speed_mps"],
            "sr_update_seconds": float(env.sr_update_seconds),
            "training_episode_horizon_s": int(
                FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"]
            ),
            "evaluation_episode_horizon_s": int(config.episode_seconds),
            "zero_shot_horizon_shift": bool(
                evaluation
                and int(config.episode_seconds)
                != int(FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"])
            ),
            "remaining_time_normalization_horizon_s": int(config.episode_seconds),
            "remaining_time_normalization": "current_evaluation_episode_horizon",
            "episode_horizon_seconds_observed_by_policy": bool(
                method_spec.llm_enabled
            ),
            "remaining_time_definition": (
                "(evaluation_horizon_s - elapsed_s) / evaluation_horizon_s"
            ),
            "zero_shot_environment_shift": bool(
                evaluation
                and (
                    env.env_width != int(ENVIRONMENT_WIDTH_M)
                    or env.env_height != int(ENVIRONMENT_HEIGHT_M)
                )
            ),
            "environment_shift_type": (
                (
                    evaluation_runtime["resolved_evaluation_config"][
                        "environment_shift_type"
                    ]
                    if evaluation_runtime is not None
                    else None
                )
            ),
            "environment_shift_types": (
                evaluation_runtime["resolved_evaluation_config"][
                    "environment_shift_types"
                ]
                if evaluation_runtime is not None
                else []
            ),
            "new_training_started": False if evaluation else True,
            "environment_size_observed_by_policy": bool(method_spec.llm_enabled),
            "coordinate_normalization": "current_environment_width_height",
            **(
                evaluation_aliases
                if evaluation
                else {
                    "training_episode_count": int(
                        experiment_identity["training_episode_count"]
                    ),
                    "evaluation_episode_count": None,
                    "checkpoint_training_episode_count": None,
                    "checkpoint_training_git_sha": None,
                    "evaluation_git_sha": None,
                }
            ),
            "formal_config": formal_config,
            "dinkelbach_config": (
                dinkelbach_config_metadata(config)
                if method_spec.uses_dinkelbach
                else None
            ),
            "dinkelbach_state": (
                dinkelbach_state.training_state()
                if method_spec.uses_dinkelbach
                else {"active": False, "update_count": 0}
            ),
            "safe_ddqn_constraint_state": (
                ddqn.constraint_state()
                if method_spec.routing == "safe_ddqn"
                else None
            ),
            "routing_mask_scope": "every_slot",
            **resolved_routing,
            **resolved_exploration,
            "routing_optimizer_update_count": (
                evaluation_aliases["routing_optimizer_update_count"]
                if evaluation
                else int(ddqn.num_training)
            ),
            "routing_target_update_count": (
                evaluation_aliases["routing_target_update_count"]
                if evaluation
                else int(getattr(ddqn, "target_update_count", 0))
            ),
            "routing_epsilon_decay_start_slot": (
                evaluation_aliases["routing_epsilon_decay_start_slot"]
                if evaluation
                else (
                    routing_lifecycle.epsilon_decay_start_slot
                    if routing_lifecycle is not None
                    else None
                )
            ),
            "lambda_cost_source": (
                "checkpoint_frozen"
                if evaluation and method_spec.routing == "safe_ddqn"
                else None
            ),
            "fov_ema_state": packet_engine.fov_ema_state(),
            "sr_route_state": env.sr_route_state(),
            "resolved_packet_configuration": {
                **copy.deepcopy(resolved_evaluation),
                "episode_horizon_seconds": float(config.episode_seconds),
                "com_packet_size_bits": COM_PACKET_SIZE_BITS,
                "com_offered_rate_bps": (
                    float(resolved_evaluation["traffic_rates_packets_per_second"]["COM"])
                    * COM_PACKET_SIZE_BITS
                    if resolved_evaluation["traffic_rates_packets_per_second"]["COM"]
                    is not None
                    else COM_OFFERED_RATE_BPS
                ),
                "communication_bandwidth_pool_hz": float(
                    resolved_evaluation["total_communication_bandwidth_hz"]
                ),
                "sr_tx_power_dbm": float(
                    resolved_evaluation["s2u_tx_power_dbm"]
                ),
                "uav_tx_power_dbm": float(
                    resolved_evaluation["uav_tx_power_dbm"]
                ),
                "fdma_policy": "equal-across-active-S2G-S2U-U2U-U2G",
            },
            "evaluation": bool(evaluation),
            "reward_step_records_enabled": bool(
                reward_step_record_sink is not None
            ),
            "td3_delay_cost_state": td3_delay_cost_state.metadata(),
            "reward_step_record_schema_version": (
                REWARD_STEP_RECORD_SCHEMA_VERSION
            ),
            "checkpoint_required": checkpoint_required,
            "packet_outcome_streamed_episode_count": (
                packet_outcome_streamed_episode_count
            ),
            "routing_q_score_diagnostics_enabled": bool(
                routing_q_score_accumulator is not None
            ),
            "routing_q_score_diagnostic_contract_version": (
                ROUTING_Q_SCORE_DIAGNOSTIC_CONTRACT_VERSION
                if routing_q_score_accumulator is not None
                else None
            ),
            **{
                field: (
                    definition
                    if routing_q_score_accumulator is not None
                    else None
                )
                for field, definition in (
                    ROUTING_Q_SCORE_DIAGNOSTIC_DEFINITIONS.items()
                )
            },
            "evaluation_overrides": (
                resolved_evaluation if evaluation else None
            ),
            "formal_evaluation": bool(formal_evaluation),
            "packet_deadline_policy": packet_engine.packet_deadline_policy,
            "packet_delivery_accounting_schema_version": (
                "complete-gs-delivery-timely-late-useful-bits-v1"
            ),
            "packet_deadline_policy_definition": (
                "target delay classifies timely versus late delivery; packets "
                "continue unchanged until complete delivery, a non-time limit, "
                "or episode-end settlement"
            ),
            "primary_energy_efficiency_definition": (
                "(timely useful bits + late complete useful bits) / UAV movement energy"
            ),
            "primary_energy_efficiency_definition_id": COMPLETE_EE_DEFINITION,
            "timely_energy_efficiency_definition": (
                "timely useful bits / UAV movement energy"
            ),
            "packet_metric_definition": (
                {
                    "average_e2e_delay": (
                        "mean(GS arrival time - generation time) over packets "
                        "that reached GS, in seconds"
                    ),
                    "violation_probability": (
                        "canonical eligible deadline violations / "
                        "(generated FOV + every activated COM); missing when zero eligible"
                    ),
                    "sr_admission_drop": "excluded from numerator and denominator",
                    "late_delivery": (
                        "complete GS delivery after target delay; one delay violation"
                    ),
                    "useful_bits": (
                        "complete FOV size times capture coverage or complete COM size; "
                        "partial final-hop bits excluded"
                    ),
                    "terminal_outcomes_mutually_exclusive": True,
                }
                if evaluation
                else None
            ),
            "training_history": (
                {
                    "row_count": len(training_history_rows),
                    "last_episode": (
                        training_history_rows[-1]["episode"]
                        if training_history_rows
                        else 0
                    ),
                    "identity": history_identity,
                    "canonical_format": "jsonl",
                    "jsonl_file": TRAINING_HISTORY_JSONL,
                    "csv_file": TRAINING_HISTORY_CSV,
                    "commit_file": TRAINING_HISTORY_COMMIT,
                }
                if history_identity is not None
                else None
            ),
        },
        "training_history_rows": training_history_rows,
        "reward_log": reward_log,
        "delivered_log": delivered_log,
        "energy_log": energy_log,
        "lambda_used_log": lambda_used_log if method_spec.uses_dinkelbach else [],
        "lambda_after_episode_log": (
            lambda_after_episode_log if method_spec.uses_dinkelbach else []
        ),
    }


def parse_training_config(argv=None):
    parser = argparse.ArgumentParser(
        description="Corrected no-LLM centralized TD3 training"
    )
    parser.add_argument("--mode", required=True, choices=("smoke", "train"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-dir")
    parser.add_argument(
        "--checkpoint-root", default="checkpoints_centralized_td3"
    )
    args = parser.parse_args(argv)
    if args.mode == "smoke":
        if args.episodes is not None:
            parser.error("smoke mode fixes --episodes to 1; do not pass --episodes")
        if args.seed is not None:
            parser.error(
                f"smoke mode fixes --seed to {DEFAULT_TRAINING_SEED}; "
                "do not pass --seed"
            )
        if args.resume_dir is not None:
            parser.error("smoke mode does not support full resume")
        return smoke_training_config()
    if args.episodes is None:
        parser.error("formal train mode requires --episodes")
    if args.seed is None:
        parser.error("formal train mode requires --seed")
    return formal_training_config(
        args.episodes,
        random_seed=args.seed,
        resume_dir=args.resume_dir,
        checkpoint_root=args.checkpoint_root,
    )


def main(argv=None):
    return train(parse_training_config(argv))


if __name__ == "__main__":
    main()
