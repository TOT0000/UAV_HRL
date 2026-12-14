"""Central configuration and method registry for formal experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from types import MappingProxyType
from routing_modes import routing_mode_metadata

from movement_feature_schema import movement_state_dimension
from experiment_defaults import DEFAULT_SR_SPEED_MPS
from movement_ablation import movement_training_contract_metadata, resolve_movement_training_timing
from movement_control import movement_control_metadata

from visual_sensing import (
    SEARCH_DETECTION_OVERLAP_THRESHOLD,
    VISUAL_SENSING_CONTRACT_VERSION,
    visual_sensing_metadata,
)
from communication_contract import (
    COMMUNICATION_RANGE_BOUNDARY_RULE,
    MAX_3D_COMMUNICATION_DISTANCE_M,
    S2G_COMMUNICATION_RANGE_BOUNDARY_RULE,
    S2G_MAX_3D_COMMUNICATION_DISTANCE_M,
    validate_communication_range_aliases,
)
from Channel_model import (
    CHANNEL_ENVIRONMENT_CONTRACT_VERSION,
    CHANNEL_FAIRNESS_CONTRACT_VERSION,
    CHANNEL_MODEL_VERSION,
    CHANNEL_NORMALIZATION_VERSION,
    FADING_BLOCK_SECONDS,
    FADING_BLOCKS_PER_ROUTING_SLOT,
    LARGE_SCALE_STATE_SECONDS,
    RICIAN_K_DB,
    RICIAN_K_LINEAR,
    ROUTING_SLOT_SECONDS,
    channel_configuration_metadata,
    reference_s2u_max_capacity_mbps,
    reference_u2g_max_capacity_mbps,
    reference_u2u_max_capacity_mbps,
)


NUM_UAV = 16
ROUTING_ACTION_DIM = NUM_UAV + 1
ROUTING_ACTION_FEATURE_GROUPS = (
    "effective_action_mask",
    "link_delay",
    "link_capacity",
    "next_hop_backlog",
    "gs_progress_norm",
    "next_hop_assigned_fov",
)
ROUTING_NON_ACTION_FEATURE_DIM = NUM_UAV + 25
ROUTING_STATE_DIM = (
    ROUTING_NON_ACTION_FEATURE_DIM
    + len(ROUTING_ACTION_FEATURE_GROUPS) * ROUTING_ACTION_DIM
)
ROUTING_STATE_SCHEMA_VERSION = "16-uav-action-wise-gs-progress-v2"
ROUTING_ACTION_SELECTION_CONTRACT_VERSION = (
    "gs-progress-lock-constrained-reachability-sequential-mrv-v3"
)
MUTUAL_NEXT_HOP_GUARD_VERSION = "routing-mrv-no-mutual-v2"
MUTUAL_NEXT_HOP_GUARD_SPEC = {
    "scope": "training_and_evaluation",
    "ordering": "minimum_remaining_forwarding_candidates",
    "tie_break": "rotating_uav_order_from_slot_index",
    "constraint": "exclude_i_to_j_when_selected_action_j_equals_i",
    "forced_wait": "self_only_when_no_forwarding_candidate",
    "cycle_scope": "two_node_only",
}
MUTUAL_NEXT_HOP_GUARD_FINGERPRINT = hashlib.sha256(
    json.dumps(
        MUTUAL_NEXT_HOP_GUARD_SPEC,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()
ROUTING_REPLAY_MASK_CONTRACT_VERSION = (
    "actual-gs-reachable-selection-and-next-actual-selection-mask-v2"
)
ROI_COUNT_MIN = 2
ROI_COUNT_MAX = 8
RESERVED_SEARCH_UAV_IDS = (0, NUM_UAV - 1)
GROUND_STATION_POSITION_M = (0.0, 0.0, 0.0)
SR_INITIAL_RADIUS_M = 80.0
PERMANENT_GS_GATEWAY_UAV_ID = 0
GS_GATEWAY_SOFT_RADIUS_M = 360.0
GS_GATEWAY_SOFT_RADIUS_OPERATIONAL = False
GS_GATEWAY_HARD_RADIUS_M = MAX_3D_COMMUNICATION_DISTANCE_M
GS_GATEWAY_PROJECTION_MODE = "gs_3d_hard_only"
GS_GATEWAY_CONTRACT_VERSION = (
    "permanent-uav0-search-contributor-to-hover-3d-hard400-only-v4"
)
CANONICAL_UAV_INITIAL_XY_M = (
    (100.0, 100.0),
    (300.0, 100.0),
    (500.0, 100.0),
    (700.0, 100.0),
    (100.0, 300.0),
    (300.0, 300.0),
    (500.0, 300.0),
    (700.0, 300.0),
    (100.0, 500.0),
    (300.0, 500.0),
    (500.0, 500.0),
    (700.0, 500.0),
    (100.0, 700.0),
    (300.0, 700.0),
    (500.0, 700.0),
    (700.0, 700.0),
)
UAV_INITIAL_LAYOUT_VERSION = "original-fixed-4x4-grid-named-altitude-v3"
ENVIRONMENT_SIZE_UAV_DEPLOYMENT_STRATEGY = (
    "scaled_canonical_connectivity_preserving"
)
CANONICAL_ENVIRONMENT_SIZE_M = 1000
ENVIRONMENT_SIZE_UAV_XY_SCALE_CAP = 1.9
INITIAL_COMMUNICATION_TOPOLOGY_CONTRACT_VERSION = (
    "finite-3d-inclusive-unified-400m-connected-16-uav-grid-v3"
)
ENVIRONMENT_WIDTH_M = 1000.0
ENVIRONMENT_HEIGHT_M = 1000.0
ENVIRONMENT_SIZE_EVALUATION_VALUES_M = (750, 1000, 1250, 1500, 1750, 2000)
ENVIRONMENT_SIZE_REFERENCE_M = 750
GROUND_ALTITUDE_M = 0.0
UAV_MAX_ALTITUDE_M = 150.0
TASK_POTENTIAL_NORMALIZATION_EPSILON = 1e-12
TASK_POTENTIAL_CONTRACT_VERSION = (
    "post-action-vs-com-mean-constraint-penalties-v17-com-linear380-250-weight1"
)
TASK_POTENTIAL_BETA_SEARCH = 0.0
TASK_POTENTIAL_BETA_VS = 1.0
TASK_POTENTIAL_BETA_COM = 1.0
MOVEMENT_CONSTRAINT_WEIGHT_C9 = 1.0
MOVEMENT_CONSTRAINT_WEIGHT_C10 = 1.0
MOVEMENT_CONSTRAINT_WEIGHT_COM = 1.0
COM_PENALTY_REFERENCE_DISTANCE_M = 380.0
COM_PENALTY_DISTANCE_SCALE_M = 250.0
SEARCH_CONTROLLER = "deterministic_region_frontier_manager"
SEARCH_CONTROLLER_CONTRACT_VERSION = "region-frontier-hybrid-search-v1"
SEARCH_TARGET_ALTITUDE_M = 120.0
SEARCH_REGION_TARGET_SIZE_M = 100.0
SEARCH_REGION_COMPLETION_THRESHOLD = 0.99
GLOBAL_SEARCH_COMPLETION_THRESHOLD = 0.99
ROI_DISCOVERY_OVERLAP_THRESHOLD = 0.10
ROI_DISCOVERY_TEMPORAL_ACCUMULATION = False
PASSIVE_SEARCH_COVERAGE_ROLES = ("COM_ONLY", "HOVER")
FOV_ROLES_CONTRIBUTE_SEARCH_COVERAGE = False
SEARCH_CONTROLLED_BY_MOVEMENT_POLICY = False
SEARCH_FRONTIER_EPSILON = 1e-12
COM_CAPACITY_POTENTIAL_WEIGHT = 0.5
COM_DISTANCE_POTENTIAL_WEIGHT = 0.5
ASSIGNMENT_CONTRACT_VERSION = (
    "service-only-k-km-fov-indirect-com-direct-com-shared-normalization-v5"
)
TASK_REASSIGNMENT_TRIGGER_PERFORMANCE = "performance_degradation"
TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE = "sustained_com_outage"
TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY = "new_roi_only"
TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC = "new_roi_periodic"
TASK_REASSIGNMENT_TRIGGER_MODES = (
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
    TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
    TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
)
DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE = TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY
TASK_REASSIGNMENT_TRIGGER_CONTRACT_VERSION = (
    "initial-new-roi-and-optional-origin-anchored-periodic-v4"
)
TASK_REASSIGNMENT_PERFORMANCE_WINDOW_SECONDS = 10.0
TASK_REASSIGNMENT_EE_RETAINED_FRACTION = 0.90
TASK_REASSIGNMENT_VIOLATION_RATE_INCREASE = 0.02


def normalize_task_reassignment_trigger_mode(value):
    mode = str(value).strip().lower().replace("-", "_")
    aliases = {
        "new_roi": TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY,
        "roi_only": TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY,
        "new_roi_periodic": TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
        "roi_periodic": TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
        "performance": TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
        "system_performance": TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
        "outage": TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
        "continuous_outage": TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
    }
    mode = aliases.get(mode, mode)
    if mode not in TASK_REASSIGNMENT_TRIGGER_MODES:
        raise ValueError(
            "task reassignment trigger mode must be one of "
            f"{TASK_REASSIGNMENT_TRIGGER_MODES}, got {value!r}"
        )
    return mode


def normalize_task_reassignment_interval_seconds(value, *, mode):
    """Validate the origin-anchored periodic schedule configuration."""

    normalized_mode = normalize_task_reassignment_trigger_mode(mode)
    if value is None:
        if normalized_mode == TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC:
            raise ValueError(
                "new_roi_periodic requires task_reassignment_interval_seconds"
            )
        return None
    if isinstance(value, bool):
        raise ValueError(
            "task_reassignment_interval_seconds must be a positive integer number of seconds"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "task_reassignment_interval_seconds must be a positive integer number of seconds"
        ) from exc
    if (
        not math.isfinite(numeric)
        or numeric <= 0.0
        or not numeric.is_integer()
    ):
        raise ValueError(
            "task_reassignment_interval_seconds must be a positive integer number of seconds"
        )
    if normalized_mode != TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC:
        raise ValueError(
            "task_reassignment_interval_seconds is only valid with new_roi_periodic"
        )
    return int(numeric)
ASSIGNMENT_FLOW_BY_STRATEGY = MappingProxyType(
    {
        "k_km": (
            "FOV matching, then non-direct-SR COM matching, then direct-SR "
            "COM matching using one shared COM utility matrix"
        ),
        "km": "single matching over the combined FOV and COM task set",
        "random_one_to_one": (
            "seeded feasibility-only FOV round followed by COM round; "
            "assignment_rounds selects zero, FOV-only, or both"
        ),
    }
)
METHOD_CONTRACT_VERSION = "centralized-16-uav-deterministic-region-search-v11"
DEFAULT_TRAINING_SEED = 20260817
FORMAL_TRAINING_EPISODES = 1500
FORMAL_CHECKPOINT_EPISODE = FORMAL_TRAINING_EPISODES
SEARCH_COVERAGE_THRESHOLD = GLOBAL_SEARCH_COMPLETION_THRESHOLD
FOV_COM_PAIR_MAX_DISTANCE_M = None
TOTAL_COMMUNICATION_BANDWIDTH_HZ = 10e6
REFERENCE_COM_BANDWIDTH_HZ = TOTAL_COMMUNICATION_BANDWIDTH_HZ / (
    NUM_UAV + ROI_COUNT_MAX
)
COM_PACKET_RATE_PER_SECOND = 50.0
COM_PACKET_SIZE_BITS = 256.0
COM_OFFERED_RATE_BPS = COM_PACKET_RATE_PER_SECOND * COM_PACKET_SIZE_BITS
COMMUNICATION_RANGE_M = MAX_3D_COMMUNICATION_DISTANCE_M
A2G_COMMUNICATION_RANGE_M = COMMUNICATION_RANGE_M
A2A_COMMUNICATION_RANGE_M = COMMUNICATION_RANGE_M
S2U_COMMUNICATION_RANGE_M = COMMUNICATION_RANGE_M
S2G_COMMUNICATION_RANGE_M = S2G_MAX_3D_COMMUNICATION_DISTANCE_M
U2G_COMMUNICATION_RANGE_M = COMMUNICATION_RANGE_M
U2U_COMMUNICATION_RANGE_M = COMMUNICATION_RANGE_M
COMMUNICATION_RANGE_CONTRACT_VERSION = (
    "slot-start-3d-inclusive-s2g100-s2u-u2g-u2u400-v4"
)
COM_SESSION_LIFECYCLE_VERSION = (
    "mission-activated-fixed-interval-persistent-direct-keeps-com-v6"
)
validate_communication_range_aliases(
    A2G_COMMUNICATION_RANGE_M,
    A2A_COMMUNICATION_RANGE_M,
    S2U_COMMUNICATION_RANGE_M,
    U2G_COMMUNICATION_RANGE_M,
    U2U_COMMUNICATION_RANGE_M,
)
ASSIGNMENT_DUMMY_UTILITY = -1e-9
UTILITY_NORMALIZATION_MODE = "task-type-feasible-maximum-v4"
COM_UTILITY_CONTRACT_VERSION = (
    "fading-aware-service-capacity-hard400-truncation-maximum-v4"
)
TASK_COMPATIBILITY_POLICY = "fov_com_type_only_no_distance_limit"
FOV_ASSIGNMENT_UTILITY_VERSION = "oblique-quality-proximity-v3"
FOV_QUALITY_TRANSFORM = (
    "q(I)=0 for non-finite or I<=0; clip(I,0,1) otherwise"
)
FOV_COVERAGE_SOURCE = (
    "visual_sensing.vs_geometry circle-ROI/oblique-polygon "
    "intersection ratio [0,1]"
)
# VERIFICATION-ONLY (P7): routing dual target / step overrides (defaults = formal values).
SAFE_DDQN_QOS_TARGET_PROBABILITY = float(os.environ.get("UAV_VERIFY_ROUTE_TARGET", "0.05"))
SAFE_DDQN_INITIAL_LAMBDA_COST = 0.0
SAFE_DDQN_ETA_C = float(os.environ.get("UAV_VERIFY_ROUTE_ETA", "0.05"))
SAFE_DDQN_LAMBDA_UPDATE_SCOPE = "episode_end"
SAFE_DDQN_LAMBDA_UPDATE_MODE = "direct_episode_system_dvp"
SAFE_DDQN_EVALUATION_LAMBDA_MODE = "checkpoint_frozen"
TD3_DELAY_COST_CONTRACT_VERSION = (
    "system-deadline-window-count-replay-reconstruction-episode-dual-v1"
)
TD3_DELAY_COST_TARGET_PROBABILITY = 0.05
# One normalized cost unit represents ten first-time deadline violations.  At
# the canonical 50 packet/s COM load, the 5% target is 0.25 units/s, keeping
# the term on the same order as the existing per-second geometry penalties.
TD3_DELAY_COST_SCALE_PACKETS = 10.0
TD3_DELAY_COST_ETA = 0.05
TD3_DELAY_COST_INITIAL_MU = 0.0
TD3_DELAY_COST_EVALUATION_MODE = "checkpoint_frozen"
ROUTING_MASK_SCOPE = "every_slot"
MOVEMENT_INTERVAL_SECONDS = 1.0
MOVEMENT_WARMUP_TRANSITIONS = 10_000
MOVEMENT_REPLAY_CAPACITY = 50_000
TD3_TARGET_POLICY_NOISE = 0.10
TD3_TARGET_NOISE_CLIP = 0.25
# VERIFICATION-ONLY: UAV_VERIFY_EXPLORATION_DECAY_EPISODES shortens both linear exploration horizons
# (movement noise and routing epsilon); default 1000 = formal schedule.
_VERIFY_EXPLORATION_DECAY = int(os.environ.get("UAV_VERIFY_EXPLORATION_DECAY_EPISODES", "1000"))
EXPLORATION_SCHEDULE_VERSION = f"linear_v2_{_VERIFY_EXPLORATION_DECAY}ep"
EXPLORATION_SCHEDULE_TYPE = "linear"
MOVEMENT_EXPLORATION_DECAY_EPISODES = _VERIFY_EXPLORATION_DECAY
ROUTING_EPSILON_DECAY_EPISODES = _VERIFY_EXPLORATION_DECAY
ROUTING_EPSILON_START = 1.0
ROUTING_EPSILON_END = 0.05
ROUTING_WARMUP_TRANSITIONS = 1000
ROUTING_REPLAY_CAPACITY = 200_000
ROUTING_UPDATE_INTERVAL_SLOTS = 4
ROUTING_GRADIENT_STEPS_PER_UPDATE = 1
ROUTING_LEARNING_RATE = 1e-3
ROUTING_GAMMA = 0.99
ROUTING_TAU = 0.005
ROUTING_OPTIMIZER_UPDATE_SCOPE = "every_4_routing_slots"
FOV_EMA_LIFECYCLE_VERSION = "nadir-contributor-footprints-empty-fov-samples-v7"
SR_ROUTE_LIFECYCLE_VERSION = "assigned-and-arrived-derived-state-v2"
PACKET_QOS_CONTRACT_VERSION = (
    "e2e-event-time-com10ms-vs15ms-first-hop-attempt-airtime-v11"
)
FOV_PACKET_GENERATION_CONTRACT_VERSION = (
    "assigned-valid-sensing-fixed-interval-event-capture-v4"
)
TIMELY_USEFUL_GOODPUT_CONTRACT_VERSION = (
    "fov-capture-coverage-weighted-com-full-timely-bits-v1"
)
PACKET_ROUTING_CAUSALITY_CONTRACT_VERSION = (
    "all-uav-slot-action-next-slot-state-packet-use-cost-v6"
)
ROUTING_COST_ATTRIBUTION_CONTRACT_VERSION = (
    "multi-packet-per-decision-path-terminal-outcome-v5"
)
PACKET_SERVICE_CONTRACT_VERSION = (
    "event-time-s2g100-ground-rayleigh-dynamic-fdma-fixed-block-v6"
)
QOS_AGGREGATE_CONTRACT_VERSION = (
    "canonical-single-result-seed-ratio-of-sums-student-t-v3"
)
# This field is embedded in model/full checkpoints. Formal evaluation now has
# a separate runtime aggregation schema and must not invalidate trained models.
CHECKPOINT_EVALUATION_AGGREGATION_SCHEMA_VERSION = (
    "canonical-useful-goodput-service-only-v4"
)
ROUTING_REWARD_CONTRACT_VERSION = (
    "shared-complete-delivery-only-completed-hop-diagnostics-v12"
)
# VERIFICATION-ONLY (P7): UAV_VERIFY_ROUTING_REWARD_BITS_PER_UNIT=1e6 expresses routing reward in Mbit.
ROUTING_REWARD_BITS_PER_UNIT = float(os.environ.get("UAV_VERIFY_ROUTING_REWARD_BITS_PER_UNIT", "10000"))
ROUTING_PROGRESS_REWARD_BETA = 0.0
ROUTING_GS_PROGRESS_FORMULA = (
    "clip((d_3d(sender,GS)-d_3d(receiver,GS))/"
    "maximum_3d_communication_distance_m,-1,1)"
)
MOVEMENT_CHANNEL_TIMING_VERSION = (
    "boundary-prepared-held-command-four-slots-fifty-fading-blocks-v4"
)
PROPULSION_MODEL_ID = "canonical-3d-quadrotor-v1"
MOVEMENT_ACTION_PROJECTION_CONTRACT_VERSION = (
    "fieldwise-clamp-heading-wrap-service-owned-mask-external-search-uav0-hard400-v7"
)
PRE_POLICY_COMMAND_MOVEMENT_REPLAY_CONTRACT_VERSION = (
    "boundary-aligned-next-state-post-action-constraint-penalties-executed-action-hover-mask-capacity-50000-v10"
)
PRE_TD3_DELAY_COST_MOVEMENT_REPLAY_CONTRACT_VERSION = (
    "boundary-aligned-sr-aware-next-state-weighted-constraints-policy-command-v13"
)
MOVEMENT_REPLAY_CONTRACT_VERSION = (
    "boundary-aligned-policy-command-raw-deadline-counts-reconstructed-delay-cost-v14"
)
MOVEMENT_WARMUP_CONTRACT_VERSION = "global-joint-transition-boundary-10000-v1"
PROPULSION_PARAMETERS = MappingProxyType(
    {
        "n_r": 4,
        "rho": 1.293,
        "S_FP": 0.01,
        "g": 9.8,
        "m": 2.0,
        "delta": 0.012,
        "c_T": 0.302,
        "c_s": 0.0955,
        "c_f": 0.131,
        "A": 0.0314,
        "d_0": 0.834,
    }
)
PRODUCTION_EPISODE_HORIZON_SECONDS = 500.0
PRODUCTION_TASK_DEADLINE_SECONDS = {"FOV": 0.015, "COM": 0.010}
PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS = (
    PRODUCTION_EPISODE_HORIZON_SECONDS
    - max(PRODUCTION_TASK_DEADLINE_SECONDS.values())
)
if not math.isclose(
    PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS
    + max(PRODUCTION_TASK_DEADLINE_SECONDS.values()),
    PRODUCTION_EPISODE_HORIZON_SECONDS,
    rel_tol=0.0,
    abs_tol=1e-12,
):
    raise RuntimeError("production packet cutoff does not preserve a full deadline")

CURRENT_METHOD_ID = "td3_dinkelbach"


def validate_task_potential_weights():
    """Fail fast unless the authoritative immediate-penalty weights are valid."""

    expected = {
        "C9": (MOVEMENT_CONSTRAINT_WEIGHT_C9, 1.0),
        "C10": (MOVEMENT_CONSTRAINT_WEIGHT_C10, 1.0),
        "COM": (MOVEMENT_CONSTRAINT_WEIGHT_COM, 1.0),
    }
    invalid = {
        name: (actual, required)
        for name, (actual, required) in expected.items()
        if not math.isfinite(float(actual))
        or not math.isclose(float(actual), required, rel_tol=0.0, abs_tol=0.0)
    }
    if invalid:
        raise ValueError(
            "movement constraint penalty weights are incompatible: "
            f"{invalid}"
        )
    return {name: (float(actual),) for name, (actual, _required) in expected.items()}


def task_potential_contract_metadata(c10_penalty_enabled=False):
    """Return the shared reward/config/checkpoint auxiliary-reward contract."""

    validate_task_potential_weights()
    c10_penalty_enabled = bool(c10_penalty_enabled)
    metadata = {
        "contract_version": TASK_POTENTIAL_CONTRACT_VERSION,
        "constraint_penalty_weights": {
            "c9": MOVEMENT_CONSTRAINT_WEIGHT_C9,
            "c10": MOVEMENT_CONSTRAINT_WEIGHT_C10,
            "com_range": MOVEMENT_CONSTRAINT_WEIGHT_COM,
        },
        "reward_form": (
            "base_reward - P_C9 - P_C10 - P_COM"
            if c10_penalty_enabled
            else "base_reward - P_C9 - P_COM"
        ),
        "aggregation": "mean over currently assigned pairs of each task type",
        "normalization_by_episode_steps": False,
        "no_task_potential": "all three constraint-penalty reward weights are zero",
        "search": {
            "unchanged": True,
            "movement_reward_coefficient": TASK_POTENTIAL_BETA_SEARCH,
            "control_owner": SEARCH_CONTROLLER,
        },
        "c9": {
            "definition": "mean(1 - clip(b1*h/(d2D+epsilon),0,1))",
            "visual_sensing": visual_sensing_metadata(),
            "population": "currently assigned FOV pairs",
        },
        "c10": {
            "definition": "mean(1 - clip(min(d_L,d_R)/(roi_radius+epsilon),0,1))",
            "edge_distances": visual_sensing_metadata()["c10_edge_distances"],
            "b1": visual_sensing_metadata()["b1"],
            "b2": visual_sensing_metadata()["b2"],
            "population": "currently assigned C9-valid FOV pairs with finite geometry",
            "soft_constraint": True,
        },
        "com_range": {
            "definition": "mean(max(0,(distance_3d-380m)/250m))",
            "population": "all currently assigned COM UAV-SR pairs",
            "distance_dimensionality": "three_dimensional_3d",
            "s2u_range_m": S2U_COMMUNICATION_RANGE_M,
            "penalty_reference_distance_m": COM_PENALTY_REFERENCE_DISTANCE_M,
            "penalty_distance_scale_m": COM_PENALTY_DISTANCE_SCALE_M,
            "weight": MOVEMENT_CONSTRAINT_WEIGHT_COM,
            "normalization_epsilon": TASK_POTENTIAL_NORMALIZATION_EPSILON,
        },
        "evaluation_uses_training_path": True,
    }
    if not c10_penalty_enabled:
        metadata["c10"]["reward_penalty_enabled"] = False
    return metadata


validate_task_potential_weights()

_COMMON_METHOD = {
    "assignment": "k_km",
    "assignment_rounds": 3,
    "routing": "safe_ddqn",
    "task_observation": "full",
    "task_potential_enabled": True,
    "c10_penalty_enabled": False,
}

_METHOD_DEFINITIONS = {
    "td3_dinkelbach": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach",
    },
    "td3_dinkelbach_wo_c10_penalty": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "c10_penalty_enabled": False,
        "dinkelbach_update_interval_episodes": 50,
        "label": "TD3-Dinkelbach w/o C10 Penalty",
    },
    "td3_dinkelbach_interval_200": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "c10_penalty_enabled": False,
        "dinkelbach_update_interval_episodes": 200,
        "label": "TD3-Dinkelbach (200-Episode Lambda Update)",
    },
    "td3_dinkelbach_rnd_collect": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach + RND collection policy",
    },
    "td3_dinkelbach_llm": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "llm_enabled": True,
        "label": "TD3 + Dinkelbach + LLM state/reward",
    },
    "td3_dinkelbach_llm_search": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "llm_enabled": True,
        "label": "TD3 + Dinkelbach + episode-ranked LLM state/reward",
    },
    "td3_dinkelbach_llm_train_search": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "llm_enabled": True,
        "label": "TD3 + Dinkelbach + multi-candidate trained LLM state/reward",
    },
    "td3_dinkelbach_llm_potential": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach + LLM potential shaping",
    },
    "ddpg_dinkelbach": {
        **_COMMON_METHOD,
        "agent": "ddpg",
        "movement": "centralized_ddpg",
        "reward_mode": "dinkelbach",
        "label": "DDPG + Dinkelbach",
    },
    "td3_ratio": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "ratio",
        "label": "TD3 + Direct ratio",
    },
    "ddpg_ratio": {
        **_COMMON_METHOD,
        "agent": "ddpg",
        "movement": "centralized_ddpg",
        "reward_mode": "ratio",
        "label": "DDPG + Direct ratio",
    },
    "random_action": {
        **_COMMON_METHOD,
        "agent": "random",
        "movement": "random_action",
        "reward_mode": "ratio",
        "label": "Random selected",
    },
    "td3_dinkelbach_no_task_potential": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "task_potential_enabled": False,
        "label": "TD3 + Dinkelbach without task potential",
    },
    "ddpg_dinkelbach_no_task_potential": {
        **_COMMON_METHOD,
        "agent": "ddpg",
        "movement": "centralized_ddpg",
        "reward_mode": "dinkelbach",
        "task_potential_enabled": False,
        "label": "DDPG + Dinkelbach without task potential",
    },
    "td3_dinkelbach_wo_ta": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "task_observation": "masked",
        "label": "TD3 + Dinkelbach without task-assignment observations",
    },
    "td3_dinkelbach_dqn": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "routing": "dqn",
        "label": "TD3 + Dinkelbach + controlled DQN routing",
    },
    "td3_dinkelbach_ddqn": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "routing": "ddqn",
        "label": "K-KM + TD3 + DDQN",
    },
    "kkm_random_action_random_routing": {
        **_COMMON_METHOD,
        "agent": "random",
        "movement": "random_action",
        "reward_mode": "ratio",
        "routing": "random",
        "label": "K-KM + random movement + random routing",
    },
    "km_td3_dinkelbach": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "assignment": "km",
        "assignment_rounds": 1,
        "label": "KM + TD3 + Dinkelbach",
    },
    "random_assignment_td3_dinkelbach": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "assignment": "random_one_to_one",
        "assignment_rounds": 2,
        "label": "Random assignment + TD3 + Dinkelbach",
    },
    "km_ddpg_dinkelbach": {
        **_COMMON_METHOD,
        "agent": "ddpg",
        "movement": "centralized_ddpg",
        "reward_mode": "dinkelbach",
        "assignment": "km",
        "assignment_rounds": 1,
        "label": "KM + DDPG + Dinkelbach",
    },
    "ddpg_dinkelbach_wo_ta": {
        **_COMMON_METHOD,
        "agent": "ddpg",
        "movement": "centralized_ddpg",
        "reward_mode": "dinkelbach",
        "task_observation": "masked",
        "label": "DDPG + Dinkelbach without task-assignment observations",
    },
    "td3_dinkelbach_random_routing": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "routing": "random",
        "label": "TD3 + Dinkelbach + random routing",
    },
    "td3_dinkelbach_dqn_wo_ta": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "routing": "dqn",
        "task_observation": "masked",
        "label": "TD3 + Dinkelbach + controlled DQN without task-assignment observations",
    },
    "td3_dinkelbach_llm_explorer": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach + LLM-guided TD3/safe-DDQN exploration",
    },
    "td3_dinkelbach_llm_explorer_wo_c10_penalty": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "c10_penalty_enabled": False,
        "dinkelbach_update_interval_episodes": 50,
        "label": (
            "TD3-Dinkelbach w/o C10 Penalty + LLM-guided "
            "TD3/safe-DDQN exploration"
        ),
    },
    "td3_dinkelbach_llm_explorer_v3": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach + compact annealed LLM exploration v3",
    },
    "td3_dinkelbach_llm_explorer_td3_only": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach + LLM-guided TD3-only exploration",
    },
    "td3_dinkelbach_llm_explorer_state_rule": {
        **_COMMON_METHOD,
        "agent": "td3",
        "movement": "centralized_td3",
        "reward_mode": "dinkelbach",
        "label": "TD3 + Dinkelbach + state-dependent LLM TD3 exploration rule",
    },
}
_DEFAULT_DINKELBACH_UPDATE_INTERVAL_EPISODES = 50
METHOD_REGISTRY = MappingProxyType(_METHOD_DEFINITIONS)
_LEGACY_METHOD_IDS = frozenset(
    {
        "td3_dinkelbach",
        "ddpg_dinkelbach",
        "td3_ratio",
        "ddpg_ratio",
        "random_action",
        "td3_dinkelbach_no_task_potential",
        "ddpg_dinkelbach_no_task_potential",
    }
)


@dataclass(frozen=True)
class MethodSpec:
    """Validated registry entry used by the shared experiment flow."""

    method_key: str = CURRENT_METHOD_ID
    assignment: str = "k_km"
    movement: str = "centralized_td3"
    routing: str = "safe_ddqn"
    task_observation: str = "full"
    assignment_rounds: int = 3
    lambda_mode: str = "dinkelbach"
    llm_enabled: bool = False
    agent: str = "td3"
    reward_mode: str = "dinkelbach"
    task_potential_enabled: bool = True
    method_contract_version: str = METHOD_CONTRACT_VERSION
    label: str = "TD3 + Dinkelbach"

    def __post_init__(self):
        key = str(self.method_key).strip().lower()
        definition = METHOD_REGISTRY.get(key)
        if definition is None:
            raise ValueError(
                f"unsupported method {self.method_key!r}; choose one of "
                f"{', '.join(METHOD_REGISTRY)}"
            )
        expected = {
            "assignment": definition["assignment"],
            "movement": definition["movement"],
            "routing": definition["routing"],
            "task_observation": definition["task_observation"],
            "assignment_rounds": definition["assignment_rounds"],
            "lambda_mode": definition["reward_mode"],
            "llm_enabled": bool(definition.get("llm_enabled", False)),
            "agent": definition["agent"],
            "reward_mode": definition["reward_mode"],
            "task_potential_enabled": definition["task_potential_enabled"],
            "method_contract_version": METHOD_CONTRACT_VERSION,
            "label": definition["label"],
        }
        actual = {
            field: getattr(self, field)
            for field in expected
        }
        if actual != expected:
            raise ValueError(
                "unsupported comparison method specification; "
                f"requested={actual}, registry={expected}"
            )
        object.__setattr__(self, "method_key", key)

    @property
    def method_id(self) -> str:
        return self.method_key

    @property
    def uses_dinkelbach(self) -> bool:
        return self.reward_mode == "dinkelbach"

    @property
    def learns_movement(self) -> bool:
        return self.agent in {"td3", "ddpg"}

    @property
    def learns_routing(self) -> bool:
        return self.routing in {"safe_ddqn", "dqn", "ddqn"}

    @property
    def td3_delay_cost_default_enabled(self) -> bool:
        """Enable the new movement constraint only for Ours-family TD3 runs."""

        return self.method_id == CURRENT_METHOD_ID or self.method_id.startswith(
            "td3_dinkelbach_llm_explorer"
        )

    @property
    def c10_penalty_enabled(self) -> bool:
        """Whether the computed C10 auxiliary value enters the movement reward."""

        definition = METHOD_REGISTRY[self.method_id]
        return bool(definition.get("c10_penalty_enabled", False))

    @property
    def dinkelbach_update_interval_episodes(self) -> int:
        """Resolve the method-owned Dinkelbach cadence without changing legacy IDs."""

        return int(
            METHOD_REGISTRY[self.method_id].get(
                "dinkelbach_update_interval_episodes",
                _DEFAULT_DINKELBACH_UPDATE_INTERVAL_EPISODES,
            )
        )

    @property
    def dinkelbach_update_interval_overridden(self) -> bool:
        definition = METHOD_REGISTRY[self.method_id]
        return "dinkelbach_update_interval_episodes" in definition

    @property
    def potential_enabled(self) -> bool:
        """Keep the new behavior out of legacy MethodSpec fingerprints."""

        return self.method_id == "td3_dinkelbach_llm_potential"

    @property
    def llm_explorer_enabled(self) -> bool:
        """Enable the isolated exploration controller only for its own method."""

        return self.method_id in {
            "td3_dinkelbach_llm_explorer",
            "td3_dinkelbach_llm_explorer_wo_c10_penalty",
            "td3_dinkelbach_llm_explorer_v3",
            "td3_dinkelbach_llm_explorer_td3_only",
            "td3_dinkelbach_llm_explorer_state_rule",
        }

    @property
    def llm_explorer_first_gen_enabled(self) -> bool:
        """Methods using the original dual-guidance Explorer protocol."""

        return self.method_id in {
            "td3_dinkelbach_llm_explorer",
            "td3_dinkelbach_llm_explorer_wo_c10_penalty",
        }

    @property
    def default_llm_explorer_log_mode(self) -> str | None:
        if not self.llm_explorer_enabled:
            return None
        if self.method_id == "td3_dinkelbach_llm_explorer_wo_c10_penalty":
            return "compact"
        return "full"

    @property
    def llm_explorer_v3_enabled(self) -> bool:
        return self.method_id == "td3_dinkelbach_llm_explorer_v3"

    @property
    def llm_explorer_td3_only_enabled(self) -> bool:
        return self.method_id == "td3_dinkelbach_llm_explorer_td3_only"

    @property
    def llm_explorer_state_rule_enabled(self) -> bool:
        return self.method_id == "td3_dinkelbach_llm_explorer_state_rule"

    @property
    def llm_explorer_movement_only_enabled(self) -> bool:
        return self.llm_explorer_td3_only_enabled or self.llm_explorer_state_rule_enabled

    @property
    def llm_explorer_annealed_enabled(self) -> bool:
        """Methods that use the v3 episode schedule and w-scaled TD3 bias."""

        return self.llm_explorer_v3_enabled or self.llm_explorer_td3_only_enabled

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @property
    def compatible_fingerprints(self) -> tuple[str, ...]:
        """Accept the pre-strategy fingerprint only for the original methods."""

        fingerprints = [self.fingerprint]
        if self.method_id in _LEGACY_METHOD_IDS:
            legacy = {
                "method_id": self.method_id,
                "method_key": self.method_id,
                "assignment": "current_k_km",
                "movement": self.movement,
                "routing": "safe_ddqn",
                "lambda_mode": self.reward_mode,
                "llm_enabled": False,
                "agent": self.agent,
                "reward_mode": self.reward_mode,
                "task_potential_enabled": self.task_potential_enabled,
                "label": self.label,
            }
            encoded = json.dumps(
                legacy, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            fingerprints.append(hashlib.sha256(encoded).hexdigest())
        return tuple(fingerprints)

    def to_dict(self) -> dict:
        return {"method_id": self.method_id, **asdict(self)}

    @classmethod
    def parse(cls, value: str) -> "MethodSpec":
        normalized = str(value).strip().lower()
        if normalized == "current":
            normalized = CURRENT_METHOD_ID
        definition = METHOD_REGISTRY.get(normalized)
        if definition is None:
            raise ValueError(
                f"unsupported method {value!r}; choose one of "
                f"{', '.join(METHOD_REGISTRY)}"
            )
        return cls(
            method_key=normalized,
            assignment=definition["assignment"],
            movement=definition["movement"],
            routing=definition["routing"],
            task_observation=definition["task_observation"],
            assignment_rounds=definition["assignment_rounds"],
            lambda_mode=definition["reward_mode"],
            llm_enabled=bool(definition.get("llm_enabled", False)),
            agent=definition["agent"],
            reward_mode=definition["reward_mode"],
            task_potential_enabled=definition["task_potential_enabled"],
            method_contract_version=METHOD_CONTRACT_VERSION,
            label=definition["label"],
        )


FORMAL_EXPERIMENT_DEFAULTS = {
    "training_episodes_per_seed": FORMAL_TRAINING_EPISODES,
    "formal_checkpoint_episode": FORMAL_CHECKPOINT_EPISODE,
    "training_seed": DEFAULT_TRAINING_SEED,
    "training_seed_count": 1,
    "num_uav": NUM_UAV,
    "roi_count_min": ROI_COUNT_MIN,
    "roi_count_max": ROI_COUNT_MAX,
    "episode_seconds": int(PRODUCTION_EPISODE_HORIZON_SECONDS),
    "routing_slot_seconds": ROUTING_SLOT_SECONDS,
    "evaluation_episodes_per_trained_seed": 100,
    "checkpoint_interval_episodes": 50,
    "output_root": "results",
    "movement_hyperparameters": {
        # Derived from the authoritative feature/action schemas.  These values
        # are asserted against centralized_movement at experiment preflight.
        "state_dim": movement_state_dimension(NUM_UAV),
        "joint_action_dim": NUM_UAV * 3,
        "max_action": 1.0,
        "hidden_layers": [256, 256, 256, 256],
        "actor_learning_rate": 6e-5,
        "critic_learning_rate": 2e-4,
        "batch_size": 64,
        "replay_size": MOVEMENT_REPLAY_CAPACITY,
        "warmup_joint_transitions": MOVEMENT_WARMUP_TRANSITIONS,
        # VERIFICATION-ONLY override (default keeps the formal gamma=1.0).
        "gamma": float(os.environ.get("UAV_VERIFY_MOVEMENT_GAMMA", "1.0")),
        "tau": 0.005,
        "exploration_noise_start": 0.20,
        "exploration_noise_end": 0.05,
        "td3": {
            "policy_delay": 2,
            "target_policy_noise": TD3_TARGET_POLICY_NOISE,
            "target_noise_clip": TD3_TARGET_NOISE_CLIP,
            "twin_critics": True,
        },
        "ddpg": {
            "policy_delay": 1,
            "target_policy_noise": None,
            "target_noise_clip": None,
            "twin_critics": False,
        },
    },
}


def movement_agent_configuration(method_spec: MethodSpec, training_config=None) -> dict:
    """Return the algorithm settings that the selected controller really uses."""

    method_spec = MethodSpec.parse(method_spec.method_id)
    common = FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]
    algorithm = common.get(method_spec.agent, {})
    resolved_training = (
        dict(training_config)
        if isinstance(training_config, dict)
        else asdict(training_config)
        if training_config is not None
        else {}
    )
    batch_size = int(resolved_training.get("batch_size", common["batch_size"]))
    replay_capacity = int(
        resolved_training.get("replay_max_size", common["replay_size"])
    )
    warmup = int(
        resolved_training.get(
            "warmup_joint_transitions", common["warmup_joint_transitions"]
        )
    )
    learned = bool(method_spec.learns_movement)
    delay_cost_enabled = resolved_training.get("td3_delay_cost_enabled")
    if delay_cost_enabled is None:
        delay_cost_enabled = method_spec.td3_delay_cost_default_enabled
    training_contract = movement_training_contract_metadata(
        resolved_training, action_dim=NUM_UAV * 3
    )
    return {
        **training_contract,
        **movement_control_metadata(resolved_training),
        "movement_agent_kind": method_spec.agent,
        "movement_agent_gamma": common["gamma"],
        "tau": common["tau"] if method_spec.learns_movement else None,
        "actor_learning_rate": (
            common["actor_learning_rate"] if method_spec.learns_movement else None
        ),
        "critic_learning_rate": (
            common["critic_learning_rate"] if method_spec.learns_movement else None
        ),
        "hidden_layers": (
            list(common["hidden_layers"]) if method_spec.learns_movement else None
        ),
        "batch_size": batch_size if learned else None,
        "replay_capacity": replay_capacity if learned else None,
        "warmup_joint_transitions": warmup if learned else None,
        "warmup_counter_source": "global_joint_transition_count" if learned else None,
        "exploration_decay_origin": (
            "first_post_warmup_transition"
            if training_contract["movement_behavior_start_steps"] == warmup
            else "first_post_behavior_start_transition"
        ) if learned else None,
        "behavior_exploration_enabled": learned,
        "exploration_schedule_version": (
            EXPLORATION_SCHEDULE_VERSION if method_spec.learns_movement else None
        ),
        "exploration_noise_start": (
            common["exploration_noise_start"] if method_spec.learns_movement else None
        ),
        "exploration_noise_end": (
            common["exploration_noise_end"] if method_spec.learns_movement else None
        ),
        "policy_delay": algorithm.get("policy_delay"),
        "target_policy_noise": algorithm.get("target_policy_noise"),
        "target_noise_clip": algorithm.get("target_noise_clip"),
        "twin_critics": bool(algorithm.get("twin_critics", False)),
        "optimizer_update_scope": (
            (
                "every_movement_transition_after_warmup"
                if training_contract["movement_critic_start_steps"] == warmup
                and training_contract["movement_actor_start_steps"] == warmup
                else "independent_critic_actor_start_steps"
            ) if learned else None
        ),
        "action_projection_contract_version": (
            MOVEMENT_ACTION_PROJECTION_CONTRACT_VERSION
        ),
        "heading_projection": "periodic-wrap-to-[-1,1)",
        "replay_action_semantics": (
            "final-normalized-policy-command-after-exploration-bias-projection-and-mask"
            if learned
            else None
        ),
        "replay_contract_version": (
            MOVEMENT_REPLAY_CONTRACT_VERSION if learned else None
        ),
        "warmup_contract_version": (
            MOVEMENT_WARMUP_CONTRACT_VERSION if learned else None
        ),
        "capabilities": {
            "learned_off_policy": learned,
            "replay": learned,
            "warmup": learned,
            "target_policy_smoothing": method_spec.agent == "td3",
        },
        "td3_delay_cost": {
            "enabled": bool(delay_cost_enabled and method_spec.agent == "td3"),
            "contract_version": TD3_DELAY_COST_CONTRACT_VERSION,
            "system_dvp_target": TD3_DELAY_COST_TARGET_PROBABILITY,
            "cost_scale_packets": float(
                resolved_training.get(
                    "td3_delay_cost_scale_packets",
                    TD3_DELAY_COST_SCALE_PACKETS,
                )
            ),
            "eta_delay": float(
                resolved_training.get("td3_delay_cost_eta", TD3_DELAY_COST_ETA)
            ),
            "initial_mu_delay": float(
                resolved_training.get(
                    "td3_delay_cost_initial_mu",
                    TD3_DELAY_COST_INITIAL_MU,
                )
            ),
            "evaluation_mode": TD3_DELAY_COST_EVALUATION_MODE,
            "raw_cost": ("signed sum of global slot cumulative-DVP increments with terminal target" if resolved_training.get("delay_constraint_mode") == "episode_rate_global" else "first-time system deadline violations per movement interval"),
            "normalized_cost": ("fixed K_move * signed interval cost; legacy V/scale disabled" if resolved_training.get("delay_constraint_mode") == "episode_rate_global" else "deadline_violated_packets / cost_scale_packets"),
        },
    }


def exploration_schedule_configuration(config, method_spec: MethodSpec) -> dict:
    """Resolve fixed-episode exploration horizons from the shared time grid."""

    method_spec = MethodSpec.parse(method_spec.method_id)
    values = asdict(config) if not isinstance(config, dict) else dict(config)
    episode_seconds = float(values["episode_seconds"])
    routing_slot_seconds = float(values["routing_slot_seconds"])
    movement_decay_episodes = int(
        values.get(
            "movement_exploration_decay_episodes",
            MOVEMENT_EXPLORATION_DECAY_EPISODES,
        )
    )
    routing_decay_episodes = int(
        values.get(
            "routing_epsilon_decay_episodes", ROUTING_EPSILON_DECAY_EPISODES
        )
    )
    movement_steps_per_episode = int(
        round(episode_seconds / MOVEMENT_INTERVAL_SECONDS)
    )
    routing_slots_per_episode = int(round(episode_seconds / routing_slot_seconds))
    return {
        "exploration_schedule_version": EXPLORATION_SCHEDULE_VERSION,
        "exploration_schedule_type": EXPLORATION_SCHEDULE_TYPE,
        "movement_exploration_enabled": bool(method_spec.learns_movement),
        "routing_epsilon_enabled": bool(method_spec.learns_routing),
        "movement_exploration_decay_episodes": movement_decay_episodes,
        "routing_epsilon_decay_episodes": routing_decay_episodes,
        "movement_noise_start": (
            FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"][
                "exploration_noise_start"
            ]
            if method_spec.learns_movement
            else None
        ),
        "movement_noise_end": (
            FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"][
                "exploration_noise_end"
            ]
            if method_spec.learns_movement
            else None
        ),
        "routing_epsilon_start": (
            ROUTING_EPSILON_START if method_spec.learns_routing else None
        ),
        "routing_epsilon_end": (
            ROUTING_EPSILON_END if method_spec.learns_routing else None
        ),
        "resolved_movement_decay_steps": (
            movement_decay_episodes * movement_steps_per_episode
            if method_spec.learns_movement
            else None
        ),
        "resolved_routing_decay_slots": (
            routing_decay_episodes * routing_slots_per_episode
            if method_spec.learns_routing
            else None
        ),
        "movement_transitions_per_episode": movement_steps_per_episode,
        "routing_slots_per_episode": routing_slots_per_episode,
        "movement_interval_seconds": MOVEMENT_INTERVAL_SECONDS,
        "movement_warmup_transitions": resolve_movement_training_timing(values)[
            "movement_behavior_start_steps"
        ],
        "exploration_counter_scope": {
            "movement": "post_warmup_joint_movement_transitions",
            "routing": "global_routing_slots_after_replay_warmup",
        },
        "evaluation_exploration_mode": "disabled",
    }


def routing_agent_configuration(method_spec: MethodSpec, training_config=None) -> dict:
    """Return the resolved lifecycle and optimizer settings for routing."""

    method_spec = MethodSpec.parse(method_spec.method_id)
    resolved = (
        asdict(training_config)
        if training_config is not None and not isinstance(training_config, dict)
        else dict(training_config or {})
    )
    learned = method_spec.learns_routing
    return {
        **(routing_mode_metadata(resolved.get("routing_mode"))
           if resolved.get("routing_mode") == "range_progress" else {}),
        "routing_agent_kind": method_spec.routing,
        "routing_learner_enabled": bool(learned),
        "routing_optimizer_update_scope": (
            ROUTING_OPTIMIZER_UPDATE_SCOPE if learned else None
        ),
        "routing_update_interval_slots": (
            int(
                resolved.get(
                    "routing_update_interval_slots", ROUTING_UPDATE_INTERVAL_SLOTS
                )
            )
            if learned
            else None
        ),
        "routing_gradient_steps_per_update": (
            int(
                resolved.get(
                    "routing_gradient_steps_per_update",
                    ROUTING_GRADIENT_STEPS_PER_UPDATE,
                )
            )
            if learned
            else None
        ),
        "routing_warmup_transitions": (
            int(
                resolved.get(
                    "routing_warmup_transitions", ROUTING_WARMUP_TRANSITIONS
                )
            )
            if learned
            else None
        ),
        "routing_warmup_counter_source": (
            "routing_replay_size" if learned else None
        ),
        "batch_size": (
            int(resolved.get("batch_size", 64)) if learned else None
        ),
        "replay_capacity": (
            ROUTING_REPLAY_CAPACITY if learned else None
        ),
        "learning_rate": ROUTING_LEARNING_RATE if learned else None,
        "gamma": (1.0 if resolved.get("delay_constraint_mode") == "episode_rate_global" else ROUTING_GAMMA),
        "tau": ROUTING_TAU if learned else None,
        "target_update_scope": "after_each_optimizer_event" if learned else None,
        "routing_mask_scope": ROUTING_MASK_SCOPE,
        "mutual_next_hop_guard_default_enabled": (
            resolved.get("routing_mode", "gs_reachable") != "range_progress"
        ),
        "mutual_next_hop_guard_version": MUTUAL_NEXT_HOP_GUARD_VERSION,
        "mutual_next_hop_guard_fingerprint": (
            MUTUAL_NEXT_HOP_GUARD_FINGERPRINT
        ),
        "routing_replay_mask_contract_version": (
            routing_mode_metadata(resolved.get("routing_mode")).get(
                "routing_replay_mask_contract_version", ROUTING_REPLAY_MASK_CONTRACT_VERSION
            )
        ),
        "default_sr_speed_mps": DEFAULT_SR_SPEED_MPS,
    }


def resolve_method_training_config(config, method_spec: MethodSpec):
    """Apply only method-owned runtime overrides to a TrainingConfig value."""

    method_spec = MethodSpec.parse(method_spec.method_id)
    if isinstance(config, dict):
        resolved = dict(config)
        if resolved.get("td3_delay_cost_enabled") is None:
            resolved["td3_delay_cost_enabled"] = (
                method_spec.td3_delay_cost_default_enabled
            )
        if method_spec.dinkelbach_update_interval_overridden:
            resolved["dinkelbach_update_interval_episodes"] = (
                method_spec.dinkelbach_update_interval_episodes
            )
        validate_movement_control_configuration(resolved, method_spec)
        return resolved
    replacements = {}
    if getattr(config, "td3_delay_cost_enabled", None) is None:
        replacements["td3_delay_cost_enabled"] = (
            method_spec.td3_delay_cost_default_enabled
        )
    if method_spec.dinkelbach_update_interval_overridden:
        replacements["dinkelbach_update_interval_episodes"] = (
            method_spec.dinkelbach_update_interval_episodes
        )
    resolved = replace(config, **replacements) if replacements else config
    validate_movement_control_configuration(resolved, method_spec)
    return resolved


def validate_movement_control_configuration(config, method_spec: MethodSpec):
    """The new height variant is an explicit Legacy-A TD3 comparison only."""
    values = dict(config) if isinstance(config, dict) else asdict(config)
    control = movement_control_metadata(values)
    if control["movement_control_variant"] == "legacy":
        return control
    method = MethodSpec.parse(method_spec.method_id)
    if method.method_id != "td3_dinkelbach" or method.agent != "td3" or method.routing != "safe_ddqn":
        raise ValueError("height_feasible_antisat requires the Legacy A td3_dinkelbach + Safe-DDQN method")
    if values.get("movement_critic_action_encoding", "raw_heading") != "raw_heading":
        raise ValueError("height_feasible_antisat requires raw_heading (A); sin/cos B/D/E combinations are unsupported")
    if values.get("delay_constraint_mode", "legacy") != "legacy":
        raise ValueError("height_feasible_antisat cannot use episode_rate_global")
    if values.get("td3_delay_cost_enabled", True) is False:
        raise ValueError("height_feasible_antisat preserves A's enabled legacy movement delay cost")
    required = {"routing_mode": "gs_reachable", "routing_slot_seconds": .25,
                "task_reassignment_trigger_mode": "new_roi_periodic",
                "task_reassignment_interval_seconds": 20}
    mismatches = {key: (values.get(key), expected) for key, expected in required.items()
                  if values.get(key) != expected}
    if mismatches:
        raise ValueError(f"height_feasible_antisat requires the original A routing/time/assignment settings: {mismatches}")
    if values.get("mode") != "smoke":
        starts = resolve_movement_training_timing(values)
        if set(starts.values()) != {10000} or values.get("episode_seconds") != 500:
            raise ValueError("formal height_feasible_antisat requires A:500 seconds and critic/actor/behavior starts10000; engineering low thresholds require mode='smoke'")
    return control


def effective_training_config(config, method_spec: MethodSpec) -> dict:
    """Serialize formal config with method-specific movement settings resolved."""

    config = resolve_method_training_config(config, method_spec)
    values = asdict(config) if not isinstance(config, dict) else dict(config)
    if values.get("delay_constraint_mode", "legacy") == "legacy":
        values = {key:value for key,value in values.items()
                  if key != "delay_constraint_mode" and not key.startswith("episode_rate_")}
    else:
        from episode_rate_global import RateContextScales, context_metadata
        values["episode_rate_context"] = context_metadata(RateContextScales(
            values["episode_rate_count_scale"], values["episode_rate_coefficient_scale"], values["episode_rate_lambda_scale"]))
        values["routing_state_dim"] = ROUTING_STATE_DIM + 4
        values["movement_state_dim"] = 619 + 4
    movement = movement_agent_configuration(method_spec, config)
    values.update(movement_training_contract_metadata(values, action_dim=NUM_UAV * 3))
    values.update(movement_control_metadata(values))
    values["policy_delay"] = movement["policy_delay"]
    values["movement_agent_configuration"] = movement
    values["routing_agent_configuration"] = routing_agent_configuration(
        method_spec, config
    )
    values["exploration_schedule_configuration"] = (
        exploration_schedule_configuration(config, method_spec)
    )
    values.update(comparison_method_configuration(method_spec, config))
    if values.get("delay_constraint_mode") == "episode_rate_global":
        values.update(safe_ddqn_initial_lambda_cost=values["episode_rate_initial_lambda"],
                      safe_ddqn_eta_c=values["episode_rate_eta_route"],
                      routing_state_schema_version="routing-episode-rate-context-v2",
                      movement_state_schema_version="movement-episode-rate-context-v1")
    configured_coefficients = {
        "c9": MOVEMENT_CONSTRAINT_WEIGHT_C9,
        "c10": MOVEMENT_CONSTRAINT_WEIGHT_C10,
        "com_range": MOVEMENT_CONSTRAINT_WEIGHT_COM,
    }
    values["movement_constraint_penalty_weights"] = configured_coefficients
    values["effective_movement_constraint_penalty_weights"] = {
        name: (
            coefficient
            if method_spec.task_potential_enabled
            and (name != "c10" or method_spec.c10_penalty_enabled)
            else 0.0
        )
        for name, coefficient in configured_coefficients.items()
    }
    return values


def search_controller_contract_metadata():
    """Return the formal hybrid Search ownership and sensing contract."""

    return {
        "search_controller": SEARCH_CONTROLLER,
        "search_controller_contract_version": SEARCH_CONTROLLER_CONTRACT_VERSION,
        "search_target_altitude_m": SEARCH_TARGET_ALTITUDE_M,
        "search_region_target_size_m": SEARCH_REGION_TARGET_SIZE_M,
        "search_region_completion_threshold": SEARCH_REGION_COMPLETION_THRESHOLD,
        "global_search_completion_threshold": GLOBAL_SEARCH_COMPLETION_THRESHOLD,
        "roi_discovery_overlap_threshold": ROI_DISCOVERY_OVERLAP_THRESHOLD,
        "roi_discovery_temporal_accumulation": ROI_DISCOVERY_TEMPORAL_ACCUMULATION,
        "passive_search_coverage_roles": list(PASSIVE_SEARCH_COVERAGE_ROLES),
        "fov_roles_contribute_search_coverage": FOV_ROLES_CONTRIBUTE_SEARCH_COVERAGE,
        "search_controlled_by_movement_policy": SEARCH_CONTROLLED_BY_MOVEMENT_POLICY,
        "search_potential_coefficient": TASK_POTENTIAL_BETA_SEARCH,
        "training_environment_width_m": int(ENVIRONMENT_WIDTH_M),
        "training_environment_height_m": int(ENVIRONMENT_HEIGHT_M),
        "environment_size_observed_by_policy": False,
    }
def comparison_method_configuration(method_spec: MethodSpec, training_config=None) -> dict:
    """Resolve orthogonal comparison strategies and shared assignment constants."""

    method_spec = MethodSpec.parse(method_spec.method_id)
    configured_coefficients = {
        "c9": MOVEMENT_CONSTRAINT_WEIGHT_C9,
        "c10": MOVEMENT_CONSTRAINT_WEIGHT_C10,
        "com_range": MOVEMENT_CONSTRAINT_WEIGHT_COM,
    }
    configuration = {
        "assignment_strategy": method_spec.assignment,
        "assignment_rounds": int(method_spec.assignment_rounds),
        "movement_policy": method_spec.agent,
        "movement_objective": method_spec.reward_mode,
        "routing_policy": method_spec.routing,
        "task_observation_mode": method_spec.task_observation,
        "task_potential_enabled": bool(method_spec.task_potential_enabled),
        "task_potential_contract_version": TASK_POTENTIAL_CONTRACT_VERSION,
        "task_potential_configuration": task_potential_contract_metadata(
            method_spec.c10_penalty_enabled
        ),
        "movement_constraint_penalty_weights": configured_coefficients,
        "effective_movement_constraint_penalty_weights": {
            name: (
                coefficient
                if method_spec.task_potential_enabled
                and (name != "c10" or method_spec.c10_penalty_enabled)
                else 0.0
            )
            for name, coefficient in configured_coefficients.items()
        },
        "movement_replay_contract_version": MOVEMENT_REPLAY_CONTRACT_VERSION,
        **search_controller_contract_metadata(),
        "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
        "assignment_flow": ASSIGNMENT_FLOW_BY_STRATEGY[method_spec.assignment],
        "random_assignment_algorithm": (
            "seeded_randomized_greedy_typed_feasible_pairs"
        ),
        "random_assignment_uses_utility": False,
        "ground_station_position_m": list(GROUND_STATION_POSITION_M),
        "permanent_gs_gateway_uav_id": PERMANENT_GS_GATEWAY_UAV_ID,
        "permanent_gateway_search_contributor": True,
        "gs_gateway_soft_radius_m": GS_GATEWAY_SOFT_RADIUS_M,
        "gs_gateway_soft_radius_operational": GS_GATEWAY_SOFT_RADIUS_OPERATIONAL,
        "gs_gateway_hard_radius_m": GS_GATEWAY_HARD_RADIUS_M,
        "gs_gateway_projection_mode": GS_GATEWAY_PROJECTION_MODE,
        "gs_gateway_contract_version": GS_GATEWAY_CONTRACT_VERSION,
        "uav_initial_layout_version": UAV_INITIAL_LAYOUT_VERSION,
        "initial_communication_topology_contract_version": (
            INITIAL_COMMUNICATION_TOPOLOGY_CONTRACT_VERSION
        ),
        "fov_com_pair_max_distance_m": FOV_COM_PAIR_MAX_DISTANCE_M,
        "reserved_search_uav_ids": list(RESERVED_SEARCH_UAV_IDS),
        "search_coverage_threshold": SEARCH_COVERAGE_THRESHOLD,
        "search_detection_overlap_threshold": (
            SEARCH_DETECTION_OVERLAP_THRESHOLD
        ),
        "service_assignment_only": True,
        "utility_normalization_mode": UTILITY_NORMALIZATION_MODE,
        "com_utility_contract_version": COM_UTILITY_CONTRACT_VERSION,
        "reference_com_bandwidth_hz": REFERENCE_COM_BANDWIDTH_HZ,
        "reference_s2u_max_capacity_mbps": (
            reference_s2u_max_capacity_mbps(REFERENCE_COM_BANDWIDTH_HZ)
        ),
        "task_compatibility_policy": TASK_COMPATIBILITY_POLICY,
        "hover_assignment_candidate": False,
        "assignment_dummy_utility": ASSIGNMENT_DUMMY_UTILITY,
        "visual_sensing_contract_version": VISUAL_SENSING_CONTRACT_VERSION,
        "visual_sensing_configuration": visual_sensing_metadata(),
        "fov_assignment_utility_version": FOV_ASSIGNMENT_UTILITY_VERSION,
        "fov_quality_transform": FOV_QUALITY_TRANSFORM,
        "fov_coverage_source": FOV_COVERAGE_SOURCE,
        "safe_ddqn_qos_target_probability": (
            SAFE_DDQN_QOS_TARGET_PROBABILITY
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_initial_lambda_cost": (
            SAFE_DDQN_INITIAL_LAMBDA_COST
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_eta_c": (
            SAFE_DDQN_ETA_C if method_spec.routing == "safe_ddqn" else None
        ),
        "safe_ddqn_system_dvp_target": (
            SAFE_DDQN_QOS_TARGET_PROBABILITY
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_lambda_update_mode": (
            SAFE_DDQN_LAMBDA_UPDATE_MODE
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_reference_packet_count": None,
        "safe_ddqn_cost_discount_source": (
            "routing_gamma" if method_spec.routing == "safe_ddqn" else None
        ),
        "safe_ddqn_pre_routing_cost_transition": (
            "none_without_routing_decision"
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_lambda_update_scope": (
            SAFE_DDQN_LAMBDA_UPDATE_SCOPE
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "safe_ddqn_evaluation_lambda_mode": (
            SAFE_DDQN_EVALUATION_LAMBDA_MODE
            if method_spec.routing == "safe_ddqn"
            else None
        ),
        "routing_mask_scope": ROUTING_MASK_SCOPE,
        "mutual_next_hop_guard_default_enabled": True,
        "mutual_next_hop_guard_version": MUTUAL_NEXT_HOP_GUARD_VERSION,
        "mutual_next_hop_guard_fingerprint": (
            MUTUAL_NEXT_HOP_GUARD_FINGERPRINT
        ),
        "routing_replay_mask_contract_version": (
            ROUTING_REPLAY_MASK_CONTRACT_VERSION
        ),
        "default_sr_speed_mps": DEFAULT_SR_SPEED_MPS,
        "sr_initial_radius_m": SR_INITIAL_RADIUS_M,
        "sr_initial_layout": "gs-centered-quarter-arc-stable-sr-id-v2",
        "sr_direct_range_transition_reassigns_com": False,
        "sustained_com_outage_reassignment": {
            "continuous_seconds": 1.0,
            "requires_sr_outside_s2g_range": True,
            "requires_sr_com_distance_gt_m": S2U_COMMUNICATION_RANGE_M,
            "outage_observation_interval_seconds": ROUTING_SLOT_SECONDS,
            "outage_observation_points": [
                "after_each_uav_position_substep",
                "after_each_sr_position_boundary",
                "after_assignment_commit",
            ],
            "trial_interval_seconds": MOVEMENT_INTERVAL_SECONDS,
            "trial_rng_scope": "independent_named_assignment_trial_stream",
            "trial_scope": "complete_method_assignment",
            "commit_requires_complete_and_connected_candidate": True,
        },
        "fov_ema_lifecycle_version": FOV_EMA_LIFECYCLE_VERSION,
        "sr_route_lifecycle_version": SR_ROUTE_LIFECYCLE_VERSION,
        "packet_qos_contract_version": PACKET_QOS_CONTRACT_VERSION,
        "fov_packet_generation_contract_version": (
            FOV_PACKET_GENERATION_CONTRACT_VERSION
        ),
        "timely_useful_goodput_contract_version": (
            TIMELY_USEFUL_GOODPUT_CONTRACT_VERSION
        ),
        "timely_goodput_definition": "total timely useful bits",
        "late_useful_goodput_definition": (
            "total useful bits from packets completed at GS after target delay"
        ),
        "complete_useful_goodput_definition": (
            "total timely useful bits plus total late complete useful bits"
        ),
        "movement_goodput_definition": "total complete useful bits",
        "packet_deadline_policy": "continue_until_episode_end_v1",
        "fov_coverage_snapshot_timing": "packet generation/capture time",
        "fov_physical_packet_bits_coverage_weighted": False,
        "com_session_lifecycle_version": COM_SESSION_LIFECYCLE_VERSION,
        "communication_range_contract_version": (
            COMMUNICATION_RANGE_CONTRACT_VERSION
        ),
        "communication_range_boundary_rule": COMMUNICATION_RANGE_BOUNDARY_RULE,
        "maximum_3d_communication_distance_m": (
            MAX_3D_COMMUNICATION_DISTANCE_M
        ),
        "s2u_communication_range_m": S2U_COMMUNICATION_RANGE_M,
        "s2g_communication_range_m": S2G_COMMUNICATION_RANGE_M,
        "s2g_communication_range_boundary_rule": (
            S2G_COMMUNICATION_RANGE_BOUNDARY_RULE
        ),
        "u2g_communication_range_m": U2G_COMMUNICATION_RANGE_M,
        "u2u_communication_range_m": U2U_COMMUNICATION_RANGE_M,
        "a2g_communication_range_m": A2G_COMMUNICATION_RANGE_M,
        "a2a_communication_range_m": A2A_COMMUNICATION_RANGE_M,
        "packet_routing_causality_contract_version": (
            PACKET_ROUTING_CAUSALITY_CONTRACT_VERSION
        ),
        "routing_cost_attribution_contract_version": (
            ROUTING_COST_ATTRIBUTION_CONTRACT_VERSION
        ),
        "packet_service_contract_version": PACKET_SERVICE_CONTRACT_VERSION,
        "packet_generation_model": (
            "mission_assignment_fixed_interval_event_time"
        ),
        "sr_uplink_selection": (
            "s2g_if_inclusive_3d_distance_le_100m_else_assigned_s2u"
        ),
        "s2g_channel_model": (
            "ground-38.46-plus-40log10-distance-rayleigh-5ms-23dBm"
        ),
        "routing_decision_scope": "all_uavs_once_per_250ms_slot",
        "routing_action_hold": "fixed_for_entire_slot",
        "packet_forwarding_model": "full_packet_store_and_forward_same_slot_multihop",
        "bandwidth_allocation_model": "dynamic_equal_fdma_currently_serviceable_links",
        "deadline_completion_boundary": (
            "gs_arrival_lte_deadline_with_scale_aware_floating_point_"
            "tolerance_and_no_physical_grace_period"
        ),
        "qos_aggregate_contract_version": QOS_AGGREGATE_CONTRACT_VERSION,
        "evaluation_aggregation_schema_version": (
            CHECKPOINT_EVALUATION_AGGREGATION_SCHEMA_VERSION
        ),
        "routing_reward_contract_version": ROUTING_REWARD_CONTRACT_VERSION,
        "routing_reward_formula": (
            "per_sender_slot_reward = slot_total_all_useful_bits_"
            "delivered_to_gs / 10000"
        ),
        "routing_reward_bits_per_unit": ROUTING_REWARD_BITS_PER_UNIT,
        "routing_reward_progress_beta": ROUTING_PROGRESS_REWARD_BETA,
        "routing_reward_progress_distance_normalization_m": (
            MAX_3D_COMMUNICATION_DISTANCE_M
        ),
        "routing_reward_assignment": (
            "same shared timely-plus-late complete-delivery reward for every "
            "UAV; completed-hop and cross-slot progress retained only as "
            "diagnostics; deadline violations remain an independent cost"
        ),
        "routing_reward_position_timing": (
            "actual_3d_completion positions retained for hop diagnostics only"
        ),
        "routing_reward_cross_slot_timing": (
            "record completion once in its completion slot; no hop reward credit"
        ),
        "routing_episode_reward_aggregation": (
            "sum_shared_delivery_once_per_slot"
        ),
        "routing_state_gs_progress_formula": ROUTING_GS_PROGRESS_FORMULA,
        "routing_gs_progress_normalization_reference_m": (
            MAX_3D_COMMUNICATION_DISTANCE_M
        ),
        "routing_state_schema_version": ROUTING_STATE_SCHEMA_VERSION,
        "routing_state_dim": ROUTING_STATE_DIM + (4 if (training_config.get("delay_constraint_mode") if isinstance(training_config,dict) else getattr(training_config,"delay_constraint_mode",None)) == "episode_rate_global" else 0),
        "routing_action_dim": ROUTING_ACTION_DIM,
        "routing_action_order": "UAV_0_through_UAV_N_minus_1_then_GS",
        "routing_action_selection_contract_version": (
            ROUTING_ACTION_SELECTION_CONTRACT_VERSION
        ),
        "routing_action_selection_policy": (
            "physical links must strictly approach GS, survive HOL lock, and "
            "lead through the lock-constrained graph to GS; legal forwarding "
            "actions only when any exist, otherwise sender WAIT only"
        ),
        "routing_action_feature_groups": list(ROUTING_ACTION_FEATURE_GROUPS),
        "reference_u2u_max_capacity_mbps": (
            reference_u2u_max_capacity_mbps(TOTAL_COMMUNICATION_BANDWIDTH_HZ)
        ),
        "reference_u2g_max_capacity_mbps": (
            reference_u2g_max_capacity_mbps(TOTAL_COMMUNICATION_BANDWIDTH_HZ)
        ),
        "propulsion_model_id": PROPULSION_MODEL_ID,
        "propulsion_parameters": dict(PROPULSION_PARAMETERS),
        "movement_channel_timing_version": MOVEMENT_CHANNEL_TIMING_VERSION,
        "movement_replay_contract_version": MOVEMENT_REPLAY_CONTRACT_VERSION,
        "movement_substeps_per_interval": 4,
        "movement_substep_seconds": ROUTING_SLOT_SECONDS,
        "channel_model_version": CHANNEL_MODEL_VERSION,
        "channel_environment_contract_version": (
            CHANNEL_ENVIRONMENT_CONTRACT_VERSION
        ),
        "channel_fairness_contract_version": CHANNEL_FAIRNESS_CONTRACT_VERSION,
        "channel_normalization_version": CHANNEL_NORMALIZATION_VERSION,
        "channel_configuration": channel_configuration_metadata(),
        "large_scale_state_seconds": LARGE_SCALE_STATE_SECONDS,
        "fading_block_seconds": FADING_BLOCK_SECONDS,
        "fading_blocks_per_routing_slot": FADING_BLOCKS_PER_ROUTING_SLOT,
        "rician_k_linear": RICIAN_K_LINEAR,
        "rician_k_db": RICIAN_K_DB,
        "resolved_fov_deadline_seconds": PRODUCTION_TASK_DEADLINE_SECONDS["FOV"],
        "resolved_com_deadline_seconds": PRODUCTION_TASK_DEADLINE_SECONDS["COM"],
        "production_task_deadline_seconds": dict(
            PRODUCTION_TASK_DEADLINE_SECONDS
        ),
        "production_episode_horizon_seconds": (
            PRODUCTION_EPISODE_HORIZON_SECONDS
        ),
        "packet_injection_cutoff_seconds": (
            PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS
        ),
    }
    if not method_spec.c10_penalty_enabled:
        configuration["c10_penalty_enabled"] = False
    if method_spec.dinkelbach_update_interval_overridden:
        configuration["dinkelbach_update_interval_episodes"] = (
            method_spec.dinkelbach_update_interval_episodes
        )
    values = (
        training_config if isinstance(training_config, dict)
        else vars(training_config) if training_config is not None else {}
    )
    configuration.update(routing_mode_metadata(values.get("routing_mode")))
    return configuration
