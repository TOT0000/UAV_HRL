import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from DDQN import DDQN
from experiment_config import (
    METHOD_REGISTRY,
    MethodSpec,
    comparison_method_configuration,
    task_potential_contract_metadata,
)
from HRL_task_aware import (
    TrainingConfig,
    _interval_reward,
    _select_routing_actions,
    train,
)
from llm_explorer import (
    FIRST_GEN_ROUTING_PRIOR_WEIGHT,
    LLM_EXPLORER_CACHE_VERSION,
    LLM_EXPLORER_NO_C10_CACHE_VERSION,
    LLM_EXPLORER_NO_C10_METHOD_ID,
    LLM_EXPLORER_NO_C10_PROMPT_VERSION,
    LLM_EXPLORER_NUMERICAL_OUTPUT_PROTOCOL,
    LLM_EXPLORER_NUMERICAL_STAGE,
    LLM_EXPLORER_PROMPT_VERSION,
    LLM_EXPLORER_SUMMARY_VERSION,
    LLM_EXPLORER_VERSION,
    FirstGenLLMExplorerConfig,
    LLMExplorerConfig,
    LLMExplorerController,
    DeterministicMockExplorerClient,
    assemble_first_gen_feedback,
    build_observable_initial_state,
    compact_feedback_for_llm,
    compact_routing_record,
    environment_constants_and_definitions,
    environment_constants_and_definitions_first_gen,
    environment_constants_and_definitions_first_gen_no_c10,
    explorer_metadata,
    first_gen_resume_protocol_upgrade,
    first_gen_numerical_response_format,
    first_gen_movement_summary,
    first_gen_present_for_llm,
    first_gen_resolved_settings_and_dictionary,
    first_gen_routing_summary,
    llm_explorer_path_preflight,
    masked_routing_exploration_distribution,
    parse_guidance_response,
    prompt_token_budget,
    render_prompt,
    routing_weights_to_prior,
    stratified_routing_samples,
    validate_routing_weights,
)
from observation_strategy import routing_state_feature_names
from llm_explorer_td3_only import (
    LLMExplorerTD3OnlyConfig,
    LLMExplorerTD3OnlyController,
    environment_definitions_td3_only,
)
from llm_explorer_v3 import (
    LLMExplorerV3Config,
    LLMExplorerV3Controller,
    environment_definitions_v3,
)
from llm_state_rule_explorer import (
    LLMStateRuleConfig,
    LLMStateRuleController,
    environment_definitions_state_rule,
)
from run_experiment import (
    build_parser,
    main as run_experiment_main,
)
from scenario_manifest import generate_manifest
from td3 import TD3


def _guidance(td3_value=0.0, routing=None):
    if routing is None:
        routing = [[1.0] * 17 for _ in range(16)]
    return json.dumps(
        {
            "td3_bias": [[td3_value, -td3_value, 0.0] for _ in range(16)],
            "routing_weights": routing,
        }
    )


def _named_guidance(td3_value=0.0):
    routing = {
        f"UAV_{sender}": {
            **{
                f"UAV_{receiver}": 1.0
                for receiver in range(16)
                if receiver != sender
            },
            "GS": 1.0,
        }
        for sender in range(16)
    }
    return json.dumps(
        {
            "td3_bias": [[td3_value, -td3_value, 0.0] for _ in range(16)],
            "routing_weights": routing,
        }
    )


class SequenceClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if isinstance(response, dict):
            return response
        return {
            "content": response,
            "actual_model": kwargs["model"],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            "finish_reason": "stop",
        }


def _previous_feedback():
    return {
        "schema_version": LLM_EXPLORER_VERSION,
        "summary_version": LLM_EXPLORER_SUMMARY_VERSION,
        "episode_outcomes": {
            "energy_efficiency_bit_per_j": 1.0,
            "td3_original_cumulative_reward": 2.0,
            "safe_ddqn_original_cumulative_reward": 3.0,
        },
        "previous_complete_guidance": {
            "td3_bias": {
                "status": "unknown_no_applied_guidance",
                "reason": "warmup",
                "value": None,
            },
            "routing_prior": {
                "status": "unknown_no_applied_guidance",
                "reason": "warmup",
                "value": None,
            },
            "routing_weights": {
                "status": "unknown_no_applied_guidance",
                "reason": "warmup",
                "value": None,
            },
        },
        "previous_application_status": {
            "guidance_enabled": False,
            "td3_fallback": True,
            "routing_fallback": True,
        },
        "uav_core_summary": {"by_uav": {}},
        "routing_core_summary": {"by_sender": {}},
        "actual_slot_service_summary": {"slot_count": 0},
        "representative_cases": [],
        "applied_guidance": {
            "enabled": False,
            "td3_reason": "warmup",
            "routing_reason": "warmup",
        },
    }


def _full_size_feedback():
    movement = []
    for interval in range(60):
        movement.append(
            {
                "episode_index": 166,
                "interval_index": interval,
                "time_seconds": float(interval),
                "action_source": "actor_plus_llm_bias_plus_gaussian_exploration",
                "behavior_noise_std": 0.5 - interval * 1e-5,
                "known_roi_ids_at_sample_time": [1, 3],
                "uavs": [
                    {
                        "uav_id": uid,
                        "position_m": [uid * 10.12345, interval * 2.5, 100.0],
                        "remaining_energy_j": 10_000.0 - interval * 3.14159 - uid,
                        "task_types": ["FOV" if uid % 3 == 0 else "COM"],
                        "observable_targets": [
                            {
                                "kind": "roi" if uid % 3 == 0 else "sr",
                                "id": uid % 4,
                                "relative_position_m": [12.3456, -2.3456, -100.0],
                            }
                        ],
                        "movement_mask": uid % 4 != 0,
                        "actor_normalized_action": [0.1234567, -0.7654321, 0.0],
                        "pre_projection_normalized_action": [0.1734567, -0.8154321, 0.01],
                        "policy_projected_normalized_action": [0.1734567, -0.8154321, 0.01],
                        "td3_guidance_active": True,
                        "actor_pre_projection_llm_bias": [0.05, -0.05, 0.0],
                        "td3_controlled_applied_llm_bias": (
                            [0.05, -0.05, 0.0] if uid % 4 != 0 else None
                        ),
                        "applied_llm_bias": [0.05, -0.05, 0.0],
                        "executed_normalized_action": [0.1734567, -0.8154321, 0.01],
                        "movement_energy_j": 100.12345 + uid * 0.25,
                        "service_observation": {
                            "snapshot_available": True,
                            "uav_queue": {
                                "valid": True,
                                "empty": False,
                                "backlog_bits": 10_000.123 + uid * 100,
                                "hol_present": True,
                                "hol_remaining_deadline_s": 0.009876,
                            },
                            "fov": {
                                "pair_valid": uid % 3 == 0,
                                "capture_valid": uid % 3 == 0,
                                "coverage_ratio": 0.812345,
                                "image_quantity": 1.234567,
                                "c9_margin_m": 12.34567,
                                "c10_margin_m": -1.23456,
                            },
                            "com": {
                                "target_valid": uid % 3 != 0,
                                "sr_queue_valid": uid % 3 != 0,
                                "sr_queue_empty": False,
                                "sr_backlog_bits": 20_000.456 + uid * 100,
                                "sr_hol_remaining_deadline_s": 0.008765,
                                "s2u_link_valid": uid % 3 != 0,
                                "s2u_in_range": uid % 2 == 0,
                                "s2u_reference_capacity_mbps": 2.345678,
                            },
                        },
                    }
                    for uid in range(16)
                ],
            }
        )
    names = routing_state_feature_names()
    routing = []
    for index in range(240 * 16):
        sender = index % 16
        slot = index // 16
        state = np.zeros(len(names), dtype=float)
        state[names.index(f"uav_id_one_hot[{sender}]")] = 1.0
        state[names.index("energy")] = 0.8
        state[names.index("backlog")] = 0.2
        state[names.index("assigned_task_com")] = 1.0
        state[names.index("assigned_source_uav")] = 1.0
        state[names.index("position_x")] = 100.0 + sender
        state[names.index("position_y")] = 200.0 + slot
        state[names.index("position_z")] = 0.4
        state[names.index("distance_to_ground_station")] = 0.6
        state[names.index("eta_to_ground_station")] = 0.5
        state[names.index("dinkelbach_lambda")] = 0.3
        state[names.index("hol_assigned_task_com")] = 1.0
        state[names.index("hol_deadline_remaining")] = 0.75
        state[names.index("hol_packet_fraction_remaining")] = 0.9
        legal = [action in {sender, (sender + 1) % 16, 16} for action in range(17)]
        for action in range(17):
            state[names.index(f"effective_action_mask[{action}]")] = float(legal[action])
            state[names.index(f"link_delay[{action}]")] = action / 20.0
            state[names.index(f"link_capacity[{action}]")] = (17 - action) / 17.0
            state[names.index(f"next_hop_backlog[{action}]")] = action / 17.0
            state[names.index(f"gs_progress_norm[{action}]")] = (action - sender) / 16.0
            state[names.index(f"next_hop_assigned_fov[{action}]")] = float(action % 5 == 0)
        routing.append(
            {
                "decision_index": index,
                "time_seconds": slot * 0.25,
                "sender_uav_id": sender,
                "selected_action": 16 if index % 2 else sender,
                "compact_routing_state": state.tolist(),
                "legal_action_mask": [int(value) for value in legal],
                "current_expected_capacity_bps_by_legal_action": {
                    str(action): 1_000_000.0 + action * 1000
                    for action, is_legal in enumerate(legal)
                    if is_legal
                },
                "maximum_reference_normalizer_bps_by_legal_action": {
                    str(action): 9_000_000.0 + action * 1000
                    for action, is_legal in enumerate(legal)
                    if is_legal
                },
                "capacity_context_by_legal_action": {
                    str(action): {
                        "link_type": (
                            "WAIT" if action == sender else "U2G" if action == 16 else "U2U"
                        ),
                        "reference_bandwidth_hz": (
                            0.0 if action == sender else 10_000_000.0
                        ),
                        "distance_3d_m": 0.0 if action == sender else 100.0 + action,
                    }
                    for action, is_legal in enumerate(legal)
                    if is_legal
                },
                "sender_total_backlog_bits": 1_000_000.0 + index,
                "hol_packet_id": 10_000 + index,
                "hol_task_type": "COM",
                "hol_remaining_bits": 20_000.0,
                "hol_remaining_deadline_seconds": 1.25,
                "epsilon": 0.5,
                "decision_branch": "epsilon_exploration",
                "zero_legal_prior_mass_fallback": False,
            }
        )
    return assemble_first_gen_feedback(
        metrics={
            "energy_efficiency_bit_per_j": 1234.56789,
            "td3_original_cumulative_reward": 2.5,
            "safe_ddqn_original_cumulative_reward": 3.5,
        },
        movement_records=movement,
        routing_records=routing,
        slot_service_records=[
            {
                "time_seconds": slot * 0.25,
                "slot_seconds": 0.25,
                "actual_hol_wait_seconds_available": True,
                "actual_hol_wait_seconds_by_sender": {
                    str(sender): (0.01 if sender == slot % 16 else 0.0)
                    for sender in range(16)
                },
                "packet_decision_uses": [
                    {
                        "packet_id": 50_000 + slot,
                        "sender_uav_id": slot % 16,
                        "selected_action": (slot + 1) % 16,
                    }
                ],
                "transmitted_bits_by_link": {
                    f"U2U:{slot % 16}->{(slot + 1) % 16}": 128.5 + slot
                },
                "active_links": [
                    {
                        "link_type": "U2U",
                        "sender_id": slot % 16,
                        "receiver_id": (slot + 1) % 16,
                        "transmitted_bits": 128.5 + slot,
                        "active_seconds": 0.001234,
                        "capacity_bits_per_second": 2_345_678.9,
                    }
                ],
                "completed_hops": (
                    [
                        {
                            "link_type": "U2U",
                            "sender_id": slot % 16,
                            "receiver_id": (slot + 1) % 16,
                            "packet_id": 50_000 + slot,
                        }
                    ]
                    if slot % 2 == 0
                    else []
                ),
                "global_routing_reward": 0.0,
                "shared_reward_row_sum": 0.0,
            }
            for slot in range(240)
        ],
        applied_guidance={
            "enabled": True,
            "td3_bias": [
                [0.001 * (uid + 1), -0.0007 * (uid + 1), 0.0003 * uid]
                for uid in range(16)
            ],
            "routing_prior": [
                (
                    lambda weights: [value / sum(weights) for value in weights]
                )([float(1 + ((action + uid) % 17)) for action in range(17)])
                for uid in range(16)
            ],
            "td3_fallback": False,
            "routing_fallback": False,
            "reused": False,
        },
    )


def _begin(
    controller,
    transitions=10_000,
    episode_index=167,
    current_state=None,
    environment_constants=None,
):
    return controller.begin_episode(
        episode_index=episode_index,
        total_joint_transitions=transitions,
        sigma_episode_start=0.2,
        routing_epsilon=0.5,
        current_observable_initial_state=(
            {"known_rois": [], "uavs": []}
            if current_state is None
            else current_state
        ),
        environment_constants=(
            {"episode_seconds": 60}
            if environment_constants is None
            else environment_constants
        ),
    )


def test_registry_appends_explorer_without_using_legacy_llm_flag():
    assert "td3_dinkelbach_llm_explorer" in METHOD_REGISTRY
    assert tuple(METHOD_REGISTRY)[-5:] == (
        "td3_dinkelbach_llm_explorer",
        "td3_dinkelbach_llm_explorer_wo_c10_penalty",
        "td3_dinkelbach_llm_explorer_v3",
        "td3_dinkelbach_llm_explorer_td3_only",
        "td3_dinkelbach_llm_explorer_state_rule",
    )
    method = MethodSpec.parse("td3_dinkelbach_llm_explorer")
    baseline = MethodSpec.parse("td3_dinkelbach")
    assert method.llm_explorer_enabled
    assert not method.llm_enabled
    assert not baseline.llm_explorer_enabled
    assert method.agent == baseline.agent == "td3"
    assert method.routing == baseline.routing == "safe_ddqn"
    assert method.reward_mode == baseline.reward_mode == "dinkelbach"


def test_no_c10_first_gen_explorer_is_isolated_and_only_adds_dual_guidance():
    method = MethodSpec.parse(
        "td3_dinkelbach_llm_explorer_wo_c10_penalty"
    )
    no_c10 = MethodSpec.parse("td3_dinkelbach_wo_c10_penalty")
    original = MethodSpec.parse("td3_dinkelbach_llm_explorer")

    assert method.llm_explorer_first_gen_enabled
    assert method.llm_explorer_enabled and not method.llm_enabled
    assert not method.c10_penalty_enabled
    assert method.dinkelbach_update_interval_episodes == 50
    assert method.default_llm_explorer_log_mode == "compact"
    assert original.default_llm_explorer_log_mode == "full"
    assert method.fingerprint not in {
        no_c10.fingerprint,
        original.fingerprint,
    }

    method_config = comparison_method_configuration(method)
    baseline_config = comparison_method_configuration(no_c10)
    for key in (
        "assignment_strategy",
        "assignment_rounds",
        "movement_policy",
        "movement_objective",
        "routing_policy",
        "task_observation_mode",
        "task_potential_enabled",
        "c10_penalty_enabled",
        "dinkelbach_update_interval_episodes",
        "effective_movement_constraint_penalty_weights",
    ):
        assert method_config[key] == baseline_config[key]


def test_no_c10_reward_difference_and_diagnostics_remain_real():
    penalties = {
        "c9_penalty_mean": 0.2,
        "c10_penalty_mean": 0.35,
        "com_range_penalty_mean": 0.1,
    }
    with_c10 = _interval_reward(
        2.0, 4.0, 0.25, penalties, c10_penalty_enabled=True
    )
    without_c10 = _interval_reward(
        2.0, 4.0, 0.25, penalties, c10_penalty_enabled=False
    )
    assert without_c10 - with_c10 == pytest.approx(
        penalties["c10_penalty_mean"]
    )

    contract = task_potential_contract_metadata(False)
    assert contract["c10"]["reward_penalty_enabled"] is False
    assert "definition" in contract["c10"]
    assert "edge_distances" in contract["c10"]
    assert contract["c10"]["population"]


def test_first_gen_prompt_and_environment_use_complete_goodput_no_c10_contract():
    prompt_root = Path(__file__).resolve().parents[1] / "prompts"
    system = (prompt_root / "llm_explorer_system.txt").read_text(encoding="utf-8")
    analysis = (prompt_root / "llm_explorer_analysis.txt").read_text(encoding="utf-8")
    assert "timely useful bits + late complete useful bits" in system
    assert "P_C10 is disabled" in system
    assert "timely, late, and all complete useful GS bits" in analysis

    environment = environment_constants_and_definitions_first_gen(
        episode_seconds=60, routing_slot_seconds=0.25
    )
    reward = environment["movement_reward"]
    assert reward["formula"].startswith("complete_Mbit")
    assert "P_C10" not in reward["formula"]
    assert reward["c10_penalty_enabled"] is False
    assert environment["packet_deadline_policy"].startswith("target delay classifies")


def test_rendered_llm_runtime_policy_matches_effective_speed_guard_and_safe_qos():
    environment = environment_constants_and_definitions_first_gen(
        episode_seconds=60,
        routing_slot_seconds=0.25,
        sr_speed_mps=7.5,
        mutual_next_hop_guard=False,
    )
    assert environment["source_responder_effective_speed_mps"] == 7.5
    strategy = environment["routing_selection_strategy"]
    assert strategy["enabled"] is False
    assert strategy["strategy"]["ordering"] == "fixed_uav_id_order"
    safe_ddqn = environment["safe_ddqn"]
    assert safe_ddqn["score"] == "Q_reward - lambda_cost * Q_cost"
    assert safe_ddqn["qos_target_probability"] == 0.05
    assert safe_ddqn["lambda_cost_step_size"] == 0.05
    assert environment["communication_ranges_3d_m_inclusive"] == {
        "S2G": 100.0,
        "S2U": 400.0,
        "U2U": 400.0,
        "U2G": 400.0,
    }
    s2g = environment["s2g_ground_channel"]
    assert s2g["reference_loss_db_at_1m"] == pytest.approx(38.46)
    assert s2g["path_loss_exponent"] == pytest.approx(4.0)
    assert s2g["fading_block_seconds"] == pytest.approx(0.005)
    assert "Rayleigh" in s2g["small_scale_fading"]
    assert "continuously beyond the S2U range for one second" in environment[
        "sr_first_hop_policy"
    ]
    assert "validated full task-reassignment trial" in environment["sr_first_hop_policy"]
    prompt_root = Path(__file__).resolve().parents[1] / "prompts"
    template = (prompt_root / "llm_explorer_system.txt").read_text(
        encoding="utf-8"
    )
    rendered = template + render_prompt(
        "\n{{SETTINGS_AND_DATA_DEFINITIONS}}",
        {"SETTINGS_AND_DATA_DEFINITIONS": environment},
    )
    assert "target is 5%" in rendered
    assert "update coefficient is 0.05" in rendered
    assert '"source_responder_effective_speed_mps":7.5' in rendered
    assert '"mutual_next_hop_guard_enabled":false' in rendered
    assert '"communication_ranges_3d_m_inclusive":{"S2G":100.0' in rendered
    assert '"s2g_ground_channel":' in rendered
    assert '"fading_block_seconds":0.005' in rendered
    assert '"communication_range_3d_m_inclusive":400.0' not in rendered
    assert "target is 1%" not in rendered
    assert "inclusive 3D limit of 100 m" in rendered
    assert "S2U, U2U, and U2G use an inclusive 400 m limit" in rendered
    assert "Rayleigh power gain updated every 5 ms" in rendered
    assert "deterministic free-space-only" not in rendered

    for name in (
        "llm_explorer_system.txt",
        "llm_explorer_no_c10_system.txt",
        "llm_state_rule_system.txt",
        "llm_episode_search_common.txt",
        "llm_potential_search_common.txt",
        "llm_review_common.txt",
        "llm_training_search_common.txt",
    ):
        contents = (prompt_root / name).read_text(encoding="utf-8")
        assert "S2G has no fading" not in contents
        assert "S2G is deterministic without fading" not in contents
        assert "free-space-only" not in contents


def test_first_gen_method_ids_share_reward_semantics_but_keep_protocol_identity():
    kwargs = {"episode_seconds": 60, "routing_slot_seconds": 0.25}
    enabled = environment_constants_and_definitions_first_gen(**kwargs)
    disabled = environment_constants_and_definitions_first_gen_no_c10(**kwargs)

    assert "P_C10" not in enabled["movement_reward"]["formula"]
    assert "P_C10" not in disabled["movement_reward"]["formula"]
    assert enabled["movement_reward"]["constraint_weights"]["c10"] == 0.0
    assert disabled["movement_reward"]["constraint_weights"]["c10"] == 0.0
    c10 = disabled["movement_reward"]["penalty_contract"]["C10"]
    assert c10["reward_penalty_enabled"] is False
    assert c10["role"] == "diagnostic_only_not_subtracted_from_movement_reward"

    assert enabled["movement_reward"]["formula"] == disabled["movement_reward"]["formula"]
    assert "timely plus late complete useful bits" in enabled["routing_reward"]["formula"]

    controllers = {}
    prompts = {}
    for name, environment, method_id, prompt_version in (
        (
            "enabled",
            enabled,
            "td3_dinkelbach_llm_explorer",
            LLM_EXPLORER_PROMPT_VERSION,
        ),
        (
            "disabled",
            disabled,
            LLM_EXPLORER_NO_C10_METHOD_ID,
            LLM_EXPLORER_NO_C10_PROMPT_VERSION,
        ),
    ):
        client = SequenceClient(
            [
                "analysis",
                _named_guidance(0.01)
                if method_id == LLM_EXPLORER_NO_C10_METHOD_ID
                else _guidance(0.01),
            ]
        )
        controller = LLMExplorerController(
            run_directory=None,
            run_identity={"method_id": method_id},
            config=FirstGenLLMExplorerConfig(prompt_version=prompt_version),
            client=client,
        )
        controller.previous_episode_feedback = _previous_feedback()
        _begin(controller, environment_constants=environment)
        controllers[name] = controller
        prompts[name] = client.calls[0]
    assert enabled["movement_reward"]["formula"] in prompts["enabled"]["prompt"]
    assert disabled["movement_reward"]["formula"] in prompts["disabled"]["prompt"]
    assert "diagnostic_only_not_subtracted_from_movement_reward" in (
        prompts["disabled"]["prompt"]
    )

    previous = compact_feedback_for_llm(_previous_feedback())
    settings = controllers["enabled"]._exploration_settings(
        sigma_episode_start=0.1, routing_epsilon=0.2
    )
    state = {"known_rois": [], "uavs": []}
    original_parts = controllers["enabled"]._analysis_replacements(
        previous=previous,
        environment_constants=enabled,
        current_observable_initial_state=state,
        settings=settings,
    )
    no_c10_parts = controllers["disabled"]._analysis_replacements(
        previous=previous,
        environment_constants=disabled,
        current_observable_initial_state=state,
        settings=settings,
    )
    assert original_parts.keys() == no_c10_parts.keys()
    for key in original_parts:
        if key != "RESOLVED_SETTINGS_AND_DATA_DICTIONARY":
            assert original_parts[key] == no_c10_parts[key]

    original_templates = controllers["enabled"]._templates()
    no_c10_templates = controllers["disabled"]._templates()
    assert original_templates != no_c10_templates
    assert "r_move = B_complete,Mbit - lambda_EE*E_move,J - P_C9 - P_COM" in (
        no_c10_templates[0]
    )
    assert prompts["enabled"]["system_prompt"] != prompts["disabled"]["system_prompt"]
    assert "Late complete delivery earns routing reward" in prompts["enabled"]["system_prompt"]
    assert "Late complete delivery earns routing reward" in prompts["disabled"]["system_prompt"]
    assert LLM_EXPLORER_PROMPT_VERSION != LLM_EXPLORER_NO_C10_PROMPT_VERSION


def test_first_gen_protocol_metadata_checkpoint_and_cache_are_method_isolated():
    original_config = FirstGenLLMExplorerConfig()
    no_c10_config = FirstGenLLMExplorerConfig(
        prompt_version=LLM_EXPLORER_NO_C10_PROMPT_VERSION
    )
    original_metadata = explorer_metadata(original_config)
    no_c10_metadata = explorer_metadata(
        no_c10_config, LLM_EXPLORER_NO_C10_METHOD_ID
    )
    assert original_metadata["prompt_version"] == LLM_EXPLORER_PROMPT_VERSION
    assert original_metadata["cache_version"] == LLM_EXPLORER_CACHE_VERSION
    assert no_c10_metadata["prompt_version"] == LLM_EXPLORER_NO_C10_PROMPT_VERSION
    assert no_c10_metadata["cache_version"] == LLM_EXPLORER_NO_C10_CACHE_VERSION

    original = LLMExplorerController(
        run_directory=None,
        run_identity={"method_id": "td3_dinkelbach_llm_explorer"},
        config=original_config,
        evaluation=True,
    )
    no_c10 = LLMExplorerController(
        run_directory=None,
        run_identity={"method_id": LLM_EXPLORER_NO_C10_METHOD_ID},
        config=no_c10_config,
        evaluation=True,
    )
    original_identity = original._cache_identity(
        episode_index=1, stage="analysis", system_prompt="s", user_prompt="u"
    )
    no_c10_identity = no_c10._cache_identity(
        episode_index=1, stage="analysis", system_prompt="s", user_prompt="u"
    )
    assert original_identity != no_c10_identity
    assert original.state_dict()["prompt_contract"] != no_c10.state_dict()[
        "prompt_contract"
    ]
    with pytest.raises(ValueError, match="incompatible"):
        no_c10.load_state_dict(original.state_dict())


def test_explorer_log_mode_cli_defaults_and_explicit_override():
    parser = build_parser()
    new_args = parser.parse_args(
        ["td3_dinkelbach_llm_explorer_wo_c10_penalty", "--smoke"]
    )
    old_args = parser.parse_args(["td3_dinkelbach_llm_explorer", "--smoke"])
    explicit = parser.parse_args(
        [
            "td3_dinkelbach_llm_explorer_v3",
            "--smoke",
            "--llm-explorer-log-mode",
            "compact",
        ]
    )
    assert new_args.llm_explorer_log_mode is None
    assert new_args.method.default_llm_explorer_log_mode == "compact"
    assert old_args.method.default_llm_explorer_log_mode == "full"
    assert explicit.llm_explorer_log_mode == "compact"


class ArtifactSequenceClient(SequenceClient):
    """Test client that leaves the same redundant files as a streamed call."""

    def chat(self, **kwargs):
        attempt = Path(kwargs["attempt_directory"])
        attempt.mkdir(parents=True, exist_ok=True)
        for name in (
            "request.json",
            "stream_events.jsonl",
            "response_content.partial.txt",
            "reasoning.partial.txt",
        ):
            (attempt / name).write_text("x" * 4096, encoding="utf-8")
        return super().chat(**kwargs)


def test_compact_and_full_preserve_inputs_guidance_and_cache_but_reduce_storage(
    tmp_path,
):
    initial_feedback = _previous_feedback()
    responses = [RuntimeError("transient"), "analysis final", _guidance(0.02)]
    controllers = {}
    clients = {}
    for mode in ("full", "compact"):
        client = ArtifactSequenceClient(copy.deepcopy(responses))
        controller = LLMExplorerController(
            run_directory=tmp_path / mode,
            run_identity={"method_id": "storage-equivalence", "seed": 7},
            client=client,
            log_mode=mode,
        )
        controller.previous_episode_feedback = copy.deepcopy(initial_feedback)
        guidance = _begin(controller)
        controller.complete_episode(episode_index=167, metrics={"episode": 168})
        controllers[mode] = (controller, guidance)
        clients[mode] = client

    def semantic_calls(client):
        return [
            {key: value for key, value in call.items() if key != "attempt_directory"}
            for call in client.calls
        ]

    assert semantic_calls(clients["compact"]) == semantic_calls(clients["full"])
    assert controllers["compact"][0].previous_episode_feedback == (
        controllers["full"][0].previous_episode_feedback
    )
    assert controllers["compact"][0]._serializable_guidance(
        controllers["compact"][1]
    ) == controllers["full"][0]._serializable_guidance(
        controllers["full"][1]
    )

    compact_feedback = json.loads(
        (
            tmp_path
            / "compact"
            / "llm_explorer"
            / "episode_000168"
            / "feedback.json"
        ).read_text(encoding="utf-8")
    )
    full_feedback = json.loads(
        (
            tmp_path
            / "full"
            / "llm_explorer"
            / "episode_000168"
            / "feedback.json"
        ).read_text(encoding="utf-8")
    )
    assert "movement_decisions" not in compact_feedback
    assert "routing_decisions" not in compact_feedback
    assert "slot_service_records" not in compact_feedback
    assert "omitted_raw_record_counts" in compact_feedback
    assert "movement_decisions" in full_feedback

    compact_episode = (
        tmp_path / "compact" / "llm_explorer" / "episode_000168"
    )
    failed_attempt = compact_episode / "analysis" / "attempt_01"
    successful_attempt = compact_episode / "analysis" / "attempt_02"
    assert (failed_attempt / "stream_events.jsonl").is_file()
    assert not (successful_attempt / "stream_events.jsonl").exists()
    assert (successful_attempt / "response.txt").read_text(
        encoding="utf-8"
    ) == "analysis final"
    numerical_response = (
        compact_episode
        / LLM_EXPLORER_NUMERICAL_STAGE
        / "attempt_01"
        / "response.txt"
    )
    assert numerical_response.read_text(encoding="utf-8") == _guidance(0.02)
    assert (compact_episode / "analysis" / "completed.json").is_file()
    assert (compact_episode / "episode_result.json").is_file()

    def footprint(root):
        files = [path for path in root.rglob("*") if path.is_file()]
        return len(files), sum(path.stat().st_size for path in files)

    compact_footprint = footprint(tmp_path / "compact")
    full_footprint = footprint(tmp_path / "full")
    assert compact_footprint[0] < full_footprint[0]
    assert compact_footprint[1] < full_footprint[1]

    replay_client = ArtifactSequenceClient([])
    replay = LLMExplorerController(
        run_directory=tmp_path / "compact",
        run_identity={"method_id": "storage-equivalence", "seed": 7},
        client=replay_client,
        log_mode="compact",
    )
    replay.previous_episode_feedback = copy.deepcopy(initial_feedback)
    replayed = _begin(replay)
    assert replayed["reused"] is True
    assert replay_client.calls == []

    state = controllers["compact"][0].state_dict()
    assert state["log_mode"] == "compact"
    restored = LLMExplorerController(
        run_directory=None,
        run_identity={"method_id": "storage-equivalence", "seed": 7},
        evaluation=True,
        log_mode="full",
    )
    restored.load_state_dict(state)
    assert restored.previous_episode_feedback == state["previous_episode_feedback"]
    legacy = copy.deepcopy(state)
    legacy.pop("log_mode")
    restored.load_state_dict(legacy)


def test_compact_preserves_exact_raw_responses_and_merged_attempt_provenance(
    tmp_path,
):
    precise_td3 = "0.01234567890123456789"
    precise_routing = "1.00000000000000022204"
    # JSON has no repetition operator; construct it without a float round-trip.
    td3_rows = "[" + ",".join(
        [f"[{precise_td3},0,0]" for _ in range(16)]
    ) + "]"
    routing_rows = "[" + ",".join(
        ["[" + ",".join([precise_routing] * 17) + "]" for _ in range(16)]
    ) + "]"
    attempt_one = f'{{"td3_bias":{td3_rows},"routing_weights":[[1]]}}'
    attempt_two = f'{{"td3_bias":[[0]],"routing_weights":{routing_rows}}}'
    client = SequenceClient(["analysis exact", attempt_one, attempt_two])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"method_id": "raw-response-trace"},
        client=client,
        log_mode="compact",
    )
    controller.previous_episode_feedback = _previous_feedback()
    guidance = _begin(controller)
    controller.complete_episode(episode_index=167, metrics={"episode": 168})

    stage = (
        tmp_path
        / "llm_explorer"
        / "episode_000168"
        / LLM_EXPLORER_NUMERICAL_STAGE
    )
    assert (stage / "attempt_01" / "response.txt").read_text(
        encoding="utf-8"
    ) == attempt_one
    assert (stage / "attempt_02" / "response.txt").read_text(
        encoding="utf-8"
    ) == attempt_two
    completed = json.loads((stage / "completed.json").read_text(encoding="utf-8"))
    assert completed["td3_source_attempt"] == 1
    assert completed["routing_source_attempt"] == 2
    assert guidance["td3_guidance_attempt"] == 1
    assert guidance["routing_guidance_attempt"] == 2
    assert precise_td3 in attempt_one
    assert precise_routing in attempt_two
    assert completed["content"] not in {attempt_one, attempt_two}

    replay_client = SequenceClient([])
    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"method_id": "raw-response-trace"},
        client=replay_client,
        log_mode="compact",
    )
    replay.previous_episode_feedback = _previous_feedback()
    replayed = _begin(replay)
    assert replayed["reused"] is True
    assert replay_client.calls == []


@pytest.mark.parametrize(
    ("controller_type", "config"),
    (
        (LLMExplorerController, FirstGenLLMExplorerConfig()),
        (LLMExplorerV3Controller, LLMExplorerV3Config()),
        (LLMExplorerTD3OnlyController, LLMExplorerTD3OnlyConfig()),
        (LLMStateRuleController, LLMStateRuleConfig()),
    ),
)
def test_all_compact_explorer_variants_keep_success_response(
    tmp_path, controller_type, config
):
    controller = controller_type(
        run_directory=tmp_path / controller_type.__name__,
        run_identity={"variant": controller_type.__name__},
        config=config,
        evaluation=True,
        log_mode="compact",
    )
    episode = controller.root / "episode_000001"
    stage = episode / "analysis"
    attempt = stage / "attempt_01"
    attempt.mkdir(parents=True)
    raw = "raw final response 0.12345678901234567890"
    (attempt / "response.txt").write_text(raw, encoding="utf-8")
    (attempt / "response_content.partial.txt").write_text(raw, encoding="utf-8")
    (attempt / "stream_events.jsonl").write_text("chunk", encoding="utf-8")
    (stage / "completed.json").write_text(
        json.dumps({"attempt": 1}), encoding="utf-8"
    )
    controller._compact_success_artifacts(episode)
    assert (attempt / "response.txt").read_text(encoding="utf-8") == raw
    assert not (attempt / "response_content.partial.txt").exists()
    assert not (attempt / "stream_events.jsonl").exists()


def test_compact_does_not_prune_raw_response_when_completed_write_fails(
    tmp_path, monkeypatch
):
    import llm_explorer

    original_atomic_json = llm_explorer._atomic_json

    def fail_completed(path, value):
        if Path(path).name == "completed.json":
            raise OSError("simulated completed write failure")
        return original_atomic_json(path, value)

    monkeypatch.setattr(llm_explorer, "_atomic_json", fail_completed)
    client = ArtifactSequenceClient(["analysis raw", _guidance(0.03)])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"method_id": "write-failure"},
        client=client,
        log_mode="compact",
    )
    controller.previous_episode_feedback = _previous_feedback()
    _begin(controller)
    controller.complete_episode(episode_index=167, metrics={"episode": 168})
    episode = tmp_path / "llm_explorer" / "episode_000168"
    assert (episode / "analysis" / "attempt_01" / "response.txt").read_text(
        encoding="utf-8"
    ) == "analysis raw"
    assert (
        episode
        / LLM_EXPLORER_NUMERICAL_STAGE
        / "attempt_01"
        / "response.txt"
    ).read_text(encoding="utf-8") == _guidance(0.03)
    assert not (episode / "analysis" / "completed.json").exists()

    guarded_stage = episode / "guarded"
    guarded_attempt = guarded_stage / "attempt_01"
    guarded_attempt.mkdir(parents=True)
    (guarded_attempt / "response_content.partial.txt").write_text(
        "only available raw content", encoding="utf-8"
    )
    (guarded_stage / "completed.json").write_text(
        json.dumps({"attempt": 1}), encoding="utf-8"
    )
    controller._compact_success_artifacts(episode)
    assert (guarded_attempt / "response_content.partial.txt").read_text(
        encoding="utf-8"
    ) == "only available raw content"


def test_no_c10_explorer_compact_cli_output_and_full_checkpoint(request):
    output_root = Path(tempfile.gettempdir()) / f"u{os.getpid()}"
    output_root.mkdir(exist_ok=False)
    request.addfinalizer(lambda: shutil.rmtree(output_root, ignore_errors=True))
    method_id = "td3_dinkelbach_llm_explorer_wo_c10_penalty"
    assert run_experiment_main(
        [
            method_id,
            "--episodes",
            "1",
            "--episode-seconds",
            "1",
            "--checkpoint-interval",
            "1",
            "--roi-count",
            "2",
            "--seed",
            "20260817",
            "--output-root",
            str(output_root),
            "--llm-explorer-mock",
        ]
    ) == 0
    run_dir = next((output_root / method_id).iterdir())
    resolved = json.loads(
        (run_dir / "resolved_config.json").read_text(encoding="utf-8")
    )
    assert resolved["method"] == method_id
    assert resolved["c10_penalty_enabled"] is False
    assert resolved["training_config"]["c10_penalty_enabled"] is False
    assert resolved["llm_explorer"]["log_mode"] == "compact"
    assert resolved["llm_explorer"]["prompt_version"] == (
        LLM_EXPLORER_NO_C10_PROMPT_VERSION
    )
    assert resolved["llm_explorer"]["cache_version"] == (
        LLM_EXPLORER_NO_C10_CACHE_VERSION
    )
    preflight = json.loads(
        (run_dir / "llm_explorer_path_preflight.json").read_text(
            encoding="utf-8"
        )
    )
    assert preflight["longest"]["characters"] <= 240
    assert preflight["native_windows_verified"] is (os.name == "nt")
    assert Path(resolved["run_directory"]).parent == (
        output_root / method_id
    ).resolve()

    checkpoint = run_dir / "checkpoints" / "full" / "ep_0001"
    payload = torch.load(
        checkpoint / "training_state.pt", map_location="cpu", weights_only=False
    )
    explorer_state = payload["training_state"]["llm_explorer_state"]
    assert explorer_state["log_mode"] == "compact"
    assert explorer_state["run_identity"]["method_id"] == method_id
    assert explorer_state["config"]["prompt_version"] == (
        LLM_EXPLORER_NO_C10_PROMPT_VERSION
    )

    assert (run_dir / "checkpoints" / "models" / "ep_0001").is_dir()
    assert checkpoint.is_dir()
    assert payload["formal_config"]["model_checkpoint_every"] == 1
    assert payload["formal_config"]["full_resume_every"] == 1
    assert payload["formal_config"]["full_resume_keep_last"] == 2


def test_compact_and_full_short_training_are_algorithmically_identical(
    tmp_path, monkeypatch
):
    import HRL_task_aware

    original_begin = LLMExplorerController.begin_episode
    original_record_builder = HRL_task_aware.build_movement_decision_record
    active_mode = {"value": None}
    action_records = {"compact": [], "full": []}

    def begin_after_simulated_warmup(self, **kwargs):
        kwargs["total_joint_transitions"] = max(
            int(kwargs["total_joint_transitions"]), 10_000
        )
        return original_begin(self, **kwargs)

    def capture_record(*args, **kwargs):
        record = original_record_builder(*args, **kwargs)
        action_records[active_mode["value"]].append(copy.deepcopy(record))
        return record

    monkeypatch.setattr(
        LLMExplorerController, "begin_episode", begin_after_simulated_warmup
    )
    monkeypatch.setattr(
        HRL_task_aware, "build_movement_decision_record", capture_record
    )

    results = {}
    clients = {}
    for mode in ("compact", "full"):
        active_mode["value"] = mode
        client = SequenceClient(["analysis final", _named_guidance(0.02)])
        clients[mode] = client
        results[mode] = train(
            TrainingConfig(
                total_episodes=2,
                mode="smoke",
                episode_seconds=1,
                warmup_joint_transitions=0,
                routing_warmup_transitions=1,
                batch_size=1,
                enable_model_checkpoints=False,
                enable_full_resume=False,
                enable_plots=False,
                enable_csv=False,
                run_directory=str(tmp_path / mode),
                random_seed=20260817,
            ),
            scenario_manifest=generate_manifest(
                "train", 20260817, 2, num_gt=2
            ),
            method_spec=MethodSpec.parse(
                "td3_dinkelbach_llm_explorer_wo_c10_penalty"
            ),
            llm_explorer_client=client,
            llm_explorer_log_mode=mode,
        )

    assert action_records["compact"] == action_records["full"]
    assert results["compact"]["episode_metrics"] == results["full"][
        "episode_metrics"
    ]
    assert results["compact"]["training_history_rows"] == results["full"][
        "training_history_rows"
    ]
    for key in (
        "critic_updates",
        "actor_updates",
        "ddqn_action_selections",
        "ddqn_training_updates",
        "dinkelbach_update_count",
        "lambda",
        "lambda_cost",
    ):
        assert results["compact"][key] == results["full"][key]

    def semantic_requests(client):
        return [
            {
                key: value
                for key, value in call.items()
                if key not in {"attempt_directory", "seed"}
            }
            for call in client.calls
        ]

    assert semantic_requests(clients["compact"]) == semantic_requests(
        clients["full"]
    )
    compact_guidance = results["compact"]["llm_explorer"]["state"][
        "active_guidance"
    ]
    full_guidance = results["full"]["llm_explorer"]["state"][
        "active_guidance"
    ]
    assert compact_guidance == full_guidance


def test_prompt_renderer_does_not_reinterpret_inserted_braces():
    inserted = 'analysis containing {{literal_model_text}} and {"x": 1}'
    assert render_prompt("prefix {{VALUE}} suffix", {"VALUE": inserted}) == (
        f"prefix {inserted} suffix"
    )


def test_first_generation_three_decimal_presentation_is_detached_and_typed():
    array = np.array([1.23456, -0.000012345, 0.00049], dtype=np.float64)
    source = {
        "array": array,
        "count": 7,
        "flag": True,
        "unknown": None,
        "lambda_EE_Mbit_per_J_used": 0.000012345,
    }
    presented = first_gen_present_for_llm(source)

    assert presented["array"] == [1.235, 0.0, 0.0]
    assert presented["count"] == 7 and isinstance(presented["count"], int)
    assert presented["flag"] is True
    assert presented["unknown"] is None
    assert presented["lambda_EE_Mbit_per_J_used"] == 1.23e-05
    np.testing.assert_array_equal(
        array, np.array([1.23456, -0.000012345, 0.00049])
    )


def test_representative_case_durations_use_explicit_ms_fields_without_mutation():
    previous = _previous_feedback()
    previous["representative_cases"] = [
        {
            "kind": "short_service",
            "time_s": 12.34567,
            "active_seconds": 2.2838932352442498e-05,
            "vector": np.array([1.23456, 2.34567]),
        },
        {
            "kind": "longer_service",
            "time_s": 13.0,
            "active_seconds": 0.001298719,
        },
        {
            "kind": "nested_hol",
            "time_s": 14.0,
            "queue_and_sensing": {
                "uav_queue": {"hol_remaining_deadline_s": 2.2838932352442498e-05},
                "com": {"sr_hol_remaining_deadline_s": 0.001298719},
            },
        },
        {"kind": "true_zero", "time_s": 15.0, "active_seconds": 0.0},
        {"kind": "tiny_nonzero", "time_s": 16.0, "active_seconds": 1e-10},
        {"kind": "none", "time_s": 17.0, "active_seconds": None},
        {
            "kind": "unknown",
            "time_s": 18.0,
            "queue_and_sensing": {
                "com": {"sr_hol_remaining_deadline_s": "unknown"}
            },
        },
    ]
    source = copy.deepcopy(previous["representative_cases"])

    cases = compact_feedback_for_llm(previous)["representative_cases"]

    assert cases[0]["time_s"] == 12.346
    assert "time_ms" not in cases[0]
    assert cases[0]["active_service_ms"] == 0.023
    assert cases[1]["active_service_ms"] == 1.299
    nested = cases[2]["queue_and_sensing"]
    assert nested["uav_queue"]["hol_remaining_deadline_ms"] == 0.023
    assert nested["com"]["sr_hol_remaining_deadline_ms"] == 1.299
    assert cases[3]["active_service_ms"] == 0.0
    assert cases[4]["active_service_ms"] == 1e-7
    assert cases[5]["active_service_ms"] is None
    assert (
        cases[6]["queue_and_sensing"]["com"]["sr_hol_remaining_deadline_ms"]
        == "unknown"
    )
    assert all("active_seconds" not in case for case in cases)
    np.testing.assert_array_equal(
        previous["representative_cases"][0]["vector"], source[0]["vector"]
    )
    assert previous["representative_cases"][0]["active_seconds"] == source[0]["active_seconds"]


def test_first_gen_penalty_contract_and_capacity_normalizers_are_runtime_derived():
    from Channel_model import (
        reference_u2g_max_capacity_mbps,
        reference_u2u_max_capacity_mbps,
    )
    from experiment_config import TOTAL_COMMUNICATION_BANDWIDTH_HZ

    environment = environment_constants_and_definitions_first_gen(
        episode_seconds=60,
        routing_slot_seconds=0.25,
    )
    resolved = first_gen_resolved_settings_and_dictionary(environment)
    penalties = resolved["camera_and_penalties"]["penalty_contract"]

    assert penalties["C9"]["formula"] == (
        "P_C9 = w_C9 * mean_over_S_C9(1 - clip(b1*h/(d+epsilon),0,1))"
    )
    assert penalties["C10"]["formula"] == (
        "P_C10 = w_C10 * mean_over_S_C10(1 - clip(min(d_L,d_R)/(r+epsilon),0,1))"
    )
    assert penalties["COM"]["formula"] == (
        "P_COM = w_COM * mean_over_S_COM(max(0,(D_3D-380m)/250m))"
    )
    assert penalties["weights"] == {"w_C9": 1.0, "w_C10": 0.0, "w_COM": 1.0}
    assert penalties["normalization_epsilon"] == 1e-12
    assert penalties["C9"]["population"] == "currently assigned FOV pairs"
    assert "C9-valid" in penalties["C10"]["population"]
    assert penalties["COM"]["population"] == "all currently assigned COM UAV-SR pairs"
    assert "empty population contributes zero" in penalties["empty_population"]

    normalizers = resolved["data_dictionary"][
        "routing_state_normalization_constants"
    ]
    assert normalizers["semantics"] == (
        "Routing-state normalization constants; not current link capacities "
        "or realized service rates."
    )
    values = normalizers["configuration"]["by_link_type_bps"]
    assert values["U2U"] == pytest.approx(
        reference_u2u_max_capacity_mbps(TOTAL_COMMUNICATION_BANDWIDTH_HZ) * 1e6
    )
    assert values["U2G"] == pytest.approx(
        reference_u2g_max_capacity_mbps(TOTAL_COMMUNICATION_BANDWIDTH_HZ) * 1e6
    )


def test_rounded_history_is_reference_only_and_new_output_remains_strict():
    previous = _previous_feedback()
    source_prior = [[1.0 / 17.0] * 17 for _ in range(16)]
    source_bias = [[0.123456, -0.012345, 0.0001234] for _ in range(16)]
    previous["previous_complete_guidance"] = {
        "td3_bias": {
            "status": "known_applied_episode_guidance",
            "shape": [16, 3],
            "value": source_bias,
        },
        "routing_prior": {
            "status": "known_applied_episode_guidance",
            "shape": [16, 17],
            "value": source_prior,
        },
    }
    compact = compact_feedback_for_llm(previous)
    displayed_prior = compact["previous_complete_guidance"]["routing_prior"][
        "value"
    ]

    assert sum(displayed_prior[0]) == pytest.approx(1.003)
    assert source_prior[0][0] == pytest.approx(1.0 / 17.0)
    assert source_bias[0] == [0.123456, -0.012345, 0.0001234]
    td3, routing, errors = parse_guidance_response(_guidance(0.123456), 0.2)
    assert errors == {}
    assert td3 is not None and routing is not None
    assert routing[0].sum() == pytest.approx(17.0, abs=1e-12)


def test_other_explorer_environment_and_system_prompts_use_unified_contract():
    kwargs = {
        "episode_seconds": 60,
        "routing_slot_seconds": 0.25,
        "environment_width_m": 1000.0,
        "environment_height_m": 1000.0,
        "task_deadlines_seconds": {"FOV": 0.015, "COM": 0.01},
    }
    variants = (
        ("v3", environment_definitions_v3, LLMExplorerV3Controller),
        (
            "td3_only",
            environment_definitions_td3_only,
            LLMExplorerTD3OnlyController,
        ),
        (
            "state_rule",
            environment_definitions_state_rule,
            LLMStateRuleController,
        ),
    )
    for name, environment_builder, controller_type in variants:
        environment = environment_builder(**kwargs)
        controller = controller_type(
            run_directory=None,
            run_identity={"isolation": name},
            evaluation=True,
        )
        system_template = controller._templates()[0]
        rendered = controller._render_system_prompt(system_template, environment)
        assert "complete" in rendered.lower()
        assert "late complete" in rendered.lower()
        assert "deadline violation" in rendered.lower()
        assert "-P_C10" not in rendered and "- P_C10" not in rendered

    shared = environment_constants_and_definitions(**kwargs)
    first_gen = environment_constants_and_definitions_first_gen(**kwargs)
    assert "propulsion" not in shared
    assert "feedback_dictionary" not in shared
    assert "traffic_defaults_packets_per_second" not in shared
    assert "propulsion" in first_gen
    assert "feedback_dictionary" in first_gen
    assert "traffic_defaults_packets_per_second" in first_gen


def test_mask_then_normalize_uses_100_percent_prior_and_edge_cases():
    prior = np.zeros(17)
    prior[3] = 3.0
    prior[5] = 1.0
    mask = np.zeros(17, dtype=bool)
    mask[[3, 5]] = True
    distribution, zero_mass = masked_routing_exploration_distribution(
        prior, mask, prior_weight=FIRST_GEN_ROUTING_PRIOR_WEIGHT
    )
    assert not zero_mass
    np.testing.assert_allclose(distribution[[3, 5]], [0.75, 0.25])
    assert distribution.sum() == pytest.approx(1.0)
    assert np.all(distribution[~mask] == 0.0)

    distribution, zero_mass = masked_routing_exploration_distribution(
        np.eye(1, 17, 2).ravel(),
        mask,
        prior_weight=FIRST_GEN_ROUTING_PRIOR_WEIGHT,
    )
    assert zero_mass
    np.testing.assert_allclose(distribution[[3, 5]], [0.5, 0.5])

    single = np.zeros(17, dtype=bool)
    single[16] = True
    distribution, _ = masked_routing_exploration_distribution(
        prior, single, prior_weight=FIRST_GEN_ROUTING_PRIOR_WEIGHT
    )
    assert distribution[16] == pytest.approx(1.0)


def test_raw_weight_normalization_is_stable_scale_invariant_and_tracks_zero_rows():
    weights = np.ones((16, 17), dtype=np.float64)
    weights[0] = 0.0
    weights[1, :3] = [3.0, 1.0, 1.0]
    weights[1, 3:] = 0.0
    weights[2, :3] = [1.6e308, 8.0e307, 8.0e307]
    weights[2, 3:] = 0.0
    prior, zero_rows = routing_weights_to_prior(weights)
    assert zero_rows == [0]
    np.testing.assert_allclose(prior[0], np.full(17, 1.0 / 17.0))
    np.testing.assert_allclose(prior[1, :3], [0.6, 0.2, 0.2])
    np.testing.assert_allclose(prior[2, :3], [0.5, 0.25, 0.25])
    assert np.isfinite(prior).all()
    np.testing.assert_allclose(prior.sum(axis=1), 1.0)

    _, parsed_weights, errors = parse_guidance_response(
        _guidance(0.0, weights.tolist()), 0.2
    )
    assert errors == {}
    np.testing.assert_array_equal(parsed_weights[0], np.zeros(17))

    scaled, _ = routing_weights_to_prior(weights * 0.5)
    np.testing.assert_allclose(scaled, prior)


@pytest.mark.parametrize("bad", [-1.0, True, "1", None, float("inf")])
def test_raw_weight_validation_rejects_non_numeric_nonfinite_and_negative(bad):
    weights = [[1.0] * 17 for _ in range(16)]
    weights[4][6] = bad
    with pytest.raises((ValueError, TypeError), match="routing_weights"):
        validate_routing_weights(weights, detailed_errors=True)


def test_first_gen_output_budget_is_isolated_from_other_explorers():
    assert FirstGenLLMExplorerConfig().guidance_max_output_tokens == 8_000
    assert LLMExplorerConfig().guidance_max_output_tokens == 5_000
    assert LLMExplorerV3Config().guidance_max_output_tokens == 5_000
    assert LLMExplorerTD3OnlyConfig().guidance_max_output_tokens == 5_000
    assert LLMStateRuleConfig().guidance_max_output_tokens == 4_096


def test_safe_ddqn_uses_prior_only_in_epsilon_branch():
    agent = DDQN(state_dim=4, action_dim=17, master_seed=4)

    class CaptureRng:
        def __init__(self):
            self.probabilities = None

        def random(self):
            return 0.0

        def choice(self, values, p=None):
            self.probabilities = p
            return int(np.asarray(values)[np.argmax(p)])

        def normal(self, *args, **kwargs):
            return np.zeros(kwargs.get("size", args[-1] if args else 17))

    rng = CaptureRng()
    agent.exploration_rng = rng
    mask = np.zeros(17, dtype=bool)
    mask[[1, 4]] = True
    prior = np.zeros(17)
    prior[4] = 1.0
    action, detail = agent.select_action(
        np.zeros(4),
        0,
        mask=mask,
        epsilon=1.0,
        logits_noise_std=0.0,
        exploration_prior=prior,
        return_diagnostics=True,
    )
    assert action == 4
    np.testing.assert_allclose(rng.probabilities[[1, 4]], [0.1, 0.9])
    assert detail["decision_branch"] == "epsilon_exploration"

    rng.probabilities = None
    agent.select_action(
        np.zeros(4),
        0,
        mask=mask,
        epsilon=0.0,
        logits_noise_std=0.0,
        exploration_prior=prior,
    )
    assert rng.probabilities is None


def test_td3_bias_is_actual_offset_before_field_projection():
    model = TD3(state_dim=2, action_dim=3, max_action=1.0, master_seed=2)

    class ConstantActor(torch.nn.Module):
        def forward(self, state):
            return state.new_tensor([[0.9, 0.9, -0.9]])

    model.actor = ConstantActor()
    action, detail = model.select_action(
        np.zeros(2, dtype=np.float32),
        add_noise=False,
        noise_std=0.3,
        mean_bias=np.array([0.2, 0.3, -0.2]),
        return_diagnostics=True,
    )
    np.testing.assert_allclose(detail["pre_projection_action"], [1.1, 1.2, -1.1])
    np.testing.assert_allclose(action, [1.0, -0.8, -1.0], atol=1e-6)
    np.testing.assert_allclose(detail["mean_bias"], [0.2, 0.3, -0.2])


@pytest.mark.parametrize(
    "content,error_layer",
    [
        ("truncated {", "td3"),
        (_guidance(float("nan")), "td3"),
        (json.dumps({"td3_bias": [[0.0] * 3], "routing_weights": [[1] * 17] * 16}), "td3"),
        (_guidance(0.0, routing=[[-0.1] + [1.1] * 16] * 16), "routing"),
    ],
)
def test_guidance_json_validation_rejects_bad_values(content, error_layer):
    _, _, errors = parse_guidance_response(content, sigma_episode_start=0.2)
    assert error_layer in errors


def test_guidance_parser_accepts_only_json_or_complete_outer_json_fence():
    content = _guidance(0.1)
    for wrapped in (content, f"  ```json\n{content}\n```  ", f"```\n{content}\n```"):
        td3, routing, errors = parse_guidance_response(wrapped, 0.2)
        assert errors == {}
        assert td3 is not None and routing is not None

    for invalid in (
        f"Explanation before JSON.\n{content}",
        f"```json\n{content}",
        f"```javascript\n{content}\n```",
    ):
        td3, routing, errors = parse_guidance_response(invalid, 0.2)
        assert td3 is None and routing is None
        assert "invalid JSON" in errors["td3"]


def test_weight_rows_with_arbitrary_sums_are_accepted_and_normalized():
    prior = [[1.0] * 17 for _ in range(16)]
    prior[3] = [0.1] * 16 + [0.0]
    prior[7] = [0.2] * 10 + [0.0] * 7
    td3, routing, errors = parse_guidance_response(
        _guidance(0.1, prior), sigma_episode_start=0.2
    )
    assert td3 is not None
    assert routing is not None
    assert errors == {}
    normalized, zero_rows = routing_weights_to_prior(routing)
    assert zero_rows == []
    np.testing.assert_allclose(normalized.sum(axis=1), 1.0)


def test_matrix_shape_and_td3_bound_errors_identify_actual_uav_values():
    wrong_shape = json.dumps(
        {
            "td3_bias": [[0.0, 0.0, 0.0]] * 15,
            "routing_weights": [[1.0] * 17 for _ in range(16)],
        }
    )
    td3, routing, errors = parse_guidance_response(wrong_shape, 0.2)
    assert td3 is None and routing is not None
    assert "expected shape [16,3]" in errors["td3"]
    assert "actual shape=[15, 3]" in errors["td3"]

    out_of_bounds = json.loads(_guidance(0.0))
    out_of_bounds["td3_bias"][6][2] = 0.45
    td3, routing, errors = parse_guidance_response(
        json.dumps(out_of_bounds), 0.2
    )
    assert td3 is None and routing is not None
    assert "UAV 6 vertical" in errors["td3"]
    assert "value=0.45" in errors["td3"]
    assert "[-0.2,0.2]" in errors["td3"]


def test_arbitrary_decimal_weight_rows_and_prompt_example_validate():
    uniform = [[0.05882353] * 17 for _ in range(16)]
    _, routing, errors = parse_guidance_response(_guidance(0.0, uniform), 0.2)
    assert errors == {}
    assert routing is not None
    np.testing.assert_allclose(routing, uniform)

    prompt = (
        Path(__file__).parents[1]
        / "prompts"
        / "llm_explorer_numerical_system.txt"
    ).read_text(encoding="utf-8")
    example = prompt[prompt.index('{\n  "td3_bias"') :].strip()
    td3, routing, errors = parse_guidance_response(example, 0.2)
    assert errors == {}
    assert td3 is not None and routing is not None


def test_first_gen_strict_response_schema_has_exact_matrix_contract():
    response_format = first_gen_numerical_response_format()
    assert response_format["type"] == "json_schema"
    contract = response_format["json_schema"]
    assert contract["strict"] is True
    schema = contract["schema"]
    assert schema["required"] == ["td3_bias", "routing_weights"]
    assert schema["additionalProperties"] is False
    td3 = schema["properties"]["td3_bias"]
    routing = schema["properties"]["routing_weights"]
    assert (td3["minItems"], td3["maxItems"]) == (16, 16)
    assert (td3["items"]["minItems"], td3["items"]["maxItems"]) == (3, 3)
    assert (routing["minItems"], routing["maxItems"]) == (16, 16)
    assert (routing["items"]["minItems"], routing["items"]["maxItems"]) == (17, 17)
    assert td3["items"]["items"] == routing["items"]["items"] == {"type": "number"}


def test_warmup_has_no_calls_then_two_stage_guidance_at_transition_boundary(tmp_path):
    client = SequenceClient(["analysis", _guidance(0.1)])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "test"},
        client=client,
        rng_seed=7,
    )
    controller.previous_episode_feedback = _previous_feedback()
    warmup = _begin(controller, transitions=9_999, episode_index=10)
    assert not warmup["enabled"]
    assert warmup["td3_reason"] == "warmup"
    assert client.calls == []

    guidance = _begin(controller, transitions=10_000, episode_index=11)
    assert guidance["enabled"]
    assert not guidance["td3_fallback"]
    assert not guidance["routing_fallback"]
    assert len(client.calls) == 2
    assert all(call["model"] == "gpt-4o-mini" for call in client.calls)
    assert all("system_prompt" in call for call in client.calls)
    assert "[Complete first-stage analysis]" in client.calls[1]["prompt"]
    assert "analysis" in client.calls[1]["prompt"]
    assert "unknown_no_applied_guidance" in client.calls[1]["prompt"]
    assert "[16, 17]" not in client.calls[1]["prompt"]
    assert "response_format" not in client.calls[0]
    assert client.calls[1]["response_format"] == first_gen_numerical_response_format()
    assert "{{" not in client.calls[1]["system_prompt"]
    assert "{{" not in client.calls[1]["prompt"]
    episode_root = tmp_path / "llm_explorer" / "episode_000012"
    analysis_metadata = json.loads(
        (episode_root / "analysis" / "attempt_01" / "response_metadata.json").read_text()
    )
    numerical_metadata = json.loads(
        (
            episode_root
            / LLM_EXPLORER_NUMERICAL_STAGE
            / "attempt_01"
            / "response_metadata.json"
        ).read_text()
    )
    assert analysis_metadata["structured_output_sent"] is False
    assert analysis_metadata["response_format"] is None
    assert numerical_metadata["structured_output_sent"] is True
    assert numerical_metadata["response_format"] == first_gen_numerical_response_format()


def test_negative_weight_retry_feedback_retains_independently_valid_td3_layer(tmp_path):
    invalid = [[1.0] * 17 for _ in range(16)]
    invalid[5][4] = -0.1
    client = SequenceClient(
        [
            "analysis",
            _guidance(0.12, invalid),
            _guidance(9.0),
        ]
    )
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "row-sum-retry"},
        client=client,
    )
    controller.previous_episode_feedback = _previous_feedback()
    result = _begin(controller)
    assert not result["td3_fallback"] and not result["routing_fallback"]
    assert result["td3_guidance_attempt"] == 1
    assert result["routing_guidance_attempt"] == 2
    assert result["td3_bias"][0, 0] == pytest.approx(0.12)
    retry_prompt = client.calls[2]["prompt"]
    assert "row 5 (UAV 5)" in retry_prompt
    assert "column 4" in retry_prompt
    assert "provide both complete matrices" in retry_prompt


def test_partial_layer_retry_keeps_valid_first_layer_and_counts_retry(tmp_path):
    bad_routing = [[1.0] * 17 for _ in range(16)]
    bad_routing[0][0] = -1.0
    client = SequenceClient(
        [
            "analysis",
            _guidance(0.1, bad_routing),
            json.dumps(
                {
                    "td3_bias": [[9.0, 0.0, 0.0]] * 16,
                    "routing_weights": [[1.0] * 17 for _ in range(16)],
                }
            ),
        ]
    )
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "partial"},
        client=client,
    )
    controller.previous_episode_feedback = _previous_feedback()
    guidance = _begin(controller)
    assert not guidance["td3_fallback"]
    assert not guidance["routing_fallback"]
    assert guidance["td3_guidance_attempt"] == 1
    assert guidance["routing_guidance_attempt"] == 2
    assert controller.statistics["failed_attempts_total"] == 1
    assert controller.statistics["retry_success_total"] == 1
    assert controller.statistics["fallback_episodes_total"] == 0


def test_analysis_failure_skips_generation_and_falls_back(tmp_path):
    client = SequenceClient([TimeoutError("first"), TimeoutError("second")])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "timeout"},
        client=client,
    )
    controller.previous_episode_feedback = _previous_feedback()
    guidance = _begin(controller)
    assert guidance["td3_fallback"] and guidance["routing_fallback"]
    assert len(client.calls) == 2
    assert controller.statistics["failed_attempts_total"] == 2
    assert controller.statistics["fallback_episodes_total"] == 1
    events = (tmp_path / "llm_explorer" / "events.jsonl").read_text()
    assert "TimeoutError" in events

    replay_client = SequenceClient([])
    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "timeout"},
        client=replay_client,
    )
    replay.previous_episode_feedback = _previous_feedback()
    restored = _begin(replay)
    assert restored["reused"]
    assert restored["td3_fallback"] and restored["routing_fallback"]
    assert replay_client.calls == []
    assert replay.statistics["fallback_episodes_total"] == 1


def test_matching_saved_responses_replay_without_new_requests(tmp_path):
    first_client = SequenceClient(["analysis", _guidance(0.05)])
    first = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "cache"},
        client=first_client,
    )
    first.previous_episode_feedback = _previous_feedback()
    original = _begin(first)
    assert len(first_client.calls) == 2

    no_call_client = SequenceClient([])
    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "cache"},
        client=no_call_client,
    )
    replay.previous_episode_feedback = _previous_feedback()
    restored = _begin(replay)
    assert no_call_client.calls == []
    assert restored["reused"]
    np.testing.assert_allclose(restored["td3_bias"], original["td3_bias"])
    assert replay.statistics["requests_total"] == 2


def test_pre_v9_first_gen_checkpoint_state_migrates_without_reset(tmp_path):
    source = LLMExplorerController(
        run_directory=None,
        run_identity={"run": "pre-v9-resume"},
        client=SequenceClient([]),
        rng_seed=91,
    )
    source.previous_episode_feedback = _previous_feedback()
    source.active_guidance = {
        "enabled": True,
        "td3_bias": np.full((16, 3), 0.02, dtype=np.float32),
        "routing_prior": np.full((16, 17), 1.0 / 17.0, dtype=np.float64),
        "td3_fallback": False,
        "routing_fallback": False,
        "td3_reason": "llm_guidance",
        "routing_reason": "llm_guidance",
        "analysis_attempt": 1,
        "td3_guidance_attempt": 1,
        "routing_guidance_attempt": 1,
        "reused": False,
    }
    source._request_records["old-request"] = {
        "request_id": "old-request",
        "stage": "analysis",
        "success": True,
        "retry_success": False,
        "elapsed_seconds": 1.25,
        "failure_category": None,
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        "actual_model": "gpt-4o-mini",
    }
    source._fallback_records["3"] = {
        "episode": 3,
        "td3": False,
        "routing": True,
    }
    source.statistics["routing_zero_legal_prior_mass_total"] = 7
    state = source.state_dict()
    state.pop("prompt_contract")
    state["config"]["prompt_version"] = "uav-hrl-llm-explorer-prompts-v8"
    state["config"]["guidance_max_output_tokens"] = 5_000
    expected_rng = np.random.default_rng()
    expected_rng.bit_generator.state = copy.deepcopy(state["rng_state"])
    expected_next_random = expected_rng.random()

    restored = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "pre-v9-resume"},
        client=SequenceClient([]),
        rng_seed=0,
    )
    restored.load_state_dict(state)
    assert restored.previous_episode_feedback == source.previous_episode_feedback
    np.testing.assert_array_equal(
        restored.active_guidance["td3_bias"], source.active_guidance["td3_bias"]
    )
    np.testing.assert_allclose(
        restored.active_guidance["routing_prior"], source.active_guidance["routing_prior"]
    )
    assert restored.active_guidance["routing_weights"] is None
    assert (
        restored.active_guidance["routing_weights_status"]
        == "unavailable_pre_weight_protocol"
    )
    assert restored.statistics["requests_total"] == 1
    assert restored.statistics["fallback_episodes_total"] == 1
    assert restored.statistics["routing_zero_legal_prior_mass_total"] == 7
    assert restored.rng.random() == pytest.approx(expected_next_random)
    migrated = restored.state_dict()
    assert migrated["config"]["prompt_version"] == LLM_EXPLORER_PROMPT_VERSION
    assert migrated["resume_protocol_migrations"][-1]["source_prompt_version"].endswith("v8")
    assert migrated["resume_protocol_migrations"][-1]["target_numerical_output_protocol"] == LLM_EXPLORER_NUMERICAL_OUTPUT_PROTOCOL

    reloaded = LLMExplorerController(
        run_directory=None,
        run_identity={"run": "pre-v9-resume"},
        client=SequenceClient([]),
    )
    reloaded.load_state_dict(migrated)
    assert reloaded.state_dict()["resume_protocol_migrations"] == migrated["resume_protocol_migrations"]

    unsupported = copy.deepcopy(state)
    unsupported["config"]["prompt_version"] = "unknown-prompt-version"
    with pytest.raises(ValueError, match="checkpoint config is incompatible"):
        reloaded.load_state_dict(unsupported)


def test_old_first_generation_cache_identity_is_not_reused(tmp_path):
    first = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "old-cache"},
        client=SequenceClient(["old analysis", _guidance(0.05)]),
    )
    first.previous_episode_feedback = _previous_feedback()
    _begin(first)

    episode_root = tmp_path / "llm_explorer" / "episode_000168"
    current_numerical = episode_root / LLM_EXPLORER_NUMERICAL_STAGE
    legacy_numerical = episode_root / "numerical"
    current_numerical.rename(legacy_numerical)
    identity_files = [
        episode_root / "episode_result.json",
        episode_root / "analysis" / "completed.json",
        legacy_numerical / "completed.json",
    ]
    for path in identity_files:
        value = json.loads(path.read_text(encoding="utf-8"))
        value["identity"]["cache_version"] = (
            "episode-fixed-dual-guidance-cache-v2"
        )
        path.write_text(json.dumps(value), encoding="utf-8")

    client = SequenceClient(["new analysis", _guidance(0.04)])
    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "old-cache"},
        client=client,
    )
    replay.previous_episode_feedback = _previous_feedback()
    restored = _begin(replay)
    assert restored["reused"] is False
    assert len(client.calls) == 2
    assert legacy_numerical.is_dir()
    assert (episode_root / LLM_EXPLORER_NUMERICAL_STAGE / "completed.json").is_file()


def test_numerical_template_change_invalidates_episode_result_only_as_needed(
    tmp_path, monkeypatch
):
    first = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "numerical-template-cache"},
        client=SequenceClient(["cached analysis", _guidance(0.04)]),
    )
    first.previous_episode_feedback = _previous_feedback()
    _begin(first)

    replay_client = SequenceClient([_guidance(0.03)])
    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "numerical-template-cache"},
        client=replay_client,
    )
    replay.previous_episode_feedback = _previous_feedback()
    templates = replay._templates()
    revised_numerical_system = templates[2] + "\nNumerical cache identity revision."
    monkeypatch.setattr(
        replay,
        "_templates",
        lambda: (
            templates[0], templates[1], revised_numerical_system, templates[3]
        ),
    )

    result = _begin(replay)
    assert len(replay_client.calls) == 1
    assert replay_client.calls[0]["system_prompt"].endswith(
        "Numerical cache identity revision."
    )
    assert result["td3_bias"][0, 0] == pytest.approx(0.03)
    assert result["reused"] is False


def test_stratified_routing_sampling_does_not_invent_decisions():
    records = [
        {"sender_uav_id": 0, "time_seconds": float(index), "selected_action": 0}
        for index in range(150)
    ] + [
        {"sender_uav_id": 3, "time_seconds": float(index), "selected_action": 16}
        for index in range(3)
    ]
    sampled = stratified_routing_samples(records, maximum=100)
    assert len(sampled) == 100
    assert {item["sender_uav_id"] for item in sampled} == {0, 3}
    assert sum(item["sender_uav_id"] == 3 for item in sampled) == 3
    assert stratified_routing_samples([], maximum=100) == []


def test_hidden_unobserved_roi_changes_do_not_change_payload():
    hidden = SimpleNamespace(
        id=0, x=100.0, y=200.0, z=0.0, radius=30.0, is_found=False
    )
    known = SimpleNamespace(
        id=1, x=300.0, y=400.0, z=0.0, radius=40.0, is_found=True
    )
    uav = SimpleNamespace(x_u=1.0, y_u=2.0, z_u=100.0, energy=9000.0, battery=90.0)
    sr_hidden = SimpleNamespace(
        id=0, x=9.0, y=8.0, z=0.0, assigned_gt_id=0, arrived=False
    )
    sr_known = SimpleNamespace(
        id=1, x=7.0, y=6.0, z=0.0, assigned_gt_id=1, arrived=True
    )
    env = SimpleNamespace(
        gts=[hidden, known],
        SR_teams=[sr_hidden, sr_known],
        multi_tasks={0: []},
        uav_dict={0: uav},
        GS_pos=np.array([0.0, 0.0, 0.0]),
    )
    packet_engine = SimpleNamespace(backlog_bits={0: 0.0})
    before = build_observable_initial_state(env, packet_engine)
    hidden.x = 99999.0
    hidden.radius = 999.0
    sr_hidden.x = 88888.0
    after = build_observable_initial_state(env, packet_engine)
    assert before == after
    serialized = json.dumps(after)
    assert "99999" not in serialized
    assert "88888" not in serialized
    assert "num_GT" not in serialized


def test_evaluation_controller_never_constructs_or_calls_client(tmp_path):
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "evaluation"},
        evaluation=True,
        client=SequenceClient([AssertionError("must not call")]),
    )
    result = _begin(controller)
    assert not result["enabled"]
    assert result["td3_reason"] == "evaluation_disabled"
    assert controller.statistics["requests_total"] == 0


def test_real_size_compact_prompts_preserve_samples_and_fit_all_attempts(tmp_path):
    previous = _full_size_feedback()
    invalid_routing = [[1 / 17] * 17 for _ in range(16)]
    invalid_routing[0][0] = -0.1
    analysis = "\n".join(
        ["Movement and routing evidence remains observable and bounded."] * 300
    )
    client = SequenceClient(
        [analysis, _guidance(0.1, invalid_routing), _guidance(0.1)]
    )
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "full-size"},
        client=client,
    )
    controller.previous_episode_feedback = previous
    current_state = {
        "observation_time": "episode_start_before_first_action",
        "known_rois": [
            {"roi_id": 1, "position_m": [300.0, 400.0, 0.0], "radius_m": 40.0}
        ],
        "observable_sr_teams": [
            {"sr_id": 1, "position_m": [310.0, 390.0, 0.0], "assigned_roi_id": 1}
        ],
        "uavs": [
            {
                "uav_id": uid,
                "position_m": [uid * 25.0, 100.0, 100.0],
                "remaining_energy_j": 10_000.0,
                "battery_percent": 100.0,
                "tasks": [
                    {
                        "task_type": "COM" if uid % 2 else "FOV",
                        "target_obj_id": 1,
                        "target_status": "assigned_observable",
                    }
                ],
                "queue_backlog_bits": 0.0,
            }
            for uid in range(16)
        ],
        "ground_station": {"action_index": 16, "position_m": [0.0, 0.0, 0.0]},
    }
    result = _begin(
        controller,
        current_state=current_state,
        environment_constants=environment_constants_and_definitions_first_gen(
            episode_seconds=60,
            routing_slot_seconds=0.25,
        ),
    )
    assert not result["td3_fallback"] and not result["routing_fallback"]
    assert len(client.calls) == 3
    assert client.calls[0]["system_prompt"] != client.calls[1]["system_prompt"]
    assert "[Evidence and observability]" in client.calls[0]["system_prompt"]
    assert "[Output format]" in client.calls[1]["system_prompt"]
    assert "actual_hol_wait_duration_ms" in client.calls[0]["prompt"]
    assert '"b1":' in client.calls[0]["prompt"]
    assert '"b2":' in client.calls[0]["prompt"]
    assert "horizontal_10_mps" in client.calls[0]["prompt"]
    assert '"n_r":' not in client.calls[0]["prompt"]
    assert "P_C9 = w_C9 * mean_over_S_C9" in client.calls[0]["prompt"]
    assert "P_C10 = w_C10 * mean_over_S_C10" in client.calls[0]["prompt"]
    assert "P_COM = w_COM * mean_over_S_COM" in client.calls[0]["prompt"]
    assert "Routing-state normalization constants" in client.calls[0]["prompt"]
    assert "fixed_maximum_capacity_normalizer_bps" not in client.calls[0]["prompt"]
    assert "movement_and_service" not in client.calls[1]["prompt"].lower()
    assert "representative_cases" not in client.calls[1]["prompt"]
    assert "P_C9 = w_C9" not in client.calls[1]["prompt"]
    assert "Routing-state normalization constants" not in client.calls[1]["prompt"]

    compact = compact_feedback_for_llm(previous)
    assert len(compact["movement_and_service_tables"]["rows"]) == 16
    assert len(compact["routing_tables"]["rows"]) == 16
    movement_columns = compact["movement_and_service_tables"]["columns"]
    routing_columns = compact["routing_tables"]["columns"]
    movement_decision_index = movement_columns.index("recorded_decision_count")
    routing_decision_index = routing_columns.index("decision_count")
    epsilon_counts_index = routing_columns.index(
        "epsilon_exploration_action_counts_17"
    )
    greedy_counts_index = routing_columns.index("safe_q_greedy_action_counts_17")
    legal_counts_index = routing_columns.index("legal_action_opportunity_counts_17")
    representative_links_index = routing_columns.index(
        "representative_links_maximum_3"
    )
    assert all(
        row[movement_decision_index] == 60
        for row in compact["movement_and_service_tables"]["rows"]
    )
    assert sum(
        row[routing_decision_index]
        for row in compact["routing_tables"]["rows"]
    ) == 240 * 16
    assert all(
        len(row[epsilon_counts_index])
        == len(row[greedy_counts_index])
        == len(row[legal_counts_index])
        == 17
        for row in compact["routing_tables"]["rows"]
    )
    assert all(
        len(row[representative_links_index]) <= 3
        for row in compact["routing_tables"]["rows"]
    )
    assert "fixed_maximum_capacity_normalizer_bps" not in json.dumps(
        compact["routing_tables"]
    )
    link_layout = compact["routing_tables"]["representative_link_layout"]
    assert "current_geometry_expected_capacity_bps_summary" in link_layout
    assert "actual_allocated_service_capacity_bps_summary" in link_layout
    assert "actual_active_service_ms" in link_layout
    for row in compact["routing_tables"]["rows"]:
        for link_row in row[representative_links_index]:
            assert len(link_row) == len(link_layout)
    assert len(compact["representative_cases"]) == 8
    assert compact["previous_complete_guidance"]["td3_bias"]["shape"] == [16, 3]
    assert compact["previous_complete_guidance"]["routing_prior"]["shape"] == [16, 17]

    for call in client.calls:
        budget = prompt_token_budget(
            call["system_prompt"],
            call["prompt"],
            reserved_output_tokens=call["max_output_tokens"],
        )
        assert budget["fits"], budget
    budget_files = sorted(
        (tmp_path / "llm_explorer" / "episode_000168").glob(
            "*/attempt_*/token_budget.json"
        )
    )
    assert len(budget_files) == 3
    assert all(json.loads(path.read_text())["fits"] for path in budget_files)
    episode_root = tmp_path / "llm_explorer" / "episode_000168"
    assert (episode_root / "analysis" / "system_prompt.txt").read_text() == client.calls[0]["system_prompt"]
    assert (episode_root / "analysis" / "user_prompt.txt").read_text() == client.calls[0]["prompt"]
    assert (episode_root / LLM_EXPLORER_NUMERICAL_STAGE / "system_prompt.txt").read_text() == client.calls[1]["system_prompt"]
    assert (episode_root / LLM_EXPLORER_NUMERICAL_STAGE / "user_prompt.txt").read_text() == client.calls[1]["prompt"]
    assert (episode_root / LLM_EXPLORER_NUMERICAL_STAGE / "attempt_02" / "prompt.txt").read_text() == client.calls[2]["prompt"]


def test_local_context_overflow_never_calls_api_or_retries_same_prompt(tmp_path):
    client = SequenceClient([])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "overflow"},
        client=client,
    )
    previous = _previous_feedback()
    previous["representative_cases"] = [
        {"kind": "oversized_observable_case", "note": "超限0123456789" * 40_000}
    ]
    controller.previous_episode_feedback = previous
    result = _begin(controller)
    assert result["td3_fallback"] and result["routing_fallback"]
    assert client.calls == []
    assert controller.statistics["requests_total"] == 0
    assert controller.statistics["failure_counts"]["local_preflight"] == 1


def test_td3_episode_start_bound_survives_step_sigma_decay():
    model = TD3(state_dim=2, action_dim=3, max_action=1.0, master_seed=2)
    bias = np.array([0.5, -0.5, np.float32(0.5)], dtype=np.float32)
    model.select_action(
        np.zeros(2, dtype=np.float32),
        noise_std=0.49999,
        mean_bias=bias,
        mean_bias_bound=0.5,
    )
    with pytest.raises(ValueError, match="episode-start bound"):
        model.select_action(
            np.zeros(2, dtype=np.float32),
            noise_std=0.49,
            mean_bias=np.array([0.5002, 0.0, 0.0]),
            mean_bias_bound=0.5,
        )


def test_truncated_analysis_is_failed_with_usage_and_never_cached(tmp_path):
    truncated = {
        "content": "partial analysis",
        "actual_model": "gpt-4o-mini",
        "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
        "finish_reason": "length",
        "transport_completed": True,
        "done_received": True,
        "terminal_chunk_received": True,
    }
    client = SequenceClient([truncated, truncated])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "truncated"},
        client=client,
    )
    controller.previous_episode_feedback = _previous_feedback()
    result = _begin(controller)
    assert result["td3_fallback"] and result["routing_fallback"]
    assert controller.statistics["requests_total"] == 2
    assert controller.statistics["failed_attempts_total"] == 2
    assert controller.statistics["failure_counts"]["response_incomplete"] == 2
    assert controller.statistics["token_usage"]["total_tokens"] == 48
    assert not (
        tmp_path
        / "llm_explorer"
        / "episode_000168"
        / "analysis"
        / "completed.json"
    ).exists()


def test_response_artifact_failure_does_not_double_count_requests(tmp_path, monkeypatch):
    import llm_explorer as explorer_module

    original = explorer_module._atomic_json

    def fail_metadata(path, value):
        if path.name == "response_metadata.json":
            raise OSError("injected metadata write failure")
        return original(path, value)

    monkeypatch.setattr(explorer_module, "_atomic_json", fail_metadata)
    client = SequenceClient(["analysis", _guidance(0.1)])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "write-failure"},
        client=client,
    )
    controller.previous_episode_feedback = _previous_feedback()
    result = _begin(controller)
    assert not result["td3_fallback"] and not result["routing_fallback"]
    assert len(client.calls) == 2
    assert controller.statistics["requests_total"] == 2
    assert controller.statistics["failed_attempts_total"] == 0
    assert controller.statistics["failure_counts"]["artifact_write"] == 2


def test_partial_and_fallback_episode_result_replays_without_calls_or_double_count(tmp_path):
    bad_routing = [[1 / 17] * 17 for _ in range(16)]
    bad_routing[0][0] = -0.1
    client = SequenceClient(
        [
            "analysis",
            _guidance(0.1, bad_routing),
            _guidance(9.0, bad_routing),
        ]
    )
    first = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "partial-fallback"},
        client=client,
    )
    first.previous_episode_feedback = _previous_feedback()
    original = _begin(first)
    assert not original["td3_fallback"] and original["routing_fallback"]
    assert first.statistics["fallback_episodes_total"] == 1

    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "partial-fallback"},
        client=SequenceClient([]),
    )
    replay.previous_episode_feedback = _previous_feedback()
    restored = _begin(replay)
    assert restored["reused"]
    assert not restored["td3_fallback"] and restored["routing_fallback"]
    assert replay.statistics["fallback_episodes_total"] == 1
    replay._record_fallback_episode(167, td3=False, routing=True)
    assert replay.statistics["fallback_episodes_total"] == 1


def test_two_episode_cache_replay_keeps_next_new_request_seeds(tmp_path):
    initial = _previous_feedback()
    original_client = SequenceClient(
        ["analysis-1", _guidance(0.05), "analysis-2", _guidance(0.04)]
    )
    original = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "seed-chain"},
        client=original_client,
    )
    original.previous_episode_feedback = initial
    state_before_first = original.state_dict()
    _begin(original, episode_index=167)
    original.complete_episode(episode_index=167, metrics={"episode": 167})
    _begin(original, episode_index=168)
    second_seeds = [call["seed"] for call in original_client.calls[2:]]

    shutil.rmtree(tmp_path / "llm_explorer" / "episode_000169")
    replay_client = SequenceClient(["analysis-2", _guidance(0.04)])
    replay = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "seed-chain"},
        client=replay_client,
    )
    replay.load_state_dict(state_before_first)
    replay.previous_episode_feedback = initial
    replayed_first = _begin(replay, episode_index=167)
    assert replayed_first["reused"]
    replay.complete_episode(episode_index=167, metrics={"episode": 167})
    _begin(replay, episode_index=168)
    assert [call["seed"] for call in replay_client.calls] == second_seeds


def test_routing_compact_schema_uses_authoritative_layout():
    names = routing_state_feature_names()
    state = np.arange(len(names), dtype=float) / 1000.0
    record = {
        "time_seconds": 1.25,
        "sender_uav_id": 2,
        "selected_action": 16,
        "compact_routing_state": state.tolist(),
        "legal_action_mask": [1 if i in (2, 4, 16) else 0 for i in range(17)],
        "reference_capacity_bps_by_legal_action": {"2": 0.0, "4": 2e6, "16": 3e6},
        "sender_total_backlog_bits": 0.0,
        "hol_packet_id": 3,
        "hol_task_type": "COM",
        "hol_remaining_bits": 0.0,
        "hol_remaining_deadline_seconds": 0.0,
        "epsilon": 0.5,
        "decision_branch": "safe_q_greedy",
    }
    compact = compact_routing_record(record)
    features = compact["legal_action_features"]
    action_four_index = features[0].index(4)
    assert features[1][action_four_index] == round(
        state[names.index("link_capacity[4]")], 3
    )
    assert compact["decision"][5] == 0.0
    assert compact["decision"][8] == 0.0
    assert compact["decision"][9] == 0.0
    assert compact["legal_action_indices"] == [2, 4, 16]


def test_windows_path_preflight_includes_stream_and_atomic_temp_names(tmp_path):
    report = llm_explorer_path_preflight(tmp_path, maximum_episode=4000)
    paths = {entry["relative_path"] for entry in report["paths"]}
    assert any("response_content.partial.txt" in path for path in paths)
    assert any(".response_metadata.json.tmp" in path for path in paths)
    assert any("token_budget.json" in path for path in paths)
    assert any("numerical" in path for path in paths)
    standard_root = llm_explorer_path_preflight(
        Path(r"C:\uav_llm_runs"), maximum_episode=1500
    )
    assert standard_root["longest"]["characters"] <= 240
    method_id = "td3_dinkelbach_llm_explorer_wo_c10_penalty"
    windows_run = (
        Path(r"D:\UAV_HRL_results")
        / method_id
        / "run-seed20260817-615f7bf-20261029T000000000000Z-12345678"
    )
    windows_report = llm_explorer_path_preflight(
        windows_run, maximum_episode=1500
    )
    assert windows_report["longest"]["characters"] <= 240
    assert "episode_001500" in windows_report["longest"]["absolute_path"]
    assert windows_report["native_windows_verified"] is (os.name == "nt")
    unicode_report = llm_explorer_path_preflight(
        tmp_path / "中文 output root", maximum_episode=4000
    )
    assert "中文 output root" in unicode_report["longest"]["absolute_path"]
    with pytest.raises(ValueError, match="shorter --output-root"):
        llm_explorer_path_preflight(
            tmp_path / (("深 層 directory ") * 12),
            maximum_episode=4000,
            windows_limit=180,
        )


def test_overlong_explorer_path_fails_before_client_or_training_request(tmp_path):
    class BombClient:
        def __init__(self):
            self.calls = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            raise AssertionError("LLM must not be called after path preflight failure")

    client = BombClient()
    too_deep = tmp_path / ("long-segment-" * 14)
    with pytest.raises(ValueError, match="shorter --output-root"):
        train(
            TrainingConfig(
                total_episodes=1,
                mode="smoke",
                episode_seconds=1,
                enable_model_checkpoints=False,
                enable_full_resume=False,
                enable_plots=False,
                enable_csv=False,
                run_directory=str(too_deep),
                random_seed=1,
            ),
            method_spec=MethodSpec.parse(
                "td3_dinkelbach_llm_explorer_wo_c10_penalty"
            ),
            llm_explorer_client=client,
        )
    assert client.calls == []


def test_first_generation_training_path_passes_full_prior_weight():
    class CaptureAgent:
        def __init__(self):
            self.weights = []

        def select_action(self, *args, **kwargs):
            self.weights.append(kwargs.get("exploration_prior_weight", 0.8))
            legal = np.asarray(args[2], dtype=bool)
            action = int(np.flatnonzero(legal)[0])
            return action, {
                "decision_branch": "epsilon_exploration",
                "zero_legal_prior_mass_fallback": False,
                "exploration_distribution": None,
            }

    agent = CaptureAgent()
    states = {0: np.zeros(4)}
    masks = {0: np.asarray([True] + [False] * 16)}
    _select_routing_actions(
        agent,
        states,
        masks,
        epsilon=1.0,
        exploration_prior=np.ones((16, 17)),
        exploration_prior_weight=FIRST_GEN_ROUTING_PRIOR_WEIGHT,
    )
    assert agent.weights == [1.0]


def test_first_generation_diagnostics_distinguish_whole_and_masked_zero_weights():
    class CaptureAgent:
        def select_action(self, *args, **kwargs):
            row = np.asarray(kwargs["exploration_prior"], dtype=float)
            legal = np.asarray(args[2], dtype=bool)
            sender = int(args[1])
            forwarding = legal.copy()
            forwarding[sender] = False
            if forwarding.any():
                legal = forwarding
            zero = not np.any(row[legal] > 0.0)
            return int(np.flatnonzero(legal)[0]), {
                "decision_branch": "epsilon_exploration",
                "zero_legal_prior_mass_fallback": zero,
                "exploration_distribution": None,
            }

    weights = np.ones((16, 17), dtype=float)
    weights[0] = 0.0
    weights[1] = 0.0
    weights[1, 3] = 2.0
    states = {0: np.zeros(4), 1: np.zeros(4)}
    masks = {
        0: np.asarray([True] + [False] * 16),
        1: np.asarray([False, True, True] + [False] * 14),
    }
    _, details = _select_routing_actions(
        CaptureAgent(),
        states,
        masks,
        epsilon=1.0,
        exploration_prior=weights,
        exploration_guidance_kind="routing_weights",
        exploration_prior_weight=1.0,
        return_diagnostics=True,
    )
    assert details[0]["decision_branch"] == "forced_wait_no_legal_forwarding_action"
    assert details[0]["routing_weights_applied"] is False
    assert details[0]["routing_weight_uniform_fallback_reason"] is None
    assert details[0]["routing_weight_uniform_fallback_used"] is False
    assert details[0]["routing_weight_row_all_zero"] is True
    assert details[1]["routing_weight_uniform_fallback_reason"] == "legal_weights_zero_after_mask"
    assert details[1]["zero_legal_routing_weight_after_mask"] is True


def test_guidance_remains_eligible_after_episode_600(tmp_path):
    client = SequenceClient(["analysis after 600", _guidance(0.0)])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "after-600"},
        client=client,
    )
    controller.previous_episode_feedback = _previous_feedback()
    result = _begin(controller, episode_index=600, transitions=50_000)
    assert result["enabled"]
    assert len(client.calls) == 2


def test_numerical_prompt_contains_complete_known_matrices(tmp_path):
    prior = np.zeros((16, 17), dtype=float)
    for sender in range(16):
        prior[sender, (sender + 1) % 16] = 1.0
    previous = _previous_feedback()
    previous["previous_complete_guidance"] = {
        "td3_bias": {
            "status": "known_applied_episode_guidance",
            "shape": [16, 3],
            "value": [[0.01 * uid, 0.0, 0.0] for uid in range(16)],
        },
        "routing_prior": {
            "status": "known_applied_episode_guidance",
            "shape": [16, 17],
            "value": prior.tolist(),
        },
    }
    client = SequenceClient(["distinct complete analysis", _guidance(0.0)])
    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "complete-history"},
        client=client,
    )
    controller.previous_episode_feedback = previous
    _begin(controller)
    numerical = client.calls[1]["prompt"]
    assert "distinct complete analysis" in numerical
    presented = compact_feedback_for_llm(previous)["previous_complete_guidance"]
    assert json.dumps(presented["td3_bias"], separators=(",", ":")) in numerical
    assert json.dumps(presented["routing_prior"], separators=(",", ":")) in numerical


def test_movement_summary_uses_circular_heading_and_target_bearing():
    def row(heading, relative):
        uavs = []
        for uid in range(16):
            uavs.append(
                {
                    "uav_id": uid,
                    "task_types": ["FOV"] if uid == 0 else [],
                    "movement_mask": uid == 0,
                    "actor_normalized_action": [0.0, heading if uid == 0 else 0.0, 0.0],
                    "policy_projected_normalized_action": [0.0, heading if uid == 0 else 0.0, 0.0],
                    "executed_normalized_action": [0.0, heading if uid == 0 else 0.0, 0.0],
                    "applied_llm_bias": [0.0, 0.0, 0.0] if uid == 0 else None,
                    "observable_targets": (
                        [{"kind": "roi", "id": 1, "relative_position_m": relative}]
                        if uid == 0
                        else []
                    ),
                    "service_observation": None,
                    "movement_energy_j": 1.0,
                }
            )
        return {"time_seconds": len(relative), "uavs": uavs}

    summary, _ = first_gen_movement_summary(
        [row(0.99, [-1.0, 0.01, 0.0]), row(-0.99, [-1.0, -0.01, 0.0])],
        {"enabled": False, "td3_fallback": True},
    )
    uav = summary["by_uav"]["UAV_0"]
    assert abs(
        abs(
            uav["actor_heading_circular_rad_td3_controlled_only"][
                "circular_mean_rad"
            ]
        )
        - np.pi
    ) < 0.05
    bearing = uav["service_target_geometry"]["by_service"]["FOV"][
        "bearing_xy_rad"
    ]
    assert abs(abs(bearing["circular_mean_rad"]) - np.pi) < 0.05
    assert bearing["resultant_length"] > 0.99


def test_movement_summary_aligns_signed_heading_error_height_and_target_switches():
    def record(time_s, *, task, kind, target_id, heading, relative):
        rows = []
        for uid in range(16):
            active = uid == 0
            rows.append(
                {
                    "uav_id": uid,
                    "task_types": [task] if active else [],
                    "movement_mask": active,
                    "actor_normalized_action": [0.0, heading if active else 0.0, 0.0],
                    "policy_projected_normalized_action": [0.0, heading if active else 0.0, 0.0],
                    "executed_normalized_action": [0.0, heading if active else 0.0, 0.0],
                    "observable_targets": (
                        [{"kind": kind, "id": target_id, "relative_position_m": relative}]
                        if active
                        else []
                    ),
                    "service_observation": None,
                    "movement_energy_j": 2.0,
                }
            )
        return {"time_seconds": time_s, "uavs": rows}

    summary, _ = first_gen_movement_summary(
        [
            record(0.0, task="FOV", kind="roi", target_id=1, heading=0.99, relative=[-1.0, 0.01, -20.0]),
            record(1.0, task="COM", kind="sr", target_id=8, heading=-0.99, relative=[-1.0, -0.01, -5.0]),
            record(2.0, task="FOV", kind="roi", target_id=2, heading=0.99, relative=[-1.0, 0.01, -30.0]),
        ],
        {"enabled": False, "td3_fallback": True},
    )
    uav = summary["by_uav"]["UAV_0"]
    fov_all = uav["service_target_geometry"]["by_service"]["FOV"]
    fov_td3 = uav["td3_controlled_service_target_geometry"]["by_service"]["FOV"]
    com_td3 = uav["td3_controlled_service_target_geometry"]["by_service"]["COM"]

    assert uav["role_decision_counts"] == {"COM": 1, "FOV": 2}
    assert fov_all["relative_height_uav_minus_target_m"]["mean"] == 25.0
    assert fov_all["observed_target_switch_count"] == 1
    assert set(fov_td3["signed_heading_error_by_target"]) == {"1", "2"}
    assert abs(fov_td3["signed_target_bearing_minus_actor_heading_rad"]["circular_mean_rad"]) < 0.05
    assert abs(com_td3["signed_target_bearing_minus_actor_heading_rad"]["circular_mean_rad"]) < 0.05
    assert uav["movement_energy_j"]["all_controllers_sum_j"] == 6.0
    assert uav["movement_energy_j"]["td3_controlled_intervals_sum_j"] == 6.0


def _first_gen_movement_record(
    interval, *, controlled_uav_ids=(), bias_value=0.02,
    guidance_active=True,
):
    controlled = {int(value) for value in controlled_uav_ids}
    bias = [float(bias_value), 0.0, 0.0]
    return {
        "time_seconds": float(interval),
        "uavs": [
            {
                "uav_id": uav_id,
                "task_types": ["FOV"] if uav_id == 0 else [],
                "movement_mask": uav_id in controlled,
                "actor_normalized_action": [0.1, 0.0, 0.0],
                "pre_projection_normalized_action": [
                    0.1 + float(bias_value),
                    0.0,
                    0.0,
                ],
                "policy_projected_normalized_action": [
                    0.1 + float(bias_value),
                    0.0,
                    0.0,
                ],
                "executed_normalized_action": (
                    [0.1 + float(bias_value), 0.0, 0.0]
                    if uav_id in controlled
                    else [-1.0, 0.0, 0.0]
                ),
                "td3_guidance_active": bool(guidance_active),
                "actor_pre_projection_llm_bias": (
                    bias if guidance_active else None
                ),
                "td3_controlled_applied_llm_bias": (
                    bias
                    if guidance_active and uav_id in controlled
                    else None
                ),
                # A TD3 diagnostic zero/value can exist independently of
                # whether the host movement mask admits TD3 control.
                "applied_llm_bias": bias,
                "observable_targets": (
                    [
                        {
                            "kind": "roi",
                            "id": 1,
                            "relative_position_m": [10.0, 0.0, -100.0],
                        }
                    ]
                    if uav_id == 0
                    else []
                ),
                "service_observation": None,
                "movement_energy_j": 1.0,
            }
            for uav_id in range(16)
        ],
    }


def _active_first_gen_guidance(value=0.02):
    return {
        "enabled": True,
        "td3_fallback": False,
        "routing_fallback": False,
        "td3_bias": [[float(value), 0.0, 0.0] for _ in range(16)],
        "routing_weights": [[1.0] * 17 for _ in range(16)],
        "routing_prior": [[1.0 / 17.0] * 17 for _ in range(16)],
        "routing_zero_weight_rows": [],
        "routing_weights_status": "known_model_output",
    }


def test_movement_bias_application_requires_td3_control_but_keeps_requested_bias():
    records = [
        _first_gen_movement_record(index, controlled_uav_ids=())
        for index in range(3)
    ]
    summary, cases = first_gen_movement_summary(
        records, _active_first_gen_guidance()
    )
    uav = summary["by_uav"]["UAV_0"]
    assert uav["td3_controlled_decision_count"] == 0
    assert uav["requested_episode_fixed_raw_bias_normalized"] == [
        0.02,
        0.0,
        0.0,
    ]
    assert uav["actor_pre_projection_guidance_bias_normalized"]["speed"][
        "valid_sample_count"
    ] == 3
    assert uav["actually_added_bias_normalized"]["speed"][
        "valid_sample_count"
    ] == 0
    assert uav["bias_application_count"] == 0
    assert uav["td3_controlled_service_target_geometry"]["by_service"][
        "FOV"
    ]["distance_3d_m"]["valid_sample_count"] == 0
    assert all(
        case["td3_controlled_applied_llm_bias"] is None for case in cases
    )


def test_movement_bias_application_tracks_mask_switches_and_global_count():
    records = [
        _first_gen_movement_record(0, controlled_uav_ids=()),
        _first_gen_movement_record(1, controlled_uav_ids={0}),
        _first_gen_movement_record(2, controlled_uav_ids=()),
    ]
    guidance = _active_first_gen_guidance()
    movement, cases = first_gen_movement_summary(records, guidance)
    uav = movement["by_uav"]["UAV_0"]
    assert uav["td3_controlled_decision_count"] == 1
    assert uav["bias_application_count"] == 1
    assert uav["actually_added_bias_normalized"]["speed"][
        "valid_sample_count"
    ] == 1
    assert any(
        case["uav_id"] == 0
        and case["movement_mask"] is True
        and case["td3_controlled_applied_llm_bias"] == [0.02, 0.0, 0.0]
        for case in cases
    )

    feedback = assemble_first_gen_feedback(
        metrics={},
        movement_records=records,
        routing_records=[],
        slot_service_records=[],
        applied_guidance=guidance,
    )
    by_uav_count = sum(
        item["bias_application_count"]
        for item in feedback["uav_core_summary"]["by_uav"].values()
    )
    assert by_uav_count == 1
    assert feedback["previous_application_status"][
        "td3_bias_application_count"
    ] == by_uav_count


def test_active_zero_bias_is_application_but_fallback_zero_is_not():
    active_record = _first_gen_movement_record(
        0, controlled_uav_ids={0}, bias_value=0.0, guidance_active=True
    )
    active, active_cases = first_gen_movement_summary(
        [active_record], _active_first_gen_guidance(0.0)
    )
    active_uav = active["by_uav"]["UAV_0"]
    assert active_uav["bias_application_count"] == 1
    assert active_uav["actually_added_bias_normalized"]["speed"]["mean"] == 0.0
    assert any(
        case["uav_id"] == 0
        and case["td3_controlled_applied_llm_bias"] == [0.0, 0.0, 0.0]
        for case in active_cases
    )

    inactive_record = _first_gen_movement_record(
        0, controlled_uav_ids={0}, bias_value=0.0, guidance_active=False
    )
    fallback, fallback_cases = first_gen_movement_summary(
        [inactive_record], {"enabled": False, "td3_fallback": True}
    )
    fallback_uav = fallback["by_uav"]["UAV_0"]
    assert fallback_uav["requested_episode_fixed_raw_bias_normalized"] is None
    assert fallback_uav["bias_application_count"] == 0
    assert fallback_uav["actually_added_bias_normalized"]["speed"][
        "valid_sample_count"
    ] == 0
    assert all(
        case["td3_controlled_applied_llm_bias"] is None
        for case in fallback_cases
    )


def test_routing_summary_separates_preselection_service_and_shared_reward():
    names = routing_state_feature_names()
    state = np.zeros(len(names), dtype=float)
    records = []
    for branch, action in (("epsilon_exploration", 1), ("safe_q_greedy", 0)):
        records.append(
            {
                "time_seconds": len(records) * 0.25,
                "sender_uav_id": 0,
                "selected_action": action,
                "decision_branch": branch,
                "legal_action_mask": [1, 1] + [0] * 14 + [1],
                "compact_routing_state": state.tolist(),
                "current_expected_capacity_bps_by_legal_action": {"0": 0.0, "1": 2e6, "16": 3e6},
                "maximum_reference_normalizer_bps_by_legal_action": {"0": 0.0, "1": 9e6, "16": 8e6},
                "capacity_context_by_legal_action": {
                    "0": {"link_type": "WAIT", "reference_bandwidth_hz": 0.0},
                    "1": {"link_type": "U2U", "reference_bandwidth_hz": 10e6},
                    "16": {"link_type": "U2G", "reference_bandwidth_hz": 10e6},
                },
                "sender_total_backlog_bits": 100.0,
                "hol_packet_id": 7,
                "hol_remaining_deadline_seconds": 0.005,
                "zero_legal_prior_mass_fallback": False,
            }
        )
    slots = [
        {
            "time_seconds": 0.0,
            "slot_seconds": 0.25,
            "active_links": [
                {
                    "sender_id": 0,
                    "receiver_id": 1,
                    "link_type": "U2U",
                    "transmitted_bits": 50.0,
                    "active_seconds": 0.01,
                    "capacity_bits_per_second": 1.5e6,
                }
            ],
            "completed_hops": [],
            "packet_decision_uses": [
                {
                    "packet_id": 7,
                    "sender_uav_id": 0,
                    "selected_action": 1,
                }
            ],
            "global_routing_reward": 0.005,
            "shared_reward_row_sum": 0.08,
        }
    ]
    summary, _ = first_gen_routing_summary(records, slots)
    sender = summary["by_sender"]["UAV_0"]
    assert sender["epsilon_exploration_action_counts_17"][1] == 1
    assert sender["safe_q_greedy_action_counts_17"][0] == 1
    assert sender["preselected_action_packet_use_count"] == 1
    assert sender["preselected_action_packet_use_counts_17"][1] == 1
    assert sender["actual_uav_service"]["transmitted_bits"] == 50.0
    assert sender["actual_uav_service"]["completed_hops"] == 0
    actual_link = next(
        link
        for link in sender["representative_links_maximum_3"]
        if link["action_index"] == 1
    )
    assert actual_link["current_geometry_expected_capacity_bps"]["mean"] == 2e6
    assert actual_link["fixed_maximum_capacity_normalizer_bps"]["mean"] == 9e6
    assert actual_link["actual_allocated_service_capacity_bps"]["mean"] == 1.5e6
    assert summary["global_shared_routing_reward"]["episode_sum_counting_each_slot_once"] == 0.005
    assert summary["global_shared_routing_reward"]["duplicated_reward_row_sum_diagnostic"] == 0.08


def test_first_generation_versions_metadata_and_old_checkpoint_rejection(tmp_path):
    metadata = explorer_metadata(LLMExplorerConfig())
    assert metadata["schema_version"] == LLM_EXPLORER_VERSION
    assert metadata["prompt_version"] == LLM_EXPLORER_PROMPT_VERSION
    assert metadata["summary_version"] == LLM_EXPLORER_SUMMARY_VERSION
    assert metadata["cache_version"] == LLM_EXPLORER_CACHE_VERSION
    assert "independent_numerical_system" in metadata["request_prompt_contract"]
    assert "100_percent" in metadata["routing_intervention"]

    controller = LLMExplorerController(
        run_directory=tmp_path,
        run_identity={"run": "version"},
        client=SequenceClient([]),
    )
    state = controller.state_dict()
    restored = LLMExplorerController(
        run_directory=tmp_path / "restored",
        run_identity={"run": "version"},
        client=SequenceClient([]),
    )
    restored.load_state_dict(state)
    assert restored.state_dict()["schema_version"] == LLM_EXPLORER_VERSION

    state["schema_version"] = "uav-hrl-llm-explorer-firstgen-v5"
    with pytest.raises(Exception, match="checkpoint version is incompatible"):
        controller.load_state_dict(state)


def test_first_gen_checkpoint_compatibility_distinguishes_615_prompt_contracts():
    no_c10_identity = {
        "method_id": LLM_EXPLORER_NO_C10_METHOD_ID,
        "training_source_git_sha": "615f7bf9db68132a3c7005f83c36e645af614db2",
    }
    no_c10 = LLMExplorerController(
        run_directory=None,
        run_identity=no_c10_identity,
        config=FirstGenLLMExplorerConfig(
            prompt_version=LLM_EXPLORER_NO_C10_PROMPT_VERSION
        ),
        evaluation=True,
    )
    legacy_no_c10 = no_c10.state_dict()
    legacy_no_c10["config"]["prompt_version"] = LLM_EXPLORER_PROMPT_VERSION
    legacy_no_c10.pop("prompt_contract")
    with pytest.raises(
        ValueError, match="checkpoint config is incompatible"
    ):
        no_c10.load_state_dict(legacy_no_c10)

    with pytest.raises(ValueError, match="unsupported"):
        first_gen_resume_protocol_upgrade(
            {
                "schema_version": LLM_EXPLORER_VERSION,
                "prompt_version": LLM_EXPLORER_PROMPT_VERSION,
                "cache_version": LLM_EXPLORER_CACHE_VERSION,
                "numerical_output_protocol": LLM_EXPLORER_NUMERICAL_OUTPUT_PROTOCOL,
                "guidance_max_output_tokens": 8_000,
            },
            method_id=LLM_EXPLORER_NO_C10_METHOD_ID,
            source_git_sha="615f7bf9db68",
        )

    original_identity = {
        "method_id": "td3_dinkelbach_llm_explorer",
        "training_source_git_sha": "615f7bf9db68132a3c7005f83c36e645af614db2",
    }
    original = LLMExplorerController(
        run_directory=None,
        run_identity=original_identity,
        evaluation=True,
    )
    ambiguous = original.state_dict()
    ambiguous.pop("prompt_contract")
    with pytest.raises(ValueError, match="ambiguous prompt-v10"):
        original.load_state_dict(ambiguous)
    with pytest.raises(ValueError, match="exact resume is refused"):
        first_gen_resume_protocol_upgrade(
            {
                "schema_version": LLM_EXPLORER_VERSION,
                "prompt_version": LLM_EXPLORER_PROMPT_VERSION,
                "cache_version": LLM_EXPLORER_CACHE_VERSION,
                "numerical_output_protocol": LLM_EXPLORER_NUMERICAL_OUTPUT_PROTOCOL,
                "guidance_max_output_tokens": 8_000,
            },
            method_id="td3_dinkelbach_llm_explorer",
            source_git_sha="615f7bf9db68",
        )

    parent_identity = {
        "method_id": "td3_dinkelbach_llm_explorer",
        "training_source_git_sha": "01b5c385a14039debeec0fcb633c73bd86d8c09c",
    }
    parent = LLMExplorerController(
        run_directory=None, run_identity=parent_identity, evaluation=True
    )
    parent_state = parent.state_dict()
    parent_state.pop("prompt_contract")
    parent.load_state_dict(parent_state)


def test_first_generation_observers_do_not_change_warmup_training_result():
    def config():
        return TrainingConfig(
            total_episodes=1,
            mode="smoke",
            episode_seconds=1,
            warmup_joint_transitions=0,
            routing_warmup_transitions=1,
            batch_size=1,
            enable_model_checkpoints=False,
            enable_full_resume=False,
            enable_plots=False,
            enable_csv=False,
            run_directory=None,
            random_seed=20261019,
        )

    baseline = train(
        config(), method_spec=MethodSpec.parse("td3_dinkelbach")
    )["episode_metrics"][0]
    first_generation = train(
        config(),
        method_spec=MethodSpec.parse("td3_dinkelbach_llm_explorer"),
        llm_explorer_mock=True,
    )["episode_metrics"][0]
    for key in (
        "routing_reward_total",
        "existing_movement_reward",
        "combined_movement_reward",
        "total_timely_useful_bits",
        "total_mobility_energy_j",
        "routing_cost_sum",
        "system_qos_eligible_packets",
        "system_qos_violation_count",
        "movement_base_reward_sum",
        "movement_final_reward_sum",
        "routing_wait_count",
        "partial_transmission_count",
        "coverage",
    ):
        assert first_generation[key] == pytest.approx(baseline[key])


def test_two_episode_mock_training_applies_first_generation_guidance(
    tmp_path, monkeypatch
):
    client = SequenceClient(["guided analysis", _guidance(0.02)])
    original_begin_episode = LLMExplorerController.begin_episode

    def begin_after_simulated_warmup(self, *args, **kwargs):
        kwargs["total_joint_transitions"] = max(
            int(kwargs.get("total_joint_transitions", 0)), 10_000
        )
        return original_begin_episode(self, *args, **kwargs)

    monkeypatch.setattr(
        LLMExplorerController, "begin_episode", begin_after_simulated_warmup
    )
    result = train(
        TrainingConfig(
            total_episodes=2,
            mode="smoke",
            episode_seconds=8,
            warmup_joint_transitions=0,
            routing_warmup_transitions=1,
            batch_size=1,
            enable_model_checkpoints=False,
            enable_full_resume=False,
            enable_plots=False,
            enable_csv=False,
            run_directory=str(tmp_path),
            random_seed=20261019,
        ),
        scenario_manifest=generate_manifest(
            "train", 20261019, 2, num_gt=2
        ),
        method_spec=MethodSpec.parse("td3_dinkelbach_llm_explorer"),
        llm_explorer_client=client,
    )
    assert result["episodes_run"] == 2
    assert result["llm_explorer"]["statistics"]["requests_total"] == 2
    assert len(client.calls) == 2
    feedback = json.loads(
        (
            tmp_path
            / "llm_explorer"
            / "episode_000002"
            / "feedback.json"
        ).read_text(encoding="utf-8")
    )
    application = feedback["previous_application_status"]
    assert application["guidance_enabled"] is True
    assert application["td3_fallback"] is False
    assert application["routing_fallback"] is False
    assert application["td3_bias_application_count"] > 0
    assert application["td3_bias_application_count"] == sum(
        item["bias_application_count"]
        for item in feedback["uav_core_summary"]["by_uav"].values()
    )
    assert "actual_hol_wait_duration_ms" in client.calls[0]["prompt"]


def test_first_generation_cli_evaluate_and_old_prompt_resume_rejection(
    monkeypatch
):
    calls = []
    original_mock_chat = DeterministicMockExplorerClient.chat

    def unexpected_chat(self, **kwargs):
        calls.append(kwargs)
        raise AssertionError("short warmup/evaluation/resume must not call the LLM")

    monkeypatch.setattr(
        DeterministicMockExplorerClient, "chat", unexpected_chat
    )
    with tempfile.TemporaryDirectory(prefix="fg-") as short_temp:
        output_root = Path(short_temp)
        method = "td3_dinkelbach_llm_explorer"
        assert run_experiment_main(
            [
                method,
                "--episodes",
                "1",
                "--episode-seconds",
                "1",
                "--checkpoint-interval",
                "1",
                "--roi-count",
                "2",
                "--seed",
                "20261019",
                "--output-root",
                str(output_root),
                "--llm-explorer-mock",
            ]
        ) == 0
        run_dir = next((output_root / method).iterdir())
        assert (run_dir / "checkpoints" / "models" / "ep_0001").is_dir()

        assert run_experiment_main(
            [
                "evaluate",
                str(run_dir),
                "--checkpoint-episode",
                "1",
                "--smoke",
            ]
        ) == 0
        evaluation_dir = next((run_dir / "evaluation" / "ep_1").iterdir())
        metadata = json.loads(
            (evaluation_dir / "run_metadata.json").read_text(encoding="utf-8")
        )
        assert metadata["smoke_evaluation"] is True
        assert metadata["evaluation_invariants"]["exploration_disabled"] is True
        assert all(metadata["evaluation_invariants"].values())
        assert calls == []

        checkpoint_one = run_dir / "checkpoints" / "full" / "ep_0001"
        checkpoint_path = checkpoint_one / "training_state.pt"
        payload_one = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        original_state = copy.deepcopy(payload_one["training_state"])
        payload_one["training_state"]["llm_explorer_state"]["config"][
            "prompt_version"
        ] = "uav-hrl-llm-explorer-prompts-v8"
        payload_one["training_state"]["llm_explorer_state"]["config"][
            "guidance_max_output_tokens"
        ] = 5_000
        payload_one["training_state"]["llm_explorer_state"].pop(
            "resume_protocol_migrations", None
        )
        payload_one["training_state"]["llm_explorer_state"].pop(
            "prompt_contract", None
        )
        torch.save(payload_one, checkpoint_path)

        resolved_path = run_dir / "resolved_config.json"
        resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        resolved["llm_explorer"]["prompt_version"] = (
            "uav-hrl-llm-explorer-prompts-v8"
        )
        resolved["llm_explorer"]["cache_version"] = (
            "episode-fixed-dual-guidance-cache-v5"
        )
        resolved["llm_explorer"].pop("numerical_output_protocol", None)
        resolved["llm_explorer"]["guidance_max_output_tokens"] = 5_000
        resolved_path.write_text(
            json.dumps(resolved, indent=2) + "\n", encoding="utf-8"
        )

        def capture_chat(self, **kwargs):
            calls.append(kwargs)
            return original_mock_chat(self, **kwargs)

        original_begin_episode = LLMExplorerController.begin_episode

        def begin_after_real_warmup(self, **kwargs):
            kwargs["total_joint_transitions"] = max(
                10_000, int(kwargs["total_joint_transitions"])
            )
            return original_begin_episode(self, **kwargs)

        monkeypatch.setattr(DeterministicMockExplorerClient, "chat", capture_chat)
        monkeypatch.setattr(
            LLMExplorerController, "begin_episode", begin_after_real_warmup
        )
        with pytest.raises(ValueError, match="unsupported prompt/cache/output protocol"):
            run_experiment_main(
                ["resume", str(run_dir), "--target-episodes", "2"]
            )
        return
        assert (run_dir / "checkpoints" / "models" / "ep_0002").is_dir()
        assert len(calls) == 2
        assert "response_format" not in calls[0]
        assert calls[1]["response_format"] == first_gen_numerical_response_format()
        assert calls[1]["max_output_tokens"] == 8_000

        migrated_resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        assert migrated_resolved["llm_explorer"]["prompt_version"] == LLM_EXPLORER_PROMPT_VERSION
        assert migrated_resolved["llm_explorer"]["cache_version"] == LLM_EXPLORER_CACHE_VERSION
        assert migrated_resolved["llm_explorer"]["numerical_output_protocol"] == LLM_EXPLORER_NUMERICAL_OUTPUT_PROTOCOL
        migration = migrated_resolved["llm_explorer_protocol_migration"]
        assert migration["source_checkpoint"].endswith("ep_0001")
        assert migration["source_checkpoint_episode"] == 1
        assert migration["effective_episode"] == 2

        checkpoint_two = run_dir / "checkpoints" / "full" / "ep_0002"
        payload_two = torch.load(
            checkpoint_two / "training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        state_two = payload_two["training_state"]
        assert state_two["llm_explorer_state"]["config"]["prompt_version"] == LLM_EXPLORER_PROMPT_VERSION
        assert state_two["llm_explorer_state"]["config"]["guidance_max_output_tokens"] == 8_000
        assert state_two["llm_explorer_state"]["active_guidance"]["routing_weights"] is not None
        assert state_two["llm_explorer_state"]["resume_protocol_migrations"][-1]["source_prompt_version"].endswith("v8")
        assert state_two["training_history_rows"][:1] == original_state["training_history_rows"]
        assert state_two["total_joint_transitions"] > original_state["total_joint_transitions"]
        assert state_two["movement_noise_log"][:1] == original_state["movement_noise_log"]
        assert state_two["routing_epsilon_log"][: len(original_state["routing_epsilon_log"])] == original_state["routing_epsilon_log"]

        assert run_experiment_main(
            ["resume", str(run_dir), "--target-episodes", "3"]
        ) == 0
        assert (run_dir / "checkpoints" / "full" / "ep_0003").is_dir()
        reloaded_resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        assert len(reloaded_resolved["llm_explorer_protocol_migration_history"]) == 1
