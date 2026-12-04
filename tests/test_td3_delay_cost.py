import numpy as np
import pytest
from pathlib import Path

from HRL_task_aware import (
    TD3DelayCostState,
    TrainingConfig,
    _interval_reward,
    train,
)
from experiment_config import (
    MethodSpec,
    TD3_DELAY_COST_CONTRACT_VERSION,
    TD3_DELAY_COST_ETA,
    TD3_DELAY_COST_SCALE_PACKETS,
    TD3_DELAY_COST_TARGET_PROBABILITY,
    effective_training_config,
    resolve_method_training_config,
)
from scenario_manifest import generate_manifest
from run_experiment import (
    _read_movement_performance_history,
    _write_movement_performance_history,
    main,
)
from utils_update_v2 import ReplayBufferJoint


def _zero_penalties():
    return {
        "c9_penalty_mean": 0.0,
        "c10_penalty_mean": 0.0,
        "com_range_penalty_mean": 0.0,
    }


def test_interval_reward_and_replay_reconstruct_raw_deadline_cost():
    online = _interval_reward(
        2.0,
        1.0,
        0.5,
        _zero_penalties(),
        td3_delay_cost_enabled=True,
        deadline_violated_count=4,
        mu_delay=0.25,
        delay_cost_scale_packets=10.0,
    )
    assert online == pytest.approx(1.4)

    replay = ReplayBufferJoint(1, 1, max_size=2, rng=np.random.default_rng(4))
    replay.add(
        np.array([0.0], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        done=False,
        delivered_mbits=2.0,
        total_mobility_energy=1.0,
        c9_penalty=0.0,
        c10_penalty=0.0,
        com_range_penalty=0.0,
        deadline_eligible_count=7,
        deadline_violated_count=4,
    )
    first = replay._reward_numpy(
        np.array([0]),
        current_lambda=0.5,
        gamma=1.0,
        td3_delay_cost_enabled=True,
        mu_delay=0.25,
        delay_cost_scale_packets=10.0,
    )
    second = replay._reward_numpy(
        np.array([0]),
        current_lambda=0.5,
        gamma=1.0,
        td3_delay_cost_enabled=True,
        mu_delay=0.75,
        delay_cost_scale_packets=10.0,
    )
    assert replay.deadline_eligible_count[0, 0] == 7
    assert replay.deadline_violated_count[0, 0] == 4
    assert first.item() == pytest.approx(online)
    assert second.item() == pytest.approx(1.2)


def test_delay_multiplier_updates_ratio_of_sums_and_skips_empty_episode():
    config = resolve_method_training_config(
        TrainingConfig(total_episodes=1), MethodSpec.parse("td3_dinkelbach")
    )
    state = TD3DelayCostState.from_config(config)
    assert state.current_mu_delay == 0.0
    assert state.update_after_episode(20, 100) == pytest.approx(0.0075)
    assert state.update_after_episode(5, 100) == pytest.approx(0.0075)
    assert state.update_after_episode(0, 100) == pytest.approx(0.005)
    state.current_mu_delay = 0.001
    assert state.update_after_episode(0, 100) == 0.0
    before_updates = state.update_count
    assert state.update_after_episode(0, 0) == 0.0
    assert state.update_count == before_updates
    assert state.last_update_status == "skipped_no_eligible_packets"


def test_delay_multiplier_checkpoint_state_round_trip_and_historical_rule():
    config = resolve_method_training_config(
        TrainingConfig(total_episodes=1), MethodSpec.parse("td3_dinkelbach")
    )
    state = TD3DelayCostState.from_config(config)
    state.update_after_episode(20, 100)
    restored = TD3DelayCostState.from_training_state(
        {"td3_delay_cost_state": state.metadata()},
        config,
        require_state=True,
    )
    assert restored.metadata() == state.metadata()
    with pytest.raises(RuntimeError, match="historical replay cannot be migrated"):
        TD3DelayCostState.from_training_state({}, config, require_state=True)
    historical_evaluation = TD3DelayCostState.from_training_state(
        {}, config, require_state=False
    )
    assert historical_evaluation.current_mu_delay == 0.0
    assert historical_evaluation.last_update_status == (
        "historical_checkpoint_without_delay_cost"
    )


def test_ours_defaults_and_metadata_use_authoritative_delay_contract():
    ours = MethodSpec.parse("td3_dinkelbach")
    ours_config = resolve_method_training_config(TrainingConfig(total_episodes=1), ours)
    explorer_config = resolve_method_training_config(
        TrainingConfig(total_episodes=1),
        MethodSpec.parse("td3_dinkelbach_llm_explorer"),
    )
    baseline_config = resolve_method_training_config(
        TrainingConfig(total_episodes=1),
        MethodSpec.parse("km_td3_dinkelbach"),
    )
    assert ours_config.td3_delay_cost_enabled is True
    assert explorer_config.td3_delay_cost_enabled is True
    assert baseline_config.td3_delay_cost_enabled is False
    formal = effective_training_config(ours_config, ours)
    metadata = formal["movement_agent_configuration"]["td3_delay_cost"]
    assert metadata == {
        "enabled": True,
        "contract_version": TD3_DELAY_COST_CONTRACT_VERSION,
        "system_dvp_target": TD3_DELAY_COST_TARGET_PROBABILITY,
        "cost_scale_packets": TD3_DELAY_COST_SCALE_PACKETS,
        "eta_delay": TD3_DELAY_COST_ETA,
        "initial_mu_delay": 0.0,
        "evaluation_mode": "checkpoint_frozen",
        "raw_cost": "first-time system deadline violations per movement interval",
        "normalized_cost": "deadline_violated_packets / cost_scale_packets",
    }


def test_normal_training_entry_conserves_interval_deadline_counts():
    manifest = generate_manifest("train", 20260817, 1, num_gt=2)
    result = train(
        TrainingConfig(
            total_episodes=1,
            mode="smoke",
            episode_seconds=2,
            warmup_joint_transitions=0,
            routing_warmup_transitions=1,
            batch_size=1,
            enable_model_checkpoints=False,
            enable_full_resume=False,
            enable_plots=False,
            enable_csv=False,
            random_seed=20260817,
        ),
        scenario_manifest=manifest,
        method_spec=MethodSpec.parse("td3_dinkelbach"),
    )
    metric = result["episode_metrics"][0]
    intervals = metric["performance_interval_history"]
    assert len(intervals) == 2
    assert sum(row["deadline_eligible_packets"] for row in intervals) == metric[
        "system_qos_eligible_packets"
    ]
    assert sum(row["deadline_violated_packets"] for row in intervals) == metric[
        "system_qos_violation_count"
    ]
    assert metric["mu_delay_used"] == 0.0
    assert result["joint_replay_diagnostics"]["size"] == 2
    assert result["critic_updates"] > 0
    assert result["actor_updates"] > 0
    assert result["run_metadata"]["td3_delay_cost_state"]["contract_version"] == (
        TD3_DELAY_COST_CONTRACT_VERSION
    )


def test_per_episode_performance_history_persists_once(tmp_path):
    base = {
        "scenario_id": "scenario-a",
        "task_reassignment_trigger_mode": "new_roi_only",
        "td3_delay_cost_enabled": True,
        "mu_delay_used": 0.1,
        "mu_delay_after_episode": 0.2,
        "td3_delay_cost_scale_packets": 10.0,
        "td3_delay_cost_eta": 0.05,
        "system_qos_eligible_packets": 3,
        "system_qos_violation_count": 1,
        "system_qos_violation_probability": 1 / 3,
        "performance_interval_history": [{"start_time_seconds": 0.0}],
        "performance_reassignment_history": [{"time_seconds": 1.0}],
        "task_assignment_history": [{"invocation": 1}],
    }
    _write_movement_performance_history(tmp_path, {"episode": 1, **base})
    _write_movement_performance_history(
        tmp_path,
        {"episode": 2, **base, "scenario_id": "scenario-b"},
    )
    rows = _read_movement_performance_history(
        Path(tmp_path) / "movement_performance_history.jsonl"
    )
    assert [row["episode"] for row in rows] == [1, 2]
    assert rows[0]["intervals"] == [{"start_time_seconds": 0.0}]
    assert rows[1]["task_assignments"] == [{"invocation": 1}]


def test_standard_ours_smoke_persists_delay_and_reassignment_history(tmp_path):
    output_root = tmp_path / "results"
    assert main(
        [
            "td3_dinkelbach",
            "--smoke",
            "--seed",
            "20260817",
            "--output-root",
            str(output_root),
        ]
    ) == 0
    run_dir = next((output_root / "td3_dinkelbach").iterdir())
    rows = _read_movement_performance_history(
        run_dir / "movement_performance_history.jsonl"
    )
    assert len(rows) == 1
    assert rows[0]["task_reassignment_trigger_mode"] == "new_roi_only"
    assert rows[0]["td3_delay_cost_enabled"] is True
    assert len(rows[0]["intervals"]) == 1
    assert rows[0]["intervals"][0]["mu_delay"] == rows[0]["mu_delay_used"]
