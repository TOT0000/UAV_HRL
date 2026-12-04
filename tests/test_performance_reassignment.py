import json
from types import SimpleNamespace
from unittest import mock

import pytest

from Packet_scheduler_v1 import PacketEngine
from Simulator import Simulator
from HRL_task_aware import TrainingConfig, _trajectory_state
from experiment_config import (
    MethodSpec,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY,
    TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
    TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
)
from paper_evaluation import _evaluation_config, _evaluation_config_fingerprint
from run_experiment import (
    _read_task_reassignment_events,
    _reconcile_task_reassignment_events,
    _resume_training_episode_observer,
    _restore_resume_task_reassignment_mode,
    _standard_training_episode_observer,
    _task_reassignment_event_rows,
    _training_config_from_resolved,
)
from scenario_manifest import generate_manifest


def _performance_env():
    env = Simulator.__new__(Simulator)
    env.task_reassignment_trigger_mode = TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
    env._performance_reassignment_samples = []
    env.performance_reassignment_history = []
    env._last_full_assignment_time_seconds = 0.0
    return env


def _record_seconds(
    env,
    *,
    previous_bits=100.0,
    recent_bits=100.0,
    previous_violated=0,
    recent_violated=0,
    eligible=100,
    energy_j=10.0,
):
    for second in range(20):
        recent = second >= 10
        env.record_reassignment_performance_interval(
            start_time_seconds=second,
            end_time_seconds=second + 1,
            delivered_useful_bits=recent_bits if recent else previous_bits,
            mobility_energy_j=energy_j,
            deadline_eligible_packets=eligible,
            deadline_violated_packets=(
                recent_violated if recent else previous_violated
            ),
        )


def test_exact_performance_thresholds_trigger_and_preserve_both_reasons():
    env = _performance_env()
    _record_seconds(
        env,
        previous_bits=100.0,
        recent_bits=90.0,
        previous_violated=5,
        recent_violated=7,
    )

    trigger = env._performance_reassignment_trigger(20.0)

    assert trigger["reasons"] == [
        "energy_efficiency_relative_drop",
        "delay_violation_rate_increase",
    ]
    assert trigger["windows"]["previous"][
        "energy_efficiency_bits_per_j"
    ] == pytest.approx(10.0)
    assert trigger["windows"]["recent"][
        "energy_efficiency_bits_per_j"
    ] == pytest.approx(9.0)
    assert trigger["windows"]["recent"]["delay_violation_rate"] == (
        pytest.approx(0.07)
    )


def test_unavailable_metric_is_skipped_while_other_metric_can_trigger():
    env = _performance_env()
    for second in range(20):
        env.record_reassignment_performance_interval(
            start_time_seconds=second,
            end_time_seconds=second + 1,
            delivered_useful_bits=0.0,
            mobility_energy_j=0.0,
            deadline_eligible_packets=100,
            deadline_violated_packets=7 if second >= 10 else 5,
        )

    trigger = env._performance_reassignment_trigger(20.0)

    assert trigger["reasons"] == ["delay_violation_rate_increase"]
    assert trigger["windows"]["previous"][
        "energy_efficiency_bits_per_j"
    ] is None


def test_deadline_windows_include_active_packets_once_and_timely_delivery():
    engine = PacketEngine(2, task_deadlines_seconds={"FOV": 10.0, "COM": 10.0})
    active = engine.create_sr_packet(0, 100.0, generation_time=0.0)
    delivered = engine.create_packet(0, "FOV", 100.0, generation_time=0.0)
    engine._count_complete_gs_delivery(
        delivered, engine._event_result(), timely=True
    )

    first = engine.deadline_window_qos_counts(0.0, 10.0)
    adjacent = engine.deadline_window_qos_counts(10.0, 20.0)

    assert active["done"] is False
    assert first == {"eligible_packets": 2, "violated_packets": 1}
    assert adjacent == {"eligible_packets": 0, "violated_packets": 0}


def test_same_second_new_roi_and_performance_causes_one_full_assignment():
    env = Simulator.__new__(Simulator)
    env.sr_update_seconds = 1.0
    env.task_reassignment_trigger_mode = TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
    env.need_reassign = True
    env.search_release_reassignment_pending = False
    env.pending_assignment_events = [
        {"event": "new_roi_discovered", "time_seconds": 20.0, "roi_id": 3}
    ]
    observation = {
        "time_seconds": 20.0,
        "status": "complete",
        "required_seconds": 20,
        "available_seconds": 20,
        "previous": {},
        "recent": {},
        "observed_degradation_reasons": [
            "energy_efficiency_relative_drop"
        ],
    }
    trigger = {
        "event": "system_performance_degradation",
        "time_seconds": 20.0,
        "reasons": ["energy_efficiency_relative_drop"],
    }
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._observe_reassignment_performance = mock.Mock(
        return_value=observation
    )
    env._performance_trigger_from_observation = mock.Mock(
        return_value=trigger
    )
    env.assign_tasks = mock.Mock()
    env._try_sustained_com_reassignment = mock.Mock()

    assert env.prepare_next_movement_interval(20) is True

    env.assign_tasks.assert_called_once_with(
        trigger=trigger,
        performance_observation=observation,
    )
    env._try_sustained_com_reassignment.assert_not_called()


def test_new_roi_triggers_during_fresh_twenty_second_accumulation():
    env = Simulator.__new__(Simulator)
    env.sr_update_seconds = 1.0
    env.task_reassignment_trigger_mode = TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
    env.need_reassign = True
    env.search_release_reassignment_pending = False
    env.pending_assignment_events = [
        {"event": "new_roi_discovered", "time_seconds": 5.0, "roi_id": 1}
    ]
    env._performance_reassignment_samples = [object()] * 5
    env.performance_reassignment_history = []
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env.assign_tasks = mock.Mock()

    assert env.prepare_next_movement_interval(5) is True
    observation = env.performance_reassignment_history[-1]
    assert observation["status"] == "insufficient_history"
    env.assign_tasks.assert_called_once_with(
        performance_observation=observation
    )


def test_full_assignment_resets_windows_even_when_pairs_do_not_change():
    env = _performance_env()
    env.current_time = 20.0
    env.active_episode_index = 0
    env.num_UAV = 1
    env.multi_tasks = {0: []}
    env.pending_assignment_events = [
        {"event": "new_roi_discovered", "time_seconds": 20.0, "roi_id": 1}
    ]
    env.assignment_invocations = 0
    env.assignment_history = []
    env.task_list = []
    env.count_found_targets = lambda: 0
    env.observe_com_outage_state = mock.Mock()
    env.assignment_metadata = mock.Mock(return_value={})
    _record_seconds(env)
    assigner = SimpleNamespace(
        _snapshot_tasks=[],
        build_uav_tasks_from_assignment=mock.Mock(),
    )
    performance_observation = env._observe_reassignment_performance(20.0)

    env._commit_assignment(
        assigner,
        performance_observation=performance_observation,
        assignment_time_seconds=20.0,
    )

    assert env._performance_reassignment_samples == []
    assert env._last_full_assignment_time_seconds == pytest.approx(20.0)
    assert env.assignment_history[-1]["pair_changes"] == []
    event = env.assignment_history[-1]
    assert event["trigger_reasons"] == ["new_roi_discovered"]
    assert event["performance_windows"]["status"] == "complete"
    assert event["performance_windows"]["previous"][
        "start_time_seconds"
    ] == pytest.approx(0.0)
    assert event["performance_windows"]["recent"][
        "end_time_seconds"
    ] == pytest.approx(20.0)
    assert event["observed_performance_reasons"] == []


def test_legacy_outage_mode_remains_selectable():
    env = Simulator.__new__(Simulator)
    env.sr_update_seconds = 1.0
    env.task_reassignment_trigger_mode = (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )
    env.need_reassign = False
    env._performance_reassignment_samples = []
    env.performance_reassignment_history = []
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._try_sustained_com_reassignment = mock.Mock(return_value=True)
    env._assignment_packet_engine = object()

    assert env.prepare_next_movement_interval(1) is True
    observation = env.performance_reassignment_history[-1]
    env._try_sustained_com_reassignment.assert_called_once_with(
        1.0,
        packet_engine=env._assignment_packet_engine,
        performance_observation=observation,
    )


def test_assignment_log_records_changed_pairs_and_com_range_status():
    env = _performance_env()
    env.current_time = 20.0
    env.active_episode_index = 4
    env.num_UAV = 2
    env.multi_tasks = {
        0: [
            {"task_type": "FOV", "target_obj_id": 7},
            {"task_type": "COM", "target_obj_id": 3},
        ],
        1: [],
    }
    env.pending_assignment_events = []
    env.assignment_invocations = 0
    env.assignment_history = []
    env.task_list = []
    env.count_found_targets = lambda: 1
    env.is_s2u_in_range = lambda sr_id, uav_id: int(uav_id) == 1
    env.observe_com_outage_state = mock.Mock()
    env.assignment_metadata = mock.Mock(return_value={})

    def install_new_pairs():
        env.multi_tasks = {
            0: [],
            1: [
                {"task_type": "FOV", "target_obj_id": 7},
                {"task_type": "COM", "target_obj_id": 3},
            ],
        }

    assigner = SimpleNamespace(
        _snapshot_tasks=[],
        build_uav_tasks_from_assignment=install_new_pairs,
    )
    packet_engine = mock.Mock()

    env._commit_assignment(
        assigner,
        trigger={"event": "system_performance_degradation", "reasons": []},
        packet_engine=packet_engine,
        assignment_time_seconds=20.0,
    )

    changes = env.assignment_history[-1]["pair_changes"]
    assert changes[0] == {
        "task_type": "FOV",
        "target_id": 7,
        "old_uav_id": 0,
        "new_uav_id": 1,
    }
    assert changes[1] == {
        "task_type": "COM",
        "target_id": 3,
        "old_uav_id": 0,
        "new_uav_id": 1,
        "sr_id": 3,
        "old_uav_in_upload_range": False,
        "new_uav_in_upload_range": True,
    }
    packet_engine.synchronize_assignment_first_hops.assert_called_once_with(
        env, {3}
    )


def test_training_config_defaults_to_new_roi_only_and_keeps_legacy_modes():
    assert TrainingConfig(total_episodes=1).task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY
    )
    assert TrainingConfig(
        total_episodes=1,
        task_reassignment_trigger_mode="outage",
    ).task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )


def test_new_roi_only_observes_performance_without_using_it_as_trigger():
    env = _performance_env()
    env.task_reassignment_trigger_mode = TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY
    _record_seconds(
        env,
        previous_bits=100.0,
        recent_bits=80.0,
        previous_violated=5,
        recent_violated=9,
    )
    observation = env._observe_reassignment_performance(20.0)
    assert observation["observed_degradation_reasons"] == [
        "energy_efficiency_relative_drop",
        "delay_violation_rate_increase",
    ]
    assert env._performance_trigger_from_observation(observation) is None


def test_new_roi_only_boundary_does_not_assign_for_performance_or_outage():
    env = Simulator.__new__(Simulator)
    env.sr_update_seconds = 1.0
    env.task_reassignment_trigger_mode = TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY
    env.need_reassign = False
    env.search_release_reassignment_pending = False
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._observe_reassignment_performance = mock.Mock(
        return_value={
            "time_seconds": 20.0,
            "status": "complete",
            "observed_degradation_reasons": [
                "energy_efficiency_relative_drop",
                "delay_violation_rate_increase",
            ],
        }
    )
    env.assign_tasks = mock.Mock()
    env._try_sustained_com_reassignment = mock.Mock()

    assert env.prepare_next_movement_interval(20) is False
    env.assign_tasks.assert_not_called()
    env._try_sustained_com_reassignment.assert_not_called()


def test_evaluation_fingerprint_distinguishes_trigger_modes_reproducibly():
    manifest = generate_manifest("test", 20260817, 1, num_gt=4)
    point = {
        "point_id": "roi_4",
        "fixed_num_gt": 4,
        "overrides": {},
    }

    performance = _evaluation_config_fingerprint(
        "td3_dinkelbach",
        point,
        1,
        20260817,
        manifest,
        task_reassignment_trigger_mode=(
            TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
        ),
    )
    legacy = _evaluation_config_fingerprint(
        "td3_dinkelbach",
        point,
        1,
        20260817,
        manifest,
        task_reassignment_trigger_mode=(
            TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
        ),
    )

    assert performance != legacy
    assert performance == _evaluation_config_fingerprint(
        "td3_dinkelbach",
        point,
        1,
        20260817,
        manifest,
        task_reassignment_trigger_mode=(
            TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
        ),
    )


@pytest.mark.parametrize(
    ("recent_bits", "should_trigger"),
    [
        (207.0, True),  # exactly 2300/70 J -> 2070/70 J (10 percent)
        (208.0, False),  # less than a 10 percent decrease
        (206.0, True),  # more than a 10 percent decrease
    ],
)
def test_energy_efficiency_threshold_handles_floating_boundary(
    recent_bits, should_trigger
):
    env = _performance_env()
    _record_seconds(
        env,
        previous_bits=230.0,
        recent_bits=recent_bits,
        energy_j=7.0,
        eligible=0,
    )

    trigger = env._performance_reassignment_trigger(20.0)

    assert (trigger is not None) is should_trigger
    if should_trigger:
        assert trigger["reasons"] == ["energy_efficiency_relative_drop"]


def test_legacy_mode_observes_degradation_without_using_it_as_trigger():
    env = _performance_env()
    env.task_reassignment_trigger_mode = (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )
    _record_seconds(
        env,
        previous_bits=100.0,
        recent_bits=80.0,
        previous_violated=5,
        recent_violated=8,
    )

    observation = env._observe_reassignment_performance(20.0)

    assert observation["status"] == "complete"
    assert observation["observed_degradation_reasons"] == [
        "energy_efficiency_relative_drop",
        "delay_violation_rate_increase",
    ]
    assert env._performance_trigger_from_observation(observation) is None
    assert len(env._performance_reassignment_samples) == 20


def test_legacy_mode_assignment_records_observed_windows_separately():
    env = _performance_env()
    env.task_reassignment_trigger_mode = (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )
    env.current_time = 20.0
    env.active_episode_index = 0
    env.num_UAV = 1
    env.multi_tasks = {0: []}
    env.pending_assignment_events = []
    env.assignment_invocations = 0
    env.assignment_history = []
    env.task_list = []
    env.count_found_targets = lambda: 0
    env.observe_com_outage_state = mock.Mock()
    env.assignment_metadata = mock.Mock(return_value={})
    _record_seconds(env, previous_bits=100.0, recent_bits=80.0)
    observation = env._observe_reassignment_performance(20.0)

    env._commit_assignment(
        SimpleNamespace(
            _snapshot_tasks=[],
            build_uav_tasks_from_assignment=mock.Mock(),
        ),
        trigger={
            "event": "sustained_com_outage",
            "time_seconds": 20.0,
        },
        performance_observation=observation,
        assignment_time_seconds=20.0,
    )

    event = env.assignment_history[-1]
    assert event["trigger_reasons"] == ["sustained_com_outage"]
    assert event["observed_performance_reasons"] == [
        "energy_efficiency_relative_drop"
    ]
    assert event["performance_windows"]["status"] == "complete"
    assert event["performance_windows"]["previous"][
        "delivered_useful_bits"
    ] == pytest.approx(1000.0)
    assert event["performance_windows"]["recent"][
        "delivered_useful_bits"
    ] == pytest.approx(800.0)
    assert env._performance_reassignment_samples == []


def test_pre_field_resume_restores_legacy_mode_and_rejects_only_conflict():
    legacy = {"training_config": {"total_episodes": 3}}

    assert _restore_resume_task_reassignment_mode(legacy) == (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )
    assert _training_config_from_resolved(legacy).task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )
    assert _restore_resume_task_reassignment_mode(
        legacy, TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    ) == TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    with pytest.raises(RuntimeError, match="conflicts with the saved run"):
        _restore_resume_task_reassignment_mode(
            legacy, TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
        )


def test_evaluation_mode_is_runtime_selectable_for_same_checkpoint_identity():
    performance = _evaluation_config(
        10,
        500,
        20260817,
        task_reassignment_trigger_mode=TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
    )
    legacy = _evaluation_config(
        10,
        500,
        20260817,
        task_reassignment_trigger_mode=(
            TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
        ),
    )

    assert performance.random_seed == legacy.random_seed == 20260817
    assert performance.total_episodes == legacy.total_episodes == 10
    assert performance.episode_seconds == legacy.episode_seconds == 500
    assert performance.task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
    )
    assert legacy.task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )


def test_terminal_observation_completes_500_seconds_without_reassignment():
    env = Simulator.__new__(Simulator)
    env.uav_dict = {
        0: SimpleNamespace(x_u=1.0, y_u=2.0, z_u=100.0),
    }
    env.multi_tasks = {0: []}
    env.SR_teams = []
    env.gts = []
    env.GS_ID = 1
    env.GS_pos = (500.0, 500.0, 0.0)
    env.assignment_strategy = "k_km"
    env.assignment_invocations = 1
    env.task_reassignment_trigger_mode = TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
    env._last_full_assignment_time_seconds = 0.0
    env.assignment_history = []
    env.performance_reassignment_history = []
    env.com_reassignment_history = []
    env._performance_reassignment_samples = []
    env.need_reassign = False
    env.search_release_reassignment_pending = False
    env.count_found_targets = lambda: 0

    trajectory = [_trajectory_state(env, actual_time_seconds=0.0)]
    serialized_sizes = [len(json.dumps(trajectory[0], sort_keys=True))]
    for second in range(1, 501):
        env.record_reassignment_performance_interval(
            start_time_seconds=float(second - 1),
            end_time_seconds=float(second),
            delivered_useful_bits=(0.0 if second == 500 else 100.0),
            mobility_energy_j=10.0,
            deadline_eligible_packets=0,
            deadline_violated_packets=0,
        )
        if second == 500:
            env.observe_terminal_reassignment_performance(float(second))
        else:
            env._observe_reassignment_performance(float(second))
        state = _trajectory_state(env, actual_time_seconds=float(second))
        trajectory.append(state)
        metadata = state["assignment_metadata"]
        assert "performance_evaluation_history" not in metadata
        assert "assignment_history" not in metadata
        assert metadata["latest_performance_observation_index"] == second - 1
        serialized_sizes.append(len(json.dumps(state, sort_keys=True)))

    assert len(trajectory) == 501
    assert trajectory[0]["assignment_metadata"][
        "latest_performance_observation_index"
    ] is None
    terminal_index = trajectory[-1]["assignment_metadata"][
        "latest_performance_observation_index"
    ]
    assert terminal_index == 499
    assert env.performance_reassignment_history[terminal_index][
        "time_seconds"
    ] == pytest.approx(500.0)
    assert env.performance_reassignment_history[-2][
        "observed_degradation_reasons"
    ] == []
    assert env.performance_reassignment_history[-1][
        "observed_degradation_reasons"
    ] == ["energy_efficiency_relative_drop"]
    assert env.assignment_invocations == 1
    assert env.assignment_history == []
    # Only small integer-index growth remains; histories are stored separately.
    assert max(serialized_sizes) - min(serialized_sizes) < 100
    assert len(env.performance_reassignment_history) == 500


def _episode_with_assignment_events(episode, invocations):
    return {
        "episode": int(episode),
        "scenario_id": f"scenario-{episode}",
        "task_reassignment_trigger_mode": (
            TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
        ),
        "task_assignment_history": [
            {
                "invocation": int(invocation),
                "time_seconds": float(invocation),
                "discovered_roi_count": 4,
                "triggers": [
                    {
                        "event": "new_roi_discovered",
                        "time_seconds": float(invocation),
                    }
                ],
                "trigger_reasons": ["new_roi_discovered"],
                "performance_windows": {
                    "status": "complete",
                    "previous": {"start_time_seconds": 0.0},
                    "recent": {"end_time_seconds": 20.0},
                },
                "observed_performance_reasons": [],
                "pair_changes": [],
                "role_changes": [],
            }
            for invocation in invocations
        ],
    }


def test_training_event_jsonl_is_atomic_deduplicated_and_resume_reconciled(
    tmp_path,
):
    method = MethodSpec.parse("td3_dinkelbach")
    observer = _standard_training_episode_observer(tmp_path, method)
    observer(_episode_with_assignment_events(1, [1, 2]))
    observer(_episode_with_assignment_events(2, [1]))
    # Replaying a completed episode replaces its canonical rows, not appends.
    observer(_episode_with_assignment_events(2, [1]))
    observer(_episode_with_assignment_events(3, [1, 2, 3]))

    path = tmp_path / "task_reassignment_events.jsonl"
    before = _read_task_reassignment_events(path)
    assert [(row["episode"], row["assignment_invocation"]) for row in before] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (3, 1),
        (3, 2),
        (3, 3),
    ]
    assert before[0]["performance_windows"]["status"] == "complete"
    assert before[0]["pair_changes"] == []

    _reconcile_task_reassignment_events(tmp_path, 2)

    after = _read_task_reassignment_events(path)
    assert [(row["episode"], row["assignment_invocation"]) for row in after] == [
        (1, 1),
        (1, 2),
        (2, 1),
    ]


def test_training_event_jsonl_appends_and_recovers_interrupted_episode_tails(
    tmp_path,
):
    method = MethodSpec.parse("td3_dinkelbach")
    append_dir = tmp_path / "append"
    observer = _standard_training_episode_observer(append_dir, method)
    observer(_episode_with_assignment_events(1, [1, 2]))
    with mock.patch(
        "run_experiment._read_task_reassignment_events",
        side_effect=AssertionError("sequential append read the old JSONL"),
    ):
        observer(_episode_with_assignment_events(2, [1]))
    assert [
        (row["episode"], row["assignment_invocation"])
        for row in _read_task_reassignment_events(
            append_dir / "task_reassignment_events.jsonl"
        )
    ] == [(1, 1), (1, 2), (2, 1)]

    half_line_dir = tmp_path / "half-line"
    half_line_observer = _standard_training_episode_observer(
        half_line_dir, method
    )
    half_line_observer(_episode_with_assignment_events(1, [1]))
    half_line_path = half_line_dir / "task_reassignment_events.jsonl"
    with half_line_path.open("ab") as handle:
        handle.write(b'{"schema_version":"uav-hrl-task')
    half_line_observer(_episode_with_assignment_events(2, [1, 2]))
    assert [
        (row["episode"], row["assignment_invocation"])
        for row in _read_task_reassignment_events(half_line_path)
    ] == [(1, 1), (2, 1), (2, 2)]

    partial_dir = tmp_path / "partial-episode"
    partial_observer = _standard_training_episode_observer(partial_dir, method)
    partial_observer(_episode_with_assignment_events(1, [1]))
    partial_path = partial_dir / "task_reassignment_events.jsonl"
    partial_row = _task_reassignment_event_rows(
        _episode_with_assignment_events(2, [1])
    )[0]
    with partial_path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(partial_row) + "\n")
    partial_observer(_episode_with_assignment_events(2, [1, 2, 3]))
    assert [
        (row["episode"], row["assignment_invocation"])
        for row in _read_task_reassignment_events(partial_path)
    ] == [(1, 1), (2, 1), (2, 2), (2, 3)]


def test_resume_failure_preserves_events_then_success_reconciles_idempotently(
    tmp_path,
):
    method = MethodSpec.parse("td3_dinkelbach")
    observer = _standard_training_episode_observer(tmp_path, method)
    for episode in range(1, 76):
        observer(_episode_with_assignment_events(episode, [1]))
    path = tmp_path / "task_reassignment_events.jsonl"
    original = path.read_bytes()
    plan = SimpleNamespace(resume_episode=50)

    with mock.patch(
        "run_experiment.execute_resume_reconciliation",
        side_effect=RuntimeError("deliberate checkpoint restoration failure"),
    ) as execute:
        with pytest.raises(RuntimeError, match="deliberate checkpoint"):
            execute(plan)
    assert path.read_bytes() == original

    with mock.patch(
        "run_experiment.execute_resume_reconciliation",
        return_value={"resume_episode": 50},
    ) as execute:
        result = execute(plan)
    assert result == {"resume_episode": 50}
    assert path.read_bytes() == original

    resume_observer = _resume_training_episode_observer(tmp_path, method, 50)
    resume_observer(_episode_with_assignment_events(51, [1, 2]))
    assert max(
        row["episode"] for row in _read_task_reassignment_events(path)
    ) == 51
    with mock.patch(
        "run_experiment.execute_resume_reconciliation",
        return_value={"resume_episode": 50},
    ) as execute:
        execute(plan)
    retry_observer = _resume_training_episode_observer(tmp_path, method, 50)
    retry_observer(_episode_with_assignment_events(51, [1, 2]))
    rows = _read_task_reassignment_events(path)
    assert [(row["episode"], row["assignment_invocation"]) for row in rows[-3:]] == [
        (50, 1),
        (51, 1),
        (51, 2),
    ]
