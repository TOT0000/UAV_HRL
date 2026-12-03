from types import SimpleNamespace
from unittest import mock

import pytest

from Packet_scheduler_v1 import PacketEngine
from Simulator import Simulator
from HRL_task_aware import TrainingConfig
from experiment_config import (
    TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
    TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
)
from paper_evaluation import _evaluation_config_fingerprint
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
):
    for second in range(20):
        recent = second >= 10
        env.record_reassignment_performance_interval(
            start_time_seconds=second,
            end_time_seconds=second + 1,
            delivered_useful_bits=recent_bits if recent else previous_bits,
            mobility_energy_j=10.0,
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
    trigger = {
        "event": "system_performance_degradation",
        "time_seconds": 20.0,
        "reasons": ["energy_efficiency_relative_drop"],
        "windows": {"previous": {}, "recent": {}},
    }
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._performance_reassignment_trigger = mock.Mock(return_value=trigger)
    env.assign_tasks = mock.Mock()
    env._try_sustained_com_reassignment = mock.Mock()

    assert env.prepare_next_movement_interval(20) is True

    env.assign_tasks.assert_called_once_with(trigger=trigger)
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
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._performance_reassignment_trigger = mock.Mock(return_value=None)
    env.assign_tasks = mock.Mock()

    assert env.prepare_next_movement_interval(5) is True
    env.assign_tasks.assert_called_once_with()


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

    env._commit_assignment(
        assigner,
        trigger={
            "event": "system_performance_degradation",
            "time_seconds": 20.0,
            "reasons": ["delay_violation_rate_increase"],
            "windows": {"previous": {}, "recent": {}},
        },
        assignment_time_seconds=20.0,
    )

    assert env._performance_reassignment_samples == []
    assert env._last_full_assignment_time_seconds == pytest.approx(20.0)
    assert env.assignment_history[-1]["pair_changes"] == []
    assert env.assignment_history[-1]["trigger_reasons"] == [
        "new_roi_discovered",
        "delay_violation_rate_increase",
    ]


def test_legacy_outage_mode_remains_selectable():
    env = Simulator.__new__(Simulator)
    env.sr_update_seconds = 1.0
    env.task_reassignment_trigger_mode = (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )
    env.need_reassign = False
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env._performance_reassignment_trigger = mock.Mock(return_value=None)
    env._try_sustained_com_reassignment = mock.Mock(return_value=True)
    env._assignment_packet_engine = object()

    assert env.prepare_next_movement_interval(1) is True
    env._try_sustained_com_reassignment.assert_called_once()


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


def test_training_config_defaults_to_performance_and_keeps_legacy_mode():
    assert TrainingConfig(total_episodes=1).task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
    )
    assert TrainingConfig(
        total_episodes=1,
        task_reassignment_trigger_mode="outage",
    ).task_reassignment_trigger_mode == (
        TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    )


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
