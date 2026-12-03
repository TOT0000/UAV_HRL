import copy
import json
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import HRL_task_aware as hrl
from HRL_task_aware import (
    TrainingConfig,
    _trajectory_reassignment_histories,
    train,
)
from Packet_scheduler_v1 import PacketEngine
from Simulator import Simulator
from Task_assignment import Task
from centralized_movement import (
    apply_joint_movement_proposals,
    build_velocity_substep_proposals,
)
from rng_contract import NamedRNGStreams


class _Point:
    def __init__(self, position):
        self.position = tuple(map(float, position))

    def get_position(self):
        return self.position


class _GraphEnvironment:
    def __init__(self):
        self.num_UAV = 3
        self.GS_ID = 3
        self.GS_pos = (0.0, 0.0, 0.0)
        self.uav_dict = {
            0: _Point((700.0, 0.0, 0.0)),
            1: _Point((350.0, 0.0, 0.0)),
            2: _Point((100.0, 0.0, 0.0)),
        }
        self.masks = {
            0: np.asarray([True, True, False, False]),
            1: np.asarray([True, True, True, False]),
            2: np.asarray([False, True, True, True]),
        }
        self.current_time = 0.0
        self.source_uavs = set()
        self.multi_tasks = {uid: [] for uid in range(self.num_UAV)}
        self.SR_teams = []
        self.active_link_capacity_profiles_mbps = {}
        self.active_s2u_capacity_profiles_mbps = {}
        self.active_s2u_capacities = {}

    def get_routing_action_mask(self, sender):
        return self.masks[int(sender)].copy()

    def is_routing_link_in_range(self, sender, receiver):
        return bool(self.masks[int(sender)][int(receiver)])

    def allocate_active_link_capacities(self, proposed_links, s2u_links=None):
        del s2u_links
        links = {
            (int(sender), int(receiver)): 0.00008
            for sender, receiver in proposed_links.items()
            if int(sender) != int(receiver)
        }
        self.active_link_capacity_profiles_mbps = {
            link: np.full(50, capacity, dtype=float)
            for link, capacity in links.items()
        }
        return links, {link: 10e6 for link in links}


def test_gs_reachability_removes_backward_and_locked_dead_end_candidates():
    env = _GraphEnvironment()
    engine = PacketEngine(3)

    masks = engine.get_gs_reachable_action_masks(env)
    assert masks[0].tolist() == [True, True, False, False]
    assert masks[1].tolist() == [False, True, True, False]
    assert masks[2].tolist() == [False, False, True, True]

    # UAV 1 is locked to the physically present but backward edge 1->0.
    # It cannot reach the GS, therefore upstream 0->1 is removed as well.
    packet = engine.create_packet(1, "COM", 100.0, generation_time=0.0)
    packet["hop_receiver"] = 0
    packet["rem_bits"] = 40.0
    masks = engine.get_gs_reachable_action_masks(env)
    assert masks[1].tolist() == [False, True, False, False]
    assert masks[0].tolist() == [True, False, False, False]
    assert packet["hop_receiver"] == 0
    assert packet["rem_bits"] == pytest.approx(40.0)


def test_partial_u2u_hop_pauses_when_progress_edge_fails_then_resumes():
    env = _GraphEnvironment()
    engine = PacketEngine(3, task_deadlines_seconds={"COM": 2.0})
    packet = engine.create_packet(0, "COM", 100.0, generation_time=0.0)

    masks = engine.get_gs_reachable_action_masks(env)
    engine.serve_event_driven_slot(
        env,
        {0: 1, 1: 1, 2: 2},
        0.0,
        observed_hol_by_sender={0: packet, 1: None, 2: None},
        observed_backlog_bits_by_sender={0: 100.0, 1: 0.0, 2: 0.0},
        effective_masks_by_sender=masks,
    )
    progress = packet["hop_bits_sent"]
    remaining = packet["rem_bits"]
    assert 0.0 < progress < 100.0
    assert packet["hop_receiver"] == 1

    env.uav_dict[1].position = (800.0, 0.0, 0.0)
    masks = engine.get_gs_reachable_action_masks(env)
    assert masks[0].tolist() == [True, False, False, False]
    engine.serve_event_driven_slot(
        env,
        {0: 0, 1: 1, 2: 2},
        0.25,
        observed_hol_by_sender={0: packet, 1: None, 2: None},
        observed_backlog_bits_by_sender={0: remaining, 1: 0.0, 2: 0.0},
        effective_masks_by_sender=masks,
    )
    assert packet["hop_receiver"] == 1
    assert packet["hop_bits_sent"] == pytest.approx(progress)
    assert packet["rem_bits"] == pytest.approx(remaining)

    env.uav_dict[1].position = (350.0, 0.0, 0.0)
    masks = engine.get_gs_reachable_action_masks(env)
    assert masks[0][1]
    engine.serve_event_driven_slot(
        env,
        {0: 1, 1: 1, 2: 2},
        0.5,
        observed_hol_by_sender={0: packet, 1: None, 2: None},
        observed_backlog_bits_by_sender={0: remaining, 1: 0.0, 2: 0.0},
        effective_masks_by_sender=masks,
    )
    assert packet["hop_bits_sent"] > progress or packet["hops"] > 0


def test_assignment_first_hop_change_restarts_partial_packet_without_new_identity():
    engine = PacketEngine(2, task_deadlines_seconds={"COM": 0.5})
    env = SimpleNamespace(
        GS_ID=2,
        multi_tasks={
            0: [{"task_type": "COM", "target_obj_id": 0}],
            1: [],
        },
        is_s2g_in_range=lambda _sr_id: False,
    )
    packet = engine.create_sr_packet(0, 1_000.0, generation_time=2.0)
    engine.synchronize_sr_first_hop(env, 0, packet)
    packet_id = packet["id"]
    deadline = packet["deadline_abs"]
    packet["s2u_bits_sent"] = 250.0
    packet["rem_bits"] = 750.0
    packet["violation_counted"] = True

    env.multi_tasks = {
        0: [],
        1: [{"task_type": "COM", "target_obj_id": 0}],
    }
    engine.synchronize_assignment_first_hops(env, {0})

    assert packet["id"] == packet_id
    assert packet["generation_time"] == pytest.approx(2.0)
    assert packet["deadline_abs"] == pytest.approx(deadline)
    assert packet["violation_counted"] is True
    assert packet["sr_first_hop_receiver"] == 1
    assert packet["s2u_bits_sent"] == 0.0
    assert packet["rem_bits"] == pytest.approx(1_000.0)
    assert packet["sr_first_hop_retransmitted_bits"] == pytest.approx(250.0)


def _reassignment_fixture(*, reconnect=True):
    env = Simulator.__new__(Simulator)
    sr = SimpleNamespace(id=0)
    fov_target = SimpleNamespace(id=0)
    com_task = Task(0, "COM", sr, 0)
    fov_task = Task(1, "FOV", fov_target, 0)
    env.multi_tasks = {
        0: [],
        1: [{"task_type": "COM", "target_obj_id": 0}],
        2: [],
        3: [],
    }
    env._com_outage_since_by_pair = {}
    env.com_reassignment_history = []
    env.assignment_rng = np.random.default_rng(7)
    env.assignment_trial_rng = np.random.default_rng(8)
    env._com_outage_observation_count = 0
    env._com_reassignment_trial_count = 0
    env._last_com_reassignment_evaluation_time_seconds = None
    env._last_com_outage_observation_time_seconds = None
    env._last_com_outage_observation_source = None
    env.visited_bitmap = np.zeros((1, 1), dtype=bool)
    env._search_phase_over = True
    env.search_coverage_threshold = 0.99
    env.reserved_search_uav_ids = ()
    env.permanent_gs_gateway_uav_id = 99
    env.get_available_uav_ids = lambda: [0, 1, 2, 3]
    env.is_s2g_in_range = lambda _sr_id: False

    def in_range(_sr_id, uav_id):
        return int(uav_id) == 2 and reconnect

    env.is_s2u_in_range = in_range
    candidate_receiver = 2 if reconnect else 3
    candidate = SimpleNamespace(
        _snapshot_tasks=[com_task, fov_task],
        assignments={
            0: [],
            1: [],
            candidate_receiver: [(0, "COM", 1.0), (1, "FOV", 1.0)],
        },
    )
    env._build_assignment_candidate = mock.Mock(return_value=candidate)
    env._commit_assignment = mock.Mock(return_value={0})
    return env, candidate


def test_sustained_outage_starts_at_assignment_time_and_commits_full_candidate():
    env, candidate = _reassignment_fixture(reconnect=True)
    env._refresh_com_outage_tracking(0.0)
    assert env._com_outage_since_by_pair == {(0, 1): 0.0}
    assert not env._try_sustained_com_reassignment(0.999)
    assert env._try_sustained_com_reassignment(1.0)
    env._commit_assignment.assert_called_once()
    assert env._commit_assignment.call_args.args[0] is candidate
    assert env.com_reassignment_history[-1]["accepted"] is True


def test_rejected_outage_trial_keeps_assignment_and_retries_later():
    env, _candidate = _reassignment_fixture(reconnect=False)
    original = env._assigned_com_by_sr()
    samples = [{"end_time_seconds": float(index + 1)} for index in range(20)]
    env._performance_reassignment_samples = samples
    env._refresh_com_outage_tracking(0.0)
    assert not env._try_sustained_com_reassignment(
        1.0,
        performance_observation={"status": "complete"},
    )
    assert env._assigned_com_by_sr() == original
    assert env._performance_reassignment_samples is samples
    env._commit_assignment.assert_not_called()


def test_rejected_outage_trial_is_exported_once_with_snapshot_index(tmp_path):
    env, candidate = _reassignment_fixture(reconnect=True)
    second_sr = SimpleNamespace(id=1)
    second_com_task = Task(2, "COM", second_sr, 1)
    env.multi_tasks[0] = [{"task_type": "COM", "target_obj_id": 1}]
    candidate._snapshot_tasks.append(second_com_task)
    candidate.assignments.setdefault(3, []).append((2, "COM", 1.0))
    env.is_s2u_in_range = lambda sr_id, uav_id: (
        (int(sr_id), int(uav_id)) in {(0, 2), (1, 0)}
    )
    env.assignment_strategy = "k_km"
    env.assignment_invocations = 4
    env.task_reassignment_trigger_mode = "sustained_com_outage"
    env._last_full_assignment_time_seconds = 0.0
    env.assignment_history = []
    env.performance_reassignment_history = []
    env.need_reassign = False
    env.search_release_reassignment_pending = False
    env.count_found_targets = lambda: 1
    samples = [{"end_time_seconds": float(index + 1)} for index in range(20)]
    env._performance_reassignment_samples = samples
    before = env.trajectory_assignment_state()

    env._refresh_com_outage_tracking(0.0)
    assert not env._try_sustained_com_reassignment(
        1.0,
        performance_observation={"status": "complete"},
    )
    after = env.trajectory_assignment_state()
    artifact = {
        "trajectory_history": [
            {"actual_time_seconds": 0.0, "assignment_metadata": before},
            {"actual_time_seconds": 1.0, "assignment_metadata": after},
        ],
        **_trajectory_reassignment_histories(env),
    }
    output = tmp_path / "trajectory_artifacts.json"
    output.write_text(json.dumps([artifact]), encoding="utf-8")
    restored = json.loads(output.read_text(encoding="utf-8"))[0]

    assert restored["trajectory_history"][0]["assignment_metadata"][
        "latest_com_reassignment_evaluation_index"
    ] is None
    assert restored["trajectory_history"][1]["assignment_metadata"][
        "latest_com_reassignment_evaluation_index"
    ] == 0
    attempt = restored["com_reassignment_history"][0]
    assert attempt == {
        "time_seconds": 1.0,
        "threshold_pairs": [[0, 1]],
        "complete_assignment": True,
        "threshold_pair_reconnected": True,
        "previously_connected_pairs_preserved": False,
        "accepted": False,
    }
    assert restored["task_assignment_history"] == []
    assert env.assignment_invocations == 4
    assert env._performance_reassignment_samples is samples


def test_normal_assignment_boundary_defers_outage_trial():
    env = Simulator.__new__(Simulator)
    env.sr_update_seconds = 1.0
    env.need_reassign = True
    env.search_release_reassignment_pending = False
    env.advance_sr_teams = mock.Mock()
    env.update_sr_direct_states = mock.Mock()
    env.advance_channel_boundary = mock.Mock()
    env.observe_com_outage_state = mock.Mock()
    env.assign_tasks = mock.Mock()
    env._try_sustained_com_reassignment = mock.Mock(return_value=True)

    env._assignment_packet_engine = object()
    assert env.prepare_next_movement_interval(4) is True
    env.observe_com_outage_state.assert_called_once_with(
        4.0, observation_source="sr_position_boundary"
    )
    env.assign_tasks.assert_called_once()
    env._try_sustained_com_reassignment.assert_not_called()


def _position_update_outage_environment():
    env = Simulator(num_UAV=16, rng_streams=NamedRNGStreams(701))
    env.num_GT = 2
    env.reset_environment()
    env._search_phase_over = True
    sr = env.SR_teams[0]
    sr.assigned_gt_id = 0
    gs = np.asarray(env.GS_pos, dtype=float)
    sr.x, sr.y, sr.z = float(gs[0] - 200.0), float(gs[1]), 0.0
    horizontal = math.sqrt(401.0**2 - 100.0**2)
    uav = env.uav_dict[1]
    uav.x_u, uav.y_u, uav.z_u = (
        float(sr.x + horizontal),
        float(sr.y),
        100.0,
    )
    env.multi_tasks = {uid: [] for uid in range(env.num_UAV)}
    env.multi_tasks[1] = [{"task_type": "COM", "target_obj_id": 0}]
    env._com_outage_since_by_pair = {}
    env.observe_com_outage_state(0.0, observation_source="assignment_commit")
    assert env._com_outage_since_by_pair == {(0, 1): 0.0}
    return env


def _apply_uav_substep(env, *, speed, heading, time_seconds):
    commands = np.zeros((env.num_UAV, 3), dtype=float)
    commands[1] = [
        float(speed) * math.cos(float(heading)),
        float(speed) * math.sin(float(heading)),
        0.0,
    ]
    proposals = build_velocity_substep_proposals(env, commands, 0.25)
    apply_joint_movement_proposals(
        env,
        proposals,
        step_time=0.25,
        observation_time_seconds=float(time_seconds),
    )


def test_quarter_second_position_updates_reset_continuous_outage_timer():
    env = _position_update_outage_environment()

    _apply_uav_substep(env, speed=10.0, heading=math.pi, time_seconds=0.25)
    assert env._com_outage_since_by_pair == {}
    _apply_uav_substep(env, speed=0.0, heading=0.0, time_seconds=0.5)
    _apply_uav_substep(env, speed=0.0, heading=0.0, time_seconds=0.75)
    _apply_uav_substep(env, speed=10.0, heading=0.0, time_seconds=1.0)

    assert env._com_outage_since_by_pair == {(0, 1): 1.0}
    for time_seconds in (1.25, 1.5, 1.75):
        _apply_uav_substep(
            env, speed=0.0, heading=0.0, time_seconds=time_seconds
        )
        assert env._com_outage_pairs_ready_for_trial(time_seconds) == set()
    _apply_uav_substep(env, speed=0.0, heading=0.0, time_seconds=2.0)
    assert env._com_outage_pairs_ready_for_trial(2.0) == {(0, 1)}
    metadata = env.assignment_metadata()["sustained_com_outage_reassignment"]
    assert metadata["outage_observation_interval_seconds"] == pytest.approx(0.25)
    assert metadata["assignment_trial_interval_seconds"] == pytest.approx(1.0)


def _run_formal_routing_loop_outage_case(
    slot_positions, *, force_rejected_candidate=False
):
    environments = []
    boundary_records = []
    observation_times = []
    routing_times = []
    timer_after_substeps = []
    original_initial = Simulator.prepare_initial_movement_interval
    original_next = Simulator.prepare_next_movement_interval
    original_apply = apply_joint_movement_proposals
    original_run_routing_slot = hrl._run_routing_slot

    def configure_initial_interval(env):
        original_initial(env)
        environments.append(env)
        env._search_phase_over = True
        env.visited_bitmap[:] = True
        env.need_reassign = False
        env.search_release_reassignment_pending = False
        sr = env.SR_teams[0]
        sr.x, sr.y, sr.z = 500.0, 500.0, 0.0
        sr.assigned_gt_id = 0
        env.advance_sr_teams = lambda observation_time_seconds=None: None
        in_range_x = sr.x + math.sqrt(399.0**2 - 100.0**2)
        env.uav_dict[1].x_u = float(in_range_x)
        env.uav_dict[1].y_u = float(sr.y)
        env.uav_dict[1].z_u = 100.0
        env.uav_dict[2].x_u = float(sr.x)
        env.uav_dict[2].y_u = float(sr.y)
        env.uav_dict[2].z_u = 100.0
        env.task_list = [Task(0, "COM", sr, 0)]
        env.multi_tasks = {uid: [] for uid in range(env.num_UAV)}
        env.multi_tasks[1] = [
            {
                "task_type": "COM",
                "target_id": 0,
                "target_obj_id": 0,
                "target_pos": sr.get_position(),
            }
        ]
        env._com_outage_since_by_pair = {}
        env.observe_com_outage_state(
            0.0, observation_source="assignment_commit"
        )
        if force_rejected_candidate:
            env._candidate_assignment_is_complete = lambda _candidate: False
        assert env._com_outage_since_by_pair == {}

    apply_count = 0

    def apply_formal_substep(
        env, proposals, step_time=1.0, *, observation_time_seconds=None
    ):
        nonlocal apply_count
        observation_times.append(observation_time_seconds)
        if apply_count < len(slot_positions):
            sr = env.SR_teams[0]
            distance = float(slot_positions[apply_count])
            horizontal = math.sqrt(distance**2 - 100.0**2)
            proposals[1]["new_position"] = (
                float(sr.x + horizontal),
                float(sr.y),
                100.0,
            )
        apply_count += 1
        energies = original_apply(
            env,
            proposals,
            step_time=step_time,
            observation_time_seconds=observation_time_seconds,
        )
        timer_after_substeps.append(dict(env._com_outage_since_by_pair))
        return energies

    def record_first_boundary(env, next_interval_index):
        before = dict(env._com_outage_since_by_pair)
        normal_assignment_pending = bool(env.need_reassign)
        trial_count_before = int(env._com_reassignment_trial_count)
        assignment_count_before = int(env.assignment_invocations)
        performance_sample_count_before = len(
            env._performance_reassignment_samples
        )
        result = original_next(env, next_interval_index)
        if int(next_interval_index) == 1:
            boundary_records.append(
                {
                    "timer_before_boundary": before,
                    "normal_assignment_pending": normal_assignment_pending,
                    "trial_count_delta": int(env._com_reassignment_trial_count)
                    - trial_count_before,
                    "assignment_count_before": assignment_count_before,
                    "assignment_count_after": int(env.assignment_invocations),
                    "performance_sample_count_before": (
                        performance_sample_count_before
                    ),
                    "performance_sample_count_after": len(
                        env._performance_reassignment_samples
                    ),
                    "history": copy.deepcopy(env.com_reassignment_history),
                    "result": bool(result),
                }
            )
        return result

    def record_routing_time(*args, **kwargs):
        routing_times.append(float(kwargs["current_time"]))
        return original_run_routing_slot(*args, **kwargs)

    config = TrainingConfig(
        total_episodes=1,
        mode="custom",
        episode_seconds=2,
        warmup_joint_transitions=10_000,
        routing_warmup_transitions=10_000,
        batch_size=256,
        enable_model_checkpoints=False,
        enable_full_resume=False,
        enable_plots=False,
        enable_csv=False,
        random_seed=977,
        task_reassignment_trigger_mode="sustained_com_outage",
    )
    with (
        mock.patch.object(
            Simulator,
            "prepare_initial_movement_interval",
            new=configure_initial_interval,
        ),
        mock.patch.object(
            Simulator,
            "prepare_next_movement_interval",
            new=record_first_boundary,
        ),
        mock.patch.object(
            hrl,
            "apply_joint_movement_proposals",
            new=apply_formal_substep,
        ),
        mock.patch.object(
            hrl,
            "_run_routing_slot",
            new=record_routing_time,
        ),
    ):
        if force_rejected_candidate:
            training_result = train(
                config,
                method_spec=hrl.MethodSpec.parse(
                    "kkm_random_action_random_routing"
                ),
                evaluation=True,
                trajectory_snapshot_times=(1.0,),
                trajectory_target_uav_id=0,
            )
        else:
            training_result = train(config)

    assert len(environments) == 1
    assert len(boundary_records) == 1
    return (
        observation_times,
        routing_times,
        timer_after_substeps,
        boundary_records[0],
        training_result,
    )


def test_formal_routing_loop_starts_outage_at_slot_start_and_trials_at_one_second():
    observation_times, routing_times, timers, boundary, _result = (
        _run_formal_routing_loop_outage_case(
            [401.0, 401.0, 401.0, 401.0]
        )
    )

    assert observation_times[:4] == pytest.approx([0.0, 0.25, 0.5, 0.75])
    assert routing_times[:4] == pytest.approx(observation_times[:4])
    assert timers[:4] == [
        {(0, 1): 0.0},
        {(0, 1): 0.0},
        {(0, 1): 0.0},
        {(0, 1): 0.0},
    ]
    assert boundary["timer_before_boundary"] == {(0, 1): 0.0}
    assert boundary["normal_assignment_pending"] is False
    assert boundary["trial_count_delta"] == 1
    assert boundary["history"][-1]["time_seconds"] == pytest.approx(1.0)
    assert boundary["history"][-1]["threshold_pairs"] == [[0, 1]]


def test_formal_rejected_outage_trial_round_trips_through_trajectory_file(
    tmp_path,
):
    _times, _routing, _timers, boundary, result = (
        _run_formal_routing_loop_outage_case(
            [401.0, 401.0, 401.0, 401.0],
            force_rejected_candidate=True,
        )
    )
    assert boundary["trial_count_delta"] == 1
    assert boundary["history"][-1]["complete_assignment"] is False
    assert boundary["history"][-1]["accepted"] is False
    assert boundary["assignment_count_after"] == boundary[
        "assignment_count_before"
    ]
    assert boundary["performance_sample_count_after"] == boundary[
        "performance_sample_count_before"
    ]

    output = tmp_path / "trajectory_artifacts.json"
    output.write_text(
        json.dumps(result["trajectory_artifacts"]), encoding="utf-8"
    )
    artifact = json.loads(output.read_text(encoding="utf-8"))[0]
    assert len(artifact["com_reassignment_history"]) == 1
    assert artifact["com_reassignment_history"][0]["accepted"] is False
    assert len(artifact["task_assignment_history"]) == boundary[
        "assignment_count_after"
    ]
    state_at_one = next(
        state
        for state in artifact["trajectory_history"]
        if state["actual_time_seconds"] == pytest.approx(1.0)
    )
    assert state_at_one["assignment_metadata"][
        "latest_com_reassignment_evaluation_index"
    ] == 0
    terminal_state = artifact["trajectory_history"][-1]
    terminal_performance_index = terminal_state["assignment_metadata"][
        "latest_performance_observation_index"
    ]
    assert terminal_state["actual_time_seconds"] == pytest.approx(2.0)
    assert artifact["performance_reassignment_history"][
        terminal_performance_index
    ]["time_seconds"] == pytest.approx(2.0)


def test_formal_routing_loop_restarts_timer_after_connectivity_recovers():
    observation_times, routing_times, timers, boundary, _result = (
        _run_formal_routing_loop_outage_case(
            [401.0, 399.0, 401.0, 401.0]
        )
    )

    assert observation_times[:4] == pytest.approx([0.0, 0.25, 0.5, 0.75])
    assert routing_times[:4] == pytest.approx(observation_times[:4])
    assert timers[:4] == [
        {(0, 1): 0.0},
        {},
        {(0, 1): 0.5},
        {(0, 1): 0.5},
    ]
    assert boundary["timer_before_boundary"] == {(0, 1): 0.5}
    assert boundary["normal_assignment_pending"] is False
    assert boundary["trial_count_delta"] == 0
    assert boundary["history"] == []


def _run_two_rejected_random_trials(seed):
    env = Simulator(num_UAV=16, rng_streams=NamedRNGStreams(seed))
    env.num_GT = 2
    env.reset_environment()
    env.assignment_strategy = "random_one_to_one"
    env.assignment_rounds = 2
    env._search_phase_over = True
    gt = env.gts[0]
    gt.is_found = True
    sr = env.SR_teams[0]
    sr.assigned_gt_id = 0
    gs = np.asarray(env.GS_pos, dtype=float)
    sr.x, sr.y, sr.z = float(gs[0] - 200.0), float(gs[1]), 0.0
    env.uav_dict[1].x_u, env.uav_dict[1].y_u, env.uav_dict[1].z_u = (
        float(sr.x + 500.0),
        float(sr.y),
        100.0,
    )
    env.uav_dict[2].x_u, env.uav_dict[2].y_u, env.uav_dict[2].z_u = (
        float(sr.x),
        float(sr.y),
        100.0,
    )
    env.task_list = [
        Task(0, "FOV", gt, 0),
        Task(1, "COM", sr, 0),
    ]
    env.multi_tasks = {uid: [] for uid in range(env.num_UAV)}
    env.multi_tasks[1] = [{"task_type": "COM", "target_obj_id": 0}]
    env._com_outage_since_by_pair = {(0, 1): 0.0}
    original_assignment = copy.deepcopy(env.multi_tasks)
    general_before = copy.deepcopy(env.assignment_rng.bit_generator.state)
    trial_states = [copy.deepcopy(env.assignment_trial_rng.bit_generator.state)]
    candidates = []
    original_builder = env._build_assignment_candidate

    def record_candidate(*, reassignment_trial=False):
        candidate = original_builder(reassignment_trial=reassignment_trial)
        candidates.append(copy.deepcopy(candidate.assignments))
        return candidate

    with (
        mock.patch.object(
            env, "_build_assignment_candidate", side_effect=record_candidate
        ),
        mock.patch.object(
            env, "_candidate_assignment_is_complete", return_value=False
        ),
    ):
        assert not env._try_sustained_com_reassignment(1.0)
        trial_states.append(copy.deepcopy(env.assignment_trial_rng.bit_generator.state))
        assert not env._try_sustained_com_reassignment(2.0)
        trial_states.append(copy.deepcopy(env.assignment_trial_rng.bit_generator.state))

    assert env.multi_tasks == original_assignment
    assert env.assignment_rng.bit_generator.state == general_before
    assert trial_states[0] != trial_states[1]
    assert trial_states[1] != trial_states[2]
    return candidates, trial_states


def test_rejected_random_trials_advance_only_reproducible_trial_rng():
    first_candidates, first_states = _run_two_rejected_random_trials(811)
    second_candidates, second_states = _run_two_rejected_random_trials(811)

    assert first_candidates == second_candidates
    assert first_states == second_states
