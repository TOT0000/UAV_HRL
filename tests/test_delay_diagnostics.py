import csv
import json
from types import SimpleNamespace

import numpy as np

from delay_diagnostics import (
    DelayDiagnosticEpisodeCollector,
    DelayDiagnosticRunWriter,
)
from Packet_scheduler_v1 import PacketEngine


class DiagnosticEnv:
    def __init__(self):
        self.num_UAV = 3
        self.GS_ID = 3
        self.GS_pos = np.array((0.0, 0.0, 0.0))
        self.positions = {
            0: np.array((100.0, 0.0, 0.0)),
            1: np.array((200.0, 0.0, 0.0)),
            2: np.array((300.0, 0.0, 0.0)),
        }
        self.uav_dict = {
            uid: SimpleNamespace(get_position=lambda uid=uid: self.positions[uid])
            for uid in range(3)
        }
        self.masks = {
            uid: np.eye(4, dtype=bool)[uid] for uid in range(3)
        }
        self.current_time = 0.0
        self.B_tot = 10e6
        self.SR_teams = []
        self.source_uavs = set()
        self.multi_tasks = {uid: [] for uid in range(3)}
        self.active_link_capacity_profiles_mbps = {}
        self.active_s2u_capacity_profiles_mbps = {}
        self.active_s2g_capacity_profiles_mbps = {}

    def get_routing_action_mask(self, sender):
        return self.masks[int(sender)].copy()

    def is_routing_link_in_range(self, sender, receiver):
        return bool(self.masks[int(sender)][int(receiver)])

    def allocate_active_link_capacities(
        self, proposed_links, s2u_links=None, s2g_links=None
    ):
        del s2u_links, s2g_links
        profile = np.full(50, 0.1, dtype=float)
        links = {
            (int(sender), int(receiver)): profile.copy()
            for sender, receiver in dict(proposed_links).items()
            if int(sender) != int(receiver)
        }
        self.active_link_capacity_profiles_mbps = links
        self.active_s2u_capacity_profiles_mbps = {}
        self.active_s2g_capacity_profiles_mbps = {}
        return (
            {link: 0.1 for link in links},
            {link: self.B_tot for link in links},
        )


def _slot(collector, engine, env, now=0.0, actions=None, selection=None):
    physical = {uid: env.get_routing_action_mask(uid) for uid in range(3)}
    applied = {uid: physical[uid].copy() for uid in range(3)}
    selection = applied if selection is None else selection
    actions = {uid: uid for uid in range(3)} if actions is None else actions
    collector.observe_slot_selection(
        env=env,
        packet_engine=engine,
        current_time=now,
        slot_index=int(round(now / 0.25)),
        physical_masks=physical,
        effective_masks=applied,
        applied_effective_masks=applied,
        selection_masks=selection,
        selected_actions=actions,
        selection_context={},
    )


def _finish(collector, engine, env, end=1.0):
    metrics = engine.finalize_episode(end)
    return collector.finish(
        packet_engine=engine,
        env=env,
        end_time=end,
        packet_metrics=metrics,
    )


def test_partial_lock_out_of_range_exposes_and_violates_packet_behind():
    env = DiagnosticEnv()
    collector = DelayDiagnosticEpisodeCollector("scenario-a", 0, "gs_reachable", 3)
    engine = PacketEngine(3, delay_diagnostic_observer=collector)
    head = engine.create_packet(0, "COM", 100.0, 0.0)
    behind = engine.create_packet(0, "FOV", 100.0, 0.0)
    head["hop_receiver"] = 1
    head["hop_bits_sent"] = 25.0
    head["rem_bits"] = 75.0
    env.masks[0] = np.array((True, False, False, False))
    _slot(collector, engine, env)
    collector.observe_held_action_packet(
        {
            "packet_id": head["id"],
            "sender_uav_id": 0,
            "observation_time_seconds": 0.0,
        },
        packet_engine=engine,
        env=env,
    )
    engine._mark_deadline_violation(behind, 0.2, sender=0)
    engine._mark_deadline_violation(head, 0.2, sender=0)
    payload = _finish(collector, engine, env, 0.25)
    by_id = {row["packet_id"]: row for row in payload["violated_packets"]}
    assert by_id[head["id"]][
        "direct_locked_receiver_out_of_range_before_violation"
    ]
    assert by_id[behind["id"]][
        "behind_locked_receiver_out_of_range_hol_at_violation"
    ]
    assert by_id[behind["id"]]["pre_deadline_blocked_exposure_seconds"] == 0.015
    event = payload["blocking_events"][0]
    assert event["downstream_violated_fov_count"] == 1
    assert event["hol_violated_during_event"]


def test_queue_connectivity_loss_is_distinct_from_initially_unreachable():
    env = DiagnosticEnv()
    env.masks[0] = np.array((True, False, False, True))
    collector = DelayDiagnosticEpisodeCollector("lost", 0, "gs_reachable", 3)
    engine = PacketEngine(3, delay_diagnostic_observer=collector)
    packet = engine.create_packet(0, "COM", 100.0, 0.0)
    _slot(collector, engine, env, 0.0)
    env.masks[0] = np.array((True, False, False, False))
    _slot(collector, engine, env, 0.25)
    engine._mark_deadline_violation(packet, 0.3, sender=0)
    row = _finish(collector, engine, env)["violated_packets"][0]
    assert row["lost_mode_route_while_queued_before_violation"]

    env2 = DiagnosticEnv()
    collector2 = DelayDiagnosticEpisodeCollector("initially-down", 0, "gs_reachable", 3)
    engine2 = PacketEngine(3, delay_diagnostic_observer=collector2)
    packet2 = engine2.create_packet(0, "COM", 100.0, 0.0)
    _slot(collector2, engine2, env2, 0.0)
    engine2._mark_deadline_violation(packet2, 0.3, sender=0)
    row2 = _finish(collector2, engine2, env2)["violated_packets"][0]
    assert not row2["lost_mode_route_while_queued_before_violation"]


def test_physical_detour_is_mode_excluded_only_for_gs_reachable():
    env = DiagnosticEnv()
    env.masks[0] = np.array((True, True, False, False))
    env.masks[1] = np.array((False, True, False, True))
    strict = DelayDiagnosticEpisodeCollector("strict", 0, "gs_reachable", 3)
    loose = DelayDiagnosticEpisodeCollector("loose", 0, "range_progress", 3)
    engine = PacketEngine(3)
    physical = {uid: env.get_routing_action_mask(uid) for uid in range(3)}
    strict_physical, strict_mode = strict._graphs(env, physical)
    loose_physical, loose_mode = loose._graphs(env, physical)
    assert 0 in _reachable(strict_physical, 3)
    assert 0 not in _reachable(strict_mode, 3)
    assert 0 in _reachable(loose_physical, 3)
    assert 0 in _reachable(loose_mode, 3)


def _reachable(graph, gs):
    reached = {gs}
    changed = True
    while changed:
        changed = False
        for sender, receivers in graph.items():
            if sender not in reached and any(node in reached for node in receivers):
                reached.add(sender)
                changed = True
    return reached


def test_after_deadline_exposure_is_not_counted_as_pre_deadline():
    env = DiagnosticEnv()
    collector = DelayDiagnosticEpisodeCollector("late-block", 0, "gs_reachable", 3)
    engine = PacketEngine(
        3,
        task_deadlines_seconds={"COM": 0.1, "FOV": 0.1},
        delay_diagnostic_observer=collector,
    )
    head = engine.create_packet(0, "COM", 100.0, 0.0)
    packet = engine.create_packet(0, "COM", 100.0, 0.0)
    # Capture the formal violation before blocking starts.
    collector._capture_violation(engine, env, packet, 0.1, "deadline_crossing")
    head["hop_receiver"] = 1
    head["hop_bits_sent"] = 1.0
    _slot(collector, engine, env, 0.2)
    collector.observe_held_action_packet(
        {"packet_id": head["id"], "sender_uav_id": 0, "observation_time_seconds": 0.2},
        packet_engine=engine,
        env=env,
    )
    engine._mark_deadline_violation(packet, 0.3, sender=0)
    engine._mark_deadline_violation(head, 0.3, sender=0)
    row = {
        item["packet_id"]: item
        for item in _finish(collector, engine, env, 0.4)["violated_packets"]
    }[packet["id"]]
    assert row["pre_deadline_blocked_exposure_seconds"] == 0.0
    assert row["post_deadline_blocked_exposure_seconds"] > 0.0
    assert not row["behind_locked_receiver_out_of_range_hol_at_violation"]


def test_actual_event_service_captures_partial_state_at_deadline_boundary():
    env = DiagnosticEnv()
    env.masks[0] = np.array((True, False, False, True))
    collector = DelayDiagnosticEpisodeCollector("event", 0, "gs_reachable", 3)
    engine = PacketEngine(
        3,
        task_deadlines_seconds={"COM": 0.1, "FOV": 0.1},
        packet_deadline_policy="continue_until_episode_end_v1",
        delay_diagnostic_observer=collector,
    )
    packet = engine.create_packet(0, "COM", 50_000.0, 0.0)
    engine.serve_event_driven_slot(env, {0: 3, 1: 1, 2: 2}, 0.0)
    row = _finish(collector, engine, env, 0.25)["violated_packets"][0]
    assert row["first_violation_time_seconds"] == 0.1
    assert row["was_uav_hol"] is True
    assert row["packet_partial_hop_started"] is True
    assert row["packet_hop_bits_sent"] == 10_000.0
    assert row["packet_remaining_bits"] == 40_000.0


def test_gs_completion_exactly_at_deadline_is_not_diagnosed_as_violation():
    env = DiagnosticEnv()
    env.masks[0] = np.array((True, False, False, True))
    collector = DelayDiagnosticEpisodeCollector("timely", 0, "gs_reachable", 3)
    engine = PacketEngine(
        3,
        task_deadlines_seconds={"COM": 0.1, "FOV": 0.1},
        packet_deadline_policy="continue_until_episode_end_v1",
        delay_diagnostic_observer=collector,
    )
    engine.create_packet(0, "COM", 10_000.0, 0.0)
    engine.serve_event_driven_slot(env, {0: 3, 1: 1, 2: 2}, 0.0)
    payload = _finish(collector, engine, env, 0.25)
    assert payload["official_counts"]["COM"]["violated"] == 0
    assert payload["violated_packets"] == []


def test_multiple_overlapping_blocking_exposures_are_unioned_once():
    env = DiagnosticEnv()
    collector = DelayDiagnosticEpisodeCollector("overlap", 0, "gs_reachable", 3)
    engine = PacketEngine(
        3,
        task_deadlines_seconds={"COM": 1.0, "FOV": 1.0},
        delay_diagnostic_observer=collector,
    )
    head = engine.create_packet(0, "COM", 100.0, 0.0)
    packet = engine.create_packet(0, "COM", 100.0, 0.0)
    head["hop_receiver"] = 1
    head["hop_bits_sent"] = 1.0
    _slot(collector, engine, env, 0.0)
    conditions = collector._blocking_conditions(env, head, 0)
    collector._start_or_update_block(0, head, 0.0, conditions, engine)
    collector._close_block(0, 0.15, engine)
    collector._start_or_update_block(0, head, 0.10, conditions, engine)
    collector._close_block(0, 0.25, engine)
    engine._mark_deadline_violation(packet, 0.3, sender=0)
    engine._mark_deadline_violation(head, 0.3, sender=0)
    rows = {
        row["packet_id"]: row
        for row in _finish(collector, engine, env, 0.4)["violated_packets"]
    }
    assert rows[packet["id"]]["pre_deadline_blocked_exposure_seconds"] == 0.25
    assert len(rows[packet["id"]]["blocking_event_ids"].split(";")) == 2


def test_legal_route_but_violation_is_not_forced_into_connectivity_category():
    env = DiagnosticEnv()
    env.masks[0] = np.array((True, False, False, True))
    collector = DelayDiagnosticEpisodeCollector("legal", 0, "gs_reachable", 3)
    engine = PacketEngine(3, delay_diagnostic_observer=collector)
    packet = engine.create_packet(0, "COM", 100.0, 0.0)
    _slot(
        collector,
        engine,
        env,
        selection={
            0: np.array((False, False, False, True)),
            1: np.array((False, True, False, False)),
            2: np.array((False, False, True, False)),
        },
        actions={0: 3, 1: 1, 2: 2},
    )
    engine._mark_deadline_violation(packet, 0.1, sender=0)
    row = _finish(collector, engine, env)["violated_packets"][0]
    assert row["physical_gs_reachable_at_violation"] is True
    assert row["mode_gs_reachable_at_violation"] is True
    assert row["actual_legal_next_hops_at_violation"] == "3"
    assert row["category_union"] is False


def test_writer_reconciles_counts_and_writes_three_artifacts(tmp_path):
    env = DiagnosticEnv()
    collector = DelayDiagnosticEpisodeCollector("writer", 0, "gs_reachable", 3)
    engine = PacketEngine(3, delay_diagnostic_observer=collector)
    packet = engine.create_packet(0, "COM", 100.0, 0.0)
    engine._mark_deadline_violation(packet, 0.2, sender=0)
    payload = _finish(collector, engine, env)
    with DelayDiagnosticRunWriter(tmp_path) as writer:
        writer.write_episode(payload)
    summary = json.loads((tmp_path / "delay_diagnostic_summary.json").read_text())
    assert summary["overall"]["eligible_packet_count"] == 1
    assert summary["overall"]["violated_packet_count"] == 1
    with (tmp_path / "violated_packet_context.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 1
    assert (tmp_path / "hol_blocking_events.csv").exists()


def test_diagnostics_do_not_change_random_evaluation_or_rng_state():
    from experiment_config import MethodSpec
    from HRL_task_aware import TrainingConfig, train
    from scenario_manifest import generate_manifest

    config = TrainingConfig(
        total_episodes=1,
        mode="custom",
        episode_seconds=1,
        enable_model_checkpoints=False,
        enable_full_resume=False,
        enable_plots=False,
        enable_csv=False,
        random_seed=20260817,
    )
    manifest = generate_manifest("test", 20260817, 1, num_gt=2)
    common = dict(
        config=config,
        scenario_manifest=manifest,
        method_spec=MethodSpec.parse("kkm_random_action_random_routing"),
        evaluation=True,
        trajectory_snapshot_times=(1.0,),
        trajectory_target_uav_id=0,
    )
    without = train(**common)
    with_diagnostics = train(**common, collect_delay_diagnostics=True)
    for field in ("reward_log", "delivered_log", "energy_log"):
        assert with_diagnostics[field] == without[field]
    assert (
        with_diagnostics["packet_outcome_artifacts"]
        == without["packet_outcome_artifacts"]
    )
    assert (
        with_diagnostics["evaluation_state_fingerprints"]
        == without["evaluation_state_fingerprints"]
    )
    assert len(with_diagnostics["delay_diagnostic_artifacts"]) == 1


def test_pure_random_trajectory_needs_no_checkpoint_and_writes_diagnostics(
    tmp_path, monkeypatch
):
    import paper_evaluation
    from scenario_manifest import generate_manifest

    monkeypatch.setattr(
        paper_evaluation, "TRAJECTORY_SNAPSHOT_SECONDS", (0.0, 1.0)
    )
    manifest = generate_manifest("test", 20260817, 1, num_gt=4)
    manifest_path = tmp_path / "manifest.json"
    manifest.save(manifest_path)
    output = tmp_path / "output"
    result = paper_evaluation.run_paper_evaluation(
        "kkm_random_action_random_routing",
        suite="uav_trajectory_snapshots",
        manifest_path=manifest_path,
        manifest_seed=20260817,
        episodes=1,
        episode_seconds=1,
        target_uav_id=0,
        roi_counts=(4,),
        output_directory=output,
        flatten_single_point=True,
        collect_delay_diagnostics=True,
        task_reassignment_trigger_mode="new_roi_periodic",
        task_reassignment_interval_seconds=20,
        routing_mode="gs_reachable",
    )
    assert result["checkpoint_required"] is False
    assert (output / "trajectory_artifacts.json").exists()
    assert (output / "delay_diagnostic_summary.json").exists()
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["delay_diagnostics_enabled"] is True
    assert metadata["checkpoint_required"] is False
