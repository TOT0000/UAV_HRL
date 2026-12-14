"""Audit observations must not change the routing or packet experiment."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from Packet_scheduler_v1 import PacketEngine, PACKET_DEADLINE_POLICY_CONTINUE
from routing_cost_audit import RoutingCostAuditCollector
from routing_transition_ledger import RoutingTransitionLedger
from utils_update_v2 import ReplayBufferDiscrete


class EventCapacityEnvironment:
    """Deterministic tiny event-service fixture with an explicit capacity."""

    def __init__(self, num_uav, bits_per_second_per_hz=0.01):
        self.num_UAV = num_uav
        self.GS_ID = num_uav
        self.GS_pos = (100.0, 0.0, 0.0)
        self.uav_dict = {i: SimpleNamespace(get_position=lambda: (0.0, 0.0, 100.0)) for i in range(num_uav)}
        self.B_tot = 10e6
        self.bits_per_second_per_hz = bits_per_second_per_hz
        self.current_time = 0.0
        self.source_uavs = set()
        self.multi_tasks = {i: [] for i in range(num_uav)}
        self.SR_teams = []
        self.active_link_diagnostics = []

    def is_routing_link_in_range(self, sender, receiver):
        return sender != receiver

    def is_s2u_in_range(self, sender, receiver):
        return True

    def allocate_active_link_capacities(self, proposed_links, s2u_links=None):
        links = {(s, r) for s, r in proposed_links.items() if s != r}
        source = {(s, r) for s, r in (s2u_links or {}).items()}
        count = len(links) + len(source)
        bandwidth = self.B_tot / count if count else 0.0
        capacity = bandwidth * self.bits_per_second_per_hz / 1e6
        self.active_link_capacity_profiles_mbps = {link: np.full(50, capacity) for link in links}
        self.active_s2u_capacity_profiles_mbps = {link: np.full(50, capacity) for link in source}
        self.active_s2u_capacities = {link: capacity for link in source}
        return {link: capacity for link in links}, {link: bandwidth for link in links}


def _fixture(enabled):
    env = EventCapacityEnvironment(2)
    env.get_routing_action_mask = lambda sender: np.ones(3, dtype=bool)
    engine = PacketEngine(2, packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
    ledger = RoutingTransitionLedger()
    ledger.begin_episode()
    replay = ReplayBufferDiscrete(4, 3, max_size=32, n_step=1)
    audit = RoutingCostAuditCollector() if enabled else None
    if audit:
        audit.attach(packet_engine=engine, ledger=ledger, replay=replay)
        audit.begin_episode(episode=1, scenario_id="audit-fixture")
    packets = [engine.create_packet(0, "FOV", 100.0, 0.0) for _ in range(3)]
    tids = {}
    for sender in range(2):
        tids[sender] = ledger.create(agent_id=sender, state=np.zeros(4), action=sender, action_mask=np.ones(3, dtype=bool), tag_gt=2)
        ledger.set_reward(tids[sender], 0.0)
    result = engine.serve_event_driven_slot(
        env, {0: 0, 1: 1}, 0.0,
        routing_transition_ids_by_sender=tids,
        effective_masks_by_sender={0: np.array([True, False, False]), 1: np.ones(3, dtype=bool)},
    )
    for use in result["packet_decision_uses"]:
        ledger.attribute_packet(use["packet_id"], use["transition_id"])
    ledger.finalize_causality({}, {}, terminal=True)
    ledger.commit_ready(replay)
    engine.finalize_episode(0.25)
    for pkt in packets:
        ledger.finalize_packet(pkt["id"], violated=True)
    ledger.commit_ready(replay)
    return env, engine, ledger, replay, audit


def test_behind_hol_and_cost_amounts_reconcile_without_changing_any_replay():
    plain = _fixture(False)
    observed = _fixture(True)
    for field in ("state", "action", "reward", "cost", "path_cost_value", "path_cost_packet_id", "path_cost_transition_id", "path_cost_not_done"):
        np.testing.assert_array_equal(getattr(plain[3], field), getattr(observed[3], field))
    assert plain[1].system_qos_counts() == observed[1].system_qos_counts() == (3, 3)
    assert plain[1].packet_outcomes == observed[1].packet_outcomes
    assert plain[2].state_dict().keys() == observed[2].state_dict().keys()
    payload = observed[4].finish_episode()
    head, behind1, behind2 = payload["packets"]
    assert head["first_violation_head_or_behind"] == "head"
    assert head["first_violation_choice_status"] == "forced_no_forwarding"
    assert head["choice_could_change_service_outcome"] == "unknown"
    assert [behind1["first_violation_queue_position"], behind2["first_violation_queue_position"]] == [1, 2]
    assert head["cost_generated_amount"] == 1.0
    assert behind1["cost_generated_amount"] == behind2["cost_generated_amount"] == 0.0
    assert all(value == 0 for value in payload["summary"]["reconciliation"].values())
    assert payload["summary"]["counts"]["routing_first_violation_unattributed_packet_count"] == 2
    assert payload["summary"]["counts"]["routing_first_violation_no_generated_cost_rows_packet_count"] == 2
    assert payload["summary"]["counts"]["routing_first_violation_has_replay_rows_never_sampled_packet_count"] == 1
    subgroup = payload["summary"]["conditional_breakdowns"]["routing_first_violation_without_generated_cost_rows"]
    assert subgroup["counts"]["packet_count"] == subgroup["counts"]["behind_at_first_violation_count"] == 2
    assert subgroup["fractions"]["behind_at_first_violation_fraction"] == 1.0


def test_actual_cost_draws_preserve_rng_and_resume_tracks_previous_packet_ids():
    plain = _fixture(False)
    observed = _fixture(True)
    a = plain[3].sample_cost_with_masks(8)
    b = observed[3].sample_cost_with_masks(8)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left.cpu().numpy(), right.cpu().numpy())
    assert plain[3].rng.bit_generator.state == observed[3].rng.bit_generator.state
    audit = observed[4]
    audit.observe_cost_batch(observed[3]._routing_cost_audit_last_batch, trained=True, gamma=0.99, bellman_targets=[1.0] * 8)
    row = audit.finish_episode()["packets"][0]
    assert row["cost_sample_draw_count"] == row["cost_trained_draw_count"] == 8
    assert row["cost_sample_terminal_draw_count"] == 8
    restored = RoutingCostAuditCollector.from_state_dict(json.loads(json.dumps(audit.state_dict())))
    restored.attach(packet_engine=observed[1], ledger=observed[2])
    assert restored.finish_episode() == audit.finish_episode()
    restored.begin_episode(episode=2)
    restored.observe_cost_batch(observed[3]._routing_cost_audit_last_batch)
    summary = restored.finish_episode()["summary"]
    assert summary["prior_episode_samples"]["sample_draw_count"] == 8
    assert summary["prior_episode_packet_sample_coverage"][0]["origin_episode"] == 1


def test_upstream_violation_stays_upstream_after_late_routing_entry():
    engine = PacketEngine(2, packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
    audit = RoutingCostAuditCollector().attach(packet_engine=engine)
    audit.begin_episode(episode=1)
    packet = engine.create_sr_packet(0, 256, 0.0)
    audit.observe_interval(0.0, 0.02)
    engine.sr_queues[0].popleft()
    packet["_queued_sr"] = None
    engine.enqueue_packet(packet, 0, 0.02)
    engine.finalize_episode(0.25)
    row = audit.finish_episode()["packets"][0]
    assert row["first_violation_stage"] == "pre_routing"
    assert row["routing_entered_already_expired"] is True
    assert row["expired_before_current_uav_entry"] is True


def test_timely_exact_deadline_boundary_is_not_audited_as_a_violation():
    env = EventCapacityEnvironment(1, bits_per_second_per_hz=0.01)
    engine = PacketEngine(1, packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
    audit = RoutingCostAuditCollector().attach(packet_engine=engine)
    audit.begin_episode(episode=1)
    pkt = engine.create_packet(0, "FOV", 100.0, 0.0)
    engine._set_packet_deadline(pkt, 0.001)
    engine.serve_event_driven_slot(env, {0: 1}, 0.0)
    row = audit.finish_episode()["packets"][0]
    assert row["terminal_reason"] == "delivered"
    assert row["first_violation_time_seconds"] is None


def test_late_delivery_and_duplicate_terminal_are_recorded_separately():
    env = EventCapacityEnvironment(1, bits_per_second_per_hz=0.01)
    engine = PacketEngine(1, packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
    audit = RoutingCostAuditCollector().attach(packet_engine=engine)
    audit.begin_episode(episode=1)
    pkt = engine.create_packet(0, "FOV", 100.0, 0.0)
    engine._set_packet_deadline(pkt, 0.0005)
    engine.serve_event_driven_slot(env, {0: 1}, 0.0)
    audit.observe_ledger_terminal(pkt["id"], violated=True, attributed=False, duplicate=True)
    row = audit.finish_episode()["packets"][0]
    assert row["terminal_reason"] == "late_delivered"
    assert row["late_delivered_after_first_violation"] is True
    assert row["duplicate_terminal_attempt_count"] == 1


def test_cost_optimizer_observer_leaves_actual_updates_identical():
    from DDQN import DDQN
    import torch
    from unittest.mock import patch

    plain = _fixture(False)
    observed = _fixture(True)
    plain[3].device = observed[3].device = torch.device("cpu")
    with patch("DDQN.device", torch.device("cpu")):
        left = DDQN(4, 3, hidden_dim=8, master_seed=17)
        right = DDQN(4, 3, hidden_dim=8, master_seed=17)
    left.train(plain[3], batch_size=4)
    right.train(observed[3], batch_size=4)
    for a, b in zip(left.q_network.parameters(), right.q_network.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(left.cost_network.parameters(), right.cost_network.parameters()):
        assert torch.equal(a, b)
    assert plain[3].rng.bit_generator.state == observed[3].rng.bit_generator.state
    row = observed[4].finish_episode()["packets"][0]
    assert row["cost_trained_draw_count"] == 4
    assert observed[4].counters["cost_optimizer_batches_observed"] == 1


def test_physical_unavailability_and_hol_lock_do_not_imply_causal_choice():
    env = EventCapacityEnvironment(2)
    env.get_routing_action_mask = lambda sender: np.array([True, False, False])
    engine = PacketEngine(2, packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
    audit = RoutingCostAuditCollector().attach(packet_engine=engine)
    audit.begin_episode(episode=1)
    packet = engine.create_packet(0, "FOV", 100.0, 0.0)
    packet["hop_receiver"] = 1
    audit.observe_slot(env, {0: 0, 1: 1}, {0: 2}, {0: np.array([True, False, False])})
    audit.observe_interval(0.0, 0.02)
    row = audit.packets[packet["id"]]
    assert row["first_violation_hol_receiver_lock"] == 1
    assert row["first_violation_lock_physically_available"] is False
    assert row["first_violation_physical_forwarding_choices"] == 0
    assert row["first_violation_effective_forwarding_choices"] == 0
    assert row["choice_could_change_service_outcome"] == "unknown"


def test_zero_cost_link_is_distinct_from_never_generating_a_cost_link():
    audit = _fixture(True)[4]
    # Feed a zero intermediate-link observation into the accounting unit: it
    # must not be mistaken for the absence of a generated/replayed cost row.
    audit.observe_decision_use(1, 99)
    audit.observe_cost_generated(packet_id=1, transition_id=99, cost=0.0, done=False)
    audit.observe_cost_replay_write(index=1, packet_id=1, transition_id=99, cost=0.0, done=False)
    payload = audit.finish_episode()
    counts = payload["summary"]["counts"]
    assert counts["routing_first_violation_no_generated_cost_rows_packet_count"] == 1
    assert counts["routing_first_violation_has_cost_rows_all_zero_packet_count"] == 1
    assert counts["routing_first_violation_has_replay_rows_never_sampled_packet_count"] == 2
    assert payload["packets"][1]["cost_generated_deferred_row_count"] == 1


class RoutingCostAuditTests(unittest.TestCase):
    pass


for _name, _function in list(globals().items()):
    if _name.startswith("test_") and callable(_function):
        setattr(RoutingCostAuditTests, _name, lambda self, function=_function: function())
del _name, _function


if __name__ == "__main__":
    unittest.main()
