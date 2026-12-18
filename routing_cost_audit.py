"""Optional, observational accounting of packet violations and routing costs.

This module never attributes a cost, changes a packet, or draws randomness.
``first_violation`` means an observed deadline crossing (or an earlier terminal
violation), whereas the production ledger continues to settle at termination.
Sample coverage is reported through the end of the observing episode, including
separate counts for samples originating in earlier episodes.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import heapq
import math

import numpy as np


ROUTING_COST_AUDIT_SCHEMA_VERSION = "routing-cost-observational-audit-v1"


class _QueueRanks:
    """Append/remove/rank bookkeeping without scanning a blocked FIFO."""

    def __init__(self):
        self.tree = [0]
        self.positions = {}

    def prefix(self, index):
        total = 0
        while index:
            total += self.tree[index]
            index -= index & -index
        return total

    def add(self, packet_id):
        index = len(self.tree)
        start = index - (index & -index)
        self.tree.append(1 + self.prefix(index - 1) - self.prefix(start))
        self.positions[int(packet_id)] = index

    def remove(self, packet_id):
        index = self.positions.pop(int(packet_id), None)
        if index is None:
            return
        while index < len(self.tree):
            self.tree[index] -= 1
            index += index & -index

    def rank(self, packet_id):
        index = self.positions.get(int(packet_id))
        return None if index is None else self.prefix(index) - 1


class RoutingCostAuditCollector:
    """Attach one collector to the engine, ledger and discrete replay."""

    def __init__(self):
        self.episode = None
        self.scenario_id = None
        self.packets = {}
        self.replay_rows = {}
        self._engine = None
        self._ledger = None
        self._live_packets = {}
        self._deadlines = []
        self._queues = {}
        self._owners = {}
        self._actions = {}
        self._transition_ids = {}
        self._effective_masks = {}
        self._env = None
        self.counters = Counter()
        self.prior_episode_samples = Counter()
        self.prior_packet_samples = {}

    def attach(self, *, packet_engine=None, ledger=None, replay=None):
        if packet_engine is not None:
            self._engine = packet_engine
            packet_engine.routing_cost_audit_collector = self
            for pkt in packet_engine.get_active_packets():
                self._live_packets[int(pkt["id"])] = pkt
        if ledger is not None:
            self._ledger = ledger
            ledger.routing_cost_audit_collector = self
        if replay is not None:
            replay.routing_cost_audit_collector = self
        return self

    def begin_episode(self, episode=None, scenario_id=None, **kwargs):
        """Reset episode rows; retain bounded replay-origin side metadata."""
        self.episode = episode if episode is not None else kwargs.get("episode_index")
        self.scenario_id = scenario_id
        self.packets = {}
        self._live_packets = {}
        self._deadlines = []
        self._queues = {}
        self._owners = {}
        self._actions = {}
        self._transition_ids = {}
        self._effective_masks = {}
        self._env = None
        self.counters = Counter()
        self.prior_episode_samples = Counter()
        self.prior_packet_samples = {}

    def _row(self, packet_id):
        packet_id = int(packet_id)
        if packet_id not in self.packets:
            self.packets[packet_id] = {
                "schema_version": ROUTING_COST_AUDIT_SCHEMA_VERSION,
                "episode": self.episode,
                "scenario_id": self.scenario_id,
                "packet_id": packet_id,
                "task_type": "unknown",
                "qos_eligible": None,
                "routing_eligible": False,
                "generation_time_seconds": None,
                "deadline_seconds": None,
                "routing_entry_time_seconds": None,
                "routing_entered_already_expired": None,
                "first_violation_time_seconds": None,
                "first_violation_stage": "unknown",
                "first_violation_trigger": None,
                "first_violation_observation": None,
                "first_violation_queue_owner": None,
                "first_violation_queue_position": None,
                "first_violation_head_or_behind": "unknown",
                "first_violation_blocking_hol_packet_id": None,
                "expired_before_current_uav_entry": None,
                "first_violation_expired_before_current_uav_entry": None,
                "first_violation_decision_id": None,
                "first_violation_physical_forwarding_choices": None,
                "first_violation_effective_forwarding_choices": None,
                "first_violation_hol_receiver_lock": None,
                "first_violation_lock_physically_available": None,
                "first_violation_choice_status": "unknown",
                "choice_could_change_service_outcome": "unknown",
                "decision_relation": "no_recorded_uav_decision",
                "decision_use_count": 0,
                "observed_hol_decision_use_count": 0,
                "first_observed_uav_decision_time_seconds": None,
                "decision_before_first_violation": None,
                "last_decision_id": None,
                "terminal_reason": None,
                "terminal_time_seconds": None,
                "terminal_violated": None,
                "late_delivered_after_first_violation": False,
                "cost_generated_row_count": 0,
                "cost_generated_terminal_row_count": 0,
                "cost_generated_deferred_row_count": 0,
                "cost_generated_immediate_row_count": 0,
                "cost_generated_amount": 0.0,
                "cost_replay_row_count": 0,
                "cost_replay_amount": 0.0,
                "cost_sample_draw_count": 0,
                "cost_sample_draw_amount": 0.0,
                "cost_sample_terminal_draw_count": 0,
                "cost_sample_deferred_draw_count": 0,
                "cost_sample_immediate_draw_count": 0,
                "cost_sample_positive_draw_count": 0,
                "cost_trained_draw_count": 0,
                "cost_trained_draw_amount": 0.0,
                "cost_trained_terminal_draw_count": 0,
                "cost_trained_deferred_draw_count": 0,
                "cost_trained_immediate_draw_count": 0,
                "cost_trained_positive_draw_count": 0,
                "cost_trained_bellman_target_sum": 0.0,
                "duplicate_terminal_attempt_count": 0,
                "duplicate_decision_use_attempt_count": 0,
                "duplicate_terminal_cost_row_count": 0,
                "unattributed_reason": None,
            }
        return self.packets[packet_id]

    def observe_packet_created(self, pkt):
        row = self._row(pkt["id"])
        row.update(
            task_type=str(pkt.get("task_type", "unknown")),
            qos_eligible=bool(pkt.get("qos_eligible", False)),
            generation_time_seconds=float(pkt.get("generation_time", 0.0)),
            deadline_seconds=float(pkt["deadline_abs"]),
        )
        self._live_packets[int(pkt["id"])] = pkt
        if row["qos_eligible"]:
            heapq.heappush(self._deadlines, (row["deadline_seconds"], int(pkt["id"])))

    def observe_deadline_changed(self, pkt):
        row = self._row(pkt["id"])
        row["deadline_seconds"] = float(pkt["deadline_abs"])
        heapq.heappush(self._deadlines, (row["deadline_seconds"], int(pkt["id"])))

    def observe_routing_entry(self, pkt, time_seconds):
        row = self._row(pkt["id"])
        row["routing_eligible"] = True
        if row["routing_entry_time_seconds"] is None:
            row["routing_entry_time_seconds"] = float(time_seconds)
            row["routing_entered_already_expired"] = float(time_seconds) > float(pkt["deadline_abs"])

    def observe_enqueue(self, pkt, kind, owner_id, time_seconds):
        pid = int(pkt["id"])
        self.observe_dequeue(pkt)
        key = f"{kind}:{int(owner_id)}"
        queue = self._queues.setdefault(key, _QueueRanks())
        queue.add(pid)
        self._owners[pid] = key
        row = self._row(pid)
        if kind == "UAV":
            row["expired_before_current_uav_entry"] = (
                float(time_seconds) > float(pkt["deadline_abs"])
            )

    def observe_dequeue(self, pkt):
        pid = int(pkt["id"])
        key = self._owners.pop(pid, None)
        if key is not None:
            self._queues[key].remove(pid)

    def observe_slot(self, env, actions, transition_ids, effective_masks):
        self._env = env
        self._actions = dict(actions)
        self._transition_ids = dict(transition_ids)
        self._effective_masks = dict(effective_masks)

    def observe_interval(self, start_time, end_time):
        """Observe crossings strictly before an event, preserving exact ties."""
        end_time = float(end_time)
        tolerance = max(1e-12, 32.0 * math.ulp(max(abs(end_time), 1.0)))
        while self._deadlines and self._deadlines[0][0] < end_time - tolerance:
            deadline, pid = heapq.heappop(self._deadlines)
            pkt = self._live_packets.get(pid)
            row = self._row(pid)
            if pkt is None or pkt.get("done", False):
                continue
            if deadline != row["deadline_seconds"]:
                continue
            self._observe_first_violation(pkt, deadline, "deadline_crossing")

    def _observe_first_violation(self, pkt, time_seconds, trigger):
        row = self._row(pkt["id"])
        if row["first_violation_time_seconds"] is not None:
            return
        pid = int(pkt["id"])
        key = self._owners.get(pid)
        position = None if key is None else self._queues[key].rank(pid)
        stage = "routing" if bool(pkt.get("routing_eligible", False)) else "pre_routing"
        row.update(
            first_violation_time_seconds=float(time_seconds),
            first_violation_stage=stage,
            first_violation_trigger=str(trigger),
            first_violation_observation=("event_interval" if trigger == "deadline_crossing" else "terminal_fallback"),
            first_violation_queue_owner=key,
            first_violation_queue_position=position,
            first_violation_head_or_behind=(
                "unknown" if position is None else "head" if position == 0 else "behind"
            ),
            decision_before_first_violation=(row["decision_use_count"] > 0 or row["observed_hol_decision_use_count"] > 0),
            first_violation_expired_before_current_uav_entry=row["expired_before_current_uav_entry"],
        )
        if key is None or not key.startswith("UAV:"):
            return
        owner = int(key.split(":")[1])
        row["first_violation_decision_id"] = self._transition_ids.get(owner)
        engine, env = self._engine, self._env
        hol = None if engine is None else engine.get_hol_packet(owner)
        if hol is not None:
            row["first_violation_blocking_hol_packet_id"] = int(hol["id"])
            row["first_violation_hol_receiver_lock"] = hol.get("hop_receiver")
        effective = self._effective_masks.get(owner)
        if effective is not None:
            mask = np.asarray(effective, dtype=bool)
            count = int(np.count_nonzero(mask)) - int(bool(mask[owner]))
            row["first_violation_effective_forwarding_choices"] = count
            row["first_violation_choice_status"] = (
                "forced_no_forwarding" if count == 0
                else "single_legal_forwarding" if count == 1
                else "multiple_legal_forwarding"
            )
        if env is not None and hasattr(env, "get_routing_action_mask"):
            physical = np.asarray(env.get_routing_action_mask(owner), dtype=bool)
            row["first_violation_physical_forwarding_choices"] = (
                int(np.count_nonzero(physical)) - int(bool(physical[owner]))
            )
            lock = row["first_violation_hol_receiver_lock"]
            if lock is not None:
                row["first_violation_lock_physically_available"] = bool(physical[int(lock)])

    def observe_terminal(self, pkt, reason, time_seconds):
        row = self._row(pkt["id"])
        if row["terminal_reason"] is not None:
            self.counters["duplicate_packet_terminal_observations"] += 1
            return
        violated = reason in {"deadline", "terminal_deadline", "max_hops", "dropped", "late_delivered"}
        if violated and row["first_violation_time_seconds"] is None:
            self._observe_first_violation(pkt, float(time_seconds), str(reason))
        row.update(
            routing_eligible=bool(pkt.get("routing_eligible", False)),
            terminal_reason=str(reason),
            terminal_time_seconds=float(time_seconds),
            terminal_violated=bool(violated),
            late_delivered_after_first_violation=(
                reason == "late_delivered" and row["first_violation_time_seconds"] is not None
            ),
        )
        self.observe_dequeue(pkt)
        self._live_packets.pop(int(pkt["id"]), None)

    def observe_decision_use(self, packet_id, transition_id):
        row = self._row(packet_id)
        row["decision_use_count"] += 1
        row["last_decision_id"] = int(transition_id)
        row["decision_relation"] = "associated_with_existing_uav_decision"

    def observe_duplicate_decision_use(self, packet_id):
        self._row(packet_id)["duplicate_decision_use_attempt_count"] += 1

    def observe_held_packet_use(self, packet_id, transition_id, time_seconds):
        """Observe the existing service-use gate before its ledger is flushed."""
        row = self._row(packet_id)
        row["observed_hol_decision_use_count"] += 1
        if row["first_observed_uav_decision_time_seconds"] is None:
            row["first_observed_uav_decision_time_seconds"] = float(time_seconds)

    def observe_ledger_terminal(self, packet_id, *, violated, attributed, duplicate=False):
        row = self._row(packet_id)
        if duplicate:
            row["duplicate_terminal_attempt_count"] += 1
        if not attributed and not duplicate:
            row["unattributed_reason"] = (
                "pre_routing_or_direct_no_uav_decision"
                if not row["routing_eligible"]
                else "routing_queue_behind_never_observed_as_hol"
                if row["first_violation_head_or_behind"] == "behind"
                else "routing_eligible_no_recorded_uav_decision"
            )

    def observe_cost_generated(self, *, packet_id, transition_id, cost, done):
        row = self._row(packet_id)
        if float(cost) not in (0.0, 1.0):
            self.counters["nonunit_stored_cost_rows"] += 1
        row["cost_generated_row_count"] += 1
        row["cost_generated_amount"] += float(cost)
        field = "cost_generated_terminal_row_count" if done else "cost_generated_deferred_row_count"
        if done and row[field]:
            row["duplicate_terminal_cost_row_count"] += 1
        row[field] += 1

    def observe_cost_replay_write(self, *, index, packet_id, transition_id, cost, done):
        row = self._row(packet_id)
        row["cost_replay_row_count"] += 1
        row["cost_replay_amount"] += float(cost)
        self.replay_rows[int(index)] = {
            "episode": self.episode,
            "packet_id": int(packet_id),
            "transition_id": None if transition_id is None else int(transition_id),
            "cost": float(cost),
            "done": bool(done),
        }

    def cost_batch_metadata(self, indices, *, packet_ids=None, transition_ids=None, costs=None, not_done=None):
        rows = []
        for offset, index in enumerate(indices):
            row = self.replay_rows.get(int(index))
            if row is None:
                row = {
                    "episode": "unknown",
                    "packet_id": None if packet_ids is None else int(packet_ids[offset]),
                    "transition_id": None if transition_ids is None else int(transition_ids[offset]),
                    "cost": float(costs[offset]) if costs is not None else 0.0,
                    "done": None if not_done is None else not bool(not_done[offset]),
                }
            rows.append(dict(row))
        return rows

    def observe_cost_batch(self, rows, *, trained=False, gamma=None, bellman_targets=None):
        phase = "trained" if trained else "sample"
        for index, sample in enumerate(rows):
            if sample["episode"] != self.episode or sample["packet_id"] not in self.packets:
                self.prior_episode_samples[f"{phase}_draw_count"] += 1
                self.prior_episode_samples[f"{phase}_draw_amount"] += float(sample["cost"])
                key = f"{sample['episode']}:{sample['packet_id']}"
                old = self.prior_packet_samples.setdefault(key, {
                    "origin_episode": sample["episode"], "packet_id": sample["packet_id"],
                    "sample_draw_count": 0, "sample_draw_amount": 0.0,
                    "trained_draw_count": 0, "trained_draw_amount": 0.0,
                })
                old[f"{phase}_draw_count"] += 1
                old[f"{phase}_draw_amount"] += float(sample["cost"])
                continue
            row = self._row(sample["packet_id"])
            row[f"cost_{phase}_draw_count"] += 1
            row[f"cost_{phase}_draw_amount"] += float(sample["cost"])
            kind = "immediate" if sample["done"] is None else "terminal" if sample["done"] else "deferred"
            row[f"cost_{phase}_{kind}_draw_count"] += 1
            row[f"cost_{phase}_positive_draw_count"] += int(float(sample["cost"]) > 0.0)
            if trained and bellman_targets is not None:
                row["cost_trained_bellman_target_sum"] += float(bellman_targets[index])
        if trained:
            self.counters["cost_optimizer_batches_observed"] += 1
            if gamma is not None:
                self.counters["last_cost_discount_gamma"] = float(gamma)
        else:
            self.counters["cost_sample_batches_observed"] += 1

    def finish_episode(self):
        rows = [deepcopy(self.packets[pid]) for pid in sorted(self.packets)]
        violations = [r for r in rows if r["terminal_violated"] is True and r["qos_eligible"]]
        routing_first = [r for r in violations if r["first_violation_stage"] == "routing"]
        for row in rows:
            has_decision = row["decision_use_count"] > 0
            has_rows = row["cost_generated_row_count"] > 0
            row["decision_cost_row_relation"] = (
                "consistent" if has_decision == has_rows
                else "associated_decision_but_no_observed_cost_closure" if has_decision
                else "cost_closure_without_observed_decision_use"
            )
        no_generated = [r for r in routing_first if r["cost_generated_row_count"] == 0]
        no_replay = [r for r in routing_first if r["cost_replay_row_count"] == 0]
        counts = {
            "observed_packet_count": len(rows),
            "system_eligible_packet_count": sum(r["qos_eligible"] is True for r in rows),
            "system_violated_packet_count": len(violations),
            "routing_stage_eligible_packet_count": sum(r["routing_eligible"] for r in rows if r["qos_eligible"]),
            "routing_stage_violated_packet_count": sum(r["routing_eligible"] for r in violations),
            "routing_first_violation_packet_count": len(routing_first),
            "routing_first_violation_unattributed_packet_count": sum(r["decision_use_count"] == 0 for r in routing_first),
            "routing_first_violation_without_decision_at_crossing_packet_count": sum(r["decision_before_first_violation"] is False for r in routing_first),
            "routing_first_violation_no_generated_cost_rows_packet_count": len(no_generated),
            "routing_first_violation_no_replay_cost_rows_packet_count": len(no_replay),
            "routing_first_violation_has_cost_rows_all_zero_packet_count": sum(r["cost_generated_row_count"] > 0 and r["cost_generated_amount"] == 0 for r in routing_first),
            "routing_first_violation_has_replay_rows_never_sampled_packet_count": sum(r["cost_replay_row_count"] > 0 and r["cost_sample_draw_count"] == 0 for r in routing_first),
            "routing_first_violation_has_replay_rows_never_trained_packet_count": sum(r["cost_replay_row_count"] > 0 and r["cost_trained_draw_count"] == 0 for r in routing_first),
            "routing_first_violation_sampled_without_positive_cost_draw_packet_count": sum(r["cost_sample_draw_count"] > 0 and r["cost_sample_positive_draw_count"] == 0 for r in routing_first),
            "routing_first_violation_behind_packet_count": sum(r["first_violation_head_or_behind"] == "behind" for r in routing_first),
            "routing_first_violation_forced_no_forwarding_packet_count": sum(r["first_violation_choice_status"] == "forced_no_forwarding" for r in routing_first),
            "routing_first_violation_choice_unknown_packet_count": sum(r["first_violation_choice_status"] == "unknown" for r in routing_first),
            "upstream_first_violation_later_routing_packet_count": sum(r["first_violation_stage"] == "pre_routing" and r["routing_eligible"] for r in violations),
            "routing_entered_already_expired_packet_count": sum(r["routing_entered_already_expired"] is True for r in violations),
            "attributed_violated_packet_count": sum(r["decision_use_count"] > 0 for r in violations),
            "unattributed_violated_packet_count": sum(r["decision_use_count"] == 0 for r in violations),
            "positive_cost_packet_count": sum(r["cost_generated_amount"] > 0 for r in rows),
            "sampled_packet_count": sum(r["cost_sample_draw_count"] > 0 for r in rows),
            "trained_packet_count": sum(r["cost_trained_draw_count"] > 0 for r in rows),
        }
        for field in (
            "cost_generated_row_count", "cost_generated_terminal_row_count", "cost_generated_deferred_row_count",
            "cost_generated_immediate_row_count",
            "cost_generated_amount", "cost_replay_row_count", "cost_replay_amount",
            "cost_sample_draw_count", "cost_sample_draw_amount", "cost_trained_draw_count", "cost_trained_draw_amount",
            "cost_sample_terminal_draw_count", "cost_sample_deferred_draw_count", "cost_sample_immediate_draw_count", "cost_sample_positive_draw_count",
            "cost_trained_terminal_draw_count", "cost_trained_deferred_draw_count", "cost_trained_immediate_draw_count", "cost_trained_positive_draw_count",
            "duplicate_terminal_attempt_count", "duplicate_terminal_cost_row_count", "duplicate_decision_use_attempt_count",
        ):
            counts[field] = (
                sum(int(r[field]) for r in rows) if field.endswith("count")
                else math.fsum(float(r[field]) for r in rows)
            )
        reconciliation = {
            "system_violation_partition_residual": len(violations) - counts["attributed_violated_packet_count"] - counts["unattributed_violated_packet_count"],
            "generated_minus_replay_cost_amount": counts["cost_generated_amount"] - counts["cost_replay_amount"],
            "generated_cost_minus_positive_packet_count": (
                None if self.counters["nonunit_stored_cost_rows"]
                else counts["cost_generated_amount"] - counts["positive_cost_packet_count"]
            ),
            "decision_generated_rows_relation_gap_packet_count": sum(r["decision_cost_row_relation"] != "consistent" for r in violations),
        }
        if self._engine is not None:
            violated, eligible = self._engine.system_qos_counts()
            reconciliation["system_eligible_count_residual"] = counts["system_eligible_packet_count"] - int(eligible)
            reconciliation["system_violated_count_residual"] = len(violations) - int(violated)
            if hasattr(self._engine, "routing_constraint_counts"):
                route_violated, route_eligible = self._engine.routing_constraint_counts()
                reconciliation["routing_eligible_count_residual"] = counts["routing_stage_eligible_packet_count"] - int(route_eligible)
                reconciliation["routing_violated_count_residual"] = counts["routing_stage_violated_packet_count"] - int(route_violated)
        if self._ledger is not None:
            reconciliation["ledger_cost_amount_residual"] = counts["cost_generated_amount"] - float(self._ledger.episode_terminal_cost_sum)
        summary = {
            "schema_version": ROUTING_COST_AUDIT_SCHEMA_VERSION,
            "episode": self.episode,
            "scenario_id": self.scenario_id,
            "coverage_as_of": "end_of_observing_episode",
            "cost_amount_semantics": "stored raw immediate path costs; counts separate; Bellman bootstrap and gamma excluded from raw amounts",
            "cost_sample_kinds": "production packet-path schema: intermediate/deferred cost links and terminal links; no separate immediate-cost rows are manufactured",
            "causal_interpretation": "legal choices observed; ability to change service outcome is unknown",
            "counts": counts,
            "fractions": {
                "routing_first_violation_unattributed_fraction": None if not routing_first else counts["routing_first_violation_unattributed_packet_count"] / len(routing_first),
                "routing_first_violation_no_generated_cost_rows_fraction": None if not routing_first else len(no_generated) / len(routing_first),
                "routing_first_violation_no_replay_cost_rows_fraction": None if not routing_first else len(no_replay) / len(routing_first),
                "routing_first_violation_behind_fraction": None if not routing_first else counts["routing_first_violation_behind_packet_count"] / len(routing_first),
                "routing_first_violation_forced_no_forwarding_fraction": None if not routing_first else counts["routing_first_violation_forced_no_forwarding_packet_count"] / len(routing_first),
            },
            "reconciliation": reconciliation,
            "first_violation_stages": dict(Counter(r["first_violation_stage"] for r in violations)),
            "unattributed_reasons": dict(Counter(r["unattributed_reason"] or "unknown" for r in violations if r["decision_use_count"] == 0)),
            "decision_cost_row_relation_gaps": dict(Counter(r["decision_cost_row_relation"] for r in violations if r["decision_cost_row_relation"] != "consistent")),
            "conditional_breakdowns": {
                name: self._conditional_breakdown(group)
                for name, group in (
                    ("routing_first_violation_without_generated_cost_rows", no_generated),
                    ("routing_first_violation_without_replay_cost_rows", no_replay),
                    ("all_violations_without_generated_cost_rows", [r for r in violations if r["cost_generated_row_count"] == 0]),
                )
            },
            "prior_episode_samples": dict(self.prior_episode_samples),
            "prior_episode_packet_sample_coverage": list(self.prior_packet_samples.values()),
            "counters": dict(self.counters),
        }
        return {"packets": rows, "summary": summary}

    @staticmethod
    def _conditional_breakdown(group):
        total = len(group)
        counts = {
            "packet_count": total,
            "behind_at_first_violation_count": sum(r["first_violation_head_or_behind"] == "behind" for r in group),
            "pre_routing_first_violation_count": sum(r["first_violation_stage"] == "pre_routing" for r in group),
            "routing_entered_already_expired_count": sum(r["routing_entered_already_expired"] is True for r in group),
            "expired_before_current_uav_entry_at_first_violation_count": sum(r["first_violation_expired_before_current_uav_entry"] is True for r in group),
            "forced_no_forwarding_count": sum(r["first_violation_choice_status"] == "forced_no_forwarding" for r in group),
            "single_legal_forwarding_count": sum(r["first_violation_choice_status"] == "single_legal_forwarding" for r in group),
            "multiple_legal_forwarding_count": sum(r["first_violation_choice_status"] == "multiple_legal_forwarding" for r in group),
            "legal_choice_unknown_count": sum(r["first_violation_choice_status"] == "unknown" for r in group),
            "ability_to_change_service_outcome_unknown_count": sum(r["choice_could_change_service_outcome"] == "unknown" for r in group),
        }
        return {
            "denominator": "packet_count in this explicitly named subgroup; categories can overlap",
            "counts": counts,
            "fractions": {key.removesuffix("_count") + "_fraction": None if not total else value / total for key, value in counts.items() if key != "packet_count"},
        }

    def state_dict(self):
        """Audit checkpoints use the existing episode-boundary resume scope."""
        if self._live_packets:
            raise ValueError("routing cost audit checkpoints require an episode boundary")
        return {
            "schema_version": ROUTING_COST_AUDIT_SCHEMA_VERSION,
            "episode": self.episode,
            "scenario_id": self.scenario_id,
            "packets": deepcopy(self.packets),
            "replay_rows": deepcopy(self.replay_rows),
            "counters": dict(self.counters),
            "prior_episode_samples": dict(self.prior_episode_samples),
            "prior_packet_samples": deepcopy(self.prior_packet_samples),
        }

    @classmethod
    def from_state_dict(cls, state):
        if state.get("schema_version") != ROUTING_COST_AUDIT_SCHEMA_VERSION:
            raise ValueError("incompatible routing cost audit state")
        result = cls()
        result.episode = state.get("episode")
        result.scenario_id = state.get("scenario_id")
        result.packets = {int(k): deepcopy(v) for k, v in state.get("packets", {}).items()}
        result.replay_rows = {int(k): deepcopy(v) for k, v in state.get("replay_rows", {}).items()}
        result.counters = Counter(state.get("counters", {}))
        result.prior_episode_samples = Counter(state.get("prior_episode_samples", {}))
        result.prior_packet_samples = deepcopy(state.get("prior_packet_samples", {}))
        return result
