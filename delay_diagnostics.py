"""Read-only delay-violation and HOL-blocking diagnostics.

The collector is deliberately event driven.  It observes the masks and packet
events already produced by the simulator; it never selects an action, requests
capacity, or samples a random source.  Physical and routing-mode reachability
are computed from the slot's authoritative physical masks without applying any
other UAV's packet lock.
"""

from __future__ import annotations

import csv
from collections import Counter
import heapq
import json
import math
from pathlib import Path

import numpy as np

from routing_modes import DEFAULT_ROUTING_MODE, RANGE_PROGRESS_ROUTING_MODE


DELAY_DIAGNOSTIC_SCHEMA_VERSION = "delay-hol-connectivity-diagnostics-v2"
_EPS = 1e-12


def _ratio(numerator, denominator):
    return None if not denominator else float(numerator) / float(denominator)


def _merge_duration(intervals):
    ordered = sorted(
        (float(start), float(end))
        for start, end in intervals
        if float(end) > float(start)
    )
    if not ordered:
        return 0.0
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + _EPS:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return float(math.fsum(end - start for start, end in merged))


def _reachable_nodes(graph, gs_id):
    reverse = {node: set() for node in range(gs_id + 1)}
    for sender, receivers in graph.items():
        for receiver in receivers:
            reverse[int(receiver)].add(int(sender))
    reachable = {int(gs_id)}
    frontier = [int(gs_id)]
    while frontier:
        receiver = frontier.pop()
        for sender in reverse[receiver]:
            if sender not in reachable:
                reachable.add(sender)
                frontier.append(sender)
    return reachable


class DelayDiagnosticEpisodeCollector:
    """Collect one episode without retaining per-slot network snapshots."""

    def __init__(self, scenario_id, episode_index, routing_mode, num_uav):
        self.scenario_id = str(scenario_id)
        self.episode_index = int(episode_index)
        self.routing_mode = str(routing_mode)
        self.num_uav = int(num_uav)
        self._deadline_heap = []
        self._deferred_deadlines = []
        self._known_packets = {}
        self._violations = {}
        self._current_segments = {}
        self._segment_sequence = {}
        self._segment_history = {}
        self._active_block = {}
        self._blocking_events = []
        self._next_event_id = 0
        self._exposure_intervals = {}
        self._last_slot = None
        self._slot_holds = {}
        self._physical_edges = set()
        self._connectivity_states = {}
        self._queue_index_cache = {}
        self._last_time = 0.0

    def observe_packet_created(self, pkt):
        if not bool(pkt.get("qos_eligible", False)):
            return
        packet_id = int(pkt["id"])
        self._known_packets[packet_id] = pkt
        heapq.heappush(
            self._deadline_heap,
            (float(pkt["deadline_abs"]), packet_id),
        )

    def observe_uav_enqueue(self, pkt, uav_id, time_seconds):
        packet_id = int(pkt["id"])
        self._known_packets.setdefault(packet_id, pkt)
        previous = self._current_segments.get(packet_id)
        if previous is not None:
            self._close_segment(packet_id, float(time_seconds))
        sequence = int(self._segment_sequence.get(packet_id, 0)) + 1
        self._segment_sequence[packet_id] = sequence
        self._current_segments[packet_id] = {
            "segment_index": sequence,
            "uav_id": int(uav_id),
            "entry_time_seconds": float(time_seconds),
            "exit_time_seconds": None,
            "initial_physical_gs_reachable": None,
            "initial_mode_gs_reachable": None,
            "current_physical_gs_reachable": None,
            "current_mode_gs_reachable": None,
            "connectivity_transitions": [],
            "lost_route_while_queued": False,
            "lost_route_before_first_service": False,
            "route_recovered_before_deadline": False,
            "distance_broken_links": [],
        }
        if self._last_slot is not None:
            self._set_segment_connectivity(
                pkt, int(uav_id), float(time_seconds),
                int(uav_id) in self._last_slot["physical_reachable"],
                int(uav_id) in self._last_slot["mode_reachable"], (),
            )
        active = self._active_block.get(int(uav_id))
        if active is not None and packet_id != int(active["hol_packet_id"]):
            self._add_block_member(active, pkt, float(time_seconds))

    def observe_slot_selection(
        self,
        *,
        env,
        packet_engine,
        current_time,
        slot_index,
        physical_masks,
        effective_masks,
        applied_effective_masks,
        selection_masks,
        selected_actions,
        selection_context,
    ):
        del selection_context
        now = float(current_time)
        self._last_time = now
        physical_graph, mode_graph = self._graphs(env, physical_masks)
        previous_graph = (
            None if self._last_slot is None else self._last_slot["physical_graph"]
        )
        previous_edges = set(self._physical_edges)
        current_edges = {
            (sender, receiver)
            for sender, receivers in physical_graph.items()
            for receiver in receivers
        }
        broken_by_distance = {
            edge
            for edge in previous_edges - current_edges
            if not bool(env.is_routing_link_in_range(*edge))
        }
        broken_by_sender = {}
        if previous_graph is not None and broken_by_distance:
            previous_to_gs = _reachable_nodes(previous_graph, self.num_uav)
            for source in range(self.num_uav):
                forward = {source}
                frontier = [source]
                while frontier:
                    node = frontier.pop()
                    for receiver in previous_graph.get(node, ()):
                        if receiver != self.num_uav and receiver not in forward:
                            forward.add(receiver)
                            frontier.append(receiver)
                broken_by_sender[source] = {
                    edge
                    for edge in broken_by_distance
                    if edge[0] in forward and edge[1] in previous_to_gs
                }
        self._physical_edges = current_edges
        physical_reachable = _reachable_nodes(physical_graph, self.num_uav)
        mode_reachable = _reachable_nodes(mode_graph, self.num_uav)
        self._last_slot = {
            "slot_index": int(slot_index),
            "start_time_seconds": now,
            "physical_graph": physical_graph,
            "mode_graph": mode_graph,
            "physical_reachable": physical_reachable,
            "mode_reachable": mode_reachable,
            "physical_masks": {
                int(uid): np.asarray(mask, dtype=bool).copy()
                for uid, mask in physical_masks.items()
            },
            "original_effective_masks": {
                int(uid): np.asarray(mask, dtype=bool).copy()
                for uid, mask in effective_masks.items()
            },
            "applied_masks": {
                int(uid): np.asarray(mask, dtype=bool).copy()
                for uid, mask in applied_effective_masks.items()
            },
            "selection_masks": {
                int(uid): np.asarray(mask, dtype=bool).copy()
                for uid, mask in selection_masks.items()
            },
            "actions": {int(uid): int(value) for uid, value in selected_actions.items()},
        }
        self._slot_holds = {}
        self._refresh_connectivity(
            packet_engine,
            now,
            physical_reachable,
            mode_reachable,
            broken_by_sender,
        )

    def observe_held_action_packet(self, event, *, packet_engine, env):
        if self._last_slot is None:
            return
        packet_id = int(event["packet_id"])
        sender = int(event["sender_uav_id"])
        now = float(event["observation_time_seconds"])
        pkt = self._known_packets.get(packet_id)
        if pkt is None:
            pkt = next(
                (row for row in packet_engine.uav_queues[sender] if int(row["id"]) == packet_id),
                None,
            )
        if pkt is None:
            return
        conditions = self._blocking_conditions(env, pkt, sender)
        locked_receiver = pkt.get("hop_receiver")
        locked_distance = None
        locked_in_range = None
        if locked_receiver is not None:
            receiver_position = (
                np.asarray(env.GS_pos, dtype=float)
                if int(locked_receiver) == int(env.GS_ID)
                else np.asarray(env.uav_dict[int(locked_receiver)].get_position(), dtype=float)
            )
            locked_distance = float(
                np.linalg.norm(
                    np.asarray(env.uav_dict[sender].get_position(), dtype=float)
                    - receiver_position
                )
            )
            locked_in_range = bool(
                env.is_routing_link_in_range(sender, int(locked_receiver))
            )
        key = (sender, packet_id)
        self._slot_holds[key] = {
            "packet": pkt,
            "first_observed_seconds": now,
            "remaining_bits_before": float(pkt.get("rem_bits", 0.0)),
            "hops_before": int(pkt.get("hops", 0)),
            "conditions": conditions,
            "locked_receiver_distance_m": locked_distance,
            "locked_receiver_in_range": locked_in_range,
        }
        active = self._active_block.get(sender)
        if active is not None and int(active["hol_packet_id"]) != packet_id:
            self._close_block(sender, now, packet_engine)
        selected_wait = int(self._last_slot["actions"][sender]) == sender
        if selected_wait and any(conditions.values()):
            self._start_or_update_block(sender, pkt, now, conditions, packet_engine)
            self._decorate_block(sender, hold=self._slot_holds[key])
        elif self._active_block.get(sender) is not None:
            self._close_block(sender, now, packet_engine)

    def observe_hop_event(self, event, *, packet_engine):
        packet_id = int(event["packet_id"])
        when = float(
            event.get("completion_time_seconds", event.get("service_start_time_seconds", 0.0))
        )
        if event.get("phase") == "completed":
            sender = int(event["sender_uav_id"])
            if self._active_block.get(sender) is not None:
                self._close_block(sender, when, packet_engine)
            self._close_segment(packet_id, when)

    def observe_service_segment(
        self,
        *,
        packet_engine,
        env,
        start_time,
        end_time,
        rates_bps,
        packets_by_link,
        completion_times,
    ):
        """Capture deadline state before the engine mutates this service segment."""
        if not self._deadline_heap or self._deadline_heap[0][0] > float(end_time) + _EPS:
            return
        due = []
        while self._deadline_heap and self._deadline_heap[0][0] <= float(end_time) + _EPS:
            due.append(heapq.heappop(self._deadline_heap))
        by_packet = {
            int(pkt["id"]): (link, pkt)
            for link, pkt in packets_by_link.items()
            if pkt is not None
        }
        def service_snapshot(packet_id, deadline):
            entry = by_packet.get(int(packet_id))
            if entry is None:
                return None
            link, packet = entry
            elapsed = max(min(deadline, float(end_time)) - float(start_time), 0.0)
            sent = max(float(rates_bps.get(link, 0.0)) * elapsed, 0.0)
            uav_hop = not isinstance(link[0], str)
            return {
                "remaining_bits": max(float(packet.get("rem_bits", 0.0)) - sent, 0.0),
                "hop_bits_sent": float(packet.get("hop_bits_sent", 0.0)) + (sent if uav_hop else 0.0),
                "receiver_lock": int(link[-1]) if uav_hop and sent > _EPS else packet.get("hop_receiver"),
            }
        for deadline, packet_id in due:
            pkt = self._known_packets.get(packet_id)
            if pkt is None or pkt.get("done", False) or packet_id in self._violations:
                continue
            link_entry = by_packet.get(packet_id)
            if link_entry is not None:
                link, _ = link_entry
                receiver = int(link[-1])
                completion = float(completion_times.get(link, float("inf")))
                tolerance = max(_EPS, 32.0 * math.ulp(max(abs(deadline), 1.0)))
                if receiver == int(env.GS_ID) and completion <= deadline + tolerance:
                    continue
                if completion <= deadline + tolerance:
                    self._deferred_deadlines.append((deadline, packet_id))
                    continue
                snapshot_override = service_snapshot(packet_id, deadline)
            else:
                snapshot_override = None
            queue_id = pkt.get("_queued_uav")
            queue = packet_engine.uav_queues.get(queue_id, ())
            hol_override = (
                service_snapshot(queue[0]["id"], deadline) if queue else None
            )
            self._capture_violation(
                packet_engine,
                env,
                pkt,
                deadline,
                "deadline_crossing",
                snapshot_override=snapshot_override,
                hol_snapshot_override=hol_override,
            )

    def observe_event_boundary(self, *, packet_engine, env, current_time):
        pending, self._deferred_deadlines = self._deferred_deadlines, []
        for deadline, packet_id in pending:
            pkt = self._known_packets.get(int(packet_id))
            if pkt is None or pkt.get("done", False) or packet_id in self._violations:
                continue
            self._capture_violation(
                packet_engine, env, pkt, deadline, "deadline_after_same_time_hop"
            )

    def observe_terminal_violation(self, *, packet_engine, pkt, current_time, reason, env=None):
        if int(pkt["id"]) in self._violations:
            return
        self._capture_violation(
            packet_engine,
            env,
            pkt,
            float(current_time),
            str(reason),
        )

    def observe_slot_result(self, *, env, packet_engine, slot_result, end_time):
        end = float(end_time)
        for (sender, packet_id), hold in list(self._slot_holds.items()):
            pkt = hold["packet"]
            progressed = (
                pkt.get("done", False)
                or int(pkt.get("hops", 0)) > int(hold["hops_before"])
                or float(pkt.get("rem_bits", 0.0))
                < float(hold["remaining_bits_before"]) - _EPS
            )
            if not progressed:
                conditions = dict(hold["conditions"])
                conditions["legal_candidate_without_service_progress"] = bool(
                    self._legal_candidates(sender)
                )
                if any(conditions.values()):
                    active = self._active_block.get(sender)
                    if (
                        active is not None
                        and int(active["hol_packet_id"]) == int(pkt["id"])
                    ):
                        active["legal_candidate_without_service_progress"] = bool(
                            active["legal_candidate_without_service_progress"]
                            or conditions["legal_candidate_without_service_progress"]
                        )
                    else:
                        self._start_or_update_block(
                            sender,
                            pkt,
                            hold["first_observed_seconds"],
                            conditions,
                            packet_engine,
                        )
                        self._decorate_block(sender, hold=hold)
            elif self._active_block.get(sender) is not None:
                self._active_block[sender]["service_progress_observed"] = True
                self._close_block(sender, end, packet_engine)
        if self._last_slot is not None:
            self._refresh_connectivity(
                packet_engine,
                end,
                self._last_slot["physical_reachable"],
                self._last_slot["mode_reachable"],
                {},
            )
        for sender in list(self._active_block):
            self._update_block_members(self._active_block[sender], packet_engine, end)
        self._last_time = end

    def finish(self, *, packet_engine, env, end_time, packet_metrics):
        end = float(end_time)
        for sender in list(self._active_block):
            self._close_block(sender, end, packet_engine, right_censored=True)
        for packet_id in list(self._current_segments):
            self._close_segment(packet_id, end)
        official_violations = {
            int(row["packet_id"]): row
            for row in packet_engine.packet_outcomes
            if bool(row.get("qos_eligible", False))
            and row.get("outcome") in {"late_delivered", "expired_dropped"}
        }
        missing = sorted(set(official_violations) - set(self._violations))
        if missing:
            raise AssertionError(
                "delay diagnostics missed authoritative violated packets: "
                f"{missing[:10]}"
            )
        events_by_hol = {}
        exposures_by_event = {}
        for event in self._blocking_events:
            events_by_hol.setdefault(int(event["hol_packet_id"]), []).append(event)
        for packet_id, intervals in self._exposure_intervals.items():
            for interval in intervals:
                exposures_by_event.setdefault(interval["event_id"], []).append((packet_id, interval))
        contexts = []
        for packet_id in sorted(official_violations):
            context = dict(self._violations[packet_id])
            intervals = self._exposure_intervals.get(packet_id, [])
            deadline = float(context["deadline_abs_seconds"])
            violation_time = float(context["first_violation_time_seconds"])
            cutoff = min(deadline, violation_time)
            pre = []
            post = []
            blocking_ids = []
            behind_locked = False
            for item in intervals:
                start, finish = float(item["start"]), float(item["end"])
                pre.append((start, min(finish, deadline)))
                post.append((max(start, deadline), finish))
                blocking_ids.append(item["event_id"])
                if (
                    item["locked_receiver_out_of_range"]
                    and start < min(finish, cutoff)
                ):
                    behind_locked = True
            segments = [
                segment for segment in self._segment_history.get(packet_id, [])
                if float(segment["entry_time_seconds"]) <= cutoff + _EPS
            ]
            lost_route = any(
                bool(segment["lost_route_while_queued"])
                and any(
                    transition["time_seconds"] <= cutoff + _EPS
                    and transition["from_mode_gs_reachable"] is True
                    and transition["to_mode_gs_reachable"] is False
                    for transition in segment["connectivity_transitions"]
                )
                for segment in segments
            )
            head_locked = any(
                int(event["hol_packet_id"]) == packet_id
                and bool(event["locked_receiver_out_of_range"])
                and float(event["start_time_seconds"])
                < min(
                    float(event["end_time_seconds"]), cutoff
                )
                for event in events_by_hol.get(packet_id, ())
            )
            transitions = [
                {
                    "segment_index": segment["segment_index"],
                    "uav_id": segment["uav_id"],
                    **transition,
                }
                for segment in segments
                for transition in segment["connectivity_transitions"]
                if transition["time_seconds"] <= cutoff + _EPS
            ]
            recovered = False
            route_loss_censored = False
            recovery_times = []
            for segment in segments:
                pending_loss = False
                for transition in segment["connectivity_transitions"]:
                    if transition["time_seconds"] > cutoff + _EPS:
                        continue
                    if transition["from_mode_gs_reachable"] and not transition["to_mode_gs_reachable"]:
                        pending_loss = True
                    elif not transition["from_mode_gs_reachable"] and transition["to_mode_gs_reachable"] and pending_loss:
                        recovered = True
                        recovery_times.append(float(transition["time_seconds"]))
                        pending_loss = False
                route_loss_censored |= pending_loss
            initial_physical = (
                segments[0]["initial_physical_gs_reachable"] if segments else None
            )
            initial_mode = (
                segments[0]["initial_mode_gs_reachable"] if segments else None
            )
            lost_times = [
                float(item["time_seconds"])
                for item in transitions
                if item["from_mode_gs_reachable"] is True
                and item["to_mode_gs_reachable"] is False
            ]
            context.update(
                pre_deadline_blocked_exposure_seconds=_merge_duration(pre),
                post_deadline_blocked_exposure_seconds=_merge_duration(post),
                blocking_event_ids=";".join(sorted(set(blocking_ids))),
                direct_locked_receiver_out_of_range_before_violation=bool(head_locked),
                behind_locked_receiver_out_of_range_hol_at_violation=bool(behind_locked),
                lost_mode_route_while_queued_before_violation=bool(lost_route),
                category_union=bool(head_locked or behind_locked or lost_route),
                connectivity_segment_count=len(segments),
                queue_entry_initial_physical_gs_reachable=initial_physical,
                queue_entry_initial_mode_gs_reachable=initial_mode,
                queue_entry_initially_without_mode_route=(
                    initial_mode is False
                ),
                connectivity_transition_count=len(transitions),
                route_recovered_before_deadline=bool(recovered),
                route_loss_right_censored=bool(route_loss_censored),
                lost_route_before_first_service=any(
                    bool(transition.get("before_first_service", False))
                    and transition["from_mode_gs_reachable"] is True
                    and transition["to_mode_gs_reachable"] is False
                    for transition in transitions
                ),
                first_route_loss_time_seconds=(
                    min(lost_times) if lost_times else None
                ),
                first_route_recovery_time_seconds=(
                    min(recovery_times) if recovery_times else None
                ),
                distance_broken_links=";".join(
                    sorted(
                        {
                            link
                            for transition in transitions
                            for link in transition.get("distance_broken_links", ())
                        }
                    )
                ),
                connectivity_transitions_json=json.dumps(
                    transitions, separators=(",", ":"), sort_keys=True
                ),
            )
            contexts.append(context)
        context_by_id = {int(row["packet_id"]): row for row in contexts}
        for event in self._blocking_events:
            event_start = float(event["start_time_seconds"])
            event_end = float(event["end_time_seconds"])
            affected = []
            for pid, interval in exposures_by_event.get(event["event_id"], ()):
                context = context_by_id.get(pid)
                if context is None:
                    continue
                when = float(context["first_violation_time_seconds"])
                join = float(interval["start"])
                # A packet already overdue when it joined this queue was not
                # made overdue while behind this HOL, even if the event spans
                # the same timestamp at another node.
                if join < min(when, float(context["deadline_abs_seconds"]), float(interval["end"])) and when <= float(interval["end"]) + _EPS:
                    affected.append(context)
            event["downstream_violated_packet_count"] = len(affected)
            event["downstream_violated_fov_count"] = sum(row["task_type"] == "FOV" for row in affected)
            event["downstream_violated_com_count"] = sum(row["task_type"] == "COM" for row in affected)
            head_context = context_by_id.get(int(event["hol_packet_id"]))
            event["hol_violated_during_event"] = bool(
                head_context is not None
                and event_start <= float(head_context["first_violation_time_seconds"]) + _EPS
                and event_end >= float(head_context["first_violation_time_seconds"]) - _EPS
            )
        official = {
            task: {
                "eligible": int(packet_metrics[task]["eligible_packets"]),
                "violated": int(packet_metrics[task]["violation_packets"]),
            }
            for task in ("FOV", "COM")
        }
        if sum(row["violated"] for row in official.values()) != len(contexts):
            raise AssertionError("diagnostic violation rows disagree with packet metrics")
        return {
            "schema_version": DELAY_DIAGNOSTIC_SCHEMA_VERSION,
            "scenario_id": self.scenario_id,
            "episode_index": self.episode_index,
            "routing_mode": self.routing_mode,
            "official_counts": official,
            "blocking_events": self._blocking_events,
            "violated_packets": contexts,
        }

    def _graphs(self, env, physical_masks):
        gs_id = self.num_uav
        physical = {}
        for sender in range(self.num_uav):
            mask = np.asarray(physical_masks[sender], dtype=bool)
            physical[sender] = {
                receiver
                for receiver in range(self.num_uav + 1)
                if receiver != sender and bool(mask[receiver])
            }
        if self.routing_mode == RANGE_PROGRESS_ROUTING_MODE:
            return physical, {key: set(value) for key, value in physical.items()}
        gs = np.asarray(env.GS_pos, dtype=float)
        distances = {
            uid: float(np.linalg.norm(np.asarray(env.uav_dict[uid].get_position()) - gs))
            for uid in range(self.num_uav)
        }
        mode = {}
        for sender, receivers in physical.items():
            mode[sender] = {
                receiver
                for receiver in receivers
                if (0.0 if receiver == gs_id else distances[receiver])
                < distances[sender]
            }
        return physical, mode

    def _refresh_connectivity(
        self, packet_engine, now, physical_reachable, mode_reachable, broken_edges
    ):
        # Topology is constant within a slot. Enqueue observers initialize new
        # packet segments; only nodes whose connectivity changed need a queue pass.
        for uav_id, queue in packet_engine.uav_queues.items():
            state = (int(uav_id) in physical_reachable, int(uav_id) in mode_reachable)
            if self._connectivity_states.get(int(uav_id)) == state:
                continue
            self._connectivity_states[int(uav_id)] = state
            for pkt in queue:
                if pkt is None or pkt.get("done", False):
                    continue
                packet_id = int(pkt["id"])
                if packet_id not in self._current_segments:
                    self.observe_uav_enqueue(pkt, uav_id, pkt.get("queue_enter_time", now))
                self._set_segment_connectivity(
                    pkt, int(uav_id), float(now), *state,
                    broken_edges.get(int(uav_id), ()),
                )

    def _set_segment_connectivity(self, pkt, uav_id, now, physical, mode, broken_edges):
        segment = self._current_segments[int(pkt["id"])]
        old_physical = segment["current_physical_gs_reachable"]
        old_mode = segment["current_mode_gs_reachable"]
        # At a movement/slot boundary an arrival may have been observed before
        # the new slot graph. Replace that provisional entry state at equal time.
        at_entry = abs(float(segment["entry_time_seconds"]) - now) <= _EPS
        if segment["initial_physical_gs_reachable"] is None or at_entry:
            segment["initial_physical_gs_reachable"] = physical
            segment["initial_mode_gs_reachable"] = mode
        elif old_physical is not None and (old_physical != physical or old_mode != mode):
            before_service = float(pkt.get("hop_bits_sent", 0.0)) <= _EPS
            segment["connectivity_transitions"].append({
                "time_seconds": now,
                "from_physical_gs_reachable": bool(old_physical),
                "to_physical_gs_reachable": bool(physical),
                "from_mode_gs_reachable": bool(old_mode),
                "to_mode_gs_reachable": bool(mode),
                "before_first_service": bool(before_service),
                "distance_broken_links": (
                    [f"{a}->{b}" for a, b in sorted(broken_edges)]
                    if old_mode and not mode else []
                ),
            })
            if old_mode and not mode:
                segment["lost_route_while_queued"] = True
                segment["lost_route_before_first_service"] |= before_service
                segment["distance_broken_links"].extend(
                    f"{a}->{b}" for a, b in sorted(broken_edges)
                )
            if not old_mode and mode and now <= float(pkt["deadline_abs"]) + _EPS:
                segment["route_recovered_before_deadline"] = True
        segment["current_physical_gs_reachable"] = physical
        segment["current_mode_gs_reachable"] = mode

    def _close_segment(self, packet_id, time_seconds):
        segment = self._current_segments.pop(int(packet_id), None)
        if segment is None:
            return
        segment["exit_time_seconds"] = float(time_seconds)
        segment["connectivity_state_unknown"] = (
            segment["initial_physical_gs_reachable"] is None
        )
        self._segment_history.setdefault(int(packet_id), []).append(segment)

    def _legal_candidates(self, sender):
        if self._last_slot is None:
            return []
        mask = self._last_slot["selection_masks"][int(sender)]
        return [
            int(candidate)
            for candidate in np.flatnonzero(mask)
            if int(candidate) != int(sender)
        ]

    def _blocking_conditions(self, env, pkt, sender):
        sender = int(sender)
        lock = pkt.get("hop_receiver")
        lock_out = bool(
            lock is not None
            and not env.is_routing_link_in_range(sender, int(lock))
        )
        physical = sender in self._last_slot["physical_reachable"]
        mode = sender in self._last_slot["mode_reachable"]
        legal = self._legal_candidates(sender)
        original = self._last_slot["original_effective_masks"][sender]
        applied = self._last_slot["applied_masks"][sender]
        guard_removed = any(
            bool(original[action]) and not bool(applied[action])
            for action in range(self.num_uav + 1)
            if action != sender
        )
        receiver_lock_excluded = bool(mode and not legal and lock is not None)
        mutual_guard_excluded = bool(mode and not legal and guard_removed)
        return {
            "locked_receiver_out_of_range": lock_out,
            "no_physical_gs_path": not physical,
            "physical_path_but_mode_excluded": physical and not mode,
            "receiver_lock_or_guard_excluded_actions": bool(
                receiver_lock_excluded or mutual_guard_excluded
            ),
            "receiver_lock_excluded_actions": receiver_lock_excluded,
            "mutual_guard_excluded_actions": mutual_guard_excluded,
            "legal_candidate_without_service_progress": False,
            "other_or_unknown": bool(
                mode and not legal and not receiver_lock_excluded and not mutual_guard_excluded
            ),
        }

    def _start_or_update_block(self, sender, pkt, start, conditions, packet_engine):
        sender = int(sender)
        active = self._active_block.get(sender)
        signature = tuple(sorted(key for key, value in conditions.items() if value))
        if active is not None and (
            int(active["hol_packet_id"]) != int(pkt["id"])
            or tuple(active["condition_signature"]) != signature
        ):
            self._close_block(sender, float(start), packet_engine)
            active = None
        if active is None:
            event_id = f"{self.scenario_id}:hol:{self._next_event_id}"
            self._next_event_id += 1
            active = {
                "event_id": event_id,
                "scenario_id": self.scenario_id,
                "episode_index": self.episode_index,
                "uav_id": sender,
                "hol_packet_id": int(pkt["id"]),
                "hol_task_type": str(pkt.get("task_type", "COM")),
                "start_time_seconds": float(start),
                "end_time_seconds": None,
                "condition_signature": signature,
                **{key: bool(value) for key, value in conditions.items()},
                "receiver_lock": (
                    None if pkt.get("hop_receiver") is None else int(pkt["hop_receiver"])
                ),
                "remaining_bits_at_start": float(pkt.get("rem_bits", 0.0)),
                "service_progress_observed": False,
                "partial_hop_started": bool(
                    float(pkt.get("hop_bits_sent", 0.0)) > _EPS
                ),
                "selected_action": int(self._last_slot["actions"][sender]),
                "actual_legal_next_hops": ";".join(
                    map(str, self._legal_candidates(sender))
                ),
                "physical_gs_reachable": bool(
                    sender in self._last_slot["physical_reachable"]
                ),
                "mode_gs_reachable": bool(
                    sender in self._last_slot["mode_reachable"]
                ),
                "locked_receiver_distance_m": None,
                "locked_receiver_in_range": None,
                "behind_members": {},
            }
            self._active_block[sender] = active
        self._update_block_members(active, packet_engine, float(start))

    def _decorate_block(self, sender, *, hold):
        active = self._active_block.get(int(sender))
        if active is None:
            return
        active["locked_receiver_distance_m"] = hold[
            "locked_receiver_distance_m"
        ]
        active["locked_receiver_in_range"] = hold["locked_receiver_in_range"]

    def _add_block_member(self, event, pkt, now):
        event["behind_members"].setdefault(int(pkt["id"]), {
            "join_time_seconds": max(
                float(event["start_time_seconds"]),
                float(pkt.get("queue_enter_time", now)),
            ),
            "task_type": str(pkt.get("task_type", "COM")),
            "deadline_abs_seconds": float(pkt.get("deadline_abs", now)),
        })

    def _update_block_members(self, event, packet_engine, now):
        # Initial members are captured once. Later FIFO arrivals are observed
        # by observe_uav_enqueue, avoiding repeated scans of a blocked backlog.
        if event.get("_members_initialized", False):
            return
        queue = packet_engine.uav_queues[int(event["uav_id"])]
        behind_head = False
        for pkt in queue:
            if int(pkt["id"]) == int(event["hol_packet_id"]):
                behind_head = True
            elif behind_head:
                self._add_block_member(event, pkt, now)
        event["_members_initialized"] = True

    def _close_block(self, sender, end, packet_engine, right_censored=False):
        event = self._active_block.pop(int(sender), None)
        if event is None:
            return
        self._update_block_members(event, packet_engine, float(end))
        event["end_time_seconds"] = max(float(end), float(event["start_time_seconds"]))
        event["duration_seconds"] = (
            event["end_time_seconds"] - float(event["start_time_seconds"])
        )
        event["right_censored"] = bool(right_censored)
        members = event.pop("behind_members")
        event.pop("_members_initialized", None)
        event.pop("condition_signature", None)
        event["behind_packet_count"] = len(members)
        event["behind_at_start_count"] = sum(
            abs(
                float(member["join_time_seconds"])
                - float(event["start_time_seconds"])
            )
            <= _EPS
            for member in members.values()
        )
        event["behind_joined_during_count"] = (
            len(members) - int(event["behind_at_start_count"])
        )
        event["behind_pre_deadline_exposure_seconds_sum"] = float(
            math.fsum(
                max(
                    min(
                        float(event["end_time_seconds"]),
                        float(member["deadline_abs_seconds"]),
                    )
                    - float(member["join_time_seconds"]),
                    0.0,
                )
                for member in members.values()
            )
        )
        event["behind_post_deadline_exposure_seconds_sum"] = float(
            math.fsum(
                max(
                    float(event["end_time_seconds"])
                    - max(
                        float(member["join_time_seconds"]),
                        float(member["deadline_abs_seconds"]),
                    ),
                    0.0,
                )
                for member in members.values()
            )
        )
        event["behind_packet_ids"] = ";".join(map(str, sorted(members)))
        for packet_id, member in members.items():
            self._exposure_intervals.setdefault(packet_id, []).append(
                {
                    "event_id": event["event_id"],
                    "start": float(member["join_time_seconds"]),
                    "end": float(event["end_time_seconds"]),
                    "locked_receiver_out_of_range": bool(
                        event["locked_receiver_out_of_range"]
                    ),
                }
            )
        self._blocking_events.append(event)

    def _queue_context(self, stage, node_id, queue, pkt):
        if not queue:
            return None, None
        signature = (len(queue), int(queue[0]["id"]), int(queue[-1]["id"]))
        key = (stage, node_id)
        cached = self._queue_index_cache.get(key)
        if cached is None or cached[0] != signature:
            cached = (signature, {int(row["id"]): i for i, row in enumerate(queue)})
            self._queue_index_cache[key] = cached
        return cached[1].get(int(pkt["id"])), queue[0]

    def _capture_violation(
        self, packet_engine, env, pkt, when, source, snapshot_override=None,
        hol_snapshot_override=None,
    ):
        packet_id = int(pkt["id"])
        if packet_id in self._violations:
            return
        stage = "unknown"
        node_id = None
        is_hol = None
        front_count = None
        hol = None
        if pkt.get("_queued_sr") is not None:
            stage = "SR"
            node_id = int(pkt["_queued_sr"])
            queue = packet_engine.sr_queues[node_id]
            index, hol = self._queue_context(stage, node_id, queue, pkt)
            front_count = index
            is_hol = index == 0
        elif pkt.get("_queued_uav") is not None:
            stage = "UAV"
            node_id = int(pkt["_queued_uav"])
            queue = packet_engine.uav_queues[node_id]
            index, hol = self._queue_context(stage, node_id, queue, pkt)
            front_count = index
            is_hol = index == 0
        elif bool(pkt.get("routing_eligible", False)):
            stage = "UAV_detached"
            node_id = int(pkt.get("current", -1))
        segment = self._current_segments.get(packet_id)
        actual_candidates = (
            self._legal_candidates(node_id)
            if stage == "UAV" and node_id is not None and self._last_slot is not None
            else []
        )
        snapshot_override = dict(snapshot_override or {})
        hol_override = dict(
            snapshot_override if hol is pkt else (hol_snapshot_override or {})
        )
        packet_remaining_bits = float(
            snapshot_override.get("remaining_bits", pkt.get("rem_bits", 0.0))
        )
        packet_hop_bits_sent = float(
            snapshot_override.get("hop_bits_sent", pkt.get("hop_bits_sent", 0.0))
        )
        self._violations[packet_id] = {
            "scenario_id": self.scenario_id,
            "episode_index": self.episode_index,
            "packet_id": packet_id,
            "task_type": str(pkt.get("task_type", "COM")),
            "generation_time_seconds": float(pkt.get("generation_time", 0.0)),
            "deadline_abs_seconds": float(pkt.get("deadline_abs", when)),
            "first_violation_time_seconds": float(when),
            "first_violation_observation_source": str(source),
            "first_violation_stage": stage,
            "first_violation_node_id": node_id,
            "uav_queue_enter_time_seconds": (
                float(pkt.get("queue_enter_time")) if stage == "UAV" else None
            ),
            "was_uav_hol": is_hol if stage == "UAV" else None,
            "packets_ahead": front_count if stage == "UAV" else None,
            "hol_packet_id": None if hol is None else int(hol["id"]),
            "packet_remaining_bits": packet_remaining_bits,
            "packet_hop_bits_sent": packet_hop_bits_sent,
            "packet_partial_hop_started": bool(packet_hop_bits_sent > _EPS),
            "packet_receiver_lock": (
                snapshot_override.get("receiver_lock", pkt.get("hop_receiver"))
            ),
            "hol_partial_hop_started": (
                None if hol is None else bool(float(hol_override.get("hop_bits_sent", hol.get("hop_bits_sent", 0.0))) > _EPS)
            ),
            "hol_remaining_bits": (
                None if hol is None else float(hol_override.get("remaining_bits", hol.get("rem_bits", 0.0)))
            ),
            "hol_hop_bits_sent": (
                None if hol is None else float(hol_override.get("hop_bits_sent", hol.get("hop_bits_sent", 0.0)))
            ),
            "hol_receiver_lock": (
                None if hol is None else hol_override.get("receiver_lock", hol.get("hop_receiver"))
            ),
            "physical_gs_reachable_at_violation": (
                None
                if segment is None
                else segment["current_physical_gs_reachable"]
            ),
            "mode_gs_reachable_at_violation": (
                None if segment is None else segment["current_mode_gs_reachable"]
            ),
            "actual_legal_next_hops_at_violation": ";".join(
                map(str, actual_candidates)
            ),
            "data_insufficient": bool(
                stage in {"unknown", "UAV_detached"}
                or (stage == "UAV" and (
                    segment is None
                    or segment["current_physical_gs_reachable"] is None
                ))
            ),
        }


class DelayDiagnosticRunWriter:
    """Stream episode diagnostics to two CSV files and one compact summary."""

    EVENT_FIELDS = (
        "event_id", "scenario_id", "episode_index", "uav_id",
        "hol_packet_id", "hol_task_type", "start_time_seconds",
        "end_time_seconds", "duration_seconds", "receiver_lock",
        "remaining_bits_at_start", "locked_receiver_out_of_range",
        "partial_hop_started", "locked_receiver_distance_m",
        "locked_receiver_in_range", "selected_action", "actual_legal_next_hops",
        "physical_gs_reachable", "mode_gs_reachable",
        "service_progress_observed",
        "no_physical_gs_path", "physical_path_but_mode_excluded",
        "receiver_lock_or_guard_excluded_actions",
        "receiver_lock_excluded_actions", "mutual_guard_excluded_actions",
        "legal_candidate_without_service_progress", "other_or_unknown",
        "behind_packet_count", "behind_packet_ids",
        "behind_at_start_count", "behind_joined_during_count",
        "behind_pre_deadline_exposure_seconds_sum",
        "behind_post_deadline_exposure_seconds_sum",
        "downstream_violated_packet_count", "downstream_violated_fov_count",
        "downstream_violated_com_count", "hol_violated_during_event",
        "right_censored",
    )
    PACKET_FIELDS = (
        "scenario_id", "episode_index", "packet_id", "task_type",
        "generation_time_seconds", "deadline_abs_seconds",
        "first_violation_time_seconds", "first_violation_observation_source",
        "first_violation_stage", "first_violation_node_id",
        "uav_queue_enter_time_seconds", "was_uav_hol", "packets_ahead",
        "hol_packet_id", "packet_partial_hop_started", "packet_receiver_lock",
        "packet_remaining_bits", "packet_hop_bits_sent",
        "hol_partial_hop_started", "hol_receiver_lock", "hol_remaining_bits",
        "hol_hop_bits_sent",
        "physical_gs_reachable_at_violation", "mode_gs_reachable_at_violation",
        "actual_legal_next_hops_at_violation",
        "pre_deadline_blocked_exposure_seconds",
        "post_deadline_blocked_exposure_seconds", "blocking_event_ids",
        "direct_locked_receiver_out_of_range_before_violation",
        "behind_locked_receiver_out_of_range_hol_at_violation",
        "lost_mode_route_while_queued_before_violation", "category_union",
        "connectivity_segment_count", "data_insufficient",
        "queue_entry_initial_physical_gs_reachable",
        "queue_entry_initial_mode_gs_reachable", "connectivity_transition_count",
        "queue_entry_initially_without_mode_route",
        "route_recovered_before_deadline", "route_loss_right_censored",
        "lost_route_before_first_service", "first_route_loss_time_seconds",
        "first_route_recovery_time_seconds", "distance_broken_links",
        "connectivity_transitions_json",
    )

    def __init__(self, output_directory):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.event_path = self.output_directory / "hol_blocking_events.csv"
        self.packet_path = self.output_directory / "violated_packet_context.csv"
        self.summary_path = self.output_directory / "delay_diagnostic_summary.json"
        self._event_handle = None
        self._packet_handle = None
        self._event_writer = None
        self._packet_writer = None
        self._episode_count = 0
        self._blocking_event_count = 0
        self._scenarios = set()
        self._groups = {}

    def __enter__(self):
        self._event_handle = self.event_path.open("w", encoding="utf-8", newline="")
        self._packet_handle = self.packet_path.open("w", encoding="utf-8", newline="")
        self._event_writer = csv.DictWriter(self._event_handle, fieldnames=self.EVENT_FIELDS)
        self._packet_writer = csv.DictWriter(self._packet_handle, fieldnames=self.PACKET_FIELDS)
        self._event_writer.writeheader()
        self._packet_writer.writeheader()
        return self

    def write_episode(self, payload):
        if payload.get("schema_version") != DELAY_DIAGNOSTIC_SCHEMA_VERSION:
            raise ValueError("delay diagnostic episode schema is incompatible")
        scenario = str(payload["scenario_id"])
        self._episode_count += 1
        self._blocking_event_count += len(payload["blocking_events"])
        self._scenarios.add(scenario)
        rows = payload["violated_packets"]
        official = payload["official_counts"]
        self._update_group(("ALL", "ALL"), rows, official, None)
        self._update_group((scenario, "ALL"), rows, official, None)
        for task in ("FOV", "COM"):
            self._update_group(("ALL", task), rows, official, task)
            self._update_group((scenario, task), rows, official, task)
        for row in payload["blocking_events"]:
            self._event_writer.writerow({field: row.get(field) for field in self.EVENT_FIELDS})
        for row in payload["violated_packets"]:
            self._packet_writer.writerow({field: row.get(field) for field in self.PACKET_FIELDS})
        self._event_handle.flush()
        self._packet_handle.flush()

    @staticmethod
    def _empty_group():
        return {
            "eligible": 0,
            "violated": 0,
            "uav_violated": 0,
            "stages": Counter(),
            "categories": Counter(),
            "uav_categories": Counter(),
            "overlaps": Counter(),
        }

    def _update_group(self, key, rows, official, task_type):
        selected = [
            row for row in rows
            if task_type is None or row["task_type"] == task_type
        ]
        tasks = (task_type,) if task_type is not None else ("FOV", "COM")
        group = self._groups.setdefault(key, self._empty_group())
        eligible = sum(official[task]["eligible"] for task in tasks)
        violated = sum(official[task]["violated"] for task in tasks)
        if violated != len(selected):
            raise AssertionError("summary violated denominator disagrees with contexts")
        group["eligible"] += int(eligible)
        group["violated"] += int(violated)
        group["uav_violated"] += sum(
            row["first_violation_stage"] == "UAV" for row in selected
        )
        group["stages"].update(row["first_violation_stage"] for row in selected)
        for row in selected:
            extra = {
                "no_physical_gs_path_at_first_violation": (
                    row["first_violation_stage"] == "UAV"
                    and row["physical_gs_reachable_at_violation"] is False
                ),
                "physical_path_but_mode_excluded_at_first_violation": (
                    row["first_violation_stage"] == "UAV"
                    and row["physical_gs_reachable_at_violation"] is True
                    and row["mode_gs_reachable_at_violation"] is False
                ),
                "mode_gs_path_exists_at_first_violation": (
                    row["first_violation_stage"] == "UAV"
                    and row["mode_gs_reachable_at_violation"] is True
                ),
            }
            for name, value in extra.items():
                group["categories"][name] += int(value)
                group["uav_categories"][name] += int(value)
            for name, field in (
                ("direct_locked_receiver_out_of_range", "direct_locked_receiver_out_of_range_before_violation"),
                ("behind_locked_receiver_out_of_range_hol", "behind_locked_receiver_out_of_range_hol_at_violation"),
                ("lost_mode_route_while_queued", "lost_mode_route_while_queued_before_violation"),
                ("deduplicated_union", "category_union"),
                ("data_insufficient", "data_insufficient"),
            ):
                if row["first_violation_stage"] == "UAV":
                    group["uav_categories"][name] += int(bool(row[field]))
            group["categories"]["direct_locked_receiver_out_of_range"] += int(
                bool(row["direct_locked_receiver_out_of_range_before_violation"])
            )
            group["categories"]["behind_locked_receiver_out_of_range_hol"] += int(
                bool(row["behind_locked_receiver_out_of_range_hol_at_violation"])
            )
            group["categories"]["lost_mode_route_while_queued"] += int(
                bool(row["lost_mode_route_while_queued_before_violation"])
            )
            group["categories"]["deduplicated_union"] += int(
                bool(row["category_union"])
            )
            group["categories"]["data_insufficient"] += int(
                bool(row["data_insufficient"])
            )
        category_fields = (
            "direct_locked_receiver_out_of_range_before_violation",
            "behind_locked_receiver_out_of_range_hol_at_violation",
            "lost_mode_route_while_queued_before_violation",
        )
        for row in selected:
            labels = [field for field in category_fields if bool(row[field])]
            label = "+".join(labels) if labels else "none"
            group["overlaps"][label] += 1

    def _group(self, key):
        group = self._groups.get(key, self._empty_group())
        eligible = int(group["eligible"])
        violated = int(group["violated"])
        uav_violated = int(group["uav_violated"])
        categories = group["categories"]
        return {
            "eligible_packet_count": int(eligible),
            "violated_packet_count": int(violated),
            "first_violation_uav_packet_count": int(uav_violated),
            "first_violation_stage_distribution": dict(group["stages"]),
            "category_overlap_distribution": dict(group["overlaps"]),
            "categories": {
                key: {
                    "packet_count": int(value),
                    "of_all_violated": {
                        "numerator": int(value),
                        "denominator": int(violated),
                        "ratio": _ratio(value, violated),
                    },
                    "of_first_violation_at_uav": {
                        "numerator": int(group["uav_categories"].get(key, 0)),
                        "denominator": int(uav_violated),
                        "ratio": _ratio(group["uav_categories"].get(key, 0), uav_violated),
                    },
                }
                for key, value in {
                    name: int(categories.get(name, 0))
                    for name in (
                        "direct_locked_receiver_out_of_range",
                        "behind_locked_receiver_out_of_range_hol",
                        "lost_mode_route_while_queued",
                        "deduplicated_union",
                        "data_insufficient",
                        "no_physical_gs_path_at_first_violation",
                        "physical_path_but_mode_excluded_at_first_violation",
                        "mode_gs_path_exists_at_first_violation",
                    )
                }.items()
            },
        }

    def close(self):
        if self._event_handle is None:
            return
        self._event_handle.close()
        self._packet_handle.close()
        scenarios = sorted(self._scenarios)
        summary = {
            "schema_version": DELAY_DIAGNOSTIC_SCHEMA_VERSION,
            "metadata": {
                "observational_only": True,
                "packet_identity": "scenario_id + packet_id",
                "physical_graph": (
                    "slot physical masks: finite positive-capacity U2U/U2G links "
                    "inside the authoritative communication range; packet locks excluded"
                ),
                "mode_graph": (
                    "physical graph plus only the selected routing-mode static rule; "
                    "gs_reachable requires strict GS-distance progress, range_progress does not"
                ),
                "packet_usable_next_hop": (
                    "the sender's held slot-boundary selection mask after receiver lock "
                    "and mutual guard; may refer to a previous HOL after mid-slot turnover; "
                    "current HOL/packet receiver locks are recorded separately"
                ),
                "connectivity_transition_scope": (
                    "packet context transitions and loss/recovery fields are clipped to "
                    "the earlier of the own deadline and first violation; recovery requires "
                    "a preceding observed loss in the same UAV queue segment"
                ),
                "deadline_boundary": (
                    "store-and-forward completion to GS at the same timestamp is processed "
                    "before the deadline; otherwise the first undelivered deadline crossing "
                    "is the diagnostic violation time"
                ),
                "blocking_flags_are_nonexclusive": True,
                "primary_classification_priority": [
                    "locked_receiver_out_of_range",
                    "no_physical_gs_path",
                    "physical_path_but_mode_excluded",
                    "receiver_lock_or_guard_excluded_actions",
                    "legal_candidate_without_service_progress",
                    "other_or_unknown",
                ],
                "causal_claim": (
                    "blocking and connectivity categories are observational exposure, "
                    "not proof that the exposure caused a deadline violation"
                ),
                "pre_deadline_exposure": (
                    "union of non-overlapping time intervals before the packet's own deadline"
                ),
            },
            "episode_count": int(self._episode_count),
            "blocking_event_count": int(self._blocking_event_count),
            "overall": self._group(("ALL", "ALL")),
            "by_task": {
                task: self._group(("ALL", task))
                for task in ("FOV", "COM")
            },
            "by_scenario": {
                scenario: {
                    "ALL": self._group((scenario, "ALL")),
                    "FOV": self._group((scenario, "FOV")),
                    "COM": self._group((scenario, "COM")),
                }
                for scenario in scenarios
            },
        }
        self.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._event_handle = None

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            if self._event_handle is not None:
                self._event_handle.close()
            if self._packet_handle is not None:
                self._packet_handle.close()

    def output_paths(self):
        return {
            "delay_diagnostic_summary_json": self.summary_path.resolve(),
            "hol_blocking_events_csv": self.event_path.resolve(),
            "violated_packet_context_csv": self.packet_path.resolve(),
        }
