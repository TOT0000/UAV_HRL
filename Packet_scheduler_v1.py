import heapq
import math
import os
import sys
from routing_modes import (
    DEFAULT_ROUTING_MODE, RANGE_PROGRESS_ROUTING_MODE, normalize_routing_mode,
)
from copy import deepcopy
from collections import defaultdict, deque
from dataclasses import replace
from Energy_model import EnergyConsumptionModel
from visual_sensing import VS_PACKET_MAX_BITS
from Channel_model import (
    ChannelModel,
    FADING_BLOCK_SECONDS,
    FADING_BLOCKS_PER_ROUTING_SLOT,
    ROUTING_SLOT_SECONDS,
    S2U_TX_POWER_DBM,
    U2U_U2G_TX_POWER_DBM,
    a2g_conditional_path_loss_db,
    block_capacity_profile_mbps,
    u2u_path_loss_db,
)
from centralized_movement import fov_task_geometry, fov_task_metrics
from communication_contract import (
    MAX_3D_COMMUNICATION_DISTANCE_M,
    normalized_gs_progress,
)
from experiment_config import (
    COM_SESSION_LIFECYCLE_VERSION,
    COM_PACKET_RATE_PER_SECOND,
    COM_PACKET_SIZE_BITS,
    FOV_EMA_LIFECYCLE_VERSION,
    PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS,
    PRODUCTION_TASK_DEADLINE_SECONDS,
    ROUTING_ACTION_FEATURE_GROUPS,
    ROUTING_REWARD_BITS_PER_UNIT,
)
from fov_ema_lifecycle import validate_fov_ema_state
import numpy as np


PACKET_ENGINE_CHECKPOINT_SCHEMA_VERSION = (
    "event-time-s2g-attempt-airtime-delivery-only-hop-diagnostics-v11"
)


def final_hop_delivered_bits(to_target, gs_id, bits_tx_used):
    if int(to_target) != int(gs_id):
        return 0.0
    return max(float(bits_tx_used), 0.0)


MAX_PACKET_HOPS = 20
PACKET_EPS = 1e-9
EVENT_TIME_EPS = 1e-12
EVENT_SERVICE_STALL_GUARD_LIMIT = 100000
TASK_DEADLINE_SECONDS = dict(PRODUCTION_TASK_DEADLINE_SECONDS)
EPISODE_INJECTION_CUTOFF_SECONDS = PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS


def event_time_tolerance_seconds(*values):
    """Scale-aware numerical tolerance, never a physical deadline grace period."""

    scale = max((abs(float(value)) for value in values), default=1.0)
    return max(EVENT_TIME_EPS, 32.0 * math.ulp(max(scale, 1.0)))


def complete_useful_bits_routing_reward(complete_useful_bits):
    """Convert complete GS-delivered useful bits into routing reward."""

    bits = float(complete_useful_bits)
    if not math.isfinite(bits) or bits < 0.0:
        raise ValueError("complete useful bits must be finite and non-negative")
    return bits / ROUTING_REWARD_BITS_PER_UNIT


def timely_useful_bits_routing_reward(timely_useful_bits):
    """Backward-compatible scalar converter; new code must pass complete bits."""

    return complete_useful_bits_routing_reward(timely_useful_bits)


def packet_useful_bits_for_routing_progress(pkt):
    """Return the immutable useful payload credited for each completed hop."""

    physical_bits = float(pkt["size_bits"])
    if not math.isfinite(physical_bits) or physical_bits < 0.0:
        raise ValueError("packet size_bits must be finite and non-negative")
    if "FOV" in str(pkt.get("task_type", "COM")).upper():
        return physical_bits * sanitize_capture_coverage_ratio(
            pkt.get("capture_coverage_ratio", 0.0)
        )
    return physical_bits


def completed_hop_gs_progress(env, sender, receiver):
    """Compute unclipped 3-D GS progress at the hop-completion instant."""

    sender = int(sender)
    receiver = int(receiver)
    gs_id = int(env.GS_ID)
    gs_position = tuple(float(value) for value in _routing_ground_station_position(env))
    sender_position = tuple(
        float(value) for value in env.uav_dict[sender].get_position()
    )
    receiver_position = (
        gs_position
        if receiver == gs_id
        else tuple(float(value) for value in env.uav_dict[receiver].get_position())
    )
    for name, position in (
        ("ground station", gs_position),
        ("sender", sender_position),
        ("receiver", receiver_position),
    ):
        if len(position) != 3 or not all(math.isfinite(value) for value in position):
            raise ValueError(f"{name} position must be finite and three-dimensional")
    return (
        math.dist(sender_position, gs_position)
        - math.dist(receiver_position, gs_position)
    ) / float(MAX_3D_COMMUNICATION_DISTANCE_M)


def _routing_ground_station_position(env):
    for attribute in ("GS_pos", "gs_position", "GS_POS"):
        if hasattr(env, attribute):
            return getattr(env, attribute)
    raise AttributeError("routing environment has no ground-station position")


def canonical_routing_gs_progress(env, sender, receiver):
    """Return the canonical soft GS progress for one routing action."""

    sender, receiver = int(sender), int(receiver)
    if receiver == sender:
        return 0.0
    gs_id = int(env.GS_ID)
    sender_position = env.uav_dict[sender].get_position()
    receiver_position = (
        None
        if receiver == gs_id
        else env.uav_dict[receiver].get_position()
    )
    return normalized_gs_progress(
        sender_position,
        receiver_position,
        _routing_ground_station_position(env),
        is_wait=False,
    )


def action_wise_gs_progress(env, sender):
    """Return UAV-0..UAV-(N-1),GS progress without applying link masks."""

    num_uav = int(env.num_UAV)
    if int(env.GS_ID) != num_uav:
        raise ValueError("canonical routing action order requires GS_ID == num_UAV")
    return np.asarray(
        [
            canonical_routing_gs_progress(env, sender, receiver)
            for receiver in range(num_uav + 1)
        ],
        dtype=float,
    )
FOV_PACKET_PAYLOAD_FACTOR = VS_PACKET_MAX_BITS


def sanitize_capture_coverage_ratio(value):
    """Freeze any invalid capture geometry as zero useful coverage."""

    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 1.0))


def fov_physical_packet_size_bits(image_quantity):
    """Fixed traffic-model maximum, independent of camera dimensions."""

    try:
        quantity = float(image_quantity)
    except (TypeError, ValueError):
        quantity = 0.0
    if not math.isfinite(quantity) or quantity < 0.0:
        quantity = 0.0
    payload = FOV_PACKET_PAYLOAD_FACTOR * min(quantity, 1.0)
    if not math.isfinite(payload) or payload < 0.0:
        raise RuntimeError("sanitized FOV physical packet size is invalid")
    return float(payload)


class BlockServiceCursor:
    """Consume one link's capacity profile in physical block/time order."""

    def __init__(
        self,
        capacity_profile_mbps,
        slot_start_time,
        *,
        track_actual_service_time=False,
    ):
        profile = np.asarray(capacity_profile_mbps, dtype=np.float64)
        if profile.shape != (FADING_BLOCKS_PER_ROUTING_SLOT,):
            raise ValueError("link service profile must contain exactly 50 blocks")
        if np.any(profile < 0.0) or not np.all(np.isfinite(profile)):
            raise ValueError("link service profile must be finite and non-negative")
        self.profile_mbps = profile
        self.capacity_bps = profile * 1e6
        self.slot_start_time = float(slot_start_time)
        self.block_index = 0
        self.used_bits_in_block = 0.0
        self.total_consumed_bits = 0.0
        self.track_actual_service_time = bool(track_actual_service_time)
        self.last_consumed_service_seconds = 0.0
        self.total_budget_bits = float(
            np.sum(self.capacity_bps * FADING_BLOCK_SECONDS)
        )

    def _advance_empty_or_exhausted(self):
        while self.block_index < FADING_BLOCKS_PER_ROUTING_SLOT:
            block_budget = (
                self.capacity_bps[self.block_index] * FADING_BLOCK_SECONDS
            )
            if block_budget - self.used_bits_in_block > PACKET_EPS:
                break
            self.block_index += 1
            self.used_bits_in_block = 0.0

    def current_time(self):
        self._advance_empty_or_exhausted()
        if self.block_index >= FADING_BLOCKS_PER_ROUTING_SLOT:
            return self.slot_start_time + ROUTING_SLOT_SECONDS
        capacity_bps = float(self.capacity_bps[self.block_index])
        offset = (
            self.used_bits_in_block / capacity_bps
            if capacity_bps > 0.0
            else 0.0
        )
        return (
            self.slot_start_time
            + self.block_index * FADING_BLOCK_SECONDS
            + offset
        )

    @property
    def remaining_bits(self):
        return max(self.total_budget_bits - self.total_consumed_bits, 0.0)

    def consume(self, requested_bits):
        requested = max(float(requested_bits), 0.0)
        consumed = 0.0
        actual_service_seconds = 0.0
        completion_time = self.current_time()
        while requested - consumed > PACKET_EPS:
            self._advance_empty_or_exhausted()
            if self.block_index >= FADING_BLOCKS_PER_ROUTING_SLOT:
                break
            capacity_bps = float(self.capacity_bps[self.block_index])
            block_budget = capacity_bps * FADING_BLOCK_SECONDS
            available = max(block_budget - self.used_bits_in_block, 0.0)
            if available <= PACKET_EPS or capacity_bps <= 0.0:
                self.block_index += 1
                self.used_bits_in_block = 0.0
                continue
            used = min(requested - consumed, available)
            self.used_bits_in_block += used
            consumed += used
            self.total_consumed_bits += used
            if self.track_actual_service_time:
                actual_service_seconds += used / capacity_bps
            completion_time = (
                self.slot_start_time
                + self.block_index * FADING_BLOCK_SECONDS
                + self.used_bits_in_block / capacity_bps
            )
        self.last_consumed_service_seconds = float(actual_service_seconds)
        return float(consumed), float(completion_time)



PACKET_DEADLINE_POLICY_DROP = "drop_at_target_delay_v1"
PACKET_DEADLINE_POLICY_CONTINUE = "continue_until_episode_end_v1"


class PacketEngine:
    # Private equivalence/benchmark hook. Production always uses the index;
    # tests can select the retained linear reference path without a CLI or a
    # separate comparison method.
    _DEADLINE_INDEX_ENABLED = True
    # Private equivalence/benchmark hook. Production keeps a slot-local active
    # link view until an authoritative queue mutation changes a HOL candidate.
    _EVENT_SERVICE_CACHE_ENABLED = True

    def __init__(
        self,
        num_uav,
        step_time=0.25,
        E_max=10000,
        task_deadlines_seconds=None,
        injection_cutoff_seconds=EPISODE_INJECTION_CUTOFF_SECONDS,
        enable_packet_diagnostic_artifacts=False,
        packet_deadline_policy=PACKET_DEADLINE_POLICY_DROP,
        routing_mode=DEFAULT_ROUTING_MODE,
        delay_diagnostic_observer=None,
    ):
        self.routing_mode = normalize_routing_mode(routing_mode)
        self.step_time = float(step_time)
        if not np.isclose(
            self.step_time, ROUTING_SLOT_SECONDS, rtol=0.0, atol=1e-12
        ):
            raise ValueError("packet service slot is fixed at 0.25 seconds")
        self.num_UAV = num_uav
        self.enable_packet_diagnostic_artifacts = bool(
            enable_packet_diagnostic_artifacts
        )
        self.delay_diagnostic_observer = delay_diagnostic_observer
        if packet_deadline_policy not in {
            PACKET_DEADLINE_POLICY_DROP,
            PACKET_DEADLINE_POLICY_CONTINUE,
        }:
            raise ValueError(f"unsupported packet deadline policy: {packet_deadline_policy}")
        self.packet_deadline_policy = str(packet_deadline_policy)
        self.allow_late_delivery = (
            self.packet_deadline_policy == PACKET_DEADLINE_POLICY_CONTINUE
        )
        deadlines = dict(TASK_DEADLINE_SECONDS)
        if task_deadlines_seconds is not None:
            deadlines.update(
                {
                    self._task_norm(task): float(value)
                    for task, value in dict(task_deadlines_seconds).items()
                }
            )
        if set(deadlines) != {"FOV", "COM"} or any(
            not np.isfinite(value) or value <= 0.0
            for value in deadlines.values()
        ):
            raise ValueError("task deadlines must contain positive FOV and COM seconds")
        self.task_deadlines_seconds = deadlines
        self.injection_cutoff_seconds = float(injection_cutoff_seconds)
        if (
            not np.isfinite(self.injection_cutoff_seconds)
            or self.injection_cutoff_seconds < 0.0
        ):
            raise ValueError("packet injection cutoff must be finite and non-negative")
        self._next_pkt_id = 0
        self._active_idx = set()
        # Pool indices for live packets that have crossed the SR/UAV boundary
        # into UAV routing.  Unlike _active_idx, this intentionally excludes
        # SR FIFO packets and direct S2G traffic so max-hop cleanup never has
        # to copy or sort the (potentially very large) source backlog.
        self._routing_active_idx = set()
        # Episode-local canonical QoS deadline population used by the
        # reassignment trigger.  Records survive packet-pool slot cleanup, so
        # a window includes packets still at an SR/UAV and terminal packets
        # exactly once without scanning live queues.
        self._performance_deadline_records = {}
        self._performance_deadline_buckets = {}
        self._deadline_index_enabled = bool(self._DEADLINE_INDEX_ENABLED)
        self._reset_deadline_index()
        self._event_service_cache_enabled = bool(
            self._EVENT_SERVICE_CACHE_ENABLED
        )
        self._queue_topology_revision = 0
        self._queue_topology_events = []
        self._event_service_counters = {
            "active_link_queries": 0,
            "active_link_full_scans": 0,
            "active_link_cache_hits": 0,
            "active_link_incremental_updates": 0,
            "active_link_nodes_rechecked": 0,
            "allocation_rebuilds": 0,
            "resource_bandwidth_serializations": 0,
        }

        # PacketManager
        self.packet_pool = []
        self.inject_buffer = defaultdict(float)
        self.source_buffer = defaultdict(float)
        # Authoritative fixed-interval generation clocks.  Future events are
        # represented only by these clocks and do not become packets until
        # their event time is reached by the slot event loop.
        self.generation_clocks = {}

        # The global pool is only a lifecycle/statistics index. Forwarding order
        # is owned by one aggregate FIFO per UAV and may mix FOV and COM packets.
        self.uav_queues = {uav_id: deque() for uav_id in range(num_uav)}
        self.sr_queues = defaultdict(deque)
        self.s2u_backlog_bits = defaultdict(float)
        self.s2u_partial_transmissions = 0
        self.s2u_completed_packets = 0
        self.s2g_completed_packets = 0
        self.sr_first_hop_switch_count = 0
        self.sr_first_hop_retransmitted_bits = 0.0

        # === Dual-Queue backlog tracking (no weights) ===
        # backlog_bits_by_task[node_id][task] stores SUM of remaining bits at that node for that task.
        # task ∈ {"FOV","COM"}; unknown tasks are mapped to "COM".
        self.backlog_bits = defaultdict(float)

        # 能量模型（假設你的 EnergyConsumptionModel 需要 N_u）
        self.energy_model = EnergyConsumptionModel(E_max=E_max, N_u=self.num_UAV)

        # LinkEstimator / 統計
        self.buffer_info = {}
        self.actual_backlog = {}
        self.forwarding_rate = {}
        self.total_delivered = 0
        self.total_violated = 0
        self.fov_delivered= 0
        self.com_delivered= 0
        self.energy = E_max
        self.last_energy = E_max
        self.MAX_ACTIVE_HIGH = 50000
        self.MAX_ACTIVE_LOW  = 20000
        self.backpressure_on = False

        self.done_delay_buf = []
        self.done_type_buf  = []
        self.DELAY_CHUNK = 50000
        self.delay_chunk_id = 0
        self.fov_delivered = 0
        self.com_delivered = 0
        self.fov_violated = 0
        self.com_violated = 0
        self.partial_transmissions = 0
        self.raw_final_hop_bits = 0.0
        self.timely_goodput_bits = 0.0
        self.fov_generated_raw_bits = 0.0
        self.fov_timely_delivered_raw_bits = 0.0
        self.fov_timely_useful_bits = 0.0
        self.fov_capture_coverage_sum = 0.0
        self.fov_capture_coverage_count = 0
        self.fov_zero_coverage_packet_count = 0
        self.com_timely_delivered_bits = 0.0
        self.total_timely_useful_bits = 0.0
        self.fov_late_delivered_raw_bits = 0.0
        self.fov_late_useful_bits = 0.0
        self.com_late_delivered_bits = 0.0
        self.total_late_useful_bits = 0.0
        self.total_all_useful_bits = 0.0
        self.delivery_path_packet_counts = defaultdict(int)
        self.delivery_path_useful_bits = defaultdict(float)
        self.routing_progress_reward_total = 0.0
        self.routing_positive_progress_reward_total = 0.0
        self.routing_negative_progress_reward_total = 0.0
        self.completed_uav_hop_count = 0
        self.cross_slot_completed_uav_hop_count = 0
        self.wait_actions = 0
        self.deadline_drops = 0
        self.link_slot_budget_violations = 0
        self.generated_packet_counts = {"FOV": 0, "COM": 0}
        self.eligible_packet_counts = {"FOV": 0, "COM": 0}
        self.sr_admission_drop_count = 0
        self.routing_stage_eligible_packet_counts = {"FOV": 0, "COM": 0}
        self.routing_stage_violation_counts = {"FOV": 0, "COM": 0}
        self.routing_immediate_cost_sum = 0.0
        self.pre_routing_violation_count = 0
        self.com_sessions = {}
        self.packet_outcomes = []

        self.bp_skip_inject_steps = 0
        # self.max_packets = 3000

        # （可選）保留 GC 參數，未使用也無妨
        self._active_gc_every = 50
        # （可選）保留 GC 參數，未使用也無妨
        self._active_gc_every = 50
        self.delay_log = []  
        self.type_delay_accum = {
            "FOV": {"sum_queue": 0.0, "sum_tx": 0.0, "sum_total": 0.0, "count": 0},
            "COM": {"sum_queue": 0.0, "sum_tx": 0.0, "sum_total": 0.0, "count": 0},
        }
        # Routing-observation history is episode-scoped. It must not leak from
        # one manifest scenario into the next when this engine is reused.
        self.fov_ema = {}
        self.fov_ema_initialized = set()
        self.fov_previous_footprints = {}
        self.fov_ema_transition_marker = None
        self.fov_footprint_transition_marker = None
        self.fov_ema_update_count = 0
        self.norm_cfg = dict(
            D_MAX=3.0,
            B_MAX=2e6,
            ETA_MAX=60.0,
            ema_alpha=0.7,
        )

    def _reset_deadline_index(self):
        """Reset the episode-local, reconstructible deadline index."""

        self._deadline_heap = []
        self._deadline_entries = {}
        self._queue_cleanup_pending = False
        self._deadline_index_counters = {
            "expiration_checks": 0,
            "nearest_deadline_queries": 0,
            "lightweight_heap_queries": 0,
            "full_scans": 0,
            "uav_queue_entries_visited": 0,
            "sr_queue_entries_visited": 0,
            "detached_entries_visited": 0,
            "linear_active_packet_visits": 0,
            "stale_heap_entries_removed": 0,
            "heap_compactions": 0,
            "index_rebuilds": 0,
        }

    def _register_packet_deadline(self, pkt):
        if not self._deadline_index_enabled:
            return
        deadline_abs = pkt.get("deadline_abs")
        if deadline_abs is None:
            return
        deadline_abs = float(deadline_abs)
        packet_id = int(pkt["id"])
        pool_idx = int(pkt["_pool_idx"])
        entry = (deadline_abs, packet_id, pool_idx)
        self._deadline_entries[packet_id] = (deadline_abs, pool_idx)
        heapq.heappush(self._deadline_heap, entry)

    def _discard_packet_deadline(self, pkt):
        if not self._deadline_index_enabled:
            return
        packet_id = pkt.get("id")
        if packet_id is not None:
            self._deadline_entries.pop(int(packet_id), None)
        self._compact_deadline_heap_if_needed()

    def _compact_deadline_heap_if_needed(self):
        # Lazy deletion normally removes entries within 10--15 ms. Compact
        # unusually stale heaps so custom long-deadline runs remain bounded.
        active_entries = len(self._deadline_entries)
        if len(self._deadline_heap) > max(256, 4 * active_entries + 64):
            self._deadline_heap = [
                (deadline, entry_packet_id, pool_idx)
                for entry_packet_id, (deadline, pool_idx) in (
                    self._deadline_entries.items()
                )
            ]
            heapq.heapify(self._deadline_heap)
            self._deadline_index_counters["heap_compactions"] += 1

    def _set_packet_deadline(self, pkt, deadline_abs):
        """Update a live packet deadline and its runtime index atomically."""

        deadline_abs = float(deadline_abs)
        if not math.isfinite(deadline_abs):
            raise ValueError("packet deadline must be finite")
        performance_record = self._performance_deadline_records.get(
            int(pkt.get("id", -1))
        )
        if performance_record is not None:
            if hasattr(self, "_performance_slot_deadline_buckets"):
                self._deadline_slot_index_remove(performance_record)
            old_bucket_id = int(performance_record["deadline_bucket"])
            old_bucket = self._performance_deadline_buckets[old_bucket_id]
            old_bucket["eligible_packets"] -= 1
            old_bucket["timely_packets"] -= int(
                bool(performance_record["timely_delivered"])
            )
            if not old_bucket["eligible_packets"]:
                self._performance_deadline_buckets.pop(old_bucket_id)
            new_bucket_id = int(
                math.ceil(
                    deadline_abs
                    - event_time_tolerance_seconds(deadline_abs, deadline_abs)
                )
            )
            new_bucket = self._performance_deadline_buckets.setdefault(
                new_bucket_id, {"eligible_packets": 0, "timely_packets": 0}
            )
            new_bucket["eligible_packets"] += 1
            new_bucket["timely_packets"] += int(
                bool(performance_record["timely_delivered"])
            )
            performance_record["deadline_abs"] = deadline_abs
            performance_record["deadline_bucket"] = new_bucket_id
            if hasattr(self, "_performance_slot_deadline_buckets"):
                self._deadline_slot_index_insert(performance_record)
        pkt["deadline_abs"] = deadline_abs
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_deadline_changed(pkt)
        if not self._deadline_index_enabled or pkt.get("done", False):
            return
        pool_idx = int(pkt.get("_pool_idx", -1))
        if pool_idx not in self._active_idx:
            return
        packet_id = int(pkt["id"])
        self._deadline_entries.pop(packet_id, None)
        self._register_packet_deadline(pkt)
        self._compact_deadline_heap_if_needed()

    def _deadline_entry_is_valid(self, entry):
        deadline_abs, packet_id, pool_idx = entry
        if self._deadline_entries.get(packet_id) != (deadline_abs, pool_idx):
            return False
        if not (0 <= pool_idx < len(self.packet_pool)):
            return False
        pkt = self.packet_pool[pool_idx]
        return bool(
            pkt is not None
            and not pkt.get("done", False)
            and pool_idx in self._active_idx
            and int(pkt.get("id", -1)) == packet_id
            and float(pkt.get("deadline_abs", float("nan"))) == deadline_abs
        )

    def _peek_packet_deadline(self):
        self._deadline_index_counters["lightweight_heap_queries"] += 1
        while self._deadline_heap:
            entry = self._deadline_heap[0]
            if self._deadline_entry_is_valid(entry):
                return float(entry[0])
            heapq.heappop(self._deadline_heap)
            deadline_abs, packet_id, pool_idx = entry
            if self._deadline_entries.get(packet_id) == (deadline_abs, pool_idx):
                self._deadline_entries.pop(packet_id, None)
            self._deadline_index_counters["stale_heap_entries_removed"] += 1
        return float("inf")

    @staticmethod
    def _deadline_is_due(deadline_abs, current_time, inclusive):
        tolerance = event_time_tolerance_seconds(current_time, deadline_abs)
        return (
            current_time >= deadline_abs - tolerance
            if inclusive
            else current_time > deadline_abs + tolerance
        )

    def _has_due_packet_deadline(self, current_time, inclusive=True):
        deadline_abs = self._peek_packet_deadline()
        return bool(
            math.isfinite(deadline_abs)
            and self._deadline_is_due(
                deadline_abs, float(current_time), bool(inclusive)
            )
        )

    def next_packet_deadline(self, current_time=None):
        """Return the nearest live deadline without changing packet state."""

        self._deadline_index_counters["nearest_deadline_queries"] += 1
        if self.allow_late_delivery:
            return float("inf")
        if self._deadline_index_enabled:
            return self._peek_packet_deadline()
        active_packets = self.get_active_packets()
        self._deadline_index_counters["linear_active_packet_visits"] += len(
            active_packets
        )
        if current_time is None:
            return min(
                (float(pkt["deadline_abs"]) for pkt in active_packets),
                default=float("inf"),
            )
        current_time = float(current_time)
        return min(
            (
                float(pkt["deadline_abs"])
                for pkt in active_packets
                if float(pkt["deadline_abs"]) > current_time
            ),
            default=float("inf"),
        )

    def _rebuild_deadline_index(self):
        """Reconstruct the runtime index from authoritative active packets."""

        self._deadline_heap = []
        self._deadline_entries = {}
        for pkt in self.get_active_packets():
            self._register_packet_deadline(pkt)
        self._deadline_index_counters["index_rebuilds"] += 1

    def deadline_index_statistics(self):
        """Return lightweight counters for tests and coarse benchmarks."""

        return {
            "enabled": bool(self._deadline_index_enabled),
            **{
                key: int(value)
                for key, value in self._deadline_index_counters.items()
            },
            "heap_entries": int(len(self._deadline_heap)),
            "live_entries": int(len(self._deadline_entries)),
        }

    def _fov_observation_sample(
        self,
        env,
        uav_id,
        *,
        previous_footprint,
        current_footprint,
        visited_snapshot=None,
    ):
        """Compute one physical-map sample without mutating engine or environment."""

        if current_footprint is None:
            return {"overlap": 0.0, "unvisited": 0.0, "frontier": 0.0}
        bx_min, bx_max, by_min, by_max = current_footprint
        bitmap = (
            env.visited_bitmap
            if visited_snapshot is None
            else np.asarray(visited_snapshot, dtype=bool)
        )
        if bitmap.shape != env.visited_bitmap.shape:
            raise ValueError("FOV observation snapshot shape is incompatible")
        patch = bitmap[bx_min : bx_max + 1, by_min : by_max + 1]
        fov_cells = max(1, (bx_max - bx_min + 1) * (by_max - by_min + 1))
        unvisited = float((~patch).mean()) if patch.size else 0.0
        if patch.size:
            border = np.concatenate(
                [patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]]
            )
            frontier = float((~border).mean())
        else:
            frontier = 0.0
        if previous_footprint is None:
            overlap = 0.0
        else:
            lbx0, lbx1, lby0, lby1 = previous_footprint
            ix0, iy0 = max(bx_min, lbx0), max(by_min, lby0)
            ix1, iy1 = min(bx_max, lbx1), min(by_max, lby1)
            intersection = (
                (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
                if ix1 >= ix0 and iy1 >= iy0
                else 0
            )
            overlap = intersection / float(fov_cells)
        return {
            "overlap": float(overlap),
            "unvisited": float(unvisited),
            "frontier": float(frontier),
        }

    @staticmethod
    def _copy_footprint(footprint):
        if footprint is None:
            return None
        values = tuple(int(value) for value in footprint)
        if len(values) != 4:
            raise ValueError("FOV footprint must contain four grid indices")
        return values

    def _fov_transitions_by_uav(self, footprint_transitions):
        transitions_by_uav = {}
        for transition in footprint_transitions:
            uav_id = int(transition.uav_id)
            if not 0 <= uav_id < self.num_UAV:
                raise ValueError(f"FOV transition UAV ID is out of range: {uav_id}")
            if uav_id in transitions_by_uav:
                raise ValueError(f"duplicate FOV transition for UAV {uav_id}")
            transitions_by_uav[uav_id] = transition
        return transitions_by_uav

    def _resolved_transition_footprints(self, transition):
        uav_id = int(transition.uav_id)
        committed_previous = self.fov_previous_footprints.get(uav_id)
        transition_previous = self._copy_footprint(
            transition.previous_footprint
        )
        if transition_previous is None:
            previous = committed_previous
        elif (
            committed_previous is not None
            and transition_previous != committed_previous
        ):
            raise RuntimeError(
                f"FOV previous footprint is inconsistent for UAV {uav_id}"
            )
        else:
            previous = transition_previous
        return previous, self._copy_footprint(transition.current_footprint)

    def _commit_fov_footprints(self, env, current_footprints):
        for uav_id, footprint in current_footprints.items():
            self.fov_previous_footprints[uav_id] = footprint
            env.uav_dict[uav_id].last_box_idx = footprint

    def process_fov_transitions(
        self,
        env,
        transition_marker,
        footprint_transitions=(),
        *,
        force_ema=False,
    ):
        """Consume one complete immutable participant batch after map commit."""

        marker = str(transition_marker)
        if marker in {
            self.fov_footprint_transition_marker,
            self.fov_ema_transition_marker,
        }:
            return False
        transitions_by_uav = self._fov_transitions_by_uav(
            footprint_transitions
        )
        should_advance_ema = bool(force_ema) or any(
            bool(transition.coverage_contributor)
            and bool(transition.map_changed)
            for transition in transitions_by_uav.values()
        )
        expected_participants = set(range(self.num_UAV))
        if set(transitions_by_uav) != expected_participants:
            raise RuntimeError(
                "FOV boundary requires one pre-commit sample for every UAV"
            )

        if not should_advance_ema:
            current_footprints = {}
            for uav_id, transition in transitions_by_uav.items():
                _previous, current = self._resolved_transition_footprints(
                    transition
                )
                current_footprints[uav_id] = current
            self._commit_fov_footprints(env, current_footprints)
            self.fov_footprint_transition_marker = marker
            return False

        samples = {}
        current_footprints = {}
        for uav_id in range(self.num_UAV):
            transition = transitions_by_uav[uav_id]
            previous, current = self._resolved_transition_footprints(
                transition
            )
            previous = self._copy_footprint(previous)
            current = self._copy_footprint(current)
            if any(
                value is None
                for value in (
                    transition.raw_overlap,
                    transition.raw_unvisited,
                    transition.raw_frontier,
                )
            ):
                raise RuntimeError(
                    "FOV EMA transition lacks an immutable pre-commit sample"
                )
            samples[uav_id] = {
                "overlap": float(transition.raw_overlap),
                "unvisited": float(transition.raw_unvisited),
                "frontier": float(transition.raw_frontier),
            }
            current_footprints[uav_id] = current

        alpha = float(self.norm_cfg["ema_alpha"])
        for uav_id in range(self.num_UAV):
            sample = samples[uav_id]
            previous = self.fov_ema.get(
                uav_id, {"overlap": 0.0, "unvisited": 0.0, "frontier": 0.0}
            )
            self.fov_ema[uav_id] = {
                field: alpha * float(previous[field])
                + (1.0 - alpha) * float(sample[field])
                for field in ("overlap", "unvisited", "frontier")
            }
            self.fov_ema_initialized.add(uav_id)
        self._commit_fov_footprints(env, current_footprints)
        self.fov_ema_transition_marker = marker
        self.fov_footprint_transition_marker = marker
        self.fov_ema_update_count += 1
        return True

    def update_fov_ema(self, env, transition_marker, footprint_transitions=()):
        """Compatibility entry point for a known map-changing/reset transition."""

        snapshot = env.visited_bitmap.copy()
        supplied = self._fov_transitions_by_uav(footprint_transitions)
        frozen = []
        for uav_id in range(self.num_UAV):
            transition = supplied.get(uav_id)
            if transition is None:
                transition = env.mark_search_coverage(
                    uav_id,
                    visited_snapshot=snapshot,
                    commit=False,
                    coverage_contributor=env.is_search_contributor(uav_id),
                )
            if any(
                value is None
                for value in (
                    transition.raw_overlap,
                    transition.raw_unvisited,
                    transition.raw_frontier,
                )
            ):
                previous, current = self._resolved_transition_footprints(
                    transition
                )
                sample = self._fov_observation_sample(
                    env,
                    uav_id,
                    previous_footprint=previous,
                    current_footprint=current,
                    visited_snapshot=snapshot,
                )
                transition = replace(
                    transition,
                    raw_overlap=sample["overlap"],
                    raw_unvisited=sample["unvisited"],
                    raw_frontier=sample["frontier"],
                )
            frozen.append(transition)
        return self.process_fov_transitions(
            env,
            transition_marker,
            frozen,
            force_ema=True,
        )

    def _fov_ema_values(self, uav_id):
        values = self.fov_ema.get(
            int(uav_id),
            {"overlap": 0.0, "unvisited": 0.0, "frontier": 0.0},
        )
        return tuple(
            float(values[field])
            for field in ("overlap", "unvisited", "frontier")
        )

    def fov_ema_state(self):
        return {
            "lifecycle_version": FOV_EMA_LIFECYCLE_VERSION,
            "values": {
                str(uav_id): dict(values)
                for uav_id, values in sorted(self.fov_ema.items())
            },
            "initialized_uav_ids": sorted(self.fov_ema_initialized),
            "previous_footprints": {
                str(uav_id): list(footprint) if footprint is not None else None
                for uav_id, footprint in sorted(
                    self.fov_previous_footprints.items()
                )
            },
            "transition_marker": self.fov_ema_transition_marker,
            "footprint_transition_marker": (
                self.fov_footprint_transition_marker
            ),
            "update_count": int(self.fov_ema_update_count),
        }

    def load_fov_ema_state(self, state, env=None):
        validated = validate_fov_ema_state(state, num_uav=self.num_UAV)
        self.fov_ema = validated["values"]
        self.fov_ema_initialized = validated["initialized_uav_ids"]
        self.fov_previous_footprints = validated["previous_footprints"]
        if env is not None:
            for uav_id in range(self.num_UAV):
                env.uav_dict[uav_id].last_box_idx = (
                    self.fov_previous_footprints.get(uav_id)
                )
        self.fov_ema_transition_marker = validated["transition_marker"]
        self.fov_footprint_transition_marker = validated[
            "footprint_transition_marker"
        ]
        self.fov_ema_update_count = validated["update_count"]
    # （可選）若要用到才保留；否則刪掉它避免 self.num_UAV 未定義
    def initialize_packet_buffer(self, num_pkt):
        self.packet_buffer = {
            uav_id: [{"source": uav_id + 1, "hops": 0, "done": False}
                     for _ in range(num_pkt)]
            for uav_id in range(self.num_UAV + 1)              # ★ 用 self.num_UAV
        }
        self.source_uavs = set(self.packet_buffer.keys())

    def recompute_backlog_for_assertion(self, uav_id):
        """Recompute one queue's backlog for tests and debug assertions only."""

        if not (0 <= int(uav_id) < self.num_UAV):
            return 0.0
        queue = self.uav_queues[int(uav_id)]
        total = sum(
            max(float(pkt.get("rem_bits", 0.0)), 0.0)
            for pkt in queue
            if pkt is not None and not pkt.get("done", False)
        )
        return max(float(total), 0.0)

    def _sync_backlog(self, uav_id):
        """Test-only compatibility helper; never call from the training hot path."""

        uav_id = int(uav_id)
        total = self.recompute_backlog_for_assertion(uav_id)
        if 0 <= uav_id < self.num_UAV:
            self.backlog_bits[uav_id] = total
        return total

    def _decrease_backlog(self, uav_id, bits):
        uav_id = int(uav_id)
        self.backlog_bits[uav_id] = max(
            float(self.backlog_bits.get(uav_id, 0.0))
            - max(float(bits), 0.0),
            0.0,
        )

    def _mark_queue_topology_changed(self, *, uav_id=None, sr_id=None):
        self._queue_topology_revision += 1
        if uav_id is not None:
            event = ("uav", int(uav_id))
        elif sr_id is not None:
            event = ("sr", int(sr_id))
        else:
            event = ("all", None)
        self._queue_topology_events.append(event)

    def event_service_cache_statistics(self):
        return {
            "enabled": bool(self._event_service_cache_enabled),
            "queue_topology_revision": int(self._queue_topology_revision),
            **{
                key: int(value)
                for key, value in self._event_service_counters.items()
            },
        }

    def _remove_from_queue(self, pkt, uav_id=None):
        node_id = pkt.get("_queued_uav") if uav_id is None else uav_id
        if node_id is None or not (0 <= int(node_id) < self.num_UAV):
            return False
        node_id = int(node_id)
        queue = self.uav_queues[node_id]
        if queue and queue[0] is pkt:
            queue.popleft()
            removed = True
        else:
            filtered = deque(item for item in queue if item is not pkt)
            removed = len(filtered) != len(queue)
            if removed:
                self.uav_queues[node_id] = filtered
        if removed:
            self._decrease_backlog(node_id, pkt.get("rem_bits", 0.0))
            # Repeated floating-point partial-service decrements can leave a
            # sub-bit residual in the incremental cache.  Once the owning
            # FIFO is empty, zero is authoritative rather than an approximate
            # subtraction result.
            if not self.uav_queues[node_id]:
                self.backlog_bits[node_id] = 0.0
            pkt["_queued_uav"] = None
            self._mark_queue_topology_changed(uav_id=node_id)
        return removed

    def _remove_from_sr_queue(self, pkt):
        sr_id = pkt.get("_queued_sr")
        if sr_id is None:
            return False
        sr_id = int(sr_id)
        queue = self.sr_queues[sr_id]
        if queue and queue[0] is pkt:
            queue.popleft()
            removed = True
        else:
            filtered = deque(item for item in queue if item is not pkt)
            removed = len(filtered) != len(queue)
            if removed:
                self.sr_queues[sr_id] = filtered
        if removed:
            self.s2u_backlog_bits[sr_id] = max(
                self.s2u_backlog_bits[sr_id]
                - max(float(pkt.get("rem_bits", 0.0)), 0.0),
                0.0,
            )
            pkt["_queued_sr"] = None
            self._mark_queue_topology_changed(sr_id=sr_id)
        return removed

    def _mark_routing_stage_eligible(self, pkt, eligible_time):
        """Mark first routing-stage entry at its physical boundary time."""

        pool_idx = int(pkt.get("_pool_idx", -1))
        if (
            not 0 <= pool_idx < len(self.packet_pool)
            or self.packet_pool[pool_idx] is not pkt
            or pool_idx not in self._active_idx
            or pkt.get("done", False)
        ):
            raise AssertionError(
                "routing-stage packet must occupy its live packet-pool slot"
            )
        if bool(pkt.get("routing_eligible", False)):
            # Keep manually reconstructed/test packets and future compatible
            # restore paths synchronized without changing the one-time QoS
            # counters below.
            self._routing_active_idx.add(pool_idx)
            return False
        if not bool(pkt.get("qos_eligible", False)):
            raise AssertionError("non-QoS packet cannot enter the routing stage")
        task_type = self._task_norm(pkt.get("task_type", "COM"))
        pkt["routing_eligible"] = True
        pkt["routing_eligible_time"] = float(eligible_time)
        self._routing_active_idx.add(pool_idx)
        self.routing_stage_eligible_packet_counts[task_type] += 1
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_routing_entry(pkt, eligible_time)
        return True

    def enqueue_packet(self, pkt, uav_id, queue_enter_time):
        """Append a fully arrived packet to a UAV's aggregate FIFO."""

        uav_id = int(uav_id)
        if not (0 <= uav_id < self.num_UAV):
            raise ValueError(f"invalid UAV queue id: {uav_id}")
        if pkt.get("_queued_uav") is not None:
            raise AssertionError("packet is already owned by a UAV queue")
        self._mark_routing_stage_eligible(pkt, queue_enter_time)
        pkt["current"] = uav_id
        pkt["queue_enter_time"] = float(queue_enter_time)
        pkt["_queued_uav"] = uav_id
        self.uav_queues[uav_id].append(pkt)
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_enqueue(pkt, "UAV", uav_id, queue_enter_time)
        self.backlog_bits[uav_id] += max(float(pkt.get("rem_bits", 0.0)), 0.0)
        self._mark_queue_topology_changed(uav_id=uav_id)
        observer = self.delay_diagnostic_observer
        if observer is not None:
            observer.observe_uav_enqueue(pkt, uav_id, queue_enter_time)

    def _new_packet(
        self,
        source,
        task_type,
        size_bits,
        generation_time,
        source_kind,
        *,
        qos_eligible,
        capture_coverage_ratio=None,
    ):
        source = int(source)
        task_type = self._task_norm(task_type)
        size_bits = float(size_bits)
        generation_time = float(generation_time)
        if not math.isfinite(size_bits) or size_bits < 0.0:
            raise ValueError("physical packet size must be finite and non-negative")
        if not math.isfinite(generation_time):
            raise ValueError("packet generation time must be finite")
        pool_idx = len(self.packet_pool)
        task_type = self._task_norm(task_type)
        deadline_seconds = float(self.task_deadlines_seconds[task_type])
        frozen_coverage = (
            sanitize_capture_coverage_ratio(
                1.0 if capture_coverage_ratio is None else capture_coverage_ratio
            )
            if task_type == "FOV"
            else None
        )
        pkt = {
            "id": self._next_pkt_id,
            "_pool_idx": pool_idx,
            "_queued_uav": None,
            "_queued_sr": None,
            "source": source,
            "source_kind": str(source_kind),
            "source_id": source,
            "current": source,
            "arrival_time": generation_time,
            "generation_time": generation_time,
            "queue_enter_time": generation_time,
            "deadline": deadline_seconds,
            "deadline_abs": generation_time + deadline_seconds,
            "done": False,
            "hops": 0,
            "task_type": task_type,
            "size_bits": size_bits,
            "rem_bits": size_bits,
            "capture_coverage_ratio": frozen_coverage,
            "path": [source],
            "e2e_delay_ms": 0.0,
            "bn_path_mbps": float("inf"),
            "bn_final_mbps": None,
            "bn_counted": False,
            "hop_receiver": None,
            "hop_bits_sent": 0.0,
            "_hop_service_terms": [],
            "hop_service_start_time": None,
            "hop_queue_delay_s": 0.0,
            "final_hop_accum_bits": 0.0,
            "timely_goodput_counted": False,
            "violation_counted": False,
            "qos_eligible": bool(qos_eligible),
            "routing_eligible": False,
            "terminal_outcome": None,
            "s2u_receiver": None,
            "s2u_bits_sent": 0.0,
            "_s2u_service_terms": [],
            "sr_first_hop_link_type": None,
            "sr_first_hop_receiver": None,
            "sr_first_hop_switch_count": 0,
            "sr_first_hop_retransmitted_bits": 0.0,
            "sr_first_hop_attempt_actual_tx_seconds": 0.0,
            "sr_first_hop_cumulative_actual_tx_seconds": 0.0,
            "routing_eligible_time": None,
            # Diagnostic only; Safe-DDQN cost never follows this field into
            # future slots or packet locations.
            "last_routing_sender": None,
        }
        if self.enable_packet_diagnostic_artifacts:
            pkt.update(
                {
                    "routing_decision_slot_count": 0,
                    "routing_wait_slot_count": 0,
                    "routing_voluntary_wait_with_legal_nonwait_slot_count": 0,
                    "routing_only_wait_no_available_link_slot_count": 0,
                    "routing_wait_seconds": 0.0,
                    "locked_receiver_out_of_range_wait_slot_count": 0,
                    "locked_receiver_out_of_range_wait_seconds": 0.0,
                    "current_hop_actual_tx_seconds": 0.0,
                    "cumulative_actual_uav_tx_seconds": 0.0,
                    "s2u_actual_tx_seconds": 0.0,
                }
            )
            if task_type == "COM":
                pkt.update(
                    {
                        "s2u_hol_opportunity_slot_count": 0,
                        "s2u_hol_service_slot_count": 0,
                        "s2u_hol_no_receiver_slot_count": 0,
                        "s2u_hol_receiver_out_of_range_slot_count": 0,
                        "s2u_hol_no_active_link_slot_count": 0,
                        "s2u_hol_no_positive_capacity_slot_count": 0,
                        "s2u_hol_positive_capacity_but_no_service_slot_count": 0,
                    }
                )
        self.generated_packet_counts[task_type] += 1
        if task_type == "FOV":
            self.fov_generated_raw_bits += size_bits
            self.fov_capture_coverage_sum += frozen_coverage
            self.fov_capture_coverage_count += 1
            if frozen_coverage <= PACKET_EPS:
                self.fov_zero_coverage_packet_count += 1
        if bool(qos_eligible):
            self.eligible_packet_counts[task_type] += 1
            deadline_abs = float(pkt["deadline_abs"])
            deadline_bucket = int(
                math.ceil(
                    deadline_abs
                    - event_time_tolerance_seconds(deadline_abs, deadline_abs)
                )
            )
            self._performance_deadline_records[int(pkt["id"])] = {
                "deadline_abs": deadline_abs,
                "deadline_bucket": deadline_bucket,
                "task_type": task_type,
                "timely_delivered": False,
            }
            if getattr(self, "_verify_attrib", False):
                self._verify_bucket_ids.setdefault(deadline_bucket, []).append(int(pkt["id"]))
                self._verify_pkt_by_id[int(pkt["id"])] = pkt
            bucket = self._performance_deadline_buckets.setdefault(
                deadline_bucket, {"eligible_packets": 0, "timely_packets": 0}
            )
            bucket["eligible_packets"] += 1
            if hasattr(self, "_performance_slot_deadline_buckets"):
                self._deadline_slot_index_insert(self._performance_deadline_records[int(pkt["id"])])
        self.packet_pool.append(pkt)
        self._active_idx.add(pool_idx)
        self._register_packet_deadline(pkt)
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_packet_created(pkt)
        observer = self.delay_diagnostic_observer
        if observer is not None:
            observer.observe_packet_created(pkt)
        # VERIFICATION-ONLY (P7): generated useful bits, the denominator of the delivery ratio.
        self.verify_generated_useful_bits = float(
            getattr(self, "verify_generated_useful_bits", 0.0)
        ) + packet_useful_bits_for_routing_progress(pkt)
        self._next_pkt_id += 1
        return pkt

    def create_packet(
        self,
        source,
        task_type,
        size_bits,
        generation_time,
        *,
        capture_coverage_ratio=None,
        capture_image_quantity=None,
        capture_roi_id=None,
        capture_task_id=None,
    ):
        """Create a UAV-origin FOV packet and enqueue it at its source UAV."""

        pkt = self._new_packet(
            source,
            task_type,
            size_bits,
            generation_time,
            source_kind="UAV",
            qos_eligible=True,
            capture_coverage_ratio=capture_coverage_ratio,
        )
        if pkt["task_type"] == "FOV":
            pkt.update(
                capture_image_quantity=(
                    None if capture_image_quantity is None else float(capture_image_quantity)
                ),
                capture_roi_id=None if capture_roi_id is None else int(capture_roi_id),
                capture_task_id=None if capture_task_id is None else int(capture_task_id),
            )
        self.enqueue_packet(pkt, source, generation_time)
        return pkt

    def create_sr_packet(
        self, sr_id, size_bits, generation_time, *, qos_eligible=True
    ):
        """Create activated COM data at an SR FIFO before it is routable."""

        sr_id = int(sr_id)
        pkt = self._new_packet(
            sr_id,
            "COM",
            size_bits,
            generation_time,
            source_kind="SR",
            qos_eligible=bool(qos_eligible),
        )
        pkt["current"] = -(sr_id + 1)
        pkt["path"] = [f"SR:{sr_id}"]
        pkt["_queued_sr"] = sr_id
        self.sr_queues[sr_id].append(pkt)
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_enqueue(pkt, "SR", sr_id, generation_time)
        self.s2u_backlog_bits[sr_id] += float(size_bits)
        self._mark_queue_topology_changed(sr_id=sr_id)
        return pkt

    def get_sr_hol_packet(self, sr_id):
        queue = self.sr_queues[int(sr_id)]
        return next(
            (pkt for pkt in queue if pkt is not None and not pkt.get("done", False)),
            None,
        )

    def assigned_com_uav(self, env, sr_id):
        matches = []
        for uav_id, tasks in env.multi_tasks.items():
            if any(
                task.get("task_type") == "COM"
                and int(task.get("target_obj_id", -1)) == int(sr_id)
                for task in tasks
            ):
                matches.append(int(uav_id))
        if len(matches) > 1:
            raise AssertionError(f"SR {sr_id} is assigned to multiple COM UAVs")
        return matches[0] if matches else None

    def desired_sr_first_hop(self, env, sr_id):
        """Return the environment-selected mutually exclusive SR uplink."""

        sr_id = int(sr_id)
        if bool(getattr(env, "is_s2g_in_range", lambda _sr_id: False)(sr_id)):
            return "S2G", int(env.GS_ID)
        receiver = self.assigned_com_uav(env, sr_id)
        return ("S2U", int(receiver)) if receiver is not None else (None, None)

    def synchronize_sr_first_hop(self, env, sr_id, pkt):
        """Reset incomplete first-hop progress when its endpoint changes."""

        if pkt is None:
            return self.desired_sr_first_hop(env, sr_id)
        desired_type, desired_receiver = self.desired_sr_first_hop(env, sr_id)
        previous_type = pkt.get("sr_first_hop_link_type")
        previous_receiver = pkt.get("sr_first_hop_receiver")
        # Older/low-level S2U service callers established the legacy receiver
        # lock before the explicit first-hop provenance fields existed.  A
        # partially served packet still has an authoritative endpoint and
        # must restart if the current environment selects another receiver.
        if previous_type is None and previous_receiver is None:
            legacy_receiver = pkt.get("s2u_receiver")
            if (
                legacy_receiver is not None
                and float(pkt.get("s2u_bits_sent", 0.0)) > PACKET_EPS
            ):
                previous_type = "S2U"
                previous_receiver = int(legacy_receiver)
        if previous_type is None and previous_receiver is None:
            pkt["sr_first_hop_link_type"] = desired_type
            pkt["sr_first_hop_receiver"] = desired_receiver
            pkt["s2u_receiver"] = (
                desired_receiver if desired_type == "S2U" else None
            )
            return desired_type, desired_receiver
        if (previous_type, previous_receiver) == (
            desired_type,
            desired_receiver,
        ):
            return desired_type, desired_receiver

        self.sr_first_hop_switch_count += 1
        pkt["sr_first_hop_switch_count"] = int(
            pkt.get("sr_first_hop_switch_count", 0)
        ) + 1
        transmitted = max(float(pkt.get("s2u_bits_sent", 0.0)), 0.0)
        if transmitted > PACKET_EPS:
            self.sr_first_hop_retransmitted_bits += transmitted
            pkt["sr_first_hop_retransmitted_bits"] = float(
                pkt.get("sr_first_hop_retransmitted_bits", 0.0)
            ) + transmitted
            self.s2u_backlog_bits[int(sr_id)] += transmitted
        pkt["rem_bits"] = float(pkt["size_bits"])
        pkt["s2u_bits_sent"] = 0.0
        pkt["_s2u_service_terms"] = []
        pkt["s2u_service_start_time"] = None
        pkt["s2u_queue_delay_s"] = 0.0
        pkt["sr_first_hop_attempt_actual_tx_seconds"] = 0.0
        pkt["sr_first_hop_link_type"] = desired_type
        pkt["sr_first_hop_receiver"] = desired_receiver
        pkt["s2u_receiver"] = (
            desired_receiver if desired_type == "S2U" else None
        )
        self._mark_queue_topology_changed(sr_id=sr_id)
        return desired_type, desired_receiver

    def synchronize_assignment_first_hops(self, env, sr_ids):
        """Apply a committed COM reassignment to incomplete SR first hops.

        Only an SR HOL can have partial service.  Changing its endpoint resets
        the transmitted progress through ``synchronize_sr_first_hop`` while
        preserving packet identity, generation time, deadline, and violation
        state.  Packets already admitted to a UAV are deliberately untouched.
        """

        for sr_id in sorted({int(value) for value in sr_ids}):
            packet = self.get_sr_hol_packet(sr_id)
            if packet is not None:
                self.synchronize_sr_first_hop(env, sr_id, packet)

    def active_s2u_links(self, env):
        links = {}
        for sr_id in sorted(self.sr_queues):
            hol = self.get_sr_hol_packet(sr_id)
            if hol is None or self.s2u_backlog_bits[sr_id] <= PACKET_EPS:
                continue
            link_type, receiver = self.synchronize_sr_first_hop(
                env, sr_id, hol
            )
            if link_type == "S2U" and receiver is not None:
                links[int(sr_id)] = int(receiver)
        return links

    def active_s2g_links(self, env):
        links = {}
        for sr_id in sorted(self.sr_queues):
            hol = self.get_sr_hol_packet(sr_id)
            if hol is None or self.s2u_backlog_bits[sr_id] <= PACKET_EPS:
                continue
            link_type, receiver = self.synchronize_sr_first_hop(
                env, sr_id, hol
            )
            if link_type == "S2G":
                links[int(sr_id)] = int(receiver)
        return links

    def get_queue_packets(self, uav_id):
        return [
            pkt
            for pkt in self.uav_queues[int(uav_id)]
            if pkt is not None and not pkt.get("done", False)
        ]

    def system_qos_counts(self):
        """Return the formal E2E system numerator and denominator."""

        return (
            int(self.total_violated),
            int(sum(self.eligible_packet_counts.values())),
        )

    def routing_constraint_counts(self):
        """Return routing-stage outcome numerator and denominator."""

        return (
            int(sum(self.routing_stage_violation_counts.values())),
            int(sum(self.routing_stage_eligible_packet_counts.values())),
        )

    def assert_violation_credit_conservation(self):
        system_violations, system_eligible = self.system_qos_counts()
        routing_violations, routing_eligible = self.routing_constraint_counts()
        if system_violations > system_eligible:
            raise AssertionError("QoS violation count exceeds eligible packets")
        if routing_violations > routing_eligible:
            raise AssertionError(
                "routing-stage violations exceed routing-stage eligible packets"
            )
        if (
            routing_violations
            + int(self.pre_routing_violation_count)
            != system_violations
        ):
            raise AssertionError(
                "system violations differ from routing-stage plus pre-routing "
                "violations"
            )
        terminal_ids = [int(row["packet_id"]) for row in self.packet_outcomes]
        if len(terminal_ids) != len(set(terminal_ids)):
            raise AssertionError("a packet has multiple terminal outcomes")
        routing_terminal_rows = [
            row
            for row in self.packet_outcomes
            if bool(row.get("qos_eligible", False))
            and bool(row.get("routing_eligible", False))
        ]
        routing_terminal_violations = sum(
            row["outcome"] in {"late_delivered", "expired_dropped"}
            for row in routing_terminal_rows
        )
        if routing_terminal_violations != routing_violations:
            raise AssertionError(
                "routing-stage violation counter disagrees with terminal outcomes"
            )
        active_routing = sum(
            bool(pkt.get("qos_eligible", False))
            and bool(pkt.get("routing_eligible", False))
            for pkt in self.get_active_packets()
        )
        if len(routing_terminal_rows) + active_routing != routing_eligible:
            raise AssertionError(
                "routing-stage eligible packets lack a unique active/terminal class"
            )
        if not self.get_active_packets():
            pre_routing_terminal = sum(
                bool(row.get("qos_eligible", False))
                and not bool(row.get("routing_eligible", False))
                for row in self.packet_outcomes
            )
            if system_eligible != routing_eligible + pre_routing_terminal:
                raise AssertionError(
                    "terminal system population is not routing entrants plus "
                    "pre-routing terminal outcomes"
                )
            if self.routing_immediate_cost_sum > routing_violations:
                raise AssertionError(
                    "immediate routing costs exceed routing-stage violations"
                )
        return True

    def get_hol_packet(self, uav_id):
        queue = self.uav_queues[int(uav_id)]
        return next(
            (
                packet
                for packet in queue
                if packet is not None and not packet.get("done", False)
            ),
            None,
        )

    def nonempty_uav_ids(self):
        return [
            uav_id
            for uav_id in range(self.num_UAV)
            if self.get_hol_packet(uav_id) is not None
        ]

    def get_effective_action_mask(self, env, uav_id, physical_mask=None):
        """Return physical legal links plus Wait, restricted by a hop lock."""

        uav_id = int(uav_id)
        if physical_mask is None:
            physical_mask = env.get_routing_action_mask(uav_id)
        mask = np.asarray(physical_mask, dtype=bool).copy()
        if mask.shape != (self.num_UAV + 1,):
            raise ValueError(
                f"routing mask has shape {mask.shape}, expected "
                f"({self.num_UAV + 1},)"
            )
        mask[uav_id] = True
        hol = self.get_hol_packet(uav_id)
        if hol is None:
            # Empty queues still preselect a physically legal action.  HOL
            # fields remain absent/zero in the observation; no fictitious
            # packet is introduced merely to construct the mask.
            return mask
        locked_receiver = hol.get("hop_receiver") if hol is not None else None
        if locked_receiver is not None:
            locked_receiver = int(locked_receiver)
            locked_is_physical = bool(mask[locked_receiver])
            mask[:] = False
            mask[uav_id] = True
            if locked_is_physical:
                mask[locked_receiver] = True
        return mask

    def get_policy_action_masks(self, env, physical_masks=None):
        """Build the same mode-specific candidates for behavior and replay."""
        if getattr(self, "routing_mode", DEFAULT_ROUTING_MODE) == RANGE_PROGRESS_ROUTING_MODE:
            return {
                sender: self.get_effective_action_mask(
                    env, sender,
                    None if physical_masks is None else physical_masks[sender],
                )
                for sender in range(self.num_UAV)
            }
        return self.get_gs_reachable_action_masks(env, physical_masks)

    def get_gs_reachable_action_masks(self, env, physical_masks=None):
        """Return per-sender masks after progress, lock, and reachability gates.

        The graph is built once for the slot.  Edges must be physically legal,
        strictly reduce three-dimensional distance to the GS, survive the HOL
        receiver lock, and lead to a node that itself has a route to the GS.
        The sender/self entry remains the WAIT action in every returned mask.
        """

        gs_id = int(env.GS_ID)
        if gs_id != self.num_UAV:
            raise ValueError("routing action GS id must equal num_UAV")
        if physical_masks is None:
            physical_masks = {
                uid: env.get_routing_action_mask(uid)
                for uid in range(self.num_UAV)
            }
        gs_position = np.asarray(env.GS_pos, dtype=float)
        uav_positions = {
            uid: np.asarray(env.uav_dict[uid].get_position(), dtype=float)
            for uid in range(self.num_UAV)
        }
        gs_distances = {
            uid: float(np.linalg.norm(position - gs_position))
            for uid, position in uav_positions.items()
        }
        graph_masks = {}
        for sender in range(self.num_UAV):
            mask = self.get_effective_action_mask(
                env, sender, physical_masks[int(sender)]
            )
            for receiver in range(self.num_UAV + 1):
                if receiver == sender or not mask[receiver]:
                    continue
                receiver_distance = 0.0 if receiver == gs_id else gs_distances[receiver]
                if not receiver_distance < gs_distances[sender]:
                    mask[receiver] = False
            graph_masks[sender] = mask

        reachable = set()
        changed = True
        while changed:
            changed = False
            for sender in range(self.num_UAV):
                if sender in reachable:
                    continue
                mask = graph_masks[sender]
                if bool(mask[gs_id]) or any(
                    receiver in reachable and bool(mask[receiver])
                    for receiver in range(self.num_UAV)
                    if receiver != sender
                ):
                    reachable.add(sender)
                    changed = True

        final_masks = {}
        for sender, graph_mask in graph_masks.items():
            final = np.zeros(self.num_UAV + 1, dtype=bool)
            final[sender] = True
            if sender in reachable:
                final[gs_id] = bool(graph_mask[gs_id])
                for receiver in reachable:
                    if receiver != sender:
                        final[receiver] = bool(graph_mask[receiver])
            final_masks[sender] = final
        return final_masks

    def _record_routing_decision_diagnostics(
        self,
        pkt,
        sender,
        receiver,
        *,
        env=None,
        effective_mask=None,
        wait_seconds=None,
    ):
        """Record one frozen-HOL decision without changing its selected action."""

        if (
            not self.enable_packet_diagnostic_artifacts
            or not bool(pkt.get("routing_eligible", False))
        ):
            return
        sender, receiver = int(sender), int(receiver)
        pkt["routing_decision_slot_count"] = int(
            pkt.get("routing_decision_slot_count", 0)
        ) + 1
        if receiver != sender:
            return
        pkt["routing_wait_slot_count"] = int(
            pkt.get("routing_wait_slot_count", 0)
        ) + 1
        resolved_wait_seconds = float(
            self.step_time if wait_seconds is None else wait_seconds
        )
        pkt["routing_wait_seconds"] = float(
            pkt.get("routing_wait_seconds", 0.0)
        ) + resolved_wait_seconds

        if effective_mask is None:
            raise RuntimeError(
                "routing Wait diagnostics require the canonical effective mask"
            )
        effective = np.asarray(effective_mask, dtype=bool)
        expected_shape = (self.num_UAV + 1,)
        if effective.shape != expected_shape:
            raise ValueError(
                "routing Wait diagnostic mask has shape "
                f"{effective.shape}, expected {expected_shape}"
            )
        legal_nonwait_exists = bool(
            np.any(effective[np.arange(expected_shape[0]) != sender])
        )
        if legal_nonwait_exists:
            pkt["routing_voluntary_wait_with_legal_nonwait_slot_count"] = int(
                pkt.get(
                    "routing_voluntary_wait_with_legal_nonwait_slot_count", 0
                )
            ) + 1
        else:
            pkt["routing_only_wait_no_available_link_slot_count"] = int(
                pkt.get("routing_only_wait_no_available_link_slot_count", 0)
            ) + 1

        locked_receiver = pkt.get("hop_receiver")
        if locked_receiver is None or env is None:
            return
        locked_receiver = int(locked_receiver)
        range_check = getattr(env, "is_routing_link_in_range", None)
        if not callable(range_check):
            raise RuntimeError(
                "routing diagnostics require authoritative range predicate"
            )
        forced_locked_wait = (
            0 <= locked_receiver < expected_shape[0]
            and not bool(range_check(sender, locked_receiver))
            and bool(effective[sender])
            and int(np.count_nonzero(effective)) == 1
        )
        if not forced_locked_wait:
            return
        pkt["locked_receiver_out_of_range_wait_slot_count"] = int(
            pkt.get("locked_receiver_out_of_range_wait_slot_count", 0)
        ) + 1
        pkt["locked_receiver_out_of_range_wait_seconds"] = float(
            pkt.get("locked_receiver_out_of_range_wait_seconds", 0.0)
        ) + resolved_wait_seconds

    def deadline_window_qos_counts(self, start_time_seconds, end_time_seconds):
        """Return canonical eligible/violated counts for deadlines in (start, end]."""

        start = float(start_time_seconds)
        end = float(end_time_seconds)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError("deadline window must have finite increasing bounds")
        eligible = 0
        timely = 0
        rounded_start = int(round(start))
        rounded_end = int(round(end))
        if math.isclose(start, rounded_start, rel_tol=0.0, abs_tol=1e-12) and (
            math.isclose(end, rounded_end, rel_tol=0.0, abs_tol=1e-12)
        ):
            for second in range(rounded_start + 1, rounded_end + 1):
                bucket = self._performance_deadline_buckets.get(second)
                if bucket is not None:
                    eligible += int(bucket["eligible_packets"])
                    timely += int(bucket["timely_packets"])
        else:
            # The formal trigger uses integer one-second slices.  Retain an
            # exact fallback for diagnostic callers with arbitrary bounds.
            for record in self._performance_deadline_records.values():
                deadline = float(record["deadline_abs"])
                tolerance = event_time_tolerance_seconds(deadline, end)
                if deadline > start + tolerance and deadline <= end + tolerance:
                    eligible += 1
                    timely += int(bool(record["timely_delivered"]))
        return {
            "eligible_packets": int(eligible),
            "violated_packets": int(eligible - timely),
        }

    @staticmethod
    def _deadline_slot_windows(deadline):
        """Exact membership under the retained quarter-window reference rule.

        Scale-aware tolerance depends on each window's end. Evaluating nearby
        windows preserves that rule even at a power-of-two tolerance change;
        a naive ceil(deadline/.25) can disagree within numerical tolerance.
        """
        deadline=float(deadline)
        center=int(math.floor(deadline/ROUTING_SLOT_SECONDS))
        result=[]
        for end_index in (center,center+1,center+2):
            end=end_index*ROUTING_SLOT_SECONDS;start=end-ROUTING_SLOT_SECONDS
            tolerance=event_time_tolerance_seconds(deadline,end)
            if deadline>start+tolerance and deadline<=end+tolerance:
                result.append(end_index)
        return tuple(result)

    def _deadline_slot_index_insert(self, record):
        windows=self._deadline_slot_windows(record["deadline_abs"])
        record["_slot_deadline_windows"]=windows
        for end_index in windows:
            bucket=self._performance_slot_deadline_buckets.setdefault(end_index,{"eligible_packets":0,"timely_packets":0})
            bucket["eligible_packets"]+=1
            bucket["timely_packets"]+=int(bool(record["timely_delivered"]))

    def _deadline_slot_index_remove(self, record):
        for end_index in record.pop("_slot_deadline_windows",()):
            bucket=self._performance_slot_deadline_buckets[end_index]
            bucket["eligible_packets"]-=1;bucket["timely_packets"]-=int(bool(record["timely_delivered"]))
            if not bucket["eligible_packets"]:
                self._performance_slot_deadline_buckets.pop(end_index)

    def enable_deadline_slot_index(self):
        """Opt in to derived quarter-slot buckets; legacy windows stay unchanged."""
        if hasattr(self,"_performance_slot_deadline_buckets"):
            return
        self._performance_slot_deadline_buckets={}
        for record in self._performance_deadline_records.values():
            self._deadline_slot_index_insert(record)

    def deadline_slot_qos_counts(self, start_time_seconds, end_time_seconds):
        """Exact one-quarter-window counts without an all-packet scan per slot."""
        start,end=float(start_time_seconds),float(end_time_seconds)
        if not math.isfinite(start) or not math.isfinite(end) or start<0 or end-start!=ROUTING_SLOT_SECONDS:
            raise ValueError("indexed QoS query requires one finite nonnegative quarter-second slot")
        end_index=int(round(end/ROUTING_SLOT_SECONDS))
        if end_index*ROUTING_SLOT_SECONDS!=end:
            raise ValueError("indexed QoS query requires exact quarter-second boundaries")
        self.enable_deadline_slot_index()
        bucket=self._performance_slot_deadline_buckets.get(end_index,{"eligible_packets":0,"timely_packets":0})
        eligible,timely=int(bucket["eligible_packets"]),int(bucket["timely_packets"])
        return {"eligible_packets":eligible,"violated_packets":eligible-timely}

    def record_hop_transmission(self, pkt, sender, receiver, bits):
        """Apply partial hop service while keeping the packet at its sender."""

        sender = int(sender)
        receiver = int(receiver)
        bits = max(float(bits), 0.0)
        if pkt is not self.get_hol_packet(sender):
            raise AssertionError("only the aggregate FIFO HOL packet may transmit")
        locked_receiver = pkt.get("hop_receiver")
        if locked_receiver is not None and int(locked_receiver) != receiver:
            raise AssertionError(
                f"packet {pkt['id']} hop is locked to {locked_receiver}, not {receiver}"
            )
        if bits <= 0.0:
            return False
        if locked_receiver is None:
            pkt["hop_receiver"] = receiver
        remaining = max(float(pkt["rem_bits"]), 0.0)
        used = min(bits, remaining)
        service_terms = pkt.setdefault("_hop_service_terms", [])
        service_terms.append(used)
        hop_bits_sent = math.fsum(service_terms)
        size_bits = float(pkt["size_bits"])
        pkt["hop_bits_sent"] = min(hop_bits_sent, size_bits)
        pkt["rem_bits"] = max(size_bits - hop_bits_sent, 0.0)
        self._decrease_backlog(sender, used)
        if pkt["rem_bits"] > PACKET_EPS:
            self.partial_transmissions += 1
        return pkt["rem_bits"] <= PACKET_EPS

    def detach_completed_hop(self, pkt, sender, receiver, completion_time):
        """Remove a full hop from the sender and return a pending relay arrival."""

        sender = int(sender)
        receiver = int(receiver)
        locked_receiver = pkt.get("hop_receiver")
        if locked_receiver is None or int(locked_receiver) != receiver:
            raise AssertionError("completed hop does not match the receiver lock")
        if float(pkt.get("rem_bits", 0.0)) > PACKET_EPS:
            raise AssertionError("cannot detach an incomplete hop")
        queue = self.uav_queues[sender]
        if not queue or queue[0] is not pkt:
            raise AssertionError("completed packet was not in the sender FIFO")
        queue.popleft()
        if not queue:
            self.backlog_bits[sender] = 0.0
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_dequeue(pkt)
        self._mark_queue_topology_changed(uav_id=sender)
        pkt["_queued_uav"] = None
        pkt["hops"] = int(pkt.get("hops", 0)) + 1
        pkt.setdefault("path", []).append(receiver)
        pkt["current"] = receiver
        pkt["hop_receiver"] = None
        pkt["hop_bits_sent"] = 0.0
        pkt["_hop_service_terms"] = []
        pkt["hop_service_start_time"] = None
        pkt["hop_queue_delay_s"] = 0.0
        if self.enable_packet_diagnostic_artifacts:
            pkt["current_hop_actual_tx_seconds"] = 0.0
        return {
            "packet": pkt,
            "receiver": receiver,
            "completion_time": float(completion_time),
            "sender": sender,
            "packet_id": int(pkt["id"]),
        }

    def enqueue_relay_arrivals(self, arrivals):
        """Append full relay arrivals deterministically after slot service ends."""

        ordered = sorted(
            arrivals,
            key=lambda item: (
                float(item["completion_time"]),
                int(item["sender"]),
                int(item["packet_id"]),
            ),
        )
        for arrival in ordered:
            pkt = arrival["packet"]
            pkt["rem_bits"] = float(pkt["size_bits"])
            self.enqueue_packet(
                pkt, arrival["receiver"], arrival["completion_time"]
            )
        return ordered

    def _count_violation(self, pkt, *, dropped=True):
        if not bool(pkt.get("qos_eligible", False)):
            raise AssertionError("non-QoS packet cannot count as a violation")
        if pkt.get("violation_counted", False):
            return False
        pkt["violation_counted"] = True
        task_type = self._task_norm(pkt.get("task_type", "COM"))
        self.total_violated += 1
        if dropped:
            self.deadline_drops += 1
        if task_type == "FOV":
            self.fov_violated += 1
        else:
            self.com_violated += 1
        if bool(pkt.get("routing_eligible", False)):
            self.routing_stage_violation_counts[task_type] += 1
        else:
            self.pre_routing_violation_count += 1
        return True

    def _mark_deadline_violation(
        self,
        pkt,
        current_time,
        sender=None,
        remove_from_queue=True,
        reason="deadline",
    ):
        observer = self.delay_diagnostic_observer
        if observer is not None:
            observer.observe_terminal_violation(
                packet_engine=self,
                pkt=pkt,
                current_time=float(current_time),
                reason=reason,
            )
        if not self._count_violation(pkt, dropped=(reason != "late_delivered")):
            return None
        task_type = self._task_norm(pkt.get("task_type", "COM"))
        fallback_owner = pkt.get("current", -1) if sender is None else sender
        owner = int(fallback_owner)
        self.mark_packet_done(
            pkt,
            current_time=float(current_time),
            reason=reason,
            remove_from_queue=remove_from_queue,
        )
        return {
            "attributed_sender": owner,
            "sender": owner,
            "routing_transition_id": None,
            "task_type": task_type,
            "packet_id": int(pkt["id"]),
            "packet": pkt,
        }

    def _mark_sr_admission_drop(self, pkt, current_time, remove_from_queue=True):
        """Close an explicitly non-formal internal SR packet diagnostically."""

        if bool(pkt.get("qos_eligible", False)):
            raise AssertionError("formal COM packet cannot be an SR admission drop")
        if pkt.get("terminal_outcome") is not None:
            return None
        remaining_bits = max(float(pkt.get("rem_bits", 0.0)), 0.0)
        pkt["sr_waiting_seconds"] = max(
            float(current_time) - float(pkt.get("generation_time", current_time)),
            0.0,
        )
        pkt["sr_admission_remaining_bits"] = remaining_bits
        self.sr_admission_drop_count += 1
        self.mark_packet_done(
            pkt,
            current_time=float(current_time),
            reason="sr_admission_drop",
            remove_from_queue=remove_from_queue,
        )
        return {
            "source_sr_id": int(pkt.get("source_id", -1)),
            "packet_id": int(pkt["id"]),
            "remaining_bits": remaining_bits,
        }

    def expire_packets(self, current_time, inclusive=True):
        """Drop unfinished packets at an absolute deadline, exactly once."""

        current_time = float(current_time)
        self._deadline_index_counters["expiration_checks"] += 1
        if self.allow_late_delivery:
            return []
        if (
            self._deadline_index_enabled
            and not self._queue_cleanup_pending
            and not self._has_due_packet_deadline(current_time, inclusive)
        ):
            return []
        return self._expire_packets_full_scan(current_time, inclusive)

    def _expire_packets_full_scan(self, current_time, inclusive=True):
        """Reference cleanup preserving the historical queue traversal order."""

        current_time = float(current_time)
        self._deadline_index_counters["full_scans"] += 1
        violations = []
        queued_indices = set()

        def is_expired(pkt):
            deadline_abs = pkt.get("deadline_abs")
            if deadline_abs is None:
                return False
            deadline_abs = float(deadline_abs)
            tolerance = event_time_tolerance_seconds(
                current_time, deadline_abs
            )
            return (
                current_time >= deadline_abs - tolerance
                if inclusive
                else current_time > deadline_abs + tolerance
            )

        for uav_id in range(self.num_UAV):
            kept = deque()
            expired_bits = 0.0
            for pkt in self.uav_queues[uav_id]:
                self._deadline_index_counters[
                    "uav_queue_entries_visited"
                ] += 1
                if pkt is None:
                    continue
                pool_idx = int(pkt.get("_pool_idx", -1))
                if pool_idx >= 0:
                    queued_indices.add(pool_idx)
                if pkt.get("done", False):
                    pkt["_queued_uav"] = None
                    expired_bits += max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    continue
                if is_expired(pkt):
                    expired_bits += max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    event = self._mark_deadline_violation(
                        pkt,
                        current_time,
                        sender=uav_id,
                        remove_from_queue=False,
                    )
                    pkt["_queued_uav"] = None
                    if event is not None:
                        violations.append(event)
                else:
                    kept.append(pkt)
            self.uav_queues[uav_id] = kept
            self._decrease_backlog(uav_id, expired_bits)

        for sr_id in sorted(self.sr_queues):
            kept = deque()
            expired_bits = 0.0
            for pkt in self.sr_queues[sr_id]:
                self._deadline_index_counters[
                    "sr_queue_entries_visited"
                ] += 1
                if pkt is None:
                    continue
                pool_idx = int(pkt.get("_pool_idx", -1))
                if pool_idx >= 0:
                    queued_indices.add(pool_idx)
                if pkt.get("done", False):
                    pkt["_queued_sr"] = None
                    expired_bits += max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    continue
                if is_expired(pkt):
                    expired_bits += max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    if bool(pkt.get("qos_eligible", False)):
                        event = self._mark_deadline_violation(
                            pkt,
                            current_time,
                            remove_from_queue=False,
                        )
                        if event is not None:
                            violations.append(event)
                    else:
                        self._mark_sr_admission_drop(
                            pkt, current_time, remove_from_queue=False
                        )
                    pkt["_queued_sr"] = None
                else:
                    kept.append(pkt)
            self.sr_queues[sr_id] = kept
            self.s2u_backlog_bits[sr_id] = max(
                self.s2u_backlog_bits[sr_id] - expired_bits, 0.0
            )

        detached_indices = set(self._active_idx).difference(queued_indices)
        for pool_idx in sorted(detached_indices):
            self._deadline_index_counters["detached_entries_visited"] += 1
            if not (0 <= pool_idx < len(self.packet_pool)):
                self._active_idx.discard(pool_idx)
                self._routing_active_idx.discard(pool_idx)
                continue
            pkt = self.packet_pool[pool_idx]
            if pkt is None or pkt.get("done", False):
                self._active_idx.discard(pool_idx)
                self._routing_active_idx.discard(pool_idx)
                continue
            if is_expired(pkt):
                if bool(pkt.get("qos_eligible", False)):
                    event = self._mark_deadline_violation(
                        pkt, current_time, remove_from_queue=False
                    )
                    if event is not None:
                        violations.append(event)
                else:
                    self._mark_sr_admission_drop(
                        pkt, current_time, remove_from_queue=False
                    )
        self._queue_cleanup_pending = False
        if self._deadline_index_enabled:
            self._peek_packet_deadline()
        # A full pass rebuilds queue objects even when it only removes stale
        # done rows. Invalidate the slot-local HOL/link view once, not per row.
        self._mark_queue_topology_changed()
        return violations

    @staticmethod
    def _actual_hol_queue_wait_seconds(pkt, current_time):
        """Return elapsed queue wait, frozen once this hop starts service."""

        current_time = float(current_time)
        queue_enter_time = float(pkt.get("queue_enter_time", current_time))
        service_start_time = pkt.get("hop_service_start_time")
        wait_end = (
            current_time
            if service_start_time is None
            else float(service_start_time)
        )
        wait_seconds = max(wait_end - queue_enter_time, 0.0)
        if not np.isfinite(wait_seconds):
            raise RuntimeError("HOL queue wait is NaN or Inf")
        return float(wait_seconds)

    def _block_service_profile(self, capacity_mbps, profile):
        """Resolve a formal profile; scalar fallback keeps unit-test APIs stable."""

        capacity_mbps = float(capacity_mbps)
        if profile is None:
            profile = np.full(
                FADING_BLOCKS_PER_ROUTING_SLOT,
                max(capacity_mbps, 0.0),
                dtype=np.float64,
            )
        profile = np.asarray(profile, dtype=np.float64)
        if profile.shape != (FADING_BLOCKS_PER_ROUTING_SLOT,):
            raise ValueError("packet service requires an exact 50-block profile")
        if np.any(profile < 0.0) or not np.all(np.isfinite(profile)):
            raise ValueError("packet service profile must be finite and non-negative")
        return profile

    def _s2u_hol_no_service_counter(
        self,
        env,
        pkt,
        sr_id,
        capacities,
        block_capacity_profiles,
        resolved_active_links,
    ):
        """Classify one HOL opportunity from already-resolved slot state."""

        receiver = pkt.get("s2u_receiver")
        if receiver is None:
            receiver = self.assigned_com_uav(env, sr_id)
        if receiver is None:
            return "s2u_hol_no_receiver_slot_count"
        receiver = int(receiver)

        range_check = getattr(env, "is_s2u_in_range", None)
        if not callable(range_check):
            raise RuntimeError(
                "S2U diagnostics require the authoritative range predicate"
            )
        if not bool(range_check(sr_id, receiver)):
            return "s2u_hol_receiver_out_of_range_slot_count"

        if resolved_active_links.get(int(sr_id)) != receiver:
            return "s2u_hol_no_active_link_slot_count"

        link = (int(sr_id), receiver)
        raw_capacity = capacities.get(link)
        try:
            capacity_mbps = float(raw_capacity)
        except (TypeError, ValueError):
            capacity_mbps = float("nan")
        positive_budget = bool(
            np.isfinite(capacity_mbps) and capacity_mbps > PACKET_EPS
        )
        profile = block_capacity_profiles.get(link)
        if profile is None:
            positive_budget = positive_budget and bool(
                capacity_mbps * 1e6 * float(self.step_time) > PACKET_EPS
            )
        else:
            profile = np.asarray(profile, dtype=np.float64)
            positive_budget = positive_budget and bool(
                profile.shape == (FADING_BLOCKS_PER_ROUTING_SLOT,)
                and np.all(np.isfinite(profile))
                and np.all(profile >= 0.0)
                and np.sum(profile * 1e6 * FADING_BLOCK_SECONDS) > PACKET_EPS
            )
        if not positive_budget:
            return "s2u_hol_no_positive_capacity_slot_count"
        return "s2u_hol_positive_capacity_but_no_service_slot_count"

    def serve_s2u_links(
        self,
        env,
        capacities,
        current_time,
        *,
        block_capacity_profiles=None,
        resolved_active_links=None,
    ):
        """Legacy low-level frozen-slot helper retained for compatibility tests.

        Formal training and evaluation use ``serve_event_driven_slot`` and do
        not use this helper's historical next-slot relay causality.
        """

        current_time = float(current_time)
        slot_end = current_time + float(self.step_time)
        block_capacity_profiles = dict(block_capacity_profiles or {})
        capacities = capacities or {}
        if self.enable_packet_diagnostic_artifacts:
            if resolved_active_links is None:
                resolved_active_links = {}
                for sr_id, receiver in capacities:
                    sr_id, receiver = int(sr_id), int(receiver)
                    previous = resolved_active_links.setdefault(sr_id, receiver)
                    if previous != receiver:
                        raise AssertionError(
                            f"SR {sr_id} has multiple resolved active S2U links"
                        )
            else:
                resolved_active_links = {
                    int(sr_id): int(receiver)
                    for sr_id, receiver in dict(resolved_active_links).items()
                }
        else:
            resolved_active_links = {}
        result = {
            "transmitted_bits_by_link": {},
            "arrivals": [],
            "violations": [],
        }
        diagnostic_opportunities = {}
        diagnostic_serviced_packet_ids = set()

        def observe_hol(pkt, sr_id):
            if not self.enable_packet_diagnostic_artifacts or pkt is None:
                return
            packet_id = int(pkt["id"])
            if packet_id in diagnostic_opportunities:
                return
            pkt["s2u_hol_opportunity_slot_count"] = int(
                pkt.get("s2u_hol_opportunity_slot_count", 0)
            ) + 1
            diagnostic_opportunities[packet_id] = (
                pkt,
                self._s2u_hol_no_service_counter(
                    env,
                    pkt,
                    int(sr_id),
                    capacities,
                    block_capacity_profiles,
                    resolved_active_links,
                ),
            )

        if self.enable_packet_diagnostic_artifacts:
            for sr_id in sorted(self.sr_queues):
                observe_hol(self.get_sr_hol_packet(sr_id), sr_id)

        for (sr_id, receiver), capacity_mbps in sorted(capacities.items()):
            sr_id, receiver = int(sr_id), int(receiver)
            capacity_mbps = float(capacity_mbps)
            if not np.isfinite(capacity_mbps) or capacity_mbps <= 0.0:
                continue
            profile = self._block_service_profile(
                capacity_mbps,
                block_capacity_profiles.get((sr_id, receiver)),
            )
            cursor = BlockServiceCursor(
                profile,
                current_time,
                track_actual_service_time=(
                    self.enable_packet_diagnostic_artifacts
                ),
            )
            initial_budget = cursor.total_budget_bits
            transmitted = 0.0
            eligible_ids = {int(pkt["id"]) for pkt in self.sr_queues[sr_id]}
            while cursor.remaining_bits > PACKET_EPS:
                pkt = self.get_sr_hol_packet(sr_id)
                if pkt is None or int(pkt["id"]) not in eligible_ids:
                    break
                observe_hol(pkt, sr_id)
                locked = pkt.get("s2u_receiver")
                if locked is None:
                    assigned_receiver = self.assigned_com_uav(env, sr_id)
                    if (
                        assigned_receiver is None
                        or int(assigned_receiver) != receiver
                    ):
                        # The slot's S2U link was selected for an older locked
                        # HOL packet. Reassignment applies to the next unstarted
                        # packet, which receives bandwidth starting next slot.
                        break
                if locked is not None and int(locked) != receiver:
                    raise AssertionError("S2U partial packet receiver lock was violated")
                if locked is None:
                    pkt["s2u_receiver"] = receiver
                remaining_before = max(float(pkt["rem_bits"]), 0.0)
                if float(pkt.get("s2u_bits_sent", 0.0)) <= PACKET_EPS:
                    service_start = cursor.current_time()
                    pkt["s2u_service_start_time"] = service_start
                    pkt["s2u_queue_delay_s"] = max(
                        service_start - float(pkt["generation_time"]), 0.0
                    )
                bits_used, completion_time = cursor.consume(remaining_before)
                if bits_used <= PACKET_EPS:
                    break
                if self.enable_packet_diagnostic_artifacts:
                    actual_tx_seconds = float(
                        cursor.last_consumed_service_seconds
                    )
                    pkt["s2u_actual_tx_seconds"] = float(
                        pkt.get("s2u_actual_tx_seconds", 0.0)
                    ) + actual_tx_seconds
                    pkt["sr_first_hop_attempt_actual_tx_seconds"] = float(
                        pkt.get("sr_first_hop_attempt_actual_tx_seconds", 0.0)
                    ) + actual_tx_seconds
                    pkt["sr_first_hop_cumulative_actual_tx_seconds"] = float(
                        pkt.get("sr_first_hop_cumulative_actual_tx_seconds", 0.0)
                    ) + actual_tx_seconds
                    if (
                        actual_tx_seconds > PACKET_EPS
                        and int(pkt["id"])
                        not in diagnostic_serviced_packet_ids
                    ):
                        pkt["s2u_hol_service_slot_count"] = int(
                            pkt.get("s2u_hol_service_slot_count", 0)
                        ) + 1
                        diagnostic_serviced_packet_ids.add(int(pkt["id"]))
                pkt["rem_bits"] = max(remaining_before - bits_used, 0.0)
                pkt["s2u_bits_sent"] = float(pkt.get("s2u_bits_sent", 0.0)) + bits_used
                self.s2u_backlog_bits[sr_id] = max(
                    self.s2u_backlog_bits[sr_id] - bits_used, 0.0
                )
                transmitted += bits_used
                if pkt["rem_bits"] > PACKET_EPS:
                    self.s2u_partial_transmissions += 1
                    break

                queue = self.sr_queues[sr_id]
                if not queue or queue[0] is not pkt:
                    raise AssertionError("completed S2U packet was not SR FIFO HOL")
                queue.popleft()
                pkt["_queued_sr"] = None
                pkt["s2u_completion_time"] = completion_time
                service_start = float(
                    pkt.get("s2u_service_start_time", completion_time)
                )
                cumulative_airtime = float(
                    pkt.get("sr_first_hop_cumulative_actual_tx_seconds", 0.0)
                )
                attempt_airtime = float(
                    pkt.get("sr_first_hop_attempt_actual_tx_seconds", 0.0)
                )
                queue_delay_s = max(
                    float(completion_time)
                    - float(pkt["generation_time"])
                    - cumulative_airtime,
                    0.0,
                )
                tx_elapsed_s = max(completion_time - service_start, 0.0)
                pkt.setdefault("per_hop", []).append(
                    {
                        "from": f"SR:{sr_id}",
                        "to": receiver,
                        "queue_s": queue_delay_s,
                        "tx_s": tx_elapsed_s,
                        "actual_tx_s": cumulative_airtime,
                        "successful_attempt_actual_tx_s": attempt_airtime,
                        "retransmitted_actual_tx_s": max(
                            cumulative_airtime - attempt_airtime, 0.0
                        ),
                        "delay_ms": max(
                            completion_time - float(pkt["generation_time"]), 0.0
                        )
                        * 1e3,
                        "link_type": "S2U",
                    }
                )
                pkt["path"].append(receiver)
                pkt["rem_bits"] = float(pkt["size_bits"])
                pkt["s2u_receiver"] = None
                pkt["s2u_service_start_time"] = None
                pkt["s2u_queue_delay_s"] = 0.0
                deadline_abs = float(pkt["deadline_abs"])
                if (
                    not self.allow_late_delivery
                    and completion_time >= deadline_abs - PACKET_EPS
                ):
                    event = self._mark_deadline_violation(
                        pkt,
                        completion_time,
                        remove_from_queue=False,
                    )
                    if event is not None:
                        result["violations"].append(event)
                    continue
                # Routing eligibility begins at physical S2U completion, while
                # queue/service availability remains next-slot causal.  If the
                # deadline falls later in this slot, canonical slot-end expiry
                # classifies a routing-stage violation without charging the
                # receiver's already-frozen action snapshot.
                self._mark_routing_stage_eligible(pkt, completion_time)
                self.enqueue_packet(pkt, receiver, slot_end)
                self.s2u_completed_packets += 1
                result["arrivals"].append(pkt)
            result["transmitted_bits_by_link"][("S2U", sr_id, receiver)] = transmitted
            if transmitted > initial_budget + max(
                PACKET_EPS, abs(initial_budget) * 1e-12
            ):
                self.link_slot_budget_violations += 1
                raise AssertionError("S2U transmitted beyond its slot bit budget")
        if self.enable_packet_diagnostic_artifacts:
            for packet_id, (pkt, no_service_counter) in (
                diagnostic_opportunities.items()
            ):
                if packet_id in diagnostic_serviced_packet_ids:
                    continue
                pkt[no_service_counter] = int(pkt.get(no_service_counter, 0)) + 1
        return result

    def serve_active_links(
        self,
        env,
        actions,
        capacities,
        current_time,
        *,
        start_of_slot_hol_by_sender=None,
        start_of_slot_queue_packet_ids=None,
        start_of_slot_backlog_bits_by_sender=None,
        routing_transition_ids_by_sender=None,
        start_of_slot_physical_masks_by_sender=None,
        start_of_slot_effective_masks_by_sender=None,
        block_capacity_profiles=None,
        s2u_block_capacity_profiles=None,
        resolved_s2u_links=None,
    ):
        """Serve frozen sender FIFOs and emit unique packet outcomes.

        Safe-DDQN cost attribution is linked separately by packet ID to the
        packet's actual routing-decision chain.
        """

        current_time = float(current_time)
        slot_end = current_time + float(self.step_time)
        block_capacity_profiles = dict(block_capacity_profiles or {})
        s2u_block_capacity_profiles = dict(s2u_block_capacity_profiles or {})
        actions = {int(sender): int(receiver) for sender, receiver in actions.items()}
        if start_of_slot_hol_by_sender is None:
            start_of_slot_hol_by_sender = {
                sender: self.get_hol_packet(sender) for sender in actions
            }
        frozen_hol = {
            int(sender): pkt
            for sender, pkt in start_of_slot_hol_by_sender.items()
            if pkt is not None
        }
        if set(actions) != set(frozen_hol):
            raise AssertionError(
                "routing actions must match frozen start-of-slot HOL senders"
            )
        if start_of_slot_queue_packet_ids is None:
            frozen_queue_packet_ids = {
                sender: {
                    int(pkt["id"]) for pkt in self.get_queue_packets(sender)
                }
                for sender in frozen_hol
            }
        else:
            frozen_queue_packet_ids = {
                int(sender): {int(packet_id) for packet_id in packet_ids}
                for sender, packet_ids in start_of_slot_queue_packet_ids.items()
            }
            if set(frozen_queue_packet_ids) != set(frozen_hol):
                raise AssertionError(
                    "frozen queue snapshots must match frozen HOL senders"
                )
        for sender, pkt in frozen_hol.items():
            if int(pkt["id"]) not in frozen_queue_packet_ids[sender]:
                raise AssertionError("frozen HOL is absent from its queue snapshot")
        if start_of_slot_backlog_bits_by_sender is None:
            frozen_backlog = {
                sender: float(self.backlog_bits.get(sender, 0.0))
                for sender in frozen_hol
            }
        else:
            frozen_backlog = {
                int(sender): float(value)
                for sender, value in start_of_slot_backlog_bits_by_sender.items()
            }
            if set(frozen_backlog) != set(frozen_hol):
                raise AssertionError(
                    "frozen backlog snapshots must match frozen HOL senders"
                )
        del routing_transition_ids_by_sender
        frozen_packet_ids = [
            packet_id
            for packet_ids in frozen_queue_packet_ids.values()
            for packet_id in packet_ids
        ]
        if len(frozen_packet_ids) != len(set(frozen_packet_ids)):
            raise AssertionError(
                "a packet appears in multiple frozen UAV queue snapshots"
            )
        effective_masks = {}
        if self.enable_packet_diagnostic_artifacts:
            effective_masks = {
                int(sender): np.asarray(mask, dtype=bool)
                for sender, mask in dict(
                    start_of_slot_effective_masks_by_sender or {}
                ).items()
            }
        result = {
            "reward_by_sender": defaultdict(float),
            "progress_reward_by_sender": defaultdict(float),
            "positive_progress_reward_by_sender": defaultdict(float),
            "negative_progress_reward_by_sender": defaultdict(float),
            "cost_by_sender": defaultdict(float),
            "timely_goodput_bits": 0.0,
            "total_timely_useful_bits": 0.0,
            "fov_timely_delivered_raw_bits": 0.0,
            "fov_timely_useful_bits": 0.0,
            "com_timely_delivered_bits": 0.0,
            "fov_late_delivered_raw_bits": 0.0,
            "fov_late_useful_bits": 0.0,
            "com_late_delivered_bits": 0.0,
            "total_late_useful_bits": 0.0,
            "total_all_useful_bits": 0.0,
            "raw_final_hop_bits": 0.0,
            "transmitted_bits_by_link": {},
            "relay_arrivals": [],
            "outcomes": [],
            "start_of_slot_routing_sender_ids": tuple(sorted(frozen_hol)),
            "global_routing_reward": 0.0,
            "delivery_routing_reward": 0.0,
            "progress_routing_reward": 0.0,
            "positive_progress_routing_reward": 0.0,
            "negative_progress_routing_reward": 0.0,
            "total_routing_reward": 0.0,
            "shared_reward_row_sum": 0.0,
            "routing_reward_row_sum": 0.0,
            "completed_uav_hops": [],
            "completed_uav_hop_count": 0,
            "cross_slot_completed_uav_hop_count": 0,
            "delivery_path_packet_counts": defaultdict(int),
            "delivery_path_useful_bits": defaultdict(float),
            "active_links": [],
        }
        pending_relay_arrivals = []
        s2u_result = self.serve_s2u_links(
            env,
            getattr(env, "active_s2u_capacities", {}),
            current_time,
            block_capacity_profiles=s2u_block_capacity_profiles,
            resolved_active_links=resolved_s2u_links,
        )
        result["s2u_arrivals"] = list(s2u_result["arrivals"])
        result["transmitted_bits_by_link"].update(
            s2u_result["transmitted_bits_by_link"]
        )
        for violation in s2u_result["violations"]:
            sender = int(violation["attributed_sender"])
            result["outcomes"].append(
                {
                    "attributed_sender": sender,
                    "routing_transition_id": violation[
                        "routing_transition_id"
                    ],
                    "task_type": violation["task_type"],
                    "packet_id": violation["packet_id"],
                    "violated": True,
                    "packet": violation["packet"],
                }
            )

        for sender in sorted(actions):
            receiver = int(actions[sender])
            hol = frozen_hol[int(sender)]
            if self.enable_packet_diagnostic_artifacts:
                self._record_routing_decision_diagnostics(
                    hol,
                    sender,
                    receiver,
                    env=env,
                    effective_mask=effective_masks.get(int(sender)),
                )
            hol["last_routing_sender"] = int(sender)

        for sender in sorted(actions):
            sender = int(sender)
            receiver = int(actions[sender])
            if receiver == sender:
                self.wait_actions += 1
                continue
            link = (sender, receiver)
            capacity_mbps = float(capacities.get(link, 0.0))
            if not np.isfinite(capacity_mbps) or capacity_mbps <= 0.0:
                continue
            profile = self._block_service_profile(
                capacity_mbps, block_capacity_profiles.get(link)
            )
            cursor = BlockServiceCursor(
                profile,
                current_time,
                track_actual_service_time=(
                    self.enable_packet_diagnostic_artifacts
                ),
            )
            initial_budget = cursor.total_budget_bits
            transmitted_on_link = 0.0

            while cursor.remaining_bits > PACKET_EPS:
                pkt = self.get_hol_packet(sender)
                if pkt is None or int(pkt["id"]) not in frozen_queue_packet_ids[sender]:
                    break
                locked_receiver = pkt.get("hop_receiver")
                if (
                    locked_receiver is not None
                    and int(locked_receiver) != receiver
                ):
                    raise AssertionError(
                        "selected action violates the HOL partial-hop receiver lock"
                    )

                remaining_before = float(pkt.get("rem_bits", 0.0))
                pkt["last_routing_sender"] = sender
                if float(pkt.get("hop_bits_sent", 0.0)) <= PACKET_EPS:
                    service_start = cursor.current_time()
                    pkt["hop_service_start_time"] = service_start
                    pkt["hop_queue_delay_s"] = max(
                        service_start
                        - float(pkt.get("queue_enter_time", service_start)),
                        0.0,
                    )
                bits_used, completion_time = cursor.consume(remaining_before)
                if bits_used <= PACKET_EPS:
                    break
                if self.enable_packet_diagnostic_artifacts:
                    actual_tx_seconds = float(
                        cursor.last_consumed_service_seconds
                    )
                    pkt["current_hop_actual_tx_seconds"] = float(
                        pkt.get("current_hop_actual_tx_seconds", 0.0)
                    ) + actual_tx_seconds
                    pkt["cumulative_actual_uav_tx_seconds"] = float(
                        pkt.get("cumulative_actual_uav_tx_seconds", 0.0)
                    ) + actual_tx_seconds
                completed_hop = self.record_hop_transmission(
                    pkt, sender, receiver, bits_used
                )
                transmitted_on_link += bits_used
                if receiver == env.GS_ID:
                    pkt["final_hop_accum_bits"] = float(
                        pkt.get("final_hop_accum_bits", 0.0)
                    ) + bits_used
                    self.raw_final_hop_bits += bits_used
                    result["raw_final_hop_bits"] += bits_used

                timely_delivery = False
                if completed_hop:
                    queue_delay_s = float(pkt.get("hop_queue_delay_s", 0.0))
                    service_start = float(
                        pkt.get("hop_service_start_time", completion_time)
                    )
                    tx_elapsed_s = max(completion_time - service_start, 0.0)
                    total_hop_s = queue_delay_s + tx_elapsed_s
                    task_type = self._task_norm(pkt.get("task_type", "COM"))
                    pkt.setdefault("per_hop", []).append(
                        {
                            "from": sender,
                            "to": receiver,
                            "queue_s": queue_delay_s,
                            "tx_s": tx_elapsed_s,
                            "actual_tx_s": float(
                                pkt.get("current_hop_actual_tx_seconds", 0.0)
                            ),
                            "delay_ms": total_hop_s * 1e3,
                        }
                    )
                    delay_accum = self.type_delay_accum[task_type]
                    delay_accum["sum_queue"] += queue_delay_s
                    delay_accum["sum_tx"] += tx_elapsed_s
                    delay_accum["sum_total"] += total_hop_s
                    delay_accum["count"] += 1
                    self._record_completed_uav_hop_reward(
                        env,
                        pkt,
                        sender,
                        receiver,
                        completion_time,
                        result,
                        slot_start=current_time,
                    )
                    arrival = self.detach_completed_hop(
                        pkt, sender, receiver, completion_time
                    )
                    deadline_abs = float(
                        pkt.get("deadline_abs", float("inf"))
                    )
                    if receiver == env.GS_ID:
                        pkt["e2e_delay_ms"] = max(
                            completion_time
                            - float(pkt.get("generation_time", completion_time)),
                            0.0,
                        ) * 1e3
                        timely_delivery = self._delivery_is_timely(
                            completion_time, deadline_abs
                        )
                        if timely_delivery:
                            self._count_complete_gs_delivery(
                                pkt, result, timely=True
                            )
                            self.total_delivered += 1
                            task_type = self._task_norm(pkt["task_type"])
                            if task_type == "FOV":
                                self.fov_delivered += 1
                            else:
                                self.com_delivered += 1
                            self.mark_packet_done(
                                pkt,
                                current_time=completion_time,
                                reason="delivered",
                            )
                            result["outcomes"].append(
                                {
                                    "attributed_sender": sender,
                                    "task_type": task_type,
                                    "packet_id": int(pkt["id"]),
                                    "violated": False,
                                    "packet": pkt,
                                }
                            )
                        else:
                            if self.allow_late_delivery:
                                self._count_complete_gs_delivery(
                                    pkt, result, timely=False
                                )
                            violation = self._mark_deadline_violation(
                                pkt,
                                completion_time,
                                sender=sender,
                                reason="late_delivered",
                            )
                            if violation is not None:
                                result["outcomes"].append(
                                    {
                                        "attributed_sender": sender,
                                        "routing_transition_id": violation[
                                            "routing_transition_id"
                                        ],
                                        "task_type": violation["task_type"],
                                        "packet_id": violation["packet_id"],
                                        "violated": True,
                                        "packet": pkt,
                                    }
                                )
                    elif self.allow_late_delivery or (
                        completion_time + PACKET_EPS < deadline_abs
                        and deadline_abs > slot_end + PACKET_EPS
                    ):
                        if int(pkt.get("hops", 0)) >= MAX_PACKET_HOPS:
                            violation = self._mark_deadline_violation(
                                pkt,
                                completion_time,
                                sender=sender,
                                reason="max_hops",
                            )
                            if violation is not None:
                                result["outcomes"].append(
                                    {
                                        "attributed_sender": sender,
                                        "routing_transition_id": violation[
                                            "routing_transition_id"
                                        ],
                                        "task_type": violation["task_type"],
                                        "packet_id": violation["packet_id"],
                                        "violated": True,
                                        "packet": pkt,
                                    }
                                )
                        else:
                            pending_relay_arrivals.append(arrival)
                    else:
                        violation = self._mark_deadline_violation(
                            pkt, completion_time, sender=sender
                        )
                        if violation is not None:
                            result["outcomes"].append(
                                {
                                    "attributed_sender": sender,
                                    "routing_transition_id": violation[
                                        "routing_transition_id"
                                    ],
                                    "task_type": violation["task_type"],
                                    "packet_id": violation["packet_id"],
                                    "violated": True,
                                    "packet": pkt,
                                }
                            )

                if not completed_hop:
                    break

            transmitted = transmitted_on_link
            result["transmitted_bits_by_link"][link] = transmitted
            if transmitted > initial_budget + max(
                PACKET_EPS, abs(initial_budget) * 1e-12
            ):
                self.link_slot_budget_violations += 1
                raise AssertionError(
                    f"link {link} transmitted {transmitted} bits beyond "
                    f"slot budget {initial_budget}"
                )

        result["relay_arrivals"] = self.enqueue_relay_arrivals(
            pending_relay_arrivals
        )
        for violation in self.expire_packets(slot_end, inclusive=True):
            sender = int(violation["attributed_sender"])
            result["outcomes"].append(
                {
                    "attributed_sender": sender,
                    "routing_transition_id": violation[
                        "routing_transition_id"
                    ],
                    "task_type": violation["task_type"],
                    "packet_id": violation["packet_id"],
                    "violated": True,
                    "packet": violation["packet"],
                }
            )
        # Reward transitions retain sender-time causality.  The packet-path
        # cost ledger consumes the outcomes below and never charges a queue
        # owner merely because a packet happened to expire in this slot.
        result["cost_by_sender"] = defaultdict(float)
        for sender in frozen_hol:
            result["cost_by_sender"][sender] += 0.0
        global_reward = complete_useful_bits_routing_reward(
            result["total_all_useful_bits"]
        )
        result["delivery_routing_reward"] = global_reward
        result["global_routing_reward"] = global_reward
        for sender in actions:
            sender = int(sender)
            result["reward_by_sender"][sender] = (
                global_reward + result["progress_reward_by_sender"][sender]
            )
        result["total_routing_reward"] = global_reward + result["progress_routing_reward"]
        result["shared_reward_row_sum"] = global_reward * len(actions)
        result["routing_reward_row_sum"] = math.fsum(
            result["reward_by_sender"].values()
        )
        result["charged_snapshot_packet_ids"] = ()
        return result

    def _resolved_packet_rates(
        self,
        env,
        *,
        base_fov_rate=5,
        base_ctrl_rate=COM_PACKET_RATE_PER_SECOND,
        rate_overrides=None,
    ):
        """Return effective deterministic packet rates after all overrides."""

        traffic_primitives = getattr(env, "traffic_primitives", {})
        rates = {
            "FOV": float(
                traffic_primitives.get(
                    "base_fov_packets_per_second", base_fov_rate
                )
            ),
            "COM": float(
                traffic_primitives.get(
                    "base_com_packets_per_second", base_ctrl_rate
                )
            ),
        }
        if rate_overrides is not None:
            for task in rates:
                if dict(rate_overrides).get(task) is not None:
                    rates[task] = float(dict(rate_overrides)[task])
        load_factor = float(getattr(env, "load_factor", 1.0))
        rates = {task: value * load_factor for task, value in rates.items()}
        if any(
            not np.isfinite(value) or value < 0.0
            for value in rates.values()
        ):
            raise ValueError("packet rates must be finite and non-negative")
        return rates

    def schedule_generation_events(
        self,
        env,
        current_time,
        *,
        step_time=None,
        base_fov_rate=5,
        base_ctrl_rate=COM_PACKET_RATE_PER_SECOND,
        rate_overrides=None,
    ):
        """Schedule, but do not materialize, fixed-interval packet arrivals."""

        slot_start = float(current_time)
        duration = self.step_time if step_time is None else float(step_time)
        if not np.isclose(duration, self.step_time, rtol=0.0, atol=1e-12):
            raise ValueError("generation interval must match the routing slot")
        slot_end = slot_start + duration
        rates = self._resolved_packet_rates(
            env,
            base_fov_rate=base_fov_rate,
            base_ctrl_rate=base_ctrl_rate,
            rate_overrides=rate_overrides,
        )
        events = []

        fov_assignments = {
            (
                f"FOV:{int(uav_id)}:{int(task['target_obj_id'])}:"
                f"{task.get('target_id')}"
            ): (int(uav_id), deepcopy(task))
            for uav_id in sorted(env.source_uavs)
            for task in env.multi_tasks.get(uav_id, [])
            if task["task_type"] == "FOV"
        }
        live_keys = set(fov_assignments)
        for key in list(self.generation_clocks):
            if key.startswith("FOV:") and key not in live_keys:
                del self.generation_clocks[key]

        for key, (uav_id, task) in sorted(fov_assignments.items()):
            rate = rates["FOV"]
            geometry = fov_task_geometry(env, uav_id, task)
            if rate <= 0.0 or not geometry.sensing_valid_now:
                self.generation_clocks.pop(key, None)
                continue
            interval = 1.0 / rate
            clock = self.generation_clocks.get(key)
            if clock is None or not np.isclose(
                float(clock.get("rate_packets_per_second", -1.0)),
                rate,
                rtol=0.0,
                atol=1e-12,
            ):
                clock = {
                    "kind": "FOV",
                    "rate_packets_per_second": rate,
                    "next_time_seconds": slot_start + interval,
                }
                self.generation_clocks[key] = clock
            next_time = float(clock["next_time_seconds"])
            while (
                next_time <= slot_end + EVENT_TIME_EPS
                and next_time
                <= self.injection_cutoff_seconds + EVENT_TIME_EPS
            ):
                event_time = min(
                    next_time, slot_end, self.injection_cutoff_seconds
                )
                events.append(
                    {
                        "time_seconds": event_time,
                        "kind": "FOV",
                        "key": key,
                        "uav_id": uav_id,
                        "task": deepcopy(task),
                    }
                )
                next_time += interval
            clock["next_time_seconds"] = next_time

        # COM generation starts from the immutable SR mission-assignment time,
        # independent of UAV assignment or first-hop connectivity.
        available_com_keys = {
            f"SR_{int(sr.id)}_COM"
            for sr in getattr(env, "SR_teams", ())
            if getattr(sr, "assigned_gt_id", None) is not None
        }
        for key in list(self.generation_clocks):
            if (
                key.startswith("SR_")
                and key.endswith("_COM")
                and key not in available_com_keys
            ):
                del self.generation_clocks[key]
        for sr in sorted(getattr(env, "SR_teams", ()), key=lambda item: item.id):
            if getattr(sr, "assigned_gt_id", None) is None:
                continue
            sr_id = int(sr.id)
            session = self.com_sessions.setdefault(
                sr_id,
                {"session_active": False, "activation_time_seconds": None},
            )
            if not session["session_active"]:
                movement_event = getattr(env, "sr_movement_events", {}).get(
                    sr_id, {}
                )
                assignment_time = movement_event.get(
                    "assignment_time_seconds", slot_start
                )
                session["session_active"] = True
                session["activation_time_seconds"] = float(assignment_time)
            key = f"SR_{sr_id}_COM"
            if not session["session_active"] or rates["COM"] <= 0.0:
                # A paused/unavailable source earns no interval credit.  The
                # COM session remains activated, but resumption starts a new
                # full interval from the current slot boundary.
                self.generation_clocks.pop(key, None)
                continue
            rate = rates["COM"]
            interval = 1.0 / rate
            clock = self.generation_clocks.get(key)
            rate_changed = clock is not None and not np.isclose(
                float(clock.get("rate_packets_per_second", -1.0)),
                rate,
                rtol=0.0,
                atol=1e-12,
            )
            if clock is None or rate_changed:
                clock = {
                    "kind": "COM",
                    "rate_packets_per_second": rate,
                    "next_time_seconds": (
                        slot_start + interval
                        if rate_changed
                        else max(
                            float(session["activation_time_seconds"])
                            + interval,
                            slot_start + interval,
                        )
                    ),
                }
                self.generation_clocks[key] = clock
            next_time = float(clock["next_time_seconds"])
            while (
                next_time <= slot_end + EVENT_TIME_EPS
                and next_time
                <= self.injection_cutoff_seconds + EVENT_TIME_EPS
            ):
                event_time = min(
                    next_time, slot_end, self.injection_cutoff_seconds
                )
                events.append(
                    {
                        "time_seconds": event_time,
                        "kind": "COM",
                        "key": key,
                        "sr_id": sr_id,
                    }
                )
                next_time += interval
            clock["next_time_seconds"] = next_time

        return sorted(
            events,
            key=lambda event: (
                float(event["time_seconds"]),
                str(event["kind"]),
                str(event["key"]),
            ),
        )

    def materialize_generation_event(self, env, event):
        """Create one packet exactly at its scheduled physical event time."""

        event_time = float(event["time_seconds"])
        if event_time > self.injection_cutoff_seconds + EVENT_TIME_EPS:
            return None
        if event["kind"] == "COM":
            sr_id = int(event["sr_id"])
            session = self.com_sessions.get(sr_id, {})
            sr = next(
                (
                    item
                    for item in getattr(env, "SR_teams", ())
                    if int(item.id) == sr_id
                ),
                None,
            )
            if (
                sr is None
                or getattr(sr, "assigned_gt_id", None) is None
                or not bool(session.get("session_active", False))
            ):
                return None
            return self.create_sr_packet(
                sr_id, COM_PACKET_SIZE_BITS, event_time
            )

        uav_id = int(event["uav_id"])
        task = event["task"]
        still_assigned = any(
            candidate.get("task_type") == "FOV"
            and int(candidate.get("target_obj_id", -1))
            == int(task.get("target_obj_id", -2))
            and candidate.get("target_id") == task.get("target_id")
            for candidate in env.multi_tasks.get(uav_id, [])
        )
        if uav_id not in env.source_uavs or not still_assigned:
            return None
        geometry = fov_task_geometry(env, uav_id, task)
        if not geometry.sensing_valid_now:
            return None
        image_quantity = float(geometry.image_quantity)
        packet_bits = fov_physical_packet_size_bits(image_quantity)
        if (
            not math.isfinite(image_quantity)
            or image_quantity <= 0.0
            or not math.isfinite(packet_bits)
            or packet_bits <= 0.0
        ):
            raise ValueError(
                "valid VS geometry must yield positive finite packet size"
            )
        return self.create_packet(
            uav_id,
            "FOV",
            packet_bits,
            event_time,
            capture_coverage_ratio=sanitize_capture_coverage_ratio(
                geometry.coverage_ratio
            ),
            capture_image_quantity=image_quantity,
            capture_roi_id=task["target_obj_id"],
            capture_task_id=task.get("target_id"),
        )

    @staticmethod
    def _event_result():
        return {
            "reward_by_sender": defaultdict(float),
            "progress_reward_by_sender": defaultdict(float),
            "positive_progress_reward_by_sender": defaultdict(float),
            "negative_progress_reward_by_sender": defaultdict(float),
            "cost_by_sender": defaultdict(float),
            "timely_goodput_bits": 0.0,
            "total_timely_useful_bits": 0.0,
            "fov_timely_delivered_raw_bits": 0.0,
            "fov_timely_useful_bits": 0.0,
            "com_timely_delivered_bits": 0.0,
            "fov_late_delivered_raw_bits": 0.0,
            "fov_late_useful_bits": 0.0,
            "com_late_delivered_bits": 0.0,
            "total_late_useful_bits": 0.0,
            "total_all_useful_bits": 0.0,
            "raw_final_hop_bits": 0.0,
            "transmitted_bits_by_link": defaultdict(float),
            "relay_arrivals": [],
            "s2u_arrivals": [],
            "outcomes": [],
            "packet_decision_uses": [],
            "resource_segments": [],
            "active_links": [],
            "generated_packet_ids": [],
            "global_routing_reward": 0.0,
            "delivery_routing_reward": 0.0,
            "progress_routing_reward": 0.0,
            "positive_progress_routing_reward": 0.0,
            "negative_progress_routing_reward": 0.0,
            "total_routing_reward": 0.0,
            "shared_reward_row_sum": 0.0,
            "routing_reward_row_sum": 0.0,
            "completed_uav_hops": [],
            "completed_uav_hop_count": 0,
            "cross_slot_completed_uav_hop_count": 0,
            "delivery_path_packet_counts": defaultdict(int),
            "delivery_path_useful_bits": defaultdict(float),
        }

    @staticmethod
    def _outcome_from_violation(event):
        return {
            "attributed_sender": int(event["attributed_sender"]),
            "routing_transition_id": event.get("routing_transition_id"),
            "task_type": event["task_type"],
            "packet_id": int(event["packet_id"]),
            "violated": True,
            "packet": event["packet"],
        }

    @staticmethod
    def _delivery_is_timely(completion_time, deadline_abs):
        return float(completion_time) <= float(
            deadline_abs
        ) + event_time_tolerance_seconds(completion_time, deadline_abs)

    def _count_complete_gs_delivery(self, pkt, result, *, timely):
        """Count one complete GS delivery without using partial final-hop bits."""

        if pkt.get("complete_gs_delivery_counted", False):
            return
        physical_bits = float(pkt["size_bits"])
        task_type = self._task_norm(pkt["task_type"])
        if task_type == "FOV":
            coverage = sanitize_capture_coverage_ratio(
                pkt.get("capture_coverage_ratio", 0.0)
            )
            useful_bits = physical_bits * coverage
        else:
            useful_bits = physical_bits

        pkt["complete_gs_delivery_counted"] = True
        if bool(pkt.get("qos_eligible", False)):
            record = self._performance_deadline_records.get(int(pkt["id"]))
            if record is None:
                raise AssertionError("QoS delivery lacks its deadline record")
            previous_timely=bool(record["timely_delivered"])
            record["timely_delivered"] = bool(timely)
            if timely:
                bucket = self._performance_deadline_buckets[
                    int(record["deadline_bucket"])
                ]
                bucket["timely_packets"] += 1
            if hasattr(self,"_performance_slot_deadline_buckets"):
                change=int(bool(timely))-int(previous_timely)
                for end_index in record["_slot_deadline_windows"]:
                    self._performance_slot_deadline_buckets[end_index]["timely_packets"]+=change
        pkt["delivered_raw_bits"] = physical_bits
        pkt["delivered_useful_bits"] = useful_bits
        self.total_all_useful_bits += useful_bits
        result["total_all_useful_bits"] += useful_bits
        if getattr(self, "_verify_attrib", False):
            self._verify_credit_bits(pkt, useful_bits)
        hop_types = {
            str(hop.get("link_type")) for hop in pkt.get("per_hop", ())
        }
        if "S2G" in hop_types:
            delivery_path = "S2G"
        elif str(pkt.get("source_kind")) == "SR":
            delivery_path = "S2U_UAV"
        else:
            delivery_path = "UAV"
        pkt["delivery_path"] = delivery_path
        self.delivery_path_packet_counts[delivery_path] += 1
        self.delivery_path_useful_bits[delivery_path] += useful_bits
        result["delivery_path_packet_counts"][delivery_path] += 1
        result["delivery_path_useful_bits"][delivery_path] += useful_bits

        if timely:
            pkt["timely_goodput_counted"] = True
            pkt["timely_delivered_raw_bits"] = physical_bits
            pkt["timely_useful_bits"] = useful_bits
            self.total_timely_useful_bits += useful_bits
            self.timely_goodput_bits += useful_bits
            result["total_timely_useful_bits"] += useful_bits
            result["timely_goodput_bits"] += useful_bits
            if task_type == "FOV":
                self.fov_timely_delivered_raw_bits += physical_bits
                self.fov_timely_useful_bits += useful_bits
                result["fov_timely_delivered_raw_bits"] += physical_bits
                result["fov_timely_useful_bits"] += useful_bits
            else:
                self.com_timely_delivered_bits += physical_bits
                result["com_timely_delivered_bits"] += physical_bits
            return

        pkt["late_delivered_raw_bits"] = physical_bits
        pkt["late_useful_bits"] = useful_bits
        self.total_late_useful_bits += useful_bits
        result["total_late_useful_bits"] += useful_bits
        if task_type == "FOV":
            self.fov_late_delivered_raw_bits += physical_bits
            self.fov_late_useful_bits += useful_bits
            result["fov_late_delivered_raw_bits"] += physical_bits
            result["fov_late_useful_bits"] += useful_bits
        else:
            self.com_late_delivered_bits += physical_bits
            result["com_late_delivered_bits"] += physical_bits

    def _event_complete_s2u(self, pkt, sr_id, receiver, completion_time, result):
        queue = self.sr_queues[int(sr_id)]
        if not queue or queue[0] is not pkt:
            raise AssertionError("completed S2U packet was not SR FIFO HOL")
        queue.popleft()
        self._mark_queue_topology_changed(sr_id=sr_id)
        pkt["_queued_sr"] = None
        pkt["s2u_completion_time"] = float(completion_time)
        first_gen_diagnostics = result.get("first_gen_event_diagnostics")
        if isinstance(first_gen_diagnostics, dict):
            first_gen_diagnostics["s2u_completion_events"].append(
                {
                    "packet_id": int(pkt["id"]),
                    "source_sr_id": int(sr_id),
                    "receiver_uav_id": int(receiver),
                    "completion_time_seconds": float(completion_time),
                }
            )
        service_start = float(
            pkt.get("s2u_service_start_time", completion_time)
        )
        cumulative_airtime = float(
            pkt.get("sr_first_hop_cumulative_actual_tx_seconds", 0.0)
        )
        attempt_airtime = float(
            pkt.get("sr_first_hop_attempt_actual_tx_seconds", 0.0)
        )
        queue_delay = max(
            float(completion_time)
            - float(pkt["generation_time"])
            - cumulative_airtime,
            0.0,
        )
        pkt.setdefault("per_hop", []).append(
            {
                "from": f"SR:{int(sr_id)}",
                "to": int(receiver),
                "queue_s": queue_delay,
                "tx_s": max(float(completion_time) - service_start, 0.0),
                "actual_tx_s": cumulative_airtime,
                "successful_attempt_actual_tx_s": attempt_airtime,
                "retransmitted_actual_tx_s": max(
                    cumulative_airtime - attempt_airtime, 0.0
                ),
                "delay_ms": max(
                    float(completion_time) - float(pkt["generation_time"]), 0.0
                )
                * 1e3,
                "link_type": "S2U",
            }
        )
        pkt["path"].append(int(receiver))
        pkt["rem_bits"] = float(pkt["size_bits"])
        pkt["s2u_receiver"] = None
        pkt["sr_first_hop_link_type"] = None
        pkt["sr_first_hop_receiver"] = None
        pkt["s2u_service_start_time"] = None
        pkt["s2u_queue_delay_s"] = 0.0
        pkt["_s2u_service_terms"] = []
        self._mark_routing_stage_eligible(pkt, completion_time)
        self.enqueue_packet(pkt, receiver, completion_time)
        self.s2u_completed_packets += 1
        result["s2u_arrivals"].append(pkt)

    def _event_complete_s2g(self, pkt, sr_id, receiver, completion_time, result):
        """Complete one physical direct SR-to-GS upload without UAV routing."""

        queue = self.sr_queues[int(sr_id)]
        if not queue or queue[0] is not pkt:
            raise AssertionError("completed S2G packet was not SR FIFO HOL")
        if int(receiver) != int(self.num_UAV):
            raise AssertionError("S2G receiver must be the ground station")
        queue.popleft()
        self._mark_queue_topology_changed(sr_id=sr_id)
        pkt["_queued_sr"] = None
        pkt["s2g_completion_time"] = float(completion_time)
        service_start = float(
            pkt.get("s2u_service_start_time", completion_time)
        )
        cumulative_airtime = float(
            pkt.get("sr_first_hop_cumulative_actual_tx_seconds", 0.0)
        )
        attempt_airtime = float(
            pkt.get("sr_first_hop_attempt_actual_tx_seconds", 0.0)
        )
        queue_delay = max(
            float(completion_time)
            - float(pkt["generation_time"])
            - cumulative_airtime,
            0.0,
        )
        pkt.setdefault("per_hop", []).append(
            {
                "from": f"SR:{int(sr_id)}",
                "to": int(receiver),
                "queue_s": queue_delay,
                "tx_s": max(float(completion_time) - service_start, 0.0),
                "actual_tx_s": cumulative_airtime,
                "successful_attempt_actual_tx_s": attempt_airtime,
                "retransmitted_actual_tx_s": max(
                    cumulative_airtime - attempt_airtime, 0.0
                ),
                "delay_ms": max(
                    float(completion_time) - float(pkt["generation_time"]),
                    0.0,
                )
                * 1e3,
                "link_type": "S2G",
            }
        )
        pkt["path"].append(int(receiver))
        pkt["e2e_delay_ms"] = max(
            float(completion_time) - float(pkt["generation_time"]), 0.0
        ) * 1e3
        timely = self._delivery_is_timely(
            completion_time, float(pkt.get("deadline_abs", float("inf")))
        )
        if not timely:
            if self.allow_late_delivery:
                self._count_complete_gs_delivery(pkt, result, timely=False)
            violation = self._mark_deadline_violation(
                pkt,
                completion_time,
                sender=-(int(sr_id) + 1),
                remove_from_queue=False,
                reason="late_delivered",
            )
            if violation is not None:
                result["outcomes"].append(
                    self._outcome_from_violation(violation)
                )
            self.s2g_completed_packets += 1
            return

        self._count_complete_gs_delivery(pkt, result, timely=True)
        self.total_delivered += 1
        self.com_delivered += 1
        self.mark_packet_done(
            pkt,
            current_time=completion_time,
            reason="delivered",
            remove_from_queue=False,
        )
        result["outcomes"].append(
            {
                "attributed_sender": -(int(sr_id) + 1),
                "routing_transition_id": None,
                "task_type": "COM",
                "packet_id": int(pkt["id"]),
                "violated": False,
                "packet": pkt,
                "delivery_path": "S2G",
            }
        )
        self.s2g_completed_packets += 1

    def _record_completed_uav_hop_reward(
        self,
        env,
        pkt,
        sender,
        receiver,
        completion_time,
        result,
        *,
        slot_start,
    ):
        """Credit one physical U2U/U2G completion to its actual sender."""

        sender = int(sender)
        receiver = int(receiver)
        completion_time = float(completion_time)
        service_start = float(
            pkt.get("hop_service_start_time", completion_time)
        )
        useful_bits = packet_useful_bits_for_routing_progress(pkt)
        gs_progress = completed_hop_gs_progress(env, sender, receiver)
        # Credit a completed physical hop once, to its actual sender. The
        # signed distance difference penalizes hops away from GS as well.
        progress_reward = (
            useful_bits * gs_progress / ROUTING_REWARD_BITS_PER_UNIT
            if self.routing_mode == RANGE_PROGRESS_ROUTING_MODE else 0.0
        )
        if not math.isfinite(progress_reward):
            raise ValueError("completed-hop routing progress reward is non-finite")
        tolerance = event_time_tolerance_seconds(
            service_start, slot_start, completion_time
        )
        cross_slot = service_start < float(slot_start) - tolerance
        event = {
            "packet_id": int(pkt["id"]),
            "task_type": self._task_norm(pkt.get("task_type", "COM")),
            "sender_uav_id": sender,
            "receiver_id": receiver,
            "link_type": (
                "U2G" if receiver == int(env.GS_ID) else "U2U"
            ),
            "service_start_time_seconds": service_start,
            "completion_time_seconds": completion_time,
            "cross_slot_transmission": bool(cross_slot),
            "useful_bits": float(useful_bits),
            "gs_progress": float(gs_progress),
            "progress_reward": float(progress_reward),
        }
        result["completed_uav_hops"].append(event)
        result["completed_uav_hop_count"] += 1
        result["cross_slot_completed_uav_hop_count"] += int(cross_slot)
        result["progress_reward_by_sender"][sender] += progress_reward
        result["progress_routing_reward"] += progress_reward
        if progress_reward >= 0.0:
            result["positive_progress_reward_by_sender"][sender] += progress_reward
            result["positive_progress_routing_reward"] += progress_reward
            self.routing_positive_progress_reward_total += progress_reward
        else:
            result["negative_progress_reward_by_sender"][sender] += progress_reward
            result["negative_progress_routing_reward"] += progress_reward
            self.routing_negative_progress_reward_total += progress_reward
        self.routing_progress_reward_total += progress_reward
        self.completed_uav_hop_count += 1
        self.cross_slot_completed_uav_hop_count += int(cross_slot)
        return event

    def _event_complete_uav_hop(
        self,
        env,
        pkt,
        sender,
        receiver,
        completion_time,
        result,
        *,
        slot_start,
        uav_hop_observer=None,
    ):
        queue_delay = float(pkt.get("hop_queue_delay_s", 0.0))
        service_start = float(pkt.get("hop_service_start_time", completion_time))
        task_type = self._task_norm(pkt.get("task_type", "COM"))
        pkt.setdefault("per_hop", []).append(
            {
                "from": int(sender),
                "to": int(receiver),
                "queue_s": queue_delay,
                "tx_s": max(float(completion_time) - service_start, 0.0),
                "actual_tx_s": float(
                    pkt.get("current_hop_actual_tx_seconds", 0.0)
                ),
                "delay_ms": (
                    queue_delay
                    + max(float(completion_time) - service_start, 0.0)
                )
                * 1e3,
                "link_type": (
                    "U2G" if int(receiver) == int(env.GS_ID) else "U2U"
                ),
            }
        )
        delay_accum = self.type_delay_accum[task_type]
        delay_accum["sum_queue"] += queue_delay
        delay_accum["sum_tx"] += max(
            float(completion_time) - service_start, 0.0
        )
        delay_accum["sum_total"] += queue_delay + max(
            float(completion_time) - service_start, 0.0
        )
        delay_accum["count"] += 1
        completed_hop_event = self._record_completed_uav_hop_reward(
            env,
            pkt,
            sender,
            receiver,
            completion_time,
            result,
            slot_start=slot_start,
        )
        if uav_hop_observer is not None:
            uav_hop_observer(
                {
                    "phase": "completed",
                    **completed_hop_event,
                    "hop_sequence_number": int(pkt.get("hops", 0)) + 1,
                    "packet_path_before_completion": list(pkt.get("path", ())),
                    "completed_hops": tuple(pkt.get("per_hop", ())),
                }
            )
        arrival = self.detach_completed_hop(
            pkt, sender, receiver, completion_time
        )
        if int(receiver) != int(env.GS_ID):
            if int(pkt.get("hops", 0)) >= MAX_PACKET_HOPS:
                violation = self._mark_deadline_violation(
                    pkt,
                    completion_time,
                    sender=sender,
                    remove_from_queue=False,
                    reason="max_hops",
                )
                if violation is not None:
                    result["outcomes"].append(
                        self._outcome_from_violation(violation)
                    )
                return
            pkt["rem_bits"] = float(pkt["size_bits"])
            self.enqueue_packet(pkt, receiver, completion_time)
            result["relay_arrivals"].append(arrival)
            return

        pkt["e2e_delay_ms"] = max(
            float(completion_time)
            - float(pkt.get("generation_time", completion_time)),
            0.0,
        ) * 1e3
        deadline_abs = float(pkt.get("deadline_abs", float("inf")))
        timely_delivery = self._delivery_is_timely(completion_time, deadline_abs)
        if not timely_delivery:
            if self.allow_late_delivery:
                self._count_complete_gs_delivery(pkt, result, timely=False)
            violation = self._mark_deadline_violation(
                pkt,
                completion_time,
                sender=sender,
                remove_from_queue=False,
                reason="late_delivered",
            )
            if violation is not None:
                result["outcomes"].append(
                    self._outcome_from_violation(violation)
                )
            return

        self._count_complete_gs_delivery(pkt, result, timely=True)
        self.total_delivered += 1
        if task_type == "FOV":
            self.fov_delivered += 1
        else:
            self.com_delivered += 1
        self.mark_packet_done(
            pkt,
            current_time=completion_time,
            reason="delivered",
            remove_from_queue=False,
        )
        result["outcomes"].append(
            {
                "attributed_sender": int(sender),
                "task_type": task_type,
                "packet_id": int(pkt["id"]),
                "violated": False,
                "packet": pkt,
            }
        )

    def serve_event_driven_slot(
        self,
        env,
        actions,
        current_time,
        *,
        generation_events=(),
        observed_hol_by_sender=None,
        observed_backlog_bits_by_sender=None,
        routing_transition_ids_by_sender=None,
        effective_masks_by_sender=None,
        collect_first_gen_event_diagnostics=False,
        stall_diagnostic_context=None,
        uav_hop_observer=None,
        held_action_packet_observer=None,
    ):
        """Advance one slot by physical generation/service/deadline events.

        All UAV actions are fixed at the slot boundary.  Only links whose
        current FIFO HOL can actually use that action enter equal-FDMA.  A
        bandwidth change recomputes capacity from the already sampled fading
        gain for the current 5 ms block; it never samples the channel again.
        """

        if uav_hop_observer is not None and not callable(uav_hop_observer):
            raise TypeError("uav_hop_observer must be callable")
        # VERIFICATION-ONLY (UAV_VERIFY_ROUTE_LOCAL_REWARD=1): per-UAV routing reward. Bits delivered in this slot
        # are split over the UAVs that handled each packet (the movement layer's rule) and collected here.
        route_local = os.environ.get("UAV_VERIFY_ROUTE_LOCAL_REWARD") == "1"
        if route_local and not getattr(self, "_verify_attrib", False):
            raise ValueError("UAV_VERIFY_ROUTE_LOCAL_REWARD=1 needs UAV_VERIFY_FACTORED_ATTRIB=1")
        self._verify_route_credit = {} if route_local else None
        if held_action_packet_observer is not None and not callable(
            held_action_packet_observer
        ):
            raise TypeError("held_action_packet_observer must be callable")

        slot_start = float(current_time)
        slot_end = slot_start + float(self.step_time)
        actions = {
            int(sender): int(receiver)
            for sender, receiver in dict(actions).items()
        }
        if set(actions) != set(range(self.num_UAV)):
            raise AssertionError("event service requires one action for every UAV")
        observed_hol = dict(observed_hol_by_sender or {})
        observed_backlog = dict(observed_backlog_bits_by_sender or {})
        transition_ids = {
            int(sender): int(transition_id)
            for sender, transition_id in dict(
                routing_transition_ids_by_sender or {}
            ).items()
        }
        effective_masks = {
            int(sender): np.asarray(mask, dtype=bool)
            for sender, mask in dict(effective_masks_by_sender or {}).items()
        }
        stall_context = dict(stall_diagnostic_context or {})
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_slot(env, actions, transition_ids, effective_masks)
        result = self._event_result()
        if bool(collect_first_gen_event_diagnostics):
            result["first_gen_event_diagnostics"] = {
                "schema_version": "first-gen-event-service-v1",
                "hol_wait_seconds_by_sender": None,
                "s2u_completion_events": [],
            }
        for sender in actions:
            result["reward_by_sender"][sender] = 0.0
            result["cost_by_sender"][sender] = 0.0
        self.wait_actions += sum(
            int(sender == receiver) for sender, receiver in actions.items()
        )

        events = list(generation_events)
        event_index = 0
        decision_use_keys = set()
        decision_diagnostic_keys = set()
        held_action_observation_keys = set()
        active_link_totals = {}
        wait_senders = tuple(
            sender
            for sender, receiver in sorted(actions.items())
            if sender == receiver
        )
        hol_wait_duration_terms = {
            sender: [] for sender in wait_senders
        }
        s2u_diagnostic_opportunities = {}
        s2u_diagnostic_serviced_packet_ids = set()
        event_clock = [slot_start]
        assigned_com_cache = {}

        def assigned_com_receiver(sr_id):
            sr_id = int(sr_id)
            if sr_id not in assigned_com_cache:
                assigned_com_cache[sr_id] = self.assigned_com_uav(env, sr_id)
            return assigned_com_cache[sr_id]

        def observe_s2u_hol(sr_id, pkt, resolved_links=None, profiles=None):
            if not self.enable_packet_diagnostic_artifacts or pkt is None:
                return
            packet_id = int(pkt["id"])
            if packet_id not in s2u_diagnostic_opportunities:
                pkt["s2u_hol_opportunity_slot_count"] = int(
                    pkt.get("s2u_hol_opportunity_slot_count", 0)
                ) + 1
                s2u_diagnostic_opportunities[packet_id] = {
                    "packet": pkt,
                    "reason": "s2u_hol_no_receiver_slot_count",
                    "settled": False,
                }
            receiver = pkt.get("s2u_receiver")
            if receiver is None:
                receiver = assigned_com_receiver(sr_id)
            if receiver is None:
                reason = "s2u_hol_no_receiver_slot_count"
            elif not env.is_s2u_in_range(sr_id, receiver):
                reason = "s2u_hol_receiver_out_of_range_slot_count"
            elif dict(resolved_links or {}).get(int(sr_id)) != int(receiver):
                reason = "s2u_hol_no_active_link_slot_count"
            else:
                profile = np.asarray(
                    dict(profiles or {}).get((int(sr_id), int(receiver)), ()),
                    dtype=np.float64,
                )
                positive = bool(
                    profile.shape == (FADING_BLOCKS_PER_ROUTING_SLOT,)
                    and np.all(np.isfinite(profile))
                    and np.any(profile > 0.0)
                )
                reason = (
                    "s2u_hol_positive_capacity_but_no_service_slot_count"
                    if positive
                    else "s2u_hol_no_positive_capacity_slot_count"
                )
            s2u_diagnostic_opportunities[packet_id]["reason"] = reason

        def register_decision_use(sender, pkt):
            sender = int(sender)
            if pkt is None:
                return
            packet_id = int(pkt["id"])
            diagnostic_key = (packet_id, sender)
            if (
                held_action_packet_observer is not None
                and diagnostic_key not in held_action_observation_keys
            ):
                held_action_observation_keys.add(diagnostic_key)
                held_action_packet_observer(
                    {
                        "packet_id": packet_id,
                        "task_type": self._task_norm(
                            pkt.get("task_type", "COM")
                        ),
                        "sender_uav_id": sender,
                        "selected_action": int(actions[sender]),
                        "slot_start_time_seconds": float(slot_start),
                        "observation_time_seconds": float(event_clock[0]),
                        "hop_receiver_lock": (
                            None
                            if pkt.get("hop_receiver") is None
                            else int(pkt["hop_receiver"])
                        ),
                    }
                )
            if (
                self.enable_packet_diagnostic_artifacts
                and diagnostic_key not in decision_diagnostic_keys
            ):
                decision_diagnostic_keys.add(diagnostic_key)
                self._record_routing_decision_diagnostics(
                    pkt,
                    sender,
                    actions[sender],
                    env=env,
                    effective_mask=effective_masks.get(sender),
                    wait_seconds=max(
                        (
                            slot_end
                            if self.allow_late_delivery
                            else min(
                                slot_end,
                                float(pkt.get("deadline_abs", slot_end)),
                            )
                        )
                        - float(event_clock[0]),
                        0.0,
                    ),
                )
            transition_id = transition_ids.get(sender)
            if transition_id is None:
                return
            use_key = (packet_id, transition_id)
            if use_key not in decision_use_keys:
                decision_use_keys.add(use_key)
                if audit is not None:
                    audit.observe_held_packet_use(packet_id, transition_id, event_clock[0])
                result["packet_decision_uses"].append(
                    {
                        "packet_id": packet_id,
                        "transition_id": transition_id,
                        "sender_uav_id": sender,
                    }
                )

        active_cache_revision = None
        cached_active_uav_links = None
        cached_active_s2u_links = None
        cached_active_s2g_links = None

        def refresh_uav_link(sender, uav_links):
            sender = int(sender)
            uav_links.pop(sender, None)
            receiver = actions[sender]
            pkt = self.get_hol_packet(sender)
            if pkt is None:
                return
            register_decision_use(sender, pkt)
            pkt["last_routing_sender"] = sender
            locked = pkt.get("hop_receiver")
            if receiver == sender:
                return
            if locked is not None and int(locked) != receiver:
                return
            if env.is_routing_link_in_range(sender, receiver):
                if self._verify_fit_defer(
                    env, sender, receiver, pkt, event_clock[0], slot_start
                ):
                    return
                uav_links[sender] = receiver

        def refresh_sr_link(sr_id, s2u_links, s2g_links):
            sr_id = int(sr_id)
            s2u_links.pop(sr_id, None)
            s2g_links.pop(sr_id, None)
            hol = self.get_sr_hol_packet(sr_id)
            observe_s2u_hol(sr_id, hol)
            if hol is None or self.s2u_backlog_bits[sr_id] <= PACKET_EPS:
                return
            link_type, receiver = self.synchronize_sr_first_hop(
                env, sr_id, hol
            )
            if link_type == "S2G":
                s2g_links[sr_id] = int(receiver)
            elif link_type == "S2U" and receiver is not None:
                s2u_links[sr_id] = int(receiver)

        def active_links():
            nonlocal active_cache_revision
            nonlocal cached_active_uav_links, cached_active_s2u_links
            nonlocal cached_active_s2g_links
            self._event_service_counters["active_link_queries"] += 1
            if (
                self._event_service_cache_enabled
                and active_cache_revision == self._queue_topology_revision
                and cached_active_uav_links is not None
            ):
                self._event_service_counters["active_link_cache_hits"] += 1
                return (
                    cached_active_uav_links,
                    cached_active_s2u_links,
                    cached_active_s2g_links,
                    False,
                )

            if (
                self._event_service_cache_enabled
                and cached_active_uav_links is not None
                and self._queue_topology_events
                and not any(
                    kind == "all"
                    for kind, _ in self._queue_topology_events
                )
            ):
                changed_uavs = sorted(
                    {
                        node_id
                        for kind, node_id in self._queue_topology_events
                        if kind == "uav"
                    }
                )
                changed_srs = sorted(
                    {
                        node_id
                        for kind, node_id in self._queue_topology_events
                        if kind == "sr"
                    }
                )
                self._queue_topology_events.clear()
                self._event_service_counters[
                    "active_link_incremental_updates"
                ] += 1
                self._event_service_counters[
                    "active_link_nodes_rechecked"
                ] += len(changed_uavs) + len(changed_srs)
                for sender in changed_uavs:
                    refresh_uav_link(sender, cached_active_uav_links)
                for sr_id in changed_srs:
                    refresh_sr_link(
                        sr_id,
                        cached_active_s2u_links,
                        cached_active_s2g_links,
                    )
                active_cache_revision = self._queue_topology_revision
                return (
                    cached_active_uav_links,
                    cached_active_s2u_links,
                    cached_active_s2g_links,
                    True,
                )

            self._event_service_counters["active_link_full_scans"] += 1
            uav_links = {}
            if not self._event_service_cache_enabled:
                for sender, receiver in actions.items():
                    pkt = self.get_hol_packet(sender)
                    if pkt is None:
                        continue
                    register_decision_use(sender, pkt)
                    pkt["last_routing_sender"] = sender
                    locked = pkt.get("hop_receiver")
                    if receiver == sender:
                        continue
                    if locked is not None and int(locked) != receiver:
                        continue
                    if not env.is_routing_link_in_range(sender, receiver):
                        continue
                    if self._verify_fit_defer(
                        env, sender, receiver, pkt, event_clock[0], slot_start
                    ):
                        continue
                    uav_links[sender] = receiver
                for sr_id in sorted(self.sr_queues):
                    observe_s2u_hol(sr_id, self.get_sr_hol_packet(sr_id))
                return (
                    uav_links,
                    self.active_s2u_links(env),
                    self.active_s2g_links(env),
                    True,
                )

            for sender in actions:
                refresh_uav_link(sender, uav_links)
            s2u_links = {}
            s2g_links = {}
            for sr_id in sorted(self.sr_queues):
                refresh_sr_link(sr_id, s2u_links, s2g_links)
            self._queue_topology_events.clear()
            active_cache_revision = self._queue_topology_revision
            cached_active_uav_links = uav_links
            cached_active_s2u_links = s2u_links
            cached_active_s2g_links = s2g_links
            return uav_links, s2u_links, s2g_links, True

        # The slot-start allocation seeds the event cache.  Frozen HOL and
        # backlog snapshots remain available for cost attribution and
        # diagnostics, but routing reward is computed only from authoritative
        # complete-hop events and timely GS delivery during slot execution.
        def prepare_allocation_view(capacities, bandwidths):
            self._event_service_counters["allocation_rebuilds"] += 1
            if not self._event_service_cache_enabled:
                return (
                    dict(capacities),
                    dict(bandwidths),
                    dict(env.active_link_capacity_profiles_mbps),
                    dict(env.active_s2u_capacity_profiles_mbps),
                    dict(
                        getattr(
                            env,
                            "active_s2g_capacity_profiles_mbps",
                            {},
                        )
                    ),
                    None,
                )

            uav_profiles = env.active_link_capacity_profiles_mbps
            s2u_profiles = env.active_s2u_capacity_profiles_mbps
            s2g_profiles = getattr(
                env, "active_s2g_capacity_profiles_mbps", {}
            )
            bandwidth_diagnostic = {
                str(key): float(value)
                for key, value in sorted(
                    bandwidths.items(), key=lambda item: str(item[0])
                )
            }
            self._event_service_counters[
                "resource_bandwidth_serializations"
            ] += 1
            return (
                capacities,
                bandwidths,
                uav_profiles,
                s2u_profiles,
                s2g_profiles,
                bandwidth_diagnostic,
            )

        initial_uav_links, initial_s2u_links, initial_s2g_links, _ = active_links()
        def allocate_links(uav_links, s2u_links, s2g_links):
            if s2g_links:
                return env.allocate_active_link_capacities(
                    uav_links,
                    s2u_links=s2u_links,
                    s2g_links=s2g_links,
                )
            # Preserve the established test/custom environment protocol when
            # no direct SR link is active.  The production Simulator accepts
            # both forms and S2G can never be silently omitted when present.
            return env.allocate_active_link_capacities(
                uav_links,
                s2u_links=s2u_links,
            )

        initial_capacities, initial_bandwidths = allocate_links(
            initial_uav_links,
            initial_s2u_links,
            initial_s2g_links,
        )
        allocation_key = (
            tuple(sorted(initial_uav_links.items())),
            tuple(sorted(initial_s2u_links.items())),
            tuple(sorted(initial_s2g_links.items())),
        )
        (
            cached_capacities,
            cached_bandwidths,
            cached_uav_profiles,
            cached_s2u_profiles,
            cached_s2g_profiles,
            cached_bandwidth_diagnostic,
        ) = prepare_allocation_view(initial_capacities, initial_bandwidths)
        def settle_s2u_no_service(packet_id):
            diagnostic = s2u_diagnostic_opportunities.get(int(packet_id))
            if (
                diagnostic is None
                or diagnostic["settled"]
                or int(packet_id) in s2u_diagnostic_serviced_packet_ids
            ):
                return
            pkt = diagnostic["packet"]
            counter = diagnostic["reason"]
            pkt[counter] = int(pkt.get(counter, 0)) + 1
            diagnostic["settled"] = True

        def append_expirations(moment):
            if self.allow_late_delivery:
                return 0
            # Outcome rows snapshot diagnostics inside mark_packet_done().
            # Settle a current-slot S2U opportunity before that snapshot when
            # the deadline itself terminates the HOL packet.
            if (
                not self._deadline_index_enabled
                or self._has_due_packet_deadline(moment, inclusive=True)
            ):
                for pkt in self.get_active_packets():
                    deadline_abs = pkt.get("deadline_abs")
                    if (
                        deadline_abs is not None
                        and float(deadline_abs)
                        <= float(moment)
                        + event_time_tolerance_seconds(deadline_abs, moment)
                    ):
                        settle_s2u_no_service(pkt["id"])
            violations = self.expire_packets(moment, inclusive=True)
            for violation in violations:
                result["outcomes"].append(
                    self._outcome_from_violation(violation)
                )
            return len(violations)

        def materialize_due(moment):
            nonlocal event_index
            consumed = 0
            while (
                event_index < len(events)
                and float(events[event_index]["time_seconds"])
                <= float(moment)
            ):
                env.current_time = float(events[event_index]["time_seconds"])
                pkt = self.materialize_generation_event(
                    env, events[event_index]
                )
                if pkt is not None:
                    result["generated_packet_ids"].append(int(pkt["id"]))
                event_index += 1
                consumed += 1
            return consumed

        def stall_queue_heads():
            queue_heads = []
            for sender, receiver in sorted(actions.items()):
                pkt = self.get_hol_packet(sender)
                if pkt is None:
                    continue
                queue_heads.append(
                    {
                        "link": f"UAV:{sender}->{receiver}",
                        "packet_id": int(pkt["id"]),
                        "remaining_bits": float(pkt.get("rem_bits", 0.0)),
                        "hops": int(pkt.get("hops", 0)),
                    }
                )
            for sr_id in sorted(self.sr_queues):
                pkt = self.get_sr_hol_packet(sr_id)
                if pkt is None:
                    continue
                receiver = pkt.get("s2u_receiver")
                if receiver is None:
                    receiver = assigned_com_receiver(sr_id)
                queue_heads.append(
                    {
                        "link": f"SR:{sr_id}->{receiver}",
                        "packet_id": int(pkt["id"]),
                        "remaining_bits": float(pkt.get("rem_bits", 0.0)),
                        "hops": int(pkt.get("hops", 0)),
                    }
                )
            return queue_heads

        consecutive_no_progress = 0
        stall_guard_limit = int(
            getattr(
                self,
                "_event_service_stall_guard_limit",
                EVENT_SERVICE_STALL_GUARD_LIMIT,
            )
        )
        if stall_guard_limit <= 0:
            raise ValueError("event service stall guard limit must be positive")

        def record_iteration_progress(made_progress, candidate_event_times):
            nonlocal consecutive_no_progress
            if made_progress:
                consecutive_no_progress = 0
                return
            consecutive_no_progress += 1
            if consecutive_no_progress < stall_guard_limit:
                return
            context_fields = " ".join(
                f"{key}={value!r}" for key, value in sorted(stall_context.items())
            )
            diagnostic = (
                "[PacketEngine stall] "
                f"slot_start={slot_start!r} slot_end={slot_end!r} "
                f"current_time={t!r} candidates={candidate_event_times!r} "
                f"consecutive_no_progress={consecutive_no_progress} "
                f"queue_heads={stall_queue_heads()!r}"
            )
            if context_fields:
                diagnostic = f"{diagnostic} {context_fields}"
            print(diagnostic, file=sys.stderr, flush=True)
            raise RuntimeError(
                "event service stalled after "
                f"{consecutive_no_progress} consecutive iterations without progress"
            )

        t = slot_start
        materialize_due(t)
        append_expirations(t)
        iteration_count = 0
        while t < slot_end:
            iteration_count += 1
            env.current_time = t
            event_clock[0] = t
            uav_links, s2u_links, s2g_links, topology_scanned = active_links()
            current_allocation_key = (
                tuple(sorted(uav_links.items())),
                tuple(sorted(s2u_links.items())),
                tuple(sorted(s2g_links.items())),
            )
            if current_allocation_key != allocation_key:
                capacities, bandwidths = allocate_links(
                    uav_links,
                    s2u_links,
                    s2g_links,
                )
                allocation_key = current_allocation_key
                (
                    cached_capacities,
                    cached_bandwidths,
                    cached_uav_profiles,
                    cached_s2u_profiles,
                    cached_s2g_profiles,
                    cached_bandwidth_diagnostic,
                ) = prepare_allocation_view(capacities, bandwidths)
            capacities = cached_capacities
            bandwidths = cached_bandwidths
            uav_profiles = cached_uav_profiles
            s2u_profiles = cached_s2u_profiles
            s2g_profiles = cached_s2g_profiles
            # The allocator is authoritative: it may remove a candidate whose
            # physical range ceased to be serviceable.  Only returned profiles
            # consume FDMA or enter service, while diagnostics still classify
            # the unallocated candidate as unavailable.
            if topology_scanned or iteration_count == 1:
                allocated_s2u_links = {
                    int(sr_id): int(receiver)
                    for sr_id, receiver in s2u_profiles
                }
                for sr_id, receiver in s2u_links.items():
                    observe_s2u_hol(
                        sr_id,
                        self.get_sr_hol_packet(sr_id),
                        resolved_links=allocated_s2u_links,
                        profiles=s2u_profiles,
                    )
            block_index = min(
                int(math.floor((t - slot_start + 1e-12) / FADING_BLOCK_SECONDS)),
                FADING_BLOCKS_PER_ROUTING_SLOT - 1,
            )
            block_end = min(
                slot_start + (block_index + 1) * FADING_BLOCK_SECONDS,
                slot_end,
            )
            next_generation = (
                float(events[event_index]["time_seconds"])
                if event_index < len(events)
                else float("inf")
            )
            next_deadline = self.next_packet_deadline(t)
            rates_bps = {}
            packets_by_link = {}
            for (sender, receiver), cached_profile in uav_profiles.items():
                profile = np.asarray(cached_profile, dtype=np.float64)
                rate = float(profile[block_index]) * 1e6
                if rate > PACKET_EPS:
                    link = (sender, receiver)
                    rates_bps[link] = rate
                    packets_by_link[link] = self.get_hol_packet(sender)
            for (sr_id, receiver), cached_profile in s2u_profiles.items():
                profile = np.asarray(cached_profile, dtype=np.float64)
                rate = float(profile[block_index]) * 1e6
                if rate > PACKET_EPS:
                    link = ("S2U", sr_id, receiver)
                    rates_bps[link] = rate
                    packets_by_link[link] = self.get_sr_hol_packet(sr_id)
            for (sr_id, receiver), cached_profile in s2g_profiles.items():
                profile = np.asarray(cached_profile, dtype=np.float64)
                rate = float(profile[block_index]) * 1e6
                if rate > PACKET_EPS:
                    link = ("S2G", sr_id, receiver)
                    rates_bps[link] = rate
                    packets_by_link[link] = self.get_sr_hol_packet(sr_id)
            ordered_rate_links = tuple(sorted(rates_bps, key=str))
            completion_times = {}
            nextafter_completion_links = set()
            for link, pkt in packets_by_link.items():
                if pkt is None:
                    continue
                completion_time = (
                    t
                    + max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    / rates_bps[link]
                )
                # Very small residuals can round t + dt back to t.  Advance
                # by one representable instant so the normal service path
                # consumes and closes the packet without inventing a fixed
                # minimum hop duration.
                if completion_time <= t:
                    completion_time = float(np.nextafter(t, float("inf")))
                    nextafter_completion_links.add(link)
                completion_times[link] = completion_time
            next_completion = min(completion_times.values(), default=float("inf"))
            candidate_event_times = {
                "slot_end": float(slot_end),
                "block_end": float(block_end),
                "generation": float(next_generation),
                "deadline": float(next_deadline),
                "completion": float(next_completion),
            }
            next_time = min(
                slot_end,
                block_end,
                next_generation,
                next_deadline,
                next_completion,
            )
            if next_time <= t:
                # Exact-boundary events are processed without fabricating a
                # minimum hop duration.  Do not use the deadline tolerance as
                # a minimum event duration: a positive sub-nanosecond service
                # interval is still real service and must drain the residual
                # bits instead of spinning on the same completion event.
                consumed_events = materialize_due(t)
                expired_packets = append_expirations(t)
                if block_end <= t:
                    t = min(float(np.nextafter(t, float("inf"))), slot_end)
                record_iteration_progress(
                    consumed_events > 0 or expired_packets > 0,
                    candidate_event_times,
                )
                continue
            duration = next_time - t
            if audit is not None:
                audit.observe_interval(t, next_time)
            normal_time_progress = any(
                candidate > t and candidate == next_time
                for candidate in (
                    slot_end,
                    block_end,
                    next_generation,
                    next_deadline,
                )
            ) or any(
                completion_time == next_time
                and link not in nextafter_completion_links
                for link, completion_time in completion_times.items()
            )
            delay_observer = self.delay_diagnostic_observer
            if delay_observer is not None:
                delay_observer.observe_service_segment(
                    packet_engine=self,
                    env=env,
                    start_time=t,
                    end_time=next_time,
                    rates_bps=rates_bps,
                    packets_by_link=packets_by_link,
                    completion_times=completion_times,
                )
            if bool(collect_first_gen_event_diagnostics):
                # Events at t have already been materialized/expired.  The
                # HOL observed here therefore exists throughout [t,next_time)
                # unless next_time is precisely its completion/deadline/event
                # boundary.  One duration is added per sender, never per
                # packet, so successive HOL packets cannot overlap.
                for sender in wait_senders:
                    if self.get_hol_packet(sender) is not None:
                        hol_wait_duration_terms[sender].append(duration)
            result["resource_segments"].append(
                {
                    "start_time_seconds": t,
                    "end_time_seconds": next_time,
                    "active_link_count": len(rates_bps),
                    "bandwidth_hz_by_link": (
                        cached_bandwidth_diagnostic.copy()
                        if self._event_service_cache_enabled
                        else {
                            str(key): float(value)
                            for key, value in sorted(
                                bandwidths.items(), key=lambda item: str(item[0])
                            )
                        }
                    ),
                    "fading_block_index": block_index,
                }
            )
            completed = []
            service_progress = False
            if not self._event_service_cache_enabled:
                self._event_service_counters[
                    "resource_bandwidth_serializations"
                ] += 1
            for link in ordered_rate_links:
                pkt = packets_by_link[link]
                if pkt is None or pkt.get("done", False):
                    continue
                remaining_before = max(float(pkt.get("rem_bits", 0.0)), 0.0)
                bits = min(
                    remaining_before,
                    rates_bps[link] * duration,
                )
                time_tolerance = event_time_tolerance_seconds(
                    t, next_time, completion_times.get(link, next_time)
                )
                completion_tolerance_bits = max(
                    PACKET_EPS,
                    rates_bps[link] * time_tolerance,
                    32.0 * math.ulp(max(remaining_before, 1.0)),
                )
                if (
                    remaining_before - bits <= completion_tolerance_bits
                    and completion_times.get(link, float("inf"))
                    <= next_time + time_tolerance
                ):
                    # The arithmetic says the full packet completes at this
                    # event.  Snap only the numerical residual into the
                    # already-earned service budget; this is scale-aware and
                    # does not add a physical deadline grace interval.
                    bits = remaining_before
                # A floating-point residual smaller than PACKET_EPS is still
                # real traffic.  Consuming it here lets the normal completion
                # path close the hop at the next representable event instant;
                # treating it as zero would repeatedly schedule the same
                # completion and eventually trip the zero-time loop guard.
                if bits <= 0.0:
                    continue
                if link[0] in {"S2U", "S2G"}:
                    _, sr_id, receiver = link
                    if link[0] == "S2U" and pkt.get("s2u_receiver") is None:
                        pkt["s2u_receiver"] = int(receiver)
                    if float(pkt.get("s2u_bits_sent", 0.0)) <= PACKET_EPS:
                        pkt["s2u_service_start_time"] = t
                        pkt["s2u_queue_delay_s"] = max(
                            t - float(pkt["generation_time"]), 0.0
                        )
                    service_terms = pkt.setdefault("_s2u_service_terms", [])
                    service_terms.append(bits)
                    s2u_bits_sent = math.fsum(service_terms)
                    size_bits = float(pkt["size_bits"])
                    pkt["s2u_bits_sent"] = min(s2u_bits_sent, size_bits)
                    pkt["rem_bits"] = max(size_bits - s2u_bits_sent, 0.0)
                    pkt["s2u_actual_tx_seconds"] = float(
                        pkt.get("s2u_actual_tx_seconds", 0.0)
                    ) + duration
                    pkt["sr_first_hop_attempt_actual_tx_seconds"] = float(
                        pkt.get("sr_first_hop_attempt_actual_tx_seconds", 0.0)
                    ) + duration
                    pkt["sr_first_hop_cumulative_actual_tx_seconds"] = float(
                        pkt.get("sr_first_hop_cumulative_actual_tx_seconds", 0.0)
                    ) + duration
                    packet_id = int(pkt["id"])
                    if (
                        self.enable_packet_diagnostic_artifacts
                        and packet_id
                        not in s2u_diagnostic_serviced_packet_ids
                    ):
                        pkt["s2u_hol_service_slot_count"] = int(
                            pkt.get("s2u_hol_service_slot_count", 0)
                        ) + 1
                        s2u_diagnostic_serviced_packet_ids.add(packet_id)
                    previous_s2u_backlog = float(
                        self.s2u_backlog_bits[int(sr_id)]
                    )
                    self.s2u_backlog_bits[int(sr_id)] = max(
                        previous_s2u_backlog - bits, 0.0
                    )
                    service_progress = service_progress or (
                        float(pkt.get("rem_bits", 0.0)) < remaining_before
                        or self.s2u_backlog_bits[int(sr_id)]
                        < previous_s2u_backlog
                    )
                    if (
                        previous_s2u_backlog > PACKET_EPS
                        and self.s2u_backlog_bits[int(sr_id)] <= PACKET_EPS
                    ):
                        # active_s2u_links excludes an effectively empty SR
                        # backlog even if a numerical packet residual remains.
                        self._mark_queue_topology_changed(sr_id=sr_id)
                    result["transmitted_bits_by_link"][link] += bits
                    active_key = (int(sr_id), int(receiver), str(link[0]))
                else:
                    sender, receiver = link
                    if (
                        getattr(self, "_verify_lock_min_bits", 0.0) > 0.0
                        and pkt.get("hop_receiver") is None
                        and float(pkt.get("hop_bits_sent", 0.0)) <= PACKET_EPS
                        and bits < self._verify_lock_min_bits
                        and bits < remaining_before - PACKET_EPS
                    ):
                        # Verification C (UAV_VERIFY_LOCK_MIN_BITS): a sub-threshold sliver of service on a
                        # not-yet-started hop (floating-point residue at a slot boundary) is ignored: no bits
                        # are credited and the receiver is not locked. A segment that completes the hop is
                        # never ignored, so packets smaller than the threshold (FOV remainders can be
                        # < 1 bit) are still delivered.
                        self._verify_lock_counters["sliver_ignored"] += 1
                        bits = 0.0
                    hop_started = pkt.get("hop_receiver") is None and bits > 0.0
                    if float(pkt.get("hop_bits_sent", 0.0)) <= PACKET_EPS:
                        pkt["hop_service_start_time"] = t
                        pkt["hop_queue_delay_s"] = max(
                            t - float(pkt.get("queue_enter_time", t)), 0.0
                        )
                    self.record_hop_transmission(
                        pkt, sender, receiver, bits
                    )
                    if hop_started and uav_hop_observer is not None:
                        uav_hop_observer(
                            {
                                "phase": "started",
                                "packet_id": int(pkt["id"]),
                                "task_type": self._task_norm(
                                    pkt.get("task_type", "COM")
                                ),
                                "sender_uav_id": int(sender),
                                "receiver_id": int(receiver),
                                "link_type": (
                                    "U2G"
                                    if int(receiver) == int(env.GS_ID)
                                    else "U2U"
                                ),
                                "service_start_time_seconds": float(
                                    pkt.get("hop_service_start_time", t)
                                ),
                                "slot_start_time_seconds": float(slot_start),
                                "hop_sequence_number": int(pkt.get("hops", 0)) + 1,
                                "packet_path_before_completion": list(
                                    pkt.get("path", ())
                                ),
                            }
                        )
                    service_progress = service_progress or (
                        float(pkt.get("rem_bits", 0.0)) < remaining_before
                    )
                    pkt["current_hop_actual_tx_seconds"] = float(
                        pkt.get("current_hop_actual_tx_seconds", 0.0)
                    ) + duration
                    pkt["cumulative_actual_uav_tx_seconds"] = float(
                        pkt.get("cumulative_actual_uav_tx_seconds", 0.0)
                    ) + duration
                    result["transmitted_bits_by_link"][link] += bits
                    if int(receiver) == int(env.GS_ID):
                        pkt["final_hop_accum_bits"] = float(
                            pkt.get("final_hop_accum_bits", 0.0)
                        ) + bits
                        self.raw_final_hop_bits += bits
                        result["raw_final_hop_bits"] += bits
                    active_key = (
                        int(sender),
                        int(receiver),
                        "U2G" if int(receiver) == int(env.GS_ID) else "U2U",
                    )
                totals = active_link_totals.setdefault(
                    active_key,
                    {
                        "transmitted_bits": 0.0,
                        "active_seconds": 0.0,
                        "capacity_time_bits": 0.0,
                    },
                )
                totals["transmitted_bits"] += bits
                totals["active_seconds"] += duration
                totals["capacity_time_bits"] += rates_bps[link] * duration
                if float(pkt.get("rem_bits", 0.0)) <= 0.0:
                    completed.append((link, pkt))

            t = next_time
            # Full store-and-forward completion is resolved before a deadline
            # event at the same timestamp, so arrival exactly at the deadline
            # is timely only when the receiver is the GS.
            for link, pkt in sorted(completed, key=lambda item: str(item[0])):
                if pkt.get("done", False):
                    continue
                if link[0] == "S2U":
                    _, sr_id, receiver = link
                    self._event_complete_s2u(
                        pkt, sr_id, receiver, t, result
                    )
                elif link[0] == "S2G":
                    _, sr_id, receiver = link
                    self._event_complete_s2g(
                        pkt, sr_id, receiver, t, result
                    )
                else:
                    sender, receiver = link
                    self._event_complete_uav_hop(
                        env,
                        pkt,
                        sender,
                        receiver,
                        t,
                        result,
                        slot_start=slot_start,
                        uav_hop_observer=uav_hop_observer,
                    )
            if delay_observer is not None:
                delay_observer.observe_event_boundary(
                    packet_engine=self,
                    env=env,
                    current_time=t,
                )
            consumed_events = materialize_due(t)
            expired_packets = append_expirations(t)
            record_iteration_progress(
                normal_time_progress
                or service_progress
                or bool(completed)
                or consumed_events > 0
                or expired_packets > 0,
                candidate_event_times,
            )

        env.current_time = slot_end
        if bool(collect_first_gen_event_diagnostics):
            slot_seconds = slot_end - slot_start
            wait_seconds_by_sender = {}
            for sender in sorted(actions):
                total = math.fsum(hol_wait_duration_terms.get(sender, ()))
                tolerance = event_time_tolerance_seconds(
                    slot_start, slot_end, slot_start + total
                )
                if total < -tolerance or total > slot_seconds + tolerance:
                    raise AssertionError(
                        "event-time HOL WAIT duration lies outside the slot"
                    )
                wait_seconds_by_sender[str(sender)] = min(
                    max(float(total), 0.0), slot_seconds
                )
            result["first_gen_event_diagnostics"][
                "hol_wait_seconds_by_sender"
            ] = wait_seconds_by_sender
        if self.enable_packet_diagnostic_artifacts:
            for packet_id, diagnostic in s2u_diagnostic_opportunities.items():
                settle_s2u_no_service(packet_id)
        result["transmitted_bits_by_link"] = dict(
            result["transmitted_bits_by_link"]
        )
        result["delivery_path_packet_counts"] = dict(
            result["delivery_path_packet_counts"]
        )
        result["delivery_path_useful_bits"] = dict(
            result["delivery_path_useful_bits"]
        )
        result["active_links"] = [
            {
                "sender_id": sender,
                "receiver_id": receiver,
                "link_type": link_type,
                "capacity_bits_per_second": (
                    totals["capacity_time_bits"] / totals["active_seconds"]
                ),
                "transmitted_bits": totals["transmitted_bits"],
                "active_seconds": totals["active_seconds"],
            }
            for (sender, receiver, link_type), totals in sorted(
                active_link_totals.items(), key=lambda item: item[0]
            )
        ]
        global_reward = complete_useful_bits_routing_reward(
            result["total_all_useful_bits"]
        )
        result["delivery_routing_reward"] = global_reward
        result["global_routing_reward"] = global_reward
        credit = self._verify_route_credit
        self._verify_route_credit = None
        for sender in actions:
            own = (complete_useful_bits_routing_reward(credit.get(int(sender), 0.0))
                   if credit is not None else global_reward)
            result["reward_by_sender"][sender] = (
                own + result["progress_reward_by_sender"][sender]
            )
        if credit is not None:
            result["verify_route_credit_total_bits"] = math.fsum(credit.values())
            result["verify_route_credit_to_senders_bits"] = math.fsum(
                credit.get(int(sender), 0.0) for sender in actions)
        result["total_routing_reward"] = global_reward + result["progress_routing_reward"]
        result["shared_reward_row_sum"] = global_reward * len(actions)
        result["routing_reward_row_sum"] = math.fsum(
            result["reward_by_sender"].values()
        )
        result["start_of_slot_routing_sender_ids"] = tuple(
            sorted(sender for sender, pkt in observed_hol.items() if pkt is not None)
        )
        result["charged_snapshot_packet_ids"] = ()
        return result

    def inject_packets(
        self,
        env,
        delay_bound_steps,
        current_time,
        step_time=0.25,
        base_fov_rate=5,
        base_ctrl_rate=COM_PACKET_RATE_PER_SECOND,
        rate_overrides=None,
    ):
        if float(current_time) >= self.injection_cutoff_seconds:
            return 0
        # if self.target_total_packets is not None and self.total_injected_packets >= self.target_total_packets:
        #     return
        # 這些屬性在 __init__ 都建好了，以下保守檢查可留可去
        if not hasattr(self, "inject_buffer"):
            self.inject_buffer = defaultdict(float)
        if not hasattr(self, "packet_pool"):
            self.packet_pool = []
        if not hasattr(self, "_active_idx"):
            self._active_idx = set()
        if not hasattr(self, "_routing_active_idx"):
            # One-time compatibility path for an older in-memory engine.  A
            # formal checkpoint cannot contain active packets, but if such an
            # object is restored by external code the derived index is rebuilt
            # once here rather than on every routing slot.
            self._routing_active_idx = {
                pool_idx
                for pool_idx in self._active_idx
                if 0 <= pool_idx < len(self.packet_pool)
                and self.packet_pool[pool_idx] is not None
                and not self.packet_pool[pool_idx].get("done", False)
                and bool(
                    self.packet_pool[pool_idx].get("routing_eligible", False)
                )
            }
        # if len(self.packet_pool) >= getattr(self, "max_packets", 3000):
        #     # print(f"超過3000")
        #     return
        load_factor = getattr(env, "load_factor", 1.0)
        traffic_primitives = getattr(env, "traffic_primitives", {})
        base_fov_rate = float(
            traffic_primitives.get("base_fov_packets_per_second", base_fov_rate)
        )
        base_ctrl_rate = float(
            traffic_primitives.get("base_com_packets_per_second", base_ctrl_rate)
        )
        if rate_overrides is not None:
            resolved = dict(rate_overrides)
            if resolved.get("FOV") is not None:
                base_fov_rate = float(resolved["FOV"])
            if resolved.get("COM") is not None:
                base_ctrl_rate = float(resolved["COM"])
            if any(
                not np.isfinite(value) or value < 0.0
                for value in (base_fov_rate, base_ctrl_rate)
            ):
                raise ValueError("packet rates must be finite and non-negative")
        base_fov_rate  = base_fov_rate  * load_factor
        base_ctrl_rate = base_ctrl_rate * load_factor

        # Credit belongs to the current UAV/ROI/task assignment. Prune even
        # when there are no sources, so removal cannot preserve a fraction.
        fov_assignments = {
            f"FOV:{int(uav_id)}:{int(task['target_obj_id'])}:{task.get('target_id')}":
                (uav_id, task)
            for uav_id in env.source_uavs
            for task in env.multi_tasks.get(uav_id, [])
            if task["task_type"] == "FOV"
        }
        for key in list(self.inject_buffer):
            if key.startswith("FOV:") and key not in fov_assignments:
                del self.inject_buffer[key]

        for key, (uav_id, task) in fov_assignments.items():
            geometry = fov_task_geometry(env, uav_id, task)
            if not geometry.sensing_valid_now:
                self.inject_buffer.pop(key, None)
                continue

            # Invalid captures never reach credit, packet creation or counters.
            # A valid canonical footprint has positive finite I. Fail loudly
            # on inconsistent geometry instead of sanitizing it into zero bits.
            image_quantity = float(geometry.image_quantity)
            pkt_bits = fov_physical_packet_size_bits(image_quantity)
            if (not math.isfinite(image_quantity) or image_quantity <= 0.0
                    or not math.isfinite(pkt_bits) or pkt_bits <= 0.0):
                raise ValueError("valid VS geometry must yield positive finite packet size")
            capture_coverage_ratio = sanitize_capture_coverage_ratio(
                geometry.coverage_ratio
            )
            self.inject_buffer[key] += base_fov_rate * step_time
            num_packets = int(self.inject_buffer[key])
            self.inject_buffer[key] -= num_packets
            for _ in range(num_packets):
                self.create_packet(
                    uav_id,
                    "FOV",
                    pkt_bits,
                    current_time,
                    capture_coverage_ratio=capture_coverage_ratio,
                    capture_image_quantity=image_quantity,
                    capture_roi_id=task["target_obj_id"],
                    capture_task_id=task.get("target_id"),
                )

        # COM generation begins only after its assigned UAV first enters the
        # inclusive canonical 400 m S2U range. Activation persists for the
        # episode even while the assigned receiver later leaves range.
        for sr in sorted(getattr(env, "SR_teams", ()), key=lambda item: item.id):
            if getattr(sr, "assigned_gt_id", None) is None:
                continue
            sr_id = int(sr.id)
            session = self.com_sessions.setdefault(
                sr_id,
                {"session_active": False, "activation_time_seconds": None},
            )
            if not session["session_active"]:
                assignment_time = getattr(env, "sr_movement_events", {}).get(
                    sr_id, {}
                ).get("assignment_time_seconds", current_time)
                session["session_active"] = True
                session["activation_time_seconds"] = float(assignment_time)
            key = f"SR_{sr_id}_COM"
            self.inject_buffer[key] += base_ctrl_rate * step_time
            num_packets = int(self.inject_buffer[key])
            if num_packets <= 0:
                continue
            self.inject_buffer[key] -= num_packets
            for _ in range(num_packets):
                self.create_sr_packet(
                    sr_id, COM_PACKET_SIZE_BITS, current_time
                )

    def com_session_state(self):
        return {
            "lifecycle_version": COM_SESSION_LIFECYCLE_VERSION,
            "sessions": {
                str(sr_id): {
                    "session_active": bool(state["session_active"]),
                    "activation_time_seconds": state[
                        "activation_time_seconds"
                    ],
                }
                for sr_id, state in sorted(self.com_sessions.items())
            },
        }

    def checkpoint_state(self):
        """Serialize packet/session/reference state for exact resume."""

        # Both active-index sets are derived runtime accelerators.  Formal
        # checkpoints remain episode-boundary terminal snapshots, so neither
        # set is serialized and legacy checkpoints require no migration.
        active_packets = sorted(
            (deepcopy(pkt) for pkt in self.get_active_packets()),
            key=lambda pkt: int(pkt["id"]),
        )
        for pkt in active_packets:
            if self._task_norm(pkt.get("task_type", "COM")) == "FOV":
                coverage = pkt.get("capture_coverage_ratio")
                if (
                    coverage is None
                    or not math.isfinite(float(coverage))
                    or not 0.0 <= float(coverage) <= 1.0
                ):
                    raise RuntimeError(
                        "active FOV packet lacks a valid capture coverage snapshot"
                    )
        return {
            "schema_version": PACKET_ENGINE_CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_scope": "episode_boundary_terminal_snapshot",
            "mid_episode_checkpoint_supported": False,
            "next_packet_id": int(self._next_pkt_id),
            "active_packets": active_packets,
            "inject_buffer": {
                str(key): float(value)
                for key, value in sorted(self.inject_buffer.items())
            },
            "generation_clocks": {
                str(key): deepcopy(value)
                for key, value in sorted(self.generation_clocks.items())
            },
            "source_buffer": {
                str(key): float(value)
                for key, value in sorted(self.source_buffer.items())
            },
            "uav_queue_packet_ids": {
                str(uid): [int(pkt["id"]) for pkt in queue]
                for uid, queue in sorted(self.uav_queues.items())
            },
            "sr_queue_packet_ids": {
                str(sr_id): [int(pkt["id"]) for pkt in queue]
                for sr_id, queue in sorted(self.sr_queues.items())
            },
            "com_session_state": self.com_session_state(),
            "generated_packet_counts": {
                key: int(value)
                for key, value in sorted(self.generated_packet_counts.items())
            },
            "eligible_packet_counts": {
                key: int(value)
                for key, value in sorted(self.eligible_packet_counts.items())
            },
            "raw_final_hop_bits": float(self.raw_final_hop_bits),
            "timely_goodput_bits": float(self.timely_goodput_bits),
            "fov_generated_raw_bits": float(self.fov_generated_raw_bits),
            "fov_timely_delivered_raw_bits": float(
                self.fov_timely_delivered_raw_bits
            ),
            "fov_timely_useful_bits": float(self.fov_timely_useful_bits),
            "fov_capture_coverage_sum": float(self.fov_capture_coverage_sum),
            "fov_capture_coverage_count": int(self.fov_capture_coverage_count),
            "fov_zero_coverage_packet_count": int(
                self.fov_zero_coverage_packet_count
            ),
            "com_timely_delivered_bits": float(self.com_timely_delivered_bits),
            "total_timely_useful_bits": float(self.total_timely_useful_bits),
            "s2g_completed_packets": int(self.s2g_completed_packets),
            "sr_first_hop_switch_count": int(
                self.sr_first_hop_switch_count
            ),
            "sr_first_hop_retransmitted_bits": float(
                self.sr_first_hop_retransmitted_bits
            ),
            "delivery_path_packet_counts": {
                key: int(value)
                for key, value in sorted(
                    self.delivery_path_packet_counts.items()
                )
            },
            "delivery_path_useful_bits": {
                key: float(value)
                for key, value in sorted(
                    self.delivery_path_useful_bits.items()
                )
            },
            "system_eligible_packets": int(
                sum(self.eligible_packet_counts.values())
            ),
            "system_violated_packets": int(self.total_violated),
            "routing_stage_eligible_packet_counts": {
                key: int(value)
                for key, value in sorted(
                    self.routing_stage_eligible_packet_counts.items()
                )
            },
            "routing_stage_violation_counts": {
                key: int(value)
                for key, value in sorted(
                    self.routing_stage_violation_counts.items()
                )
            },
            "routing_stage_eligible_packets": int(
                sum(self.routing_stage_eligible_packet_counts.values())
            ),
            "routing_stage_violated_packets": int(
                sum(self.routing_stage_violation_counts.values())
            ),
            "routing_immediate_cost_sum": float(
                self.routing_immediate_cost_sum
            ),
            "pre_routing_violation_count": int(
                self.pre_routing_violation_count
            ),
        }

    def mark_packet_done(
        self, pkt, current_time=None, reason=None, remove_from_queue=True
    ):
        """
        ✅ Confirmed for your current engine structure:
        - self.packet_pool: list (pool index -> pkt or None)
        - self._active_idx: set of pool indices (ints)
        - pkt contains "_pool_idx"
        - remaining bits is pkt["rem_bits"]

        Behavior:
        1) mark pkt done + reason + finish_time
        2) cleanup backlog_bits at current node using rem_bits (safe clamp)
        3) remove pool_idx from active lifecycle indices
        4) set packet_pool[pool_idx] = None
        """
        if pkt is None:
            return

        # 1) mark done and retain one immutable terminal outcome before the
        # lifecycle pool releases the packet object.
        pkt["done"] = True
        if reason is not None:
            pkt["reason"] = reason
        else:
            pkt.setdefault("reason", "done")
        if current_time is not None:
            pkt["finish_time"] = current_time
        terminal_reason = str(pkt.get("reason", "done"))
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            audit.observe_terminal(pkt, terminal_reason, pkt.get("finish_time", current_time or 0.0))
        self._record_terminal_outcome(pkt, terminal_reason)
        # 2) remove the packet from whichever per-UAV FIFO currently owns it.
        if remove_from_queue:
            if not self._remove_from_queue(pkt):
                self._remove_from_sr_queue(pkt)
        elif (
            pkt.get("_queued_uav") is not None
            or pkt.get("_queued_sr") is not None
        ):
            # The full expiration pass deliberately rebuilds a queue while
            # marking its rows. Any other deferred removal must force one
            # cleanup pass even if no deadline is currently due.
            self._queue_cleanup_pending = True

        # 3) remove from active indices
        pi = pkt.get("_pool_idx", None)
        if pi is None:
            return
        try:
            pi = int(pi)
        except Exception:
            return

        self._active_idx.discard(pi)
        self._routing_active_idx.discard(pi)
        self._discard_packet_deadline(pkt)

        # 4) clear pool slot
        if 0 <= pi < len(self.packet_pool):
            self.packet_pool[pi] = None

    @staticmethod
    def _current_uav_terminal_queue_elapsed(pkt, terminal_time):
        """Return elapsed queue time for an unfinished terminal UAV hop."""

        active_uav_segment = (
            pkt.get("_queued_uav") is not None
            or pkt.get("hop_receiver") is not None
        )
        if not bool(pkt.get("routing_eligible", False)) or not active_uav_segment:
            return 0.0
        terminal_time = float(terminal_time)
        queue_enter_time = float(pkt.get("queue_enter_time", terminal_time))
        service_start_time = pkt.get("hop_service_start_time")
        service_started = (
            float(pkt.get("hop_bits_sent", 0.0)) > PACKET_EPS
            and service_start_time is not None
        )
        queue_end_time = (
            float(service_start_time) if service_started else terminal_time
        )
        return float(max(queue_end_time - queue_enter_time, 0.0))

    @staticmethod
    def _terminal_s2u_queue_elapsed(pkt, terminal_time, completed_s2u_hops):
        """Return completed or terminal-incomplete S2U queue elapsed time."""

        if str(pkt.get("source_kind", "UAV")) != "SR":
            return None
        if completed_s2u_hops:
            return float(sum(hop["queue_s"] for hop in completed_s2u_hops))
        if pkt.get("s2u_completion_time") is not None:
            return float(max(pkt.get("s2u_queue_delay_s", 0.0), 0.0))
        terminal_time = float(terminal_time)
        generation_time = float(pkt.get("generation_time", terminal_time))
        cumulative_airtime = float(
            pkt.get(
                "sr_first_hop_cumulative_actual_tx_seconds",
                pkt.get("s2u_actual_tx_seconds", 0.0),
            )
        )
        return float(
            max(terminal_time - generation_time - cumulative_airtime, 0.0)
        )

    def _packet_terminal_diagnostics(self, pkt, delivered_to_gs):
        source_kind = str(pkt.get("source_kind", "UAV"))
        terminal_time = float(
            pkt.get("finish_time", pkt.get("generation_time", 0.0))
        )
        raw_path = list(pkt.get("path") or [])
        uav_nodes = []
        for index, node in enumerate(raw_path):
            if source_kind == "SR" and index == 0:
                continue
            try:
                node_id = int(node)
            except (TypeError, ValueError):
                continue
            if 0 <= node_id < self.num_UAV:
                uav_nodes.append(node_id)
        occurrences = defaultdict(int)
        for node_id in uav_nodes:
            occurrences[node_id] += 1
        repeated_uav_ids = sorted(
            node_id for node_id, count in occurrences.items() if count > 1
        )

        raw_hops = list(pkt.get("per_hop") or [])
        diagnostic_hops = []
        completed_uav_hops = []
        s2u_hops = []
        s2g_hops = []
        for hop in raw_hops:
            link_type = hop.get("link_type")
            if link_type is None:
                try:
                    is_u2g = int(hop.get("to")) == self.num_UAV
                except (TypeError, ValueError):
                    is_u2g = False
                link_type = "U2G" if is_u2g else "U2U"
            compact_hop = {
                "from": hop.get("from"),
                "to": hop.get("to"),
                "link_type": str(link_type),
                "queue_s": float(hop.get("queue_s", 0.0)),
                "tx_s": float(hop.get("tx_s", 0.0)),
                "actual_tx_s": float(hop.get("actual_tx_s", 0.0)),
            }
            if str(link_type) in {"S2G", "S2U"}:
                compact_hop["successful_attempt_actual_tx_s"] = float(
                    hop.get(
                        "successful_attempt_actual_tx_s",
                        hop.get("actual_tx_s", 0.0),
                    )
                )
                compact_hop["retransmitted_actual_tx_s"] = float(
                    hop.get("retransmitted_actual_tx_s", 0.0)
                )
            diagnostic_hops.append(compact_hop)
            if compact_hop["link_type"] == "S2U":
                s2u_hops.append(compact_hop)
            elif compact_hop["link_type"] == "S2G":
                s2g_hops.append(compact_hop)
            elif compact_hop["link_type"] in {"U2U", "U2G"}:
                completed_uav_hops.append(compact_hop)

        if delivered_to_gs:
            terminal_node_type = "GS"
            terminal_node_id = int(self.num_UAV)
            terminal_uav_id = None
        elif source_kind == "SR" and pkt.get("s2u_completion_time") is None:
            terminal_node_type = "SR"
            terminal_node_id = int(pkt.get("source_id", pkt.get("source", -1)))
            terminal_uav_id = None
        else:
            terminal_node_type = "UAV"
            current_node = pkt.get("current", -1)
            if source_kind == "SR" and raw_path:
                # A completed S2U hop can hit the deadline before enqueue_packet()
                # updates ``current``.  The appended path receiver is then the
                # authoritative terminal UAV.
                try:
                    current_node = int(raw_path[-1])
                except (TypeError, ValueError):
                    pass
            terminal_node_id = int(current_node)
            terminal_uav_id = terminal_node_id

        s2u_applicable = source_kind == "SR"
        s2u_completion_time = pkt.get("s2u_completion_time")
        routing_eligible_time = pkt.get("routing_eligible_time")
        locked_receiver = pkt.get("hop_receiver")
        terminal_uav_queue_elapsed = self._current_uav_terminal_queue_elapsed(
            pkt, terminal_time
        )
        s2u_queue_elapsed = self._terminal_s2u_queue_elapsed(
            pkt, terminal_time, s2u_hops
        )
        return {
            "s2u_completed": (
                bool(s2u_completion_time is not None)
                if s2u_applicable
                else None
            ),
            "s2g_completed": (
                bool(pkt.get("s2g_completion_time") is not None)
                if s2u_applicable
                else None
            ),
            "sr_first_hop_link_type": (
                next(
                    (
                        hop["link_type"]
                        for hop in diagnostic_hops
                        if hop["link_type"] in {"S2G", "S2U"}
                    ),
                    pkt.get("sr_first_hop_link_type"),
                )
                if s2u_applicable
                else None
            ),
            "sr_first_hop_switch_count": int(
                pkt.get("sr_first_hop_switch_count", 0)
            ),
            "sr_first_hop_retransmitted_bits": float(
                pkt.get("sr_first_hop_retransmitted_bits", 0.0)
            ),
            "sr_first_hop_attempt_actual_tx_seconds": float(
                pkt.get("sr_first_hop_attempt_actual_tx_seconds", 0.0)
            ),
            "sr_first_hop_cumulative_actual_tx_seconds": float(
                pkt.get("sr_first_hop_cumulative_actual_tx_seconds", 0.0)
            ),
            "delivery_path": pkt.get("delivery_path"),
            "s2u_completion_time_seconds": (
                float(s2u_completion_time)
                if s2u_completion_time is not None
                else None
            ),
            "s2g_completion_time_seconds": (
                float(pkt["s2g_completion_time"])
                if pkt.get("s2g_completion_time") is not None
                else None
            ),
            "routing_eligible_time_seconds": (
                float(routing_eligible_time)
                if routing_eligible_time is not None
                else None
            ),
            "terminal_node_type": terminal_node_type,
            "terminal_node_id": terminal_node_id,
            "terminal_uav_id": terminal_uav_id,
            "locked_hop_receiver_at_terminal": (
                int(locked_receiver) if locked_receiver is not None else None
            ),
            "path": raw_path,
            "per_hop": diagnostic_hops,
            "path_hop_count": max(len(raw_path) - 1, 0),
            "completed_uav_hop_count": len(completed_uav_hops),
            "unique_uav_count": len(occurrences),
            "has_repeated_uav": bool(repeated_uav_ids),
            "repeated_uav_count": len(repeated_uav_ids),
            "repeated_uav_ids": repeated_uav_ids,
            "routing_decision_slot_count": int(
                pkt.get("routing_decision_slot_count", 0)
            ),
            "routing_wait_slot_count": int(
                pkt.get("routing_wait_slot_count", 0)
            ),
            "routing_voluntary_wait_with_legal_nonwait_slot_count": int(
                pkt.get(
                    "routing_voluntary_wait_with_legal_nonwait_slot_count", 0
                )
            ),
            "routing_only_wait_no_available_link_slot_count": int(
                pkt.get("routing_only_wait_no_available_link_slot_count", 0)
            ),
            "routing_wait_seconds": float(pkt.get("routing_wait_seconds", 0.0)),
            "locked_receiver_out_of_range_wait_slot_count": int(
                pkt.get("locked_receiver_out_of_range_wait_slot_count", 0)
            ),
            "locked_receiver_out_of_range_wait_seconds": float(
                pkt.get("locked_receiver_out_of_range_wait_seconds", 0.0)
            ),
            "cumulative_uav_queue_delay_seconds": float(
                sum(hop["queue_s"] for hop in completed_uav_hops)
                + terminal_uav_queue_elapsed
            ),
            "cumulative_uav_tx_delay_seconds": float(
                pkt.get("cumulative_actual_uav_tx_seconds", 0.0)
            ),
            "s2u_queue_delay_seconds": s2u_queue_elapsed,
            "s2u_tx_delay_seconds": (
                float(
                    pkt.get(
                        "sr_first_hop_cumulative_actual_tx_seconds",
                        pkt.get("s2u_actual_tx_seconds", 0.0),
                    )
                )
                if s2u_applicable
                else None
            ),
            "s2u_hol_opportunity_slot_count": (
                int(pkt.get("s2u_hol_opportunity_slot_count", 0))
                if pkt.get("task_type") == "COM"
                else None
            ),
            "s2u_hol_service_slot_count": (
                int(pkt.get("s2u_hol_service_slot_count", 0))
                if pkt.get("task_type") == "COM"
                else None
            ),
            "s2u_hol_no_receiver_slot_count": (
                int(pkt.get("s2u_hol_no_receiver_slot_count", 0))
                if pkt.get("task_type") == "COM"
                else None
            ),
            "s2u_hol_receiver_out_of_range_slot_count": (
                int(pkt.get("s2u_hol_receiver_out_of_range_slot_count", 0))
                if pkt.get("task_type") == "COM"
                else None
            ),
            "s2u_hol_no_active_link_slot_count": (
                int(pkt.get("s2u_hol_no_active_link_slot_count", 0))
                if pkt.get("task_type") == "COM"
                else None
            ),
            "s2u_hol_no_positive_capacity_slot_count": (
                int(pkt.get("s2u_hol_no_positive_capacity_slot_count", 0))
                if pkt.get("task_type") == "COM"
                else None
            ),
            "s2u_hol_positive_capacity_but_no_service_slot_count": (
                int(
                    pkt.get(
                        "s2u_hol_positive_capacity_but_no_service_slot_count",
                        0,
                    )
                )
                if pkt.get("task_type") == "COM"
                else None
            ),
        }

    def _record_terminal_outcome(self, pkt, reason):
        if pkt.get("terminal_outcome") is not None:
            return
        mapping = {
            "delivered": "on_time_delivered",
            "late_delivered": "late_delivered",
            "deadline": "expired_dropped",
            "max_hops": "expired_dropped",
            "dropped": "expired_dropped",
            "terminal_deadline": "expired_dropped",
            "sr_admission_drop": "sr_admission_drop",
        }
        outcome = mapping.get(str(reason))
        if outcome is None:
            raise RuntimeError(f"unsupported packet terminal reason: {reason}")
        task_type = self._task_norm(pkt.get("task_type", "COM"))
        generation_time = float(pkt.get("generation_time", 0.0))
        finish_time = float(pkt.get("finish_time", generation_time))
        delivered_to_gs = outcome in {"on_time_delivered", "late_delivered"}
        e2e_seconds = (
            max(finish_time - generation_time, 0.0) if delivered_to_gs else None
        )
        pkt["terminal_outcome"] = outcome
        if getattr(self, "_verify_hop_log_dir", None):
            self._verify_log_packet(pkt, outcome, task_type, e2e_seconds)
        diagnostics = (
            self._packet_terminal_diagnostics(pkt, delivered_to_gs)
            if self.enable_packet_diagnostic_artifacts
            else {}
        )
        self.packet_outcomes.append(
            {
                "packet_id": int(pkt["id"]),
                "source_uav_id": (
                    int(pkt.get("source", -1))
                    if pkt.get("source_kind") == "UAV"
                    else None
                ),
                "source_sr_id": (
                    int(pkt.get("source", -1))
                    if pkt.get("source_kind") == "SR"
                    else None
                ),
                "source_kind": pkt.get("source_kind", "UAV"),
                "task_type": task_type,
                "outcome": outcome,
                "generation_time_seconds": generation_time,
                "finish_time_seconds": finish_time,
                "deadline_seconds": float(pkt.get("deadline", 0.0)),
                "e2e_delay_seconds": e2e_seconds,
                "size_bits": float(pkt.get("size_bits", 0.0)),
                "capture_coverage_ratio": pkt.get("capture_coverage_ratio"),
                "timely_delivered_raw_bits": float(
                    pkt.get("timely_delivered_raw_bits", 0.0)
                ),
                "timely_useful_bits": float(pkt.get("timely_useful_bits", 0.0)),
                "late_delivered_raw_bits": float(
                    pkt.get("late_delivered_raw_bits", 0.0)
                ),
                "late_useful_bits": float(pkt.get("late_useful_bits", 0.0)),
                "delivered_raw_bits": float(pkt.get("delivered_raw_bits", 0.0)),
                "delivered_useful_bits": float(
                    pkt.get("delivered_useful_bits", 0.0)
                ),
                "delivered_to_gs": delivered_to_gs,
                "qos_eligible": bool(pkt.get("qos_eligible", False)),
                "routing_eligible": bool(pkt.get("routing_eligible", False)),
                "delivery_path": pkt.get("delivery_path"),
                "sr_first_hop_switch_count": int(
                    pkt.get("sr_first_hop_switch_count", 0)
                ),
                "sr_first_hop_retransmitted_bits": float(
                    pkt.get("sr_first_hop_retransmitted_bits", 0.0)
                ),
                "sr_waiting_seconds": pkt.get("sr_waiting_seconds"),
                "remaining_bits_at_drop": pkt.get(
                    "sr_admission_remaining_bits"
                ),
                **diagnostics,
            }
        )

    def finalize_episode(self, current_time):
        """Close all packets using the canonical QoS/routing split."""

        for pkt in list(self.get_active_packets()):
            pkt["_verify_terminal_time"] = float(current_time)  # hop-log censoring only
            if bool(pkt.get("qos_eligible", False)):
                sender = int(pkt.get("current", -1))
                event = self._mark_deadline_violation(
                    pkt,
                    float(current_time),
                    sender=sender,
                    reason="terminal_deadline",
                )
            else:
                self._mark_sr_admission_drop(pkt, float(current_time))
        summary = self.packet_metric_summary()
        if getattr(self, "_verify_hop_log_dir", None):
            self._verify_flush_hop_log()
        return summary

    def packet_metric_summary(self):
        """Return conserved task-specific packet outcomes and GS delay metrics."""

        result = {}
        for task_type in ("FOV", "COM"):
            rows = [
                row
                for row in self.packet_outcomes
                if row["task_type"] == task_type
            ]
            counts = {
                name: sum(row["outcome"] == name for row in rows)
                for name in (
                    "on_time_delivered",
                    "late_delivered",
                    "expired_dropped",
                )
            }
            source_generated = int(self.generated_packet_counts[task_type])
            eligible = int(self.eligible_packet_counts[task_type])
            admission_drops = sum(
                row["outcome"] == "sr_admission_drop" for row in rows
            )
            conserved = sum(counts.values())
            expected_source_total = conserved + admission_drops
            if source_generated != expected_source_total:
                raise AssertionError(
                    f"packet outcome conservation failed for {task_type}: "
                    f"source_generated={source_generated}, "
                    f"terminal={expected_source_total}"
                )
            if eligible != conserved:
                raise AssertionError(
                    f"eligible packet conservation failed for {task_type}: "
                    f"eligible={eligible}, terminal={conserved}"
                )
            delivered_delays = [
                float(row["e2e_delay_seconds"])
                for row in rows
                if row["delivered_to_gs"]
            ]
            delivered = len(delivered_delays)
            delay_sum = float(sum(delivered_delays))
            violations = (
                counts["late_delivered"]
                + counts["expired_dropped"]
            )
            result[task_type] = {
                # The established paper column now carries the canonical
                # denominator: FOV plus every activated/generated COM packet.
                "generated_packets": eligible,
                "source_generated_packets": source_generated,
                "eligible_packets": eligible,
                "sr_admission_drop_packets": int(admission_drops),
                **{
                    f"{name}_packets": int(value)
                    for name, value in counts.items()
                },
                "delivered_packets": delivered,
                "delivered_e2e_delay_sum_seconds": delay_sum,
                "average_e2e_delay_seconds": (
                    delay_sum / delivered if delivered else None
                ),
                "violation_packets": int(violations),
                "violation_probability": (
                    float(violations) / eligible if eligible else None
                ),
            }
            if task_type == "FOV":
                result[task_type].update(
                    {
                        "generated_raw_bits": float(self.fov_generated_raw_bits),
                        "timely_delivered_raw_bits": float(
                            self.fov_timely_delivered_raw_bits
                        ),
                        "timely_useful_bits": float(self.fov_timely_useful_bits),
                        "late_delivered_raw_bits": float(
                            self.fov_late_delivered_raw_bits
                        ),
                        "late_useful_bits": float(self.fov_late_useful_bits),
                        "all_delivered_raw_bits": float(
                            self.fov_timely_delivered_raw_bits
                            + self.fov_late_delivered_raw_bits
                        ),
                        "all_useful_bits": float(
                            self.fov_timely_useful_bits
                            + self.fov_late_useful_bits
                        ),
                        "mean_capture_coverage": (
                            float(self.fov_capture_coverage_sum)
                            / int(self.fov_capture_coverage_count)
                            if self.fov_capture_coverage_count
                            else None
                        ),
                        "zero_coverage_packet_count": int(
                            self.fov_zero_coverage_packet_count
                        ),
                    }
                )
            else:
                result[task_type]["timely_delivered_bits"] = float(
                    self.com_timely_delivered_bits
                )
                result[task_type]["late_delivered_bits"] = float(
                    self.com_late_delivered_bits
                )
                result[task_type]["all_delivered_bits"] = float(
                    self.com_timely_delivered_bits
                    + self.com_late_delivered_bits
                )
            path_rows = [
                row for row in rows if bool(row.get("delivered_to_gs", False))
            ]
            result[task_type]["delivery_paths"] = {
                path: {
                    "delivered_packets": int(
                        sum(row.get("delivery_path") == path for row in path_rows)
                    ),
                    "timely_delivered_packets": int(
                        sum(
                            row.get("delivery_path") == path
                            and row.get("outcome") == "on_time_delivered"
                            for row in path_rows
                        )
                    ),
                    "late_delivered_packets": int(
                        sum(
                            row.get("delivery_path") == path
                            and row.get("outcome") == "late_delivered"
                            for row in path_rows
                        )
                    ),
                    "delivered_e2e_delay_sum_seconds": float(
                        sum(
                            float(row["e2e_delay_seconds"])
                            for row in path_rows
                            if row.get("delivery_path") == path
                        )
                    ),
                }
                for path in ("S2G", "S2U_UAV", "UAV")
            }
        result["delivery_path_packet_counts"] = {
            key: int(value)
            for key, value in sorted(self.delivery_path_packet_counts.items())
        }
        result["delivery_path_useful_bits"] = {
            key: float(value)
            for key, value in sorted(self.delivery_path_useful_bits.items())
        }
        result["sr_first_hop"] = {
            "s2u_completed_packets": int(self.s2u_completed_packets),
            "s2g_completed_packets": int(self.s2g_completed_packets),
            "endpoint_switch_count": int(self.sr_first_hop_switch_count),
            "retransmitted_bits": float(
                self.sr_first_hop_retransmitted_bits
            ),
        }
        return result



    def drop_expired_packets(self, current_time):
        """Drop max-hop packets with one filtering pass per UAV queue."""

        violations = []
        for uav_id in range(self.num_UAV):
            kept = deque()
            dropped_bits = 0.0
            for pkt in self.uav_queues[uav_id]:
                if pkt is None:
                    continue
                if pkt.get("done", False):
                    pkt["_queued_uav"] = None
                    dropped_bits += max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    continue
                if int(pkt.get("hops", 0)) >= MAX_PACKET_HOPS:
                    dropped_bits += max(float(pkt.get("rem_bits", 0.0)), 0.0)
                    event = self._mark_deadline_violation(
                        pkt,
                        current_time,
                        sender=uav_id,
                        reason="max_hops",
                        remove_from_queue=False,
                    )
                    pkt["_queued_uav"] = None
                    if event is not None:
                        violations.append(event)
                else:
                    kept.append(pkt)
            self.uav_queues[uav_id] = kept
            self._decrease_backlog(uav_id, dropped_bits)

        # A relay completion can be detached from its sender FIFO before it is
        # appended to the receiver FIFO.  Preserve the historical pool-index
        # order for those candidates, but inspect only live routing packets.
        # Source-side SR packets never enter this index.
        detached_indices = []
        stale_indices = []
        for pool_idx in self._routing_active_idx:
            if not (0 <= pool_idx < len(self.packet_pool)):
                stale_indices.append(pool_idx)
                continue
            pkt = self.packet_pool[pool_idx]
            if (
                pkt is None
                or pkt.get("done", False)
                or pool_idx not in self._active_idx
                or not bool(pkt.get("routing_eligible", False))
            ):
                stale_indices.append(pool_idx)
                continue
            if pkt.get("_queued_uav") is None:
                detached_indices.append(pool_idx)
        for pool_idx in stale_indices:
            self._routing_active_idx.discard(pool_idx)
            if not (0 <= pool_idx < len(self.packet_pool)):
                self._active_idx.discard(pool_idx)
                continue
            stale_packet = self.packet_pool[pool_idx]
            if stale_packet is None or stale_packet.get("done", False):
                self._active_idx.discard(pool_idx)

        for pool_idx in sorted(detached_indices):
            pkt = self.packet_pool[pool_idx]
            if int(pkt.get("hops", 0)) >= MAX_PACKET_HOPS:
                event = self._mark_deadline_violation(
                    pkt,
                    current_time,
                    reason="max_hops",
                    remove_from_queue=False,
                )
                if event is not None:
                    violations.append(event)
        return violations

    # ===== Dual-Queue helpers (no weights) =====
    def _task_norm(self, task_type) -> str:
        t = str(task_type).upper()
        return "FOV" if "FOV" in t else "COM"

    def get_backlog_total(self, node_id:int)->float:
        return float(self.backlog_bits[node_id])

    def get_backlog_task(self, node_id:int, task_type:str)->float:
        # 單一 backlog 沒有 per-task queue：回傳 total 即可（避免舊介面壞掉）
        return float(self.backlog_bits[node_id])

    def active_count(self):
        """回傳目前 active packet 數量（用 _active_idx 管理）"""
        return len(self._active_idx)

    def get_active_packets(self):
        # ★ 安全檢查：邊界 + None（若未來釋放記憶體改成 None 也可）
        pool = self.packet_pool
        safe_idxs = {
            i
            for i in self._active_idx
            if 0 <= i < len(pool)
            and pool[i] is not None
            and not pool[i].get("done", False)
        }
        # 若出現壞索引，順手同步修正 _active_idx
        if safe_idxs != self._active_idx:
            self._active_idx = safe_idxs
        safe_routing_idxs = {
            i
            for i in self._routing_active_idx
            if i in safe_idxs
            and bool(pool[i].get("routing_eligible", False))
        }
        if safe_routing_idxs != self._routing_active_idx:
            self._routing_active_idx = safe_routing_idxs
        # 過濾 done
        return [pool[i] for i in sorted(safe_idxs)]

    # ---------------- VERIFICATION-ONLY per-UAV attribution (UAV_VERIFY_FACTORED_ATTRIB=1) ----------------
    # ---- Verification A/B: stale receiver-lock release and fit-in-slot hop admission ----
    # A (UAV_VERIFY_LOCK_RELEASE=1): at each 0.25 s routing decision, a HOL packet whose locked receiver is no
    #   longer an admissible next hop is unlocked; its partial hop bits are discarded and the hop restarts.
    # B (UAV_VERIFY_FIT_IN_SLOT=1): a new UAV hop starts mid-slot only if the link's remaining capacity in this
    #   slot can finish it; otherwise the packet waits for the next decision. Both default off.
    def _verify_lock_counters_flush(self):
        counters = getattr(self, "_verify_lock_counters", None)
        if counters and any(counters.values()):
            print("[verify-lock] " + " ".join(f"{k}={v:.0f}" for k, v in counters.items()), flush=True)
        detail = getattr(self, "_verify_release_detail", None)
        if detail:
            sent = sorted(d[0] for d in detail)
            age = sorted(d[1] for d in detail)
            print(f"[verify-lock-detail] n={len(detail)} sent_bits min={sent[0]:.3g} median={sent[len(sent)//2]:.3g} "
                  f"max={sent[-1]:.3g} n_sent_lt_1bit={sum(s < 1.0 for s in sent)} | seconds since hop start "
                  f"min={age[0]:.3g} median={age[len(age)//2]:.3g} max={age[-1]:.3g}", flush=True)
        self._verify_release_detail = []
        self._verify_lock_counters = {
            "released_out_of_range": 0, "released_rule_excluded": 0, "released_downstream": 0,
            "wasted_bits": 0.0, "fit_defers": 0, "sliver_ignored": 0,
        }
        self._verify_fit_seen = set()

    def _verify_release_lock(self, uid, pkt, reason):
        uid = int(uid)
        sent = max(float(pkt.get("hop_bits_sent", 0.0)), 0.0)
        start = pkt.get("hop_service_start_time")
        now = float(getattr(getattr(self, "_verify_env_ref", None), "current_time", float("nan")))
        self._verify_release_detail.append(
            (sent, (now - float(start)) if start is not None else float("nan"))
        )
        pkt["hop_receiver"] = None
        pkt["hop_bits_sent"] = 0.0
        pkt["_hop_service_terms"] = []
        pkt["rem_bits"] = float(pkt["size_bits"])
        pkt["hop_service_start_time"] = None
        self.backlog_bits[uid] = float(self.backlog_bits.get(uid, 0.0)) + sent
        self._mark_queue_topology_changed(uav_id=uid)
        self._verify_lock_counters[reason] += 1
        self._verify_lock_counters["wasted_bits"] += sent

    def verify_release_stale_locks(self, env):
        """Option A. Call at the slot boundary, before routing masks/states are built."""
        self._verify_env_ref = env
        locked = {}
        for uid in range(self.num_UAV):
            hol = self.get_hol_packet(uid)
            if hol is not None and hol.get("hop_receiver") is not None:
                locked[uid] = hol
        if not locked:
            return 0
        physical = {
            uid: np.asarray(env.get_routing_action_mask(uid), dtype=bool)
            for uid in range(self.num_UAV)
        }
        saved = {uid: int(pkt["hop_receiver"]) for uid, pkt in locked.items()}
        for pkt in locked.values():
            pkt["hop_receiver"] = None
        try:
            free_masks = self.get_policy_action_masks(env, physical)
        finally:
            for uid, pkt in locked.items():
                pkt["hop_receiver"] = saved[uid]
        released = 0
        # Pass 1: the locked receiver is not admissible even with every lock lifted (range / routing rule).
        for uid in list(locked):
            receiver = saved[uid]
            if not bool(free_masks[uid][receiver]):
                reason = (
                    "released_out_of_range"
                    if not bool(env.is_routing_link_in_range(uid, receiver))
                    else "released_rule_excluded"
                )
                self._verify_release_lock(uid, locked.pop(uid), reason)
                released += 1
        # Pass 2: admissible locally, but its onward route is blocked by the remaining locks.
        for _ in range(self.num_UAV):
            if not locked:
                break
            masks = self.get_policy_action_masks(env, physical)
            stale = [uid for uid in locked if not bool(masks[uid][saved[uid]])]
            if not stale:
                break
            for uid in stale:
                self._verify_release_lock(uid, locked.pop(uid), "released_downstream")
                released += 1
        return released

    def _verify_bits_until_slot_end(self, env, sender, receiver, now, slot_start):
        sender, receiver = int(sender), int(receiver)
        profile = getattr(env, "active_link_capacity_profiles_mbps", {}).get((sender, receiver))
        if profile is None:
            link_type = "U2G" if receiver == int(env.GS_ID) else "U2U"
            path_loss = (
                float(env.PL_ug_cache[sender])
                if link_type == "U2G"
                else float(env.PL_uu_cache[sender, receiver])
            )
            n_links = (
                len(getattr(env, "active_link_capacity_profiles_mbps", {}))
                + len(getattr(env, "active_s2u_capacity_profiles_mbps", {}))
                + len(getattr(env, "active_s2g_capacity_profiles_mbps", {}))
                + 1
            )
            gains = env.channel.gain_profile(link_type, sender, receiver)
            profile, _, _ = env._active_link_capacity_profile(
                link_type, sender, receiver, path_loss,
                float(env.B_tot) / n_links, env.uav_tx_power_dbm, gains,
            )
        profile = np.asarray(profile, dtype=np.float64)
        block = float(FADING_BLOCK_SECONDS)
        k = int(math.floor((float(now) - float(slot_start)) / block + 1e-9))
        if k >= profile.shape[0]:
            return 0.0
        first = profile[k] * 1e6 * max(float(slot_start) + (k + 1) * block - float(now), 0.0)
        return float(first + np.sum(profile[k + 1:]) * 1e6 * block)

    def _verify_fit_defer(self, env, sender, receiver, pkt, now, slot_start):
        """Option B. True when a not-yet-started hop cannot finish before this slot ends."""
        if not getattr(self, "_verify_fit_in_slot", False):
            return False
        if pkt.get("hop_receiver") is not None or float(pkt.get("hop_bits_sent", 0.0)) > PACKET_EPS:
            return False
        if float(now) <= float(slot_start) + 1e-9:
            # A packet that does not fit even a whole slot is allowed to start; A handles a stale lock later.
            return False
        need = float(pkt.get("rem_bits", pkt.get("size_bits", 0.0)))
        if self._verify_bits_until_slot_end(env, sender, receiver, now, slot_start) + PACKET_EPS >= need:
            return False
        key = (int(pkt["id"]), round(float(slot_start), 6))
        if key not in self._verify_fit_seen:
            self._verify_fit_seen.add(key)
            self._verify_lock_counters["fit_defers"] += 1
        return True

    def verify_attribution_reset(self):
        self._verify_lock_counters_flush()
        if not getattr(self, "_verify_lock_atexit_registered", False):
            import atexit
            atexit.register(self._verify_lock_counters_flush)
            self._verify_lock_atexit_registered = True
        self._verify_fit_in_slot = os.environ.get("UAV_VERIFY_FIT_IN_SLOT") == "1"
        self.verify_generated_useful_bits = 0.0
        self._verify_lock_min_bits = float(os.environ.get("UAV_VERIFY_LOCK_MIN_BITS", "0") or 0.0)
        self._verify_attrib = os.environ.get("UAV_VERIFY_FACTORED_ATTRIB") == "1"
        n = int(getattr(self, "num_UAV", 16))
        self._verify_bits_by_uav = [0.0] * n
        self._verify_unattributed_bits = 0.0
        self._verify_bucket_ids = {}
        self._verify_pkt_by_id = {}
        self.verify_episode_totals = {"bits_attributed": 0.0, "bits_unattributed": 0.0,
                                      "viol_attributed": 0, "viol_unattributed": 0,
                                      "eligible_bits": 0.0, "violated_bits": 0.0}
        # P6: violation cost weighted by packet size, in packet-equivalent units of 2500 bits
        self._verify_viol_bits_mode = os.environ.get("UAV_VERIFY_VIOL_BITS") == "1"
        # Per-hop timing log (UAV_VERIFY_HOP_LOG_DIR): one npz per episode, observational only.
        self._verify_hop_log_dir = os.environ.get("UAV_VERIFY_HOP_LOG_DIR")
        self._verify_pkt_rows = []
        self._verify_hop_rows = []

    _VERIFY_OUTCOME_CODE = {"on_time_delivered": 0, "late_delivered": 1, "expired_dropped": 2, "sr_admission_drop": 3}
    _VERIFY_LINK_CODE = {"S2U": 0, "U2U": 1, "U2G": 2, "S2G": 3}

    def _verify_log_packet(self, pkt, outcome, task_type, e2e_seconds):
        index = len(self._verify_pkt_rows)
        task = 0 if task_type == "FOV" else 1
        hops = list(pkt.get("per_hop") or [])
        self._verify_pkt_rows.append((
            task, self._VERIFY_OUTCOME_CODE.get(outcome, 9), float(pkt.get("size_bits", 0.0)),
            float("nan") if e2e_seconds is None else float(e2e_seconds), len(hops),
            1.0 if bool(pkt.get("qos_eligible", False)) else 0.0,
            # age at episode end for packets never delivered (right-censored delay), else NaN
            (float(pkt["_verify_terminal_time"]) - float(pkt.get("generation_time", 0.0)))
            if e2e_seconds is None and "_verify_terminal_time" in pkt else float("nan")))
        for hop in hops:
            link = hop.get("link_type")
            if link is None:
                try:
                    link = "U2G" if int(hop.get("to")) == self.num_UAV else "U2U"
                except (TypeError, ValueError):
                    link = "other"
            self._verify_hop_rows.append((
                index, task, self._VERIFY_LINK_CODE.get(str(link), 4),
                float(hop.get("queue_s", 0.0)), float(hop.get("tx_s", 0.0)), float(hop.get("actual_tx_s", 0.0))))

    def _verify_flush_hop_log(self):
        if not self._verify_hop_log_dir:
            return
        import numpy as np
        from pathlib import Path
        episode = int(getattr(self, "_verify_hop_episode", 0))
        self._verify_hop_episode = episode + 1
        out = Path(self._verify_hop_log_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / f"hops_ep{episode:03d}.npz",
            packets=np.asarray(self._verify_pkt_rows, dtype=np.float64).reshape(-1, 7),
            hops=np.asarray(self._verify_hop_rows, dtype=np.float64).reshape(-1, 6),
            packet_columns=np.asarray(["task(0=FOV,1=COM)", "outcome(0=on_time,1=late,2=dropped,3=sr_admission)",
                                       "size_bits", "e2e_s", "n_hops", "qos_eligible", "censored_age_s"]),
            hop_columns=np.asarray(["packet_index", "task", "link(0=S2U,1=U2U,2=U2G,3=S2G,4=other)",
                                    "queue_s", "tx_s", "actual_tx_s"]),
        )
        self._verify_pkt_rows = []
        self._verify_hop_rows = []

    def _verify_participants(self, pkt):
        """UAVs that handled the packet: UAV source, every UAV hop receiver, current UAV holder."""
        n = int(getattr(self, "num_UAV", 16))
        ids = []
        candidates = list(pkt.get("path", ()) or ())
        if pkt.get("source_kind") == "UAV":
            candidates.insert(0, pkt.get("source"))
        candidates.append(pkt.get("current"))
        for value in candidates:
            if value is None or isinstance(value, (str, bool)):
                continue
            try:
                as_int = int(value)
            except (TypeError, ValueError):
                continue
            if as_int == value and 0 <= as_int < n and as_int not in ids:
                ids.append(as_int)
        return ids

    def _verify_credit_bits(self, pkt, useful_bits):
        ids = self._verify_participants(pkt)
        if not ids:
            self._verify_unattributed_bits += float(useful_bits)
            return
        share = float(useful_bits) / len(ids)
        route_credit = getattr(self, "_verify_route_credit", None)
        for uav_id in ids:
            self._verify_bits_by_uav[uav_id] += share
            if route_credit is not None:
                route_credit[uav_id] = route_credit.get(uav_id, 0.0) + share

    def verify_take_interval_attribution(self, deadline_bucket, sr_to_com_uav):
        """Return and reset per-UAV delivered useful bits since the last call, plus per-UAV
        shares of QoS violations whose deadline bucket equals `deadline_bucket` (deadline in
        (t, t+1] for bucket t+1). Violations of SR packets that never reached a UAV are charged
        to the SR's currently assigned COM UAV when one exists."""
        n = int(getattr(self, "num_UAV", 16))
        bits = list(self._verify_bits_by_uav)
        unattributed_bits = float(self._verify_unattributed_bits)
        self._verify_bits_by_uav = [0.0] * n
        self._verify_unattributed_bits = 0.0
        viol = [0.0] * n
        unattributed_viol = 0
        attributed_viol = 0
        bits_mode = getattr(self, "_verify_viol_bits_mode", False)
        totals = self.verify_episode_totals
        for pkt_id in self._verify_bucket_ids.pop(int(deadline_bucket), ()):
            record = self._performance_deadline_records.get(pkt_id)
            pkt = self._verify_pkt_by_id.get(pkt_id)
            if record is not None and pkt is not None:
                totals["eligible_bits"] += float(pkt.get("size_bits", 0.0))
            if record is None or pkt is None or bool(record["timely_delivered"]):
                self._verify_pkt_by_id.pop(pkt_id, None)
                continue
            size_bits = float(pkt.get("size_bits", 0.0))
            totals["violated_bits"] += size_bits
            weight = size_bits / 2500.0 if bits_mode else 1.0
            ids = self._verify_participants(pkt)
            if not ids and pkt.get("source_kind") == "SR":
                com = sr_to_com_uav.get(int(pkt.get("source", -1)))
                if com is not None:
                    ids = [int(com)]
            if ids:
                for uav_id in ids:
                    viol[uav_id] += weight / len(ids)
                attributed_viol += 1
            else:
                unattributed_viol += 1
            # A violated packet may still be delivered late; keep its reference for bit credit
            # (bit credit uses the live packet dict, not this index), so only drop the index entry.
            self._verify_pkt_by_id.pop(pkt_id, None)
        totals["bits_attributed"] += float(sum(bits))
        totals["bits_unattributed"] += unattributed_bits
        totals["viol_attributed"] += attributed_viol
        totals["viol_unattributed"] += unattributed_viol
        return bits, viol, unattributed_bits, attributed_viol, unattributed_viol

    def reset_packet_state(self):
        # 封包本體
        self.packet_pool = []
        # 活躍索引
        self._active_idx = set()
        self._routing_active_idx = set()
        self._performance_deadline_records = {}
        self._performance_deadline_buckets = {}
        self.verify_attribution_reset()
        if hasattr(self,"_performance_slot_deadline_buckets"):
            self._performance_slot_deadline_buckets.clear()
        self._reset_deadline_index()
        self._queue_topology_revision += 1
        self._queue_topology_events = [("all", None)]
        self._event_service_counters = {
            "active_link_queries": 0,
            "active_link_full_scans": 0,
            "active_link_cache_hits": 0,
            "active_link_incremental_updates": 0,
            "active_link_nodes_rechecked": 0,
            "allocation_rebuilds": 0,
            "resource_bandwidth_serializations": 0,
        }
        # 流水號歸零（或保留原值也行）
        self._next_pkt_id = 0
        # 速率積分緩衝清空
        self.inject_buffer.clear()
        self.source_buffer.clear()
        self.generation_clocks.clear()
        # Dual-Queue backlog tracking
        self.backlog_bits.clear()
        self.uav_queues = {
            uav_id: deque() for uav_id in range(self.num_UAV)
        }
        self.sr_queues = defaultdict(deque)
        self.s2u_backlog_bits = defaultdict(float)
        self.s2u_partial_transmissions = 0
        self.s2u_completed_packets = 0
        self.s2g_completed_packets = 0
        self.sr_first_hop_switch_count = 0
        self.sr_first_hop_retransmitted_bits = 0.0
        # 其他快取
        self.buffer_info = {}
        self.actual_backlog = {}
        self.forwarding_rate = {}
        self.total_delivered = 0
        self.total_violated = 0
        self.fov_delivered= 0
        self.com_delivered= 0
        self.fov_violated = 0
        self.com_violated = 0
        self.partial_transmissions = 0
        self.raw_final_hop_bits = 0.0
        self.timely_goodput_bits = 0.0
        self.fov_generated_raw_bits = 0.0
        self.fov_timely_delivered_raw_bits = 0.0
        self.fov_timely_useful_bits = 0.0
        self.fov_capture_coverage_sum = 0.0
        self.fov_capture_coverage_count = 0
        self.fov_zero_coverage_packet_count = 0
        self.com_timely_delivered_bits = 0.0
        self.total_timely_useful_bits = 0.0
        self.fov_late_delivered_raw_bits = 0.0
        self.fov_late_useful_bits = 0.0
        self.com_late_delivered_bits = 0.0
        self.total_late_useful_bits = 0.0
        self.total_all_useful_bits = 0.0
        self.delivery_path_packet_counts = defaultdict(int)
        self.delivery_path_useful_bits = defaultdict(float)
        self.routing_progress_reward_total = 0.0
        self.routing_positive_progress_reward_total = 0.0
        self.routing_negative_progress_reward_total = 0.0
        self.completed_uav_hop_count = 0
        self.cross_slot_completed_uav_hop_count = 0
        self.wait_actions = 0
        self.deadline_drops = 0
        self.link_slot_budget_violations = 0
        self.generated_packet_counts = {"FOV": 0, "COM": 0}
        self.eligible_packet_counts = {"FOV": 0, "COM": 0}
        self.sr_admission_drop_count = 0
        self.routing_stage_eligible_packet_counts = {"FOV": 0, "COM": 0}
        self.routing_stage_violation_counts = {"FOV": 0, "COM": 0}
        self.routing_immediate_cost_sum = 0.0
        self.pre_routing_violation_count = 0
        self.com_sessions = {}
        self.packet_outcomes = []
        self.delay_log = []  # 每跳記錄
        self.type_delay_accum = {
            "FOV": {"sum_queue": 0.0, "sum_tx": 0.0, "sum_total": 0.0, "count": 0},
            "COM": {"sum_queue": 0.0, "sum_tx": 0.0, "sum_total": 0.0, "count": 0},
        }
        self.fov_ema = {}
        self.fov_ema_initialized = set()
        self.fov_previous_footprints = {}
        self.fov_ema_transition_marker = None
        self.fov_footprint_transition_marker = None
        self.fov_ema_update_count = 0

        # 總延遲時間
    def log_hop_delay(self, env, pkt, current_node, next_hop, link_capacity_mbps, current_time, pkt_bits, backlog_bits):
        """用這顆封包的 bits 計算該 hop 的 queue + tx 延遲，並記錄（不在這裡加 GS +0.1）。"""
        raise RuntimeError(
            "legacy hop-delay training flow is disabled; use serve_active_links()"
        )
        # slot_time = getattr(self, "step_time", 0.25)
        if not np.isfinite(link_capacity_mbps) or link_capacity_mbps <= 0.0:
            return 0.0
        service_bps = max(float(link_capacity_mbps) * 1e6 , 1e-6)
        # print(backlog_bits)
        # print(f"UAV ID = {current_node} task type = {pkt["task_type"]} UAV total bits = {backlog_bits_total} ")
        queue_delay_s = (backlog_bits / service_bps) if backlog_bits > 0.0 else 0.0

        # 傳輸延遲
        tx_delay_s = (pkt_bits / service_bps) if pkt_bits > 0.0 else 0.0
        # 總延遲時間
        hop_delay_ms = (queue_delay_s + tx_delay_s)*1e3 
        pkt["estimated_hop_delay_ms"] = hop_delay_ms
        pkt.setdefault("per_hop", []).append({
        "from": current_node, "to": next_hop,
        "queue_s": queue_delay_s, "tx_s": tx_delay_s, "delay_ms": hop_delay_ms
        })
        # print(
        #     f"[PKT] id={pkt['id']} "
        #     f"type={pkt.get('task_type')} "
        #     f"{current_node}->{next_hop} | "
        #     f"queue={queue_delay_s*1e3:.3f} ms, "
        #     f"tx={tx_delay_s*1e3:.3f} ms, "
        #     f"hop={hop_delay_ms:.3f} ms"
        # )
        # if pkt.get("bits", 0.0) <= 1e-9:
        #     print(f"[ZERO_BITS] id={pkt['id']} cur={pkt['current']} next={next_hop} bits={pkt.get('bits')} done={pkt.get('done')} path={pkt.get('path')[-5:]}")
        if getattr(env, "enable_delay_log", False):
            self.delay_log.append({
                "time": current_time,
                "pkt_id": pkt["id"],
                "task_type": pkt.get("task_type", "UNK"),
                "uav_id": current_node,
                "next_hop": next_hop,
                "capacity_mbps": float(link_capacity_mbps),
                "queue_delay_s": queue_delay_s,
                "tx_delay_s": tx_delay_s,
                "hop_delay_ms": hop_delay_ms,
            })
        
        return hop_delay_ms

    def get_type_delay_stats(self):
        out = {}
        for tt, acc in self.type_delay_accum.items():
            c = max(acc["count"], 1)
            out[tt] = {
                "avg_queue_s": acc["sum_queue"] / c,
                "avg_tx_s":    acc["sum_tx"]    / c,
                "avg_total_s": acc["sum_total"] / c,
                "hops_count":  acc["count"],
            }
        return out

    
    def get_per_packet_e2e(self):
        # 若你相信 pkt["e2e_delay_s"] 已在到達 GS 時累加完成，也可以直接讀 pkt["e2e_delay_s"]
        e2e = defaultdict(lambda: {"task_type": None, "sum_hop_ms": 0.0, "hops": 0})
        for r in self.delay_log:
            pid = r["pkt_id"]
            e2e[pid]["task_type"] = r["task_type"]
            e2e[pid]["sum_hop_ms"] += r["hop_delay_ms"]
            e2e[pid]["hops"]+= 1
        return [{"pkt_id": pid, **v} for pid, v in e2e.items()]
    def debug_print_state_v2(self, uav_id, state, env):
        """Print the canonical routing state using its named feature schema."""

        from observation_strategy import routing_state_feature_names

        names = routing_state_feature_names()
        values = np.asarray(state, dtype=float).reshape(-1)
        if values.shape[0] != len(names):
            raise ValueError(
                f"routing state has {values.shape[0]} values, expected {len(names)}"
            )
        print("\n=== State Breakdown ===")
        for name, value in zip(names, values):
            print(f"{name}: {value}")
        print("=== End of State ===\n")

    def get_state(self, env, uav_id, visited_nodes=None, backlog_bits=None):
        """
        Legacy task-aware routing state with dimension 5N+20.

        This historical helper retains its old field order. Production routing
        uses :meth:`get_state_ta` and its action-wise GS-progress schema.
        """
        

        # ---------- 常數/正規化上限（建構時固定；getter 為 pure read） ----------
        D_MAX = float(self.norm_cfg["D_MAX"])
        B_MAX = float(self.norm_cfg["B_MAX"])
        ETA_MAX = float(self.norm_cfg["ETA_MAX"])

        # ---------- 基本物件 ----------
        N = env.num_UAV
        L = N + 1                           # 含 GS（GS 索引固定為 env.GS_ID）
        uav = env.uav_dict[uav_id]
        assigned_tasks = list(env.multi_tasks.get(uav_id, []))
        assigned_types = {task.get("task_type") for task in assigned_tasks}
        fov_task = next(
            (task for task in assigned_tasks if task.get("task_type") == "FOV"),
            None,
        )
        x_u, y_u, z_u = uav.get_position()
        uav_position = np.array([x_u, y_u, z_u], dtype=float)

        # ---------- Energy ----------
        energy_remaining = env.uav_dict[uav_id].energy
        energy_norm = float(energy_remaining / env.E_max)
        # ---------- Backlog (自己) ----------
        max_bits_norm = 5e7
        if backlog_bits is None:
            # 兼容舊寫法：若沒傳，才退回掃描（但訓練時我們會傳，避免走到這裡）
            my_bits_raw = self.backlog_bits.get(uav_id, 0.0)
        else:
            my_bits_raw = backlog_bits.get(uav_id, 0)
        my_bits = min(my_bits_raw / max_bits_norm, 1.0)
        # # ---------- 任務旗標(規0) ----------
        task_flags = np.zeros(4, dtype=float)     # [Search, FOV, COM, Hovering] 全 0
        fov_task_flag = 0.0                       # 固定 0
        task_feat = np.concatenate([task_flags, np.array([fov_task_flag])], axis=0)  # 4 維

        overlap_ema, unvisited_ema, frontier_ema = self._fov_ema_values(uav_id)

        # ---------- 通訊向量（含 GS）：用 mask+正規化，取代「延遲=1 代表無效」 ----------
        link_valid_mask           = np.zeros(L, dtype=float)
        link_delay_norm           = np.zeros(L, dtype=float)
        link_capacity_norm        = np.zeros(L, dtype=float)
        next_hop_backlog_log_norm = np.zeros(L, dtype=float)

        # 逐鏈路（UAV->UAV），使用 buffer_info
        for link_info in self.buffer_info.get(uav_id, []):
            nh = int(link_info["next_hop"])
            if nh == uav_id:   # 禁止自連結
                continue
            delay = float(link_info["delay"])
            cap   = float(link_info["channel_capacity"])  # Mbps

            link_valid_mask[nh]    = 1.0
            link_delay_norm[nh]    = min(max(delay, 0.0), D_MAX) / D_MAX
            cap_reference = float(
                env.routing_capacity_reference_mbps(uav_id, nh)
            )
            link_capacity_norm[nh] = np.clip(
                max(cap, 0.0) / cap_reference, 0.0, 1.0
            )

            if nh < N:
                if backlog_bits is None:
                    nh_bits = self.backlog_bits.get(nh, 0.0)
                else:
                    nh_bits = backlog_bits.get(nh, 0)
                    
                next_hop_backlog_log_norm[nh] = np.log1p(float(nh_bits)) / np.log1p(B_MAX)

        # GS（單一節點）
        GS = env.GS_ID  # 請確保 GS 索引固定為 N
        if hasattr(env, "gs_capacity"):
            cap_gs = float(env.gs_capacity[uav_id])
            if cap_gs > 0:
                link_valid_mask[GS]    = 1.0
                cap_reference = float(
                    env.routing_capacity_reference_mbps(uav_id, GS)
                )
                link_capacity_norm[GS] = np.clip(
                    max(cap_gs, 0.0) / cap_reference, 0.0, 1.0
                )
                # 若沒有明確的GS延遲估計，給一個保守上限（不偏好也不懲罰）
                if hasattr(env, "gs_delay"):
                    d_gs = float(env.gs_delay[uav_id])
                else:
                    d_gs = D_MAX
                link_delay_norm[GS] = min(max(d_gs, 0.0), D_MAX) / D_MAX

        # ---------- 幾何/回傳緊迫度 ----------
        # 取得 GS 座標（請依你的環境擇一實作）
        if hasattr(env, "gs_position"):
            gs_x, gs_y, gs_z = env.gs_position
        elif hasattr(env, "GS_POS"):
            gs_x, gs_y, gs_z = env.GS_POS
        else:
            gs_x, gs_y, gs_z = 0.0, 0.0, 0.0  # fallback

        # 2D 距離（通常回傳走水平面）
        dist_to_GS = float(np.hypot(x_u - gs_x, y_u - gs_y))
        Dg_max = float(np.hypot(env.env_width, env.env_height))
        dist_to_GS_norm = min(dist_to_GS, Dg_max) / Dg_max
        #lambda_EE
        lambda_EE = float(getattr(env, "lambda_EE_global", 0.2))
        lambda_norm = min(lambda_EE / 0.3, 1.0)

        # 估 ETA (slots) = 距離 / 速度 / dt
        dt = float(getattr(env, "dt", 1.0))
        speed = float(getattr(uav, "speed", getattr(env, "cruise_speed", 1.0)))  # 請對接你的速度欄位
        eta_slots = dist_to_GS / max(speed, 1e-6) / max(dt, 1e-6)
        eta_to_GS_slots_norm = min(eta_slots, ETA_MAX) / ETA_MAX

        # ---------- UAV 身分 one-hot ----------
        uav_id_one_hot = np.zeros(N, dtype=float)
        uav_id_one_hot[uav_id] = 1.0

        # ---------- 最終 state 串接 ----------
        state = np.concatenate([
            uav_id_one_hot,                                    # N
            np.array([energy_norm, my_bits]),      # 2            
            task_feat,                         # 4

            link_valid_mask,                                   # L
            link_delay_norm,                                   # L
            link_capacity_norm,                                # L
            next_hop_backlog_log_norm,                         # L       => B: 4L

            uav_position,                                      # 3
            np.array([dist_to_GS_norm, eta_to_GS_slots_norm]), # 2       => C: 5
            np.array([lambda_norm], dtype=float),

            np.array([overlap_ema, unvisited_ema, frontier_ema])  # 3     => D: 3
        ], dtype=float)

        # 維度檢查：5N + 19
        expected = 5 * N + 20
        assert state.shape[0] == expected, f"State dim mismatch: got {state.shape[0]}, expect {expected}"
        # self.debug_print_state_v2(uav_id, state, env)
        return state

    def get_state_ta(
        self,
        env,
        uav_id,
        visited_nodes=None,
        backlog_bits=None,
        action_mask=None,
    ):
        """
        Canonical task-aware state (dimension = 7N + 31, L=N+1 including GS):
        A 個體/任務: [uav_one_hot(N), energy(1), my_backlog(1), task_flags(4), fov_task_flag(1)]
        B 通訊(逐鏈路; 含GS): [link_valid_mask(L), link_delay_norm(L), link_capacity_norm(L), next_hop_backlog_log_norm(L), gs_progress_norm(L), next_hop_is_fov(L)]
        C 幾何/回傳緊迫度: [uav_position(3), dist_to_GS_norm(1), eta_to_GS_slots_norm(1)]
        D FOV 探索(EMA): [overlap_ema(1), unvisited_ema(1), frontier_ema(1)]
        """

        

        # ---------- 常數/正規化上限（建構時固定；getter 為 pure read） ----------
        D_MAX = float(self.norm_cfg["D_MAX"])
        B_MAX = float(self.norm_cfg["B_MAX"])
        ETA_MAX = float(self.norm_cfg["ETA_MAX"])

        # ---------- 基本物件 ----------
        N = env.num_UAV
        L = N + 1                           # 含 GS（GS 索引固定為 env.GS_ID）
        uav = env.uav_dict[uav_id]
        assigned_tasks = list(env.multi_tasks.get(uav_id, []))
        assigned_types = {task.get("task_type") for task in assigned_tasks}
        fov_task = next(
            (task for task in assigned_tasks if task.get("task_type") == "FOV"),
            None,
        )
        x_u, y_u, z_u = uav.get_position()
        uav_position = np.array([x_u, y_u, z_u], dtype=float)

        # ---------- Altitude features (task-conditioned vertical control) ----------
        # Normalize altitude to [0,1] for stable learning
        z_min = float(getattr(uav, "min_AGL", 50.0))
        z_max = float(getattr(uav, "max_AGL", 200.0))
        z_norm = (float(z_u) - z_min) / max(z_max - z_min, 1e-6)
        z_norm = float(np.clip(z_norm, 0.0, 1.0))

        # Vertical velocity (normalized by dz_cap, which caps per-step vertical motion)
        last = getattr(uav, "last_position", (x_u, y_u, z_u))
        dz = float(z_u - float(last[2]))
        dz_cap_state = float(getattr(env, "dz_cap", 5.0))
        z_vel_norm = float(np.clip(dz / max(dz_cap_state, 1e-6), -1.0, 1.0))

        # Task-dependent target altitude (Search higher, FOV lower)
        if "FOV" in assigned_types:
            z_tgt_norm = 0.2
        elif "Search" in assigned_types:
            z_tgt_norm = 0.8
        else:
            z_tgt_norm = 0.5
        z_err_norm = float(np.clip(z_norm - z_tgt_norm, -1.0, 1.0))

        # FOV quality features (only meaningful for FOV task; otherwise zeros)
        fov_now_clip = 0.0
        fov_err_clip = 0.0
        try:
            if fov_task is not None:
                tx, ty, tz = fov_task["target_pos"]
                _, fov_now, _ = fov_task_metrics(env, uav_id, fov_task)
                fov_now_clip = float(np.clip(fov_now, 0.0, 3.0))
                fov_err_clip = float(np.clip(fov_now - 1.0, -3.0, 3.0))
        except Exception:
            fov_now_clip = 0.0
            fov_err_clip = 0.0
        # ---------- Energy ----------
        energy_remaining = env.uav_dict[uav_id].energy
        energy_norm = float(energy_remaining / env.E_max)
        # ---------- Backlog (自己) ----------
        max_bits_norm = 5e7
        if backlog_bits is None:
            # 兼容舊寫法：若沒傳，才退回掃描（但訓練時我們會傳，避免走到這裡）
            my_bits_raw = self.backlog_bits.get(uav_id, 0.0)
        else:
            my_bits_raw = backlog_bits.get(uav_id, 0)

        my_bits = min(my_bits_raw / max_bits_norm, 1.0)

        # ---------- 任務旗標 ----------
        task_types = ["Search", "FOV", "COM", "Hovering"]
        task_flags = np.zeros(len(task_types), dtype=float)
        for task in assigned_tasks:
            if task["task_type"] in task_types:
                task_flags[task_types.index(task["task_type"])] = 1.0
        fov_task_flag = task_flags[1]
        # 新增：是否為來源 UAV
        is_source_flag = 1.0 if uav_id in env.source_uavs else 0.0
        overlap_ema, unvisited_ema, frontier_ema = self._fov_ema_values(uav_id)

        # ---------- 通訊向量（含 GS）：用 mask+正規化，取代「延遲=1 代表無效」 ----------
        link_valid_mask           = np.zeros(L, dtype=float)
        link_delay_norm           = np.zeros(L, dtype=float)
        link_capacity_norm        = np.zeros(L, dtype=float)
        next_hop_backlog_log_norm = np.zeros(L, dtype=float)
        gs_progress_norm = action_wise_gs_progress(env, uav_id)
        next_hop_is_fov = np.zeros(L, dtype=float)
        effective_mask = self.get_effective_action_mask(
            env, uav_id, action_mask
        )
        link_valid_mask[:] = effective_mask.astype(float)
        hol = self.get_hol_packet(uav_id)
        hol_rem_bits = (
            max(float(hol.get("rem_bits", 0.0)), 0.0)
            if hol is not None
            else 0.0
        )

        # Nominal full-pool qualities describe candidate links. Slot-specific
        # allocated capacities are deliberately kept out of the next state.
        for nh in range(N):
            if nh == uav_id:
                continue
            cap = float(env.Capacity_matrix[uav_id, nh])
            cap_reference = float(
                env.routing_capacity_reference_mbps(uav_id, nh)
            )
            link_capacity_norm[nh] = np.clip(
                max(cap, 0.0) / cap_reference, 0.0, 1.0
            )
            if effective_mask[nh] and cap > 0.0 and hol_rem_bits > 0.0:
                tx_delay_s = hol_rem_bits / (cap * 1e6)
                link_delay_norm[nh] = np.clip(tx_delay_s / D_MAX, 0.0, 1.0)
            if backlog_bits is None:
                nh_bits = self.backlog_bits.get(nh, 0.0)
            else:
                nh_bits = backlog_bits.get(nh, 0.0)
            next_hop_backlog_log_norm[nh] = (
                np.log1p(float(nh_bits)) / np.log1p(B_MAX)
            )
            is_fov = any(
                task["task_type"] == "FOV"
                for task in env.multi_tasks.get(nh, [])
            )
            next_hop_is_fov[nh] = 1.0 if is_fov else 0.0

        GS = env.GS_ID
        if hasattr(env, "gs_capacity"):
            cap_gs = float(env.gs_capacity[uav_id])
            cap_reference = float(
                env.routing_capacity_reference_mbps(uav_id, GS)
            )
            link_capacity_norm[GS] = np.clip(
                max(cap_gs, 0.0) / cap_reference, 0.0, 1.0
            )
            if effective_mask[GS] and cap_gs > 0.0 and hol_rem_bits > 0.0:
                tx_delay_s = hol_rem_bits / (cap_gs * 1e6)
                link_delay_norm[GS] = np.clip(tx_delay_s / D_MAX, 0.0, 1.0)

        # ---------- 幾何/回傳緊迫度 ----------
        # 取得 GS 座標（請依你的環境擇一實作）
        gs_x, gs_y, gs_z = _routing_ground_station_position(env)

        # 2D 距離（通常回傳走水平面）
        dist_to_GS = float(np.hypot(x_u - gs_x, y_u - gs_y))
        Dg_max = float(np.hypot(env.env_width, env.env_height))
        dist_to_GS_norm = min(dist_to_GS, Dg_max) / Dg_max

        # 估 ETA (slots) = 距離 / 速度 / dt
        dt = float(getattr(env, "dt", 1))
        speed = float(getattr(uav, "speed", getattr(env, "cruise_speed", 1.0)))  # 請對接你的速度欄位
        eta_slots = dist_to_GS / max(speed, 1e-6) / max(dt, 1e-6)
        eta_to_GS_slots_norm = min(eta_slots, ETA_MAX) / ETA_MAX
        #lambda_EE
        lambda_EE = float(getattr(env, "lambda_EE_global", 0.2))
        lambda_norm = min(lambda_EE / 0.3, 1.0)

        # ---------- UAV 身分 one-hot ----------
        uav_id_one_hot = np.zeros(N, dtype=float)
        uav_id_one_hot[uav_id] = 1.0

        hol_context = np.zeros(4, dtype=float)
        if hol is not None:
            hol_task = self._task_norm(hol.get("task_type", "COM"))
            hol_context[0] = 1.0 if hol_task == "FOV" else 0.0
            hol_context[1] = 1.0 if hol_task == "COM" else 0.0
            deadline_abs = hol.get("deadline_abs")
            if deadline_abs is not None:
                deadline_window = self.task_deadlines_seconds[hol_task]
                hol_context[2] = np.clip(
                    (float(deadline_abs) - float(getattr(env, "current_time", 0.0)))
                    / deadline_window,
                    0.0,
                    1.0,
                )
            hol_context[3] = np.clip(
                float(hol.get("rem_bits", 0.0))
                / max(float(hol.get("size_bits", 0.0)), PACKET_EPS),
                0.0,
                1.0,
            )

        # ---------- 最終 state 串接 ----------
        state = np.concatenate([
            uav_id_one_hot,                                    # N
            np.array([energy_norm, my_bits]),      # 2
            task_flags,                                        # 4
            np.array([fov_task_flag, is_source_flag]),         # 2

            link_valid_mask,                                   # L
            link_delay_norm,                                   # L
            link_capacity_norm,                                # L
            next_hop_backlog_log_norm,                         # L
            gs_progress_norm,                                  # L
            next_hop_is_fov,                                   # L

            np.array([x_u, y_u, z_norm], dtype=float),             # 3 (z normalized)
            np.array([z_err_norm, z_vel_norm], dtype=float),      # 2 (altitude error & vertical speed)
            np.array([fov_now_clip, fov_err_clip], dtype=float),  # 2 (FOV quality)

            np.array([dist_to_GS_norm, eta_to_GS_slots_norm]), # 2
            np.array([lambda_norm], dtype=float),

            np.array([overlap_ema, unvisited_ema, frontier_ema]), # 3
            hol_context,                                        # 4
        ], dtype=float)

        expected = N + 25 + len(ROUTING_ACTION_FEATURE_GROUPS) * L
        assert state.shape[0] == expected, f"State dim mismatch: got {state.shape[0]}, expect {expected}"
        # self.debug_print_state_v2(uav_id, state, env)
        return state
    # ===== 放在原類別內（與原函式並存），或直接取代 =====
    def calculate_packet_reward_fast(
    self, env, pkt, hop_delay_ms, from_uav, to_target, t, backlog, mode="uav",
    channel_capacity=None
    ):
        raise RuntimeError(
            "legacy per-hop reward flow is disabled; use the canonical "
            "serve_active_links() E2E lifecycle"
        )
        # -----------------------
        # Constants / thresholds
        # -----------------------
        f_c = 2e9
        d_0 = 1
        sigma_sq = -169    # dBm/Hz

        # -----------------------
        # Basic fields
        # -----------------------
        task_type = pkt.get("task_type", "UNKNOWN")
        GS_ID = env.GS_ID
        is_gs = (to_target == GS_ID)

        # bandwidth
        if is_gs:
            B = float(env.B_tot)
        else:
            B = float(env.B_eff_u2u[from_uav]) if hasattr(env, "B_eff_u2u") else float(env.B_tot)

        # -----------------------
        # Channel capacity (Mbps)
        # -----------------------
        if channel_capacity is None:
            if is_gs and (getattr(env, "gs_capacity", None) is not None):
                channel_capacity = float(env.gs_capacity[from_uav])
            elif (not is_gs) and (getattr(env, "Capacity_matrix", None) is not None):
                channel_capacity = float(env.Capacity_matrix[from_uav, to_target])
            else:
                channel_capacity = 0.0

        if not np.isfinite(channel_capacity) or channel_capacity <= 0.0:
            # 注意：你的 e2e 欄位是 e2e_delay_ms
            return task_type, 0.0, False, float(pkt.get("e2e_delay_ms", 0.0)), False, 0.0, 0.0, 0.0, False

        # -----------------------
        # Current accumulated E2E (ms)
        # -----------------------
        pkt_e2e_ms = float(pkt.get("e2e_delay_ms", 0.0))

        # -----------------------
        # Path-loss (prefer env cache)
        # -----------------------
        uav_from = env.uav_dict[from_uav]
        PL = None
        if is_gs and hasattr(env, "PL_ug_cache"):
            try:
                PL = float(env.PL_ug_cache[from_uav])
            except Exception:
                PL = None
        elif (not is_gs) and hasattr(env, "PL_uu_cache"):
            try:
                PL = float(env.PL_uu_cache[from_uav, to_target])
            except Exception:
                PL = None

        if PL is None:
            # fallback geometry
            if is_gs:
                gx, gy, gz = env.GS_pos
                dx = uav_from.x_u - gx
                dy = uav_from.y_u - gy
                dz = uav_from.z_u - gz
                d_3D = math.sqrt(dx*dx + dy*dy + dz*dz) or 1e-6
                ratio = uav_from.z_u / d_3D
                ratio = max(-1.0, min(1.0, ratio))
                angle = math.degrees(math.asin(ratio))

                LOSPL  = ChannelModel.PL_ug(d_3D, d_0, f_c=f_c, mu=2.0)
                NLOSPL = ChannelModel.PL_ug(d_3D, d_0, f_c=f_c, mu=2.4)
                Los_prob = 1.0 / (1.0 + 11.95 * math.exp(-0.136 * (angle - 11.95)))
                PL = Los_prob * LOSPL + (1.0 - Los_prob) * NLOSPL
            else:
                uav_to = env.uav_dict[to_target]
                dx = uav_from.x_u - uav_to.x_u
                dy = uav_from.y_u - uav_to.y_u
                dz = uav_from.z_u - uav_to.z_u
                d_3D = math.sqrt(dx*dx + dy*dy + dz*dz) or 1e-6
                H_u = abs(dz)
                PL = ChannelModel.PL_uu(H_u=H_u, d_3D=d_3D, f_c=2.4)

        # -----------------------
        # Transmission (store-and-forward, bits mean "remaining-to-GS")
        # -----------------------
        dt = float(self.step_time)

        size_bits = float(pkt.get("size_bits", pkt.get("bits", 0.0)))
        rem_bits  = float(pkt.get("rem_bits", size_bits))

        cap_bits_step = float(channel_capacity) * 1e6 * dt
        bits_tx_used  = min(cap_bits_step, rem_bits)
        # --- Update bottleneck (bn_path_mbps) per hop ---
        if bits_tx_used > 0:
            cap_mbps = float(channel_capacity)
            if not np.isfinite(cap_mbps):
                cap_mbps = 0.0
            prev_bn = float(pkt.get("bn_path_mbps", float("inf")))
            pkt["bn_path_mbps"] = min(prev_bn, cap_mbps)
        # ----------------------------------------------
        # 扣「本 hop」剩餘
        rem_bits = max(0.0, rem_bits - bits_tx_used)
        pkt["rem_bits"] = rem_bits
        moved = False
        if rem_bits <= 1e-9 and bits_tx_used > 0:
            # 這一跳傳完了，才允許 forward
            pkt["current"] = to_target
            pkt["hops"] = int(pkt.get("hops", 0)) + 1
            pkt.setdefault("path", []).append(to_target)
            moved = True

            if to_target == env.GS_ID:
                pkt["done"] = True
                pkt["reason"] = "GS"
                pkt["bn_final_mbps"] = float(pkt.get("bn_path_mbps", 0.0))  
                # print("[SET DONE] id=", id(pkt), "done=", pkt.get("done"), "reason=", pkt.get("reason"))
                self.mark_packet_done(pkt, current_time=t, reason="delivered")
                # print(f"[t={t}] 📦 Delivered | task={pkt.get('task_type')} | e2e={pkt.get('e2e_delay_ms', 0.0):.2f} ms | hops={pkt.get('hops',0)}")
            else:
                # 到了下一個中繼點，下一跳要再傳一次完整封包
                pkt["rem_bits"] = size_bits


        # 從 from_uav 的 queue 扣掉本 step 真的送出去的 bits
        if bits_tx_used > 0:
            self.backlog_bits[from_uav] = max(0.0, self.backlog_bits[from_uav] - float(bits_tx_used))

        # 若 hop 完成且 forward 到下一個 UAV，下一個 UAV 的 queue 要「新增一整包 size_bits」
        if moved and (to_target != env.GS_ID):
            self.backlog_bits[to_target] += float(size_bits)
        # -----------------------
        # Energy (comm)
        # -----------------------
        # data_rate_bps_eff = bits_tx_used / max(dt, 1e-9)  # effective bps
        # E_comm = env.energy_model.compute_comm_energy(
        #     uav_idx=from_uav, PL_dB=PL, data_rate=data_rate_bps_eff,
        #     sigma_sq=sigma_sq, B=B, t=dt
        # )
        # if E_comm < 1e-9:
        #     E_comm = 1e-9
        

        # Update UAV energy
        # uav_from.last_energy = uav_from.energy
        # uav_from.energy = max(uav_from.energy - E_comm, 0.0)
        # uav_from.update_battery(uav_from.energy, env.E_max)

        # -----------------------
        # Cost: violation probability (use ms thresholds!)
        # -----------------------
        
        # (A) progress-to-GS shaping (small, stable)
        gx, gy, gz = getattr(env, "GS_pos", (0.0, 0.0, 0.0))
        prev_d = math.hypot(uav_from.x_u - gx, uav_from.y_u - gy)
        if is_gs:
            new_d = 0.0
        else:
            uav_to = env.uav_dict[to_target]
            new_d = math.hypot(uav_to.x_u - gx, uav_to.y_u - gy)

        # kappa = 5e-3
        progress = (prev_d - new_d)  # >0 means closer to GS

        # (B) congestion penalty: prefer next hop with smaller backlog
        # use env-side backlog estimate (already maintained)
        nh_backlog = float(self.backlog_bits.get(to_target, 0.0)) if (to_target != env.GS_ID) else 0.0
        # log makes it smooth and scale-invariant
        cong_pen = math.log1p(nh_backlog / 1e5)

        pkt_e2e_ms = float(pkt.get("e2e_delay_ms", 0.0))
        if task_type == "FOV":
            tau_ms = float(getattr(env, "tau_FOV_ms", getattr(env, "tau_D_ms", 15.0)))
        else:
            tau_ms = float(getattr(env, "tau_COM_ms", getattr(env, "tau_D_ms", 10.0)))

        # ---- final dense reward (stable) ----
        # weights: start small to avoid exploding TD-targets
        w_prog = 0.02
        w_cong = 0.01

        reward_step = (w_prog * progress) - (w_cong * cong_pen)
        # -----------------------
        # Cost: per-packet violation (stationary!)
        # -----------------------
        violated = False
        cost = 0.0
        pkt_done = bool(pkt.get("done", False))

        if pkt_done:
            
            e2e_delay_ms = pkt_e2e_ms
            violated = (e2e_delay_ms > tau_ms)
            cost = 1.0 if violated else 0.0

            # terminal bonus for delivering to GS (stable, not too sparse)
            if to_target == env.GS_ID:
                reward_step += 1.0  # you can tune 0.5~2.0
                

            return task_type, reward_step, True, e2e_delay_ms, violated, cost, bits_tx_used, None, moved
        
        return task_type, reward_step, False, pkt_e2e_ms, False, 0.0, bits_tx_used, None, moved

    def calculate_packet_reward_fast_Dinkel(
        self, env, pkt, hop_delay_ms, from_uav, to_target, t,
        backlog, mode="uav", channel_capacity=None
    ):
        # 1) 先跑 baseline：確保 rem_bits/backlog_bits/moved/done/violated 全部一致
        task_type, r_base, pkt_done, e2e_ms, violated, cost, bits_tx_used, E_comm, moved = \
            self.calculate_packet_reward_fast(
                env, pkt, hop_delay_ms,
                from_uav=from_uav,
                to_target=to_target,
                t=t,
                backlog=backlog,
                mode=mode,
                channel_capacity=channel_capacity
            )

        # 2) Dinkelbach 的 lambda（由你的 training 週期性更新）
        lam = float(getattr(env, "lambda_EE_global", 0.0))

        # 3) 能量項要做尺度化（不然 reward 會被能量項淹沒）
        #    你可以在 env 設 env.E_COMM_SCALE，例如 10 或 100，視 E_comm 量級而定
        E_SCALE = float(getattr(env, "E_COMM_SCALE", 10.0))
        E_pen = float(E_comm) / max(E_SCALE, 1e-9)

        # 4) ✅ Dinkel reward：R - λE
        r = float(r_base) - lam * E_pen

        return task_type, r, pkt_done, e2e_ms, violated, cost, bits_tx_used, E_comm, moved
    def Rand_selected_test(
        self, uav_id: int, mask=None, visited_nodes=None, rng=None
    ):
        """
        回傳 action = next_hop id (int)，介面完全對齊 DDQN.select_action()
        state 只是為了對齊介面，Rand 不用它。
        """
        action_dim = self.num_UAV + 1  # UAV(0..num_uav-1) + GS(num_uav or gs_id 依你定義)

        # 1) 建 mask
        if mask is None:
            final_mask = np.ones(action_dim, dtype=bool)
        else:
            final_mask = np.asarray(mask, dtype=bool)
        
        # 2) 排除自己
        if 0 <= uav_id < action_dim:
            final_mask[uav_id] = False

        # 3) 排除 visited
        if visited_nodes is not None:
            for node in visited_nodes:
                if 0 <= node < action_dim:
                    final_mask[node] = False

        # 4) 確保至少一個可選
        if not final_mask.any():
            final_mask[:] = True
            if 0 <= uav_id < action_dim:
                final_mask[uav_id] = False

        avail = np.flatnonzero(final_mask)
        local_rng = rng if rng is not None else np.random.default_rng(0)
        return int(local_rng.choice(avail))
