import copy
import os
import numpy as np
import random
import math
from dataclasses import dataclass
from Channel_model import (
    A2G_CARRIER_GHZ,
    A2G_LOS_A,
    A2G_LOS_B,
    A2G_LOS_EXCESS_DB,
    A2G_NLOS_EXCESS_DB,
    ChannelLifecycle,
    FADING_BLOCKS_PER_ROUTING_SLOT,
    NOISE_PSD_DBM_PER_HZ,
    ROUTING_SLOT_SECONDS,
    S2U_TX_POWER_DBM,
    U2U_U2G_TX_POWER_DBM,
    a2g_conditional_path_loss_db,
    a2g_expected_capacity_mbps,
    average_snr_linear,
    block_capacity_profile_mbps,
    effective_capacity_mbps,
    expected_fading_capacity_mbps,
    reference_u2g_max_capacity_mbps,
    reference_u2u_max_capacity_mbps,
    slot_service_bits,
    u2u_path_loss_db,
    normalized_s2u_capacity_utility,
    reference_s2u_max_capacity_mbps,
    s2g_ground_path_loss_db,
    shannon_capacity_mbps,
    validate_bandwidth_hz,
    validate_transmit_power_dbm,
)
from visual_sensing import (
    SEARCH_DETECTION_OVERLAP_THRESHOLD,
    search_detection_overlap_ratio,
    search_footprint,
)
from collections import defaultdict
from Energy_model import EnergyConsumptionModel
from Task_assignment import UAVAssigner, Task
from object import (
    DEFAULT_SR_SPEED_MPS,
    UAV,
    SRTeam,
    GroundTarget,
    validate_sr_speed_mps,
)
from search_path_manager import SearchPathManager
from experiment_config import (
    ASSIGNMENT_CONTRACT_VERSION,
    ASSIGNMENT_FLOW_BY_STRATEGY,
    CANONICAL_UAV_INITIAL_XY_M,
    COMMUNICATION_RANGE_M,
    FOV_COM_PAIR_MAX_DISTANCE_M,
    FOV_ASSIGNMENT_UTILITY_VERSION,
    FOV_QUALITY_TRANSFORM,
    COM_OFFERED_RATE_BPS,
    DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    ENVIRONMENT_HEIGHT_M,
    ENVIRONMENT_WIDTH_M,
    GROUND_STATION_POSITION_M,
    GS_GATEWAY_CONTRACT_VERSION,
    GS_GATEWAY_HARD_RADIUS_M,
    GS_GATEWAY_PROJECTION_MODE,
    GS_GATEWAY_SOFT_RADIUS_M,
    GS_GATEWAY_SOFT_RADIUS_OPERATIONAL,
    NUM_UAV,
    PERMANENT_GS_GATEWAY_UAV_ID,
    REFERENCE_COM_BANDWIDTH_HZ,
    RESERVED_SEARCH_UAV_IDS,
    ROI_COUNT_MAX,
    ROI_COUNT_MIN,
    SR_ROUTE_LIFECYCLE_VERSION,
    SR_INITIAL_RADIUS_M,
    SEARCH_COVERAGE_THRESHOLD,
    TOTAL_COMMUNICATION_BANDWIDTH_HZ,
    TASK_COMPATIBILITY_POLICY,
    TASK_REASSIGNMENT_EE_RETAINED_FRACTION,
    TASK_REASSIGNMENT_PERFORMANCE_WINDOW_SECONDS,
    TASK_REASSIGNMENT_TRIGGER_CONTRACT_VERSION,
    TASK_REASSIGNMENT_TRIGGER_MODES,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
    TASK_REASSIGNMENT_TRIGGER_PERFORMANCE,
    TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
    TASK_REASSIGNMENT_VIOLATION_RATE_INCREASE,
    normalize_task_reassignment_interval_seconds,
    normalize_task_reassignment_trigger_mode,
)
from communication_contract import is_within_s2g_range


@dataclass(frozen=True)
class FovCoverageTransition:
    """Immutable all-participant sample from one pre-commit map snapshot."""

    uav_id: int
    previous_footprint: tuple[int, int, int, int] | None
    current_footprint: tuple[int, int, int, int] | None
    map_changed: bool
    raw_overlap: float | None = None
    raw_unvisited: float | None = None
    raw_frontier: float | None = None
    coverage_contributor: bool = True


class Simulator:
    # Tests and the benchmark may disable reuse for an exact reference run.
    # This is deliberately not exposed as an experiment configuration option.
    _ACTIVE_LINK_CAPACITY_CACHE_ENABLED = True
    # Private equivalence/benchmark hook. Virtual candidate positions continue
    # to use the uncached position predicates.
    _ROUTING_GEOMETRY_CACHE_ENABLED = True
    SR_UAV_CARRIER_GHZ = A2G_CARRIER_GHZ
    SR_UAV_TX_POWER_DBM = S2U_TX_POWER_DBM
    SR_UAV_NOISE_DBM_PER_HZ = NOISE_PSD_DBM_PER_HZ
    A2G_LOS_A = A2G_LOS_A
    A2G_LOS_B = A2G_LOS_B
    SR_UAV_LOS_EXCESS_DB = A2G_LOS_EXCESS_DB
    SR_UAV_NLOS_EXCESS_DB = A2G_NLOS_EXCESS_DB

    def __init__(
        self,
        num_UAV,
        p_u=30,
        rng_streams=None,
        evaluation=False,
        environment_width_m=ENVIRONMENT_WIDTH_M,
        environment_height_m=ENVIRONMENT_HEIGHT_M,
        total_communication_bandwidth_hz=TOTAL_COMMUNICATION_BANDWIDTH_HZ,
        s2u_tx_power_dbm=S2U_TX_POWER_DBM,
        uav_tx_power_dbm=U2U_U2G_TX_POWER_DBM,
        sr_speed_mps_override=None,
    ): #初始化
        self.dt = ROUTING_SLOT_SECONDS
        self.rng_streams = rng_streams
        environment_stream = (
            "evaluation_environment" if evaluation else "environment_dynamics"
        )
        assignment_stream = (
            "evaluation_random_assignment" if evaluation else "random_assignment"
        )
        assignment_trial_stream = (
            "evaluation_random_assignment_trial"
            if evaluation
            else "random_assignment_trial"
        )
        self.environment_rng = (
            rng_streams.numpy(environment_stream)
            if rng_streams is not None
            else np.random.default_rng(0)
        )
        self.assignment_rng = (
            rng_streams.numpy(assignment_stream)
            if rng_streams is not None
            else np.random.default_rng(0)
        )
        self.assignment_trial_rng = (
            rng_streams.numpy(assignment_trial_stream)
            if rng_streams is not None
            else np.random.default_rng(1)
        )
        channel_large_scale_stream = (
            "evaluation_channel_large_scale_state"
            if evaluation
            else "channel_large_scale_state"
        )
        channel_small_scale_stream = (
            "evaluation_channel_small_scale_fading"
            if evaluation
            else "channel_small_scale_fading"
        )
        s2g_small_scale_stream = (
            "evaluation_s2g_small_scale_fading"
            if evaluation
            else "s2g_small_scale_fading"
        )
        self.channel_large_scale_rng = (
            rng_streams.numpy(channel_large_scale_stream)
            if rng_streams is not None
            else np.random.default_rng(60)
        )
        self.channel_small_scale_rng = (
            rng_streams.numpy(channel_small_scale_stream)
            if rng_streams is not None
            else np.random.default_rng(61)
        )
        self.s2g_small_scale_rng = (
            rng_streams.numpy(s2g_small_scale_stream)
            if rng_streams is not None
            else np.random.default_rng(64)
        )
        self.channel_namespace = "evaluation" if evaluation else "training"
        self.sr_update_interval = int(1.0 / self.dt)
        self.sr_update_seconds = float(self.sr_update_interval * self.dt)
        self.sr_speed_mps_override = (
            None
            if sr_speed_mps_override is None
            else validate_sr_speed_mps(sr_speed_mps_override)
        )
        self.sr_base_speed_mps = float(DEFAULT_SR_SPEED_MPS)
        self.sr_speed_mps = float(
            self.sr_base_speed_mps
            if self.sr_speed_mps_override is None
            else self.sr_speed_mps_override
        )
        self.sim_step_count = 0
        if int(num_UAV) != NUM_UAV:
            raise ValueError(
                f"canonical Simulator requires exactly {NUM_UAV} UAVs, got {num_UAV}"
            )
        self.B_tot = validate_bandwidth_hz(total_communication_bandwidth_hz)
        self.s2u_tx_power_dbm = validate_transmit_power_dbm(
            s2u_tx_power_dbm
        )
        self.uav_tx_power_dbm = validate_transmit_power_dbm(
            uav_tx_power_dbm
        )
        self.reference_com_bandwidth_hz = (
            float(REFERENCE_COM_BANDWIDTH_HZ)
            * self.B_tot
            / float(TOTAL_COMMUNICATION_BANDWIDTH_HZ)
        )
        self.E_max = 10000
        self.num_UAV = num_UAV
        self.p_u = np.full(num_UAV, p_u)
        self.energy_model = EnergyConsumptionModel(E_max=self.E_max, N_u=self.num_UAV)
        # self.last_energy = np.full(self.num_UAV, 1000.0)  # 初始為滿能
        self.PL_uu_t= np.zeros( (self.num_UAV , self.num_UAV))
        self.SNR_uu_t= np.zeros( (self.num_UAV , self.num_UAV))
        self.Capacity_matrix = np.zeros( (self.num_UAV , self.num_UAV))
        self.gs_capacity = np.zeros(self.num_UAV+1)
        self.u2u_nominal_capacity = self.Capacity_matrix.copy()
        self.u2g_nominal_capacity = self.gs_capacity.copy()
        self.u2u_range_mask = np.ones(
            (self.num_UAV, self.num_UAV), dtype=bool
        )
        np.fill_diagonal(self.u2u_range_mask, False)
        self.u2g_range_mask = np.ones(self.num_UAV, dtype=bool)
        self.active_link_capacities = {}
        self.active_link_bandwidths = {}
        self.active_s2u_capacities = {}
        self.active_s2g_capacities = {}
        self.active_link_capacity_profiles_mbps = {}
        self.active_s2u_capacity_profiles_mbps = {}
        self.active_s2g_capacity_profiles_mbps = {}
        self.active_link_diagnostics = []
        self._active_link_capacity_cache_enabled = bool(
            self._ACTIVE_LINK_CAPACITY_CACHE_ENABLED
        )
        self._active_link_capacity_cache = {}
        self._active_link_capacity_cache_scope = None
        self._active_link_capacity_cache_hits = 0
        self._active_link_capacity_cache_misses = 0
        self._routing_geometry_cache_enabled = bool(
            self._ROUTING_GEOMETRY_CACHE_ENABLED
        )
        self._routing_geometry_cache = None
        self._routing_geometry_cache_builds = 0
        self._routing_geometry_cache_hits = 0
        self.GS_pos = GROUND_STATION_POSITION_M
        self.GS_ID = self.num_UAV
        self.channel = ChannelLifecycle(
            self.num_UAV,
            self.GS_ID,
            large_scale_rng=self.channel_large_scale_rng,
            small_scale_rng=self.channel_small_scale_rng,
            s2g_small_scale_rng=self.s2g_small_scale_rng,
            namespace=self.channel_namespace,
        )
        self.defer_initial_channel_boundary = False
        self.num_GT = None
        self.N_u = self.num_UAV
        self.UAVs = []
        self.SR_teams=[]
        self.num_SR = 4
        raw_env_width = float(environment_width_m)
        raw_env_height = float(environment_height_m)
        self.env_width = int(raw_env_width)
        self.env_height = int(raw_env_height)
        self.bit_resolution = 2   # 每 5 公尺為 1 像素單位
        if (
            not np.isfinite(raw_env_width)
            or not np.isfinite(raw_env_height)
            or raw_env_width != self.env_width
            or raw_env_height != self.env_height
            or self.env_width <= 0
            or self.env_height <= 0
            or self.env_width % self.bit_resolution
            or self.env_height % self.bit_resolution
        ):
            raise ValueError(
                "environment dimensions must be positive integer multiples of "
                f"{self.bit_resolution} m"
            )
        if any(
            not (0.0 <= x <= self.env_width and 0.0 <= y <= self.env_height)
            for x, y in CANONICAL_UAV_INITIAL_XY_M
        ):
            raise ValueError(
                "environment dimensions place the canonical UAV initial layout "
                "outside map bounds"
            )
        self.grid_size = 5  # 每格 20m，取決於你的 FOV 粒度
        self.map_width = self.env_width // self.bit_resolution
        self.map_height = self.env_height // self.bit_resolution
        self.visited_bitmap = np.zeros((self.map_width, self.map_height), dtype=bool)
        self.uav_list = []
        self.task_list = []
        self.explorer_id_map = np.full((self.map_width, self.map_height), -1)
        self.uav_path = {}
        self.source_uavs = set()
        # 每台無人機開始跳點到GS結束的跳點計算陣列
        self.hop_count = np.zeros(num_UAV, dtype=int)
        # 設定對角線設定對角線
        np.fill_diagonal(self.Capacity_matrix, 0)
        # 初始化延遲違反機率 
        self.violation_prob_matrix = np.zeros((num_UAV + 2, num_UAV + 2))
        self.fov_uavs = []  # 存放 FOV 任務 UAV
        self.cap_uavs = []  # 存放 Capacity 任務 UAV
        self.search_uavs = []
        # ==============設定地面站位置================
        self.x, self.y, self.z = 0, 0, 0
        self.uav_paths = {}  

        # ===== Path-loss diagnostics cache =====
        # Refreshed with channel geometry. Canonical routing progress uses
        # actual endpoint positions at hop completion; the legacy per-hop
        # reward entry point still fails fast.
        self.PL_uu_cache = np.zeros((self.num_UAV, self.num_UAV), dtype=float)
        self.PL_ug_cache = np.zeros(self.num_UAV, dtype=float)
        self.mobility_params = dict(self.energy_model.mobility_params)
        self.assignment_strategy = "k_km"
        self.assignment_rounds = 3
        self.fov_com_pair_max_distance_m = FOV_COM_PAIR_MAX_DISTANCE_M
        self.search_coverage_threshold = SEARCH_COVERAGE_THRESHOLD
        self.reserved_search_uav_ids = RESERVED_SEARCH_UAV_IDS
        self.permanent_gs_gateway_uav_id = PERMANENT_GS_GATEWAY_UAV_ID
        self.com_offered_rate_bps = COM_OFFERED_RATE_BPS
        self.search_release_time = None
        self.search_release_coverage = None
        self.search_release_reassignment_pending = False
        self.assignment_invocations = 0
        self.search_to_hover_conversions = 0
        self.assignment_history = []
        self.pending_assignment_events = []
        self._performance_reassignment_samples = []
        self.performance_reassignment_history = []
        self.performance_interval_history = []
        self._last_full_assignment_time_seconds = None
        self.sr_direct_to_gs = {}
        self.sr_direct_state_history = []
        self._com_outage_since_by_pair = {}
        self._com_outage_observation_count = 0
        self._com_reassignment_trial_count = 0
        self._last_com_reassignment_evaluation_time_seconds = None
        self._last_com_outage_observation_time_seconds = None
        self._last_com_outage_observation_source = None
        self.com_reassignment_history = []
        self.task_reassignment_trigger_mode = (
            DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE
        )
        self.task_reassignment_interval_seconds = None
        self._last_periodic_reassignment_schedule_seconds = None
        self.active_episode_index = None

    def configure_method(
        self,
        method_spec,
        *,
        task_reassignment_trigger_mode=DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
        task_reassignment_interval_seconds=None,
    ):
        """Install comparison strategies before any episode reset."""

        self.assignment_strategy = str(method_spec.assignment)
        self.assignment_rounds = int(method_spec.assignment_rounds)
        self.fov_com_pair_max_distance_m = FOV_COM_PAIR_MAX_DISTANCE_M
        self.search_coverage_threshold = SEARCH_COVERAGE_THRESHOLD
        self.task_reassignment_trigger_mode = (
            normalize_task_reassignment_trigger_mode(
                task_reassignment_trigger_mode
            )
        )
        self.task_reassignment_interval_seconds = (
            normalize_task_reassignment_interval_seconds(
                task_reassignment_interval_seconds,
                mode=self.task_reassignment_trigger_mode,
            )
        )

    def add_uav_path(self, uav_id, path): # 記錄 UAV 路徑
        """存儲 UAV 移動軌跡"""
        self.uav_paths[uav_id] = path  
    # ======================建立無人機列表(左邊集合的頂點)=========================
    def get_available_uav_ids(self):
        """
        取得目前處於 Search 狀態、電量正常、可參與任務分配的 UAV ID 清單
        """
        uav_ids = []
        for uav in self.UAVs:
            uav_ids.append(uav.id)
        return uav_ids

    # ==================任務分配===========================
    def _build_assignment_candidate(self, *, reassignment_trial=False):
        if self.channel.movement_interval_index is None:
            raise RuntimeError(
                "task assignment requires an initialized movement-interval channel state"
            )
        service_tasks = [
            task for task in self.task_list if task.task_type in {"FOV", "COM"}
        ]
        coverage = float(np.asarray(self.visited_bitmap, dtype=bool).mean())
        search_active = not self._search_phase_over and coverage < self.search_coverage_threshold
        reserved = (
            set(self.reserved_search_uav_ids) if search_active else set()
        )
        reserved.add(self.permanent_gs_gateway_uav_id)
        uav_id_list = [
            uav_id for uav_id in self.get_available_uav_ids() if uav_id not in reserved
        ]
        assigner = UAVAssigner(
            self,
            assignment_rng=(
                self.assignment_trial_rng
                if reassignment_trial
                else self.assignment_rng
            ),
        )
        assigner.assign_tasks(
            uav_id_list,
            service_tasks,
            K=self.assignment_rounds,
            strategy=self.assignment_strategy,
            max_distance_m=self.fov_com_pair_max_distance_m,
            coverage_threshold=self.search_coverage_threshold,
        )
        return assigner

    def _assigned_com_by_sr(self, assignments=None, snapshot=None):
        result = {}
        if assignments is None:
            for uav_id, entries in self.multi_tasks.items():
                for task in entries:
                    if task.get("task_type") == "COM":
                        result[int(task["target_obj_id"])] = int(uav_id)
            return result
        snapshot = list(snapshot if snapshot is not None else self.task_list)
        for uav_id, entries in assignments.items():
            for task_index, task_type, _utility in entries:
                if task_type == "COM":
                    result[int(snapshot[int(task_index)].target_obj_id)] = int(uav_id)
        return result

    def _assigned_service_pairs(self):
        pairs = {"FOV": {}, "COM": {}}
        for uav_id, entries in self.multi_tasks.items():
            for task in entries:
                task_type = str(task.get("task_type"))
                if task_type in pairs and task.get("target_obj_id") is not None:
                    pairs[task_type][int(task["target_obj_id"])] = int(uav_id)
        return pairs

    @staticmethod
    def _trigger_reason_names(triggers):
        names = []
        for trigger in triggers:
            event = str(trigger.get("event", "unknown"))
            if event == "system_performance_degradation":
                candidates = trigger.get("reasons", ())
            else:
                candidates = (event,)
            for candidate in candidates:
                candidate = str(candidate)
                if candidate not in names:
                    names.append(candidate)
        return names

    def _commit_assignment(
        self,
        assigner,
        *,
        trigger=None,
        performance_observation=None,
        packet_engine=None,
        assignment_time_seconds=None,
    ):
        assignment_time = float(
            self.current_time
            if assignment_time_seconds is None
            else assignment_time_seconds
        )
        previous_roles = {
            uid: sorted(task["task_type"] for task in self.multi_tasks.get(uid, []))
            for uid in range(self.num_UAV)
        }
        previous_pairs = self._assigned_service_pairs()
        previous_com = self._assigned_com_by_sr()
        self.task_list = list(assigner._snapshot_tasks)
        assigner.build_uav_tasks_from_assignment()
        current_com = self._assigned_com_by_sr()
        current_pairs = self._assigned_service_pairs()
        changed_sr_ids = {
            sr_id
            for sr_id in set(previous_com) | set(current_com)
            if previous_com.get(sr_id) != current_com.get(sr_id)
        }
        if packet_engine is not None and changed_sr_ids:
            packet_engine.synchronize_assignment_first_hops(self, changed_sr_ids)
    # ====================更新探索區域=====================
        self.assignment_invocations += 1
        self.last_assignment = assigner
        triggers = copy.deepcopy(self.pending_assignment_events)
        if trigger is not None:
            if isinstance(trigger, (list, tuple)):
                triggers.extend(copy.deepcopy(list(trigger)))
            else:
                triggers.append(copy.deepcopy(trigger))
        if not triggers and self.assignment_invocations == 1:
            triggers.append(
                {
                    "event": "episode_initial_assignment",
                    "time_seconds": assignment_time,
                }
            )
        pair_changes = []
        for task_type in ("FOV", "COM"):
            before = previous_pairs[task_type]
            after = current_pairs[task_type]
            for target_id in sorted(set(before) | set(after)):
                old_uav_id = before.get(target_id)
                new_uav_id = after.get(target_id)
                if old_uav_id == new_uav_id:
                    continue
                change = {
                    "task_type": task_type,
                    "target_id": int(target_id),
                    "old_uav_id": old_uav_id,
                    "new_uav_id": new_uav_id,
                }
                if task_type == "COM":
                    change.update(
                        {
                            "sr_id": int(target_id),
                            "old_uav_in_upload_range": (
                                bool(self.is_s2u_in_range(target_id, old_uav_id))
                                if old_uav_id is not None
                                else None
                            ),
                            "new_uav_in_upload_range": (
                                bool(self.is_s2u_in_range(target_id, new_uav_id))
                                if new_uav_id is not None
                                else None
                            ),
                        }
                    )
                pair_changes.append(change)
        if performance_observation is None:
            performance_observation = self._performance_window_snapshot(
                assignment_time
            )
        performance_windows = copy.deepcopy(performance_observation)
        self.assignment_history.append(
            {
                "invocation": int(self.assignment_invocations),
                "episode_index": self.active_episode_index,
                "time_seconds": assignment_time,
                "discovered_roi_count": int(self.count_found_targets()),
                "role_changes": [
                    {"uav_id": uid, "before": previous_roles[uid], "after": current}
                    for uid in range(self.num_UAV)
                    if (current := sorted(task["task_type"] for task in self.multi_tasks[uid]))
                    != previous_roles[uid]
                ],
                "triggers": triggers,
                "trigger_reasons": self._trigger_reason_names(triggers),
                "performance_windows": performance_windows,
                "observed_performance_reasons": list(
                    performance_windows.get(
                        "observed_degradation_reasons", ()
                    )
                ),
                "pair_changes": pair_changes,
            }
        )
        self.pending_assignment_events = []
        self._performance_reassignment_samples = []
        self._last_full_assignment_time_seconds = assignment_time
        self.observe_com_outage_state(
            assignment_time,
            observation_source="assignment_commit",
        )
        self.last_assignment_metadata = self.assignment_metadata()
        return changed_sr_ids

    def assign_tasks(
        self,
        *,
        packet_engine=None,
        assignment_time_seconds=None,
        trigger=None,
        performance_observation=None,
    ):
        if packet_engine is None:
            packet_engine = getattr(self, "_assignment_packet_engine", None)
        if assignment_time_seconds is None:
            assignment_time_seconds = getattr(
                self, "_assignment_boundary_time_seconds", None
            )
        assigner = self._build_assignment_candidate()
        return self._commit_assignment(
            assigner,
            trigger=trigger,
            performance_observation=performance_observation,
            packet_engine=packet_engine,
            assignment_time_seconds=assignment_time_seconds,
        )

    def _refresh_com_outage_tracking(self, observation_time_seconds):
        now = float(observation_time_seconds)
        active = {}
        for sr_id, uav_id in self._assigned_com_by_sr().items():
            pair = (int(sr_id), int(uav_id))
            if not self.is_s2g_in_range(sr_id) and not self.is_s2u_in_range(
                sr_id, uav_id
            ):
                active[pair] = self._com_outage_since_by_pair.get(pair, now)
        self._com_outage_since_by_pair = active
        return dict(active)

    def observe_com_outage_state(
        self, observation_time_seconds, *, observation_source
    ):
        """Refresh continuous SR-COM outage timers after authoritative motion."""

        now = float(observation_time_seconds)
        if not np.isfinite(now) or now < 0.0:
            raise ValueError("COM outage observation time must be finite and non-negative")
        observation_source = str(observation_source)
        if observation_source not in {
            "uav_position_substep",
            "sr_position_boundary",
            "assignment_commit",
        }:
            raise ValueError(f"unknown COM outage observation source: {observation_source}")
        self._com_outage_observation_count += 1
        self._last_com_outage_observation_time_seconds = now
        self._last_com_outage_observation_source = observation_source
        return self._refresh_com_outage_tracking(now)

    def _com_outage_pairs_ready_for_trial(self, now):
        now = float(now)
        return {
            pair
            for pair, since in self._com_outage_since_by_pair.items()
            if now - float(since) >= 1.0 - 1e-12
        }

    def record_reassignment_performance_interval(
        self,
        *,
        start_time_seconds,
        end_time_seconds,
        delivered_useful_bits,
        mobility_energy_j,
        deadline_eligible_packets,
        deadline_violated_packets,
        mu_delay=0.0,
        delay_cost_scale_packets=1.0,
        td3_delay_cost_enabled=False,
    ):
        """Record one authoritative one-second system-performance slice."""

        start = float(start_time_seconds)
        end = float(end_time_seconds)
        if not math.isclose(end - start, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("reassignment performance slices must be one second")
        eligible = int(deadline_eligible_packets)
        violated = int(deadline_violated_packets)
        if eligible < 0 or violated < 0 or violated > eligible:
            raise ValueError("invalid deadline-window QoS counts")
        interval_history = getattr(self, "performance_interval_history", None)
        if interval_history is None:
            interval_history = []
            self.performance_interval_history = interval_history
        if interval_history:
            previous_end = float(
                interval_history[-1]["end_time_seconds"]
            )
            if not math.isclose(start, previous_end, rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError("reassignment performance slices are not contiguous")
        if (
            self._last_full_assignment_time_seconds is not None
            and start < float(self._last_full_assignment_time_seconds) - 1e-12
        ):
            raise RuntimeError("performance slice predates the last assignment")
        scale = float(delay_cost_scale_packets)
        multiplier = float(mu_delay)
        if scale <= 0.0 or not np.isfinite(scale):
            raise ValueError("delay cost scale must be positive")
        if multiplier < 0.0 or not np.isfinite(multiplier):
            raise ValueError("delay cost multiplier must be non-negative")
        normalized_cost = violated / scale
        row = {
            "scenario_id": getattr(self, "active_scenario_id", None),
            "episode_index": getattr(self, "active_episode_index", None),
            "start_time_seconds": start,
            "end_time_seconds": end,
            "delivered_useful_bits": float(delivered_useful_bits),
            "mobility_energy_j": float(mobility_energy_j),
            "deadline_eligible_packets": eligible,
            "deadline_violated_packets": violated,
            "td3_delay_cost_enabled": bool(td3_delay_cost_enabled),
            "mu_delay": multiplier,
            "normalized_delay_cost": float(normalized_cost),
            "weighted_delay_cost": float(
                multiplier * normalized_cost if td3_delay_cost_enabled else 0.0
            ),
            "assignment_invocation": int(
                getattr(self, "assignment_invocations", 0)
            ),
        }
        sample = dict(row)
        # VERIFICATION-ONLY (P7): generated useful bits of this slice (delivery-ratio denominator).
        engine = getattr(self, "_verify_packet_engine", None) or getattr(self, "_assignment_packet_engine", None)
        generated_total = float(getattr(engine, "verify_generated_useful_bits", 0.0)) if engine is not None else 0.0
        last_total = float(getattr(self, "_verify_gen_last", 0.0))
        if generated_total < last_total:
            last_total = 0.0
        sample["verify_generated_useful_bits"] = generated_total - last_total
        self._verify_gen_last = generated_total
        self._performance_reassignment_samples.append(sample)
        interval_history.append(dict(row))

    @staticmethod
    def _summarize_performance_window(samples):
        useful_bits = float(sum(row["delivered_useful_bits"] for row in samples))
        energy_j = float(sum(row["mobility_energy_j"] for row in samples))
        eligible = int(sum(row["deadline_eligible_packets"] for row in samples))
        violated = int(sum(row["deadline_violated_packets"] for row in samples))
        return {
            "start_time_seconds": float(samples[0]["start_time_seconds"]),
            "end_time_seconds": float(samples[-1]["end_time_seconds"]),
            "delivered_useful_bits": useful_bits,
            "mobility_energy_j": energy_j,
            "energy_efficiency_bits_per_j": (
                useful_bits / energy_j if energy_j > 0.0 else None
            ),
            "deadline_eligible_packets": eligible,
            "deadline_violated_packets": violated,
            "delay_violation_rate": (
                float(violated) / float(eligible) if eligible else None
            ),
        }

    @staticmethod
    def _performance_degradation_reasons(previous, recent):
        reasons = []
        previous_ee = previous["energy_efficiency_bits_per_j"]
        recent_ee = recent["energy_efficiency_bits_per_j"]
        if previous_ee is not None and recent_ee is not None and previous_ee > 0.0:
            threshold = TASK_REASSIGNMENT_EE_RETAINED_FRACTION * previous_ee
            if recent_ee < threshold or math.isclose(
                recent_ee,
                threshold,
                rel_tol=1e-12,
                abs_tol=1e-15,
            ):
                reasons.append("energy_efficiency_relative_drop")
        previous_violation = previous["delay_violation_rate"]
        recent_violation = recent["delay_violation_rate"]
        if (
            previous_violation is not None
            and recent_violation is not None
            and recent_violation - previous_violation
            >= TASK_REASSIGNMENT_VIOLATION_RATE_INCREASE - 1e-12
        ):
            reasons.append("delay_violation_rate_increase")
        return reasons

    def _performance_window_snapshot(self, now):
        """Describe the current adjacent windows without changing trigger state."""

        now = float(now)
        window_seconds = int(TASK_REASSIGNMENT_PERFORMANCE_WINDOW_SECONDS)
        required = 2 * window_seconds
        samples_so_far = getattr(self, "_performance_reassignment_samples", [])
        if len(samples_so_far) < required:
            return {
                "status": "insufficient_history",
                "required_seconds": int(required),
                "available_seconds": int(len(samples_so_far)),
                "previous": None,
                "recent": None,
                "observed_degradation_reasons": [],
            }
        samples = samples_so_far[-required:]
        if not math.isclose(
            float(samples[-1]["end_time_seconds"]),
            now,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError("performance evaluation is not aligned to boundary time")
        previous = self._summarize_performance_window(samples[:window_seconds])
        recent = self._summarize_performance_window(samples[window_seconds:])
        reasons = self._performance_degradation_reasons(previous, recent)
        return {
            "status": "complete",
            "required_seconds": int(required),
            "available_seconds": int(len(samples_so_far)),
            "previous": previous,
            "recent": recent,
            "observed_degradation_reasons": list(reasons),
        }

    def _observe_reassignment_performance(self, now):
        """Record one mode-independent performance observation per boundary."""

        snapshot = self._performance_window_snapshot(now)
        evaluation = {
            "time_seconds": float(now),
            **copy.deepcopy(snapshot),
        }
        if not hasattr(self, "performance_reassignment_history"):
            self.performance_reassignment_history = []
        self.performance_reassignment_history.append(copy.deepcopy(evaluation))
        return evaluation

    def observe_terminal_reassignment_performance(self, now):
        """Record the terminal boundary without evaluating reassignment policy.

        The final interval's delivery, energy, and deadline counters have already
        been recorded when this is called.  Keeping this separate from
        ``prepare_next_movement_interval`` prevents the terminal boundary from
        moving entities, advancing the channel, or applying a reassignment.
        """

        return self._observe_reassignment_performance(float(now))

    def _performance_trigger_from_observation(self, observation):
        """Apply the selected trigger policy to a recorded observation."""

        if getattr(
            self,
            "task_reassignment_trigger_mode",
            DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
        ) != TASK_REASSIGNMENT_TRIGGER_PERFORMANCE:
            return None
        reasons = list(observation.get("observed_degradation_reasons", ()))
        if observation.get("status") != "complete" or not reasons:
            return None
        return {
            "event": "system_performance_degradation",
            "time_seconds": float(observation["time_seconds"]),
            "reasons": reasons,
            "windows": {
                key: copy.deepcopy(observation.get(key))
                for key in (
                    "status",
                    "required_seconds",
                    "available_seconds",
                    "previous",
                    "recent",
                    "observed_degradation_reasons",
                )
            },
        }

    def _performance_reassignment_trigger(self, now):
        """Backward-compatible helper that observes and applies the active policy."""

        observation = self._observe_reassignment_performance(now)
        return self._performance_trigger_from_observation(observation)

    def _periodic_reassignment_trigger(self, now):
        """Consume one origin-anchored periodic boundary at most once."""

        if (
            getattr(
                self,
                "task_reassignment_trigger_mode",
                DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
            )
            != TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
        ):
            return None
        interval = getattr(self, "task_reassignment_interval_seconds", None)
        if interval is None:
            raise RuntimeError("new_roi_periodic is missing its interval")
        now = float(now)
        if not np.isfinite(now) or now <= 0.0:
            return None
        schedule_index = int(round(now / float(interval)))
        if schedule_index <= 0:
            return None
        scheduled_time = float(schedule_index * int(interval))
        if not math.isclose(
            now, scheduled_time, rel_tol=0.0, abs_tol=1e-12
        ):
            return None
        last = getattr(
            self, "_last_periodic_reassignment_schedule_seconds", None
        )
        if last is not None and scheduled_time <= float(last) + 1e-12:
            return None
        self._last_periodic_reassignment_schedule_seconds = scheduled_time
        return {
            "event": "fixed_interval_reassignment",
            "time_seconds": now,
            "scheduled_time_seconds": scheduled_time,
            "interval_seconds": int(interval),
            "schedule_index": schedule_index,
        }

    def _candidate_assignment_is_complete(self, assigner):
        expected = {
            (task.task_type, int(task.target_obj_id))
            for task in assigner._snapshot_tasks
            if task.task_type in {"FOV", "COM"}
        }
        assigned = []
        for entries in assigner.assignments.values():
            for task_index, task_type, _utility in entries:
                task = assigner._snapshot_tasks[int(task_index)]
                assigned.append((task_type, int(task.target_obj_id)))
        return len(assigned) == len(expected) and set(assigned) == expected

    # ---- VERIFICATION-ONLY (P7) degradation-triggered reassignment ----
    _VERIFY_P7_SETTLE_S = 30          # no checks within 30 s of any committed assignment
    _VERIFY_P7_WINDOW_S = 10          # 10 s evaluation windows
    _VERIFY_P7_RETRY_S = 10.0         # wait after a rejected candidate
    _VERIFY_P7_DVP_ABS = 0.02         # (a) recent DVP >= 2 x the 1% target
    _VERIFY_P7_MIN_ELIGIBLE = 100     # (a) needs at least this many eligible packets
    _VERIFY_P7_DELIVERY_FRACTION = 0.8  # (b) delivery ratio <= 0.8 x post-settle baseline
    _VERIFY_P7_OUTAGE_S = 3.0         # (c) a COM pair disconnected for >= 3 s
    _VERIFY_P7_ACCEPT_GAIN = 1.05     # accept when candidate utility >= 1.05 x current

    def _verify_p7_reset(self):
        counts = getattr(self, "_verify_p7_counts", None)
        if counts and any(counts.values()):
            print("[verify-p7] " + " ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
        self._verify_p7_counts = {
            "triggered": 0, "reason_dvp": 0, "reason_delivery": 0, "reason_com_outage": 0,
            "accepted": 0, "accepted_by_utility": 0, "accepted_by_reconnect": 0, "rejected": 0,
            "baselines_set": 0,
        }
        self._verify_p7_baseline = None
        self._verify_p7_next_try = 0.0
        self._verify_gen_last = 0.0
        if not getattr(self, "_verify_p7_atexit_registered", False):
            import atexit
            atexit.register(self._verify_p7_reset)
            self._verify_p7_atexit_registered = True

    def _verify_assignment_utilities(self, candidate):
        """(candidate total utility, current assignment's utility) on the candidate's utility matrix."""
        problems = getattr(candidate, "last_round_problems", None) or []
        if not problems:
            return 0.0, 0.0
        utility = np.asarray(problems[0][0], dtype=float)
        feasible = np.zeros(utility.shape, dtype=bool)
        for _round_utility, round_feasible in problems:
            feasible |= np.asarray(round_feasible, dtype=bool)
        rows = {int(uid): row for row, uid in enumerate(candidate.assignments.keys())}
        service = [task for task in candidate._snapshot_tasks if task.task_type in {"FOV", "COM"}]
        cols = {(task.task_type, int(task.target_obj_id)): col for col, task in enumerate(service)}
        candidate_total = float(sum(
            float(entry[2]) for entries in candidate.assignments.values() for entry in entries
        ))
        current_total = 0.0
        for uav_id, entries in self.multi_tasks.items():
            row = rows.get(int(uav_id))
            if row is None:
                continue
            for task in entries:
                task_type = str(task.get("task_type"))
                target = task.get("target_obj_id")
                if task_type not in {"FOV", "COM"} or target is None:
                    continue
                col = cols.get((task_type, int(target)))
                if col is not None and row < utility.shape[0] and col < utility.shape[1] and feasible[row, col]:
                    current_total += float(utility[row, col])
        return candidate_total, current_total

    def _verify_p7_try_reassign(self, now, *, packet_engine=None, performance_observation=None):
        if not hasattr(self, "_verify_p7_counts"):
            self._verify_p7_reset()
        now = float(now)
        samples = list(getattr(self, "_performance_reassignment_samples", []))
        settle, window = self._VERIFY_P7_SETTLE_S, self._VERIFY_P7_WINDOW_S
        count = len(samples)
        if count < settle or now < float(self._verify_p7_next_try) - 1e-9:
            return False
        invocation = int(getattr(self, "assignment_invocations", 0))
        baseline = self._verify_p7_baseline
        if baseline is not None and baseline[0] != invocation:
            baseline = self._verify_p7_baseline = None
        recent = samples[-window:]
        reasons = []
        eligible = sum(int(s["deadline_eligible_packets"]) for s in recent)
        violated = sum(int(s["deadline_violated_packets"]) for s in recent)
        if eligible >= self._VERIFY_P7_MIN_ELIGIBLE and violated / eligible >= self._VERIFY_P7_DVP_ABS:
            reasons.append("p7_dvp_high")
        if baseline is None and count >= settle + window:
            reference = samples[settle:settle + window]
            generated = sum(float(s.get("verify_generated_useful_bits", 0.0)) for s in reference)
            delivered = sum(float(s["delivered_useful_bits"]) for s in reference)
            if generated > 0.0:
                baseline = self._verify_p7_baseline = (invocation, delivered / generated)
                self._verify_p7_counts["baselines_set"] += 1
        delivery_enabled = os.environ.get("UAV_VERIFY_P7_NO_DELIVERY") != "1"
        if delivery_enabled and baseline is not None and baseline[1] > 0.0 and count > settle + window:
            generated = sum(float(s.get("verify_generated_useful_bits", 0.0)) for s in recent)
            delivered = sum(float(s["delivered_useful_bits"]) for s in recent)
            if generated > 0.0 and delivered / generated <= self._VERIFY_P7_DELIVERY_FRACTION * baseline[1]:
                reasons.append("p7_delivery_ratio_drop")
        outage_pairs = {
            pair
            for pair, since in getattr(self, "_com_outage_since_by_pair", {}).items()
            if now - float(since) >= self._VERIFY_P7_OUTAGE_S - 1e-12
        }
        if outage_pairs:
            reasons.append("p7_com_outage")
        if not reasons:
            return False
        counts = self._verify_p7_counts
        counts["triggered"] += 1
        counts["reason_dvp"] += int("p7_dvp_high" in reasons)
        counts["reason_delivery"] += int("p7_delivery_ratio_drop" in reasons)
        counts["reason_com_outage"] += int("p7_com_outage" in reasons)
        candidate = self._build_assignment_candidate(reassignment_trial=True)
        candidate_utility, current_utility = self._verify_assignment_utilities(candidate)
        accept_utility = candidate_utility > 0.0 and candidate_utility >= self._VERIFY_P7_ACCEPT_GAIN * current_utility
        accept_reconnect = False
        if outage_pairs:
            current = self._assigned_com_by_sr()
            candidate_com = self._assigned_com_by_sr(candidate.assignments, candidate._snapshot_tasks)
            complete = self._candidate_assignment_is_complete(candidate)
            reconnected = any(
                candidate_com.get(sr_id) is not None
                and candidate_com.get(sr_id) != old_uav
                and self.is_s2u_in_range(sr_id, candidate_com[sr_id])
                for sr_id, old_uav in outage_pairs
            )
            preserved = all(
                candidate_com.get(sr_id) is not None
                and self.is_s2u_in_range(sr_id, candidate_com[sr_id])
                for sr_id, old_uav in current.items()
                if not self.is_s2g_in_range(sr_id) and self.is_s2u_in_range(sr_id, old_uav)
            )
            accept_reconnect = bool(complete and reconnected and preserved)
        if not (accept_utility or accept_reconnect):
            self._verify_p7_next_try = now + self._VERIFY_P7_RETRY_S
            counts["rejected"] += 1
            return False
        self._commit_assignment(
            candidate,
            trigger={
                "event": "p7_degradation_reassignment",
                "time_seconds": now,
                "reasons": list(reasons),
                "candidate_utility": float(candidate_utility),
                "current_utility": float(current_utility),
                "accepted_by": "utility" if accept_utility else "com_reconnect",
                "outage_pairs": [list(pair) for pair in sorted(outage_pairs)],
            },
            performance_observation=performance_observation,
            packet_engine=packet_engine,
            assignment_time_seconds=now,
        )
        counts["accepted"] += 1
        counts["accepted_by_utility" if accept_utility else "accepted_by_reconnect"] += 1
        self._verify_p7_baseline = None
        self._verify_p7_next_try = 0.0
        return True

    def _try_sustained_com_reassignment(
        self,
        now,
        *,
        packet_engine=None,
        performance_observation=None,
    ):
        now = float(now)
        threshold_pairs = self._com_outage_pairs_ready_for_trial(now)
        if not threshold_pairs:
            return False
        if (
            self._last_com_reassignment_evaluation_time_seconds is not None
            and math.isclose(
                now,
                float(self._last_com_reassignment_evaluation_time_seconds),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            return False
        self._last_com_reassignment_evaluation_time_seconds = now

        current = self._assigned_com_by_sr()
        service_uavs = set(self.get_available_uav_ids())
        coverage = float(np.asarray(self.visited_bitmap, dtype=bool).mean())
        if not self._search_phase_over and coverage < self.search_coverage_threshold:
            service_uavs -= set(self.reserved_search_uav_ids)
        service_uavs.discard(self.permanent_gs_gateway_uav_id)
        if not any(
            any(
                candidate != old_uav and self.is_s2u_in_range(sr_id, candidate)
                for candidate in service_uavs
            )
            for sr_id, old_uav in threshold_pairs
        ):
            return False

        self._com_reassignment_trial_count += 1
        candidate = self._build_assignment_candidate(reassignment_trial=True)
        candidate_com = self._assigned_com_by_sr(
            candidate.assignments, candidate._snapshot_tasks
        )
        complete = self._candidate_assignment_is_complete(candidate)
        threshold_improved = any(
            candidate_com.get(sr_id) is not None
            and candidate_com.get(sr_id) != old_uav
            and self.is_s2u_in_range(sr_id, candidate_com[sr_id])
            for sr_id, old_uav in threshold_pairs
        )
        connected_preserved = all(
            candidate_com.get(sr_id) is not None
            and self.is_s2u_in_range(sr_id, candidate_com[sr_id])
            for sr_id, old_uav in current.items()
            if not self.is_s2g_in_range(sr_id)
            and self.is_s2u_in_range(sr_id, old_uav)
        )
        accepted = bool(complete and threshold_improved and connected_preserved)
        self.com_reassignment_history.append(
            {
                "time_seconds": float(now),
                "threshold_pairs": [list(pair) for pair in sorted(threshold_pairs)],
                "complete_assignment": bool(complete),
                "threshold_pair_reconnected": bool(threshold_improved),
                "previously_connected_pairs_preserved": bool(connected_preserved),
                "accepted": accepted,
            }
        )
        if not accepted:
            return False
        self._commit_assignment(
            candidate,
            trigger={
                "event": "sustained_com_outage_reassignment",
                "time_seconds": float(now),
                "threshold_pairs": [list(pair) for pair in sorted(threshold_pairs)],
            },
            performance_observation=performance_observation,
            packet_engine=packet_engine,
            assignment_time_seconds=now,
        )
        return True

    def update_visited_grid(
        self,
        uav_id,
        *,
        footprint=None,
        coverage_contributor=True,
        observation_time_seconds=None,
    ):
        """
        根據 UAV 的 FOV 更新 visited_grid，並判斷是否有 Ground Target 被發現。
        """
        uav = self.uav_dict[uav_id]
        

         
        # === 檢查每個 Ground Target 是否在此 UAV 的 FOV 中 ===
        for gt in self.gts:
            # print(f"  └─ [GT {gt.id}] 位置=({gt.x}, {gt.y}), is_found={gt.is_found}")

            if (not gt.is_found) and self.is_visible(uav_id, gt, footprint=footprint, coverage_contributor=coverage_contributor):
                # print(f"[觸發] UAV {uav_id}  發現 GT {gt.id}，觸發 FOV + COM")
                sr = self.SR_team_gogo(
                    gt, assignment_time_seconds=observation_time_seconds
                )
                gt.mark_found(uav_id)
                 #  直接給 bonus reward
                if  not gt.rewarded:
                    gt.rewarded = True
                    uav.explore_reward_bonus = getattr(uav, "explore_reward_bonus", 0) + 10.0

                # 新增 FOV 與 COM 任務
                self.task_list.append(Task(
                                    task_id = len(self.task_list),
                                    task_type = "FOV",
                                    target_obj = gt,
                                    target_obj_id = gt.id)
                                    )
                self.task_list.append(Task(
                                    task_id= len(self.task_list),
                                    task_type="COM",
                                    target_obj=sr,
                                    target_obj_id = sr.id)
                                    )
                self.need_reassign = True
                self.pending_assignment_events.append(
                    {
                        "event": "new_roi_discovered",
                        "time_seconds": float(
                            self.current_time
                            if observation_time_seconds is None
                            else observation_time_seconds
                        ),
                        "roi_id": int(gt.id),
                        "discovered_by_uav_id": int(uav_id),
                    }
                )

    def fov_footprint_indices(self, uav_id, *, footprint=None):
        """Rasterize the current Search footprint; VS never uses this API."""

        uav = self.uav_dict[uav_id]
        if not self.is_search_contributor(uav_id):
            return None
        footprint = footprint if footprint is not None else self.search_footprint(uav_id)
        if footprint is None:
            return None
        fov_w, fov_h = footprint.width, footprint.height
        bx_min, bx_max, by_min, by_max, _, _ = self.fov_to_indices_and_patch(
            uav.x_u,
            uav.y_u,
            fov_w,
            fov_h,
            self.env_width,
            self.env_height,
            self.bit_resolution,
            self.visited_bitmap,
        )
        if bx_max < bx_min or by_max < by_min:
            return None
        return (int(bx_min), int(bx_max), int(by_min), int(by_max))

    def mark_search_coverage(
        self,
        uav_id,
        *,
        visited_snapshot=None,
        commit=True,
        coverage_contributor=True,
        footprint=None,
    ):
        """Freeze one FOV sample; only Search contributors may mutate coverage."""

        uav = self.uav_dict[uav_id]
        coverage_contributor = bool(coverage_contributor and self.is_search_contributor(uav_id))
        current = self.fov_footprint_indices(uav_id, footprint=footprint) if coverage_contributor else None
        previous = getattr(uav, "last_box_idx", None)
        previous = tuple(int(value) for value in previous) if previous is not None else None
        snapshot = (
            self.visited_bitmap
            if visited_snapshot is None
            else np.asarray(visited_snapshot, dtype=bool)
        )
        if snapshot.shape != self.visited_bitmap.shape:
            raise ValueError("Search pre-commit bitmap shape is incompatible")
        if current is None:
            return FovCoverageTransition(
                uav_id=int(uav_id),
                previous_footprint=previous,
                current_footprint=None,
                map_changed=False,
                raw_overlap=0.0,
                raw_unvisited=0.0,
                raw_frontier=0.0,
                coverage_contributor=bool(coverage_contributor),
            )
        bx_min, bx_max, by_min, by_max = current
        patch = snapshot[bx_min : bx_max + 1, by_min : by_max + 1]
        map_changed = bool((~patch).any())
        raw_unvisited = float((~patch).mean()) if patch.size else 0.0
        if patch.size:
            border = np.concatenate(
                [patch[0, :], patch[-1, :], patch[:, 0], patch[:, -1]]
            )
            raw_frontier = float((~border).mean())
        else:
            raw_frontier = 0.0
        if previous is None:
            raw_overlap = 0.0
        else:
            lbx_min, lbx_max, lby_min, lby_max = previous
            ix_min, iy_min = max(bx_min, lbx_min), max(by_min, lby_min)
            ix_max, iy_max = min(bx_max, lbx_max), min(by_max, lby_max)
            intersection = (
                (ix_max - ix_min + 1) * (iy_max - iy_min + 1)
                if ix_max >= ix_min and iy_max >= iy_min
                else 0
            )
            raw_overlap = intersection / float(max(patch.size, 1))
        if commit and coverage_contributor:
            self.visited_bitmap[
                bx_min : bx_max + 1, by_min : by_max + 1
            ] = True
        return FovCoverageTransition(
            uav_id=int(uav_id),
            previous_footprint=previous,
            current_footprint=current,
            map_changed=map_changed,
            raw_overlap=float(raw_overlap),
            raw_unvisited=float(raw_unvisited),
            raw_frontier=float(raw_frontier),
            coverage_contributor=bool(coverage_contributor),
        )
        
        # if (not self.search_completed) and self.is_search_done(cov_th=0.8, min_found=4):
        #     self.search_completed = True
        #     print(f" Search done in env: cov={self.visited_bitmap.mean():.3f}, found={self.count_found_targets()}")
        #     self.task_list = [t for t in self.task_list if t.task_type != "Search"]
        #     for uid in getattr(self, "multi_tasks", {}):
        #         self.multi_tasks[uid] = [t for t in self.multi_tasks[uid] if t["task_type"] != "Search"]

    # ===============判斷TG是否有被發現=====================
    def search_coverage_role(self, uav_id):
        """Return the canonical nadir-Search contributor role, or ``None``."""

        roles = tuple(
            task.get("task_type") for task in self.multi_tasks.get(uav_id, ())
        )
        role_set = set(roles)
        if "Search" in role_set and role_set & {"FOV", "COM"}:
            raise RuntimeError(
                f"UAV {uav_id} has illegal Search and FOV/COM role overlap"
            )
        if self._search_phase_over:
            return None
        if role_set == {"Search"}:
            return "SEARCH"
        if role_set == {"COM"}:
            return "COM_ONLY"
        if role_set == {"Hovering"}:
            return "HOVER"
        if "FOV" in role_set:
            return None
        return None

    def is_search_contributor(self, uav_id):
        """Compatibility alias for all legal nadir-Search contributors."""

        return self.search_coverage_role(uav_id) is not None

    def search_footprint(self, uav_id):
        return search_footprint(self.uav_dict[uav_id].get_position())

    def is_visible(self, uav_id, target, *, footprint=None, coverage_contributor=True):
        if not coverage_contributor or not self.is_search_contributor(uav_id):
            return False
        footprint = footprint if footprint is not None else self.search_footprint(uav_id)
        if target.is_found:
            return False
        overlap_ratio = search_detection_overlap_ratio(
            footprint,
            (target.x, target.y),
            target.radius,
            map_bounds=(0.0, self.env_width, 0.0, self.env_height),
        )
        return bool(
            overlap_ratio >= SEARCH_DETECTION_OVERLAP_THRESHOLD
            or math.isclose(
                overlap_ratio,
                SEARCH_DETECTION_OVERLAP_THRESHOLD,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        )

    def count_found_targets(self) -> int:
        return sum(1 for gt in self.gts if gt.is_found)

    # def is_search_done(self, cov_th: float = 0.8, min_found: int = 4) -> bool:
    #     cov = float(self.visited_bitmap.mean())
    #     return (cov >= cov_th) and (self.count_found_targets() >= min_found)
    def begin_step(self):
        """每個 step 開始時呼叫：初始化 pending flag，建立步前地圖快照。"""
        self._pending_search_done = False
        self._pending_reason = None
        # 公平：所有 UAV 本步的 newly_explored 皆相對同一張快照計算
        self._pre_map = self.visited_bitmap.copy()
        if self.sim_step_count % self.sr_update_interval == 0:
            self.advance_sr_teams()

        self.sim_step_count += 1

    def _convert_search_to_hovering_phase(self, *, defer_assignment=False):
        if self._search_phase_over and self.search_completed:
            return
        self._search_phase_over = True
        self.search_completed = True
        self.search_to_hover_conversions += 1
        self.search_release_time = float(getattr(self, "current_time", 0.0))
        self.search_release_coverage = float(self.visited_bitmap.mean())
        self.task_list = [task for task in self.task_list if task.task_type != "Search"]
        # Coverage release changes only Search fallback roles. Complete service
        # reassignment remains exclusively a new-RoI boundary event.
        for uid, tasks in self.multi_tasks.items():
            for task in tasks:
                if task["task_type"] == "Search":
                    task["task_type"] = "Hovering"
                    task["reserved_search"] = False
                    self.uav_dict[uid].task_type = "Hovering"
        self.search_release_reassignment_pending = False
        if not self.need_reassign:
            self._validate_search_release_assignment()

    def _validate_search_release_assignment(self):
        """Validate the post-99% assignment only after its real boundary commit."""

        if not self._search_phase_over or not self.search_completed:
            raise AssertionError("Search release assignment validated before phase completion")
        if self.need_reassign or self.search_release_reassignment_pending:
            raise AssertionError("Search release reassignment is still pending")
        if any(
            task["task_type"] == "Search"
            for entries in self.multi_tasks.values()
            for task in entries
        ):
            raise AssertionError("Search assignment survived the 99% release event")
        gateway_tasks = self.multi_tasks.get(self.permanent_gs_gateway_uav_id, ())
        if [task["task_type"] for task in gateway_tasks] != ["Hovering"]:
            raise AssertionError(
                "permanent GS gateway must enter Hovering after Search release"
            )
        assigned_service_targets = set()
        for uav_id, entries in self.multi_tasks.items():
            for task in entries:
                task_type = task["task_type"]
                if task_type not in {"FOV", "COM", "Hovering"}:
                    raise AssertionError(
                        f"invalid task after Search release: UAV {uav_id} {task_type}"
                    )
                if task_type in {"FOV", "COM"}:
                    key = (task_type, int(task["target_obj_id"]))
                    if key in assigned_service_targets:
                        raise AssertionError(
                            "duplicate FOV/COM target after Search release"
                        )
                    assigned_service_targets.add(key)

    def assignment_metadata(self):
        return {
            "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
            "strategy": self.assignment_strategy,
            "assignment_flow": ASSIGNMENT_FLOW_BY_STRATEGY[
                self.assignment_strategy
            ],
            "assignment_rounds": int(self.assignment_rounds),
            "random_assignment_algorithm": (
                "seeded_randomized_greedy_typed_feasible_pairs"
            ),
            "random_assignment_uses_utility": False,
            "invocation": int(self.assignment_invocations),
            "channel_movement_interval_index": (
                None
                if self.channel.movement_interval_index is None
                else int(self.channel.movement_interval_index)
            ),
            "reserved_search_uav_ids": list(self.reserved_search_uav_ids),
            "permanent_gs_gateway_uav_id": self.permanent_gs_gateway_uav_id,
            "gs_gateway_contract_version": GS_GATEWAY_CONTRACT_VERSION,
            "gs_gateway_projection_mode": GS_GATEWAY_PROJECTION_MODE,
            "gs_gateway_soft_radius_m": GS_GATEWAY_SOFT_RADIUS_M,
            "gs_gateway_soft_radius_operational": (
                GS_GATEWAY_SOFT_RADIUS_OPERATIONAL
            ),
            "gs_gateway_hard_radius_m": GS_GATEWAY_HARD_RADIUS_M,
            "search_detection_overlap_threshold": (
                SEARCH_DETECTION_OVERLAP_THRESHOLD
            ),
            "permanent_gateway_search_contributor": True,
            "fov_com_pair_max_distance_m": self.fov_com_pair_max_distance_m,
            "fov_com_pair_distance_gate": "disabled",
            "task_compatibility_policy": TASK_COMPATIBILITY_POLICY,
            "fov_assignment_utility_version": FOV_ASSIGNMENT_UTILITY_VERSION,
            "fov_quality_transform": FOV_QUALITY_TRANSFORM,
            "discovered_roi_count": int(self.count_found_targets()),
            "sr_uplink_selection": (
                "s2g_if_inclusive_3d_distance_le_100m_else_assigned_s2u"
            ),
            "sr_direct_state_change_reassigns_tasks": False,
            "task_reassignment_trigger": {
                "contract_version": TASK_REASSIGNMENT_TRIGGER_CONTRACT_VERSION,
                "mode": self.task_reassignment_trigger_mode,
                "interval_seconds": getattr(
                    self, "task_reassignment_interval_seconds", None
                ),
                "default_mode": DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
                "new_roi_discovery_always_triggers": True,
                "performance_check_interval_seconds": self.sr_update_seconds,
                "performance_observation_modes": list(
                    TASK_REASSIGNMENT_TRIGGER_MODES
                ),
                "performance_degradation_trigger_enabled": (
                    self.task_reassignment_trigger_mode
                    == TASK_REASSIGNMENT_TRIGGER_PERFORMANCE
                ),
                "new_roi_only_trigger_enabled": (
                    self.task_reassignment_trigger_mode
                    == TASK_REASSIGNMENT_TRIGGER_NEW_ROI_ONLY
                ),
                "new_roi_periodic_trigger_enabled": (
                    self.task_reassignment_trigger_mode
                    == TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
                ),
                "periodic_schedule_origin_seconds": 0.0,
                "periodic_schedule_semantics": "T,2T,3T_without_new_roi_reset",
                "last_consumed_periodic_schedule_seconds": (
                    getattr(
                        self,
                        "_last_periodic_reassignment_schedule_seconds",
                        None,
                    )
                ),
                "observed_performance_is_separate_from_trigger_reasons": True,
                "performance_window_seconds": (
                    TASK_REASSIGNMENT_PERFORMANCE_WINDOW_SECONDS
                ),
                "performance_windows": "adjacent_non_overlapping_sliding",
                "energy_efficiency_definition": (
                    "complete_timely_plus_late_useful_bits_divided_by_"
                    "uav_movement_energy"
                ),
                "ee_recent_maximum_fraction_of_previous": (
                    TASK_REASSIGNMENT_EE_RETAINED_FRACTION
                ),
                "delay_violation_rate_minimum_absolute_increase": (
                    TASK_REASSIGNMENT_VIOLATION_RATE_INCREASE
                ),
                "delay_window_population": (
                    "qos_eligible_packets_with_deadline_in_(start,end]"
                ),
                "last_full_assignment_time_seconds": (
                    self._last_full_assignment_time_seconds
                ),
                "performance_evaluation_count": int(
                    len(self.performance_reassignment_history)
                ),
            },
            "sustained_com_outage_reassignment": {
                "enabled": self.task_reassignment_trigger_mode
                == TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
                "required_continuous_seconds": 1.0,
                "s2g_direct_threshold_m": 100.0,
                "s2u_connectivity_threshold_m": COMMUNICATION_RANGE_M,
                "outage_observation_interval_seconds": self.dt,
                "outage_observation_points": [
                    "after_each_uav_position_substep",
                    "after_each_sr_position_boundary",
                    "after_assignment_commit",
                ],
                "assignment_trial_interval_seconds": self.sr_update_seconds,
                "assignment_trial_scope": "at_most_once_per_movement_boundary",
                "full_assignment_trial": True,
                "outage_observation_count": int(
                    self._com_outage_observation_count
                ),
                "assignment_trial_count": int(
                    self._com_reassignment_trial_count
                ),
                "last_assignment_trial_evaluation_time_seconds": (
                    self._last_com_reassignment_evaluation_time_seconds
                ),
                "last_outage_observation_time_seconds": (
                    self._last_com_outage_observation_time_seconds
                ),
                "last_outage_observation_source": (
                    self._last_com_outage_observation_source
                ),
            },
            "com_task_persists_during_direct_s2g": True,
            "sr_direct_to_gs": {
                str(sr_id): bool(value)
                for sr_id, value in sorted(self.sr_direct_to_gs.items())
            },
            "sr_direct_state_history": copy.deepcopy(
                self.sr_direct_state_history
            ),
            "assignment_history": copy.deepcopy(self.assignment_history),
            "com_reassignment_history": copy.deepcopy(
                self.com_reassignment_history
            ),
            "service_reassignment_pending": bool(self.need_reassign),
            "search_release_reassignment_pending": bool(
                self.search_release_reassignment_pending
            ),
            "search_phase_over": bool(self._search_phase_over),
            "search_completed": bool(self.search_completed),
            "search_release_assignment_applied": bool(
                self._search_phase_over
                and not self.search_release_reassignment_pending
            ),
            "search_release_time_seconds": self.search_release_time,
            "search_release_coverage": self.search_release_coverage,
            "assignments": {
                str(uav_id): sorted(
                    [dict(task) for task in self.multi_tasks.get(uav_id, [])],
                    key=lambda task: (
                        task["task_type"],
                        -1 if task.get("target_obj_id") is None else task["target_obj_id"],
                    ),
                )
                for uav_id in range(self.num_UAV)
            },
        }

    def convert_search_to_hovering(self, *, defer_assignment=False):
        """Apply the guarded Search-to-Hover phase conversion exactly once."""

        return self._convert_search_to_hovering_phase(
            defer_assignment=defer_assignment
        )
    # =============搜救隊出發===============================
    def SR_team_gogo(self, gt, assignment_time_seconds=None):
        """
        找出距離目標最近的 SR team，並更新其移動目標
        """
        gt_pos = np.array([gt.x, gt.y])
        sr_positions = np.array([
            (sr.x, sr.y)
            for sr in self.SR_teams
            if sr.assigned_gt_id is None
        ])
        available_indices = [
            i
            for i, sr in enumerate(self.SR_teams)
            if sr.assigned_gt_id is None
        ]

        # 找距離 GT 最近的 SR 成員
        if len(sr_positions) > 0:
            dists = np.linalg.norm(sr_positions - gt_pos, axis=1)
            nearest_idx = np.argmin(dists)
            nearest_sr_idx = available_indices[nearest_idx]

            sr = self.SR_teams[nearest_sr_idx]
            sr.assign_mission(
                gt.id,
                (gt.x, gt.y),
                speed=float(
                    getattr(self, "sr_speed_mps", DEFAULT_SR_SPEED_MPS)
                ),
                update_seconds=float(self.sr_update_seconds),
            )
            assignment_time = float(
                getattr(self, "current_time", 0.0)
                if assignment_time_seconds is None
                else assignment_time_seconds
            )
            initial_distance = float(
                np.linalg.norm(np.asarray(sr.get_position()[:2]) - gt_pos)
            )
            target_radius = float(getattr(gt, "radius", 80.0))
            assigned_inside_roi = initial_distance <= target_radius
            assigned_at_center = bool(sr.arrived)
            self.sr_movement_events[int(sr.id)] = {
                "assigned_roi_id": int(gt.id),
                "assignment_time_seconds": assignment_time,
                "assignment_movement_update_index": int(
                    self.sr_movement_update_index
                ),
                "assignment_position_m": [float(sr.x), float(sr.y), float(sr.z)],
                "assignment_distance_to_roi_center_m": initial_distance,
                "assigned_inside_roi": bool(assigned_inside_roi),
                "assigned_at_center": bool(assigned_at_center),
                "entered_roi_time_seconds": (
                    assignment_time if assigned_inside_roi else None
                ),
                "entered_roi_event_source": (
                    "assignment_state" if assigned_inside_roi else None
                ),
                "entered_roi_movement_update_index": (
                    int(self.sr_movement_update_index)
                    if assigned_inside_roi
                    else None
                ),
                "arrived_center_time_seconds": (
                    assignment_time if assigned_at_center else None
                ),
                "arrived_center_event_source": (
                    "assignment_state" if assigned_at_center else None
                ),
                "arrived_center_movement_update_index": (
                    int(self.sr_movement_update_index)
                    if assigned_at_center
                    else None
                ),
            }
            self.SR_paths = list(sr.path)
            gt.assigned = True
            # print(f"[SR Team] 指派 SR {sr.id} 前往 GT {gt.id}")
            # print(self.SR_paths)
            return sr
    def advance_sr_teams(self, observation_time_seconds=None):
        self.sr_movement_update_index += 1
        event_time = float(
            getattr(self, "current_time", 0.0)
            if observation_time_seconds is None
            else observation_time_seconds
        )
        for sr in self.SR_teams:
            sr.step_forward()
            event = self.sr_movement_events.get(int(sr.id))
            if event is not None:
                gt = self.gts[int(event["assigned_roi_id"])]
                distance = float(
                    np.linalg.norm(
                        np.asarray(sr.get_position()[:2])
                        - np.asarray(gt.get_position()[:2])
                    )
                )
                if (
                    event["entered_roi_time_seconds"] is None
                    and distance <= float(gt.radius)
                ):
                    event["entered_roi_time_seconds"] = event_time
                    event["entered_roi_event_source"] = "discrete_movement_update"
                    event["entered_roi_movement_update_index"] = int(
                        self.sr_movement_update_index
                    )
                if event["arrived_center_time_seconds"] is None and bool(sr.arrived):
                    event["arrived_center_time_seconds"] = event_time
                    event["arrived_center_event_source"] = (
                        "discrete_movement_update"
                    )
                    event["arrived_center_movement_update_index"] = int(
                        self.sr_movement_update_index
                    )
            point = [sr.x, sr.y, sr.z]
            if not self.sr_trajectory[sr.id] or self.sr_trajectory[sr.id][-1] != point:
                self.sr_trajectory[sr.id].append(point)

    def update_sr_direct_states(self, observation_time_seconds=None):
        """Record S2G route-mode changes without changing COM assignment."""

        event_time = float(
            self.current_time
            if observation_time_seconds is None
            else observation_time_seconds
        )
        changes = []
        for sr in sorted(self.SR_teams, key=lambda item: item.id):
            sr_id = int(sr.id)
            direct = bool(self.is_s2g_in_range(sr_id))
            previous = self.sr_direct_to_gs.get(sr_id)
            self.sr_direct_to_gs[sr_id] = direct
            if previous is None or previous == direct:
                continue
            changes.append(
                {
                    "time_seconds": event_time,
                    "sr_id": sr_id,
                    "direct_to_gs_before": bool(previous),
                    "direct_to_gs_after": direct,
                    "uav_support_task_changed": False,
                    "assigned_roi_id": sr.assigned_gt_id,
                }
            )
        if changes:
            self.sr_direct_state_history.extend(changes)
        return tuple(changes)

    def sr_route_state(self):
        return {
            "lifecycle_version": SR_ROUTE_LIFECYCLE_VERSION,
            "teams": [
                team.route_state()
                for team in sorted(self.SR_teams, key=lambda item: item.id)
            ],
            "trajectory": {
                str(team_id): [list(map(float, point)) for point in points]
                for team_id, points in sorted(
                    getattr(self, "sr_trajectory", {}).items()
                )
            },
            "checkpoint_scope": "episode_boundary_terminal_snapshot",
            "mid_episode_checkpoint_supported": False,
        }

    def load_sr_route_state(self, state):
        if (state or {}).get("lifecycle_version") != SR_ROUTE_LIFECYCLE_VERSION:
            raise RuntimeError("checkpoint SR route lifecycle is incompatible")
        if (
            state.get("checkpoint_scope")
            != "episode_boundary_terminal_snapshot"
            or bool(state.get("mid_episode_checkpoint_supported"))
        ):
            raise RuntimeError("checkpoint SR route scope is incompatible")
        teams = list(state.get("teams", []))
        if len(teams) != len(self.SR_teams):
            raise RuntimeError("checkpoint SR route team count is incompatible")
        by_id = {int(team.id): team for team in self.SR_teams}
        for team_state in teams:
            team_id = int(team_state.get("sr_id", -1))
            if team_id not in by_id:
                raise RuntimeError("checkpoint SR route team id is incompatible")
            by_id[team_id].load_route_state(team_state)
        trajectory = state.get("trajectory") or {}
        if set(map(int, trajectory)) != set(by_id):
            raise RuntimeError("checkpoint SR trajectory ids are incompatible")
        restored_trajectory = {}
        for team_id, points in trajectory.items():
            restored_points = []
            for point in points:
                values = np.asarray(point, dtype=float)
                if values.shape != (3,) or not np.isfinite(values).all():
                    raise RuntimeError("checkpoint SR trajectory point is invalid")
                restored_points.append(values.tolist())
            restored_trajectory[int(team_id)] = restored_points
        self.sr_trajectory = restored_trajectory
    def get_unexplored_ratio(self, uav_id):
        uav = self.uav_dict[uav_id]
        indices = self.fov_footprint_indices(uav_id)
        if indices is None:
            return 0.0
        bx_min, bx_max, by_min, by_max = indices
        submap = self.visited_bitmap[bx_min:bx_max+1, by_min:by_max+1]
        return float((~submap).mean()) if submap.size else 0.0

    #=====================通訊如何======================== 
    def _channel_geometry(self):
        return (
            np.asarray([uav.get_position() for uav in self.UAVs], dtype=float),
            np.asarray([sr.get_position() for sr in self.SR_teams], dtype=float),
            np.asarray(self.GS_pos, dtype=float),
        )

    def begin_channel_movement_interval(self, interval_index):
        """Sample every potential A2G large-scale state once per second."""

        uav_positions, sr_positions, gs_position = self._channel_geometry()
        return self.channel.begin_movement_interval(
            interval_index,
            uav_positions=uav_positions,
            sr_positions=sr_positions,
            gs_position=gs_position,
        )

    def initialize_channel_episode_boundary(self):
        """Sample interval zero after episode geometry and slot-0 SR movement."""

        if self.channel.movement_interval_index is not None:
            raise RuntimeError("episode channel boundary is already initialized")
        uav_positions, sr_positions, gs_position = self._channel_geometry()
        self.channel.reset_episode(
            uav_positions=uav_positions,
            sr_positions=sr_positions,
            gs_position=gs_position,
            episode_identity=self.active_scenario_id,
        )
        self.update_u2u_channels()
        self.update_u2g_channels()
        self.assign_tasks()
        self.need_reassign = False

    def prepare_initial_movement_interval(self):
        """Apply slot-0 SR movement, then sample/assign interval zero once."""

        if self.channel.movement_interval_index is not None:
            raise RuntimeError("initial movement interval is already prepared")
        self.advance_sr_teams(observation_time_seconds=0.0)
        self.update_sr_direct_states(observation_time_seconds=0.0)
        self.initialize_channel_episode_boundary()

    def advance_channel_boundary(self, next_interval_index):
        """Install the next interval state before assignment and observations."""

        next_interval_index = int(next_interval_index)
        if self.channel.movement_interval_index != next_interval_index - 1:
            raise RuntimeError(
                "channel boundary interval is not the successor of the active interval"
            )
        changed = self.begin_channel_movement_interval(next_interval_index)
        if not changed:
            raise RuntimeError("channel boundary failed to sample exactly once")
        # U2U geometry is already current after the fourth movement substep;
        # U2G expected CSI must be refreshed for the newly sampled A2G state.
        self.update_u2g_channels()
        return True

    def prepare_next_movement_interval(self, next_interval_index):
        """Authoritative non-terminal one-second geometry/channel boundary."""

        packet_engine = getattr(self, "_assignment_packet_engine", None)
        boundary_time = float(next_interval_index) * float(self.sr_update_seconds)
        self._assignment_boundary_time_seconds = boundary_time
        self.advance_sr_teams(
            observation_time_seconds=boundary_time
        )
        self.update_sr_direct_states(
            observation_time_seconds=boundary_time
        )
        self.observe_com_outage_state(
            boundary_time,
            observation_source="sr_position_boundary",
        )
        self.advance_channel_boundary(next_interval_index)
        assignment_performed = False
        performance_observation = self._observe_reassignment_performance(
            boundary_time
        )
        performance_trigger = self._performance_trigger_from_observation(
            performance_observation
        )
        periodic_trigger = self._periodic_reassignment_trigger(boundary_time)
        if self.need_reassign:
            boundary_triggers = [
                trigger
                for trigger in (performance_trigger, periodic_trigger)
                if trigger is not None
            ]
            if not boundary_triggers:
                self.assign_tasks(
                    performance_observation=performance_observation
                )
            else:
                self.assign_tasks(
                    trigger=(
                        boundary_triggers[0]
                        if len(boundary_triggers) == 1
                        else boundary_triggers
                    ),
                    performance_observation=performance_observation,
                )
            self.need_reassign = False
            released_search = self.search_release_reassignment_pending
            self.search_release_reassignment_pending = False
            if released_search:
                self._validate_search_release_assignment()
            assignment_performed = True
        elif performance_trigger is not None:
            self.assign_tasks(
                trigger=performance_trigger,
                performance_observation=performance_observation,
            )
            assignment_performed = True
        elif periodic_trigger is not None:
            self.assign_tasks(
                trigger=periodic_trigger,
                performance_observation=performance_observation,
            )
            assignment_performed = True
        elif os.environ.get("UAV_VERIFY_P7_TRIGGER") == "1":
            # VERIFICATION-ONLY (P7): settle-gated degradation trigger with an acceptance test; the
            # standalone sustained-COM-outage path is replaced by trigger (c) inside it.
            assignment_performed = self._verify_p7_try_reassign(
                boundary_time,
                packet_engine=packet_engine,
                performance_observation=performance_observation,
            )
        else:
            assignment_performed = (
                self._try_sustained_com_reassignment(
                    boundary_time,
                    packet_engine=packet_engine,
                    performance_observation=performance_observation,
                )
                if self.task_reassignment_trigger_mode
                == TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
                else False
            )
        self.__dict__.pop("_assignment_boundary_time_seconds", None)
        return assignment_performed

    def prepare_channel_routing_slot(self, routing_slot_index):
        """Privately generate all potential-link gains in fixed CRN order."""

        changed = self.channel.prepare_routing_slot(routing_slot_index)
        if changed:
            self._invalidate_active_link_capacity_cache()
        return changed

    def channel_state_dict(self):
        return self.channel.state_dict()

    def load_channel_state_dict(self, state):
        self.channel.load_state_dict(state)
        self._invalidate_active_link_capacity_cache()
        self._invalidate_routing_geometry_cache()

    def _get_sr_uav_link_metrics(self, uav_id, sr_id, bandwidth_hz=None):
        """Return conditional mean SNR and deterministic expected S2U capacity."""

        bandwidth_hz = float(
            self.reference_com_bandwidth_hz
            if bandwidth_hz is None
            else bandwidth_hz
        )
        uav_position = self.uav_dict[int(uav_id)].get_position()
        sr_position = self.SR_teams[int(sr_id)].get_position()
        los_state = self.channel.a2g_state("S2U", int(sr_id), int(uav_id))
        path_loss = float(
            a2g_conditional_path_loss_db(
                uav_position, sr_position, los_state
            )
        )
        capacity_mbps = float(
            a2g_expected_capacity_mbps(
                uav_position,
                sr_position,
                bandwidth_hz,
                self.s2u_tx_power_dbm,
                los_state,
            )
        )
        snr = float(
            average_snr_linear(
                path_loss, bandwidth_hz, self.s2u_tx_power_dbm
            )
        )
        return float(snr), capacity_mbps

    def get_snr(self, uav_id, sr_id):
        """Return the SR-UAV link SNR as a linear ratio."""

        snr_us, _ = self._get_sr_uav_link_metrics(uav_id, sr_id)
        return snr_us

    def get_sr_uav_capacity_mbps(self, uav_id, sr_id):
        """Return reference-bandwidth S2U capacity for decision features."""

        _, capacity_mbps = self._get_sr_uav_link_metrics(uav_id, sr_id)
        return capacity_mbps

    get_sr_uav_reference_capacity_mbps = get_sr_uav_capacity_mbps

    def get_sr_uav_normalized_utility(self, uav_id, sr_id):
        """Return prospective COM utility without the hard service cutoff."""

        return normalized_s2u_capacity_utility(
            self.uav_dict[int(uav_id)].get_position(),
            self.SR_teams[int(sr_id)].get_position(),
            self.reference_com_bandwidth_hz,
            los_state=self.channel.a2g_state("S2U", int(sr_id), int(uav_id)),
            transmit_power_dbm=self.s2u_tx_power_dbm,
        )

    @property
    def reference_s2u_max_capacity_mbps(self):
        return reference_s2u_max_capacity_mbps(
            self.reference_com_bandwidth_hz, self.s2u_tx_power_dbm
        )

    # =====================U2U channel model================================
    def update_u2u_channels(self):
        self._invalidate_active_link_capacity_cache()
        self._invalidate_routing_geometry_cache()
        positions = np.asarray([uav.get_position() for uav in self.UAVs], dtype=float)
        count = len(positions)
        path_loss = np.zeros((count, count), dtype=float)
        capacity = np.zeros((count, count), dtype=float)
        for sender in range(count):
            for receiver in range(count):
                if sender == receiver:
                    continue
                path_loss[sender, receiver] = float(
                    u2u_path_loss_db(positions[sender], positions[receiver])
                )
                capacity[sender, receiver] = float(
                    expected_fading_capacity_mbps(
                        path_loss[sender, receiver],
                        self.B_tot,
                        self.uav_tx_power_dbm,
                        fading="rician",
                    )
                )
        self.PL_uu_cache = path_loss
        distances = np.linalg.norm(
            positions[:, None, :] - positions[None, :, :], axis=-1
        )
        self.u2u_range_mask = distances <= COMMUNICATION_RANGE_M
        np.fill_diagonal(self.u2u_range_mask, False)
        feasible = (
            self.u2u_range_mask
            & np.isfinite(capacity)
            & (capacity > 0.0)
        )
        self.k_u_u2u = feasible.sum(axis=1)
        self.k_bar_u2u = float(self.k_u_u2u.mean())
        self.B_eff_u2u = np.full(count, self.B_tot, dtype=float)
        self.u2u_nominal_capacity = capacity
        self.Capacity_matrix = np.where(
            self.u2u_range_mask, capacity, 0.0
        )

    # ==========================U2G channel model============================
    # 無人機與地面站
    def update_u2g_channels(self):
        self._invalidate_active_link_capacity_cache()
        self._invalidate_routing_geometry_cache()
        positions = np.asarray([uav.get_position() for uav in self.UAVs], dtype=float)
        gs_position = np.asarray(self.GS_pos, dtype=float)
        los_state = np.asarray(self.channel.u2g_los_state, dtype=bool)
        self.Conditional_PL_ug = np.asarray(
            a2g_conditional_path_loss_db(positions, gs_position, los_state),
            dtype=float,
        )
        self.PL_ug_cache = self.Conditional_PL_ug.copy()
        self.u2g_nominal_capacity = np.asarray(
            [
                a2g_expected_capacity_mbps(
                    positions[index],
                    gs_position,
                    self.B_tot,
                    self.uav_tx_power_dbm,
                    bool(los_state[index]),
                )
                for index in range(len(positions))
            ],
            dtype=float,
        )
        distances = np.linalg.norm(positions - gs_position[None, :], axis=1)
        self.u2g_range_mask = distances <= COMMUNICATION_RANGE_M
        self.gs_capacity = np.where(
            self.u2g_range_mask, self.u2g_nominal_capacity, 0.0
        )

    @staticmethod
    def distance_3d(first_position, second_position):
        return float(
            np.linalg.norm(
                np.asarray(first_position, dtype=np.float64)
                - np.asarray(second_position, dtype=np.float64)
            )
        )

    def _invalidate_routing_geometry_cache(self, *, reset_statistics=False):
        """Discard reconstructible data for the installed physical geometry."""

        self._routing_geometry_cache = None
        if reset_statistics:
            self._routing_geometry_cache_builds = 0
            self._routing_geometry_cache_hits = 0

    def _physical_routing_geometry(
        self, *, validate_uav_ids=(), validate_sr_ids=(), validate_gs=False
    ):
        """Return exact distance/path-loss arrays for the current physical state."""

        if not self._routing_geometry_cache_enabled:
            return None
        if self._routing_geometry_cache is not None:
            cached = self._routing_geometry_cache
            stale = any(
                tuple(self.uav_dict[int(uav_id)].get_position())
                != cached["uav_position_keys"][int(uav_id)]
                for uav_id in validate_uav_ids
            ) or any(
                tuple(self.SR_teams[int(sr_id)].get_position())
                != cached["sr_position_keys"][int(sr_id)]
                for sr_id in validate_sr_ids
            )
            if validate_gs:
                stale = stale or tuple(self.GS_pos) != cached["gs_position_key"]
            if stale:
                self._invalidate_routing_geometry_cache()
                return self._physical_routing_geometry()
            self._routing_geometry_cache_hits += 1
            return cached
        if not hasattr(self, "uav_dict") or not self.UAVs:
            return None

        uav_position_keys = tuple(
            tuple(self.uav_dict[uav_id].get_position())
            for uav_id in range(self.num_UAV)
        )
        gs_position_key = tuple(self.GS_pos)
        uav_positions = np.asarray(uav_position_keys, dtype=np.float64)
        gs_position = np.asarray(gs_position_key, dtype=np.float64)

        # Deliberately preserve the pre-cache, per-link distance_3d calls.
        # Batched np.linalg.norm kernels can differ by one ULP at the hard
        # communication-range boundary on some CPU/BLAS combinations.  These
        # O(N^2) calculations happen once per physical geometry snapshot;
        # event-time range checks continue to reuse the resulting arrays.
        u2u_distances = np.empty(
            (self.num_UAV, self.num_UAV), dtype=np.float64
        )
        for sender_id in range(self.num_UAV):
            for receiver_id in range(self.num_UAV):
                u2u_distances[sender_id, receiver_id] = self.distance_3d(
                    uav_position_keys[sender_id],
                    uav_position_keys[receiver_id],
                )
        u2g_distances = np.asarray(
            [
                self.distance_3d(uav_position_keys[uav_id], gs_position_key)
                for uav_id in range(self.num_UAV)
            ],
            dtype=np.float64,
        )

        sr_count = len(self.SR_teams)
        sr_position_keys = tuple(
            tuple(self.SR_teams[sr_id].get_position())
            for sr_id in range(sr_count)
        )
        s2u_distances = np.empty((sr_count, self.num_UAV), dtype=np.float64)
        s2u_path_losses = np.empty((sr_count, self.num_UAV), dtype=np.float64)
        for sr_id in range(sr_count):
            sr_position = np.asarray(sr_position_keys[sr_id], dtype=np.float64)
            for uav_id in range(self.num_UAV):
                s2u_distances[sr_id, uav_id] = self.distance_3d(
                    sr_position_keys[sr_id], uav_position_keys[uav_id]
                )
                los_state = self.channel.a2g_state("S2U", sr_id, uav_id)
                s2u_path_losses[sr_id, uav_id] = float(
                    a2g_conditional_path_loss_db(
                        uav_positions[uav_id], sr_position, los_state
                    )
                )

        for values in (
            uav_positions,
            u2u_distances,
            u2g_distances,
            s2u_distances,
            s2u_path_losses,
        ):
            values.setflags(write=False)
        self._routing_geometry_cache = {
            "uav_positions": uav_positions,
            "uav_position_keys": uav_position_keys,
            "sr_position_keys": sr_position_keys,
            "gs_position_key": gs_position_key,
            "u2u_distances": u2u_distances,
            "u2g_distances": u2g_distances,
            "s2u_distances": s2u_distances,
            "s2u_path_losses": s2u_path_losses,
        }
        self._routing_geometry_cache_builds += 1
        return self._routing_geometry_cache

    def trajectory_assignment_state(self):
        """Return compact assignment state for one trajectory timestamp."""

        pairs = self._assigned_service_pairs()
        return {
            "assignment_contract_version": ASSIGNMENT_CONTRACT_VERSION,
            "strategy": self.assignment_strategy,
            "invocation": int(self.assignment_invocations),
            "task_reassignment_trigger_mode": self.task_reassignment_trigger_mode,
            "last_full_assignment_time_seconds": (
                self._last_full_assignment_time_seconds
            ),
            "latest_assignment_event_index": (
                len(self.assignment_history) - 1 if self.assignment_history else None
            ),
            "latest_performance_observation_index": (
                len(self.performance_reassignment_history) - 1
                if self.performance_reassignment_history
                else None
            ),
            "latest_performance_interval_index": (
                len(getattr(self, "performance_interval_history", ())) - 1
                if getattr(self, "performance_interval_history", ())
                else None
            ),
            "latest_com_reassignment_evaluation_index": (
                len(self.com_reassignment_history) - 1
                if self.com_reassignment_history
                else None
            ),
            "discovered_roi_count": int(self.count_found_targets()),
            "service_pairs": {
                task_type: {
                    str(target_id): int(uav_id)
                    for target_id, uav_id in sorted(task_pairs.items())
                }
                for task_type, task_pairs in pairs.items()
            },
            "service_reassignment_pending": bool(self.need_reassign),
            "search_release_reassignment_pending": bool(
                self.search_release_reassignment_pending
            ),
        }

    def routing_geometry_cache_statistics(self):
        return {
            "enabled": bool(self._routing_geometry_cache_enabled),
            "builds": int(self._routing_geometry_cache_builds),
            "hits": int(self._routing_geometry_cache_hits),
            "populated": self._routing_geometry_cache is not None,
        }

    def is_u2u_in_range(self, sender_id, receiver_id):
        sender_id, receiver_id = int(sender_id), int(receiver_id)
        if sender_id == receiver_id:
            return False
        if not hasattr(self, "uav_dict"):
            return bool(self.u2u_range_mask[sender_id, receiver_id])
        geometry = self._physical_routing_geometry(
            validate_uav_ids=(sender_id, receiver_id)
        )
        if geometry is not None:
            return bool(
                geometry["u2u_distances"][sender_id, receiver_id]
                <= COMMUNICATION_RANGE_M
            )
        return self.distance_3d(
            self.uav_dict[sender_id].get_position(),
            self.uav_dict[receiver_id].get_position(),
        ) <= COMMUNICATION_RANGE_M

    def is_u2g_position_in_range(self, position):
        """Canonical U2G eligibility for both physical and virtual UAV positions."""
        return self.distance_3d(position, self.GS_pos) <= COMMUNICATION_RANGE_M

    def is_u2g_in_range(self, sender_id):
        if not hasattr(self, "uav_dict"):
            return bool(self.u2g_range_mask[int(sender_id)])
        geometry = self._physical_routing_geometry(
            validate_uav_ids=(int(sender_id),), validate_gs=True
        )
        if geometry is not None:
            return bool(
                geometry["u2g_distances"][int(sender_id)]
                <= COMMUNICATION_RANGE_M
            )
        return self.is_u2g_position_in_range(self.uav_dict[int(sender_id)].get_position())

    def is_s2u_in_range(self, sr_id, uav_id):
        if not hasattr(self, "uav_dict") or not self.SR_teams:
            return False
        geometry = self._physical_routing_geometry(
            validate_uav_ids=(int(uav_id),), validate_sr_ids=(int(sr_id),)
        )
        if geometry is not None:
            return bool(
                geometry["s2u_distances"][int(sr_id), int(uav_id)]
                <= COMMUNICATION_RANGE_M
            )
        return self.distance_3d(
            self.SR_teams[int(sr_id)].get_position(),
            self.uav_dict[int(uav_id)].get_position(),
        ) <= COMMUNICATION_RANGE_M

    def is_s2g_in_range(self, sr_id):
        if not self.SR_teams:
            return False
        return is_within_s2g_range(
            self.SR_teams[int(sr_id)].get_position(), self.GS_pos
        )

    def is_routing_link_in_range(self, sender_id, receiver_id):
        receiver_id = int(receiver_id)
        if receiver_id == self.GS_ID:
            return self.is_u2g_in_range(sender_id)
        return self.is_u2u_in_range(sender_id, receiver_id)

    def _invalidate_active_link_capacity_cache(self, *, reset_statistics=False):
        self._active_link_capacity_cache.clear()
        self._active_link_capacity_cache_scope = None
        if reset_statistics:
            self._active_link_capacity_cache_hits = 0
            self._active_link_capacity_cache_misses = 0

    def _synchronize_active_link_capacity_cache_scope(self):
        scope = (
            self.channel.episode_identity,
            self.channel.movement_interval_index,
            self.channel.routing_slot_index,
            id(self.channel._gain_matrix),
            id(self.channel._s2g_gain_matrix),
        )
        if scope != self._active_link_capacity_cache_scope:
            self._active_link_capacity_cache.clear()
            self._active_link_capacity_cache_scope = scope

    def _active_link_capacity_profile(
        self,
        link_type,
        sender_id,
        receiver_id,
        path_loss_db,
        bandwidth_hz,
        transmit_power_dbm,
        power_gains,
    ):
        """Return one isolated profile from the current routing-slot cache."""

        self._synchronize_active_link_capacity_cache_scope()
        key = (
            str(link_type),
            int(sender_id),
            int(receiver_id),
            float(path_loss_db),
            float(bandwidth_hz),
            float(transmit_power_dbm),
        )
        cached = (
            self._active_link_capacity_cache.get(key)
            if self._active_link_capacity_cache_enabled
            else None
        )
        if cached is not None:
            self._active_link_capacity_cache_hits += 1
            profile, capacity, service_bits = cached
            return profile.copy(), capacity, service_bits

        profile = np.asarray(
            block_capacity_profile_mbps(
                path_loss_db,
                bandwidth_hz,
                transmit_power_dbm,
                power_gains,
            ),
            dtype=float,
        )
        capacity = float(effective_capacity_mbps(profile))
        service_bits = float(slot_service_bits(profile))
        self._active_link_capacity_cache_misses += 1
        if self._active_link_capacity_cache_enabled:
            stored_profile = profile.copy()
            stored_profile.setflags(write=False)
            self._active_link_capacity_cache[key] = (
                stored_profile,
                capacity,
                service_bits,
            )
        return profile, capacity, service_bits

    def active_link_capacity_cache_statistics(self):
        return {
            "enabled": bool(self._active_link_capacity_cache_enabled),
            "hits": int(self._active_link_capacity_cache_hits),
            "misses": int(self._active_link_capacity_cache_misses),
            "entries": len(self._active_link_capacity_cache),
        }

    def allocate_active_link_capacities(
        self, proposed_links, s2u_links=None, s2g_links=None
    ):
        """Equal-FDMA using slot-local profiles for exact repeated inputs."""

        if self.channel._gain_matrix is None:
            if self.channel.u2g_los_state is None:
                raise RuntimeError(
                    "channel state must be initialized before bandwidth allocation"
                )
            self.prepare_channel_routing_slot(
                0 if self.channel.routing_slot_index is None else self.channel.routing_slot_index
            )
        active_links = [
            (int(sender), int(receiver))
            for sender, receiver in sorted(proposed_links.items())
            if int(receiver) != int(sender)
            and self.is_routing_link_in_range(sender, receiver)
        ]
        s2u_links = {
            int(sr_id): int(uav_id)
            for sr_id, uav_id in dict(s2u_links or {}).items()
            if self.is_s2u_in_range(sr_id, uav_id)
        }
        s2g_links = {
            int(sr_id): int(self.GS_ID)
            for sr_id in dict(s2g_links or {})
            if self.is_s2g_in_range(sr_id)
        }
        overlap = set(s2u_links).intersection(s2g_links)
        if overlap:
            raise AssertionError(
                f"one SR cannot use S2G and S2U simultaneously: {sorted(overlap)}"
            )
        # Range predicates above validate every endpoint that can enter this
        # allocation, including direct position mutations used by tests/tools.
        geometry = self._physical_routing_geometry()
        total_links = len(active_links) + len(s2u_links) + len(s2g_links)
        shared_bandwidth = self.B_tot / total_links if total_links else 0.0

        capacities = {}
        capacity_profiles = {}
        bandwidths = {}
        diagnostics = []
        for sender, receiver in active_links:
            link_type = "U2G" if receiver == self.GS_ID else "U2U"
            path_loss = (
                float(self.PL_ug_cache[sender])
                if link_type == "U2G"
                else float(self.PL_uu_cache[sender, receiver])
            )
            bandwidths[(sender, receiver)] = float(shared_bandwidth)
            gains = self.channel.gain_profile(link_type, sender, receiver)
            profile, capacity, service_bits = self._active_link_capacity_profile(
                link_type,
                sender,
                receiver,
                path_loss,
                shared_bandwidth,
                self.uav_tx_power_dbm,
                gains,
            )
            capacity_profiles[(sender, receiver)] = profile
            capacities[(sender, receiver)] = capacity
            diagnostics.append(
                {
                    "link_type": link_type,
                    "sender_id": sender,
                    "receiver_id": receiver,
                    "bandwidth_hz": float(shared_bandwidth),
                    "capacity_mbps": capacities[(sender, receiver)],
                    "fading_blocks": FADING_BLOCKS_PER_ROUTING_SLOT,
                    "slot_service_bits": service_bits,
                    "gain_profile_reused": True,
                    "range_eligible": True,
                    "distance_3d_m": (
                        (
                            float(geometry["u2g_distances"][sender])
                            if link_type == "U2G"
                            else float(
                                geometry["u2u_distances"][sender, receiver]
                            )
                        )
                        if geometry is not None
                        else self.distance_3d(
                            self.uav_dict[sender].get_position(),
                            self.GS_pos
                            if link_type == "U2G"
                            else self.uav_dict[receiver].get_position(),
                        )
                        if hasattr(self, "uav_dict")
                        else None
                    ),
                }
            )
        s2u_capacities = {}
        s2u_capacity_profiles = {}
        for sr_id, uav_id in sorted(s2u_links.items()):
            uav_position = self.uav_dict[int(uav_id)].get_position()
            sr_position = self.SR_teams[int(sr_id)].get_position()
            los_state = self.channel.a2g_state("S2U", sr_id, uav_id)
            path_loss = (
                float(geometry["s2u_path_losses"][sr_id, uav_id])
                if geometry is not None
                else float(
                    a2g_conditional_path_loss_db(
                        uav_position, sr_position, los_state
                    )
                )
            )
            gains = self.channel.gain_profile("S2U", sr_id, uav_id)
            profile, capacity, service_bits = self._active_link_capacity_profile(
                "S2U",
                sr_id,
                uav_id,
                path_loss,
                shared_bandwidth,
                self.s2u_tx_power_dbm,
                gains,
            )
            key = ("S2U", sr_id, uav_id)
            bandwidths[key] = float(shared_bandwidth)
            s2u_capacities[(sr_id, uav_id)] = float(capacity)
            s2u_capacity_profiles[(sr_id, uav_id)] = profile
            diagnostics.append(
                {
                    "link_type": "S2U",
                    "sender_id": sr_id,
                    "receiver_id": uav_id,
                    "bandwidth_hz": float(shared_bandwidth),
                    "capacity_mbps": float(capacity),
                    "fading_blocks": FADING_BLOCKS_PER_ROUTING_SLOT,
                    "slot_service_bits": service_bits,
                    "gain_profile_reused": True,
                    "range_eligible": True,
                    "distance_3d_m": (
                        float(geometry["s2u_distances"][sr_id, uav_id])
                        if geometry is not None
                        else self.distance_3d(sr_position, uav_position)
                    ),
                }
            )

        s2g_capacities = {}
        s2g_capacity_profiles = {}
        for sr_id in sorted(s2g_links):
            sr_position = self.SR_teams[int(sr_id)].get_position()
            path_loss = float(
                s2g_ground_path_loss_db(sr_position, self.GS_pos)
            )
            gains = self.channel.gain_profile("S2G", sr_id, self.GS_ID)
            profile, capacity, service_bits = self._active_link_capacity_profile(
                "S2G",
                sr_id,
                self.GS_ID,
                path_loss,
                shared_bandwidth,
                self.s2u_tx_power_dbm,
                gains,
            )
            key = ("S2G", int(sr_id), int(self.GS_ID))
            bandwidths[key] = float(shared_bandwidth)
            s2g_capacities[(int(sr_id), int(self.GS_ID))] = capacity
            s2g_capacity_profiles[(int(sr_id), int(self.GS_ID))] = profile
            diagnostics.append(
                {
                    "link_type": "S2G",
                    "sender_id": int(sr_id),
                    "receiver_id": int(self.GS_ID),
                    "bandwidth_hz": float(shared_bandwidth),
                    "capacity_mbps": capacity,
                    "fading_blocks": FADING_BLOCKS_PER_ROUTING_SLOT,
                    "slot_service_bits": service_bits,
                    "gain_profile_reused": True,
                    "fading": "rayleigh_power_gain_exp_mean_1",
                    "range_eligible": True,
                    "distance_3d_m": self.distance_3d(
                        sr_position, self.GS_pos
                    ),
                }
            )
        if sum(bandwidths.values()) > self.B_tot + 1e-6:
            raise AssertionError("active link bandwidth exceeds the shared pool")

        self.active_link_capacities = capacities
        self.active_link_capacity_profiles_mbps = capacity_profiles
        self.active_link_bandwidths = bandwidths
        self.active_s2u_capacities = s2u_capacities
        self.active_s2u_capacity_profiles_mbps = s2u_capacity_profiles
        self.active_s2g_capacities = s2g_capacities
        self.active_s2g_capacity_profiles_mbps = s2g_capacity_profiles
        self.active_link_diagnostics = diagnostics
        return capacities, bandwidths

    def routing_capacity_reference_mbps(self, sender_id, receiver_id):
        """Return the training-time observation normalization reference."""

        del sender_id
        if int(receiver_id) == self.GS_ID:
            return reference_u2g_max_capacity_mbps(
                TOTAL_COMMUNICATION_BANDWIDTH_HZ,
                U2U_U2G_TX_POWER_DBM,
            )
        return reference_u2u_max_capacity_mbps(
            TOTAL_COMMUNICATION_BANDWIDTH_HZ,
            U2U_U2G_TX_POWER_DBM,
        )

    #===========回傳不可選擇的節點======================== 
    def get_routing_action_mask(self, from_uav_id):

        num_uav = self.num_UAV
        num_actions = num_uav + 1
        mask = np.zeros(num_actions, dtype=np.float32)
        # The sender's own index is the explicit Wait action.
        mask[from_uav_id] = 1.0

        # UAV → UAV link
        if self.Capacity_matrix is not None:
            for to_id in range(num_uav):
                if to_id == from_uav_id:
                    continue
                cap = float(self.Capacity_matrix[from_uav_id, to_id])
                if (
                    bool(self.u2u_range_mask[from_uav_id, to_id])
                    and np.isfinite(cap)
                    and cap > 0.0
                ):
                    mask[to_id] = 1.0

        # UAV → GS
        if self.gs_capacity is not None:
            cap_gs = float(self.gs_capacity[from_uav_id])
            if (
                bool(self.u2g_range_mask[from_uav_id])
                and np.isfinite(cap_gs)
                and cap_gs > 0.0
            ):
                mask[num_uav] = 1.0

        return mask


    # =================辨認封包來源的無人機編號=========================
    def update_source_uavs(self):
        self.source_uavs = set()
        for uav in self.UAVs:
            uav_id = uav.id
            task_list = self.multi_tasks.get(uav_id, [])
            for task in task_list:
                # FOV data originates at the UAV. COM data originates at its SR
                # and enters a UAV queue only after a complete S2U upload.
                if task["task_type"] == "FOV":
                    self.source_uavs.add(uav_id)
                    break  # 一旦有一個符合就可以加入，跳出這台 UAV 的任務迴圈
        # print(f"[DEBUG] Source UAVs: {sorted(self.source_uavs)}")
    
    def fov_to_indices_and_patch(self, x, y, fov_w, fov_h,
                             env_width, env_height,
                             bit_resolution, visited_bitmap):
        # 連續座標 → 區域邊界
        x_min = max(0.0, x - fov_w / 2)
        x_max = min(env_width,  x + fov_w / 2)
        y_min = max(0.0, y - fov_h / 2)
        y_max = min(env_height, y + fov_h / 2)

        br = float(bit_resolution)
        # floor 切格（右上角 -1e-6 與你的寫法一致）
        bx_min = int(x_min // br)
        bx_max = int((x_max - 1e-6) // br)
        by_min = int(y_min // br)
        by_max = int((y_max - 1e-6) // br)

        # 夾在合法格點範圍
        BX, BY = visited_bitmap.shape
        bx_min = max(0, min(bx_min, BX - 1))
        bx_max = max(bx_min, min(bx_max, BX - 1))
        by_min = max(0, min(by_min, BY - 1))
        by_max = max(by_min, min(by_max, BY - 1))

        # 取 patch（np view，不複製）
        if bx_max >= bx_min and by_max >= by_min:
            patch = visited_bitmap[bx_min:bx_max+1, by_min:by_max+1]
            fov_cells = (bx_max - bx_min + 1) * (by_max - by_min + 1)
        else:
            patch = visited_bitmap[0:0, 0:0]  # 空 view
            fov_cells = 0

        return bx_min, bx_max, by_min, by_max, patch, fov_cells   
    
    def fixed_boundary_points(self, w, h):
        return [
            (0, h / 2),      # West
            (w, h / 2),      # East
            (w / 2, 0),      # South
            (w / 2, h),      # North
        ]

    # ================隨機GT版本=============================
    def reset_environment(self, scenario_entry=None):
        self.__dict__.pop("_assignment_boundary_time_seconds", None)
        self.__dict__.pop("_assignment_packet_engine", None)
        self._invalidate_active_link_capacity_cache(reset_statistics=True)
        self._invalidate_routing_geometry_cache(reset_statistics=True)
        if scenario_entry is not None:
            from scenario_manifest import validate_scenario_entry

            validate_scenario_entry(scenario_entry)
            entry_width = int(scenario_entry.get("environment_width_m", 1000))
            entry_height = int(scenario_entry.get("environment_height_m", 1000))
            if (entry_width, entry_height) != (self.env_width, self.env_height):
                raise ValueError(
                    "scenario manifest environment size disagrees with Simulator: "
                    f"manifest={entry_width}x{entry_height}, "
                    f"simulator={self.env_width}x{self.env_height}"
                )
            self.num_GT = int(scenario_entry["num_GT"])
            self.active_scenario_id = str(scenario_entry["scenario_id"])
            self.active_scenario_seed = int(scenario_entry["scenario_seed"])
            self.traffic_primitives = dict(scenario_entry["traffic_primitives"])
        else:
            self.active_scenario_id = None
            self.active_scenario_seed = None
            self.traffic_primitives = {
                "load_factor": 1.0,
                "base_fov_packets_per_second": 5.0,
                "base_com_packets_per_second": 50.0,
                "generation_model": "mission-assigned-fixed-interval-s2g-event-time-v4",
            }
        if not ROI_COUNT_MIN <= int(self.num_GT) <= ROI_COUNT_MAX:
            raise ValueError(
                f"environment num_GT must be in [{ROI_COUNT_MIN}, {ROI_COUNT_MAX}]"
            )
        self.load_factor = float(self.traffic_primitives["load_factor"])
        self.need_reassign = True
        self.assignment_invocations = 0
        self.search_to_hover_conversions = 0
        self.assignment_history = []
        self.pending_assignment_events = []
        self._performance_reassignment_samples = []
        self.performance_reassignment_history = []
        self.performance_interval_history = []
        if os.environ.get("UAV_VERIFY_P7_TRIGGER") == "1":
            self._verify_p7_reset()
        self._last_full_assignment_time_seconds = None
        self._last_periodic_reassignment_schedule_seconds = None
        self.last_assignment = None
        self.search_release_time = None
        self.search_release_coverage = None
        self.search_release_reassignment_pending = False
        self.UAVs.clear()
        self.current_time = 0
        self.uav_tasks = {}
        self.multi_tasks = {}
        self._search_phase_over: bool = False   # 是否已經完成搜尋相位（環境內部 guard）
        self._pending_search_done: bool = False # 本 step 是否有人達標（步末集中處理）
        self._pending_reason = None  
        bitmap_shape = (
            self.env_width // self.bit_resolution,
            self.env_height // self.bit_resolution,
        )
        self.map_width, self.map_height = bitmap_shape
        self.visited_bitmap = np.zeros(bitmap_shape, dtype=bool)
        self.search_path_manager = SearchPathManager(self)
        self.task_list = []
        # self.UAVs = []
        self.explorer_id_map = np.full(bitmap_shape, -1, dtype=int)
        self.search_completed = False
        # self.last_energy = np.full(self.energy_model.N_u, self.energy_model.E_max)
        self.source_uavs = set()  #  清除封包來源
        self.forwarding_rate = {uav_id: 0 for uav_id in range(self.num_UAV)}  # if needed
        self.source_buffer = defaultdict(float)  #  封包累積用 buffer 重置
        self.active_link_capacities = {}
        self.active_link_bandwidths = {}
        self.active_s2u_capacities = {}
        self.active_s2g_capacities = {}
        self.active_link_capacity_profiles_mbps = {}
        self.active_s2u_capacity_profiles_mbps = {}
        self.active_s2g_capacity_profiles_mbps = {}
        self.active_link_diagnostics = []
        self.num_SR_team=self.num_GT
        # ==================初始化無人機位置=============================
        self.UAVs = []           # UAV list（順序）
        self.uav_dict = {}       # id → UAV 的查表 dict
        self.uav_tasks = {}      # 任務查表（維持原本）
        if scenario_entry is None:
            uav_initial_data = [
                {
                    "uav_id": index,
                    "position": [x_u, y_u, self.environment_rng.uniform(80, 120)],
                    "energy_j": self.E_max,
                }
                for index, (x_u, y_u) in enumerate(
                    CANONICAL_UAV_INITIAL_XY_M
                )
            ]
        else:
            uav_initial_data = sorted(
                scenario_entry["uavs"], key=lambda item: int(item["uav_id"])
            )
        from scenario_manifest import (
            validate_initial_communication_topology,
            validate_permanent_gateway_initial_position,
        )

        validate_initial_communication_topology(
            uav_initial_data,
            scenario_id=(
                self.active_scenario_id
                if self.active_scenario_id is not None
                else "simulator-fallback"
            ),
            gs_position=self.GS_pos,
            environment_size_m=(
                scenario_entry.get("environment_size_m")
                if scenario_entry is not None
                else None
            ),
        )
        validate_permanent_gateway_initial_position(
            uav_initial_data,
            scenario_id=(
                self.active_scenario_id
                if self.active_scenario_id is not None
                else "simulator-fallback"
            ),
            gs_position=self.GS_pos,
            environment_size_m=(
                scenario_entry.get("environment_size_m")
                if scenario_entry is not None
                else None
            ),
        )
        for initial in uav_initial_data:
            i = int(initial["uav_id"])
            x_u, y_u, z_u = map(float, initial["position"])
            uav = UAV(id=i, x=x_u, y=y_u, z=z_u)
            uav.energy = float(initial["energy_j"])
            self.UAVs.append(uav)
            uav.last_energy = uav.energy
            uav.update_battery(uav.energy, self.E_max)
            self.uav_dict[uav.id] = uav
        self.uav_paths = {i: [] for i in range(self.num_UAV)}
        for uav in self.UAVs:
            self.uav_paths[uav.id].append([uav.x_u, uav.y_u, uav.z_u])
        # ============= 初始化 Ground Target =============
        # ============= 初始化 Ground Target（不重疊） =============
        self.gts = []
        radius = 80
        W = getattr(self, "env_width", 1000)
        H = getattr(self, "env_height", 1000)

        d_min = int(2 * radius)   # 最小中心距離；2*radius 最嚴格，1.6~1.8*radius較易收斂
        max_tries_per_point = 200   # 單點嘗試上限
        relax_ratio = 0.9           # 若太擠，逐步放寬 d_min（避免死循環）

        if scenario_entry is None:
            pts, tries = [], 0
            gs_x, gs_y = 0.0, 0.0
            while len(pts) < self.num_GT:
                if tries > max_tries_per_point:
                    d_min = max(int(d_min * relax_ratio), radius)
                    tries = 0
                x = self.environment_rng.uniform(radius, W - radius)
                y = self.environment_rng.uniform(radius, H - radius)
                if (x - gs_x) ** 2 + (y - gs_y) ** 2 < 200**2:
                    tries += 1
                    continue
                if any(
                    ((x - px) ** 2 + (y - py) ** 2) ** 0.5 < d_min
                    for px, py in pts
                ):
                    tries += 1
                    continue
                pts.append((x, y))
                tries = 0
            gt_initial_data = [
                {
                    "gt_id": index,
                    "position": [x, y, 0.0],
                    "radius_m": radius,
                }
                for index, (x, y) in enumerate(pts)
            ]
        else:
            gt_initial_data = sorted(
                scenario_entry["ground_targets"],
                key=lambda item: int(item["gt_id"]),
            )

        self.gts = []
        for initial in gt_initial_data:
            i = int(initial["gt_id"])
            x, y, z = map(float, initial["position"])
            gt = GroundTarget(
                id=i,
                x=x,
                y=y,
                z=z,
                radius=float(initial["radius_m"]),
            )
            gt.is_found = False
            gt.found_by = None
            self.gts.append(gt)
        # print(f"Generated {len(self.gts)}")
        # =============== SR team 初始位置 =====================
        self.SR_teams = []
        if scenario_entry is None:
            sr_initial_data = [
                {
                    "sr_id": index,
                    "position": [
                        float(self.GS_pos[0]) + SR_INITIAL_RADIUS_M * math.cos(
                            (index + 1) * math.pi / (2.0 * (self.num_GT + 1))
                        ),
                        float(self.GS_pos[1]) + SR_INITIAL_RADIUS_M * math.sin(
                            (index + 1) * math.pi / (2.0 * (self.num_GT + 1))
                        ),
                        0.0,
                    ],
                    "movement_primitive": {
                        "speed_mps": DEFAULT_SR_SPEED_MPS
                    },
                }
                for index in range(self.num_GT)
            ]
        else:
            sr_initial_data = sorted(
                scenario_entry["sr_teams"],
                key=lambda item: int(item["sr_id"]),
            )
        base_speeds = tuple(
            validate_sr_speed_mps(item["movement_primitive"]["speed_mps"])
            for item in sr_initial_data
        )
        if len(set(base_speeds)) != 1:
            raise ValueError("all SR teams in one scenario must share one base speed")
        self.sr_base_speed_mps = float(base_speeds[0])
        self.sr_speed_mps = float(
            self.sr_base_speed_mps
            if self.sr_speed_mps_override is None
            else self.sr_speed_mps_override
        )
        for initial in sr_initial_data:
            i = int(initial["sr_id"])
            x, y, z = map(float, initial["position"])
            sr = SRTeam(id=i)
            sr.x, sr.y, sr.z = x, y, z
            sr.reset_lifecycle()
            self.SR_teams.append(sr)
        self.sr_trajectory = {i: [] for i in range(self.num_SR_team)}
        self.sr_movement_events = {}
        self.sr_direct_state_history = []
        self._com_outage_since_by_pair = {}
        self._com_outage_observation_count = 0
        self._com_reassignment_trial_count = 0
        self._last_com_reassignment_evaluation_time_seconds = None
        self._last_com_outage_observation_time_seconds = None
        self._last_com_outage_observation_source = None
        self.com_reassignment_history = []
        self.sr_direct_to_gs = {
            int(sr.id): bool(self.is_s2g_in_range(sr.id))
            for sr in self.SR_teams
        }
        self.sr_movement_update_index = 0
        for sr in self.SR_teams:
            self.sr_trajectory[sr.id].append([sr.x, sr.y, sr.z])  # 初始位置
        for uav in self.UAVs:
            uav.task_type = None
            uav.assigned_target_id = None

        # Clear prior-episode profiles without consuming channel RNG. Formal
        # training completes slot-0 SR movement before sampling interval zero.
        self.channel.clear_episode(
            num_sr=len(self.SR_teams), episode_identity=self.active_scenario_id
        )

        # Search is orchestration fallback, not a solver candidate or utility.
        self.task_list = []
        if not self.defer_initial_channel_boundary:
            self.initialize_channel_episode_boundary()

    def generate_scenario_entry(self, split, manifest_seed, episode_index):
        """Generate exogenous episode data without consuming global RNG state."""

        from scenario_manifest import generate_scenario_entry

        if self.env_width != self.env_height:
            raise ValueError("environment-size scenarios require a square map")
        environment_size_m = (
            None
            if (
                self.env_width == int(ENVIRONMENT_WIDTH_M)
                and self.env_height == int(ENVIRONMENT_HEIGHT_M)
            )
            else self.env_width
        )
        return generate_scenario_entry(
            split,
            manifest_seed,
            episode_index,
            environment_size_m=environment_size_m,
        )

    def apply_scenario_entry(self, scenario_entry):
        """Reset the corrected environment from one manifest episode entry."""

        if self.num_UAV != NUM_UAV:
            raise RuntimeError(
                f"scenario manifest requires the corrected {NUM_UAV}-UAV environment"
            )
        self.reset_environment(scenario_entry=scenario_entry)
        self.validate_applied_scenario(scenario_entry)

    def validate_applied_scenario(self, scenario_entry):
        """Fail fast if applied exogenous state differs from the manifest."""

        from scenario_manifest import validate_scenario_entry

        validate_scenario_entry(scenario_entry)
        if self.active_scenario_id != str(scenario_entry["scenario_id"]):
            raise RuntimeError("applied scenario identity mismatch")
        if self.num_GT != int(scenario_entry["num_GT"]):
            raise RuntimeError("applied scenario num_GT mismatch")
        actual_uavs = [
            [uav.x_u, uav.y_u, uav.z_u, uav.energy]
            for uav in sorted(self.UAVs, key=lambda item: item.id)
        ]
        expected_uavs = [
            [*map(float, item["position"]), float(item["energy_j"])]
            for item in sorted(
                scenario_entry["uavs"], key=lambda item: int(item["uav_id"])
            )
        ]
        actual_gts = [
            [gt.x, gt.y, gt.z, gt.radius]
            for gt in sorted(self.gts, key=lambda item: item.id)
        ]
        expected_gts = [
            [*map(float, item["position"]), float(item["radius_m"])]
            for item in sorted(
                scenario_entry["ground_targets"],
                key=lambda item: int(item["gt_id"]),
            )
        ]
        actual_sr = [
            [sr.x, sr.y, sr.z]
            for sr in sorted(self.SR_teams, key=lambda item: item.id)
        ]
        expected_sr = [
            list(map(float, item["position"]))
            for item in sorted(
                scenario_entry["sr_teams"],
                key=lambda item: int(item["sr_id"]),
            )
        ]
        if not np.allclose(actual_uavs, expected_uavs):
            raise RuntimeError("applied UAV initial state mismatch")
        if not np.allclose(actual_gts, expected_gts):
            raise RuntimeError("applied GT/RoI initial state mismatch")
        if not np.allclose(actual_sr, expected_sr):
            raise RuntimeError("applied SR initial state mismatch")
        if not np.isclose(
            self.load_factor,
            float(scenario_entry["traffic_primitives"]["load_factor"]),
        ):
            raise RuntimeError("applied traffic primitive mismatch")
        return True
    
    

        
        
        
        
        
        
    
        
