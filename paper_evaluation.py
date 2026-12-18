"""Semantic paper evaluation suites over the shared production simulator."""

from __future__ import annotations

import csv
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
from routing_modes import (
    DEFAULT_ROUTING_MODE, RANGE_PROGRESS_ROUTING_MODE, normalize_routing_mode,
    saved_routing_mode,
)
from movement_ablation import MOVEMENT_START_FIELDS, movement_training_contract_metadata
from movement_control import normalize_movement_control_config

from Channel_model import (
    S2U_TX_POWER_DBM,
    U2U_U2G_TX_POWER_DBM,
    validate_bandwidth_hz,
    validate_transmit_power_dbm,
)
from evaluation_metrics import write_evaluation_outputs
from delay_diagnostics import (
    DELAY_DIAGNOSTIC_SCHEMA_VERSION,
    DelayDiagnosticRunWriter,
)
from evaluation_selection import (
    DEFAULT_ENVIRONMENT_SIZES_M,
    DEFAULT_FIXED_ROI_COUNTS,
    TRAINING_CHECKPOINT_EVALUATION_FIELDS,
    resolve_episode_horizons_s,
    resolve_environment_sizes_m,
    resolve_checkpoint_episodes,
    resolve_roi_counts,
    resolve_training_run_checkpoint,
    validate_fixed_roi_manifest,
)
from experiment_config import (
    DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    DEFAULT_TRAINING_SEED,
    ENVIRONMENT_HEIGHT_M,
    ENVIRONMENT_WIDTH_M,
    FORMAL_CHECKPOINT_EPISODE,
    FORMAL_EXPERIMENT_DEFAULTS,
    METHOD_REGISTRY,
    MethodSpec,
    NUM_UAV,
    ROI_COUNT_MAX,
    TOTAL_COMMUNICATION_BANDWIDTH_HZ,
    PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS,
    PRODUCTION_EPISODE_HORIZON_SECONDS,
    PRODUCTION_TASK_DEADLINE_SECONDS,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
    TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
    comparison_method_configuration,
    normalize_task_reassignment_interval_seconds,
    normalize_task_reassignment_trigger_mode,
)
from visual_sensing import VISUAL_SENSING_CONTRACT_VERSION, visual_sensing_metadata
from HRL_task_aware import TrainingConfig, train
from object import validate_sr_speed_mps
from Packet_scheduler_v1 import (
    PACKET_DEADLINE_POLICY_CONTINUE,
    TASK_DEADLINE_SECONDS,
)
from packet_outcome_artifacts import (
    PACKET_OUTCOME_ARTIFACT_SCHEMA_VERSION,
    PACKET_OUTCOME_MODE_DISABLED,
    PACKET_OUTCOME_MODE_STREAMING,
    PACKET_ROUTING_DIAGNOSTIC_CONTRACT_VERSION,
    PACKET_ROUTING_DIAGNOSTIC_DEFINITIONS,
    PacketOutcomeJsonlWriter,
    write_packet_routing_diagnostic_artifacts,
)
from routing_q_score_diagnostics import (
    ROUTING_Q_SCORE_DIAGNOSTIC_CONTRACT_VERSION,
    ROUTING_Q_SCORE_DIAGNOSTIC_DEFINITIONS,
    write_routing_q_score_diagnostic_artifacts,
)
from paper_figure_registry import FIGURE_REGISTRY, PAPER_METHOD_MAPPINGS
from paper_metrics import (
    ENVIRONMENT_SIZE_AGGREGATE_CONTRACT_VERSION,
    PAPER_AGGREGATE_SCHEMA_VERSION,
    aggregate_paper_point_metrics,
    normalize_episode_ee,
    validate_canonical_aggregate_rows,
)
from scenario_manifest import (
    ScenarioManifest,
    generate_manifest,
    validate_manifest_initial_topologies,
)
from search_diagnostics import (
    SEARCH_DIAGNOSTICS_INDEXING,
    SEARCH_DIAGNOSTICS_SCHEMA_VERSION,
    SearchDiagnosticsJsonlWriter,
)
from sr_speed_diagnostics import (
    DUAL_TASK_SAMPLING,
    SR_SPEED_DIAGNOSTIC_SCHEMA_VERSION,
    write_sr_speed_diagnostic_artifacts,
)
from training_checkpoint import (
    CHECKPOINT_HORIZON_COMPATIBILITY_FIELDS,
    CHECKPOINT_PROVENANCE_FIELDS,
    EVALUATION_PROVENANCE_FIELDS,
)


TRAJECTORY_SNAPSHOT_SECONDS = (5.0, 10.0, 15.0, 25.0)
FIXED_ROI_VALUES = DEFAULT_FIXED_ROI_COUNTS
ARRIVAL_RATE_SWEEPS = {
    "COM": {"values": (50.0, 100.0, 150.0, 200.0), "fixed": {"FOV": 5.0}},
    "FOV": {"values": (10.0, 20.0, 30.0, 40.0), "fixed": {"COM": 50.0}},
}
DEADLINE_SWEEP_SECONDS = (0.005, 0.010, 0.015, 0.020, 0.025, 0.030)
DEADLINE_SWEEP_DISPLAY_MILLISECONDS = tuple(
    value * 1000.0 for value in DEADLINE_SWEEP_SECONDS
)
DEADLINE_SWEEP_INJECTION_CUTOFF_SECONDS = (
    float(FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"])
    - max(
        max(DEADLINE_SWEEP_SECONDS),
        max(float(value) for value in PRODUCTION_TASK_DEADLINE_SECONDS.values()),
    )
)

_FIXED_ROI_METHODS = tuple(
    dict.fromkeys(
        (
            *PAPER_METHOD_MAPPINGS["task_assignment_ee_vs_number_of_rois"].values(),
            *PAPER_METHOD_MAPPINGS["trajectory_design_ee_vs_number_of_rois"],
            *PAPER_METHOD_MAPPINGS["hierarchical_architecture_ee_vs_number_of_rois"],
            *PAPER_METHOD_MAPPINGS["task_type_delay_vs_number_of_rois"],
        )
    )
)

_RESOURCE_SWEEP_METHODS = tuple(
    method_id
    for method_id in METHOD_REGISTRY
    if method_id not in {
        "td3_dinkelbach_llm",
        "td3_dinkelbach_llm_search",
        "td3_dinkelbach_llm_train_search",
    }
)

PAPER_EVALUATION_SUITES = {
    "training_ee_vs_episode": {
        "methods": tuple(FIGURE_REGISTRY["training_ee_vs_episode"]["methods"]),
        "kind": "training_history",
    },
    "uav_trajectory_snapshots": {
        "methods": (
            "td3_dinkelbach",
            "kkm_random_action_random_routing",
        ),
        "kind": "trajectory",
        "requires_manifest": True,
    },
    "task_type_delay_vs_arrival_rate": {
        "methods": tuple(
            PAPER_METHOD_MAPPINGS["task_type_delay_vs_arrival_rate"].values()
        ),
        "kind": "arrival",
        "requires_manifest": True,
    },
    "task_type_delay_violation_vs_target_delay": {
        "methods": tuple(
            PAPER_METHOD_MAPPINGS[
                "task_type_delay_violation_vs_target_delay"
            ]
        ),
        "kind": "deadline",
        "requires_manifest": True,
    },
    "fixed_roi": {"methods": _FIXED_ROI_METHODS, "kind": "fixed_roi"},
    "environment_size": {
        "methods": _RESOURCE_SWEEP_METHODS,
        "kind": "environment_size",
    },
    "bandwidth_sweep": {
        "methods": _RESOURCE_SWEEP_METHODS,
        "kind": "communication_resource",
        "scan_axis": "bandwidth_mhz",
    },
    "sr_transmit_power_sweep": {
        "methods": _RESOURCE_SWEEP_METHODS,
        "kind": "communication_resource",
        "scan_axis": "sr_tx_power_dbm",
    },
    "uav_transmit_power_sweep": {
        "methods": _RESOURCE_SWEEP_METHODS,
        "kind": "communication_resource",
        "scan_axis": "uav_tx_power_dbm",
    },
    "sr_speed_sweep": {
        "methods": _RESOURCE_SWEEP_METHODS,
        "kind": "sr_speed",
        "scan_axis": "sr_speed_mps",
    },
}

# A DDQN run is eligible everywhere the otherwise-identical DQN routing
# baseline is eligible, without changing any suite's default method list.
_EVALUATION_METHOD_BASELINES = {
    "td3_dinkelbach_ddqn": "td3_dinkelbach_dqn",
    "td3_dinkelbach_wo_c10_penalty": "td3_dinkelbach",
    "td3_dinkelbach_interval_200": "td3_dinkelbach",
    "td3_dinkelbach_llm": "td3_dinkelbach",
    "td3_dinkelbach_llm_search": "td3_dinkelbach",
    "td3_dinkelbach_llm_train_search": "td3_dinkelbach",
    "td3_dinkelbach_llm_explorer": "td3_dinkelbach",
    "td3_dinkelbach_llm_explorer_wo_c10_penalty": (
        "td3_dinkelbach_wo_c10_penalty"
    ),
    "td3_dinkelbach_llm_explorer_v3": "td3_dinkelbach",
    "td3_dinkelbach_llm_explorer_td3_only": "td3_dinkelbach",
    "td3_dinkelbach_llm_explorer_state_rule": "td3_dinkelbach",
}


def evaluation_method_supported(method_id, suite):
    """Return suite eligibility without adding a method to suite defaults."""

    suite = resolve_evaluation_suite(suite)
    methods = PAPER_EVALUATION_SUITES[suite]["methods"]
    method_id = str(method_id)
    seen = set()
    while method_id not in seen:
        if method_id in methods:
            return True
        seen.add(method_id)
        baseline = _EVALUATION_METHOD_BASELINES.get(method_id)
        if baseline is None:
            break
        method_id = baseline
    return False

DEPRECATED_SUITE_ALIASES = {
    "fig2_convergence": "training_ee_vs_episode",
    "fig3_trajectory": "uav_trajectory_snapshots",
    "fig5_arrival": "task_type_delay_vs_arrival_rate",
    "fig6_deadline": "task_type_delay_violation_vs_target_delay",
    "fig7_fixed_roi": "fixed_roi",
}


def resolve_evaluation_suite(suite):
    key = str(suite).strip().lower()
    key = DEPRECATED_SUITE_ALIASES.get(key, key)
    if key not in PAPER_EVALUATION_SUITES:
        raise ValueError(f"unknown paper evaluation suite: {suite}")
    return key


def validate_production_deadlines():
    expected = {
        key: float(value)
        for key, value in PRODUCTION_TASK_DEADLINE_SECONDS.items()
    }
    actual = {key: float(value) for key, value in TASK_DEADLINE_SECONDS.items()}
    if actual != expected:
        raise RuntimeError(
            f"production task deadlines differ from the paper contract: {actual}"
        )
    horizon = float(FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"])
    if not math.isclose(
        float(PRODUCTION_PACKET_INJECTION_CUTOFF_SECONDS)
        + max(actual.values()),
        horizon,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError("production packet cutoff does not preserve a full deadline")
    return actual


def _validate_deadline_seconds(deadline_seconds):
    try:
        values = tuple(float(value) for value in deadline_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("deadline_seconds values must be floats") from exc
    if not values:
        raise ValueError("deadline_seconds must contain at least one value")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("deadline_seconds values must all be finite")
    if any(value <= 0.0 for value in values):
        raise ValueError("deadline_seconds values must all be greater than zero")
    if len(set(values)) != len(values):
        raise ValueError("deadline_seconds values must not contain duplicates")
    return values


def _validate_resource_values(values, *, parameter, bandwidth=False):
    if values is None:
        return None
    try:
        raw_values = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{parameter} must contain at least one value") from exc
    if not raw_values:
        raise ValueError(f"{parameter} must contain at least one value")
    resolved = []
    for raw_value in raw_values:
        if isinstance(raw_value, bool):
            raise ValueError(f"{parameter} values must be finite numbers")
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{parameter} values must be finite numbers") from exc
        if not math.isfinite(value):
            raise ValueError(f"{parameter} values must be finite numbers")
        if bandwidth:
            validate_bandwidth_hz(value * 1e6)
        else:
            validate_transmit_power_dbm(value)
        resolved.append(value)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{parameter} values must not contain duplicates")
    return tuple(resolved)


def _resource_point_id(axis, value):
    canonical = float(value).hex()
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()[:10]
    readable = format(float(value), ".12g").replace("-", "neg").replace(".", "p")
    return f"{axis}_{readable}_{digest}"


def _sr_speed_points(roi_counts, sr_speeds_mps):
    if sr_speeds_mps is None:
        raise ValueError("sr_speed_sweep requires --sr-speeds-mps with at least one value")
    try:
        speeds = tuple(validate_sr_speed_mps(value) for value in sr_speeds_mps)
    except TypeError as exc:
        raise ValueError("sr_speeds_mps must contain at least one value") from exc
    if not speeds:
        raise ValueError("sr_speed_sweep requires at least one SR speed")
    if len(set(speeds)) != len(speeds):
        raise ValueError("sr_speeds_mps values must not contain duplicates")
    selected_roi_counts = (
        FIXED_ROI_VALUES
        if roi_counts is None
        else resolve_roi_counts(roi_counts=roi_counts)
    )
    return tuple(
        {
            "point_id": (
                f"roi_{int(num_gt)}_"
                f"{_resource_point_id('sr_speed_mps', speed)}"
            ),
            "overrides": {"sr_speed_mps": float(speed)},
            "fixed_num_gt": int(num_gt),
            "swept_parameter": "sr_speed",
            "swept_parameter_value": float(speed),
            "swept_parameter_unit": "m/s",
            "sr_speed_mps": float(speed),
            "x_value": float(speed),
            "x_unit": "m/s",
        }
        for num_gt in selected_roi_counts
        for speed in speeds
    )


def _communication_resource_points(
    suite,
    roi_counts,
    bandwidth_mhz,
    sr_tx_power_dbm,
    uav_tx_power_dbm,
):
    axis = PAPER_EVALUATION_SUITES[suite]["scan_axis"]
    bandwidth_values = _validate_resource_values(
        bandwidth_mhz,
        parameter="bandwidth_mhz",
        bandwidth=True,
    )
    sr_power_values = _validate_resource_values(
        sr_tx_power_dbm,
        parameter="sr_tx_power_dbm",
    )
    uav_power_values = _validate_resource_values(
        uav_tx_power_dbm,
        parameter="uav_tx_power_dbm",
    )
    values_by_axis = {
        "bandwidth_mhz": bandwidth_values,
        "sr_tx_power_dbm": sr_power_values,
        "uav_tx_power_dbm": uav_power_values,
    }
    if values_by_axis[axis] is None:
        raise ValueError(f"{suite} requires at least one {axis} value")
    defaults = {
        "bandwidth_mhz": float(TOTAL_COMMUNICATION_BANDWIDTH_HZ) / 1e6,
        "sr_tx_power_dbm": float(S2U_TX_POWER_DBM),
        "uav_tx_power_dbm": float(U2U_U2G_TX_POWER_DBM),
    }
    for parameter, values in tuple(values_by_axis.items()):
        if parameter == axis:
            continue
        if values is not None and len(values) != 1:
            raise ValueError(
                f"non-scan parameter {parameter} requires exactly one fixed value"
            )
        values_by_axis[parameter] = (
            (defaults[parameter],) if values is None else values
        )
    selected_roi_counts = (
        (ROI_COUNT_MAX,)
        if roi_counts is None
        else resolve_roi_counts(roi_counts=roi_counts)
    )
    if len(selected_roi_counts) != 1:
        raise ValueError("communication-resource sweeps require one fixed RoI count")
    fixed_num_gt = int(selected_roi_counts[0])
    axis_metadata = {
        "bandwidth_mhz": ("total_communication_bandwidth", "MHz"),
        "sr_tx_power_dbm": ("sr_transmit_power", "dBm"),
        "uav_tx_power_dbm": ("uav_transmit_power", "dBm"),
    }
    parameter_name, unit = axis_metadata[axis]
    points = []
    for scanned_value in values_by_axis[axis]:
        actual = {
            parameter: (
                float(scanned_value)
                if parameter == axis
                else float(values[0])
            )
            for parameter, values in values_by_axis.items()
        }
        bandwidth_hz = validate_bandwidth_hz(actual["bandwidth_mhz"] * 1e6)
        point_id = _resource_point_id(axis, scanned_value)
        points.append(
            {
                "point_id": point_id,
                "overrides": {
                    "total_communication_bandwidth_hz": bandwidth_hz,
                    "s2u_tx_power_dbm": actual["sr_tx_power_dbm"],
                    "uav_tx_power_dbm": actual["uav_tx_power_dbm"],
                },
                "fixed_num_gt": fixed_num_gt,
                "swept_parameter": parameter_name,
                "swept_parameter_value": float(scanned_value),
                "swept_parameter_unit": unit,
                "x_value": float(scanned_value),
                "x_unit": unit,
                "total_communication_bandwidth_hz": bandwidth_hz,
                "total_communication_bandwidth_mhz": actual["bandwidth_mhz"],
                "sr_tx_power_dbm": actual["sr_tx_power_dbm"],
                "uav_tx_power_dbm": actual["uav_tx_power_dbm"],
            }
        )
    return tuple(points)


def evaluation_sweep_points(
    suite,
    roi_counts=None,
    deadline_seconds=None,
    episode_seconds=None,
    environment_sizes_m=None,
    episode_horizons_s=None,
    bandwidth_mhz=None,
    sr_tx_power_dbm=None,
    uav_tx_power_dbm=None,
    sr_speeds_mps=None,
):
    suite = resolve_evaluation_suite(suite)
    kind = PAPER_EVALUATION_SUITES[suite]["kind"]
    if roi_counts is not None and kind not in {
        "fixed_roi",
        "environment_size",
        "communication_resource",
        "sr_speed",
        "trajectory",
    }:
        raise ValueError(
            "RoI selectors are unavailable for this suite"
        )
    resource_inputs = (bandwidth_mhz, sr_tx_power_dbm, uav_tx_power_dbm)
    if kind != "communication_resource" and any(
        value is not None for value in resource_inputs
    ):
        raise ValueError(
            "communication-resource selectors are available only for resource sweeps"
        )
    if kind != "sr_speed" and sr_speeds_mps is not None:
        raise ValueError("sr_speeds_mps is available only for sr_speed_sweep")
    if environment_sizes_m is not None and kind != "environment_size":
        raise ValueError(
            "environment-size selectors are available only for the environment_size suite"
        )
    if episode_horizons_s is not None and kind != "environment_size":
        raise ValueError(
            "episode-horizon selectors are available only for the environment_size suite"
        )
    if deadline_seconds is not None and kind != "deadline":
        raise ValueError(
            "deadline_seconds is available only for the "
            "task_type_delay_violation_vs_target_delay suite"
        )
    if kind == "training_history":
        return ({"point_id": "training_history", "overrides": {}},)
    if kind == "trajectory":
        fixed_num_gt = (
            None if roi_counts is None else int(tuple(roi_counts)[0])
        )
        return (
            {
                "point_id": "trajectory",
                "overrides": {},
                "snapshot_times_seconds": TRAJECTORY_SNAPSHOT_SECONDS,
                "fixed_num_gt": fixed_num_gt,
            },
        )
    if kind == "arrival":
        points = []
        for task_type, sweep in ARRIVAL_RATE_SWEEPS.items():
            for value in sweep["values"]:
                rates = {task_type: value, **sweep["fixed"]}
                points.append(
                    {
                        "point_id": f"{task_type.lower()}_rate_{value:g}",
                        "overrides": {
                            "fov_rate_packets_per_second": rates["FOV"],
                            "com_rate_packets_per_second": rates["COM"],
                        },
                        "swept_task": task_type,
                        "display_task": "VS" if task_type == "FOV" else "COM",
                        "x_value": value,
                        "x_unit": "packets/s",
                    }
                )
        return tuple(points)
    if kind == "communication_resource":
        return _communication_resource_points(
            suite,
            roi_counts,
            bandwidth_mhz,
            sr_tx_power_dbm,
            uav_tx_power_dbm,
        )
    if kind == "sr_speed":
        return _sr_speed_points(roi_counts, sr_speeds_mps)
    if kind == "deadline":
        defaults = validate_production_deadlines()
        sweep_seconds = (
            DEADLINE_SWEEP_SECONDS
            if deadline_seconds is None
            else _validate_deadline_seconds(deadline_seconds)
        )
        horizon_seconds = float(
            FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"]
            if episode_seconds is None
            else episode_seconds
        )
        if not math.isfinite(horizon_seconds) or horizon_seconds <= 0.0:
            raise ValueError(
                "episode_seconds must be finite and greater than zero for "
                "deadline_seconds"
            )
        max_required_deadline = max(
            max(sweep_seconds),
            defaults["FOV"],
            defaults["COM"],
        )
        if max_required_deadline >= horizon_seconds:
            raise ValueError(
                "maximum required deadline must be less than episode_seconds: "
                f"deadline={max_required_deadline:g}, "
                f"episode_seconds={horizon_seconds:g}"
            )
        injection_cutoff_seconds = horizon_seconds - max_required_deadline
        points = []
        for task_type in ("COM", "FOV"):
            for value in sweep_seconds:
                display_milliseconds = value * 1000.0
                deadlines = dict(defaults)
                deadlines[task_type] = value
                points.append(
                    {
                        "point_id": (
                            f"{task_type.lower()}_deadline_"
                            f"{display_milliseconds:g}ms"
                        ),
                        "overrides": {
                            "fov_deadline_seconds": deadlines["FOV"],
                            "com_deadline_seconds": deadlines["COM"],
                            "packet_injection_cutoff_seconds": injection_cutoff_seconds,
                        },
                        "swept_task": task_type,
                        "display_task": "VS" if task_type == "FOV" else "COM",
                        "x_value": display_milliseconds,
                        "x_unit": "ms",
                        "simulation_value_seconds": value,
                        "simulation_unit": "seconds",
                    }
                )
        return tuple(points)
    if kind == "fixed_roi":
        resolved_roi_counts = (
            FIXED_ROI_VALUES
            if roi_counts is None
            else resolve_roi_counts(roi_counts=roi_counts)
        )
        return tuple(
            {
                "point_id": f"roi_{num_gt}",
                "overrides": {},
                "fixed_num_gt": num_gt,
                "x_value": num_gt,
                "x_unit": "RoIs",
            }
            for num_gt in resolved_roi_counts
        )
    if kind == "environment_size":
        resolved_sizes = (
            DEFAULT_ENVIRONMENT_SIZES_M
            if environment_sizes_m is None
            else resolve_environment_sizes_m(
                environment_sizes_m=environment_sizes_m
            )
        )
        resolved_roi_counts = (
            (ROI_COUNT_MAX,)
            if roi_counts is None
            else resolve_roi_counts(roi_counts=roi_counts)
        )
        if len(resolved_roi_counts) != 1:
            raise ValueError(
                "environment_size requires exactly one fixed RoI count; "
                "multi-RoI x multi-environment Cartesian sweeps are not supported"
            )
        fixed_num_gt = int(resolved_roi_counts[0])
        if episode_horizons_s is not None:
            resolved_horizons = resolve_episode_horizons_s(
                episode_horizons_s=episode_horizons_s
            )
        else:
            resolved_horizons = (
                int(episode_seconds)
                if episode_seconds is not None
                else int(PRODUCTION_EPISODE_HORIZON_SECONDS),
            )
        max_deadline = float(max(PRODUCTION_TASK_DEADLINE_SECONDS.values()))
        points = []
        for size in resolved_sizes:
            map_shift = int(size) != int(ENVIRONMENT_WIDTH_M)
            for horizon in resolved_horizons:
                horizon_shift = int(horizon) != int(PRODUCTION_EPISODE_HORIZON_SECONDS)
                shift_types = [
                    name
                    for name, active in (
                        ("map_size", map_shift),
                        ("episode_horizon", horizon_shift),
                    )
                    if active
                ]
                point_id = f"map_{size}m"
                if int(horizon) != int(PRODUCTION_EPISODE_HORIZON_SECONDS):
                    point_id += f"_t{int(horizon)}s"
                points.append({
                    "point_id": point_id,
                    "overrides": {
                        "environment_width_m": int(size),
                        "environment_height_m": int(size),
                        "packet_injection_cutoff_seconds": float(horizon) - max_deadline,
                    },
                    "fixed_num_gt": fixed_num_gt,
                    "x_value": int(size),
                    "x_unit": "m",
                    "environment_width_m": int(size),
                    "environment_height_m": int(size),
                    "environment_size_m": int(size),
                    "training_episode_horizon_s": int(
                        PRODUCTION_EPISODE_HORIZON_SECONDS
                    ),
                    "evaluation_episode_horizon_s": int(horizon),
                    "episode_horizon_s": int(horizon),
                    "movement_transition_count": int(horizon),
                    "routing_slot_count": int(horizon) * 4,
                    "packet_injection_cutoff_s": float(horizon) - max_deadline,
                    "remaining_time_normalization_horizon_s": int(horizon),
                    "remaining_time_normalization": "current_evaluation_episode_horizon",
                    "episode_horizon_seconds_observed_by_policy": False,
                    "remaining_time_definition": (
                        "(evaluation_horizon_s - elapsed_s) / "
                        "evaluation_horizon_s"
                    ),
                    "zero_shot_environment_shift": map_shift,
                    "zero_shot_horizon_shift": horizon_shift,
                    "environment_shift_types": shift_types,
                    "environment_shift_type": shift_types[0] if shift_types else None,
                    "point_evaluation_purpose": (
                        "zero_shot_environment_shift_evaluation"
                        if shift_types
                        else "in_distribution_environment_size_baseline"
                    ),
                })
        return tuple(points)
    raise RuntimeError(f"unsupported paper suite kind: {kind}")


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _git_sha():
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def _unique_directory(root, git_sha):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for attempt in range(100):
        suffix = "" if attempt == 0 else f"_{attempt:02d}"
        candidate = root / f"{stamp}_{git_sha[:12]}{suffix}"
        try:
            candidate.mkdir()
            return candidate.resolve()
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate a unique directory below {root}")


def _load_training_run(
    run_directory,
    expected_method,
    checkpoint_episode=FORMAL_CHECKPOINT_EPISODE,
):
    return resolve_training_run_checkpoint(
        run_directory,
        checkpoint_episode,
        expected_method=expected_method,
    )


def _no_checkpoint_context(method, evaluation_seed, run_directory):
    if run_directory is not None:
        raise ValueError(
            f"{method.method_id} is a pure-random baseline and must not receive --run-dir"
        )
    return {
        "run_dir": None,
        "resolved": None,
        "method": method,
        "training_seed": int(evaluation_seed),
        "checkpoint": None,
        "checkpoint_episode": None,
        "training_run_status_at_evaluation": None,
        "training_run_completed_at_evaluation": None,
        "interim_checkpoint_evaluation": None,
        "training_run_id": None,
        "training_total_episodes": None,
        "expected_training_config": None,
        "checkpoint_required": False,
    }


def _resolve_reassignment_evaluation_settings(
    context,
    *,
    requested_mode=None,
    requested_interval_seconds=None,
):
    resolved = context.get("resolved") or {}
    training_config = resolved.get("training_config") or {}
    saved_mode = resolved.get("task_reassignment_trigger_mode")
    if saved_mode is None:
        saved_mode = training_config.get("task_reassignment_trigger_mode")
    if saved_mode is None:
        checkpoint_required = context.get("checkpoint_required")
        if checkpoint_required is None:
            checkpoint_required = context.get("checkpoint") is not None
        saved_mode = (
            TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
            if checkpoint_required
            else DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE
        )
    saved_mode = normalize_task_reassignment_trigger_mode(saved_mode)
    saved_interval = resolved.get("task_reassignment_interval_seconds")
    if saved_interval is None:
        saved_interval = training_config.get(
            "task_reassignment_interval_seconds"
        )
    saved_interval = normalize_task_reassignment_interval_seconds(
        saved_interval,
        mode=saved_mode,
    )
    if requested_mode is None:
        mode = saved_mode
        interval = saved_interval
    else:
        mode = normalize_task_reassignment_trigger_mode(requested_mode)
        interval_candidate = requested_interval_seconds
        if (
            interval_candidate is None
            and mode == TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC
            and saved_mode == mode
        ):
            interval_candidate = saved_interval
        interval = normalize_task_reassignment_interval_seconds(
            interval_candidate,
            mode=mode,
        )
    if requested_mode is None and requested_interval_seconds is not None:
        interval = normalize_task_reassignment_interval_seconds(
            requested_interval_seconds,
            mode=mode,
        )
    return mode, interval


def _evaluation_config(
    episodes,
    episode_seconds,
    seed,
    task_reassignment_trigger_mode=DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    task_reassignment_interval_seconds=None,
    routing_mode=DEFAULT_ROUTING_MODE,
    source_training_config=None,
    run_directory=None,
):
    source = source_training_config or {}
    movement_contract = movement_training_contract_metadata(source)
    return TrainingConfig(
        total_episodes=int(episodes),
        routing_mode=routing_mode,
        mode="custom",
        episode_seconds=int(episode_seconds),
        routing_slot_seconds=FORMAL_EXPERIMENT_DEFAULTS["routing_slot_seconds"],
        warmup_joint_transitions=0,
        **{
            field: movement_contract[field]
            for field in ("movement_critic_action_encoding", *MOVEMENT_START_FIELDS)
        },
        **normalize_movement_control_config(source),
        record_movement_diagnostics=bool(source.get("record_movement_diagnostics", False)),
        routing_cost_audit=bool(source.get("routing_cost_audit", False)),
        run_directory=str(run_directory) if run_directory is not None else None,
        batch_size=1,
        enable_model_checkpoints=False,
        enable_full_resume=False,
        enable_plots=False,
        enable_csv=False,
        random_seed=int(seed),
        collect_packet_outcomes=False,
        packet_outcome_artifact_mode=PACKET_OUTCOME_MODE_STREAMING,
        task_reassignment_trigger_mode=task_reassignment_trigger_mode,
        task_reassignment_interval_seconds=(
            task_reassignment_interval_seconds
        ),
    )


def _manifest_for_point(point, *, base_manifest, manifest_seed, episodes):
    if "environment_width_m" in point:
        return generate_manifest(
            "test",
            int(manifest_seed),
            int(episodes),
            num_gt=int(point["fixed_num_gt"]),
            environment_size_m=int(point["environment_width_m"]),
        )
    if "fixed_num_gt" in point:
        if base_manifest is not None:
            if base_manifest.episode_count != int(episodes):
                raise ValueError(
                    "paper evaluation manifest episode_count must equal requested episodes"
                )
            return base_manifest
        return generate_manifest(
            "test", int(manifest_seed), int(episodes), num_gt=int(point["fixed_num_gt"])
        )
    if base_manifest is None:
        raise ValueError("this paper suite requires an explicit common manifest")
    if base_manifest.episode_count != int(episodes):
        raise ValueError(
            "paper evaluation manifest episode_count must equal requested episodes"
        )
    return base_manifest


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write an empty paper aggregate")
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _manifest_deployment_provenance(manifest):
    if manifest.environment_size_m is None:
        return {}
    config = manifest.generator_config
    return {
        "initial_uav_deployment_strategy": config[
            "initial_uav_deployment_strategy"
        ],
        "canonical_environment_size_m": int(
            config["canonical_environment_size_m"]
        ),
        "initial_uav_xy_scale": float(config["initial_uav_xy_scale"]),
        "initial_uav_positions_xyz_m": config[
            "initial_uav_positions_xyz_m"
        ],
        "initial_topology_connected": bool(
            config["initial_topology_connected"]
        ),
        "initial_gateway_distance_m": config[
            "initial_gateway_distance_m"
        ],
        "initial_uav_deployment_source": "evaluation_map_size",
    }


def _evaluation_config_fingerprint(
    method_id,
    point,
    episodes,
    seed,
    manifest,
    *,
    evaluation_routing_strategy=None,
    task_reassignment_trigger_mode=DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    task_reassignment_interval_seconds=None,
    routing_mode=DEFAULT_ROUTING_MODE,
):
    deployment = _manifest_deployment_provenance(manifest)
    payload = {
        "method_id": str(method_id),
        "point_id": str(point["point_id"]),
        "episodes": int(episodes),
        "evaluation_seed": int(seed),
        "environment_width_m": point.get("environment_width_m"),
        "environment_height_m": point.get("environment_height_m"),
        "evaluation_episode_horizon_s": point.get("evaluation_episode_horizon_s"),
        "overrides": point.get("overrides", {}),
    }
    if normalize_routing_mode(routing_mode) != DEFAULT_ROUTING_MODE:
        payload["routing_mode"] = normalize_routing_mode(routing_mode)
    normalized_reassignment_mode = normalize_task_reassignment_trigger_mode(
        task_reassignment_trigger_mode
    )
    if normalized_reassignment_mode != TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE:
        # Historical evaluations used the sustained-outage rule before this
        # field existed.  Preserve that identity while distinguishing the new
        # performance-triggered runtime.
        payload["task_reassignment_trigger_mode"] = normalized_reassignment_mode
    normalized_interval = normalize_task_reassignment_interval_seconds(
        task_reassignment_interval_seconds,
        mode=normalized_reassignment_mode,
    )
    if normalized_interval is not None:
        payload["task_reassignment_interval_seconds"] = normalized_interval
    if deployment:
        payload.update(
            {
                "scenario_manifest_config_fingerprint": (
                    manifest.config_fingerprint
                ),
                "scenario_manifest_hash": manifest.content_hash,
                **deployment,
            }
        )
    if (
        evaluation_routing_strategy is not None
        and bool(
            evaluation_routing_strategy.get("mutual_next_hop_guard_enabled")
        )
    ):
        # Deliberately absent for OFF so all legacy OFF fingerprints remain
        # byte-for-byte identical to their historical calculation.
        payload["evaluation_routing_strategy"] = dict(
            evaluation_routing_strategy
        )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_routing_q_score_outputs(output_directory, method, result):
    """Write independent Q-score artifacts only for safe-DDQN evaluation."""

    if method.routing != "safe_ddqn":
        return {}
    diagnostics = result.get("routing_q_score_diagnostics")
    voluntary_waits = result.get("routing_q_score_voluntary_waits")
    if diagnostics is None or voluntary_waits is None:
        raise RuntimeError("safe-DDQN evaluation lacks routing Q-score diagnostics")
    return write_routing_q_score_diagnostic_artifacts(
        output_directory, diagnostics, voluntary_waits
    )


def run_paper_evaluation(
    method_id,
    *,
    run_directory=None,
    suite,
    manifest_path=None,
    manifest_seed=None,
    episodes=None,
    episode_seconds=None,
    target_uav_id=None,
    output_root="results/paper_evaluations",
    checkpoint_episode=None,
    roi_counts=None,
    environment_sizes_m=None,
    episode_horizons_s=None,
    bandwidth_mhz=None,
    sr_tx_power_dbm=None,
    uav_tx_power_dbm=None,
    sr_speeds_mps=None,
    deadline_seconds=None,
    output_directory=None,
    fixed_roi_manifests=None,
    allow_registered_fixed_roi_method=False,
    flatten_single_point=False,
    collect_search_diagnostics=False,
    collect_delay_diagnostics=False,
    routing_loop_diagnostics=None,
    mutual_next_hop_guard=True,
    task_reassignment_trigger_mode=None,
    task_reassignment_interval_seconds=None,
    routing_mode=None,
):
    from mutual_next_hop_guard import (
        evaluation_routing_strategy_info,
        normalize_mutual_next_hop_guard,
    )

    requested_reassignment_mode = task_reassignment_trigger_mode
    requested_reassignment_interval_seconds = (
        task_reassignment_interval_seconds
    )
    mutual_next_hop_guard = normalize_mutual_next_hop_guard(
        mutual_next_hop_guard
    )
    evaluation_routing_strategy = evaluation_routing_strategy_info(
        mutual_next_hop_guard
    )
    validate_production_deadlines()
    suite = resolve_evaluation_suite(suite)
    definition = PAPER_EVALUATION_SUITES[suite]
    resource_suite = definition["kind"] == "communication_resource"
    sr_speed_suite = definition["kind"] == "sr_speed"
    collect_search_diagnostics = bool(collect_search_diagnostics)
    collect_delay_diagnostics = bool(collect_delay_diagnostics)
    if collect_search_diagnostics and suite != "environment_size":
        raise ValueError(
            "Search diagnostics are available only for environment_size"
        )
    if deadline_seconds is not None and definition["kind"] != "deadline":
        raise ValueError(
            "deadline_seconds is available only for the "
            "task_type_delay_violation_vs_target_delay suite"
        )
    if deadline_seconds is not None:
        deadline_seconds = _validate_deadline_seconds(deadline_seconds)
        evaluation_sweep_points(
            suite,
            deadline_seconds=deadline_seconds,
            episode_seconds=int(
                FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"]
                if episode_seconds is None
                else episode_seconds
            ),
        )
    method = MethodSpec.parse(method_id)
    registry_fixed_roi = bool(
        suite == "fixed_roi"
        and allow_registered_fixed_roi_method
        and (method.learns_movement or method.learns_routing)
    )
    method_supported = evaluation_method_supported(method.method_id, suite)
    if not method_supported and not registry_fixed_roi:
        raise ValueError(f"{method.method_id} is not part of {suite}: {definition['methods']}")

    selected_checkpoint_episode = resolve_checkpoint_episodes(
        checkpoint_episode=checkpoint_episode
    )[0]
    if suite == "fixed_roi":
        selected_roi_counts = resolve_roi_counts(roi_counts=roi_counts)
    elif suite == "environment_size" or resource_suite:
        selected_roi_counts = (
            (ROI_COUNT_MAX,)
            if roi_counts is None
            else resolve_roi_counts(roi_counts=roi_counts)
        )
        if len(selected_roi_counts) != 1:
            raise ValueError(f"{suite} requires exactly one fixed RoI count")
    elif sr_speed_suite:
        selected_roi_counts = (
            FIXED_ROI_VALUES
            if roi_counts is None
            else resolve_roi_counts(roi_counts=roi_counts)
        )
    elif definition["kind"] == "trajectory":
        selected_roi_counts = (
            None if roi_counts is None else resolve_roi_counts(roi_counts=roi_counts)
        )
        if selected_roi_counts is not None and len(selected_roi_counts) != 1:
            raise ValueError("uav_trajectory_snapshots requires exactly one RoI count")
    else:
        selected_roi_counts = None
    if (
        suite not in {"fixed_roi", "environment_size"}
        and not resource_suite
        and not sr_speed_suite
        and definition["kind"] != "trajectory"
        and roi_counts is not None
    ):
        raise ValueError(
            "RoI selectors are unavailable for this suite"
        )
    resource_inputs = (bandwidth_mhz, sr_tx_power_dbm, uav_tx_power_dbm)
    if not resource_suite and any(value is not None for value in resource_inputs):
        raise ValueError(
            "communication-resource selectors are available only for resource sweeps"
        )
    if not sr_speed_suite and sr_speeds_mps is not None:
        raise ValueError("sr_speeds_mps is available only for sr_speed_sweep")
    if fixed_roi_manifests is not None and suite != "fixed_roi":
        raise ValueError("fixed_roi_manifests is available only for fixed_roi")
    if environment_sizes_m is not None and suite != "environment_size":
        raise ValueError(
            "environment-size selectors are available only for environment_size"
        )
    if episode_horizons_s is not None and suite != "environment_size":
        raise ValueError(
            "episode-horizon selectors are available only for environment_size"
        )
    if episode_horizons_s is not None and episode_seconds is not None:
        raise ValueError(
            "episode_seconds cannot be combined with episode_horizons_s"
        )
    selected_environment_sizes = (
        resolve_environment_sizes_m(environment_sizes_m=environment_sizes_m)
        if suite == "environment_size"
        else None
    )

    base_manifest = (
        ScenarioManifest.load(manifest_path)
        if (suite == "fixed_roi" or resource_suite or sr_speed_suite)
        and manifest_path is not None
        else None
    )
    explicit_fixed_roi_manifest = bool(suite == "fixed_roi" and base_manifest is not None)
    explicit_resource_manifest = bool(resource_suite and base_manifest is not None)
    explicit_sr_speed_manifest = bool(sr_speed_suite and base_manifest is not None)
    if (
        (explicit_fixed_roi_manifest or explicit_resource_manifest or explicit_sr_speed_manifest)
        and manifest_seed is not None
        and int(manifest_seed) != int(base_manifest.manifest_seed)
    ):
        raise ValueError(
            "explicit fixed-RoI manifest seed conflicts with --manifest-seed: "
            f"manifest={int(base_manifest.manifest_seed)}, requested={int(manifest_seed)}"
        )
    requested_manifest_seed = int(
        base_manifest.manifest_seed
        if (explicit_fixed_roi_manifest or explicit_resource_manifest or explicit_sr_speed_manifest)
        and manifest_seed is None
        else DEFAULT_TRAINING_SEED if manifest_seed is None else manifest_seed
    )
    checkpoint_required = bool(method.learns_movement or method.learns_routing)
    context = (
        _load_training_run(
            run_directory,
            method.method_id,
            selected_checkpoint_episode,
        )
        if checkpoint_required
        else _no_checkpoint_context(method, requested_manifest_seed, run_directory)
    )
    (
        task_reassignment_trigger_mode,
        task_reassignment_interval_seconds,
    ) = _resolve_reassignment_evaluation_settings(
        context,
        requested_mode=requested_reassignment_mode,
        requested_interval_seconds=(
            requested_reassignment_interval_seconds
        ),
    )
    saved_mode = saved_routing_mode(context.get("resolved") or {})
    routing_mode = (
        saved_mode if routing_mode is None else normalize_routing_mode(routing_mode)
    )
    if routing_mode == RANGE_PROGRESS_ROUTING_MODE:
        mutual_next_hop_guard = False
        evaluation_routing_strategy = evaluation_routing_strategy_info(False)
    training_run_status_metadata = {
        field: context.get(field)
        for field in TRAINING_CHECKPOINT_EVALUATION_FIELDS
    }
    is_formal_checkpoint = bool(
        checkpoint_required
        and context["checkpoint_episode"] == FORMAL_CHECKPOINT_EPISODE
    )
    evaluation_purpose = (
        "environment_size_sweep_evaluation"
        if suite == "environment_size"
        else "communication_resource_sweep_evaluation"
        if resource_suite
        else "sr_speed_sweep_evaluation"
        if sr_speed_suite
        else
        "formal_checkpoint_evaluation"
        if is_formal_checkpoint
        else (
            "diagnostic_checkpoint_progress_evaluation"
            if checkpoint_required
            else "random_policy_baseline_evaluation"
        )
    )
    git_sha = _git_sha()

    if definition["kind"] == "training_history":
        if output_directory is None:
            output_dir = _unique_directory(
                Path(output_root) / suite / method.method_id, git_sha
            )
        else:
            output_dir = Path(output_directory).resolve()
            output_dir.mkdir(parents=True, exist_ok=False)
        history_path = context["run_dir"] / "training_history.jsonl"
        rows = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        normalized = normalize_episode_ee(method.method_id, rows)
        _write_json(output_dir / "normalized_plot_data.json", normalized)
        metadata = {
            "semantic_suite": suite,
            "method_id": method.method_id,
            "training_run": str(context["run_dir"]),
            "training_history": str(history_path.resolve()),
            "checkpoint_required": True,
            "checkpoint_episode": context["checkpoint_episode"],
            **training_run_status_metadata,
            "checkpoint_path": str(context["checkpoint"]),
            "training_run_id": context["training_run_id"],
            "training_total_episodes": context["training_total_episodes"],
            "formal_checkpoint_episode": FORMAL_CHECKPOINT_EPISODE,
            "is_formal_checkpoint": bool(
                context["checkpoint_episode"] == FORMAL_CHECKPOINT_EPISODE
            ),
            "evaluation_purpose": (
                "formal_checkpoint_evaluation"
                if context["checkpoint_episode"] == FORMAL_CHECKPOINT_EPISODE
                else "diagnostic_checkpoint_progress_evaluation"
            ),
            "git_sha": git_sha,
            "training_history_only": True,
            "visual_sensing_contract_version": VISUAL_SENSING_CONTRACT_VERSION,
            "visual_sensing_configuration": visual_sensing_metadata(),
            "new_training_started": False,
            "collect_packet_outcomes": False,
            "packet_outcome_artifact_mode": PACKET_OUTCOME_MODE_DISABLED,
            "packet_outcome_artifact_schema_version": None,
            "evaluation_routing_strategy": evaluation_routing_strategy,
            "mutual_next_hop_guard": evaluation_routing_strategy,
            "mutual_next_hop_guard_enabled": bool(mutual_next_hop_guard),
            "task_reassignment_trigger_mode": task_reassignment_trigger_mode,
            "task_reassignment_interval_seconds": (
                task_reassignment_interval_seconds
            ),
            "evaluation_routing_strategy_version": evaluation_routing_strategy[
                "strategy_version"
            ],
            "evaluation_routing_strategy_fingerprint": evaluation_routing_strategy[
                "strategy_fingerprint"
            ],
            "evaluation_routing_strategy_scope": evaluation_routing_strategy[
                "scope"
            ],
        }
        _write_json(output_dir / "paper_evaluation_metadata.json", metadata)
        return {"output_directory": str(output_dir), **metadata}

    if base_manifest is None and manifest_path is not None:
        base_manifest = ScenarioManifest.load(manifest_path)
    if definition.get("requires_manifest") and base_manifest is None:
        raise ValueError(f"{suite} requires --manifest for shared scenarios")
    default_episodes = (
        1
        if definition["kind"] == "trajectory"
        else (
            base_manifest.episode_count
            if base_manifest is not None
            else FORMAL_EXPERIMENT_DEFAULTS["evaluation_episodes_per_trained_seed"]
        )
    )
    resolved_episodes = int(default_episodes if episodes is None else episodes)
    resolved_seconds = int(
        FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"]
        if episode_seconds is None
        else episode_seconds
    )
    selected_episode_horizons = (
        resolve_episode_horizons_s(episode_horizons_s=episode_horizons_s)
        if suite == "environment_size" and episode_horizons_s is not None
        else ((resolved_seconds,) if suite == "environment_size" else None)
    )
    if definition["kind"] == "trajectory" and target_uav_id is None:
        raise ValueError("uav_trajectory_snapshots requires --target-uav-id")

    points = evaluation_sweep_points(
        suite,
        selected_roi_counts,
        deadline_seconds=deadline_seconds,
        episode_seconds=resolved_seconds,
        environment_sizes_m=selected_environment_sizes,
        episode_horizons_s=selected_episode_horizons,
        bandwidth_mhz=bandwidth_mhz,
        sr_tx_power_dbm=sr_tx_power_dbm,
        uav_tx_power_dbm=uav_tx_power_dbm,
        sr_speeds_mps=sr_speeds_mps,
    )
    if flatten_single_point and len(points) != 1:
        raise ValueError("flatten_single_point requires exactly one evaluation point")
    shared_manifests = dict(fixed_roi_manifests or {})
    if explicit_fixed_roi_manifest:
        if shared_manifests:
            raise ValueError(
                "fixed_roi accepts either manifest_path or fixed_roi_manifests, not both"
            )
        if len(points) != 1:
            raise ValueError(
                "an explicit fixed-RoI manifest requires exactly one selected RoI count"
            )
        if (
            int(base_manifest.environment_width_m) != int(ENVIRONMENT_WIDTH_M)
            or int(base_manifest.environment_height_m) != int(ENVIRONMENT_HEIGHT_M)
            or base_manifest.environment_size_m not in (None, int(ENVIRONMENT_WIDTH_M))
        ):
            raise ValueError(
                "explicit fixed-RoI manifest environment dimensions are incompatible: "
                f"expected={int(ENVIRONMENT_WIDTH_M)}x{int(ENVIRONMENT_HEIGHT_M)}, "
                f"actual={int(base_manifest.environment_width_m)}x"
                f"{int(base_manifest.environment_height_m)}"
            )
        shared_manifests = {
            int(points[0]["fixed_num_gt"]): base_manifest,
        }
    if explicit_sr_speed_manifest:
        selected_manifest_rois = {int(point["fixed_num_gt"]) for point in points}
        if len(selected_manifest_rois) != 1:
            raise ValueError(
                "an explicit manifest can be used with only one RoI count in sr_speed_sweep"
            )
        shared_manifests = {next(iter(selected_manifest_rois)): base_manifest}
    if shared_manifests:
        expected_keys = {int(point["fixed_num_gt"]) for point in points}
        actual_keys = {int(key) for key in shared_manifests}
        if actual_keys != expected_keys:
            raise ValueError(
                "shared fixed-RoI manifest keys disagree with selected RoIs: "
                f"expected={sorted(expected_keys)}, actual={sorted(actual_keys)}"
            )
        shared_manifests = {
            int(key): validate_fixed_roi_manifest(
                manifest,
                int(key),
                resolved_episodes,
                requested_manifest_seed,
            )
            for key, manifest in shared_manifests.items()
        }

    resolved_point_manifests = []
    generated_manifest_cache = {}
    for point in points:
        fixed_num_gt = point.get("fixed_num_gt")
        manifest_cache_key = (
            int(point.get("environment_width_m", ENVIRONMENT_WIDTH_M)),
            int(fixed_num_gt),
        ) if fixed_num_gt is not None else None
        if fixed_num_gt is not None and shared_manifests:
            manifest = shared_manifests[int(fixed_num_gt)]
        elif manifest_cache_key in generated_manifest_cache:
            manifest = generated_manifest_cache[manifest_cache_key]
        else:
            manifest = _manifest_for_point(
                point,
                base_manifest=base_manifest,
                manifest_seed=requested_manifest_seed,
                episodes=resolved_episodes,
            )
        if manifest_cache_key is not None:
            generated_manifest_cache.setdefault(manifest_cache_key, manifest)
        if fixed_num_gt is not None:
            validate_fixed_roi_manifest(
                manifest,
                int(fixed_num_gt),
                resolved_episodes,
                requested_manifest_seed,
            )
        if "environment_width_m" in point and (
            int(manifest.environment_width_m) != int(point["environment_width_m"])
            or int(manifest.environment_height_m) != int(point["environment_height_m"])
        ):
            raise ValueError("environment-size manifest dimensions disagree with sweep point")
        validate_manifest_initial_topologies(
            manifest, episode_count=resolved_episodes
        )
        resolved_point_manifests.append((point, manifest))

    if output_directory is None:
        output_dir = _unique_directory(
            Path(output_root) / suite / method.method_id, git_sha
        )
    else:
        output_dir = Path(output_directory).resolve()
        output_dir.mkdir(parents=True, exist_ok=False)

    point_results = []
    all_aggregates = []
    for point, manifest in resolved_point_manifests:
        point_seconds = int(
            point.get("evaluation_episode_horizon_s", resolved_seconds)
        )
        evaluation_config_fingerprint = _evaluation_config_fingerprint(
            method.method_id,
            point,
            resolved_episodes,
            context["training_seed"],
            manifest,
            evaluation_routing_strategy=evaluation_routing_strategy,
            routing_mode=routing_mode,
            task_reassignment_trigger_mode=task_reassignment_trigger_mode,
            task_reassignment_interval_seconds=(
                task_reassignment_interval_seconds
            ),
        )
        deployment_provenance = _manifest_deployment_provenance(manifest)
        fixed_num_gt = point.get("fixed_num_gt")
        point_dir = (
            output_dir
            if flatten_single_point
            else output_dir / point["point_id"]
        )
        if not flatten_single_point:
            point_dir.mkdir()
        manifest.save(point_dir / "scenario_manifest.json")
        packet_outcomes_path = point_dir / "packet_outcomes.jsonl"
        search_diagnostics_path = point_dir / "search_diagnostics.jsonl"
        delay_writer = None
        with ExitStack() as stack:
            outcome_writer = stack.enter_context(
                PacketOutcomeJsonlWriter(packet_outcomes_path)
            )
            search_writer = (
                stack.enter_context(
                    SearchDiagnosticsJsonlWriter(search_diagnostics_path)
                )
                if collect_search_diagnostics
                else None
            )
            delay_writer = (
                stack.enter_context(DelayDiagnosticRunWriter(point_dir))
                if collect_delay_diagnostics
                else None
            )
            result = train(
                _evaluation_config(
                    resolved_episodes,
                    point_seconds,
                    context["training_seed"],
                    task_reassignment_trigger_mode,
                    task_reassignment_interval_seconds,
                    routing_mode=routing_mode,
                    source_training_config=(
                        (context.get("checkpoint_metadata") or {}).get("experiment", {}).get("formal_config")
                        or context.get("expected_training_config")
                    ),
                    run_directory=point_dir,
                ),
                scenario_manifest=manifest,
                method_spec=method,
                evaluation=True,
                formal_evaluation=True,
                checkpoint_dir=context["checkpoint"],
                expected_checkpoint_episodes=(
                    context["checkpoint_episode"] if checkpoint_required else None
                ),
                expected_checkpoint_formal_config=(
                    context["expected_training_config"]
                ),
                expected_checkpoint_training_manifest=context.get(
                    "training_manifest"
                ),
                evaluation_overrides=point.get("overrides"),
                trajectory_snapshot_times=point.get("snapshot_times_seconds"),
                trajectory_target_uav_id=(
                    int(target_uav_id)
                    if definition["kind"] == "trajectory"
                    else None
                ),
                packet_outcome_sink=outcome_writer.write_episode,
                collect_routing_q_score_diagnostics=(
                    method.routing == "safe_ddqn"
                ),
                search_diagnostics_sink=(
                    search_writer.write if search_writer is not None else None
                ),
                collect_sr_speed_diagnostics=sr_speed_suite,
                collect_delay_diagnostics=collect_delay_diagnostics,
                delay_diagnostic_sink=(
                    delay_writer.write_episode if delay_writer is not None else None
                ),
                llm_artifact_dir=(
                    context["run_dir"] / "llm_artifact"
                    if method.llm_enabled
                    else None
                ),
                potential_artifact_dir=(
                    context["run_dir"] / "potential_artifact"
                    if method.potential_enabled
                    else None
                ),
                llm_worker_timeout=float(
                    (context.get("resolved") or {}).get(
                        "llm_worker_timeout_seconds", 60.0
                    )
                ),
                llm_explorer_model=(
                    (context.get("resolved") or {}).get("llm_explorer") or {}
                ).get("model", "gpt-4o-mini"),
                llm_explorer_timeout=float(
                    (
                        (context.get("resolved") or {}).get("llm_explorer")
                        or {}
                    ).get("request_timeout_seconds", 60.0)
                ),
                # Evaluation controllers stay offline and return disabled
                # guidance; this flag must never mirror a training run's
                # live/mock client configuration.
                llm_explorer_mock=False,
                routing_loop_diagnostics=routing_loop_diagnostics,
                mutual_next_hop_guard=mutual_next_hop_guard,
            )
        episode_strategy_fields = {
            "mutual_next_hop_guard_enabled": bool(mutual_next_hop_guard),
            "task_reassignment_trigger_mode": task_reassignment_trigger_mode,
            "task_reassignment_interval_seconds": (
                task_reassignment_interval_seconds
            ),
            "evaluation_routing_strategy_version": evaluation_routing_strategy[
                "strategy_version"
            ],
            "evaluation_routing_strategy_fingerprint": evaluation_routing_strategy[
                "strategy_fingerprint"
            ],
            "evaluation_routing_strategy_scope": evaluation_routing_strategy[
                "scope"
            ],
        }
        for episode_row in result["episode_metrics"]:
            for field, expected in episode_strategy_fields.items():
                actual = episode_row.get(field, expected)
                if actual != expected:
                    raise AssertionError(
                        f"episode evaluation strategy field disagrees: {field}"
                    )
                episode_row[field] = expected
        diagnostic_outputs = write_packet_routing_diagnostic_artifacts(
            point_dir,
            outcome_writer.routing_diagnostics(),
        )
        delay_diagnostic_outputs = (
            delay_writer.output_paths() if delay_writer is not None else {}
        )
        routing_q_score_outputs = _write_routing_q_score_outputs(
            point_dir, method, result
        )
        sr_speed_summary = None
        sr_speed_outputs = {}
        if sr_speed_suite:
            sr_speed_summary, sr_speed_outputs = write_sr_speed_diagnostic_artifacts(
                point_dir,
                result["sr_movement_diagnostics"],
                result["sr_movement_episode_summaries"],
                result["dual_task_service_diagnostics"],
            )
        if fixed_num_gt is not None and any(
            int(row["num_GT"]) != int(fixed_num_gt)
            for row in result["episode_metrics"]
        ):
            raise RuntimeError(
                "evaluation episode actual RoI count differs from the selected value"
            )
        if outcome_writer.episode_count != resolved_episodes:
            raise RuntimeError(
                "paper packet outcome stream episode count mismatch: "
                f"written={outcome_writer.episode_count}, "
                f"expected={resolved_episodes}"
            )
        if search_writer is not None and search_writer.row_count != (
            resolved_episodes * point_seconds
        ):
            raise RuntimeError(
                "Search diagnostic interval count mismatch: "
                f"written={search_writer.row_count}, "
                f"expected={resolved_episodes * point_seconds}"
            )
        run_metadata = {
            **result["run_metadata"],
            **training_run_status_metadata,
            "evaluation_runtime_provenance": {
                **(
                    result["run_metadata"].get(
                        "evaluation_runtime_provenance"
                    )
                    or {}
                ),
                **training_run_status_metadata,
                "checkpoint_episode": context["checkpoint_episode"],
            },
            "semantic_suite": suite,
            "paper_sweep_point": point,
            "evaluation_communication_resources": (
                {
                    "total_communication_bandwidth_hz": point[
                        "total_communication_bandwidth_hz"
                    ],
                    "total_communication_bandwidth_mhz": point[
                        "total_communication_bandwidth_mhz"
                    ],
                    "sr_tx_power_dbm": point["sr_tx_power_dbm"],
                    "uav_tx_power_dbm": point["uav_tx_power_dbm"],
                }
                if resource_suite
                else None
            ),
            "evaluation_sr_speed": (
                {
                    "scenario_manifest_base_speed_mps": result["run_metadata"][
                        "scenario_sr_base_speed_mps"
                    ],
                    "effective_speed_mps": point["sr_speed_mps"],
                    "source_manifest_hash": manifest.content_hash,
                    "source_manifest_unchanged": True,
                    "diagnostic_schema_version": SR_SPEED_DIAGNOSTIC_SCHEMA_VERSION,
                    "dual_task_sampling": DUAL_TASK_SAMPLING,
                }
                if sr_speed_suite
                else None
            ),
            "git_sha": git_sha,
            "training_run_id": context["training_run_id"],
            "training_run_directory": (
                str(context["run_dir"]) if context["run_dir"] else None
            ),
            "training_total_episodes": context["training_total_episodes"],
            "checkpoint_required": checkpoint_required,
            "checkpoint_episode": context["checkpoint_episode"],
            "checkpoint_path": (
                str(context["checkpoint"]) if checkpoint_required else None
            ),
            "evaluation_invariants": result["evaluation_invariants"],
            "evaluation_state_fingerprints": result[
                "evaluation_state_fingerprints"
            ],
            "roi_count": (
                int(fixed_num_gt) if fixed_num_gt is not None else None
            ),
            "evaluation_episode_count": resolved_episodes,
            "episode_seconds": point_seconds,
            "training_episode_horizon_s": int(PRODUCTION_EPISODE_HORIZON_SECONDS),
            "evaluation_episode_horizon_s": point_seconds,
            "evaluation_config_fingerprint": evaluation_config_fingerprint,
            "evaluation_routing_strategy": evaluation_routing_strategy,
            "mutual_next_hop_guard_enabled": bool(mutual_next_hop_guard),
            "evaluation_routing_strategy_version": evaluation_routing_strategy[
                "strategy_version"
            ],
            "evaluation_routing_strategy_fingerprint": evaluation_routing_strategy[
                "strategy_fingerprint"
            ],
            "evaluation_routing_strategy_scope": evaluation_routing_strategy[
                "scope"
            ],
            "delay_diagnostics_enabled": bool(collect_delay_diagnostics),
            "delay_diagnostic_schema_version": (
                DELAY_DIAGNOSTIC_SCHEMA_VERSION
                if collect_delay_diagnostics
                else None
            ),
            "delay_diagnostic_outputs": {
                key: str(value)
                for key, value in delay_diagnostic_outputs.items()
            },
            **deployment_provenance,
            **(
                {
                    "search_diagnostics_enabled": True,
                    "search_diagnostics_schema_version": (
                        SEARCH_DIAGNOSTICS_SCHEMA_VERSION
                    ),
                    "search_diagnostics_indexing": SEARCH_DIAGNOSTICS_INDEXING,
                    "search_diagnostics_jsonl": str(
                        search_diagnostics_path.resolve()
                    ),
                }
                if collect_search_diagnostics
                else {}
            ),
            "manifest_seed": int(manifest.manifest_seed),
            "manifest_hash": manifest.content_hash,
            "scenario_ids": list(result["scenario_ids"]),
            "formal_checkpoint_episode": FORMAL_CHECKPOINT_EPISODE,
            "is_formal_checkpoint": is_formal_checkpoint,
            "evaluation_purpose": evaluation_purpose,
            "point_evaluation_purpose": point.get(
                "point_evaluation_purpose", evaluation_purpose
            ),
            **{
                field: context.get(field)
                for field in CHECKPOINT_HORIZON_COMPATIBILITY_FIELDS
            },
            "scenario_manifest": str((point_dir / "scenario_manifest.json").resolve()),
        }
        outputs = write_evaluation_outputs(
            point_dir,
            result["episode_metrics"],
            run_metadata,
            episode_context_columns=(
                "mutual_next_hop_guard_enabled",
                "task_reassignment_trigger_mode",
                "task_reassignment_interval_seconds",
                "evaluation_routing_strategy_version",
                "evaluation_routing_strategy_fingerprint",
                "evaluation_routing_strategy_scope",
            ) + (
                (
                    "episode_horizon_seconds",
                    "movement_transition_count",
                    "routing_slot_count",
                    "packet_injection_cutoff_seconds",
                    "discovered_roi_count",
                    "roi_discovery_ratio",
                    "all_rois_discovered",
                    "all_rois_discovered_time_s",
                    "first_discovery_time_by_roi_s",
                    "terminal_coverage_ratio",
                )
                if suite == "environment_size"
                else (
                    "episode_horizon_seconds",
                    "total_communication_bandwidth_hz",
                    "total_communication_bandwidth_mhz",
                    "sr_tx_power_dbm",
                    "uav_tx_power_dbm",
                )
                if resource_suite
                else (
                    "episode_horizon_seconds",
                    "sr_speed_mps",
                    "sr_movement_diagnostics",
                    "dual_task_service_diagnostics",
                )
                if sr_speed_suite
                else ()
            ),
        )
        outputs["packet_outcomes_jsonl"] = packet_outcomes_path.resolve()
        if collect_search_diagnostics:
            outputs["search_diagnostics_jsonl"] = search_diagnostics_path.resolve()
        outputs.update(diagnostic_outputs)
        outputs.update(delay_diagnostic_outputs)
        outputs.update(routing_q_score_outputs)
        outputs.update(sr_speed_outputs)
        trajectories = [
            {
                **artifact,
                "semantic_suite": suite,
                "method_id": method.method_id,
                "method_spec": method.to_dict(),
                "git_sha": git_sha,
            }
            for artifact in result["trajectory_artifacts"]
        ]
        if trajectories:
            _write_json(point_dir / "trajectory_artifacts.json", trajectories)
        aggregates = aggregate_paper_point_metrics(
            method.method_id,
            suite,
            {
                **point,
                **(
                    {
                        "sr_movement_summary": sr_speed_summary["sr_movement"],
                        "dual_task_service_summary": sr_speed_summary[
                            "dual_task_service"
                        ],
                    }
                    if sr_speed_summary is not None
                    else {}
                ),
                "evaluation_config_fingerprint": evaluation_config_fingerprint,
                "mutual_next_hop_guard_enabled": bool(mutual_next_hop_guard),
                "task_reassignment_trigger_mode": task_reassignment_trigger_mode,
                "task_reassignment_interval_seconds": (
                    task_reassignment_interval_seconds
                ),
                "evaluation_routing_strategy_version": evaluation_routing_strategy[
                    "strategy_version"
                ],
                "evaluation_routing_strategy_fingerprint": evaluation_routing_strategy[
                    "strategy_fingerprint"
                ],
                "evaluation_routing_strategy_scope": evaluation_routing_strategy[
                    "scope"
                ],
                "delay_diagnostics_enabled": bool(collect_delay_diagnostics),
                "delay_diagnostic_schema_version": (
                    DELAY_DIAGNOSTIC_SCHEMA_VERSION
                    if collect_delay_diagnostics
                    else None
                ),
                "checkpoint_episode": context["checkpoint_episode"],
                "checkpoint_path": (
                    str(context["checkpoint"]) if checkpoint_required else None
                ),
                "training_run_directory": (
                    str(context["run_dir"]) if context["run_dir"] else None
                ),
                "manifest_seed": int(manifest.manifest_seed),
                "manifest_hash": manifest.content_hash,
                "episode_seconds": point_seconds,
                "git_sha": git_sha,
            },
            result["episode_metrics"],
        )
        validate_canonical_aggregate_rows(
            aggregates,
            method.method_id,
            point["point_id"],
            suite=suite,
            suite_contract_version=(
                ENVIRONMENT_SIZE_AGGREGATE_CONTRACT_VERSION
                if suite == "environment_size"
                else None
            ),
        )
        llm_artifact_id = (
            result["llm_artifact_identity"]["artifact_content_sha256"]
            if method.llm_enabled
            else None
        )
        potential_artifact_id = (
            result["potential_artifact_identity"]["artifact_content_sha256"]
            if method.potential_enabled
            else None
        )
        if llm_artifact_id is not None:
            for aggregate in aggregates:
                aggregate["llm_artifact_id"] = llm_artifact_id
        if potential_artifact_id is not None:
            for aggregate in aggregates:
                aggregate["potential_artifact_id"] = potential_artifact_id
        _write_json(point_dir / "aggregated_plot_data.json", aggregates)
        _write_csv(point_dir / "aggregated_plot_data.csv", aggregates)
        all_aggregates.extend(aggregates)
        point_results.append(
            {
                **point,
                "scenario_manifest_path": str(
                    (point_dir / "scenario_manifest.json").resolve()
                ),
                "scenario_manifest_hash": manifest.content_hash,
                "manifest_hash": manifest.content_hash,
                "scenario_ids": list(result["scenario_ids"]),
                "evaluation_episode_count": resolved_episodes,
                "evaluation_horizon_seconds": point_seconds,
                "evaluation_episode_horizon_s": point_seconds,
                "training_episode_horizon_s": int(PRODUCTION_EPISODE_HORIZON_SECONDS),
                "evaluation_config_fingerprint": evaluation_config_fingerprint,
                "evaluation_routing_strategy": evaluation_routing_strategy,
                "mutual_next_hop_guard_enabled": bool(mutual_next_hop_guard),
                "task_reassignment_trigger_mode": task_reassignment_trigger_mode,
                "task_reassignment_interval_seconds": (
                    task_reassignment_interval_seconds
                ),
                "evaluation_routing_strategy_version": evaluation_routing_strategy[
                    "strategy_version"
                ],
                "evaluation_routing_strategy_fingerprint": evaluation_routing_strategy[
                    "strategy_fingerprint"
                ],
                "evaluation_routing_strategy_scope": evaluation_routing_strategy[
                    "scope"
                ],
                **(
                    {"llm_artifact_id": llm_artifact_id}
                    if llm_artifact_id is not None
                    else {}
                ),
                **(
                    {"potential_artifact_id": potential_artifact_id}
                    if potential_artifact_id is not None
                    else {}
                ),
                **deployment_provenance,
                **(
                    {
                        "search_diagnostics_enabled": True,
                        "search_diagnostics_schema_version": (
                            SEARCH_DIAGNOSTICS_SCHEMA_VERSION
                        ),
                        "search_diagnostics_indexing": SEARCH_DIAGNOSTICS_INDEXING,
                        "search_diagnostics_jsonl": str(
                            search_diagnostics_path.resolve()
                        ),
                        "search_diagnostics_row_count": search_writer.row_count,
                    }
                    if collect_search_diagnostics
                    else {}
                ),
                "evaluation_seed": context["training_seed"],
                "manifest_seed": manifest.manifest_seed,
                "num_uav": NUM_UAV,
                "collect_packet_outcomes": False,
                "packet_outcome_artifact_mode": PACKET_OUTCOME_MODE_STREAMING,
                "packet_outcome_artifact_schema_version": (
                    PACKET_OUTCOME_ARTIFACT_SCHEMA_VERSION
                ),
                "packet_outcome_streamed_episode_count": (
                    outcome_writer.episode_count
                ),
                "packet_routing_diagnostic_contract_version": (
                    PACKET_ROUTING_DIAGNOSTIC_CONTRACT_VERSION
                ),
                "routing_q_score_diagnostics_enabled": (
                    method.routing == "safe_ddqn"
                ),
                "routing_q_score_diagnostic_contract_version": (
                    ROUTING_Q_SCORE_DIAGNOSTIC_CONTRACT_VERSION
                    if method.routing == "safe_ddqn"
                    else None
                ),
                "resolved_overrides": result["run_metadata"].get(
                    "evaluation_overrides"
                ),
                "checkpoint_required": checkpoint_required,
                "training_run_id": context["training_run_id"],
                "training_run_directory": (
                    str(context["run_dir"]) if context["run_dir"] else None
                ),
                "training_total_episodes": context[
                    "training_total_episodes"
                ],
                "checkpoint_episode": context["checkpoint_episode"],
                **training_run_status_metadata,
                "checkpoint_path": (
                    str(context["checkpoint"]) if checkpoint_required else None
                ),
                "sr_speed_diagnostic_summary": sr_speed_summary,
                "evaluation_invariants": result["evaluation_invariants"],
                "evaluation_state_fingerprints": result[
                    "evaluation_state_fingerprints"
                ],
                "roi_count": (
                    int(fixed_num_gt) if fixed_num_gt is not None else None
                ),
                "episode_seconds": point_seconds,
                "formal_checkpoint_episode": FORMAL_CHECKPOINT_EPISODE,
                "is_formal_checkpoint": is_formal_checkpoint,
                "evaluation_purpose": evaluation_purpose,
                "point_evaluation_purpose": point.get(
                    "point_evaluation_purpose", evaluation_purpose
                ),
                "training_environment_width_m": result["run_metadata"][
                    "training_environment_width_m"
                ],
                "training_environment_height_m": result["run_metadata"][
                    "training_environment_height_m"
                ],
                "evaluation_environment_width_m": result["run_metadata"][
                    "evaluation_environment_width_m"
                ],
                "evaluation_environment_height_m": result["run_metadata"][
                    "evaluation_environment_height_m"
                ],
                "zero_shot_environment_shift": result["run_metadata"][
                    "zero_shot_environment_shift"
                ],
                "environment_shift_type": result["run_metadata"][
                    "environment_shift_type"
                ],
                "new_training_started": False,
                "environment_size_observed_by_policy": False,
                "coordinate_normalization": result["run_metadata"][
                    "coordinate_normalization"
                ],
                **{
                    field: context.get(field)
                    for field in CHECKPOINT_HORIZON_COMPATIBILITY_FIELDS
                },
                **{
                    field: run_metadata.get(field)
                    for field in (
                        *CHECKPOINT_PROVENANCE_FIELDS,
                        *EVALUATION_PROVENANCE_FIELDS,
                    )
                },
                "output_directory": str(point_dir.resolve()),
                "outputs": {key: str(value) for key, value in outputs.items()},
                "aggregated_plot_data": str(
                    (point_dir / "aggregated_plot_data.json").resolve()
                ),
            }
        )
    _write_json(output_dir / "aggregated_plot_data.json", all_aggregates)
    _write_csv(output_dir / "aggregated_plot_data.csv", all_aggregates)
    method_contracts = comparison_method_configuration(method, {"routing_mode": routing_mode})
    metadata = {
        "aggregate_schema_version": PAPER_AGGREGATE_SCHEMA_VERSION,
        "routing_mode": routing_mode,
        **(
            {
                "suite_aggregate_contract_version": (
                    ENVIRONMENT_SIZE_AGGREGATE_CONTRACT_VERSION
                )
            }
            if suite == "environment_size"
            else {}
        ),
        **{
            field: method_contracts[field]
            for field in (
                "packet_qos_contract_version",
                "fov_packet_generation_contract_version",
                "timely_useful_goodput_contract_version",
                "gs_gateway_contract_version",
                "permanent_gs_gateway_uav_id",
                "packet_routing_causality_contract_version",
                "routing_reward_contract_version",
                "qos_aggregate_contract_version",
            )
        },
        "semantic_suite": suite,
        "formal_evaluation": True,
        "packet_deadline_policy": PACKET_DEADLINE_POLICY_CONTINUE,
        "packet_delivery_accounting_schema_version": (
            "complete-gs-delivery-timely-late-useful-bits-v1"
        ),
        "primary_energy_efficiency_definition": (
            "(timely useful bits + late complete useful bits) / UAV movement energy"
        ),
        "timely_energy_efficiency_definition": (
            "timely useful bits / UAV movement energy"
        ),
        "method_id": method.method_id,
        "method_spec": method.to_dict(),
        "evaluation_routing_strategy": evaluation_routing_strategy,
        "mutual_next_hop_guard": evaluation_routing_strategy,
        "mutual_next_hop_guard_enabled": bool(mutual_next_hop_guard),
        "task_reassignment_trigger_mode": task_reassignment_trigger_mode,
        "task_reassignment_interval_seconds": (
            task_reassignment_interval_seconds
        ),
        "evaluation_routing_strategy_version": evaluation_routing_strategy[
            "strategy_version"
        ],
        "evaluation_routing_strategy_fingerprint": evaluation_routing_strategy[
            "strategy_fingerprint"
        ],
        "evaluation_routing_strategy_scope": evaluation_routing_strategy[
            "scope"
        ],
        "training_run": str(context["run_dir"]) if context["run_dir"] else None,
        "training_run_id": context["training_run_id"],
        "training_run_directory": (
            str(context["run_dir"]) if context["run_dir"] else None
        ),
        "training_total_episodes": context["training_total_episodes"],
        "checkpoint_required": checkpoint_required,
        "checkpoint_path": str(context["checkpoint"]) if context["checkpoint"] else None,
        "checkpoint_episode": context["checkpoint_episode"],
        **training_run_status_metadata,
        "formal_checkpoint_episode": FORMAL_CHECKPOINT_EPISODE,
        "is_formal_checkpoint": is_formal_checkpoint,
        "evaluation_purpose": evaluation_purpose,
        **{
            field: context.get(field)
            for field in CHECKPOINT_HORIZON_COMPATIBILITY_FIELDS
        },
        **{
            field: point_results[0].get(field) if point_results else None
            for field in (
                *CHECKPOINT_PROVENANCE_FIELDS,
                *EVALUATION_PROVENANCE_FIELDS,
            )
        },
        "formal_training_config": context["expected_training_config"],
        "no_checkpoint_reason": (
            None
            if checkpoint_required
            else "pure-random movement and routing have no neural checkpoint state"
        ),
        "training_seed": context["training_seed"] if checkpoint_required else None,
        "evaluation_seed": context["training_seed"],
        "manifest_seed": requested_manifest_seed,
        "evaluation_episodes_per_point": resolved_episodes,
        "communication_resource_sweep": (
            {
                "swept_parameter": points[0]["swept_parameter"],
                "swept_parameter_unit": points[0]["swept_parameter_unit"],
                "values": [
                    point["swept_parameter_value"] for point in points
                ],
                "fixed_roi_count": int(points[0]["fixed_num_gt"]),
                "same_manifest_across_points": len(
                    {result["manifest_hash"] for result in point_results}
                )
                == 1,
            }
            if resource_suite
            else None
        ),
        "sr_speed_sweep": (
            {
                "speed_unit": "m/s",
                "speeds_mps": list(
                    dict.fromkeys(float(point["sr_speed_mps"]) for point in points)
                ),
                "roi_counts": list(
                    dict.fromkeys(int(point["fixed_num_gt"]) for point in points)
                ),
                "cartesian_point_count": len(points),
                "same_manifest_within_each_roi": all(
                    len(
                        {
                            result["manifest_hash"]
                            for result in point_results
                            if int(result["fixed_num_gt"]) == int(roi_count)
                        }
                    )
                    == 1
                    for roi_count in {
                        int(point["fixed_num_gt"]) for point in points
                    }
                ),
                "source_manifests_modified": False,
                "diagnostic_schema_version": SR_SPEED_DIAGNOSTIC_SCHEMA_VERSION,
                "dual_task_time_unit": "UAV-seconds",
                "dual_task_sampling": DUAL_TASK_SAMPLING,
            }
            if sr_speed_suite
            else None
        ),
        **(
            {
                "deadline_sweep": {
                    "simulation_values_seconds": [
                        float(point["simulation_value_seconds"])
                        for point in points
                        if point["swept_task"] == "COM"
                    ],
                    "display_values_milliseconds": [
                        float(point["x_value"])
                        for point in points
                        if point["swept_task"] == "COM"
                    ],
                    "simulation_unit": "seconds",
                    "display_unit": "ms",
                    "packet_injection_cutoff_seconds": float(
                        points[0]["overrides"][
                            "packet_injection_cutoff_seconds"
                        ]
                    ),
                }
            }
            if definition["kind"] == "deadline"
            else {}
        ),
        **(
            {
                "search_diagnostics_enabled": True,
                "search_diagnostics_schema_version": (
                    SEARCH_DIAGNOSTICS_SCHEMA_VERSION
                ),
                "search_diagnostics_indexing": SEARCH_DIAGNOSTICS_INDEXING,
            }
            if collect_search_diagnostics
            else {}
        ),
        "evaluation_horizon_seconds": (
            selected_episode_horizons[0]
            if selected_episode_horizons is not None and len(selected_episode_horizons) == 1
            else None
        ),
        "evaluation_episode_horizons_s": (
            list(selected_episode_horizons)
            if selected_episode_horizons is not None
            else None
        ),
        "training_episode_horizon_s": int(PRODUCTION_EPISODE_HORIZON_SECONDS),
        "remaining_time_normalization": "current_evaluation_episode_horizon",
        "episode_horizon_seconds_observed_by_policy": False,
        "collect_packet_outcomes": False,
        "packet_outcome_artifact_mode": PACKET_OUTCOME_MODE_STREAMING,
        "packet_outcome_artifact_schema_version": (
            PACKET_OUTCOME_ARTIFACT_SCHEMA_VERSION
        ),
        "packet_routing_diagnostic_contract_version": (
            PACKET_ROUTING_DIAGNOSTIC_CONTRACT_VERSION
        ),
        **PACKET_ROUTING_DIAGNOSTIC_DEFINITIONS,
        "routing_q_score_diagnostics_enabled": (
            method.routing == "safe_ddqn"
        ),
        "routing_q_score_diagnostic_contract_version": (
            ROUTING_Q_SCORE_DIAGNOSTIC_CONTRACT_VERSION
            if method.routing == "safe_ddqn"
            else None
        ),
        **{
            field: definition if method.routing == "safe_ddqn" else None
            for field, definition in ROUTING_Q_SCORE_DIAGNOSTIC_DEFINITIONS.items()
        },
        "target_uav_id": int(target_uav_id) if target_uav_id is not None else None,
        "git_sha": git_sha,
        "visual_sensing_contract_version": VISUAL_SENSING_CONTRACT_VERSION,
        "visual_sensing_configuration": visual_sensing_metadata(),
        "new_training_started": False,
        "training_environment_width_m": int(ENVIRONMENT_WIDTH_M),
        "training_environment_height_m": int(ENVIRONMENT_HEIGHT_M),
        "evaluation_environment_sizes_m": (
            list(selected_environment_sizes)
            if selected_environment_sizes is not None
            else None
        ),
        "environment_size_uav_deployments": (
            [
                {
                    "environment_size_m": int(point["environment_size_m"]),
                    **{
                        key: value
                        for key, value in point.items()
                        if key
                        in {
                            "initial_uav_deployment_strategy",
                            "canonical_environment_size_m",
                            "initial_uav_xy_scale",
                            "initial_uav_positions_xyz_m",
                            "initial_topology_connected",
                            "initial_gateway_distance_m",
                            "initial_uav_deployment_source",
                        }
                    },
                }
                for point in point_results
            ]
            if suite == "environment_size"
            else None
        ),
        **(
            {
                "contains_zero_shot_environment_shift": any(
                    int(size) != int(ENVIRONMENT_WIDTH_M)
                    for size in selected_environment_sizes
                ),
                "contains_zero_shot_horizon_shift": any(
                    int(horizon) != int(PRODUCTION_EPISODE_HORIZON_SECONDS)
                    for horizon in selected_episode_horizons
                ),
                "environment_size_horizon_cartesian_point_count": (
                    len(selected_environment_sizes) * len(selected_episode_horizons)
                ),
                "environment_size_horizon_total_episode_count": (
                    len(selected_environment_sizes)
                    * len(selected_episode_horizons)
                    * resolved_episodes
                ),
            }
            if selected_environment_sizes is not None
            else {
                "zero_shot_environment_shift": False,
                "environment_shift_type": None,
            }
        ),
        "environment_size_observed_by_policy": False,
        "coordinate_normalization": "current_environment_width_height",
        "aggregation": {
            "delay": "sum delivered E2E delay / sum delivered packets",
            "violation_probability": (
                "task diagnostics and ALL each pool raw canonical violations / "
                "raw eligible packets across episodes; ALL pools FOV+COM"
            ),
            "energy_efficiency": (
                "per-seed sum complete useful Mbit (timely plus late) / "
                "sum mobility J; "
                "zero denominator is missing; valid seed values are equally weighted"
            ),
            **(
                {
                    "timely_throughput": (
                        "per-seed sum total timely useful bits / 1000 / sum "
                        "actual episode horizon seconds; valid seed values are "
                        "equally weighted"
                    ),
                    "mobility_energy": (
                        "per-seed sum mobility J / episode count; valid seed "
                        "values are equally weighted"
                    ),
                    "roi_discovery": (
                        "per-seed arithmetic mean of terminal found_GT_ratio; "
                        "valid seed values are equally weighted"
                    ),
                    "terminal_coverage": (
                        "per-seed arithmetic mean of terminal coverage; valid "
                        "seed values are equally weighted"
                    ),
                }
                if suite == "environment_size"
                else {}
            ),
            "fov_coverage_snapshot_timing": "packet generation/capture time",
            "zero_delivered_delay": "null with missing=true",
        },
        "points": point_results,
    }
    _write_json(output_dir / "paper_evaluation_metadata.json", metadata)
    return {"output_directory": str(output_dir), **metadata}
