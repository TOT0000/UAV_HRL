"""Train, exactly resume, or evaluate one registered trajectory method."""

from __future__ import annotations
from episode_rate_config import (
    add_episode_rate_arguments, episode_rate_overrides,
    validate_episode_rate_normal_resume,
)

import argparse
from dataclasses import fields
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

import numpy as np
from routing_modes import (
    DEFAULT_ROUTING_MODE, ROUTING_MODES, normalize_routing_mode,
    resolve_routing_guard, restore_resume_routing_mode, saved_routing_mode,
)

from centralized_movement import JOINT_ACTION_DIM, MOVEMENT_STATE_DIM
from movement_ablation import (
    MOVEMENT_ABLATION_PRESETS,
    MOVEMENT_START_FIELDS,
    movement_ablation_provenance,
    movement_training_contract_metadata,
    resolve_movement_ablation_options,
)
from movement_control import (
    MOVEMENT_CONTROL_FIELDS, normalize_movement_control_config,
)
from com_capacity_calibration import load_com_capacity_reference
from evaluation_metrics import write_evaluation_outputs
from experiment_config import (
    FORMAL_EXPERIMENT_DEFAULTS,
    FORMAL_CHECKPOINT_EPISODE,
    DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
    METHOD_REGISTRY,
    MethodSpec,
    ROI_COUNT_MAX,
    ROI_COUNT_MIN,
    ROUTING_WARMUP_TRANSITIONS,
    TASK_REASSIGNMENT_TRIGGER_MODES,
    TASK_REASSIGNMENT_TRIGGER_NEW_ROI_PERIODIC,
    TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE,
    TD3_DELAY_COST_ETA,
    TD3_DELAY_COST_SCALE_PACKETS,
    effective_training_config,
    exploration_schedule_configuration,
    comparison_method_configuration,
    movement_agent_configuration,
    routing_agent_configuration,
    normalize_task_reassignment_interval_seconds,
    normalize_task_reassignment_trigger_mode,
)
from experiment_paths import run_state_for_exception, write_run_status
from HRL_task_aware import (
    REWARD_STEP_RECORD_SCHEMA_VERSION,
    ROUTING_STATE_DIM,
    TrainingConfig,
    formal_training_config,
    train,
)
from observation_strategy import masked_observation_metadata
from resume_recovery import (
    execute_resume_reconciliation,
    plan_resume_reconciliation,
)
from scenario_manifest import (
    ScenarioManifest,
    append_training_manifest_segment,
    extend_training_manifest,
    generate_manifest,
    initial_training_manifest_segments,
    resolve_training_manifest,
    resolve_training_manifest_segment,
    resolve_training_manifest_segments_from_metadata,
    validate_manifest_initial_topologies,
    validate_training_manifest_segments,
)
from training_checkpoint import (
    inspect_full_resume_checkpoint,
    inspect_model_checkpoint,
)
from training_history import (
    preflight_resume_training_history,
    training_history_identity,
)
from rnd_exploration import RNDConfig, is_rnd_method
from llm_runtime import (
    artifact_identity,
    copy_approved_artifact,
    llm_checkpoint_path_preflight,
    load_run_artifact,
)
from llm_potential import (
    artifact_identity as potential_artifact_identity,
    copy_potential_artifact,
    load_run_artifact as load_potential_run_artifact,
)
from llm_explorer import (
    LLM_EXPLORER_CASE_VERSION,
    LLM_EXPLORER_GUIDANCE_MAX_OUTPUT_TOKENS,
    LLM_EXPLORER_SUMMARY_VERSION,
    LLM_EXPLORER_VERSION,
    first_gen_resume_protocol_upgrade,
    first_gen_cache_version,
    first_gen_output_protocol,
    first_gen_prompt_version,
    llm_explorer_path_preflight,
)
from llm_explorer_v3 import (
    LLM_EXPLORER_V3_ANNEAL_END_EPISODE,
    LLM_EXPLORER_V3_CASE_VERSION,
    LLM_EXPLORER_V3_GUIDANCE_CONTEXT_VERSION,
    LLM_EXPLORER_V3_MAX_INPUT_TOKENS,
    LLM_EXPLORER_V3_PROMPT_VERSION,
    LLM_EXPLORER_V3_SUMMARY_VERSION,
    LLM_EXPLORER_V3_VERSION,
)
from llm_explorer_td3_only import (
    LLM_EXPLORER_TD3_ONLY_ANNEAL_END_EPISODE,
    LLM_EXPLORER_TD3_ONLY_CASE_VERSION,
    LLM_EXPLORER_TD3_ONLY_GUIDANCE_CONTEXT_VERSION,
    LLM_EXPLORER_TD3_ONLY_MAX_INPUT_TOKENS,
    LLM_EXPLORER_TD3_ONLY_PROMPT_VERSION,
    LLM_EXPLORER_TD3_ONLY_SUMMARY_VERSION,
    LLM_EXPLORER_TD3_ONLY_VERSION,
)
from llm_state_rule_explorer import (
    LLM_STATE_RULE_CACHE_VERSION,
    LLM_STATE_RULE_PROMPT_VERSION,
    LLM_STATE_RULE_SUMMARY_VERSION,
    LLM_STATE_RULE_VERSION,
)
from llm_explorer_state_rule import (
    STATE_RULE_FEATURE_CATALOG_VERSION,
    STATE_RULE_LANGUAGE_VERSION,
    STATE_RULE_SCHEMA_VERSION,
)


TRAINING_HISTORY_MANIFEST_HASH_SEMANTICS = (
    "legacy_alias_of_training_history_identity_manifest_hash_not_active_manifest"
)
TRAINING_MANIFEST_SEGMENTS_SEMANTICS = (
    "unique_episode_to_active_training_manifest_mapping"
)
TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION = (
    "uav-hrl-task-reassignment-events-v1"
)
TASK_REASSIGNMENT_EVENT_FILENAME = "task_reassignment_events.jsonl"
MOVEMENT_PERFORMANCE_HISTORY_SCHEMA_VERSION = (
    "uav-hrl-movement-performance-history-v1-td3-delay-cost"
)
MOVEMENT_PERFORMANCE_HISTORY_FILENAME = "movement_performance_history.jsonl"


def _explorer_schema_version(method):
    return (
        LLM_STATE_RULE_VERSION
        if method.llm_explorer_state_rule_enabled
        else LLM_EXPLORER_TD3_ONLY_VERSION
        if method.llm_explorer_td3_only_enabled
        else LLM_EXPLORER_V3_VERSION
        if method.llm_explorer_v3_enabled
        else LLM_EXPLORER_VERSION
    )


def _explorer_preflight_options(method):
    options = {
        "artifact_directory": (
            "llm_rule"
            if method.llm_explorer_state_rule_enabled
            else "llm_explorer_td3_only"
            if method.llm_explorer_td3_only_enabled
            else "llm_explorer_v3"
            if method.llm_explorer_v3_enabled
            else "llm_explorer"
        ),
        "named_routing": bool(
            method.llm_explorer_v3_enabled
            or method.method_id
            == "td3_dinkelbach_llm_explorer_wo_c10_penalty"
        ),
        "td3_only": bool(method.llm_explorer_td3_only_enabled),
    }
    if method.llm_explorer_state_rule_enabled:
        options["state_rule"] = True
    return options


def _git_short_sha() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _create_unique_leaf(parent, prefix):
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for attempt in range(100):
        suffix = "" if attempt == 0 else f"-{attempt:02d}"
        candidate = parent / f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}{suffix}"
        try:
            candidate.mkdir(exist_ok=False)
            return candidate.resolve()
        except FileExistsError:
            continue
    raise FileExistsError(f"could not allocate a unique directory below {parent}")


def _llm_training_episode_row(row):
    feature_names = list(row.get("llm_feature_names") or ())
    feature_weights = [
        float(value) for value in row.get("llm_feature_reward_weights", ())
    ]
    contributions = [
        float(value) for value in row.get("llm_feature_contribution_sums", [])
    ]
    if len(contributions) != len(feature_names) or len(feature_weights) != len(
        feature_names
    ):
        raise RuntimeError("LLM episode feature metadata lengths are inconsistent")
    extra = float(row.get("llm_weighted_extra_reward_sum", 0.0))
    if not np.isclose(
        sum(contributions), extra, rtol=1e-12, atol=1e-8
    ):
        raise RuntimeError("LLM per-feature contributions do not sum to extra reward")
    base = float(row.get("llm_base_reward_sum", 0.0))
    combined = float(row.get("llm_combined_reward_sum", 0.0))
    beta = float(row["llm_reward_beta"])
    dinkelbach_lambda_used = float(row["dinkelbach_lambda_used"])
    numeric_values = contributions + feature_weights + [
        extra,
        base,
        combined,
        beta,
        dinkelbach_lambda_used,
    ]
    if not all(np.isfinite(value) for value in numeric_values):
        raise RuntimeError("LLM episode reward decomposition contains non-finite values")
    if not np.isclose(base + extra, combined, rtol=1e-12, atol=1e-8):
        raise RuntimeError("LLM base and extra reward do not sum to combined reward")
    return {
        "schema_version": "uav-hrl-llm-training-episode-metrics-v1",
        "episode": int(row["episode"]),
        "method_id": str(row["method_id"]),
        "candidate_artifact_id": row.get("llm_artifact_id"),
        "feature_names": feature_names,
        "feature_reward_weights": feature_weights,
        "feature_contribution_sums": contributions,
        "beta": beta,
        "base_reward_sum": base,
        "extra_reward_sum": extra,
        "combined_reward_sum": combined,
        "timely_mbits": float(row["total_timely_useful_mbits"]),
        "movement_energy_j": float(row["total_mobility_energy_j"]),
        "energy_efficiency_mbit_per_j": float(
            row["energy_efficiency_mbit_per_j"]
        ),
        "roi_count": int(row["num_GT"]),
        "dinkelbach_lambda_used": dinkelbach_lambda_used,
        "exploration": row.get("movement_exploration"),
    }


def _read_llm_training_episode_metrics(path):
    if not Path(path).is_file():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == len(lines) - 1:
                break
            raise RuntimeError(
                f"LLM episode metrics contain an invalid non-tail row at line {index + 1}"
            ) from exc
        if not isinstance(row, dict) or not isinstance(row.get("episode"), int):
            raise RuntimeError("LLM episode metrics contain an invalid row")
        rows.append(row)
    return rows


def _read_task_reassignment_events(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if line_number == len(lines):
                break
            raise RuntimeError(
                "task reassignment events contain invalid non-tail JSON at "
                f"line {line_number}"
            ) from exc
        if (
            not isinstance(row, dict)
            or row.get("schema_version") != TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION
            or not isinstance(row.get("episode"), int)
            or not isinstance(row.get("assignment_invocation"), int)
        ):
            raise RuntimeError("task reassignment events contain an invalid row")
        rows.append(row)
    return rows


def _task_reassignment_event_tail(path):
    """Inspect only the final JSONL record for the sequential append path."""

    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return {"ends_with_newline": True, "last_row": None}
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        end = handle.tell()
        handle.seek(end - 1)
        ends_with_newline = handle.read(1) == b"\n"
        position = end
        chunks = []
        newline_count = 0
        while position > 0 and newline_count < 2:
            size = min(8192, position)
            position -= size
            handle.seek(position)
            chunk = handle.read(size)
            chunks.append(chunk)
            newline_count += chunk.count(b"\n")
        tail = b"".join(reversed(chunks)).rstrip(b"\r\n")
    if not tail:
        return {
            "ends_with_newline": bool(ends_with_newline),
            "last_row": None,
        }
    line = tail.rsplit(b"\n", 1)[-1].rstrip(b"\r")
    try:
        row = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        if ends_with_newline:
            raise RuntimeError(
                "task reassignment events contain an invalid completed tail row"
            )
        row = None
    if row is not None and (
        not isinstance(row, dict)
        or row.get("schema_version")
        != TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION
        or not isinstance(row.get("episode"), int)
        or not isinstance(row.get("assignment_invocation"), int)
    ):
        raise RuntimeError("task reassignment events contain an invalid tail row")
    return {
        "ends_with_newline": bool(ends_with_newline),
        "last_row": row,
    }


def _task_reassignment_event_rows(episode_row):
    episode = int(episode_row["episode"])
    scenario_id = episode_row.get("scenario_id")
    mode = str(episode_row["task_reassignment_trigger_mode"])
    interval_seconds = episode_row.get(
        "task_reassignment_interval_seconds"
    )
    rows = []
    for event_index, event in enumerate(
        episode_row.get("task_assignment_history") or ()
    ):
        triggers = event.get("triggers", [])
        periodic_trigger = next(
            (
                trigger
                for trigger in triggers
                if trigger.get("event") == "fixed_interval_reassignment"
            ),
            None,
        )
        rows.append(
            {
                "schema_version": TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION,
                "episode": episode,
                "scenario_id": scenario_id,
                "task_reassignment_trigger_mode": mode,
                "task_reassignment_interval_seconds": interval_seconds,
                "event_index": int(event_index),
                "assignment_invocation": int(event["invocation"]),
                "time_seconds": float(event["time_seconds"]),
                "scheduled_time_seconds": (
                    float(periodic_trigger["scheduled_time_seconds"])
                    if periodic_trigger is not None
                    else None
                ),
                "triggers": triggers,
                "trigger_reasons": event.get("trigger_reasons", []),
                "performance_windows": event.get("performance_windows"),
                "observed_performance_reasons": event.get(
                    "observed_performance_reasons", []
                ),
                "pair_changes": event.get("pair_changes", []),
                "role_changes": event.get("role_changes", []),
                "discovered_roi_count": int(event["discovered_roi_count"]),
            }
        )
    return rows


def _validate_task_reassignment_event_identities(rows):
    seen = set()
    for row in rows:
        key = (int(row["episode"]), int(row["assignment_invocation"]))
        if key in seen:
            raise RuntimeError(f"duplicate task reassignment event: {key}")
        seen.add(key)


def _replace_task_reassignment_events(path, rows):
    """Atomically replace an exceptional rollback/rerun/recovery result."""

    path = Path(path)
    rows = sorted(
        rows,
        key=lambda row: (int(row["episode"]), int(row["event_index"])),
    )
    _validate_task_reassignment_event_identities(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_task_reassignment_events(run_dir, episode_row):
    """Append a new episode, repairing only reruns or interrupted tails."""

    path = Path(run_dir) / TASK_REASSIGNMENT_EVENT_FILENAME
    episode = int(episode_row["episode"])
    new_rows = _task_reassignment_event_rows(episode_row)
    _validate_task_reassignment_event_identities(new_rows)
    tail = _task_reassignment_event_tail(path)
    last_row = tail["last_row"]
    can_append = (
        tail["ends_with_newline"]
        and (last_row is None or int(last_row["episode"]) < episode)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if can_append:
        if not new_rows:
            return
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(
                "".join(
                    json.dumps(row, ensure_ascii=False, allow_nan=False)
                    + "\n"
                    for row in new_rows
                )
            )
        return

    # A same/earlier episode or an interrupted final line is exceptional.
    # Rebuild once from complete rows, remove every current-episode fragment,
    # then atomically install the canonical episode.
    existing = _read_task_reassignment_events(path)
    retained = [row for row in existing if int(row["episode"]) != episode]
    _replace_task_reassignment_events(path, [*retained, *new_rows])


def _reconcile_task_reassignment_events(run_dir, completed_episode_limit):
    """Drop event rows beyond the selected full-resume checkpoint."""

    path = Path(run_dir) / TASK_REASSIGNMENT_EVENT_FILENAME
    if not path.is_file():
        return
    rows = [
        row
        for row in _read_task_reassignment_events(path)
        if int(row["episode"]) <= int(completed_episode_limit)
    ]
    _replace_task_reassignment_events(path, rows)


def _read_movement_performance_history(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if line_number == len(lines):
                break
            raise RuntimeError(
                "movement performance history contains invalid non-tail JSON"
            ) from exc
        new_summary = isinstance(row, dict) and row.get("schema_version") == "episode-rate-global-summary-v1"
        if new_summary:
            valid = (type(row.get("episode")) is int
                     and type(row.get("system_eligible_packets")) is int
                     and type(row.get("system_violated_packets")) is int
                     and 0 <= row["system_violated_packets"] <= row["system_eligible_packets"]
                     and isinstance(row.get("episode_rate_global"), dict)
                     and isinstance(row.get("movement_reward_decomposition"), dict)
                     and "intervals" not in row)
            if not valid:
                raise RuntimeError("episode-rate performance summary contains an invalid row")
            rows.append(row)
            continue
        if (
            not isinstance(row, dict)
            or row.get("schema_version")
            != MOVEMENT_PERFORMANCE_HISTORY_SCHEMA_VERSION
            or not isinstance(row.get("episode"), int)
            or not isinstance(row.get("intervals"), list)
        ):
            raise RuntimeError("movement performance history contains an invalid row")
        rows.append(row)
    return rows


def _movement_performance_episode_row(episode_row):
    if episode_row.get("delay_constraint_mode") == "episode_rate_global":
        return dict(schema_version="episode-rate-global-summary-v1",
                    episode=int(episode_row["episode"]), scenario_id=episode_row.get("scenario_id"),
                    system_eligible_packets=episode_row["system_qos_eligible_packets"],
                    system_violated_packets=episode_row["system_qos_violation_count"],
                    system_dvp=episode_row["system_qos_violation_probability"],
                    episode_rate_global=episode_row["episode_rate_global"],
                    movement_reward_decomposition=episode_row["movement_reward_decomposition"])
    return {
        "schema_version": MOVEMENT_PERFORMANCE_HISTORY_SCHEMA_VERSION,
        "episode": int(episode_row["episode"]),
        "scenario_id": episode_row.get("scenario_id"),
        "task_reassignment_trigger_mode": episode_row.get(
            "task_reassignment_trigger_mode",
            DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
        ),
        "task_reassignment_interval_seconds": episode_row.get(
            "task_reassignment_interval_seconds"
        ),
        "td3_delay_cost_enabled": bool(
            episode_row.get("td3_delay_cost_enabled", False)
        ),
        "mu_delay_used": float(episode_row.get("mu_delay_used", 0.0)),
        "mu_delay_after_episode": float(
            episode_row.get("mu_delay_after_episode", 0.0)
        ),
        "delay_cost_scale_packets": float(
            episode_row.get(
                "td3_delay_cost_scale_packets",
                TD3_DELAY_COST_SCALE_PACKETS,
            )
        ),
        "eta_delay": float(
            episode_row.get("td3_delay_cost_eta", TD3_DELAY_COST_ETA)
        ),
        "system_eligible_packets": int(
            episode_row.get("system_qos_eligible_packets", 0)
        ),
        "system_violated_packets": int(
            episode_row.get("system_qos_violation_count", 0)
        ),
        "system_dvp": episode_row.get("system_qos_violation_probability"),
        "intervals": episode_row.get("performance_interval_history", []),
        "performance_observations": episode_row.get(
            "performance_reassignment_history", []
        ),
        "task_assignments": episode_row.get("task_assignment_history", []),
    }


def _replace_movement_performance_history(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in sorted(rows, key=lambda item: int(item["episode"]))
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _movement_performance_history_tail(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return True, None
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        end = handle.tell()
        handle.seek(end - 1)
        ends_with_newline = handle.read(1) == b"\n"
        position = end
        chunks = []
        newline_count = 0
        while position > 0 and newline_count < 2:
            size = min(8192, position)
            position -= size
            handle.seek(position)
            chunk = handle.read(size)
            chunks.append(chunk)
            newline_count += chunk.count(b"\n")
    tail = b"".join(reversed(chunks)).rstrip(b"\r\n")
    if not tail or not ends_with_newline:
        return bool(ends_with_newline), None
    row = json.loads(tail.rsplit(b"\n", 1)[-1].decode("utf-8"))
    return True, row


def _write_movement_performance_history(run_dir, episode_row):
    path = Path(run_dir) / MOVEMENT_PERFORMANCE_HISTORY_FILENAME
    new_row = _movement_performance_episode_row(episode_row)
    episode = int(new_row["episode"])
    ends_with_newline, last_row = _movement_performance_history_tail(path)
    if ends_with_newline and (
        last_row is None or int(last_row["episode"]) < episode
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as handle:
            handle.write(
                json.dumps(new_row, ensure_ascii=False, allow_nan=False) + "\n"
            )
        return
    existing = _read_movement_performance_history(path)
    retained = [row for row in existing if int(row["episode"]) != episode]
    _replace_movement_performance_history(path, [*retained, new_row])


def _reconcile_movement_performance_history(run_dir, completed_episode_limit):
    path = Path(run_dir) / MOVEMENT_PERFORMANCE_HISTORY_FILENAME
    if not path.is_file():
        return
    _replace_movement_performance_history(
        path,
        [
            row
            for row in _read_movement_performance_history(path)
            if int(row["episode"]) <= int(completed_episode_limit)
        ],
    )


def _standard_training_episode_observer(run_dir, method):
    downstream = _llm_episode_observer(run_dir, method)

    def persist(row):
        _write_task_reassignment_events(run_dir, row)
        _write_movement_performance_history(run_dir, row)
        if downstream is not None:
            downstream(row)

    return persist


def _resume_training_episode_observer(
    run_dir, method, completed_episode_limit
):
    """Lazily align events after checkpoint loading, before the first append."""

    downstream = _llm_episode_observer(run_dir, method)
    reconciled = False

    def persist(row):
        nonlocal reconciled
        if not reconciled:
            _reconcile_task_reassignment_events(
                run_dir, completed_episode_limit
            )
            _reconcile_movement_performance_history(
                run_dir, completed_episode_limit
            )
            reconciled = True
        _write_task_reassignment_events(run_dir, row)
        _write_movement_performance_history(run_dir, row)
        if downstream is not None:
            downstream(row)

    return persist


def _write_llm_training_episode_metrics(
    run_dir, method, episode_metrics, *, completed_episode_limit=None
):
    """Atomically persist complete LLM episodes and reconcile resume tails."""

    if not method.llm_enabled:
        return
    path = Path(run_dir) / "llm_training_episode_metrics.jsonl"
    existing_rows = _read_llm_training_episode_metrics(path)
    rows_by_episode = {}
    for existing in existing_rows:
        episode = int(existing["episode"])
        if episode in rows_by_episode:
            raise RuntimeError(f"duplicate LLM episode metric row: {episode}")
        if completed_episode_limit is None or episode <= int(completed_episode_limit):
            rows_by_episode[episode] = existing
    for row in episode_metrics:
        converted = _llm_training_episode_row(row)
        episode = int(converted["episode"])
        if completed_episode_limit is not None and episode > int(completed_episode_limit):
            raise RuntimeError("new LLM episode metric exceeds the checkpoint boundary")
        previous = rows_by_episode.get(episode)
        if previous is not None and previous != converted:
            raise RuntimeError(f"LLM episode metric changed for episode {episode}")
        rows_by_episode[episode] = converted
    rows = [rows_by_episode[key] for key in sorted(rows_by_episode)]
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _llm_episode_observer(run_dir, method):
    if is_rnd_method(method):
        path = Path(run_dir) / "rnd_training_episode_metrics.jsonl"

        def persist_rnd(row):
            rnd = row.get("rnd")
            if not isinstance(rnd, dict):
                raise RuntimeError("RND episode metrics are missing")
            base = float(row["existing_movement_reward"])
            weighted = float(rnd["weighted_bonus_sum"])
            combined = float(row["combined_movement_reward"])
            if not np.isclose(base + weighted, combined, rtol=1e-12, atol=1e-7):
                raise RuntimeError("RND reward decomposition is inconsistent")
            record = {
                "schema_version": "uav-hrl-rnd-training-episode-metrics-v1",
                "episode": int(row["episode"]),
                "method_id": str(row["method_id"]),
                "scenario_id": row.get("scenario_id"),
                "original_reward_sum": base,
                "raw_error_mean": float(rnd["raw_error_mean"]),
                "raw_error_max": float(rnd["raw_error_max"]),
                "normalized_bonus_mean": float(rnd["normalized_bonus_mean"]),
                "normalized_bonus_max": float(rnd["normalized_bonus_max"]),
                "weighted_bonus_sum": weighted,
                "weighted_bonus_max": float(rnd["weighted_bonus_max"]),
                "training_reward_sum": combined,
                "predictor_loss_mean": rnd["predictor_loss_mean"],
                "predictor_loss_last": rnd["predictor_loss_last"],
                "observation_count": int(rnd["observation_count"]),
                "predictor_update_count": int(rnd["predictor_update_count"]),
                "actor_update_count": int(rnd["actor_update_count"]),
                "critic_update_count": int(rnd["critic_update_count"]),
                "warmup_phase": bool(rnd["warmup_phase"]),
                "timely_mbits": float(row["total_timely_useful_mbits"]),
                "movement_energy_j": float(row["total_mobility_energy_j"]),
                "energy_efficiency_mbit_per_j": float(
                    row["energy_efficiency_mbit_per_j"]
                ),
            }
            existing = []
            if path.is_file():
                existing = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            rows = {int(item["episode"]): item for item in existing}
            previous = rows.get(record["episode"])
            if previous is not None and previous != record:
                raise RuntimeError(
                    f"RND episode metric changed for episode {record['episode']}"
                )
            rows[record["episode"]] = record
            temporary = path.with_suffix(".jsonl.tmp")
            temporary.write_text(
                "".join(
                    json.dumps(rows[key], ensure_ascii=False, allow_nan=False) + "\n"
                    for key in sorted(rows)
                ),
                encoding="utf-8",
            )
            temporary.replace(path)

        return persist_rnd
    if method.potential_enabled:
        path = Path(run_dir) / "potential_training_episode_metrics.jsonl"

        def persist_potential(row):
            metrics = row.get("potential_training")
            if not isinstance(metrics, dict):
                raise RuntimeError("potential episode metrics are missing")
            raw = float(metrics["raw_reward_sum"])
            shaping = float(metrics["shaping_sum"])
            training = float(metrics["training_reward_sum"])
            if not np.isclose(raw + shaping, training, rtol=1e-12, atol=1e-7):
                raise RuntimeError("potential reward decomposition is inconsistent")
            components = list(metrics.get("components") or ())
            component_sum = sum(
                float(item["ordinary_shaping"]["sum"])
                + float(item["terminal_shaping"]["sum"])
                for item in components
            )
            if not np.isclose(component_sum, shaping, rtol=1e-12, atol=1e-7):
                raise RuntimeError("potential component shaping does not sum to shaping")
            record = {
                **metrics,
                "episode": int(row["episode"]),
                "method_id": str(row["method_id"]),
                "scenario_id": row.get("scenario_id"),
                "energy_efficiency_mbit_per_j": float(
                    row["energy_efficiency_mbit_per_j"]
                ),
                "timely_mbits": float(row["total_timely_useful_mbits"]),
                "movement_energy_j": float(row["total_mobility_energy_j"]),
                "fov_eligible_packets": int(row.get("fov_eligible_packets", 0)),
                "fov_violation_packets": int(row.get("fov_violation_packets", 0)),
                "com_eligible_packets": int(row.get("com_eligible_packets", 0)),
                "com_violation_packets": int(row.get("com_violation_packets", 0)),
                "exploration": row.get("movement_exploration"),
            }
            existing = _read_llm_training_episode_metrics(path)
            rows = {int(item["episode"]): item for item in existing}
            previous = rows.get(record["episode"])
            if previous is not None and previous != record:
                raise RuntimeError(
                    f"potential episode metric changed for episode {record['episode']}"
                )
            rows[record["episode"]] = record
            temporary = path.with_suffix(".jsonl.tmp")
            temporary.write_text(
                "".join(
                    json.dumps(rows[key], ensure_ascii=False, allow_nan=False) + "\n"
                    for key in sorted(rows)
                ),
                encoding="utf-8",
            )
            temporary.replace(path)

        return persist_potential
    if not method.llm_enabled:
        return None

    def persist(row):
        _write_llm_training_episode_metrics(run_dir, method, [row])

    return persist


def _reconcile_rnd_training_episode_metrics(run_dir, method, completed_episode_limit):
    if not is_rnd_method(method):
        return
    path = Path(run_dir) / "rnd_training_episode_metrics.jsonl"
    if not path.is_file():
        return
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"RND episode metrics contain invalid JSON at line {line_number}"
            ) from exc
        if int(row.get("episode", -1)) <= int(completed_episode_limit):
            rows.append(row)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _reconcile_potential_training_episode_metrics(
    run_dir, method, completed_episode_limit
):
    if not method.potential_enabled:
        return
    path = Path(run_dir) / "potential_training_episode_metrics.jsonl"
    if not path.is_file():
        return
    rows = [
        row
        for row in _read_llm_training_episode_metrics(path)
        if int(row["episode"]) <= int(completed_episode_limit)
    ]
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def _reconcile_routing_training_diagnostics(
    run_dir, enabled, completed_episode_limit
):
    if not enabled:
        return
    path = Path(run_dir) / "routing_training_diagnostics.jsonl"
    if not path.is_file():
        return
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row["episode"]) <= int(completed_episode_limit):
            rows.append(row)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def create_unique_run_directory(output_root, method_key, seed, git_sha=None):
    """Atomically create a new leaf; a collision is never silently reused."""

    parent = Path(output_root) / str(method_key)
    sha = str(git_sha or _git_short_sha())[:12]
    return _create_unique_leaf(parent, f"run-seed{int(seed)}-{sha}")


def _reward_step_jsonl_sink(path):
    """Return a streaming JSONL sink; the caller owns the unique output path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(row):
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )

    return write


def _reward_step_record_metadata(enabled, path):
    return {
        "enabled": bool(enabled),
        "schema_version": REWARD_STEP_RECORD_SCHEMA_VERSION,
        "format": "jsonl",
        "path": str(Path(path).resolve()) if enabled else None,
    }


def _roi_count(value):
    value = int(value)
    if not ROI_COUNT_MIN <= value <= ROI_COUNT_MAX:
        raise argparse.ArgumentTypeError(
            f"RoI count must be in [{ROI_COUNT_MIN}, {ROI_COUNT_MAX}]"
        )
    return value


def _positive_integer_seconds(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "must be a positive integer number of simulated seconds"
        ) from exc
    if not np.isfinite(numeric) or numeric <= 0.0 or not numeric.is_integer():
        raise argparse.ArgumentTypeError(
            "must be a positive integer number of simulated seconds"
        )
    return int(numeric)


def _add_training_options(parser):
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episode-seconds", type=int)
    parser.add_argument("--roi-count", type=_roi_count)
    parser.add_argument("--output-root")
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument(
        "--training-manifest",
        help="optional existing train manifest with exactly --episodes entries and matching seed",
    )
    _add_movement_ablation_options(parser)
    _add_optional_diagnostic_options(parser)
    parser.add_argument(
        "--record-reward-steps",
        action="store_true",
        help="stream one reconstructable movement-reward row per one-second step",
    )
    parser.add_argument(
        "--mutual-next-hop-guard", choices=("on", "off"), default=None,
        help="two-node mutual-hop guard (default: on; range_progress: off)",
    )
    parser.add_argument("--routing-mode", choices=ROUTING_MODES, default=DEFAULT_ROUTING_MODE)
    parser.add_argument(
        "--task-reassignment-trigger-mode",
        choices=TASK_REASSIGNMENT_TRIGGER_MODES,
        default=DEFAULT_TASK_REASSIGNMENT_TRIGGER_MODE,
        help="full-assignment trigger mode (default: new_roi_only)",
    )
    parser.add_argument(
        "--task-reassignment-interval-seconds",
        type=_positive_integer_seconds,
        default=None,
        help="required origin-anchored interval for new_roi_periodic",
    )
    add_episode_rate_arguments(parser)
    parser.add_argument(
        "--td3-delay-cost",
        choices=("on", "off"),
        default=None,
        help="override the method-owned TD3 system-delay cost default",
    )
    parser.add_argument(
        "--td3-delay-cost-scale-packets",
        type=float,
        default=TD3_DELAY_COST_SCALE_PACKETS,
    )
    parser.add_argument(
        "--td3-delay-cost-eta", type=float, default=TD3_DELAY_COST_ETA
    )
    parser.add_argument(
        "--routing-training-diagnostics",
        action="store_true",
        help=(
            "record bounded per-episode shared-reward and safe-DDQN Q/optimizer "
            "diagnostics (safe-DDQN methods only)"
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one non-formal episode/transition by default, without checkpoints",
    )


def _nonnegative_steps(value):
    try:
        steps = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from exc
    if steps < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return steps


def _add_movement_ablation_options(parser):
    parser.add_argument("--movement-ablation", choices=tuple(MOVEMENT_ABLATION_PRESETS))
    parser.add_argument(
        "--movement-critic-action-encoding", choices=("raw_heading", "sin_cos")
    )
    for name in ("critic", "actor", "behavior"):
        parser.add_argument(f"--movement-{name}-start-steps", type=_nonnegative_steps)
    parser.add_argument("--movement-control-variant", choices=("legacy", "height_feasible_antisat"),
                        default=None, help="default legacy; resume omission restores the saved variant")
    parser.add_argument("--movement-antisat-logit-limit", type=float, default=None,
                        help="new-variant pre-tanh vertical excess threshold; default3.0")
    parser.add_argument("--movement-antisat-beta", type=float, default=None,
                        help="new-variant actor-only anti-saturation weight; default0.001")


def _add_optional_diagnostic_options(parser):
    parser.add_argument(
        "--record-movement-diagnostics", action="store_true", default=None,
        help="record bounded movement learner/behavior diagnostics",
    )
    parser.add_argument(
        "--routing-cost-audit", action="store_true", default=None,
        help="record observational routing deadline-cost attribution diagnostics",
    )


def _movement_cli_overrides(args):
    result = resolve_movement_ablation_options(
        getattr(args, "movement_ablation", None),
        encoding=getattr(args, "movement_critic_action_encoding", None),
        critic_start_steps=getattr(args, "movement_critic_start_steps", None),
        actor_start_steps=getattr(args, "movement_actor_start_steps", None),
        behavior_start_steps=getattr(args, "movement_behavior_start_steps", None),
    )
    requested = {field: getattr(args, field, None) for field in MOVEMENT_CONTROL_FIELDS
                 if getattr(args, field, None) is not None}
    if requested:
        normalized = normalize_movement_control_config(requested)
        result.update({field: normalized[field] for field in requested})
    return result


def _restore_resume_movement_settings(resolved, args):
    saved = movement_training_contract_metadata(resolved["training_config"])
    saved.update(normalize_movement_control_config(resolved["training_config"]))
    requested = _movement_cli_overrides(args)
    for field, value in requested.items():
        if value != saved[field]:
            raise RuntimeError(
                f"resume movement setting conflicts with saved run: {field}: "
                f"saved={saved[field]}, requested={value}"
            )
    resolved["training_config"].update(saved)
    return saved


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run one controlled trajectory experiment"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for key in METHOD_REGISTRY:
        method_parser = commands.add_parser(key, help=MethodSpec.parse(key).label)
        _add_training_options(method_parser)
        method = MethodSpec.parse(key)
        if method.llm_enabled:
            method_parser.add_argument(
                "--llm-artifact",
                required=True,
                help="explicit compatible approved shared-feature artifact directory",
            )
            method_parser.add_argument(
                "--llm-worker-timeout",
                type=float,
                default=60.0,
                help="seconds allowed for each isolated candidate computation",
            )
        if method.potential_enabled:
            method_parser.add_argument(
                "--potential-artifact",
                required=True,
                help="explicit compatible approved potential artifact directory",
            )
            method_parser.add_argument(
                "--llm-worker-timeout", type=float, default=60.0
            )
        if method.llm_explorer_enabled:
            method_parser.add_argument(
                "--llm-explorer-log-mode",
                choices=("compact", "full"),
                default=None,
                help=(
                    "Explorer artifact storage mode; defaults to compact for the "
                    "w/o-C10 Explorer and full for existing Explorer methods"
                ),
            )
            method_parser.add_argument(
                "--llm-explorer-model",
                default="gpt-4o-mini",
                help="exploration-guidance model (default: gpt-4o-mini)",
            )
            method_parser.add_argument(
                "--llm-explorer-timeout",
                type=float,
                default=60.0,
                help="bounded seconds per LLM request",
            )
            method_parser.add_argument(
                "--llm-explorer-mock",
                action="store_true",
                help="use the deterministic offline guidance client",
            )
        if is_rnd_method(method):
            method_parser.add_argument("--rnd-eta", type=float, default=0.5)
            method_parser.add_argument("--rnd-gamma", type=float, default=0.99)
            method_parser.add_argument("--rnd-learning-rate", type=float, default=1e-4)
            method_parser.add_argument("--rnd-seed", type=int)
            method_parser.add_argument(
                "--rnd-predictor-batch-size", type=int, default=64
            )
            method_parser.add_argument(
                "--checkpoint-episodes",
                type=int,
                nargs="+",
                default=(100, 250, 500, 750, 1000, 1500),
            )
        method_parser.set_defaults(command="train", method=method)

    resume = commands.add_parser("resume", help="exactly resume one run directory")
    resume.add_argument("run_directory")
    resume.add_argument(
        "--target-episodes",
        type=int,
        help="explicitly extend the planned training horizon before exact resume",
    )
    resume.add_argument("--routing-mode", choices=ROUTING_MODES, default=None,
                        help="exact-resume assertion; omission restores the saved mode")
    resume.add_argument(
        "--task-reassignment-trigger-mode",
        choices=TASK_REASSIGNMENT_TRIGGER_MODES,
        default=None,
        help="optional exact-resume assertion; omission restores the saved mode",
    )
    resume.add_argument(
        "--task-reassignment-interval-seconds",
        type=_positive_integer_seconds,
        default=None,
        help="optional exact-resume assertion for a saved periodic run",
    )
    resume.add_argument("--record-reward-steps", action="store_true")
    _add_movement_ablation_options(resume)
    _add_optional_diagnostic_options(resume)
    resume.add_argument(
        "--mutual-next-hop-guard",
        choices=("on", "off"),
        default=None,
        help=(
            "optional exact-resume assertion; omission restores the run's "
            "recorded guard setting"
        ),
    )
    resume.set_defaults(method=None)

    evaluate = commands.add_parser(
        "evaluate", help="evaluate one checkpoint inferred from a run directory"
    )
    evaluate.add_argument("run_directory")
    evaluate.add_argument(
        "--checkpoint-episode",
        type=int,
        help=(
            f"checkpoint episode for learned methods (default: "
            f"{FORMAL_CHECKPOINT_EPISODE}); not applicable to pure-random methods"
        ),
    )
    evaluate.add_argument("--episodes", type=int)
    evaluate.add_argument("--episode-seconds", type=int)
    evaluate.add_argument("--manifest-seed", type=int)
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    evaluate.add_argument(
        "--mutual-next-hop-guard", choices=("on", "off"), default=None
    )
    evaluate.add_argument("--routing-mode", choices=ROUTING_MODES, default=None,
                          help="omission restores the source run's routing mode")
    evaluate.add_argument(
        "--task-reassignment-trigger-mode",
        choices=TASK_REASSIGNMENT_TRIGGER_MODES,
        default=None,
        help="optional evaluation override; omission restores the source run",
    )
    evaluate.add_argument(
        "--task-reassignment-interval-seconds",
        type=_positive_integer_seconds,
        default=None,
    )
    evaluate.add_argument("--record-reward-steps", action="store_true")
    _add_optional_diagnostic_options(evaluate)
    evaluate.add_argument(
        "--smoke",
        action="store_true",
        help="run a one-transition non-formal evaluation unless explicitly overridden",
    )
    evaluate.set_defaults(method=None)
    return parser


def _resolved_values(args):
    defaults = FORMAL_EXPERIMENT_DEFAULTS
    episodes = args.episodes
    if episodes is None:
        episodes = 1 if args.smoke else defaults["training_episodes_per_seed"]
    episode_seconds = args.episode_seconds
    if episode_seconds is None:
        episode_seconds = 1 if args.smoke else defaults["episode_seconds"]
    seed = defaults["training_seed"] if args.seed is None else args.seed
    checkpoint_interval = (
        defaults["checkpoint_interval_episodes"]
        if args.checkpoint_interval is None
        else args.checkpoint_interval
    )
    output_root = args.output_root or defaults["output_root"]
    if int(episodes) <= 0 or int(episode_seconds) <= 0:
        raise ValueError("episodes and episode-seconds must be positive")
    if int(checkpoint_interval) <= 0:
        raise ValueError("checkpoint interval must be positive")
    return {
        "episodes": int(episodes),
        "episode_seconds": int(episode_seconds),
        "seed": int(seed),
        "checkpoint_interval": int(checkpoint_interval),
        "output_root": str(output_root),
    }


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_json_atomic(path, value):
    path = Path(path)
    temporary = path.parent / f".{path.name}.tmp-{uuid.uuid4().hex}"
    payload = (
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _training_exception_metadata(exception):
    status = run_state_for_exception(exception)
    timestamp_field = (
        "interrupted_at" if status == "INTERRUPTED" else "failed_at"
    )
    return {
        "status": status,
        timestamp_field: datetime.now(timezone.utc).isoformat(),
        "error": {
            "type": type(exception).__name__,
            "message": str(exception),
        },
    }


def _record_training_exception(run_dir, resolved, exception):
    """Best-effort both lifecycle files without replacing the original error."""

    resolved.update(_training_exception_metadata(exception))
    try:
        _write_json_atomic(run_dir / "resolved_config.json", resolved)
    except BaseException:
        pass
    try:
        write_run_status(
            run_dir, run_state_for_exception(exception), exception=exception
        )
    except BaseException:
        pass


def _read_json(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"run metadata is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"run metadata must be an object: {path}")
    return value


def _load_run_context(run_directory):
    run_dir = Path(run_directory).resolve()
    resolved = _read_json(run_dir / "resolved_config.json")
    method = MethodSpec.parse(resolved["method"])
    if resolved.get("method_spec") != method.to_dict():
        raise RuntimeError("run method metadata is incompatible with the registry")
    _, manifest = resolve_training_manifest(run_dir, resolved)
    if int(resolved["seed"]) != int(manifest.manifest_seed):
        raise RuntimeError("run seed is incompatible with its scenario manifest")
    return run_dir, resolved, method, manifest


def _llm_run_artifact(run_dir, resolved, method):
    if not method.llm_enabled:
        return None, None, MOVEMENT_STATE_DIM + (4 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0)
    expected = resolved.get("llm_artifact_identity")
    if not isinstance(expected, dict):
        raise RuntimeError("LLM run metadata lacks its approved artifact identity")
    design = load_run_artifact(run_dir, expected)
    identity = artifact_identity(design)
    return design.directory, identity, MOVEMENT_STATE_DIM + int(identity["feature_count"])


def _potential_run_artifact(run_dir, resolved, method):
    if not method.potential_enabled:
        return None, None
    expected = resolved.get("potential_artifact_identity")
    if not isinstance(expected, dict):
        raise RuntimeError("potential run metadata lacks its artifact identity")
    design = load_potential_run_artifact(run_dir, expected)
    return design.directory, potential_artifact_identity(design)


def _training_manifest_segments_from_resolved(
    run_dir, resolved, active_manifest_path, active_manifest
):
    """Load canonical segments, upgrading legacy extension metadata in memory."""

    resolved_path, resolved_manifest, segments = (
        resolve_training_manifest_segments_from_metadata(run_dir, resolved)
    )
    if (
        resolved_path != Path(active_manifest_path).resolve()
        or resolved_manifest.content_hash != active_manifest.content_hash
    ):
        raise RuntimeError("resolved training manifest changed during segment loading")
    return segments


def _training_run_provenance(resolved):
    provenance = {
        key: resolved[key]
        for key in (
            "training_manifest_segments",
            "training_history_identity_manifest_hash",
            "training_history_manifest_hash",
            "training_history_manifest_hash_semantics",
            "training_manifest_segments_semantics",
            "initial_training_git_sha",
            "latest_training_git_sha",
            "git_sha",
        )
    }
    for key in (
        "horizon_extension_provenance",
        "horizon_extension_history",
        "llm_explorer_protocol_migration",
        "llm_explorer_protocol_migration_history",
    ):
        if key in resolved:
            provenance[key] = resolved[key]
    return provenance


def _merge_training_run_metadata(run_metadata, resolved):
    """Merge final metadata while pinning invocation-sensitive provenance."""

    merged = {**run_metadata, **resolved}
    for key in (
        "git_sha",
        "initial_training_git_sha",
        "latest_training_git_sha",
        "training_manifest_segments",
        "training_manifest_segments_semantics",
        "training_history_identity_manifest_hash",
        "training_history_manifest_hash",
        "training_history_manifest_hash_semantics",
    ):
        if key in run_metadata and run_metadata[key] != resolved[key]:
            raise RuntimeError(
                f"training result provenance disagrees with resolved config: {key}"
            )
        merged[key] = resolved[key]
    return merged


def _training_config_from_resolved(resolved, **overrides):
    allowed = {field.name for field in fields(TrainingConfig)}
    values = {
        key: value
        for key, value in resolved["training_config"].items()
        if key in allowed
    }
    values.update(overrides)
    return TrainingConfig(**values)


def _restore_resume_task_reassignment_mode(
    resolved, requested_mode=None, requested_interval_seconds=None
):
    """Restore the run's actual policy; pre-field runs used sustained outage."""

    training_config = resolved.get("training_config")
    if not isinstance(training_config, dict):
        raise RuntimeError("run training configuration is missing")
    saved = resolved.get("task_reassignment_trigger_mode")
    if saved is None:
        saved = training_config.get("task_reassignment_trigger_mode")
    if saved is None:
        saved = TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
    saved = normalize_task_reassignment_trigger_mode(saved)
    requested = (
        None
        if requested_mode is None
        else normalize_task_reassignment_trigger_mode(requested_mode)
    )
    if requested is not None and requested != saved:
        raise RuntimeError(
            "resume task-reassignment trigger mode conflicts with the saved run: "
            f"saved={saved}, requested={requested}"
        )
    saved_interval = resolved.get("task_reassignment_interval_seconds")
    if saved_interval is None:
        saved_interval = training_config.get(
            "task_reassignment_interval_seconds"
        )
    saved_interval = normalize_task_reassignment_interval_seconds(
        saved_interval,
        mode=saved,
    )
    if requested_interval_seconds is not None:
        requested_interval = normalize_task_reassignment_interval_seconds(
            requested_interval_seconds,
            mode=saved,
        )
        if requested_interval != saved_interval:
            raise RuntimeError(
                "resume task-reassignment interval conflicts with the saved run: "
                f"saved={saved_interval}, requested={requested_interval}"
            )
    # Upgrade old resolved metadata in memory before constructing TrainingConfig.
    # This is provenance restoration, not a change to the checkpoint contract.
    resolved["task_reassignment_trigger_mode"] = saved
    training_config["task_reassignment_trigger_mode"] = saved
    resolved["task_reassignment_interval_seconds"] = saved_interval
    training_config["task_reassignment_interval_seconds"] = saved_interval
    return saved


def _resolve_evaluation_task_reassignment_settings(
    resolved,
    *,
    requested_mode=None,
    requested_interval_seconds=None,
):
    """Restore run provenance unless evaluation explicitly overrides it."""

    training_config = resolved.get("training_config") or {}
    saved_mode = resolved.get("task_reassignment_trigger_mode")
    if saved_mode is None:
        saved_mode = training_config.get("task_reassignment_trigger_mode")
    if saved_mode is None:
        saved_mode = TASK_REASSIGNMENT_TRIGGER_SUSTAINED_OUTAGE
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


def _base_resolved(run_dir, method, manifest, config, values, args, git_sha):
    comparison = comparison_method_configuration(method, config)
    manifest_segments = initial_training_manifest_segments(
        run_dir, run_dir / "scenario_manifest.json", manifest
    )
    resolved = {
        "status": "RUNNING",
        "method": method.method_key,
        "method_spec": method.to_dict(),
        "agent": method.agent,
        "reward_mode": method.reward_mode,
        "task_potential_enabled": method.task_potential_enabled,
        **comparison,
        "masked_state_fields": (
            masked_observation_metadata()
            if method.task_observation == "masked"
            else None
        ),
        "seed": values["seed"],
        "episodes": values["episodes"],
        "num_uav": FORMAL_EXPERIMENT_DEFAULTS["num_uav"],
        "roi_count": args.roi_count if args.roi_count is not None else [ROI_COUNT_MIN, ROI_COUNT_MAX],
        "checkpoint_interval": values["checkpoint_interval"],
        "mutual_next_hop_guard": args.mutual_next_hop_guard,
        "task_reassignment_trigger_mode": (
            args.task_reassignment_trigger_mode
        ),
        "task_reassignment_interval_seconds": (
            args.task_reassignment_interval_seconds
        ),
        "task_reassignment_event_artifact": {
            "schema_version": TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION,
            "format": "jsonl",
            "path": str((run_dir / TASK_REASSIGNMENT_EVENT_FILENAME).resolve()),
            "episode_commit_semantics": "completed_episode_atomic_replace",
        },
        "movement_performance_history_artifact": {
            "schema_version": ("episode-rate-global-summary-v1" if config.delay_constraint_mode == "episode_rate_global" else MOVEMENT_PERFORMANCE_HISTORY_SCHEMA_VERSION),
            "format": "one_episode_per_jsonl_row",
            "path": str(
                (run_dir / MOVEMENT_PERFORMANCE_HISTORY_FILENAME).resolve()
            ),
            "interval_semantics": ("bounded_episode_summary_no_interval_rows" if config.delay_constraint_mode == "episode_rate_global" else "one_authoritative_movement_interval_row"),
        },
        "formal_checkpoint_episode": FORMAL_CHECKPOINT_EPISODE,
        "movement_hyperparameters": FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"],
        "effective_movement_agent_configuration": movement_agent_configuration(
            method, config
        ),
        "movement_ablation": movement_ablation_provenance(
            getattr(args, "movement_ablation", None), config, smoke=args.smoke
        ),
        "effective_routing_agent_configuration": routing_agent_configuration(
            method, config
        ),
        "exploration_schedule_configuration": exploration_schedule_configuration(
            config, method
        ),
        "training_config": effective_training_config(config, method),
        "training_manifest_hash": manifest.content_hash,
        "training_manifest_path": "scenario_manifest.json",
        "training_manifest_segments": manifest_segments,
        "training_manifest_segments_semantics": TRAINING_MANIFEST_SEGMENTS_SEMANTICS,
        "training_history_identity_manifest_hash": manifest.content_hash,
        "training_history_manifest_hash": manifest.content_hash,
        "training_history_manifest_hash_semantics": (
            TRAINING_HISTORY_MANIFEST_HASH_SEMANTICS
        ),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "initial_training_git_sha": git_sha,
        "latest_training_git_sha": git_sha,
        "git_sha": git_sha,
        "run_directory": str(run_dir),
    }
    if is_rnd_method(method):
        resolved["rnd_config"] = RNDConfig(
            eta=float(args.rnd_eta),
            gamma_rnd=float(args.rnd_gamma),
            learning_rate=float(args.rnd_learning_rate),
            predictor_batch_size=int(args.rnd_predictor_batch_size),
            initialization_seed=(
                int(args.rnd_seed)
                if args.rnd_seed is not None
                else int(values["seed"]) + 1_000_003
            ),
        ).to_dict()
        requested = (
            []
            if args.smoke
            else sorted({int(value) for value in args.checkpoint_episodes})
        )
        if requested and requested[-1] > int(values["episodes"]):
            raise ValueError(
                "RND checkpoint episode exceeds the requested training horizon"
            )
        resolved["checkpoint_episodes"] = requested or None
    return resolved


def run(args):
    """Create and train one new isolated run."""

    args.routing_mode = normalize_routing_mode(getattr(args, "routing_mode", None))
    args.mutual_next_hop_guard = (
        "on" if resolve_routing_guard(args.routing_mode, args.mutual_next_hop_guard) else "off"
    )
    values = _resolved_values(args)
    method = args.method
    movement_overrides = _movement_cli_overrides(args)
    td3_only_options = set(movement_overrides) - {"movement_control_variant"}
    if method.agent != "td3" and (td3_only_options or movement_overrides.get("movement_control_variant", "legacy") != "legacy"):
        raise ValueError("movement ablations require a TD3 movement method")
    if movement_overrides.get("movement_control_variant") == "height_feasible_antisat":
        if method.method_id != "td3_dinkelbach" or not resolve_routing_guard(args.routing_mode, args.mutual_next_hop_guard):
            raise ValueError("height_feasible_antisat requires original A td3_dinkelbach and --mutual-next-hop-guard on")
    if args.routing_training_diagnostics and method.routing != "safe_ddqn":
        raise ValueError(
            "--routing-training-diagnostics requires a safe-DDQN method"
        )
    git_sha = _git_short_sha()
    training_manifest_path = getattr(args, "training_manifest", None)
    if training_manifest_path is not None:
        manifest = ScenarioManifest.load(training_manifest_path)
        if manifest.split != "train":
            raise ValueError("--training-manifest must contain a train split")
        if manifest.episode_count != values["episodes"]:
            raise ValueError(
                "--training-manifest episode count must exactly match --episodes"
            )
        if int(manifest.manifest_seed) != values["seed"]:
            raise ValueError("--training-manifest seed must exactly match --seed")
    else:
        manifest = generate_manifest(
            "train",
            manifest_seed=values["seed"],
            episode_count=values["episodes"],
            num_gt=args.roi_count,
        )
    validate_manifest_initial_topologies(
        manifest, episode_count=values["episodes"]
    )
    run_dir = create_unique_run_directory(
        values["output_root"], method.method_key, values["seed"], git_sha
    )
    write_run_status(run_dir, "PREPARING")
    if method.llm_explorer_enabled:
        try:
            explorer_path_report = llm_explorer_path_preflight(
                run_dir,
                maximum_episode=values["episodes"],
                **_explorer_preflight_options(method),
            )
            _write_json_atomic(
                run_dir / "llm_explorer_path_preflight.json",
                explorer_path_report,
            )
        except BaseException as exc:
            write_run_status(run_dir, run_state_for_exception(exc), exception=exc)
            raise
    if method.llm_enabled:
        try:
            path_preflight = llm_checkpoint_path_preflight(
                run_dir,
                args.llm_artifact,
                maximum_episode=values["episodes"],
            )
            _write_json_atomic(
                run_dir / "llm_checkpoint_path_preflight.json", path_preflight
            )
            llm_design = copy_approved_artifact(args.llm_artifact, run_dir)
        except BaseException as exc:
            write_run_status(run_dir, run_state_for_exception(exc), exception=exc)
            raise
    else:
        llm_design = None
    if method.potential_enabled:
        try:
            potential_design = copy_potential_artifact(
                args.potential_artifact, run_dir
            )
        except BaseException as exc:
            write_run_status(run_dir, run_state_for_exception(exc), exception=exc)
            raise
    else:
        potential_design = None
    checkpoints_enabled = not args.smoke
    config = formal_training_config(
        values["episodes"],
        mode="smoke" if args.smoke else "train",
        episode_seconds=values["episode_seconds"],
        random_seed=values["seed"],
        warmup_joint_transitions=(
            (2 if is_rnd_method(method) else 0)
            if args.smoke
            else FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]["warmup_joint_transitions"]
        ),
        routing_warmup_transitions=(
            1 if args.smoke else ROUTING_WARMUP_TRANSITIONS
        ),
        batch_size=(
            1
            if args.smoke
            else FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]["batch_size"]
        ),
        replay_max_size=FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]["replay_size"],
        # VERIFICATION-ONLY: UAV_VERIFY_MODEL_CKPT_EVERY saves lightweight model checkpoints more often
        # than the full resume checkpoints (which stay at --checkpoint-interval).
        model_checkpoint_every=int(os.environ.get(
            "UAV_VERIFY_MODEL_CKPT_EVERY", values["checkpoint_interval"])),
        full_resume_every=values["checkpoint_interval"],
        checkpoint_root=str(run_dir / "checkpoints"),
        enable_model_checkpoints=checkpoints_enabled,
        enable_full_resume=checkpoints_enabled,
        enable_plots=False,
        enable_csv=False,
        run_directory=str(run_dir),
        routing_training_diagnostics=bool(
            args.routing_training_diagnostics
        ),
        routing_mode=args.routing_mode,
        task_reassignment_trigger_mode=(
            args.task_reassignment_trigger_mode
        ),
        task_reassignment_interval_seconds=(
            args.task_reassignment_interval_seconds
        ),
        td3_delay_cost_enabled=(
            None
            if args.td3_delay_cost is None
            else args.td3_delay_cost == "on"
        ),
        td3_delay_cost_scale_packets=args.td3_delay_cost_scale_packets,
        td3_delay_cost_eta=args.td3_delay_cost_eta,
        **episode_rate_overrides(args),
        record_movement_diagnostics=bool(getattr(args, "record_movement_diagnostics", False)),
        routing_cost_audit=bool(getattr(args, "routing_cost_audit", False)),
        **movement_overrides,
    )
    manifest.save(run_dir / "scenario_manifest.json")
    resolved = _base_resolved(run_dir, method, manifest, config, values, args, git_sha)
    if training_manifest_path is not None:
        resolved["training_manifest_source"] = str(
            Path(training_manifest_path).resolve()
        )
    if llm_design is not None:
        resolved["llm_artifact_identity"] = artifact_identity(llm_design)
        resolved["llm_artifact_path"] = "llm_artifact"
        resolved["llm_worker_timeout_seconds"] = float(args.llm_worker_timeout)
    if potential_design is not None:
        resolved["potential_artifact_identity"] = potential_artifact_identity(
            potential_design
        )
        resolved["potential_artifact_path"] = "potential_artifact"
        resolved["llm_worker_timeout_seconds"] = float(args.llm_worker_timeout)
    if method.llm_explorer_enabled:
        log_mode = (
            str(args.llm_explorer_log_mode)
            if args.llm_explorer_log_mode is not None
            else method.default_llm_explorer_log_mode
        )
        resolved["llm_explorer"] = {
            "schema_version": _explorer_schema_version(method),
            "model": str(args.llm_explorer_model),
            "request_timeout_seconds": float(args.llm_explorer_timeout),
            "mock": bool(args.llm_explorer_mock),
            "warmup_joint_transitions": 10000,
            "update_interval_episodes": 1,
            "log_mode": log_mode,
        }
        if method.llm_explorer_state_rule_enabled:
            resolved["llm_explorer"].update(
                prompt_version=LLM_STATE_RULE_PROMPT_VERSION,
                summary_version=LLM_STATE_RULE_SUMMARY_VERSION,
                cache_version=LLM_STATE_RULE_CACHE_VERSION,
                rule_schema_version=STATE_RULE_SCHEMA_VERSION,
                rule_language_version=STATE_RULE_LANGUAGE_VERSION,
                feature_catalog_version=STATE_RULE_FEATURE_CATALOG_VERSION,
                guidance_weight_w=1.0,
                annealing_end_episode=None,
                input_hard_limit_tokens=None,
                context_window_tokens=128000,
                safety_margin_tokens=4096,
                td3_guidance="latest_state_dependent_rule",
                routing_guidance="disabled",
                routing_intervention="none_original_safe_ddqn_epsilon_greedy",
            )
        elif method.llm_explorer_td3_only_enabled:
            resolved["llm_explorer"].update(
                prompt_version=LLM_EXPLORER_TD3_ONLY_PROMPT_VERSION,
                summary_version=LLM_EXPLORER_TD3_ONLY_SUMMARY_VERSION,
                case_selection_version=LLM_EXPLORER_TD3_ONLY_CASE_VERSION,
                guidance_context_version=(
                    LLM_EXPLORER_TD3_ONLY_GUIDANCE_CONTEXT_VERSION
                ),
                annealing_end_episode=(
                    LLM_EXPLORER_TD3_ONLY_ANNEAL_END_EPISODE
                ),
                input_hard_limit_tokens=(
                    LLM_EXPLORER_TD3_ONLY_MAX_INPUT_TOKENS
                ),
                td3_guidance="enabled",
                routing_guidance="disabled",
                routing_intervention="none_original_safe_ddqn_epsilon_greedy",
            )
        elif method.llm_explorer_v3_enabled:
            resolved["llm_explorer"].update(
                prompt_version=LLM_EXPLORER_V3_PROMPT_VERSION,
                summary_version=LLM_EXPLORER_V3_SUMMARY_VERSION,
                case_selection_version=LLM_EXPLORER_V3_CASE_VERSION,
                guidance_context_version=LLM_EXPLORER_V3_GUIDANCE_CONTEXT_VERSION,
                annealing_end_episode=LLM_EXPLORER_V3_ANNEAL_END_EPISODE,
                input_hard_limit_tokens=LLM_EXPLORER_V3_MAX_INPUT_TOKENS,
                routing_alpha="0.8 * w",
            )
        else:
            prompt_version = first_gen_prompt_version(method.method_id)
            resolved["llm_explorer"].update(
                method_id=method.method_id,
                prompt_version=prompt_version,
                summary_version=LLM_EXPLORER_SUMMARY_VERSION,
                case_selection_version=LLM_EXPLORER_CASE_VERSION,
                cache_version=first_gen_cache_version(method.method_id),
                numerical_output_protocol=(
                    first_gen_output_protocol(method.method_id)
                ),
                guidance_max_output_tokens=(
                    LLM_EXPLORER_GUIDANCE_MAX_OUTPUT_TOKENS
                ),
                context_window_tokens=128000,
                safety_margin_tokens=4096,
                guidance_weight=1.0,
                annealing_end_episode=None,
                td3_guidance="episode_fixed_raw_bias_added_once",
                routing_guidance=(
                    "episode_fixed_named_nonself_plus_gs_weights_mapped_to_16x17"
                    if method.method_id
                    == "td3_dinkelbach_llm_explorer_wo_c10_penalty"
                    else "episode_fixed_16x17_raw_relative_weights_with_host_normalized_pre_mask_prior"
                ),
                routing_intervention=(
                    "epsilon_branch_100_percent_masked_renormalized_weights; "
                    "legal_uniform_on_whole_row_or_masked_legal_zero_weight"
                ),
            )
    reward_step_path = run_dir / "reward_step_records.jsonl"
    resolved["reward_step_records"] = _reward_step_record_metadata(
        getattr(args, "record_reward_steps", False), reward_step_path
    )
    _write_json_atomic(run_dir / "resolved_config.json", resolved)
    write_run_status(run_dir, "RUNNING")
    try:
        result = train(
            config,
            scenario_manifest=manifest,
            method_spec=method,
            training_run_provenance=_training_run_provenance(resolved),
            llm_artifact_dir=(llm_design.directory if llm_design is not None else None),
            potential_artifact_dir=(
                potential_design.directory
                if potential_design is not None
                else None
            ),
            llm_worker_timeout=getattr(args, "llm_worker_timeout", 60.0),
            episode_observer=_standard_training_episode_observer(
                run_dir, method
            ),
            rnd_config=resolved.get("rnd_config"),
            checkpoint_episodes=resolved.get("checkpoint_episodes"),
            llm_explorer_model=getattr(
                args, "llm_explorer_model", "gpt-4o-mini"
            ),
            llm_explorer_timeout=getattr(args, "llm_explorer_timeout", 60.0),
            llm_explorer_mock=getattr(args, "llm_explorer_mock", False),
            llm_explorer_log_mode=(
                resolved.get("llm_explorer") or {}
            ).get("log_mode", method.default_llm_explorer_log_mode),
            mutual_next_hop_guard=args.mutual_next_hop_guard,
            reward_step_record_sink=(
                _reward_step_jsonl_sink(reward_step_path)
                if getattr(args, "record_reward_steps", False)
                else None
            ),
        )
        resolved.update(
            status="COMPLETED",
            completed_at=datetime.now(timezone.utc).isoformat(),
            history_rows=len(result["training_history_rows"]),
            dinkelbach_update_count=result["dinkelbach_update_count"],
        )
        _write_json(
            run_dir / "run_metadata.json",
            _merge_training_run_metadata(result["run_metadata"], resolved),
        )
        _write_json_atomic(run_dir / "resolved_config.json", resolved)
        write_run_status(run_dir, "COMPLETED")
    except BaseException as exc:
        _record_training_exception(run_dir, resolved, exc)
        raise
    print(json.dumps({"run_directory": str(run_dir), "status": "COMPLETED"}))
    return 0


def _episode_directories(root):
    candidates = []
    root = Path(root)
    if root.is_dir():
        for path in root.iterdir():
            match = re.fullmatch(r"ep_(\d+)", path.name)
            if match and path.is_dir():
                candidates.append((int(match.group(1)), path.resolve()))
    return sorted(candidates, reverse=True)


def run_resume(args):
    run_dir, resolved, method, manifest = _load_run_context(args.run_directory)
    validate_episode_rate_normal_resume(resolved)
    _restore_resume_movement_settings(resolved, args)
    restore_resume_routing_mode(resolved, getattr(args, "routing_mode", None))
    saved_guard = resolved.get("mutual_next_hop_guard")
    if isinstance(saved_guard, bool):
        saved_guard_enabled = saved_guard
    elif saved_guard in ("on", "off"):
        saved_guard_enabled = saved_guard == "on"
    else:
        raise RuntimeError(
            "run metadata lacks the actual mutual-next-hop guard training "
            "setting required for exact resume"
        )
    requested_guard = getattr(args, "mutual_next_hop_guard", None)
    if requested_guard is not None:
        requested_guard_enabled = requested_guard == "on"
        if requested_guard_enabled != saved_guard_enabled:
            raise RuntimeError(
                "resume mutual-next-hop guard conflicts with the saved run: "
                f"saved={'on' if saved_guard_enabled else 'off'}, "
                f"requested={requested_guard}"
            )
    saved_reassignment_mode = _restore_resume_task_reassignment_mode(
        resolved,
        getattr(args, "task_reassignment_trigger_mode", None),
        getattr(args, "task_reassignment_interval_seconds", None),
    )
    resolved.setdefault(
        "task_reassignment_event_artifact",
        {
            "schema_version": TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION,
            "format": "jsonl",
            "path": str(
                (run_dir / TASK_REASSIGNMENT_EVENT_FILENAME).resolve()
            ),
            "episode_commit_semantics": "completed_episode_atomic_replace",
        },
    )
    resolved.setdefault(
        "movement_performance_history_artifact",
        {
            "schema_version": MOVEMENT_PERFORMANCE_HISTORY_SCHEMA_VERSION,
            "format": "one_episode_per_jsonl_row",
            "path": str(
                (run_dir / MOVEMENT_PERFORMANCE_HISTORY_FILENAME).resolve()
            ),
            "interval_semantics": "one_authoritative_movement_interval_row",
        },
    )
    explorer_protocol_upgrade = None
    if method.llm_explorer_enabled:
        if method.llm_explorer_first_gen_enabled:
            explorer_protocol_upgrade = first_gen_resume_protocol_upgrade(
                resolved.get("llm_explorer") or {},
                method_id=method.method_id,
                source_git_sha=resolved.get(
                    "initial_training_git_sha", resolved.get("git_sha")
                ),
                verified_protocol_migration=resolved.get(
                    "llm_explorer_protocol_migration"
                ),
            )
        elif (
            (resolved.get("llm_explorer") or {}).get("schema_version")
            != _explorer_schema_version(method)
        ):
            raise ValueError(
                "LLM explorer run uses an incompatible cache/checkpoint schema; "
                "start a new run so old prompt identities and counters are not mixed"
            )
    llm_artifact_dir, llm_identity, movement_state_dim = _llm_run_artifact(
        run_dir, resolved, method
    )
    potential_artifact_dir, potential_identity = _potential_run_artifact(
        run_dir, resolved, method
    )
    invocation_git_sha = _git_short_sha()
    try:
        previous_total = int(resolved["training_config"]["total_episodes"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("run training horizon is invalid") from exc
    if previous_total <= 0 or manifest.episode_count != previous_total:
        raise RuntimeError(
            "run training manifest length disagrees with its planned horizon"
        )

    active_manifest_path, _ = resolve_training_manifest(run_dir, resolved)
    manifest_segments = _training_manifest_segments_from_resolved(
        run_dir, resolved, active_manifest_path, manifest
    )
    history_identity_manifest_hash = str(
        resolved.get(
            "training_history_identity_manifest_hash",
            resolved.get("training_history_manifest_hash", manifest_segments[0]["manifest_hash"]),
        )
    )
    if (
        resolved.get("training_history_manifest_hash") is not None
        and str(resolved["training_history_manifest_hash"])
        != history_identity_manifest_hash
    ):
        raise RuntimeError(
            "legacy training_history_manifest_hash must alias the stable history identity"
        )

    target_episodes = args.target_episodes
    extension_provenance = None
    active_manifest = manifest
    active_manifest_segments = manifest_segments
    if target_episodes is not None:
        target_episodes = int(target_episodes)
        if target_episodes <= previous_total:
            raise ValueError(
                "target-episodes must exceed the current planned training horizon: "
                f"target={target_episodes}, current={previous_total}"
            )
        active_manifest, manifest_provenance = extend_training_manifest(
            manifest, target_episodes
        )
        relative_manifest_path = Path("scenario_manifests") / (
            f"train_ep_{target_episodes:04d}_{active_manifest.content_hash[:12]}.json"
        )
        active_manifest_path = (run_dir / relative_manifest_path).resolve()
        if active_manifest_path.exists():
            recovered = ScenarioManifest.load(active_manifest_path)
            if recovered.content_hash != active_manifest.content_hash:
                raise FileExistsError(
                    "existing extended manifest path has incompatible content: "
                    f"{active_manifest_path}"
                )
        extension_provenance = {
            "previous_total_episodes": previous_total,
            "target_total_episodes": target_episodes,
            **manifest_provenance,
            "previous_manifest_path": str(
                resolve_training_manifest(run_dir, resolved)[0]
            ),
            "extended_manifest_path": str(active_manifest_path),
            "extension_git_sha": invocation_git_sha,
        }
        active_manifest_segments = append_training_manifest_segment(
            run_dir,
            manifest_segments,
            manifest,
            active_manifest,
            active_manifest_path,
        )

    config = _training_config_from_resolved(
        resolved,
        **{
            name: bool(getattr(args, name))
            for name in ("record_movement_diagnostics", "routing_cost_audit")
            if getattr(args, name, None) is not None
        },
        **(
            {"total_episodes": target_episodes}
            if target_episodes is not None
            else {}
        ),
        resume_dir=None,
        checkpoint_root=str(run_dir / "checkpoints"),
        run_directory=str(run_dir),
        enable_plots=False,
        enable_csv=False,
    )
    formal_config = effective_training_config(config, method)
    _, calibration = load_com_capacity_reference()
    expected_experiment = {
        "method_spec_fingerprint": method.compatible_fingerprints,
        "manifest_hash": active_manifest.content_hash,
        "training_seed": int(resolved["seed"]),
    }
    inspect_full = partial(
        inspect_full_resume_checkpoint,
        movement_state_dim=movement_state_dim,
        joint_action_dim=JOINT_ACTION_DIM,
        routing_state_dim=ROUTING_STATE_DIM + (4 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0),
        # VERIFICATION-ONLY: follow UAV_VERIFY_MOVEMENT_GAMMA (default 1.0).
        td3_gamma=float(FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]["gamma"]),
        ddqn_gamma=(1.0 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0.99),
        calibration=calibration,
        expected_experiment_metadata={
            **expected_experiment,
            **(
                {"llm_artifact_identity": llm_identity}
                if llm_identity is not None
                else {}
            ),
            **(
                {"potential_artifact_identity": potential_identity}
                if potential_identity is not None
                else {}
            ),
        },
        expected_formal_config=formal_config,
        current_training_manifest=active_manifest,
        training_run_directory=run_dir,
        require_episode_directory=True,
        movement_agent_kind=method.agent,
    )
    inspect_model = partial(
        inspect_model_checkpoint,
        movement_state_dim=movement_state_dim,
        joint_action_dim=JOINT_ACTION_DIM,
        routing_state_dim=ROUTING_STATE_DIM + (4 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0),
        # VERIFICATION-ONLY: follow UAV_VERIFY_MOVEMENT_GAMMA (default 1.0).
        td3_gamma=float(FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]["gamma"]),
        ddqn_gamma=(1.0 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0.99),
        calibration=calibration,
        expected_experiment_metadata={
            **expected_experiment,
            **(
                {"llm_artifact_identity": llm_identity}
                if llm_identity is not None
                else {}
            ),
            **(
                {"potential_artifact_identity": potential_identity}
                if potential_identity is not None
                else {}
            ),
        },
        expected_formal_config=formal_config,
        current_training_manifest=active_manifest,
        training_run_directory=run_dir,
        require_episode_directory=True,
        movement_agent_kind=method.agent,
    )
    checkpoint = None
    checkpoint_inspection = None
    failures = []
    for _, candidate in _episode_directories(run_dir / "checkpoints" / "full"):
        try:
            checkpoint_inspection = inspect_full(candidate)
            if llm_identity is not None:
                load_run_artifact(candidate, llm_identity)
            if potential_identity is not None:
                load_potential_run_artifact(candidate, potential_identity)
            checkpoint = candidate
            break
        except RuntimeError as exc:
            if "legacy ratio checkpoint uses per-transition B/E" in str(exc):
                raise
            failures.append(f"{candidate.name}: {exc}")
    if checkpoint is None:
        detail = "; ".join(failures) if failures else "no checkpoint directories"
        raise RuntimeError(f"no valid full-resume checkpoint found: {detail}")

    plan = plan_resume_reconciliation(
        run_dir,
        checkpoint,
        inspect_full=inspect_full,
        inspect_model=inspect_model,
    )
    if target_episodes is not None and target_episodes <= plan.resume_episode:
        raise ValueError(
            "target-episodes must exceed the latest completed episode: "
            f"target={target_episodes}, completed={plan.resume_episode}"
        )
    preflight_resume_training_history(
        run_dir,
        training_history_identity(
            method.method_id,
            int(resolved["seed"]),
            history_identity_manifest_hash,
        ),
        checkpoint_rows=plan.resume_training_state.get(
            "training_history_rows", ()
        ),
    )
    _write_llm_training_episode_metrics(
        run_dir,
        method,
        [],
        completed_episode_limit=plan.resume_episode,
    )
    _reconcile_rnd_training_episode_metrics(
        run_dir, method, plan.resume_episode
    )
    _reconcile_potential_training_episode_metrics(
        run_dir, method, plan.resume_episode
    )
    _reconcile_routing_training_diagnostics(
        run_dir,
        bool(resolved["training_config"].get("routing_training_diagnostics")),
        plan.resume_episode,
    )
    reconciliation = execute_resume_reconciliation(plan)
    if extension_provenance is not None:
        if not active_manifest_path.exists():
            active_manifest.save_atomic(active_manifest_path)
        extension_provenance.update(
            extended_at=datetime.now(timezone.utc).isoformat(),
            resume_checkpoint=str(checkpoint),
            resume_episode=plan.resume_episode,
            source_checkpoint_training_git_sha=(
                (checkpoint_inspection["metadata"].get("experiment") or {}).get(
                    "latest_training_git_sha",
                    (checkpoint_inspection["metadata"].get("experiment") or {}).get(
                        "git_sha"
                    ),
                )
            ),
        )
        active_manifest_segments = validate_training_manifest_segments(
            run_dir,
            active_manifest_segments,
            current_total_episodes=active_manifest.episode_count,
        )
    config.resume_dir = str(checkpoint)
    write_run_status(run_dir, "RESUMING")
    resolved.update(
        status="RUNNING",
        resumed_at=datetime.now(timezone.utc).isoformat(),
        resume_checkpoint=str(checkpoint),
        resume_episode=plan.resume_episode,
        episodes=int(config.total_episodes),
        training_config=formal_config,
        training_manifest_hash=active_manifest.content_hash,
        training_manifest_path=str(active_manifest_path.relative_to(run_dir)),
        training_manifest_segments=active_manifest_segments,
        training_manifest_segments_semantics=TRAINING_MANIFEST_SEGMENTS_SEMANTICS,
        training_history_identity_manifest_hash=history_identity_manifest_hash,
        training_history_manifest_hash=history_identity_manifest_hash,
        training_history_manifest_hash_semantics=(
            TRAINING_HISTORY_MANIFEST_HASH_SEMANTICS
        ),
        initial_training_git_sha=resolved.get(
            "initial_training_git_sha", resolved.get("git_sha")
        ),
        latest_training_git_sha=invocation_git_sha,
        git_sha=invocation_git_sha,
        effective_movement_agent_configuration=movement_agent_configuration(
            method, config
        ),
    )
    if method.llm_explorer_first_gen_enabled:
        explorer_resolution = dict(resolved.get("llm_explorer") or {})
        explorer_resolution.update(
            method_id=method.method_id,
            prompt_version=first_gen_prompt_version(method.method_id),
            summary_version=LLM_EXPLORER_SUMMARY_VERSION,
            case_selection_version=LLM_EXPLORER_CASE_VERSION,
            cache_version=first_gen_cache_version(method.method_id),
            numerical_output_protocol=(
                first_gen_output_protocol(method.method_id)
            ),
            guidance_max_output_tokens=(
                LLM_EXPLORER_GUIDANCE_MAX_OUTPUT_TOKENS
            ),
        )
        resolved["llm_explorer"] = explorer_resolution
        if explorer_protocol_upgrade is not None:
            checkpoint_explorer_config = (
                (
                    plan.resume_training_state.get("llm_explorer_state")
                    or {}
                ).get("config")
                or {}
            )
            migration = {
                **explorer_protocol_upgrade,
                "source_checkpoint_prompt_version": (
                    checkpoint_explorer_config.get("prompt_version")
                ),
                "source_checkpoint_guidance_max_output_tokens": int(
                    checkpoint_explorer_config.get(
                        "guidance_max_output_tokens", 5_000
                    )
                ),
                "source_checkpoint": str(Path(checkpoint).resolve()),
                "source_checkpoint_episode": int(plan.resume_episode),
                "effective_episode": int(plan.resume_episode) + 1,
                "migrated_at": datetime.now(timezone.utc).isoformat(),
                "migration_git_sha": invocation_git_sha,
            }
            history = list(
                resolved.get("llm_explorer_protocol_migration_history") or ()
            )
            history.append(migration)
            resolved.update(
                llm_explorer_protocol_migration=migration,
                llm_explorer_protocol_migration_history=history,
            )
    elif method.llm_explorer_state_rule_enabled:
        explorer_resolution = dict(resolved.get("llm_explorer") or {})
        explorer_resolution.update(
            prompt_version=LLM_STATE_RULE_PROMPT_VERSION,
            summary_version=LLM_STATE_RULE_SUMMARY_VERSION,
            cache_version=LLM_STATE_RULE_CACHE_VERSION,
            rule_schema_version=STATE_RULE_SCHEMA_VERSION,
            rule_language_version=STATE_RULE_LANGUAGE_VERSION,
            feature_catalog_version=STATE_RULE_FEATURE_CATALOG_VERSION,
        )
        resolved["llm_explorer"] = explorer_resolution
    if extension_provenance is not None:
        history = list(resolved.get("horizon_extension_history") or ())
        history.append(extension_provenance)
        resolved.update(
            horizon_extension_provenance=extension_provenance,
            horizon_extension_history=history,
        )
    reward_step_path = run_dir / "reward_step_records.jsonl"
    resolved["reward_step_records"] = _reward_step_record_metadata(
        getattr(args, "record_reward_steps", False), reward_step_path
    )
    _write_json_atomic(run_dir / "resolved_config.json", resolved)
    if method.llm_explorer_enabled:
        try:
            explorer_path_report = llm_explorer_path_preflight(
                run_dir,
                maximum_episode=int(config.total_episodes),
                **_explorer_preflight_options(method),
            )
            _write_json_atomic(
                run_dir / "llm_explorer_path_preflight.json",
                explorer_path_report,
            )
        except BaseException as exc:
            write_run_status(run_dir, run_state_for_exception(exc), exception=exc)
            raise
    write_run_status(run_dir, "RUNNING")
    try:
        result = train(
            config,
            scenario_manifest=active_manifest,
            method_spec=method,
            training_history_manifest_hash=history_identity_manifest_hash,
            training_run_provenance=_training_run_provenance(resolved),
            llm_artifact_dir=llm_artifact_dir,
            potential_artifact_dir=potential_artifact_dir,
            llm_worker_timeout=float(
                resolved.get("llm_worker_timeout_seconds", 60.0)
            ),
            episode_observer=_resume_training_episode_observer(
                run_dir, method, plan.resume_episode
            ),
            rnd_config=resolved.get("rnd_config"),
            checkpoint_episodes=resolved.get("checkpoint_episodes"),
            llm_explorer_model=(
                resolved.get("llm_explorer") or {}
            ).get("model", "gpt-4o-mini"),
            llm_explorer_timeout=float(
                (resolved.get("llm_explorer") or {}).get(
                    "request_timeout_seconds", 60.0
                )
            ),
            llm_explorer_mock=bool(
                (resolved.get("llm_explorer") or {}).get("mock", False)
            ),
            llm_explorer_log_mode=(resolved.get("llm_explorer") or {}).get(
                "log_mode", method.default_llm_explorer_log_mode
            ),
            mutual_next_hop_guard=saved_guard_enabled,
            reward_step_record_sink=(
                _reward_step_jsonl_sink(reward_step_path)
                if getattr(args, "record_reward_steps", False)
                else None
            ),
        )
        resolved.update(
            status="COMPLETED",
            completed_at=datetime.now(timezone.utc).isoformat(),
            history_rows=len(result["training_history_rows"]),
            dinkelbach_update_count=result["dinkelbach_update_count"],
            resume_reconciliation=reconciliation,
        )
        _write_json(
            run_dir / "run_metadata.json",
            _merge_training_run_metadata(result["run_metadata"], resolved),
        )
        _write_json_atomic(run_dir / "resolved_config.json", resolved)
        write_run_status(run_dir, "COMPLETED")
    except BaseException as exc:
        _record_training_exception(run_dir, resolved, exc)
        raise
    print(json.dumps({"run_directory": str(run_dir), "status": "COMPLETED", "resumed_from": str(checkpoint)}))
    return 0


def _write_evaluation_plots(output_dir, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir()
    x = list(range(1, len(rows) + 1))
    metrics = {
        "energy_efficiency_mbit_per_j": "Energy efficiency (Mbit/J)",
        "timely_goodput_mbits": "Timely goodput (Mbit)",
        "total_mobility_energy_j": "Mobility energy (J)",
    }
    paths = []
    for key, label in metrics.items():
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.plot(x, [float(row[key]) for row in rows])
        axis.set(xlabel="Evaluation episode", ylabel=label)
        axis.grid(True)
        figure.tight_layout()
        path = plot_dir / f"{key}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(str(path))
    return paths


def run_evaluate(args):
    run_dir, resolved, method, training_manifest = _load_run_context(args.run_directory)
    evaluation_routing_mode = normalize_routing_mode(
        args.routing_mode if args.routing_mode is not None else saved_routing_mode(resolved)
    )
    args.mutual_next_hop_guard = (
        "on" if resolve_routing_guard(evaluation_routing_mode, args.mutual_next_hop_guard) else "off"
    )
    (
        evaluation_reassignment_mode,
        evaluation_reassignment_interval_seconds,
    ) = _resolve_evaluation_task_reassignment_settings(
        resolved,
        requested_mode=args.task_reassignment_trigger_mode,
        requested_interval_seconds=args.task_reassignment_interval_seconds,
    )
    checkpoint_required = bool(method.learns_movement or method.learns_routing)
    explicit_checkpoint_episode = args.checkpoint_episode is not None
    if explicit_checkpoint_episode and not checkpoint_required:
        raise ValueError(
            f"{method.method_id} learns neither movement nor routing; "
            "--checkpoint-episode is not applicable"
        )
    llm_artifact_dir, llm_identity, movement_state_dim = _llm_run_artifact(
        run_dir, resolved, method
    )
    potential_artifact_dir, potential_identity = _potential_run_artifact(
        run_dir, resolved, method
    )
    training_manifest_path, _ = resolve_training_manifest(run_dir, resolved)
    training_manifest_segments = _training_manifest_segments_from_resolved(
        run_dir,
        resolved,
        training_manifest_path,
        training_manifest,
    )
    checkpoint_episode = (
        int(
            FORMAL_CHECKPOINT_EPISODE
            if args.checkpoint_episode is None
            else args.checkpoint_episode
        )
        if checkpoint_required
        else None
    )
    if checkpoint_required and checkpoint_episode <= 0:
        raise ValueError("checkpoint episode must be positive")
    checkpoint = (
        run_dir / "checkpoints" / "models" / f"ep_{checkpoint_episode:04d}"
        if checkpoint_required
        else None
    )
    evaluation_episodes = (
        int(args.episodes)
        if args.episodes is not None
        else (1 if args.smoke else FORMAL_EXPERIMENT_DEFAULTS["evaluation_episodes_per_trained_seed"])
    )
    episode_seconds = (
        int(args.episode_seconds)
        if args.episode_seconds is not None
        else (1 if args.smoke else FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"])
    )
    if evaluation_episodes <= 0 or episode_seconds <= 0:
        raise ValueError("evaluation episodes and episode-seconds must be positive")
    manifest_seed = (
        int(args.manifest_seed)
        if args.manifest_seed is not None
        else int(resolved["seed"])
    )
    fixed_num_gt = training_manifest.generation_profile.get("fixed_num_gt")
    manifest = generate_manifest(
        args.split,
        manifest_seed=manifest_seed,
        episode_count=evaluation_episodes,
        num_gt=fixed_num_gt,
    )
    validate_manifest_initial_topologies(
        manifest, episode_count=evaluation_episodes
    )
    expected_training_config = dict(resolved["training_config"])
    inspected = None
    if checkpoint_required:
        _, calibration = load_com_capacity_reference()
        inspected = inspect_model_checkpoint(
            checkpoint,
            allow_safe_constraint_config_mismatch=True,
            movement_state_dim=movement_state_dim,
            joint_action_dim=JOINT_ACTION_DIM,
            routing_state_dim=ROUTING_STATE_DIM + (4 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0),
            # VERIFICATION-ONLY: follow UAV_VERIFY_MOVEMENT_GAMMA (default 1.0).
            td3_gamma=float(FORMAL_EXPERIMENT_DEFAULTS["movement_hyperparameters"]["gamma"]),
            ddqn_gamma=(1.0 if resolved["training_config"].get("delay_constraint_mode") == "episode_rate_global" else 0.99),
            calibration=calibration,
            expected_experiment_metadata={
                "method_spec_fingerprint": method.compatible_fingerprints,
                "training_seed": int(resolved["seed"]),
                **(
                    {"llm_artifact_identity": llm_identity}
                    if llm_identity is not None
                    else {}
                ),
                **(
                    {"potential_artifact_identity": potential_identity}
                    if potential_identity is not None
                    else {}
                ),
            },
            expected_completed_episodes=checkpoint_episode,
            expected_formal_config=expected_training_config,
            current_training_manifest=training_manifest,
            current_training_manifest_segments=training_manifest_segments,
            training_run_directory=run_dir,
            require_episode_directory=True,
            movement_agent_kind=method.agent,
        )
        if llm_identity is not None:
            load_run_artifact(checkpoint, llm_identity)
        if potential_identity is not None:
            load_potential_run_artifact(checkpoint, potential_identity)
    output_dir = _create_unique_leaf(
        run_dir
        / "evaluation"
        / (f"ep_{checkpoint_episode}" if checkpoint_required else "no_checkpoint"),
        "eval",
    )
    if os.name == "nt" and len(str(output_dir.resolve())) >= 200:
        # Long run names push files in this folder past the Windows 260-character limit; the extended-length
        # prefix lifts it for everything written below.
        output_dir = Path("\\\\?\\" + str(output_dir.resolve()))
    reward_step_path = output_dir / "reward_step_records.jsonl"
    reward_step_records = _reward_step_record_metadata(
        getattr(args, "record_reward_steps", False), reward_step_path
    )
    manifest.save(output_dir / "scenario_manifest.json")
    source_movement_config = (
        inspected["metadata"].get("experiment", {}).get("formal_config")
        if inspected is not None
        else resolved["training_config"]
    ) or resolved["training_config"]
    config = TrainingConfig(
        total_episodes=evaluation_episodes,
        **{k:v for k,v in resolved["training_config"].items()
           if k == "delay_constraint_mode" or k.startswith("episode_rate_")
           if k in {field.name for field in fields(TrainingConfig)}},
        routing_mode=evaluation_routing_mode,
        mode="custom",
        episode_seconds=episode_seconds,
        routing_slot_seconds=FORMAL_EXPERIMENT_DEFAULTS["routing_slot_seconds"],
        warmup_joint_transitions=0,
        **{
            key: value
            for key, value in movement_training_contract_metadata(
                source_movement_config
            ).items()
            if key in ("movement_critic_action_encoding", *MOVEMENT_START_FIELDS)
        },
        **normalize_movement_control_config(source_movement_config),
        **{
            name: bool(
                resolved["training_config"].get(name, False)
                if getattr(args, name, None) is None
                else getattr(args, name)
            )
            for name in ("record_movement_diagnostics", "routing_cost_audit")
        },
        # VERIFICATION-ONLY: keep the source run's TD3 delay-cost switch so that
        # delay-off checkpoints pass the contract check (no effect on behavior).
        td3_delay_cost_enabled=bool(resolved["training_config"].get("td3_delay_cost_enabled", True)),
        # VERIFICATION-ONLY (P7): also keep the source run's delay-cost scale and dual step.
        td3_delay_cost_scale_packets=float(resolved["training_config"].get(
            "td3_delay_cost_scale_packets", TD3_DELAY_COST_SCALE_PACKETS)),
        td3_delay_cost_eta=float(resolved["training_config"].get(
            "td3_delay_cost_eta", TD3_DELAY_COST_ETA)),
        batch_size=1,
        enable_model_checkpoints=False,
        enable_full_resume=False,
        enable_plots=False,
        enable_csv=False,
        random_seed=int(resolved["seed"]),
        run_directory=str(output_dir),
        task_reassignment_trigger_mode=(
            evaluation_reassignment_mode
        ),
        task_reassignment_interval_seconds=(
            evaluation_reassignment_interval_seconds
        ),
    )
    # VERIFICATION-ONLY: UAV_VERIFY_DELAY_DIAG=1 streams delay/HOL diagnostics into output_dir.
    _verify_delay_writer = None
    if os.environ.get("UAV_VERIFY_DELAY_DIAG") == "1":
        from delay_diagnostics import DelayDiagnosticRunWriter
        _verify_delay_writer = DelayDiagnosticRunWriter(output_dir).__enter__()
    _verify_delay_kwargs = (
        {"collect_delay_diagnostics": True, "delay_diagnostic_sink": _verify_delay_writer.write_episode}
        if _verify_delay_writer is not None else {}
    )
    result = train(
        config,
        scenario_manifest=manifest,
        method_spec=method,
        evaluation=True,
        **_verify_delay_kwargs,
        formal_evaluation=True,
        checkpoint_dir=checkpoint if checkpoint_required else None,
        expected_checkpoint_episodes=(
            checkpoint_episode if checkpoint_required else None
        ),
        expected_checkpoint_formal_config=(
            expected_training_config if checkpoint_required else None
        ),
        expected_checkpoint_training_manifest=(
            training_manifest if checkpoint_required else None
        ),
        llm_artifact_dir=llm_artifact_dir,
        potential_artifact_dir=potential_artifact_dir,
        llm_worker_timeout=float(
            resolved.get("llm_worker_timeout_seconds", 60.0)
        ),
        rnd_config=resolved.get("rnd_config"),
        llm_explorer_model=(resolved.get("llm_explorer") or {}).get(
            "model", "gpt-4o-mini"
        ),
        llm_explorer_timeout=float(
            (resolved.get("llm_explorer") or {}).get(
                "request_timeout_seconds", 60.0
            )
        ),
        # Evaluation never creates a client or calls the LLM, regardless of
        # the training run's mock/live setting.
        llm_explorer_mock=False,
        llm_explorer_log_mode=(resolved.get("llm_explorer") or {}).get(
            "log_mode", method.default_llm_explorer_log_mode
        ),
        mutual_next_hop_guard=args.mutual_next_hop_guard,
        reward_step_record_sink=(
            _reward_step_jsonl_sink(reward_step_path)
            if getattr(args, "record_reward_steps", False)
            else None
        ),
    )
    if _verify_delay_writer is not None:
        _verify_delay_writer.__exit__(None, None, None)
    formal_evaluation = bool(
        not args.smoke
        and (
            not checkpoint_required
            or checkpoint_episode == FORMAL_CHECKPOINT_EPISODE
        )
        and evaluation_episodes
        == FORMAL_EXPERIMENT_DEFAULTS["evaluation_episodes_per_trained_seed"]
        and episode_seconds == FORMAL_EXPERIMENT_DEFAULTS["episode_seconds"]
    )
    evaluation_reassignment_rows = [
        event
        for evaluation_episode, episode_row in enumerate(
            result["episode_metrics"], start=1
        )
        for event in _task_reassignment_event_rows(
            {
                **episode_row,
                "episode": int(
                    episode_row.get("episode", evaluation_episode)
                ),
            }
        )
    ]
    evaluation_reassignment_path = (
        output_dir / TASK_REASSIGNMENT_EVENT_FILENAME
    )
    _replace_task_reassignment_events(
        evaluation_reassignment_path,
        evaluation_reassignment_rows,
    )
    metadata = {
        **result["run_metadata"],
        "source_run_directory": str(run_dir),
        "source_run_method_id": method.method_id,
        "checkpoint_required": checkpoint_required,
        "checkpoint": str(checkpoint.resolve()) if checkpoint_required else None,
        "checkpoint_path": (
            str(checkpoint.resolve()) if checkpoint_required else None
        ),
        "checkpoint_episode": checkpoint_episode,
        **(inspected["horizon_compatibility"] if inspected is not None else {}),
        "evaluation_invariants": result["evaluation_invariants"],
        "evaluation_manifest": str((output_dir / "scenario_manifest.json").resolve()),
        "evaluation_run_directory": str(output_dir),
        "formal_evaluation": formal_evaluation,
        "smoke_evaluation": bool(args.smoke),
        "movement_ablation": resolved.get("movement_ablation"),
        "source_movement_training_contract": movement_training_contract_metadata(
            source_movement_config
        ),
        "reward_step_records": reward_step_records,
        "task_reassignment_event_artifact": {
            "schema_version": TASK_REASSIGNMENT_EVENT_SCHEMA_VERSION,
            "format": "jsonl",
            "path": str(evaluation_reassignment_path.resolve()),
            "row_count": len(evaluation_reassignment_rows),
        },
        "evaluation_purpose": (
            "formal_checkpoint_evaluation"
            if formal_evaluation and checkpoint_required
            else "formal_random_policy_baseline_evaluation"
            if formal_evaluation
            else "diagnostic_checkpoint_evaluation"
            if checkpoint_required
            else "diagnostic_random_policy_baseline_evaluation"
        ),
        "no_checkpoint_reason": (
            None
            if checkpoint_required
            else "method learns neither movement nor routing; no neural checkpoint state exists"
        ),
        "training_manifest_segments": training_manifest_segments,
        "checkpoint_training_manifest_segment": resolve_training_manifest_segment(
            run_dir,
            training_manifest_segments,
            checkpoint_episode,
            current_total_episodes=int(resolved["training_config"]["total_episodes"]),
        ) if checkpoint_required else None,
    }
    paths = write_evaluation_outputs(
        output_dir,
        result["episode_metrics"],
        metadata,
        episode_context_columns=(
            "task_reassignment_trigger_mode",
            "task_reassignment_interval_seconds",
        ),
    )
    paths["task_reassignment_events"] = evaluation_reassignment_path
    plot_paths = _write_evaluation_plots(output_dir, result["episode_metrics"])
    print(json.dumps({"evaluation_directory": str(output_dir), "outputs": {key: str(value) for key, value in paths.items()}, "plots": plot_paths}))
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "train":
        return run(args)
    if args.command == "resume":
        return run_resume(args)
    if args.command == "evaluate":
        return run_evaluate(args)
    raise RuntimeError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
