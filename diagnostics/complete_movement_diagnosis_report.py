"""Append measurement-scope and smoothing-sensitivity notes to a diagnostic run.

Standalone postprocessing only: this file never imports a simulator or learner,
never changes raw results, and never edits the frozen top-level Python sources.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from movement_diagnosis_analysis import (  # noqa: E402
    REWARD_TERMS,
    clustered_mean_interval,
    clustered_ratio_interval,
    rank_snapshot,
)


SCHEMA_VERSION = "movement-diagnosis-report-supplement-v1"
BEGIN_MARKER = "<!-- BEGIN MOVEMENT DIAGNOSIS SUPPLEMENT -->"
END_MARKER = "<!-- END MOVEMENT DIAGNOSIS SUPPLEMENT -->"
STATUS_BEGIN = "<!-- BEGIN MOVEMENT DIAGNOSIS COVERAGE STATUS -->"
STATUS_END = "<!-- END MOVEMENT DIAGNOSIS COVERAGE STATUS -->"
EXPECTED_CANDIDATES = {"actor", "random_1", "random_2", "random_3", "random_4"}


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _sha(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def _read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def data_dictionary():
    tail = "candidate first movement decision through the true episode terminal; saved prefix excluded"
    whole = "whole episode: saved prefix plus candidate tail"
    fields = {
        "B_mbit": {"unit": "Mbit", "population": tail},
        "energy_j": {"unit": "J", "population": tail},
        "reward_sum": {"unit": "reward units", "population": tail, "precision": "online high-precision component accounting"},
        "discounted_return": {"unit": "reward units", "population": tail, "precision": "online high-precision rewards; first tail reward exponent is zero"},
        "empirical_discounted_return": {"unit": "reward units", "population": tail, "precision": "sum of frozen reference reward labels cast to float32 as in movement replay; first tail exponent is zero"},
        "reward_terms.*": {"unit": "signed contribution to reward", "population": tail},
        "reward_raw_costs.*": {"unit": "see raw cost key: packets or dimensionless geometry", "population": tail},
        "prefix_B_mbit": {"unit": "Mbit", "population": "saved trajectory strictly before the candidate decision"},
        "prefix_energy_j": {"unit": "J", "population": "saved trajectory strictly before the candidate decision"},
        "prefix_reward": {"unit": "reward units", "population": "saved trajectory strictly before the candidate decision"},
        "episode_B_mbit": {"unit": "Mbit", "population": whole},
        "episode_energy_j": {"unit": "J", "population": whole},
        "timely_mbit": {"unit": "Mbit", "population": whole},
        "late_mbit": {"unit": "Mbit", "population": whole},
        "complete_ee_mbit_per_j": {"unit": "Mbit/J", "population": whole, "formula": "episode_B_mbit / episode_energy_j; multiply by 1e6 for bit/J"},
        "system_eligible_packets": {"unit": "packets", "population": whole},
        "system_violated_packets": {"unit": "packets", "population": whole},
        "dvp": {"unit": "probability", "population": whole, "formula": "system_violated_packets / system_eligible_packets; undelivered violations are included"},
        "fov_valid_fraction": {"unit": "fraction", "population": whole + "; assigned pairs at movement boundaries, not packet weighted"},
        "fov_quality": {"unit": "dimensionless", "population": whole + "; assigned-pair boundary snapshots"},
        "actor_control_fraction": {"unit": "fraction", "population": whole},
        "policy_control_fraction": {"unit": "fraction", "population": whole},
        "mean_commanded_speed_mps": {"unit": "m/s", "population": whole},
        "mean_actual_speed_mps": {"unit": "m/s", "population": whole},
        "movement_interval_xy_truncation_fraction": {"unit": "fraction", "population": whole},
        "movement_interval_altitude_truncation_fraction": {"unit": "fraction", "population": whole},
        "q1": {"unit": "learned value in reward units", "population": "restored state and proposed first critic command; primary actor-objective critic"},
        "q2": {"unit": "learned value in reward units", "population": "same first state/action; secondary critic"},
        "q_min": {"unit": "learned value in reward units", "population": "minimum of Q1 and Q2; not the actor objective"},
        "proposed_action": {"unit": "48-D normalized command", "population": "first candidate decision before role mask/projection"},
        "critic_action": {"unit": "48-D normalized command", "population": "first projected/masked policy command, before physical displacement constraints"},
        "critic_encoded_action": {"unit": "48-D raw or 64-D sin/cos critic features", "population": "first critic input; representation follows checkpoint encoding"},
        "actual_executed_action": {"unit": "normalized displacement encoding", "population": "first candidate physical movement interval; diagnostic only, not replay command"},
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "episode_results.jsonl": "Every metric covers the whole episode; start_interval is zero.",
        "snapshot_source_results.jsonl": "Source rollout metrics cover the whole episode; snapshots preserve branch state and the five predeclared candidates. This is not a paired test1 policy result.",
        "candidate_results.jsonl": fields,
        "sensitivity_results.jsonl": {
            "field_scopes": "same as candidate_results.jsonl",
            "continuation": "only the first candidate action stays fixed; later decisions use the frozen lagged target actor plus clipped smoothing noise",
            "noise_seed_aggregation": "two independent smoothing seeds are averaged within each candidate and snapshot before Q1 ranking",
            "snapshot_replay_verified": "False does not mean restore failed here: changed continuation is intentionally not the original deterministic trajectory; check snapshot_state_restored and the paired main deterministic replay",
        },
        "identities": ["group", "checkpoint_episode", "scenario_id", "snapshot_id", "candidate_id"],
        "required_conservation": [
            "prefix_B_mbit + B_mbit == episode_B_mbit",
            "prefix_energy_j + energy_j == episode_energy_j",
            "timely_mbit + late_mbit == episode_B_mbit, not tail B_mbit",
            "sum(signed reward_terms) == high-precision reward_sum",
        ],
        "precision_note": "float32 replay-label empirical return and high-precision online reward accounting may have small rounding differences; they must not be silently interchanged",
    }


def parameter_table(metadata):
    records = []

    def add(label, phase, parameters, checkpoint=None):
        parameters = parameters or {}
        checkpoint = checkpoint or {}
        weights = parameters.get("weights") or {}
        records.append({
            "label": label, "parameter_time": phase, "available": bool(parameters),
            "lambda_ee_mbit_per_j": parameters.get("lambda_ee"),
            "mu_delay": parameters.get("mu_delay"),
            "routing_lambda_cost": parameters.get("lambda_cost"),
            "delay_cost_scale_packets": parameters.get("cost_scale_packets"),
            "weight_c9": weights.get("c9"), "weight_c10": weights.get("c10"),
            "weight_com_range": weights.get("com_range"),
            "movement_gamma": checkpoint.get("movement_gamma"),
            "critic_action_encoding": checkpoint.get("encoding"),
            "actor_had_controlled_environment": checkpoint.get("actor_had_controlled_environment"),
            "source_checkpoint": parameters.get("source_checkpoint") or checkpoint.get("path"),
            "source_episode": parameters.get("source_episode") or checkpoint.get("episode"),
            "mu_reconstruction_verified": parameters.get("mu_reconstruction_verified"),
            "history_transaction_id": parameters.get("history_transaction_id"),
            "raw_parameters": parameters,
        })

    add("test1_common_reference", "fixed_common_reference", metadata.get("reference"))
    for group, checkpoints in sorted((metadata.get("checkpoints") or {}).items()):
        for episode, checkpoint in sorted(checkpoints.items(), key=lambda item: int(item[0])):
            add(f"{group}_ep{int(episode):04d}", "last_critic_update_episode_used", checkpoint.get("last_update_reference"), checkpoint)
            add(f"{group}_ep{int(episode):04d}", "checkpoint_after_episode", checkpoint.get("after_reference"), checkpoint)
    return records


def external_randomness_interpretation(metadata, plan):
    """Describe paired draws and the conditional scope of scene-only CIs.

    This is a read-only interpretation of the current frozen execution
    contract, not a reseeding or a modification of the simulation.
    """
    jobs = plan.get("policy_jobs") or []
    seeds = sorted({job["training_seed"] for job in jobs if job.get("training_seed") is not None})
    scenes = {job.get("scenario_index") for job in jobs if job.get("scenario_index") is not None}
    complete_seed_labels = bool(jobs) and all(job.get("training_seed") is not None for job in jobs)
    shared = complete_seed_labels and len(seeds) == 1 and len(scenes) > 1
    observed = (metadata.get("exogenous_pairing_verification") or {}).get("external_rng_states_equal")
    return {
        "runtime_master_seeds": seeds,
        "all_policy_jobs_have_runtime_seed_labels": complete_seed_labels,
        "scenario_count_in_policy_plan": len(scenes),
        "same_runtime_master_seed_across_scenes": shared if complete_seed_labels else None,
        "within_scene_external_rng_states_equal_observed": observed,
        "traffic_generation": "fixed-interval clocks; no stochastic packet-arrival draws",
        "traffic_event_interpretation": "FOV clocks depend on assignment and sensing validity; COM clocks start at SR mission-assignment time. Different generated packets/times can be endogenous policy effects, not unmatched traffic RNG draws.",
        "channel_draw_contract": "fixed-shape LoS uniforms per movement boundary and normals/exponentials for all potential links per routing slot, before activity/range masks",
        "cross_scene_channel_scope": (
            "Within each RoI-count group, independently launched scenes reuse a common channel latent sequence because their runtime master seed is identical. Layout/scenario variations are independent of this fixed sequence; channel realizations are not independently resampled across those scenes."
            if shared else "Inspect per-job runtime seeds and recorded stream states; this report does not infer independent channel realizations from scenario IDs alone."
        ),
        "confidence_interval_scope": (
            "Scene-cluster CIs describe variation over layouts/scenarios conditional on the configured common channel realization(s); they do not estimate variation over independently resampled fading seeds."
            if shared else "Scene-cluster CIs are not automatically uncertainty over independently resampled fading seeds; verify the runtime seed design."
        ),
        "code_evidence": [
            "HRL_task_aware.train initializes NamedRNGStreams from config.random_seed once per invocation",
            "Simulator.reset_environment records scenario_seed but does not reseed channel streams",
            "Channel_model.ChannelLifecycle.begin_movement_interval and prepare_routing_slot draw all potential-link profiles",
            "Packet_scheduler_v1.PacketEngine.schedule_generation_events uses fixed-interval generation_clocks",
        ],
        "simulation_changed": False,
    }


def actor_training_status(metadata):
    """Read small model metadata only; never deserialize a replay or model."""
    records = []
    for group, checkpoints in sorted((metadata.get("checkpoints") or {}).items()):
        for episode, item in sorted(checkpoints.items(), key=lambda pair: int(pair[0])):
            checkpoint = Path(item["path"]) if item.get("path") else None
            path = checkpoint / "metadata.json" if checkpoint is not None else None
            saved = _read_json(path, {}) if path is not None and path.is_file() else {}
            experiment = saved.get("experiment") or {}
            lifecycle = experiment.get("movement_training_lifecycle") or {}
            config = experiment.get("formal_config") or {}
            actual = lifecycle.get("actor_updates")
            actual = actual if isinstance(actual, int) and not isinstance(actual, bool) and actual >= 0 else None
            threshold = config.get("movement_actor_start_steps")
            if threshold is None:
                threshold = config.get("warmup_joint_transitions")
            horizon = config.get("episode_seconds")
            estimated_steps = int(episode) * float(horizon) if horizon is not None else None
            inferred = estimated_steps > threshold if estimated_steps is not None and isinstance(threshold, (int, float)) else None
            status = ("VERIFIED_ACTOR_UPDATES" if actual else "VERIFIED_NO_ACTOR_UPDATES") if actual is not None else "ACTUAL_COUNTER_UNAVAILABLE"
            records.append({
                "group": group, "checkpoint_episode": int(episode), "status": status,
                "actual_actor_updates": actual,
                "actor_has_gradient_updates_verified": actual > 0 if actual is not None else None,
                "actual_critic_updates": lifecycle.get("critic_updates"),
                "actual_movement_environment_steps": lifecycle.get("movement_environment_steps"),
                "first_actor_update": lifecycle.get("first_actor_update"),
                "first_actor_control": lifecycle.get("first_actor_control"),
                "configured_actor_start_movement_steps": threshold,
                "episode_horizon_seconds": horizon,
                "configured_episode_step_estimate": estimated_steps,
                "inferred_past_actor_start_threshold": inferred,
                "metadata_recorded_actor_had_controlled_environment_inference": item.get("actor_had_controlled_environment"),
                "evidence_path": str(path) if path is not None else None,
                "evidence_sha256": _sha(path) if path is not None else None,
                "counter_source": "checkpoint experiment.movement_training_lifecycle" if actual is not None else None,
                "interpretation": "A schedule/episode inference is not a verified actor-update counter. Missing counters do not mean zero updates.",
            })
    return records


def audit_raw_files(files):
    result = {}
    for name, rows in files.items():
        tail_population = name in {"candidate_results.jsonl", "sensitivity_results.jsonl"}
        maxima = defaultdict(list)
        unknown, failures = defaultdict(int), defaultdict(int)
        for row in rows:
            invariants = row.get("evaluation_invariants")
            if not isinstance(invariants, dict) or not invariants:
                unknown["evaluation_invariants"] += 1
            elif not all(value is True for value in invariants.values()):
                failures["evaluation_invariants"] += 1
            for field in ("all_modules_eval", "reward_parameters_frozen"):
                if row.get(field) is False:
                    failures[field] += 1
                elif row.get(field) is not True:
                    unknown[field] += 1
            if tail_population:
                if row.get("snapshot_state_restored") is False:
                    failures["snapshot_state_restored"] += 1
                elif row.get("snapshot_state_restored") is not True:
                    unknown["snapshot_state_restored"] += 1
            comparisons = {
                "whole_ee_residual_mbit_per_j": (row.get("complete_ee_mbit_per_j"),
                    row.get("episode_B_mbit"), row.get("episode_energy_j")),
            }
            for key, (ee, bits, energy) in comparisons.items():
                ee, bits, energy = _number(ee), _number(bits), _number(energy)
                if ee is None or bits is None or energy is None or energy <= 0:
                    unknown[key] += 1
                else:
                    maxima[key].append(abs(ee - bits / energy))
            values = [_number(row.get(key)) for key in ("timely_mbit", "late_mbit", "episode_B_mbit")]
            if all(value is not None for value in values):
                maxima["whole_timely_plus_late_residual_mbit"].append(abs(values[0] + values[1] - values[2]))
            else:
                unknown["whole_timely_plus_late_residual_mbit"] += 1
            eligible, violated, probability = [_number(row.get(key)) for key in (
                "system_eligible_packets", "system_violated_packets", "dvp")]
            if eligible is not None and eligible > 0 and violated is not None and probability is not None:
                maxima["whole_dvp_residual"].append(abs(probability - violated / eligible))
            else:
                unknown["whole_dvp_residual"] += 1
            if tail_population:
                for prefix, tail, whole, metric in (
                    ("prefix_B_mbit", "B_mbit", "episode_B_mbit", "prefix_tail_B_residual_mbit"),
                    ("prefix_energy_j", "energy_j", "episode_energy_j", "prefix_tail_energy_residual_j"),
                ):
                    values = [_number(row.get(key)) for key in (prefix, tail, whole)]
                    if all(value is not None for value in values):
                        maxima[metric].append(abs(values[0] + values[1] - values[2]))
                    else:
                        unknown[metric] += 1
            terms = row.get("reward_terms") or {}
            values = [_number(terms.get(key)) for key in REWARD_TERMS]
            reward = _number(row.get("reward_sum"))
            if reward is not None and all(value is not None for value in values):
                maxima["signed_reward_sum_residual"].append(abs(math.fsum(values) - reward))
            else:
                unknown["signed_reward_sum_residual"] += 1
            empirical = _number(row.get("empirical_discounted_return"))
            high_precision = _number(row.get("discounted_return"))
            if empirical is not None and high_precision is not None:
                maxima["float32_vs_high_precision_return_gap_descriptive"].append(abs(empirical - high_precision))
        result[name] = {"row_count": len(rows), "max_absolute_residuals": {
            key: max(values) for key, values in sorted(maxima.items())},
            "unknown_measurement_counts": dict(unknown), "failed_invariant_counts": dict(failures)}
    return result


def checkpoint_verification(metadata):
    before = metadata.get("checkpoint_sha256_before") or {}
    after = metadata.get("checkpoint_sha256_after") or {}
    rows = []
    for filename in sorted(set(before) | set(after)):
        current = _sha(Path(filename))
        rows.append({"path": filename, "sha256_before": before.get(filename),
                     "sha256_after": after.get(filename), "sha256_current": current,
                     "recorded_before_after_equal": before.get(filename) == after.get(filename) if filename in before and filename in after else None,
                     "current_matches_recorded": current == before.get(filename) if current is not None and filename in before else None})
    return {"before_after_sets_complete": bool(before) and set(before) == set(after),
            "all_recorded_hashes_unchanged": before == after if before and after else None,
            "current_files_rechecked": sum(row["sha256_current"] is not None for row in rows),
            "all_current_available_hashes_match": all(row["current_matches_recorded"] for row in rows if row["current_matches_recorded"] is not None) if any(row["current_matches_recorded"] is not None for row in rows) else None,
            "files": rows}


def sr_measurement_summary(metadata):
    observed = metadata.get("exogenous_pairing_verification") or {}
    differences = observed.get("sr_path_differences") or []
    distances = [_number(row.get("max_SR_position_difference_m")) for row in differences]
    distances = [value for value in distances if value is not None]
    steps = [_number(row.get("first_different_step")) for row in differences]
    steps = [value for value in steps if value is not None]
    return {
        "checked_policy_pairs": observed.get("paired_policy_rollouts_checked"),
        "external_rng_states_equal": observed.get("external_rng_states_equal"),
        "sr_trajectories_equal": observed.get("sr_trajectories_equal"),
        "different_policy_pairs": len(differences),
        "affected_scenarios": len({row.get("scenario_id") for row in differences}),
        "max_observed_SR_position_difference_m": max(distances) if distances else None,
        "earliest_observed_different_step": min(steps) if steps else None,
        "measured_differences": differences,
        "interpretation": "SR mission targets follow policy-dependent RoI discoveries; preserved endogenous SR paths can differ despite equal channel latent RNG draws. Test1 estimates total policy effects under the original system, not a direct movement effect with SR paths externally clamped.",
    }


def _identity(row):
    return (str(row.get("group")), row.get("checkpoint_episode"),
            str(row.get("scenario_id")), str(row.get("snapshot_id")))


def _job_fingerprint(job):
    # Match the frozen runner's exact serialization, including default spaces.
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def _expanded_branch_jobs(plan, sources, *, sensitivity=False):
    """Pure-data expansion matching the frozen runner; no simulator import."""
    lookup = {str(job["job_directory"]): job for job in plan.get("source_jobs", [])}
    jobs, selected_groups = [], set()
    for source in sources:
        parent = lookup.get(str(source.get("job_directory")))
        if parent is None:
            continue
        for snapshot in source.get("snapshots", []):
            if sensitivity:
                times = parent.get("snapshot_times") or []
                if not times or snapshot.get("actual_time_seconds") != max(times) or source.get("group") in selected_groups:
                    continue
                selected_groups.add(source.get("group"))
            seeds = plan.get("smoothing_seeds", []) if sensitivity else [None]
            for seed in seeds:
                for candidate in snapshot.get("candidates", []):
                    folder = f"{snapshot['snapshot_id']}_{candidate['candidate_id']}"
                    if sensitivity:
                        folder += f"_smooth{seed}"
                    job = {**parent, **candidate,
                           "kind": "sensitivity" if sensitivity else "candidate",
                           "snapshot_times": [], "snapshot_id": snapshot["snapshot_id"],
                           "snapshot_path": snapshot["snapshot_path"],
                           "source_job_directory": source["job_directory"],
                           "continuation_policy": "target_smoothed" if sensitivity else "deterministic_actor",
                           "job_directory": str(Path(parent["job_directory"]).parent / folder)}
                    if seed is not None:
                        job["smoothing_seed"] = seed
                    jobs.append(job)
    return jobs


def coverage_audit(metadata, plan, manifest, files, sources):
    """Audit exact job identities/fingerprints and requested design coverage."""
    episodes = (manifest or {}).get("episodes") or []
    issues = []
    scene_count = (metadata.get("manifest") or {}).get("count")
    if scene_count is None and episodes:
        scene_count = len(episodes)
    if not metadata.get("smoke") and scene_count != 20:
        issues.append("formal design requires 20 validation scenes")
    if scene_count is not None and episodes and len(episodes) != int(scene_count):
        issues.append("manifest episode count disagrees with metadata")
    expected_manifest_hash = (metadata.get("manifest") or {}).get("content_hash")
    if expected_manifest_hash is not None and (manifest or {}).get("content_hash") != expected_manifest_hash:
        issues.append("validation manifest identity disagrees with metadata")
    if manifest:
        unsigned_manifest = {key: value for key, value in manifest.items() if key != "content_hash"}
        computed_hash = hashlib.sha256(json.dumps(unsigned_manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
        if manifest.get("content_hash") != computed_hash:
            issues.append("manifest content hash does not match its actual contents")
    requested_source_coverage = []
    source_jobs_by_directory = {str(job.get("job_directory")): job for job in plan.get("source_jobs") or []}
    for row in sources:
        job = source_jobs_by_directory.get(str(row.get("job_directory")))
        if job is None:
            continue
        snapshots = row.get("snapshots") or []
        wanted_times = job.get("snapshot_times") or []
        observed_times = [snapshot.get("requested_time_seconds", snapshot.get("actual_time_seconds")) for snapshot in snapshots]
        ids = [snapshot.get("snapshot_id") for snapshot in snapshots]
        valid = (sorted(wanted_times) == sorted(observed_times)
                 and len(set(ids)) == len(ids)
                 and all({candidate.get("candidate_id") for candidate in snapshot.get("candidates", [])} == EXPECTED_CANDIDATES
                         and len(snapshot.get("candidates", [])) == 5 for snapshot in snapshots))
        requested_source_coverage.append({"job_directory": str(row.get("job_directory")),
                                          "requested_times_seconds": wanted_times,
                                          "captured_requested_times_seconds": observed_times,
                                          "exact_times_and_candidate_sets": valid})
        if not valid:
            issues.append(f"{row.get('job_directory')}: source snapshot times/candidate sets disagree with plan")

    expected = {
        "policy": plan.get("policy_jobs"),
        "source": plan.get("source_jobs"),
        "candidate": _expanded_branch_jobs(plan, sources) if plan.get("source_jobs") is not None else None,
        "sensitivity": _expanded_branch_jobs(plan, sources, sensitivity=True) if plan.get("source_jobs") is not None else None,
    }
    actual = {"policy": files.get("episode_results.jsonl", []), "source": sources,
              "candidate": files.get("candidate_results.jsonl", []),
              "sensitivity": files.get("sensitivity_results.jsonl", [])}
    phases = {}
    for phase, jobs in expected.items():
        rows = actual[phase]
        wanted = defaultdict(list)
        observed = defaultdict(list)
        for job in jobs or []:
            wanted[str(job.get("job_directory"))].append(job)
        for row in rows:
            observed[str(row.get("job_directory"))].append(row)
        missing = sorted(set(wanted) - set(observed))
        extra = sorted(set(observed) - set(wanted))
        duplicates = sorted(key for key, values in observed.items() if len(values) != 1)
        expected_duplicates = sorted(key for key, values in wanted.items() if len(values) != 1)
        fingerprints, identities, invariants = [], [], []
        for directory in sorted(set(wanted) & set(observed)):
            if len(wanted[directory]) != 1 or len(observed[directory]) != 1:
                continue
            job, row = wanted[directory][0], observed[directory][0]
            if row.get("job_fingerprint") != _job_fingerprint(job):
                fingerprints.append(directory)
            identity_fields = ("policy_id", "group", "checkpoint_episode", "scenario_index")
            for key in identity_fields:
                if key in job and row.get(key) != job[key]:
                    identities.append({"job_directory": directory, "field": key})
            if phase == "policy" and job.get("policy") == "random" and row.get("action_seed") != job.get("action_seed"):
                identities.append({"job_directory": directory, "field": "action_seed"})
            if phase in {"candidate", "sensitivity"}:
                for key in ("snapshot_id", "candidate_id"):
                    if row.get(key) != job.get(key):
                        identities.append({"job_directory": directory, "field": key})
            index = job.get("scenario_index")
            if isinstance(index, int) and 0 <= index < len(episodes):
                scene = episodes[index]
                for key, expected_value in (("scenario_id", scene.get("scenario_id")), ("roi_count", scene.get("num_GT"))):
                    if row.get(key) != expected_value:
                        identities.append({"job_directory": directory, "field": key})
            if row.get("reference") != job.get("reference"):
                identities.append({"job_directory": directory, "field": "frozen_reference_parameters"})
            flags = row.get("evaluation_invariants")
            if (not isinstance(flags, dict) or not flags or not all(value is True for value in flags.values())
                    or row.get("all_modules_eval") is not True or row.get("reward_parameters_frozen") is not True):
                invariants.append(directory)
            if row.get("gamma") != 1 or row.get("terminal") is not True:
                invariants.append(directory)
            if phase == "candidate" and (row.get("snapshot_replay_verified") is not True or row.get("snapshot_state_restored") is not True):
                invariants.append(directory)
            if phase == "sensitivity" and row.get("snapshot_state_restored") is not True:
                invariants.append(directory)
        verified = jobs is not None and not any((missing, extra, duplicates, expected_duplicates, fingerprints, identities, invariants))
        phases[phase] = {"planned_jobs": len(jobs) if jobs is not None else None, "actual_rows": len(rows),
                         "missing_jobs": missing, "unexpected_jobs": extra,
                         "duplicate_result_identities": duplicates, "duplicate_planned_identities": expected_duplicates,
                         "fingerprint_mismatches": fingerprints, "row_identity_mismatches": identities,
                         "failed_or_unavailable_freeze_restore_flags": sorted(set(invariants)),
                         "exact_coverage_verified": verified}

    policy_design = {}
    planned_by_policy = defaultdict(list)
    for job in plan.get("policy_jobs") or []:
        planned_by_policy[str(job.get("policy_id"))].append(job)
    for policy, jobs in sorted(planned_by_policy.items()):
        matched = [row for row in actual["policy"] if str(row.get("policy_id")) == policy]
        scene_seeds = defaultdict(set)
        for row in matched:
            scene_seeds[str(row.get("scenario_id"))].add(row.get("action_seed"))
        random = jobs[0].get("policy") == "random"
        policy_design[policy] = {"planned_scene_indices": sorted({job.get("scenario_index") for job in jobs}),
                                 "actual_scene_count": len(scene_seeds),
                                 "random_action_seed_counts_by_scene": {scene: len(seeds) for scene, seeds in scene_seeds.items()} if random else None,
                                 "scene_seeds_averaged_before_pairing": True if random else None}
        if scene_count is not None and len({job.get("scenario_index") for job in jobs}) != int(scene_count):
            issues.append(f"{policy}: planned scene coverage is incomplete")
        if scene_count is not None and {job.get("scenario_index") for job in jobs} != set(range(int(scene_count))):
            issues.append(f"{policy}: planned scene index set is not the full manifest")
        if random:
            planned_seeds = {job.get("action_seed") for job in jobs}
            if len(planned_seeds) != 3 or None in planned_seeds:
                issues.append("random policy requires 3 independent action seeds")
            if metadata.get("random_action_seeds") is not None and planned_seeds != set(metadata["random_action_seeds"]):
                issues.append("random policy seed set disagrees with metadata")
            if any(seeds != planned_seeds for seeds in scene_seeds.values()):
                issues.append("random policy lacks the same 3 seeds in some completed scenes")
            for index in range(int(scene_count or 0)):
                seeds_at_index = [job.get("action_seed") for job in jobs if job.get("scenario_index") == index]
                if len(seeds_at_index) != 3 or set(seeds_at_index) != planned_seeds:
                    issues.append(f"random policy: scene index {index} does not plan the same 3 unique seeds")
        elif scene_count is not None and len(jobs) != int(scene_count):
            issues.append(f"{policy}: actor must have one planned job per scene")
    configured_policies = {f"{group}_ep{int(episode):04d}" for group, checkpoints in (metadata.get("checkpoints") or {}).items() for episode in checkpoints}
    if configured_policies and set(planned_by_policy) != configured_policies | {"random"}:
        issues.append("policy plan does not cover exactly the configured actor checkpoints plus random")
    for job in plan.get("policy_jobs") or []:
        if metadata.get("reference") is not None and job.get("reference") != metadata["reference"]:
            issues.append("policy plan does not use the declared common reward reference")
        if metadata.get("routing_checkpoint") is not None and job.get("routing_checkpoint") != metadata["routing_checkpoint"]:
            issues.append("policy plan does not use the declared common routing checkpoint")

    requested_snapshots = sum(len(job.get("snapshot_times", [])) for job in plan.get("source_jobs") or [])
    captured_snapshots = sum(len(row.get("snapshots", [])) for row in sources)
    if requested_snapshots != captured_snapshots:
        issues.append("requested source snapshot coverage is incomplete")
    if expected["candidate"] is not None and len(expected["candidate"]) != requested_snapshots * 5:
        issues.append("source snapshots do not expand to the requested five candidates each")
    expected_groups = {str(job.get("group")) for job in plan.get("source_jobs") or []}
    smoothed_groups = {str(job.get("group")) for job in expected["sensitivity"] or []}
    if not metadata.get("smoke"):
        if expected_groups != {"A", "D"}:
            issues.append("formal ranking sources must cover both A and D")
        planned_policy_groups = {job.get("group") for job in plan.get("policy_jobs") or [] if job.get("policy") != "random"}
        if planned_policy_groups != {"A", "D"} or not any(job.get("policy") == "random" for job in plan.get("policy_jobs") or []):
            issues.append("formal policy design requires A, D and the random-action reference")
        if metadata.get("episode_seconds") != 500 or any(job.get("episode_seconds") != 500 for job in plan.get("policy_jobs") or []):
            issues.append("formal policy episodes must run the complete 500-second horizon")
        roi_counts = {roi: sum(scene.get("num_GT") == roi for scene in episodes) for roi in range(2, 9)}
        if not episodes or sum(roi_counts.values()) != 20 or max(roi_counts.values()) - min(roi_counts.values()) > 1:
            issues.append("formal manifest must contain 20 scenes balanced across RoI counts 2 through 8")
        for group in expected_groups:
            group_jobs = [job for job in plan.get("source_jobs") or [] if str(job.get("group")) == group]
            if len({job.get("scenario_index") for job in group_jobs}) != 6 or len(group_jobs) != 6 or any(job.get("snapshot_times") != [50, 150, 300, 450] for job in group_jobs):
                issues.append(f"{group}: formal ranking design requires six source scenes and four predeclared times")
        if len(set(plan.get("smoothing_seeds") or [])) != 2:
            issues.append("formal smoothing sensitivity requires 2 independent noise seeds")
        if smoothed_groups != expected_groups:
            issues.append("formal smoothing sensitivity lacks a requested movement group")
        if len(expected["sensitivity"] or []) != len(expected_groups) * 5 * 2:
            issues.append("formal smoothing sensitivity must cover one five-candidate state per group with two noise seeds")
    required = ("policy", "source", "candidate") if metadata.get("smoke") else ("policy", "source", "candidate", "sensitivity")
    complete = bool(plan.get("policy_jobs")) and bool(plan.get("source_jobs")) and bool(episodes) and all(phases[key]["exact_coverage_verified"] for key in required) and not issues
    return {"status": "COMPLETE_VERIFIED_DESIGN" if complete else "INCOMPLETE_OR_UNVERIFIED",
            "all_required_coverage_verified": complete,
            "declared_execution_status": metadata.get("execution_status"),
            "metadata_status_is_not_coverage_proof": True,
            "scene_count": scene_count, "policy_design": policy_design,
            "requested_snapshots": requested_snapshots, "captured_snapshots": captured_snapshots,
            "source_snapshot_coverage": requested_source_coverage,
            "required_phases": list(required), "phases": phases, "issues": issues}


def factual_policy_tradeoffs(rows):
    """Observed signed deltas and task metrics, without causal classification."""
    from movement_diagnosis_analysis import analyze_policy_rows
    summaries, _ = analyze_policy_rows(rows)
    result = {}
    for policy, summary in summaries.items():
        metrics = summary["metrics"]
        values = {key: metrics[key] for key in ("complete_ee_mbit_per_j", "B_mbit", "energy_j", "dvp", "reward_sum", "fov_valid_fraction", "fov_quality")}
        components = {key: metrics["reward_terms." + key] for key in REWARD_TERMS}
        component_values = [estimate["value"] for estimate in components.values()]
        delta = metrics["reward_sum"]["value"]
        residual = abs(math.fsum(component_values) - delta) if delta is not None and all(value is not None for value in component_values) else None
        result[policy] = {"paired_scene_count": summary["paired_scene_count"],
                          "metric_differences_actor_minus_random": values,
                          "signed_reward_component_differences": components,
                          "signed_delta_sum_residual": residual,
                          "interpretation": "factual paired differences only; reward up and EE down is a tradeoff, not proof of a reward-design error or of its causal contribution to the training gap"}
    return result


def inference_eligibility(metadata, coverage, checkpoint, audit):
    """Conservative report gate; even an eligible run does not prove causality."""
    reasons = []
    if metadata.get("smoke"):
        reasons.append("smoke engineering test")
    if metadata.get("execution_status") != "COMPLETED":
        reasons.append("runner execution is not COMPLETED")
    if not coverage["all_required_coverage_verified"]:
        reasons.append("exact planned coverage/design/fingerprints are incomplete or unverified")
    verification = metadata.get("verification") or {}
    for key in ("no_training_updates", "reward_reconciled", "snapshot_replay"):
        if verification.get(key) is not True:
            reasons.append("runner verification unavailable/failed: " + key)
    if (checkpoint["all_recorded_hashes_unchanged"] is not True or checkpoint["all_current_available_hashes_match"] is not True
            or not checkpoint["files"] or checkpoint["current_files_rechecked"] != len(checkpoint["files"])):
        reasons.append("checkpoint before/after/current hashes are incomplete or inconsistent")
    for filename, result in audit.items():
        if result["failed_invariant_counts"]:
            reasons.append("failed raw invariants: " + filename)
        if result["unknown_measurement_counts"]:
            reasons.append("required raw measurements/flags unavailable: " + filename)
        limits = {"whole_ee_residual_mbit_per_j": 1e-12, "whole_timely_plus_late_residual_mbit": 1e-8,
                  "whole_dvp_residual": 1e-12, "prefix_tail_B_residual_mbit": 1e-8,
                  "prefix_tail_energy_residual_j": 1e-5, "signed_reward_sum_residual": 1e-8}
        for key, limit in limits.items():
            if result["max_absolute_residuals"].get(key, 0) > limit:
                reasons.append("raw conservation/reward residual exceeds tolerance: " + filename + ":" + key)
    return {"formal_descriptive_inference_permitted": not reasons, "reasons": reasons,
            "interpretation": "Eligibility permits interpretation of the measured fixed-condition comparisons, not attribution of the historical training EE gap or proof of a single causal mechanism."}


def _estimate_text(estimate, scale=1):
    if not estimate or estimate.get("value") is None:
        return "未提供"
    value = _format(estimate["value"] * scale)
    interval = estimate.get("ci95")
    if interval is not None:
        value += " [" + ", ".join(_format(bound * scale) for bound in interval) + "]"
    return value


def _coverage_and_tradeoff_text(summary):
    coverage = summary["coverage_audit"]
    lines = ["### 計畫與實際覆蓋：COMPLETED 不代替逐項驗證", "",
             f"逐項覆蓋狀態：`{coverage['status']}`；metadata宣告：`{coverage['declared_execution_status']}`。",
             "比對使用完整 job-directory 集合、原runner序列化的SHA256 job fingerprint、場景／checkpoint／seed／候選身分及freeze/restore旗標。",
             "candidate與sensitivity的計畫由source中已保存的候選動作純資料展開；另獨立核對要求的source場景、時間與五候選，避免缺少source被誤認為較小的完整計畫。", "",
             "| 階段 | 計畫jobs | 實際列 | 缺少 | 多出 | 重複列 | Fingerprint不符 | 身分不符 | 完整一致 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for phase, result in coverage["phases"].items():
        lines.append(f"| {phase} | {result['planned_jobs'] if result['planned_jobs'] is not None else '未提供'} | "
                     f"{result['actual_rows']} | {len(result['missing_jobs'])} | {len(result['unexpected_jobs'])} | "
                     f"{len(result['duplicate_result_identities'])} | {len(result['fingerprint_mismatches'])} | "
                     f"{len(result['row_identity_mismatches'])} | {_yes(result['exact_coverage_verified'])} |")
    lines.extend(["", f"要求snapshot={coverage['requested_snapshots']}，已捕捉={coverage['captured_snapshots']}。正式設計要求20個平衡場景；random的3個action seeds先在同場景內平均，再與各actor配對。",
                  "來源場景才是CI的群集單位；同場景四個snapshot、五個候選及兩個smoothing seeds不是額外獨立場景。"])
    if coverage["issues"]:
        lines.extend([""] + ["- " + issue for issue in coverage["issues"]])
    if not summary["inference_eligibility"]["formal_descriptive_inference_permitted"]:
        lines.extend(["", "**本批尚不允許正式模型品質／主要原因結論。下列表格僅列現有資料的事實性描述；缺項不補值，不採用不完整覆蓋產生的自動方向判讀。**"])
    lines.extend(["", "### 實測取捨：actor 減同場景 random 均值", "",
                  "各欄先計算scene配對差，再跨scene等權平均；方括號為scene-cluster 95% CI（來源場景不足時不提供）。EE為每場景Complete EE之差，不能與 pooled bits/J混稱。",
                  "正reward-component差代表該signed contribution提高，負懲罰變得較不負也會使差值為正。DVP與VS以百分點表示；能耗以J表示。", "",
                  "| Policy | 配對場景 | δEE bit/J | δB Mbit | δ能耗 J | δReward | δDVP 百分點 | δVS有效 百分點 | δVS品質 |",
                  "|---|---:|---|---|---|---|---|---|---|"])
    for policy, result in summary["factual_policy_tradeoffs"].items():
        metrics = result["metric_differences_actor_minus_random"]
        columns = [("complete_ee_mbit_per_j", 1e6), ("B_mbit", 1), ("energy_j", 1),
                   ("reward_sum", 1), ("dvp", 100), ("fov_valid_fraction", 100), ("fov_quality", 1)]
        lines.append(f"| {policy} | {result['paired_scene_count']} | " + " | ".join(_estimate_text(metrics[key], scale) for key, scale in columns) + " |")
    if not summary["factual_policy_tradeoffs"]:
        lines.append("| 尚無完成的actor/random場景配對 | 0 | 未提供 | 未提供 | 未提供 | 未提供 | 未提供 | 未提供 | 未提供 |")
    lines.extend(["", "| Policy | " + " | ".join("δ" + key for key in REWARD_TERMS) + " | Σcomponentδ−δReward絕對殘差 |",
                  "|---|" + "---|" * (len(REWARD_TERMS) + 1)])
    for policy, result in summary["factual_policy_tradeoffs"].items():
        lines.append("| " + policy + " | " + " | ".join(_estimate_text(result["signed_reward_component_differences"][key]) for key in REWARD_TERMS)
                     + " | " + _format(result["signed_delta_sum_residual"]) + " |")
    lines.extend(["", "這些是共同reference reward及指定系統條件下的實測取捨，沒有自動判定reward設計有誤。Reward較高而EE較低，需要同時看DVP／VS等任務收益是否改善及signed components的絕對量級。",
                  "Q1錯序則是另一項固定條件證據，不能由錯序比例直接推得訓練EE落差的解釋率；多個checkpoint／指標的CI為探索性比較，沒有多重比較校正，也沒有以曲線均值代替checkpoint差異的配對CI。",
                  "場景CI衡量這批固定checkpoint對場景的差異，不代表跨訓練seeds的演算法不確定性。A／D同時改變critic編碼及critic起跑時點，兩組之差不能單獨歸因其中一個因子。", ""])
    return lines


def _noise_seed(row, lookup):
    for key in ("smoothing_seed", "noise_seed"):
        if row.get(key) is not None:
            return str(row[key]), "raw_row." + key
    directory = str(row.get("job_directory", ""))
    if directory in lookup:
        return str(lookup[directory]), "sensitivity_plan.json"
    match = re.search(r"_smooth(-?\d+)$", directory.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1])
    if match:
        return match.group(1), "job_directory_suffix"
    return None, "unavailable"


def _group_statistics(observations, kind):
    scenes = [row["scenario_id"] for row in observations]
    metrics = {key: clustered_mean_interval([row[kind].get(key) for row in observations], scenes)
               for key in ("spearman", "top1_correct", "selection_regret",
                           "absolute_actor_suffix_return", "regret_over_abs_actor_suffix_return")}
    metrics["actor_advantage_reversal_fraction"] = clustered_ratio_interval(
        [row[kind]["actor_reversal_count"] for row in observations],
        [row[kind]["actor_predicted_better_count"] for row in observations], scenes)
    return metrics


def _add_effect_size(statistics):
    result = dict(statistics)
    actor = _number(result.get("actor_empirical_return"))
    regret = _number(result.get("selection_regret"))
    magnitude = abs(actor) if actor is not None else None
    result["absolute_actor_suffix_return"] = magnitude
    result["regret_over_abs_actor_suffix_return"] = regret / magnitude if regret is not None and magnitude is not None and magnitude > 1e-12 else None
    result["regret_normalization_unavailable_reason"] = None if result["regret_over_abs_actor_suffix_return"] is not None else "actor tail return unavailable or near zero; relative regret is unstable"
    return result


def main_ranking_effect_sizes(rows):
    snapshots = defaultdict(list)
    for row in rows:
        snapshots[_identity(row)].append(row)
    observations, issues = [], []
    for key, candidates in sorted(snapshots.items(), key=lambda item: str(item[0])):
        unique = {row.get("candidate_id"): row for row in candidates}
        if len(candidates) != 5 or set(unique) != EXPECTED_CANDIDATES or not all(row.get("snapshot_replay_verified") is True for row in candidates):
            issues.append(f"{key[-1]}: main effect-size set incomplete or replay unverified")
            continue
        if any(_number(row.get("q1")) is None or _number(row.get("empirical_discounted_return")) is None for row in candidates):
            issues.append(f"{key[-1]}: main Q1/return unavailable")
            continue
        statistics, _ = rank_snapshot(candidates, q_key="q1")
        statistics = _add_effect_size(statistics)
        chosen = unique[statistics["selected_candidate_id"]]
        statistics["selected_empirical_return"] = chosen["empirical_discounted_return"]
        statistics["best_candidate_empirical_return"] = max(float(row["empirical_discounted_return"]) for row in candidates)
        group, checkpoint, scene, snapshot = key
        observations.append({"group": group, "checkpoint_episode": checkpoint,
                             "scenario_id": scene, "snapshot_id": snapshot,
                             "branch_time_seconds": candidates[0].get("branch_time_seconds"), **statistics})
    grouped = defaultdict(list)
    for row in observations:
        label = f"{row['group']}_ep{int(row['checkpoint_episode']):04d}" if row["checkpoint_episode"] is not None else row["group"]
        grouped[label].append(row)
    summaries = {}
    for label, candidates in sorted(grouped.items()):
        scenes = [row["scenario_id"] for row in candidates]
        metrics = {key: clustered_mean_interval([row.get(key) for row in candidates], scenes)
                   for key in ("selection_regret", "absolute_actor_suffix_return", "regret_over_abs_actor_suffix_return")}
        valid = [row for row in candidates if row.get("absolute_actor_suffix_return") is not None]
        denominator = sum(row["absolute_actor_suffix_return"] for row in valid)
        summaries[label] = {"snapshot_count": len(candidates), "source_scene_count": len(set(scenes)),
                            "statistics": metrics,
                            "descriptive_pooled_regret_over_abs_actor_return": sum(row["selection_regret"] for row in valid) / denominator if denominator > 1e-12 else None,
                            "near_zero_or_unknown_denominator_snapshots": sum(row["regret_over_abs_actor_suffix_return"] is None for row in candidates)}
    return {"groups": summaries, "snapshot_results": observations, "issues": issues,
            "interpretation": "Q1 selection regret is measured in suffix reward units under frozen greedy routing. Dividing by abs(actor suffix empirical return) describes reward scale only, not an explained fraction of Complete EE or of the historical warmup gap. Near-zero/cancelled actor returns make this normalization unstable."}


def summarize_sensitivity(main_rows, sensitivity_rows, *, expected_seeds=None, seed_lookup=None):
    seed_lookup = seed_lookup or {}
    main = defaultdict(list)
    sensitivity = defaultdict(list)
    for row in main_rows:
        main[_identity(row)].append(row)
    for row in sensitivity_rows:
        sensitivity[_identity(row)].append(row)
    issues, observations, seed_sources = [], [], set()
    expected = {str(seed) for seed in expected_seeds} if expected_seeds is not None else None
    for key, rows in sorted(sensitivity.items(), key=lambda item: str(item[0])):
        group, checkpoint, scene, snapshot = key
        deterministic = {row.get("candidate_id"): row for row in main.get(key, [])}
        if len(main.get(key, [])) != 5 or set(deterministic) != EXPECTED_CANDIDATES or not all(row.get("snapshot_replay_verified") is True for row in deterministic.values()):
            issues.append(f"{snapshot}: complete verified main deterministic candidate set unavailable")
            continue
        per_candidate = defaultdict(dict)
        valid = True
        for row in rows:
            seed, source = _noise_seed(row, seed_lookup)
            seed_sources.add(source)
            candidate = row.get("candidate_id")
            invariants = row.get("evaluation_invariants") or {}
            if row.get("reward_parameters_frozen") is False or row.get("all_modules_eval") is False or any(value is False for value in invariants.values()):
                issues.append(f"{snapshot}: sensitivity freeze verification failed")
                valid = False
                break
            if seed is None or row.get("snapshot_state_restored") is not True or candidate not in EXPECTED_CANDIDATES:
                issues.append(f"{snapshot}: missing noise seed, candidate identity, or restored snapshot state")
                valid = False
                break
            if seed in per_candidate[candidate]:
                issues.append(f"{snapshot}/{candidate}: duplicate smoothing seed {seed}; no pseudo-replication allowed")
                valid = False
                break
            if _number(row.get("q1")) is None or _number(row.get("empirical_discounted_return")) is None:
                valid = False
                issues.append(f"{snapshot}/{candidate}: non-finite or unavailable Q1/return")
                break
            per_candidate[candidate][seed] = row
        if not valid or set(per_candidate) != EXPECTED_CANDIDATES:
            if valid:
                issues.append(f"{snapshot}: incomplete five-candidate smoothing set")
            continue
        seed_sets = [set(per_candidate[candidate]) for candidate in sorted(EXPECTED_CANDIDATES)]
        actual_seeds = seed_sets[0]
        if len(actual_seeds) != 2 or any(seeds != actual_seeds for seeds in seed_sets) or (expected is not None and actual_seeds != expected):
            issues.append(f"{snapshot}: each candidate must have the same two configured independent smoothing seeds")
            continue
        averaged, estimates = [], []
        for candidate in sorted(EXPECTED_CANDIDATES):
            candidate_rows = [per_candidate[candidate][seed] for seed in sorted(actual_seeds)]
            q_values = [float(row["q1"]) for row in candidate_rows]
            base_q = _number(deterministic[candidate].get("q1"))
            if base_q is None or any(not math.isclose(q, base_q, rel_tol=1e-12, abs_tol=1e-9) for q in q_values):
                valid = False
                issues.append(f"{snapshot}/{candidate}: Q1 differs across identical first state/action")
                break
            returns = [float(row["empirical_discounted_return"]) for row in candidate_rows]
            averaged.append({"candidate_id": candidate, "q1": base_q,
                             "empirical_discounted_return": mean(returns)})
            estimates.append({"candidate_id": candidate, "q1": base_q,
                              "mean_empirical_return": mean(returns),
                              "noise_seed_sample_standard_deviation": stdev(returns),
                              "noise_seed_count": 2,
                              "individual_noise_returns": [{"seed": seed, "empirical_discounted_return": float(per_candidate[candidate][seed]["empirical_discounted_return"])} for seed in sorted(actual_seeds)]})
        if not valid:
            continue
        main_statistics, _ = rank_snapshot(list(deterministic.values()), q_key="q1")
        smooth_statistics, _ = rank_snapshot(averaged, q_key="q1")
        if main_statistics is None or main_statistics["candidate_count"] != 5:
            issues.append(f"{snapshot}: main Q1/return values unavailable")
            continue
        main_statistics = _add_effect_size(main_statistics)
        smooth_statistics = _add_effect_size(smooth_statistics)
        observations.append({"group": group, "checkpoint_episode": checkpoint,
                             "scenario_id": scene, "snapshot_id": snapshot,
                             "branch_time_seconds": rows[0].get("branch_time_seconds"),
                             "noise_seeds": sorted(actual_seeds),
                             "main_deterministic": main_statistics,
                             "target_smoothed_mean2": smooth_statistics,
                             "candidate_noise_estimates": estimates})
    by_group = defaultdict(list)
    for row in observations:
        checkpoint = row["checkpoint_episode"]
        label = f"{row['group']}_ep{int(checkpoint):04d}" if checkpoint is not None else row["group"]
        by_group[label].append(row)
    groups = {}
    for label, rows in sorted(by_group.items()):
        source_count = len({row["scenario_id"] for row in rows})
        deterministic = _group_statistics(rows, "main_deterministic")
        smoothed = _group_statistics(rows, "target_smoothed_mean2")
        groups[label] = {
            "matched_snapshot_count": len(rows), "source_scene_count": source_count,
            "main_deterministic_matched_only": deterministic,
            "target_smoothed_mean2": smoothed,
            "point_difference_smoothed_minus_main": {
                key: smoothed[key]["value"] - deterministic[key]["value"]
                if smoothed[key]["value"] is not None and deterministic[key]["value"] is not None else None
                for key in smoothed},
            "inference_scope": "single-source-scene local sensitivity only; no confidence intervals or generalization" if source_count < 2 else "source-scene clustered descriptive sensitivity; only two noise seeds per candidate",
            "confidence_intervals_permitted": source_count >= 2,
        }
    return {"status": "NOT_EXECUTED" if not sensitivity_rows else "COMPLETE_MATCHED_SUBSET" if observations else "NO_VALID_MATCHED_SUBSET",
            "raw_row_count": len(sensitivity_rows), "matched_snapshot_count": len(observations),
            "configured_noise_seeds": sorted(expected) if expected is not None else None,
            "noise_seed_identity_sources": sorted(seed_sources), "groups": groups,
            "snapshot_results": observations, "issues": issues,
            "interpretation": "Compares main deterministic online-actor continuation with frozen lagged target actor plus clipped noise, on exactly the same first-action candidates and snapshots. This changes both actor lag and noise; it does not isolate noise alone."}


def _format(value, digits=6):
    numeric = _number(value)
    return "未提供" if numeric is None else f"{numeric:.{digits}g}"


def _yes(value):
    return "是" if value is True else "否" if value is False else "未提供"


def write_sensitivity_figure(output_dir, sensitivity, *, smoke=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(output_dir) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 4, figsize=(17, 5))
    prefix = "SMOKE: " if smoke else ""
    figure.suptitle(prefix + "Target-actor smoothing sensitivity: same snapshots, mean of 2 noise seeds per candidate")
    groups = sensitivity["groups"]
    keys = ("spearman", "top1_correct", "selection_regret", "actor_advantage_reversal_fraction")
    labels = ("Within-state Q1 Spearman", "Q1 top-1 correct fraction", "Q1 selection regret", "Actor-advantage reversal fraction")
    if not groups:
        for axis, label in zip(axes, labels):
            axis.text(.5, .5, "Not executed / no valid matched sensitivity rows\nNo results imputed", ha="center", va="center", transform=axis.transAxes)
            axis.set(title=label, xticks=[], yticks=[])
    else:
        for axis, key, label in zip(axes, keys, labels):
            for index, (group, result) in enumerate(groups.items()):
                estimates = [result["main_deterministic_matched_only"][key], result["target_smoothed_mean2"][key]]
                x = [index - .14, index + .14]
                points = [estimate["value"] for estimate in estimates]
                if all(point is not None for point in points):
                    axis.plot(x, points, color=".65", linewidth=1)
                for position, estimate, color in zip(x, estimates, ("tab:blue", "tab:orange")):
                    if estimate["value"] is None:
                        continue
                    axis.scatter(position, estimate["value"], color=color, zorder=4)
                    if result["confidence_intervals_permitted"] and estimate.get("ci95") is not None:
                        axis.vlines(position, *estimate["ci95"], color=color)
            axis.set_xticks(range(len(groups)), list(groups), rotation=20, ha="right")
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=.2)
        axes[0].plot([], [], color="tab:blue", marker="o", linestyle="", label="Main deterministic (matched subset)")
        axes[0].plot([], [], color="tab:orange", marker="o", linestyle="", label="Target actor + clipped noise mean2")
        axes[0].legend(fontsize=7, loc="best")
    single_scene = any(result["source_scene_count"] < 2 for result in groups.values())
    if single_scene:
        figure.text(.5, .01, "Only 1 source scene per group: CI unavailable; local sensitivity only, no generalization.", ha="center", fontsize=10)
    elif not groups:
        figure.text(.5, .01, "Sensitivity has not been executed; this placeholder is not model-quality evidence.", ha="center", fontsize=10)
    figure.tight_layout(rect=(0, .06, 1, .94))
    paths = []
    for suffix in ("png", "svg"):
        path = directory / ("06_target_smoothing_sensitivity." + suffix)
        figure.savefig(path, dpi=160)
        paths.append(str(path.relative_to(output_dir)))
    plt.close(figure)
    return paths


def _supplement_text(summary):
    status = summary["execution_status"]
    smoke = summary["smoke"]
    observed = summary["observed_verification"]
    sr = summary["sr_measurements"]
    sensitivity = summary["smoothing_sensitivity"]
    lines = [BEGIN_MARKER, "", "## 診斷補充：欄位母體、凍結參數與敏感度", "",
             f"本補充讀取的執行狀態為 `{status}`；"
             + ("**這是 smoke 工程測試，不能據此判定模型品質或主要原因。**" if smoke else "所有敘述僅對已完成且驗證通過的資料有效。"), "",
             "### 欄位範圍：不要混用 tail 與全回合數字", "",
             "測試一的每列從 episode 開始執行，所有結果均為完整回合。測試二及 smoothing sensitivity 的列混合以下兩種母體：", "",
             "| 欄位 | 計算範圍 |", "|---|---|",
             "| `B_mbit`、`energy_j`、`reward_sum`、`discounted_return`、`empirical_discounted_return`、`reward_terms`、`reward_raw_costs` | 候選第一步至真正 terminal 的 **tail/suffix**，不含已保存 prefix。 |",
             "| `episode_B_mbit`、`episode_energy_j`、`complete_ee_mbit_per_j` | **prefix＋tail** 全回合。Complete EE=`episode_B_mbit/episode_energy_j`，轉 bit/J 再乘10⁶。 |",
             "| `timely_mbit`、`late_mbit` | 全回合；兩者相加等於 `episode_B_mbit`，不是 tail `B_mbit`。 |",
             "| `system_eligible_packets`、`system_violated_packets`、`dvp` | 全回合，包括仍未送達的違規封包。 |",
             "| VS 有效性／品質、actor/policy控制比例、速度與裁切統計 | 全回合 prefix＋tail；VS母體是 movement boundary 的 assigned pairs，不是 packet-weighted captures。 |",
             "| `prefix_B_mbit`、`prefix_energy_j`、`prefix_reward` | 候選動作前已完成的共用 prefix。 |",
             "| Q1/Q2/min Q、proposed/critic/actual action | 同一還原狀態的第一個候選 movement action；actor objective 以 Q1 為主。 |", "",
             "核帳使用較高精度的 online reward/components。`empirical_discounted_return` 則先把 reference reward label cast為 float32，"
             "與 movement replay 的訓練標籤一致，再從第一個 tail reward 的指數0開始累計。兩者小幅尾差屬不同精度的表示，"
             "不能默默互換，也不能把 prefix reward 加進 Q(s,a) 的 tail 回報。精確欄位字典及守恆檢查見 "
             "[data_dictionary.json](data_dictionary.json)、[supplementary_summary.json](supplementary_summary.json)。", "",
             "### SR：實測外生亂數與內生路徑須分開", "",
             f"已檢查政策配對數：{sr['checked_policy_pairs'] if sr['checked_policy_pairs'] is not None else '未提供'}；"
             f"channel外生RNG states一致：{_yes(sr['external_rng_states_equal'])}；實際SR trajectories一致：{_yes(sr['sr_trajectories_equal'])}。"]
    scope_index = lines.index("### 欄位範圍：不要混用 tail 與全回合數字")
    lines[scope_index:scope_index] = _coverage_and_tradeoff_text(summary)
    if sr["sr_trajectories_equal"] is False:
        lines.append(f"實測有 {sr['different_policy_pairs']} 組政策配對、{sr['affected_scenarios']} 個場景的SR路徑不同；"
                     f"最早分歧step={_format(sr['earliest_observed_different_step'])}，最大位置差={_format(sr['max_observed_SR_position_difference_m'])}m。"
                     "SR任務目標由政策影響的RoI發現事件決定，路徑是保留原系統規則後的內生結果。"
                     "因此測試一衡量共同外生channel draws下的整體政策效果，**沒有達成外部夾住SR路徑不變的直接movement效果比較**。")
    elif sr["sr_trajectories_equal"] is True:
        lines.append("在本批已檢查的配對內，實際SR路徑一致；不應推廣到未檢查的場景或更長horizon。"
                     "系統中的SR任務規則仍依RoI發現而變，不代表SR路徑在模型中一律外生固定。")
    else:
        lines.append("尚未提供SR配對量測，不能聲稱實際SR路徑相同。共同seed本身不構成這項驗證。")
    randomness = summary["external_randomness_interpretation"]
    lines.extend(["", "即使channel latent draws一致，幾何位置不同仍會合法地改變實際link capacity。"
                  "本補充未改寫SR運動、RoI事件或任何simulation行為。", "",
                  "### 外生配對與跨場景CI的條件範圍", "",
                  "封包生成使用固定間隔clock，沒有Poisson等隨機到達抽樣。FOV clock由assignment及當時感測有效性啟停，"
                  "COM clock從SR任務指派時間啟動；策略造成封包數或時刻不同，是原模型的內生效果，不能當作traffic RNG未配對。"
                  "Channel則在每movement boundary／routing slot對所有potential links抽固定形狀的外生亂數，之後才套幾何與活動限制。", "",
                  f"Policy jobs記錄的runtime master seeds：`{randomness['runtime_master_seeds']}`；"
                  f"所有場景共用一個runtime master seed：{_yes(randomness['same_runtime_master_seed_across_scenes'])}。"])
    if randomness["same_runtime_master_seed_across_scenes"] is True:
        lines.append("目前每個scene job獨立啟動train但沿用相同training_seed；manifest的scenario_seed決定layout，"
                     "不會重新seed channel。因此同RoI數的不同場景共用channel latent序列。"
                     "**場景群集CI是給定這些共同channel realization下的layout／場景差異，不是跨獨立fading seeds的不確定性。**"
                     "同場景actor/random的外生配對仍另以逐步RNG states核對；不能從跨場景共用亂數反推配對未完成。")
    else:
        lines.append("不能只憑scenario ID或manifest seed推定每場景channel獨立；需核對各job的runtime seed及stream states。"
                     "此處沒有重新seed或改動既定場景。")
    lines.extend(["", "### 實際使用參數與checkpoint儲存後參數", "",
                  "### 實際使用參數與checkpoint儲存後參數", "",
                  "測試一所有actor與random使用共同reference。測試二及sensitivity使用該checkpoint最後一次critic更新所在episode的 **used** 參數，"
                  "不能以episode結束更新後的 λ／dual替代來檢驗舊Q。`mu_delay`與routing `lambda_cost`是不同機制的參數，"
                  "數值相等時也不能混稱。", "",
                  "| 來源 | 時點 | λEE Mbit/J | μdelay | Routing λcost | Delay scale packets | γ | Encoding |",
                  "|---|---|---:|---:|---:|---:|---:|---|"])
    for row in summary["parameter_table"]:
        lines.append(f"| {row['label']} | {row['parameter_time']} | {_format(row['lambda_ee_mbit_per_j'])} | "
                     f"{_format(row['mu_delay'])} | {_format(row['routing_lambda_cost'])} | "
                     f"{_format(row['delay_cost_scale_packets'])} | {_format(row['movement_gamma'])} | "
                     f"{row['critic_action_encoding'] or '未提供'} |")
    lines.extend(["", "| 來源 | 時點 | C9 weight | C10 weight | COM range weight | Actor曾接管（依設定推定） | μ重建驗證 |",
                  "|---|---|---:|---:|---:|---|---|"])
    for row in summary["parameter_table"]:
        lines.append(f"| {row['label']} | {row['parameter_time']} | {_format(row['weight_c9'])} | "
                     f"{_format(row['weight_c10'])} | {_format(row['weight_com_range'])} | "
                     f"{_yes(row['actor_had_controlled_environment'])} | {_yes(row['mu_reconstruction_verified'])} |")
    lines.extend(["", "### Actor訓練狀態：實際counter與設定推定分開", "",
                  "下表只讀取所選model checkpoint的小型metadata，不載入replay或模型。"
                  "有movement lifecycle時才列實際actor更新次數；缺欄位標未提供，不能以回合數推定值冒充counter，也不能當作零更新。", "",
                  "| Checkpoint | Counter狀態 | 實際actor updates | 實際critic updates | 依設定已過actor門檻 |",
                  "|---|---|---:|---:|---|"])
    for row in summary["actor_training_status"]:
        actual_actor = str(row["actual_actor_updates"]) if row["actual_actor_updates"] is not None else "未提供"
        actual_critic = str(row["actual_critic_updates"]) if row["actual_critic_updates"] is not None else "未提供"
        lines.append(f"| {row['group']}_ep{row['checkpoint_episode']:04d} | {row['status']} | "
                     f"{actual_actor} | {actual_critic} | {_yes(row['inferred_past_actor_start_threshold'])} |")
        if row["actor_has_gradient_updates_verified"] is False:
            lines.append(f"**{row['group']}_ep{row['checkpoint_episode']:04d}的metadata明確記錄actor尚無梯度更新；不可稱為已訓練actor。**")
    lines.extend(["", "完整來源checkpoint路徑、history transaction與未刪減參數物件保存在supplement JSON。"
                  "本補充不把缺少的係數填成零。", "", "### 排序錯誤的effect size：不等於已解釋EE落差", "",
                  "Selection regret保留原始suffix reward單位，並除以該snapshot actor的 `abs(empirical_discounted_return)` 描述尺度。"
                  "這個比率不是Complete EE損失比例，也不是暖機約25–30% EE差距的解釋率。actor回報接近零或正負項抵消時，"
                  "相對值會不穩定；分母小於等於10⁻¹²者顯示未提供，保留絕對regret與分母供檢查。", ""])
    effects = summary["main_ranking_effect_sizes"]
    if effects["groups"]:
        lines.extend(["| Policy | Snapshot/來源場景 | Mean Q1 regret | Mean actor suffix abs(G) | Mean regret/abs(G) | Sum regret/Sum abs(G) | 近零／未知分母數 |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for group, result in effects["groups"].items():
            stats = result["statistics"]
            lines.append(f"| {group} | {result['snapshot_count']}/{result['source_scene_count']} | "
                         f"{_format(stats['selection_regret']['value'])} | "
                         f"{_format(stats['absolute_actor_suffix_return']['value'])} | "
                         f"{_format(stats['regret_over_abs_actor_suffix_return']['value'])} | "
                         f"{_format(result['descriptive_pooled_regret_over_abs_actor_return'])} | "
                         f"{result['near_zero_or_unknown_denominator_snapshots']} |")
    else:
        lines.append("尚無完整且重播驗證通過的main snapshot可計算effect size。")
    lines.extend(["", "原critic資料來自含探索、持續共同學習的routing；測試二依指定診斷條件使用frozen greedy routing。"
                  "因此只能判讀**該固定條件下的動作排序**，不能宣稱精確重現訓練當時的stochastic routing後續分布。"
                  "這是data-policy mismatch限制，不是已確認的程式bug。", "",
                  "### Target-actor smoothing敏感度：先在候選內平均兩個noise seeds", ""])
    if not sensitivity["groups"]:
        lines.append("**尚無有效完成的sensitivity資料。** 未用主deterministic資料冒充smoothing結果，亦未捏造CI或敏感度結論。")
    else:
        lines.extend(["比較只使用sensitivity也完成的相同snapshot與五個第一步候選，沒有拿全部main snapshots平均與單一sensitivity snapshot比較。"
                      "每個候選先平均兩個獨立noise seeds的empirical return，再以原Q1做Spearman、top-1、regret與actor/random錯序統計。"
                      "後續policy同時變為lagged target actor及clipped noise，這不是單獨noise的因果效果。"
                      "此小樣本敏感度只處理movement continuation的差異；routing仍為frozen greedy，**沒有消除routing data-policy mismatch**。", "",
                      "| Group | Snapshot/來源場景 | Continuation | Q1 Spearman | Top1 | Regret | Actor suffix abs(G) | Regret/abs(G) | Actor優勢錯序比例 |",
                      "|---|---|---|---:|---:|---:|---:|---:|---:|"])
        for group, result in sensitivity["groups"].items():
            for kind, label in (("main_deterministic_matched_only", "main deterministic matched"), ("target_smoothed_mean2", "target actor＋noise mean2")):
                stats = result[kind]
                lines.append(f"| {group} | {result['matched_snapshot_count']}/{result['source_scene_count']} | {label} | "
                             f"{_format(stats['spearman']['value'])} | {_format(stats['top1_correct']['value'])} | "
                             f"{_format(stats['selection_regret']['value'])} | {_format(stats['absolute_actor_suffix_return']['value'])} | "
                             f"{_format(stats['regret_over_abs_actor_suffix_return']['value'])} | {_format(stats['actor_advantage_reversal_fraction']['value'])} |")
            if result["source_scene_count"] < 2:
                lines.append(f"\n{group}只有1個來源場景：**不提供CI，不把2個noise seeds或5個候選當成獨立場景，不作跨場景泛化。**")
    if sensitivity["issues"]:
        lines.extend(["", "未採用／不足資料："] + ["- " + issue for issue in sensitivity["issues"]])
    lines.extend(["", "![Target-actor smoothing敏感度](figures/06_target_smoothing_sensitivity.png)", "",
                  "### 驗證狀態、權重SHA與尚未確認的原因", "",
                  "```json", json.dumps(observed, ensure_ascii=False, indent=2), "```", "",
                  "| Checkpoint檔案 | Before SHA256 | After SHA256 | 本機再讀一致 |",
                  "|---|---|---|---|"])
    for row in summary["checkpoint_verification"]["files"]:
        lines.append(f"| `{row['path']}` | `{row['sha256_before'] or '未提供'}` | `{row['sha256_after'] or '未提供'}` | {_yes(row['current_matches_recorded'])} |")
    lines.extend(["", "尚未確認：單一場景smoothing敏感度不能證明全驗證分布的Q準確性；錯序與reward/EE取捨可以同時存在，"
                  "都不能自動被指定為暖機差距的唯一或主要成因；錯序比例高也可能只有很小的reward-regret effect size。"
                  "原訓練曲線亦混入探索、routing共同學習與場景差異，smoothing敏感度不消除routing data-policy mismatch。"
                  "若SR路徑實測不同，還需保留上述整體效果／直接效果限制。", "",
                  "正式方向判讀仍需主報告的完整scene配對資料及群集CI；本補充不改reward、不重訓、不改simulation。", "",
                  f"後處理source SHA256：`{summary['postprocess_provenance']['source_sha256']}`。原始輸入SHA與統計母體保存在supplement JSON。", "",
                  END_MARKER])
    return "\n".join(lines)


def _append_idempotently(path, block):
    original = path.read_text(encoding="utf-8") if path.is_file() else "# Movement診斷\n\n主報告尚未產生。\n"
    if (BEGIN_MARKER in original) != (END_MARKER in original):
        raise ValueError("existing supplement has an incomplete marker pair; report was not overwritten")
    if BEGIN_MARKER in original:
        pattern = re.escape(BEGIN_MARKER) + r".*?" + re.escape(END_MARKER)
        updated, count = re.subn(pattern, lambda _: block, original, flags=re.DOTALL)
        if count != 1:
            raise ValueError("existing report has duplicate supplement blocks")
    else:
        updated = original.rstrip() + "\n\n" + block + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(path)


def _set_status_banner(path, summary):
    original = path.read_text(encoding="utf-8")
    if (STATUS_BEGIN in original) != (STATUS_END in original):
        raise ValueError("existing coverage status has an incomplete marker pair")
    if STATUS_BEGIN in original:
        original, count = re.subn(re.escape(STATUS_BEGIN) + r".*?" + re.escape(STATUS_END), "", original, flags=re.DOTALL)
        if count != 1:
            raise ValueError("existing report has duplicate coverage status blocks")
    eligibility = summary["inference_eligibility"]
    if summary["smoke"]:
        heading = "**SMOKE工程測試：不能作正式模型品質、訓練劣化主因或因果結論。**"
    elif not eligibility["formal_descriptive_inference_permitted"]:
        heading = "**正式診斷未完成／驗證不足：不能作正式模型品質或主要原因結論。**"
    else:
        heading = "**完整計畫覆蓋與凍結驗證已核對；結果僅描述指定固定條件，仍不構成歷史EE落差的因果歸因。**"
    block = [STATUS_BEGIN, heading,
             "資料覆蓋狀態：`" + summary["coverage_audit"]["status"] + "`。Runner的COMPLETED標記本身不代表所有要求已完成。"]
    if eligibility["reasons"]:
        block.extend(["", "未達正式判讀條件："] + ["- " + reason for reason in eligibility["reasons"]])
        block.extend(["", "下文可能保留主分析自動生成的方向或CI文字；本置頂狀態優先，不得以不完整結果作正式推論。"])
    block.extend([STATUS_END, "", original.lstrip()])
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(block), encoding="utf-8")
    temporary.replace(path)


def complete_report(output_dir):
    output_dir = Path(output_dir).resolve()
    metadata_path = output_dir / "diagnosis_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"diagnostic metadata is missing: {metadata_path}")
    metadata = _read_json(metadata_path, {})
    filenames = ("episode_results.jsonl", "snapshot_source_results.jsonl", "candidate_results.jsonl", "sensitivity_results.jsonl")
    files = {name: _read_rows(output_dir / name) for name in filenames}
    plan = _read_json(output_dir / "diagnosis_plan.json", {})
    manifest = _read_json(output_dir / "scenario_manifest.json", {})
    sensitivity_plan = _read_json(output_dir / "sensitivity_plan.json", [])
    if isinstance(sensitivity_plan, dict):
        sensitivity_plan = sensitivity_plan.get("jobs", [])
    lookup = {str(job["job_directory"]): job["smoothing_seed"] for job in sensitivity_plan if job.get("smoothing_seed") is not None}
    sensitivity = summarize_sensitivity(files["candidate_results.jsonl"], files["sensitivity_results.jsonl"], expected_seeds=plan.get("smoothing_seeds"), seed_lookup=lookup)
    checkpoint = checkpoint_verification(metadata)
    audit = audit_raw_files(files)
    coverage = coverage_audit(metadata, plan, manifest, files, files["snapshot_source_results.jsonl"])
    dictionary = data_dictionary()
    summary = {
        "schema_version": SCHEMA_VERSION, "execution_status": metadata.get("execution_status", "未提供"),
        "smoke": bool(metadata.get("smoke", False)), "parameter_table": parameter_table(metadata),
        "actor_training_status": actor_training_status(metadata),
        "external_randomness_interpretation": external_randomness_interpretation(metadata, plan),
        "sr_measurements": sr_measurement_summary(metadata), "smoothing_sensitivity": sensitivity,
        "main_ranking_effect_sizes": main_ranking_effect_sizes(files["candidate_results.jsonl"]),
        "coverage_audit": coverage,
        "inference_eligibility": inference_eligibility(metadata, coverage, checkpoint, audit),
        "factual_policy_tradeoffs": factual_policy_tradeoffs(files["episode_results.jsonl"]),
        "raw_population_audits": audit, "checkpoint_verification": checkpoint,
        "observed_verification": {
            "runner_declared": metadata.get("verification"),
            "snapshot_replay_verification": metadata.get("snapshot_replay_verification"),
            "raw_row_counts": {name: len(rows) for name, rows in files.items()},
            "raw_failed_invariant_counts": {name: result["failed_invariant_counts"] for name, result in audit.items()},
            "raw_unknown_measurement_counts": {name: result["unknown_measurement_counts"] for name, result in audit.items()},
            "checkpoint_recorded_hashes_unchanged": checkpoint["all_recorded_hashes_unchanged"],
            "checkpoint_current_available_hashes_match": checkpoint["all_current_available_hashes_match"],
        },
        "postprocess_provenance": {
            "source_path": str(Path(__file__).resolve()), "source_sha256": _sha(Path(__file__)),
            "input_sha256": {name: _sha(output_dir / name) for name in (*filenames, "diagnosis_metadata.json", "diagnosis_plan.json", "scenario_manifest.json", "sensitivity_plan.json")},
            "operation": "derived report/statistics only; raw results, checkpoints and frozen simulation Python unchanged",
        },
    }
    summary["sensitivity_figures"] = write_sensitivity_figure(output_dir, sensitivity, smoke=summary["smoke"])
    _write_json(output_dir / "data_dictionary.json", dictionary)
    _write_json(output_dir / "supplementary_summary.json", summary)
    _append_idempotently(output_dir / "report_zh_TW.md", _supplement_text(summary))
    _set_status_banner(output_dir / "report_zh_TW.md", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    result = complete_report(args.output_dir)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "coverage_status": result["coverage_audit"]["status"], "formal_inference_permitted": result["inference_eligibility"]["formal_descriptive_inference_permitted"], "sensitivity_status": result["smoothing_sensitivity"]["status"], "matched_snapshots": result["smoothing_sensitivity"]["matched_snapshot_count"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
