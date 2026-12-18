"""Observational movement diagnostics; no random draws or control changes."""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import math
import json
from pathlib import Path

import numpy as np


SCHEMA_VERSION = "movement-control-observation-v1"
ENDPOINT_SEMANTICS = {
    "speed": "v_xy=5*(a+1) m/s; -1=0, +1=10",
    "heading": "theta=pi*a radians; both endpoints point along -x; endpoint proximity is a circular coordinate boundary, not physical angular magnitude",
    "vertical": "v_z=2*a m/s; -1=-2, +1=+2",
    "replay": "projected noisy policy command; Search/Hover blocks masked",
    "execution": "Search may override velocity; map/altitude/gateway projection may shorten displacement",
}


class MovementTrainingLifecycle:
    """Global completed-step clocks and first-event markers, saved on resume."""

    def __init__(self, state=None):
        self.data = copy.deepcopy(state) if state else {
            "schema_version": 1,
            "movement_environment_steps": 0,
            "critic_updates": 0,
            "actor_updates": 0,
            "target_critic_updates": 0,
            "target_actor_updates": 0,
            "behavior_source_counts": {},
            "first_critic_update": None,
            "first_actor_update": None,
            "first_actor_control": None,
            "first_actor_control_with_active_uav": None,
        }
        self.data.setdefault("first_actor_control_with_active_uav", None)
        if self.data.get("schema_version") != 1:
            raise ValueError("incompatible movement lifecycle schema")

    def observe_control(self, completed_before, episode, interval, source, active_uav_count=0):
        counts = self.data["behavior_source_counts"]
        counts[source] = counts.get(source, 0) + 1
        if source == "actor" and self.data["first_actor_control"] is None and not self.data.get("first_events_before_resume_unknown"):
            self.data["first_actor_control"] = {
                "completed_steps_before_action": int(completed_before),
                "movement_step": int(completed_before) + 1,
                "episode": int(episode) + 1,
                "episode_time_seconds": float(interval),
            }
        if source == "actor" and active_uav_count > 0 and self.data["first_actor_control_with_active_uav"] is None and not self.data.get("first_events_before_resume_unknown"):
            self.data["first_actor_control_with_active_uav"] = {
                "completed_steps_before_action": int(completed_before),
                "movement_step": int(completed_before) + 1,
                "episode": int(episode) + 1,
                "episode_time_seconds": float(interval),
                "active_uav_count": int(active_uav_count),
            }

    def observe_update(self, completed_steps, episode, interval, agent):
        previous = dict(self.data)
        self.data.update({
            "movement_environment_steps": int(completed_steps),
            "critic_updates": int(agent.num_critic_update_iteration),
            "actor_updates": int(agent.num_actor_update_iteration),
            "target_critic_updates": int(getattr(
                agent, "num_target_critic_update_iteration", agent.num_actor_update_iteration
            )),
            "target_actor_updates": int(getattr(
                agent, "num_target_actor_update_iteration", agent.num_actor_update_iteration
            )),
        })
        for kind in ("critic", "actor"):
            if self.data[f"{kind}_updates"] > previous[f"{kind}_updates"]:
                key = f"first_{kind}_update"
                if self.data[key] is None and not self.data.get("first_events_before_resume_unknown"):
                    self.data[key] = {
                        "completed_movement_steps": int(completed_steps),
                        "episode": int(episode) + 1,
                        "episode_time_seconds": float(interval + 1),
                    }

    def state_dict(self):
        return copy.deepcopy(self.data)


def role_names(state, num_uav):
    # Authoritative local block has 17 fields; derive it rather than hardcode.
    from movement_feature_schema import LOCAL_MOVEMENT_DIM, TASK_TYPES
    blocks = np.asarray(state)[:num_uav * LOCAL_MOVEMENT_DIM].reshape(num_uav, LOCAL_MOVEMENT_DIM)
    return ["+".join(name for name, flag in zip(TASK_TYPES, row[:4]) if flag > .5) or "None" for row in blocks]


def write_episode_observation(run_directory, name, episode, summary, rows=None):
    """Atomic per-episode outputs avoid duplicate rows after boundary resume."""
    if run_directory is None:
        return None
    directory = Path(run_directory) / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ep_{int(episode):04d}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    if rows is not None:
        detail = path.with_suffix(".jsonl")
        temporary = detail.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(detail)
    return str(path)


def _action_summary(values):
    if not values:
        return {"sample_count": 0}
    a = np.asarray(values, dtype=np.float64)
    result = {"sample_count": int(len(a))}
    for index, name in enumerate(("speed", "heading", "vertical")):
        result[name] = {
            "positive_saturation_fraction": float(np.mean(a[:, index] > .99)),
            "negative_saturation_fraction": float(np.mean(a[:, index] < -.99)),
            "mean": float(a[:, index].mean()),
        }
    moving = a[:, 0] > -.999
    angles = np.pi * a[moving, 1]
    if len(angles):
        z = np.mean(np.exp(1j * angles))
        result["moving_heading_resultant"] = float(abs(z))
        result["moving_heading_mean_radians"] = float(np.angle(z))
    else:
        result["moving_heading_resultant"] = None
        result["moving_heading_mean_radians"] = None
    return result


class MovementEpisodeDiagnostics:
    def __init__(self, episode, scenario_id, num_uav):
        self.episode = int(episode) + 1
        self.scenario_id = scenario_id
        self.num_uav = int(num_uav)
        self.rows = []
        self.substeps = Counter()
        self.clipped = Counter()
        self.command = defaultdict(list)
        self.raw = defaultdict(list)
        self.executed = defaultdict(list)
        self.by_uav = defaultdict(list)
        self.sensing = []
        self.q_probes = []

    def observe_substep(self, roles, commands, proposals, dt):
        for uid, proposal in enumerate(proposals):
            expected = np.asarray(commands[uid], dtype=float) * dt
            actual = np.asarray(proposal["new_position"]) - np.asarray(proposal["old_position"])
            role = roles[uid]
            self.substeps[role] += 1
            if not np.allclose(expected[:2], actual[:2], rtol=0, atol=1e-7):
                self.clipped[(role, "xy")] += 1
            if not np.isclose(expected[2], actual[2], rtol=0, atol=1e-7):
                self.clipped[(role, "z")] += 1
            if proposal.get("gateway_projection_applied", False):
                self.clipped[(role, "gateway")] += 1

    def observe_interval(self, *, completed_before, interval, roles, mask,
                         raw_actor, command, velocity, initial, final, snapshot,
                         behavior_source):
        from centralized_movement import executed_joint_action_from_displacement
        a = np.asarray(command).reshape(self.num_uav, 3)
        raw = None if raw_actor is None else np.asarray(raw_actor).reshape(self.num_uav, 3)
        actual = np.asarray(final) - np.asarray(initial)
        executed = executed_joint_action_from_displacement(initial, final, 1.0).reshape(self.num_uav, 3)
        for uid, role in enumerate(roles):
            # Unowned raw outputs are ignored by the environment and are not
            # included in policy saturation statistics.
            if bool(mask[uid]):
                self.command[role].append(a[uid].tolist())
                self.executed[role].append(executed[uid].tolist())
                self.by_uav[(role, uid)].append(a[uid].tolist())
                if raw is not None:
                    self.raw[role].append(raw[uid].tolist())
            self.rows.append({
                "schema_version": SCHEMA_VERSION,
                "episode": self.episode, "scenario_id": self.scenario_id,
                "movement_step": int(completed_before) + 1,
                "interval": int(interval), "uav_id": uid, "role": role,
                "behavior_source": behavior_source,
                "policy_owned": bool(mask[uid]),
                "actor_raw": None if raw is None else raw[uid].tolist(),
                "command_after_noise_projection_and_mask": a[uid].tolist(),
                "commanded_displacement_m": np.asarray(velocity[uid]).tolist(),
                "actual_displacement_m": actual[uid].tolist(),
                "actual_displacement_action": executed[uid].tolist(),
            })
        if snapshot is not None:
            valid = np.asarray(snapshot["vs_pair_valid"], dtype=bool)
            coverage = np.asarray(snapshot["vs_coverage_ratio"])[valid]
            quantity = np.asarray(snapshot["vs_image_quantity"])[valid]
            capture = np.asarray(snapshot["vs_capture_valid"])[valid]
            self.sensing.extend(zip(capture.tolist(), (coverage * np.clip(quantity, 0, 1)).tolist()))

    def finish(self, *, energy, complete_mbits, eligible, violated, lifecycle):
        roles = sorted(set(self.command) | set(self.substeps))
        result = {
            "schema_version": SCHEMA_VERSION,
            "episode": self.episode, "scenario_id": self.scenario_id,
            "endpoint_semantics": ENDPOINT_SEMANTICS,
            "episode_movement_interval_count": len(self.rows) // self.num_uav,
            "statistics_population": "policy-owned UAVs; directional concentration excludes zero horizontal speed",
            "complete_ee_mbit_per_j": complete_mbits / energy if energy > 0 else None,
            "complete_useful_mbits": complete_mbits,
            "system_eligible_packets": eligible, "system_violated_packets": violated,
            "system_dvp": violated / eligible if eligible else None,
            "lifecycle": lifecycle,
            "fov_pair_snapshot_count": len(self.sensing),
            "sensing_population": "assigned FOV pairs at current movement decision boundaries; not packet-weighted capture samples",
            "fov_capture_valid_fraction": float(np.mean([v[0] for v in self.sensing])) if self.sensing else None,
            "fov_mean_coverage_times_clipped_I": float(np.mean([v[1] for v in self.sensing])) if self.sensing else None,
            "roles": {},
            "role_uav_policy_command": {
                f"{role}/uav_{uid}": _action_summary(values)
                for (role, uid), values in sorted(self.by_uav.items())
            },
            "q_boundary_probes": self.q_probes,
            "delay_percentiles": None,
            "delay_percentile_reason": "not emitted: delivered-only percentiles would omit undelivered packets",
        }
        for role in roles:
            n = self.substeps[role]
            result["roles"][role] = {
                "raw_actor": _action_summary(self.raw[role]),
                "policy_command": _action_summary(self.command[role]),
                "actual_displacement": _action_summary(self.executed[role]),
                "physical_substep_count": n,
                "xy_truncation_fraction": self.clipped[(role, "xy")] / n if n else None,
                "altitude_truncation_fraction": self.clipped[(role, "z")] / n if n else None,
                "gateway_projection_fraction": self.clipped[(role, "gateway")] / n if n else None,
            }
        return {"rows": self.rows, "summary": result}
