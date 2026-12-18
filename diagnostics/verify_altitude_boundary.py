"""Independent, Torch-free validation of complete altitude counterfactual artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(left, right, name):
    if not math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-8):
        raise AssertionError(f"{name}: {left} != {right}")


def verify(output):
    plan = read(output / "plan.json")
    jobs = read(output / "branch_jobs.json")
    snapshots = read(output / "snapshot_index.json")
    gate = read(output / "baseline_gate.json")
    assert gate["status"] == "PASSED"
    assert len(snapshots) == plan["expected_snapshots"] <= 24
    assert len(jobs) == 4 * len(snapshots) == plan["expected_tails"]
    assert len({row["snapshot_id"] for row in snapshots}) == len(snapshots)
    assert len({(row["scene_index"], row["time_seconds"]) for row in snapshots}) == len(snapshots)
    source_unchanged = {path: sha(path) == value for path, value in plan["source_sha256"].items()}
    assert all(source_unchanged.values()), "source evidence changed"
    by_snapshot = {row["snapshot_id"]: row for row in snapshots}
    seen, checks, alias_checks = set(), [], []
    physical_fields = ("state", "next_state", "actual", "actual_all_controllers", "positions",
                       "sr_positions", "exogenous_rng_digest", "mask", "reward_actual", "B_mbit",
                       "energy_j", "eligible", "violated")
    for job in jobs:
        path = Path(job["job_directory"]) / "altitude_result.json"
        row = read(path)
        assert row["job_fingerprint"] == hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
        snapshot = by_snapshot[job["snapshot_id"]]
        key = (job["snapshot_id"], job["candidate_id"])
        assert key not in seen
        seen.add(key)
        t, uid = int(snapshot["time_seconds"]), int(snapshot["selected_uav"])
        coordinate = uid * 3 + 2
        mask = np.asarray(snapshot["movement_mask"], dtype=bool)
        assert mask.shape == (16,) and mask[uid]
        role_flags = np.asarray(snapshot["role_flags"])
        assert not role_flags[0] and not role_flags[3] and (role_flags[1] or role_flags[2])
        assert t == row["start_interval"] and 0 <= t < 500
        assert row["terminal"] and row["full_terminal_seconds"] == 500
        assert row["gamma"] == 1 and row["first_action_only"] and row["no_training"]
        assert all(row["evaluation_invariants"].values())
        assert row["aligned_external_rng_and_draw_counts_verified"]
        assert len(row["external_rng_streams_required"]) == 4
        assert row["reference"]["parameter_time"] == "last_critic_update_episode_used"
        for name in ("lambda_ee", "mu_delay", "lambda_cost", "cost_scale_packets"):
            assert row["reference"][name] == plan["reference"][name]
        for artifact, expected in row["artifacts"].items():
            assert sha(artifact) == expected, artifact
        assert sha(snapshot["snapshot_path"]) == snapshot["snapshot_sha256"]
        assert sha(snapshot["q_path"]) == snapshot["q_sha256"]
        q_probe = read(snapshot["q_path"])
        for name in ("original_weights_modes_requires_grad_and_grad_unchanged", "copied_weights_unchanged",
                     "no_parameter_grad_accumulation", "process_torch_rng_unchanged"):
            assert q_probe["checks"][name]
        for name in ("optimizers_created_by_probe", "optimizer_steps", "backward_calls", "environment_rollouts"):
            assert q_probe["checks"][name] == 0
        for name in ("B_mbit", "energy_j", "V", "N", "reward_actual"):
            close(row["prefix"][name], snapshot["prefix"][name], "identical saved prefix " + name)
        candidate = next(c for c in snapshot["candidates"] if c["candidate_id"] == job["candidate_id"])
        original = np.asarray(snapshot["raw_actor_action"], dtype=np.float32)
        proposed = np.asarray(candidate["raw_joint_action"], dtype=np.float32)
        other = np.arange(48) != coordinate
        np.testing.assert_array_equal(proposed[other], original[other])
        inward_sign = -1 if snapshot["boundary_side"] == "upper" else 1
        boundary = snapshot["z_max_m"] if inward_sign == -1 else snapshot["z_min_m"]
        assert abs(float(snapshot["z_m"]) - boundary) <= 1e-5
        assert original[coordinate] * inward_sign < 0
        magnitude = {"actor": None, "zero": 0, "inward_0p5_mps": .25, "inward_1p0_mps": .5}[job["candidate_id"]]
        if magnitude is not None:
            assert proposed[coordinate] == inward_sign * magnitude
        for name in ("q1", "q2", "q_min"):
            assert row[name] == candidate[name]
        assert row["q_min"] == min(row["q1"], row["q2"])
        with np.load(row["trajectory_path"], allow_pickle=False) as trace, \
                np.load(row["altitude_trace_path"], allow_pickle=False) as aux, \
                np.load(Path(job["source_job_directory"]) / "trajectory.npz", allow_pickle=False) as source, \
                np.load(Path(job["source_job_directory"]) / "altitude_trace.npz", allow_pickle=False) as source_aux:
            np.testing.assert_array_equal(trace["interval"], np.arange(t, 500))
            np.testing.assert_array_equal(trace["state"][0], source["state"][t])
            np.testing.assert_array_equal(trace["command"][0], np.asarray(candidate["critic_action"], dtype=np.float32))
            np.testing.assert_array_equal(aux["raw_candidate_or_actor_action"][0], proposed)
            np.testing.assert_array_equal(aux["raw_candidate_or_actor_action"][1:], aux["raw_actor_action"][1:])
            np.testing.assert_array_equal(trace["exogenous_rng_digest"], source["exogenous_rng_digest"][t:])
            for name in ("channel_draw_counts_before", "channel_draw_counts_after"):
                np.testing.assert_array_equal(aux[name], source_aux[name][t:])
            close(math.fsum(trace["reward_actual"].tolist()), row["tail_reward_actual"], "tail reward")
            close(math.fsum(trace["B_mbit"].tolist()), row["tail"]["B_mbit"], "tail B")
            close(math.fsum(trace["energy_j"].tolist()), row["tail"]["energy_j"], "tail energy")
            assert int(trace["violated"].sum()) == row["tail"]["V"]
            assert int(trace["eligible"].sum()) == row["tail"]["N"]
            if job["candidate_id"] == "actor":
                for name in source.files:
                    np.testing.assert_array_equal(trace[name], source[name][t:])
                for name in source_aux.files:
                    np.testing.assert_array_equal(aux[name], source_aux[name][t:])
            if job["candidate_id"] == "zero":
                differences = [name for name in physical_fields if not np.array_equal(trace[name], source[name][t:])]
                actor_job = next(j for j in jobs if j["snapshot_id"] == job["snapshot_id"] and j["candidate_id"] == "actor")
                actor_row = read(Path(actor_job["job_directory"]) / "altitude_result.json")
                microsteps_equal = row["first_substeps"] == actor_row["first_substeps"]
                per_uav_energy_equal = np.array_equal(aux["per_uav_energy_j"], source_aux["per_uav_energy_j"][t:])
                if not microsteps_equal:
                    differences.append("selected_first_four_physical_substeps")
                if not per_uav_energy_equal:
                    differences.append("per_uav_energy_all_tail_steps")
                alias_checks.append(dict(snapshot_id=job["snapshot_id"], exact_physical_alias=not differences,
                                         differing_fields=differences,
                                         first_four_substeps_equal=microsteps_equal,per_uav_energy_all_tail_steps_equal=per_uav_energy_equal,
                                         q1_difference_vs_actor=row["q1"] - next(c["q1"] for c in snapshot["candidates"] if c["candidate_id"] == "actor")))
        for name in ("B_mbit", "energy_j", "V", "N"):
            close(row["prefix"][name] + row["tail"][name], row["episode"][name], "whole " + name)
        close(row["episode"]["B_mbit"] / row["episode"]["energy_j"], row["episode"]["ee_mbit_per_j"], "whole EE")
        if row["episode"]["N"]:
            close(row["episode"]["V"] / row["episode"]["N"], row["episode"]["dvp"], "whole DVP")
        close(math.fsum(row["tail_reward_components_signed"].values()), row["tail_reward_actual"], "reward components")
        assert len(row["first_substeps"]) == 4
        close(math.fsum(s["energy_j"] for s in row["first_substeps"]), row["first_step"]["energy_j"], "substep energy")
        checks.append(dict(snapshot_id=job["snapshot_id"], candidate_id=job["candidate_id"],
                           result_sha256=sha(path), terminal=500, observed_tail_steps=500-t,
                           axis_only=True, continuation_actor_verified=True, raw_count_and_reward_reconciled=True))
    return dict(status="PASSED", tool="independent Torch-free artifact verification",
                sources=len(plan["source_jobs"]), snapshots=len(snapshots), tails=len(checks),
                immutable_sources=source_unchanged, checked_branches=checks,
                zero_vertical_alias_checks=alias_checks,
                scope="Artifact and mechanism consistency, not proof of expected-Q accuracy or training improvement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.output / "independent_verification.json"
    if target.exists():
        raise FileExistsError("do not replace a completed verification artifact")
    result = verify(args.output.resolve())
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "sources", "snapshots", "tails")}))


if __name__ == "__main__":
    main()
