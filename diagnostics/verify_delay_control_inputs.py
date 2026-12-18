"""Standard-library/NumPy preflight for frozen critic controls; no ML imports."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback
import zipfile
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = {"td_fixed", "td_mu_sequence", "td_global_scale", "mc_episode_ratio", "mc_count_surplus", "mc_fixed"}
INVARIANTS = {"online_networks_unchanged", "target_networks_unchanged", "optimizer_states_unchanged",
              "replay_state_unchanged", "update_counters_unchanged", "dinkelbach_state_unchanged",
              "schedule_counters_unchanged", "exploration_disabled"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def npz_headers(path):
    """Inspect cached array headers, without decoding saved states or trajectories."""
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    raise ValueError(f"unsupported cache NPY header {version}")
                require(not dtype.hasobject, f"object array in {path}:{name}")
                result[Path(name).stem] = (shape, dtype)
    return result


def verify(directory):
    directory = Path(directory).resolve()
    plan_path = directory / "plan.json"
    plan = read(plan_path)
    protected = {}

    def check_hash(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        if expected is not None:
            require(actual == expected, f"SHA256 mismatch: {path}")
        protected[str(path)] = actual
        return actual

    plan_hash = check_hash(plan_path)
    require(set(plan["conditions"]) == CONDITIONS and len(plan["conditions"]) == 6, "six-condition contract")
    require(len(plan["seeds"]) == len(set(plan["seeds"])) == 3, "three distinct optimizer seeds")
    require(plan["steps"] == 4000 and plan["batch_size"] == 64, "fixed update/batch budget")
    require(plan["train_scenes"] == [0, 3, 6] and plan["validation_scenes"] == [1, 2, 4], "frozen scene split")
    require(set(plan["groups"]) == {"A", "D"}, "two model groups")
    for path, digest in plan["implementation_sha256"].items():
        check_hash(path, digest)
    for path, digest in plan["source_inputs"].items():
        check_hash(path, digest)

    formal = Path(plan["formal"])
    metadata = read(formal / "diagnosis_metadata.json")
    supplement = read(formal / "supplementary_summary.json")
    require(metadata["execution_status"] == "COMPLETED", "formal runner not completed")
    require(supplement["coverage_audit"]["status"] == "COMPLETE_VERIFIED_DESIGN" and
            supplement["coverage_audit"]["all_required_coverage_verified"] is True and
            supplement["inference_eligibility"]["formal_descriptive_inference_permitted"] is True,
            "formal strict coverage/inference eligibility")
    for name, digest in supplement["postprocess_provenance"]["input_sha256"].items():
        if digest is None:
            require(not (formal / name).exists(), f"unrecorded optional formal input: {name}")
        else:
            check_hash(formal / name, digest)
    require(len(metadata["source_code_sha256"]) == 116, "formal 116-source contract")
    for name, digest in metadata["source_code_sha256"].items():
        check_hash(REPO / name, digest)
    require(len(plan["source_model_hashes"]) == 12, "six checkpoints / twelve files")
    for path, digest in plan["source_model_hashes"].items():
        check_hash(path, digest)
    require(metadata["checkpoint_sha256_before"] == metadata["checkpoint_sha256_after"], "formal checkpoint before/after mismatch")

    candidates = [json.loads(s) for s in (formal / "candidate_results.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    sources = [json.loads(s) for s in (formal / "snapshot_source_results.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    require(len(candidates) == 240 and len(sources) == 12, "formal candidate/source counts")
    expected_ids = {"actor", "random_1", "random_2", "random_3", "random_4"}
    expected_scenes = {0, 1, 2, 3, 4, 6}
    identities = Counter()
    candidate_lookup = {}
    for row in candidates:
        require(row["group"] in {"A", "D"} and row["checkpoint_episode"] == 200, "candidate checkpoint identity")
        require(row["scenario_index"] in expected_scenes and row["branch_time_seconds"] in {50, 150, 300, 450}, "candidate scene/time")
        require(row["candidate_id"] in expected_ids, "candidate action identity")
        require(row.get("snapshot_replay_verified") is True and row.get("snapshot_state_restored") is True, "unverified candidate replay/restore")
        require(row.get("terminal") is True and row.get("all_modules_eval") is True and row.get("reward_parameters_frozen") is True, "candidate terminal/freeze")
        flags = row.get("evaluation_invariants", {})
        require(INVARIANTS <= flags.keys() and all(flags[k] is True for k in INVARIANTS), "candidate missing/failed freeze invariant")
        require(row["gamma"] == 1 and row["reference"]["cost_scale_packets"] == 10, "candidate gamma/scale")
        require(row["continuation_policy"] == "deterministic_actor", "candidate continuation")
        require(0 <= row["system_violated_packets"] <= row["system_eligible_packets"] and row["system_eligible_packets"] > 0, "candidate raw V/N")
        identity = (row["group"], row["scenario_index"], row["branch_time_seconds"], row["candidate_id"])
        identities[identity] += 1
        candidate_lookup[(row["group"], row["snapshot_id"], row["candidate_id"])] = row
    expected = {(g, s, t, c) for g in ("A", "D") for s in expected_scenes for t in (50, 150, 300, 450) for c in expected_ids}
    require(set(identities) == expected and set(identities.values()) == {1}, "six-scenes/four-times/five-candidates exact coverage")
    source_counts = Counter((r["group"], r["scenario_index"]) for r in sources)
    require(set(source_counts) == {(g, s) for g in ("A", "D") for s in expected_scenes} and set(source_counts.values()) == {1}, "source scene identity coverage")

    groups = {}
    for group, gp in plan["groups"].items():
        config, reference = gp["configuration"], gp["reference"]
        delay = config["td3_delay_cost"]
        require(config["movement_agent_gamma"] == 1 and delay["enabled"] is True and
                delay["cost_scale_packets"] == 10 and delay["system_dvp_target"] == .05 and reference["cost_scale_packets"] == 10,
                f"{group}: gamma=1 / s=10 / delta=.05 contract")
        require(config["hidden_layers"] == [256]*4 and config["critic_learning_rate"] == .0002 and
                config["tau"] == .005 and config["policy_delay"] == 2, f"{group}: preserved critic hyperparameters")
        require(gp["encoding"] == ("raw_heading" if group == "A" else "sin_cos"), f"{group}: encoding")
        for name, digest in gp["checkpoint_sha256"].items():
            check_hash(Path(gp["checkpoint"]) / name, digest)
        for path, digest in gp["trajectory_sha256"].items():
            check_hash(path, digest)  # Byte hashes only; no raw trajectory arrays decoded.
        history = gp["history_prefix"]
        require([int(r["episode"]) for r in history] == list(range(1, 201)), f"{group}: saved history is not ordered episodes 1..200")
        require(hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest() == gp["history_prefix_sha256"], f"{group}: frozen history prefix hash")
        mu, used = float(delay["initial_mu_delay"]), []
        for row in history:
            used.append(mu)
            n, v = int(row["system_eligible_packets"]), int(row["system_violated_packets"])
            require(0 <= v <= n, f"{group}: invalid historical V/N")
            if n:
                mu = max(0., mu + delay["eta_delay"] * (v/n-.05))
        np.testing.assert_allclose(gp["mu_episode_used_sequence"], used[180:200], rtol=0, atol=1e-12)
        require(abs(used[-1]-reference["mu_delay"]) <= 1e-12 and abs(mu-reference["after_mu_delay"]) <= 1e-12, f"{group}: reconstructed used/after multipliers")
        nref = float(np.median([r["system_eligible_packets"] for r in sources if r["group"] == group and r["scenario_index"] in plan["train_scenes"]]))
        require(nref > 0 and gp["n_reference"] == nref, f"{group}: train-only Nref")
        for split, scenes in (("train",plan["train_scenes"]),("validation",plan["validation_scenes"])):
            cache = gp[split]
            check_hash(cache["path"], cache["sha256"])
            require(cache["transition_count"] == 15750 and cache["candidate_count"] == 60, f"{group}/{split}: dataset extent")
            headers = npz_headers(cache["path"])
            for key, shape in {"state":(15750,619),"next_state":(15750,619),"action":(15750,48),"next_action":(15750,48),
                               "objective":(15750,),"tail_objective":(15750,),"delay_costs":(15750,3),"tail_delay_costs":(15750,3),"done":(15750,)}.items():
                require(key in headers and headers[key][0] == shape, f"{group}/{split}: cache array shape {key}")
            first = gp["first_rows"][split]
            require(len(first) == 60 and {r["scenario_index"] for r in first} == set(scenes), f"{group}/{split}: first-action split")
            cursor, first_ids = 0, set()
            for first_row in first:
                key = (group,first_row["snapshot_id"],first_row["candidate_id"])
                require(key not in first_ids and key in candidate_lookup, f"{group}/{split}: duplicate/unknown candidate")
                first_ids.add(key)
                row = candidate_lookup[key]
                require(first_row["index"] == cursor and first_row["scenario_index"] == row["scenario_index"], f"{group}/{split}: candidate cache offset")
                cursor += 500-row["branch_time_seconds"]
            require(cursor == cache["transition_count"], f"{group}/{split}: cache partition")
        for seed in plan["seeds"]:
            schedule = gp["schedules"][str(seed)]
            check_hash(schedule["path"], schedule["sha256"])
            with np.load(schedule["path"], allow_pickle=False) as z:
                indices, sequence = z["indices"], z["mu"]
            require(indices.shape == (4000,64) and indices.dtype.kind in "iu" and indices.min() >= 0 and indices.max() < gp["train"]["transition_count"], f"{group}/{seed}: minibatch schedule range")
            expected_indices = np.random.default_rng(seed).integers(15750,size=(4000,64),dtype=np.int32)
            require(np.array_equal(indices,expected_indices), f"{group}/{seed}: saved paired RNG schedule")
            expected_mu = np.asarray(used[180:200])[np.minimum(np.arange(4000)*20//4000,19)]
            require(sequence.shape == (4000,) and np.isfinite(sequence).all(), f"{group}/{seed}: finite multiplier schedule")
            np.testing.assert_allclose(sequence, expected_mu, rtol=0, atol=1e-12)
        groups[group] = {"history_episodes_verified":200,"actual_used_mu_values_verified":20,"train_only_n_reference":nref,
                         "cache_files_verified":2,"saved_schedules_verified":3,"trajectory_arrays_decoded":False}

    smoke = []
    for group in ("A", "D"):
        gp = plan["groups"][group]
        for condition in plan["conditions"]:
            result_path = directory / "smoke" / f"{group}_{plan['seeds'][0]}_{condition}" / "result.json"
            result = read(result_path)
            check_hash(result_path)
            require(result["status"] == "COMPLETED" and result["group"] == group and result["seed"] == plan["seeds"][0] and result["condition"] == condition and result["optimizer_steps"] == 20, f"smoke identity/completion: {result_path}")
            require(result["actor_updates"] == 0 and result["routing_updates"] == 0 and result["source_checkpoint_unchanged"] is True and result["production_state_loaded_for_resume"] is False and result["cpu_only"] is True, f"smoke isolation: {result_path}")
            require(result["plan_sha256"] == plan_hash and result["schedule_sha256"] == gp["schedules"][str(plan['seeds'][0])]["sha256"] and result["data_sha256"] == {s:gp[s]["sha256"] for s in ("train","validation")}, f"smoke frozen input contract: {result_path}")
            require((result_path.parent / "critic_copies.pt").is_file(), f"missing smoke copy: {result_path}")
            smoke.append(str(result_path))
    require(not any(name in sys.modules for name in ("torch","td3","HRL_task_aware","Simulator")), "unexpected ML/environment import")
    require(all(sha(path) == digest for path,digest in protected.items()), "protected input changed during preflight")
    return {"schema":"delay-critic-controls-preflight-v1","status":"PASSED","formal_coverage":"COMPLETE_VERIFIED_DESIGN",
            "candidate_rows_verified":240,"source_rows_verified":12,"formal_source_files_verified":116,"original_checkpoint_files_verified":12,
            "smoke_jobs_verified":12,"actor_updates_in_smoke":0,"routing_updates_in_smoke":0,"groups":groups,
            "planned_jobs":36,"plan_sha256":plan_hash,"protected_input_sha256":protected,"protected_inputs_unchanged":True,
            "raw_trajectory_arrays_decoded":False,"cache_arrays_inspected":"headers only; schedule indices/mu decoded and checked",
            "ml_modules_imported":False,"scope":"Input/provenance/math-contract preflight only; no model load, training, rollout or production writes."}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir",type=Path)
    args=parser.parse_args(argv)
    try:
        result=verify(args.output_dir)
    except Exception as e:
        result={"status":"FAILED","error":str(e),"traceback":traceback.format_exc()}
    result.update(verified_at_utc=datetime.now(timezone.utc).isoformat(),verifier_sha256=sha(__file__))
    path=args.output_dir / "preflight_verification.json"
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k in {"status","error","planned_jobs","smoke_jobs_verified","formal_source_files_verified","original_checkpoint_files_verified"}},ensure_ascii=False))
    return 0 if result["status"]=="PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
