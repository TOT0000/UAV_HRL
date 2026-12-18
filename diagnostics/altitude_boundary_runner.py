"""CPU-only, immutable Legacy A ep200 altitude counterfactual experiment.

Run only through cpu_diagnosis_launcher.py.  No production source is changed.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from centralized_movement import _tasks_by_type, fov_task_geometry, project_action_domain, project_joint_action
from movement_diagnosis_runner import DiagnosisController, file_sha256, run_job, write_json
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from movement_diagnosis_snapshot import EvaluationSnapshot
from run_movement_diagnosis import _reference, _read_history

SCHEMA = "altitude-boundary-v1"
SCENES = [0, 1, 2, 3, 4, 6]
STRATA = [[0, 125], [125, 250], [250, 375], [375, 500]]
EXTERNAL = ["evaluation_environment", "evaluation_channel_large_scale_state",
            "evaluation_channel_small_scale_fading", "evaluation_s2g_small_scale_fading"]
CANDIDATES = ["actor", "zero", "inward_0p5_mps", "inward_1p0_mps"]
DEFAULT_OUTPUT = REPO.parent / "results/altitude_boundary_diagnosis/20261210_v1"
OLD = REPO.parent / "results/movement_diagnosis/formal_20261209_v6"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def safety(output):
    used = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    free = shutil.disk_usage(output).free
    if used > 8 * 1024**3 or free < 5 * 1024**3:
        raise RuntimeError(f"output/free-space guard: used={used}, free={free}")
    return {"output_bytes": used, "disk_free_bytes": free}


def external_state(context):
    streams = context["rng_streams"]._numpy
    missing = sorted(set(EXTERNAL) - set(streams))
    if missing:
        raise AssertionError(f"required external RNG streams missing: {missing}")
    return {name: streams[name].bit_generator.state for name in EXTERNAL}


def profile_counts(env):
    channel = env.channel
    return {key: int(getattr(channel, key)) for key in (
        "large_scale_draw_count", "small_scale_normal_draw_count",
        "s2g_exponential_draw_count", "profile_generation_count")}


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "plan.json").exists():
        return read_json(output / "plan.json")
    old_plan = read_json(OLD / "diagnosis_plan.json")
    old_results = [json.loads(line) for line in (OLD / "snapshot_source_results.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = sorted((j for j in old_plan["source_jobs"] if j["group"] == "A" and j["scenario_index"] in SCENES), key=lambda j: j["scenario_index"])
    assert [j["scenario_index"] for j in jobs] == SCENES
    checkpoint = Path(jobs[0]["movement_checkpoint"])
    reference = _reference(Path(jobs[0]["run_directory"]), checkpoint, last_update=True)
    for key in ("lambda_ee", "mu_delay", "lambda_cost", "cost_scale_packets", "weights", "parameter_time"):
        assert reference[key] == jobs[0]["reference"][key], key
    history, commit = _read_history(Path(jobs[0]["run_directory"]))
    write_json(output / "source_history_prefix.json", {"history_commit": commit, "rows": history[:200], "episode200": history[199]})
    source_hashes = {str(p): file_sha256(p) for p in [checkpoint / "models.pt", checkpoint / "metadata.json", OLD / "scenario_manifest.json"]}
    shutil.copyfile(OLD / "scenario_manifest.json", output / "scenario_manifest.json")
    rng = np.random.default_rng(2026121017)
    selections, source_jobs, inventory = [], [], []
    for original in jobs:
        scene = int(original["scenario_index"])
        old_result = next(r for r in old_results if r["group"] == "A" and r["scenario_index"] == scene)
        trace_path = Path(old_result["trajectory_path"])
        source_hashes[str(trace_path)] = file_sha256(trace_path)
        with np.load(trace_path, allow_pickle=False) as trace:
            assert np.array_equal(trace["interval"], np.arange(500))
            before = np.concatenate((np.zeros((1, 16, 3)), trace["positions"][:-1]), axis=0)
            # At t=0 use exact edge information in the state; all later positions
            # come directly from saved double-precision committed positions.
            before[0, :, 2] = 50 + 100 * trace["state"][0, np.arange(16)*17+6]
            for stratum_index, (lo, hi) in enumerate(STRATA):
                by_time = {}
                for t in range(lo, hi):
                    eligible = []
                    for uid in range(16):
                        if not bool(trace["mask"][t, uid]):
                            continue
                        z, az = float(before[t, uid, 2]), float(trace["proposed"][t, uid*3+2])
                        side = "upper" if abs(z-150) <= 1e-5 and az > 0 else "lower" if abs(z-50) <= 1e-5 and az < 0 else None
                        if side:
                            eligible.append((uid, side, z, az))
                    if eligible:
                        by_time[t] = min(eligible)
                entry = {"scene_index": scene, "stratum_index": stratum_index, "time_range": [lo, hi],
                         "eligible_time_count": len(by_time), "eligible_uid_time_count": None,
                         "eligible_times": sorted(by_time)}
                if by_time:
                    t = int(rng.choice(sorted(by_time)))
                    uid, side, z, az = by_time[t]
                    state = {"snapshot_id": f"A_s{scene:03d}_t{t:04d}_u{uid:02d}",
                             "scene_index": scene, "stratum_index": stratum_index, "time_seconds": t,
                             "selected_uav": uid, "boundary_side": side, "z_m": z,
                             "z_min_m": 50.0, "z_max_m": 150.0, "actor_vertical_raw": az,
                             "role_flags": trace["state"][t, uid*17:uid*17+4].tolist()}
                    selections.append(state)
                    entry["selected"] = state
                else:
                    entry["selected"] = None
                inventory.append(entry)
        job = copy.deepcopy(original)
        job.update(kind="altitude_source", snapshot_times=[], altitude_selections=[s for s in selections if s["scene_index"] == scene],
                   job_directory=str(output / "jobs" / f"source_scene{scene:03d}"),
                   manifest_path=str(output / "scenario_manifest.json"), old_source_trajectory=str(trace_path),
                   reference=reference, runner_schema=SCHEMA)
        source_jobs.append(job)
    protected = read_json(output / "protection_before.json")
    plan = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
            "selection_seed": 2026121017, "selection_rng_order": "one independent default_rng, sorted scene then stratum; sorted eligible times",
            "source_jobs": source_jobs, "selected_states": selections, "selection_inventory": inventory,
            "candidates": CANDIDATES, "expected_snapshots": len(selections), "expected_tails": 4*len(selections),
            "reference": reference, "source_sha256": source_hashes,
            "selection_tolerance_m": 1e-5, "physics_clip": "object.UAV propose_movement np.clip at min_AGL=50/max_AGL=150; no relaxed tolerance",
            "event_clock_tolerance": "unchanged original PacketEngine event-time contract",
            "external_rng_streams": EXTERNAL, "channel_sampling_contract": "fixed full-link profile before masks; per-step four named RNG states and channel draw counts saved",
            "sensitivity_subset": [min((s for s in selections if s["scene_index"] == scene), key=lambda s:(s["time_seconds"],s["selected_uav"]))["snapshot_id"] for scene in SCENES if any(s["scene_index"]==scene for s in selections)],
            "sensitivity_noise_seeds": [2026121019, 2026121020], "sensitivity_enabled": False,
            "output_budget_bytes": 8*1024**3, "no_training": True,
            "protection_before_sha256": file_sha256(output / "protection_before.json")}
    write_json(output / "plan.json", plan)
    write_json(output / "manifest.json", {"schema": SCHEMA, "status": "PREPARED", "expected_sources":6,
               "expected_snapshots":len(selections), "expected_tails":4*len(selections), "completed_sources":0,"completed_tails":0})
    return plan


class AltitudeController(DiagnosisController):
    def __init__(self, job):
        super().__init__(job)
        self.selected_by_time = {s["time_seconds"]:s for s in job.get("altitude_selections", [])}
        self.aux_trace = []
        self.first_substeps = []
        self.boundary_return = {"first_observed_off_boundary_time_seconds":None,
                                "first_observed_return_time_seconds":None,
                                "observation_resolution_seconds":0.25,
                                "time_semantics":"native supplied observation_time_seconds (slot start) after projected full-substep position commit; nominal window end saved separately; no continuous crossing-time claim"}
        self.pending_capture = sorted(self.selected_by_time)
        self.current_interval = None
        self.current_context = None
        self.first_outward_after_intervention = None
        self.qprobe = None

    def configure_models(self, context):
        super().configure_models(context)
        from diagnostics.altitude_boundary_q import AltitudeBoundaryQProbe
        self.qprobe = AltitudeBoundaryQProbe(self.agent)
        import HRL_task_aware as hrl
        self.original_apply = hrl.apply_joint_movement_proposals
        def observed_apply(env, proposals, **kwargs):
            is_branch = self.snapshot is not None
            record = is_branch and self.current_interval == self.start_interval
            uid = self.job.get("selected_uav")
            before = list(map(float, env.uav_dict[uid].get_position())) if record else None
            energies = self.original_apply(env, proposals, **kwargs)
            if record:
                self.first_substeps.append({"time_start_seconds": float(kwargs["observation_time_seconds"]),
                    "duration_seconds": float(kwargs["step_time"]), "position_before_m": before,
                    "position_after_m": list(map(float, env.uav_dict[uid].get_position())), "energy_j": float(energies[uid])})
            if is_branch:
                observed = float(kwargs["observation_time_seconds"])
                end = observed+float(kwargs["step_time"])
                bound = self.job["z_max_m"] if self.job["boundary_side"]=="upper" else self.job["z_min_m"]
                at_bound = abs(float(env.uav_dict[uid].z_u)-bound)<=1e-5
                if not at_bound and self.boundary_return["first_observed_off_boundary_time_seconds"] is None:
                    self.boundary_return["first_observed_off_boundary_time_seconds"] = observed
                    self.boundary_return["first_observed_off_boundary_nominal_window_end_seconds"] = end
                if at_bound and self.boundary_return["first_observed_off_boundary_time_seconds"] is not None and self.boundary_return["first_observed_return_time_seconds"] is None:
                    self.boundary_return["first_observed_return_time_seconds"] = observed
                    self.boundary_return["first_observed_return_nominal_window_end_seconds"] = end
                    self.boundary_return["return_role_flags"] = {k:bool(v) for k,v in ((k,_tasks_by_type(env,uid)[k]) for k in ("Search","FOV","COM","Hovering"))}
                    self.boundary_return["return_policy_owned"] = bool(self.current_context["current_movement_mask"][uid])
            return energies
        hrl.apply_joint_movement_proposals = observed_apply

    def restore_runtime(self, context):
        restored = super().restore_runtime(context)
        if restored is not None:
            self.prefix_V = int(restored["episode_deadline_violated_count"])
            self.prefix_N = int(restored["episode_deadline_eligible_count"])
        return restored

    def observe_boundary(self, context):
        interval = self.current_interval = int(context["interval"])
        self.current_context = context
        mask = context["current_movement_mask"]
        external_state(context)
        if self.snapshot is not None and interval == self.start_interval:
            np.testing.assert_array_equal(context["state"], self.restored_state)
            np.testing.assert_array_equal(mask, self.restored_mask)
        proposed, diagnostics = self.agent.select_action(context["state"], add_noise=False, noise_std=0.0, return_diagnostics=True)
        self.boundary_raw = np.asarray(diagnostics["actor_action"], dtype=np.float32).reshape(-1).copy()
        self.boundary_actor_proposed = np.asarray(proposed, dtype=np.float32).reshape(-1).copy()
        self.boundary_positions = np.asarray([context["env"].uav_dict[u].get_position() for u in range(16)], dtype=np.float64)
        self.boundary_profile_counts = profile_counts(context["env"])
        if self.snapshot is not None and interval>self.start_interval and self.first_outward_after_intervention is None:
            uid=self.job["selected_uav"]
            az=float(self.boundary_raw[uid*3+2])
            outward=az>0 if self.job["boundary_side"]=="upper" else az<0
            if outward and bool(mask[uid]):
                self.first_outward_after_intervention={"decision_time_seconds":interval,"raw_vertical":az,"policy_owned":True,
                    "role_flags":{k:bool(v) for k,v in _tasks_by_type(context["env"],uid).items()}}
        if interval not in self.selected_by_time:
            return
        selection = self.selected_by_time[interval]
        uid = selection["selected_uav"]
        uav = context["env"].uav_dict[uid]
        assert bool(mask[uid]) and _tasks_by_type(context["env"],uid)["Search"] == []
        assert float(uav.min_AGL) == selection["z_min_m"] and float(uav.max_AGL) == selection["z_max_m"]
        assert abs(float(uav.z_u)-selection["z_m"]) <= 1e-12
        assert float(self.boundary_raw[uid*3+2]) == selection["actor_vertical_raw"]
        graph = {key:context[key] for key in DIAGNOSTIC_RUNTIME_KEYS}
        graph.update(interval=interval, episode=int(context["episode"]), state=context["state"].copy(),
                     current_movement_mask=mask.copy(), _python_rng_state=random.getstate(),
                     _numpy_rng_state=np.random.get_state(), _torch_rng_state=torch.get_rng_state(),
                     _diagnosis_statistics=copy.deepcopy(self.stats))
        snap = EvaluationSnapshot.capture(graph, source=selection)
        path = self.output / f"snapshot_t{interval:04d}.pkl.gz"
        snap.save(path, compress=True)
        q = self.qprobe.probe(context["state"], mask, uid, self.boundary_raw,
                             selection["boundary_side"], float(uav.z_u), float(uav.min_AGL), float(uav.max_AGL))
        qpath = self.output / f"snapshot_t{interval:04d}_q.json"
        write_json(qpath, q)
        candidate_rows=[]
        for c in q["candidates"]:
            proposed = project_action_domain(np.asarray(c["raw_joint_action"],dtype=np.float32))
            command = project_joint_action(proposed,movement_mask=mask)
            np.testing.assert_array_equal(command, np.asarray(c["critic_action"], dtype=np.float32))
            candidate_rows.append(dict(c,first_action=proposed.tolist()))
        row = dict(selection, snapshot_path=str(path), snapshot_digest=snap.digest(), snapshot_sha256=file_sha256(path),
                   q_path=str(qpath), q_sha256=file_sha256(qpath), raw_actor_action=self.boundary_raw.tolist(),
                   proposed_actor_action=self.boundary_actor_proposed.tolist(), movement_mask=mask.tolist(),
                   prefix={"B_mbit":float(context["episode_delivered_mbits"]),"energy_j":float(context["episode_energy"]),
                           "V":int(context["episode_deadline_violated_count"]),"N":int(context["episode_deadline_eligible_count"]),
                           "reward_actual":float(context["episode_reward"]),"fov_stats":copy.deepcopy(self.stats)},
                   candidates=candidate_rows)
        self.snapshots.append(row)
        self.pending_capture.remove(interval)
        write_json(self.output / "snapshot_index.json", self.snapshots)

    def select_action(self, context):
        result = super().select_action(context)
        self.last_raw = np.asarray(self.job["candidate_raw_joint_action"], dtype=np.float32).copy() if self.first_action is not None and int(context["interval"]) == self.start_interval else self.boundary_raw.copy()
        return result

    def observe_step(self, context):
        external_state(context)
        super().observe_step(context)
        env=context["env"]
        counts = profile_counts(env)
        roles=[]; valid=[];quality=[];pairs=[];com_dist=[];com_capacity=[]
        for uid in range(16):
            grouped=_tasks_by_type(env,uid)
            roles.append([bool(grouped[k]) for k in ("Search","FOV","COM","Hovering")])
            v=0;q=0.0;n=0
            for task in grouped["FOV"]:
                geometry=fov_task_geometry(env,uid,task)
                n+=1;v+=int(geometry.sensing_valid_now)
                q+=float(geometry.coverage_ratio*np.clip(geometry.image_quantity,0,1))
            pairs.append(n);valid.append(v);quality.append(q)
            distances=[float(np.linalg.norm(np.asarray(env.uav_dict[uid].get_position())-np.asarray(task["target_pos"]))) for task in grouped["COM"]]
            com_dist.append(float(np.mean(distances)) if distances else -1.0)
        self.aux_trace.append({"interval":int(context["interval"]), "raw_actor_action":self.boundary_raw.copy(),
            "raw_candidate_or_actor_action":self.last_raw.copy(), "positions_before":self.boundary_positions.copy(),
            "positions_after":self.trace[-1]["positions"].copy(), "per_uav_energy_j":np.asarray(context["interval_energies"]).copy(),
            "role_flags_after":np.asarray(roles), "fov_pair_count_after":np.asarray(pairs),
            "fov_valid_sum_after":np.asarray(valid), "fov_quality_sum_after":np.asarray(quality),
            "com_mean_assigned_distance_m_after":np.asarray(com_dist),
            "channel_draw_counts_before":np.asarray(list(self.boundary_profile_counts.values()),dtype=np.int64),
            "channel_draw_counts_after":np.asarray(list(counts.values()),dtype=np.int64)})


def compare_traces(path_a,path_b,start=0):
    checks={}
    with np.load(path_a,allow_pickle=False) as a,np.load(path_b,allow_pickle=False) as b:
        for key in a.files:
            if key not in b:
                raise AssertionError(f"missing trace field {key}")
            ai=a[key][start:] if len(a[key])==500 else a[key]
            bi=b[key]
            checks[key]=bool(np.array_equal(ai,bi))
            if not checks[key]:
                raise AssertionError(f"trace mismatch {key} at start {start}")
    return checks


def execute_job(job):
    output=Path(job["job_directory"])
    if (output/"altitude_result.json").exists():
        cached=read_json(output/"altitude_result.json")
        assert cached["job_fingerprint"]==digest(job),"cached job contract differs"
        for path,expected in cached["artifacts"].items():
            assert file_sha256(path)==expected,f"cached artifact changed: {path}"
        return cached
    if (output/"result.json").exists():
        # Keep incomplete evidence, but do not mistake the base helper's output
        # for a completed altitude job (auxiliary verification may have failed).
        (output/"result.json").rename(output/f"result_incomplete_{time.time_ns()}.json")
    holder={}
    def factory(j):
        holder["controller"]=AltitudeController(j)
        return holder["controller"]
    import HRL_task_aware as hrl
    original_apply=hrl.apply_joint_movement_proposals
    try:
        base=run_job(job,controller_factory=factory)
    finally:
        hrl.apply_joint_movement_proposals=original_apply
    c=holder["controller"]
    auxpath=output/"altitude_trace.npz"
    np.savez_compressed(auxpath,**{k:np.asarray([r[k] for r in c.aux_trace]) for k in c.aux_trace[0]})
    stats_tail={k:c.stats[k]-(c.prefix_stats or {}).get(k,0) for k in c.stats}
    row=dict(base,schema=SCHEMA,tail_reward_actual=base["reward_sum"],tail_reward_replay_float32=base["empirical_discounted_return"],
             tail_reward_replay_minus_actual=base["empirical_discounted_return"]-base["reward_sum"],
             tail_reward_components_signed=base["reward_terms"], altitude_trace_path=str(auxpath),
             tail_fov_statistics={"pair_count":stats_tail["fov_pairs"],"valid_count":stats_tail["fov_valid_sum"],
                "quality_sum":stats_tail["fov_quality_sum"],"valid_fraction":stats_tail["fov_valid_sum"]/stats_tail["fov_pairs"] if stats_tail["fov_pairs"] else None,
                "quality_mean":stats_tail["fov_quality_sum"]/stats_tail["fov_pairs"] if stats_tail["fov_pairs"] else None,
                "population":"assigned FOV pairs at PRE-movement decision boundaries from branch through t499; team; prefix excluded"},
             postmovement_sensing_population="per-UAV assigned FOV pairs after each 1-second movement (separate from pre-movement team metric)",
             first_substeps=c.first_substeps, trace_sha256=file_sha256(base["trajectory_path"]),
             boundary_return=c.boundary_return,
             first_actor_outward_after_intervention=c.first_outward_after_intervention,
             altitude_trace_sha256=file_sha256(auxpath), external_rng_streams_required=EXTERNAL,
             channel_draw_count_fields=["large_scale_draw_count","small_scale_normal_draw_count","s2g_exponential_draw_count","profile_generation_count"],
             no_training=True,first_action_only=True,full_terminal_seconds=500)
    if job["kind"]=="altitude_source":
        row["source_v6_exact_comparison"]=compare_traces(job["old_source_trajectory"],base["trajectory_path"])
        assert len(c.snapshots)==len(job["altitude_selections"])
    else:
        uid=int(job["selected_uav"])
        row.update({k:job[k] for k in ("selected_uav","boundary_side","z_min_m","z_max_m","source_job_directory","source_q_path")})
        row["prefix"]={"B_mbit":c.prefix_B,"energy_j":c.prefix_E,"V":c.prefix_V,"N":c.prefix_N,"reward_actual":c.prefix_reward}
        row["tail"]={"B_mbit":base["B_mbit"],"energy_j":base["energy_j"],"V":int(sum(r["violated"] for r in c.trace)),"N":int(sum(r["eligible"] for r in c.trace)),"reward_actual":base["reward_sum"]}
        row["episode"]={"B_mbit":base["episode_B_mbit"],"energy_j":base["episode_energy_j"],"V":base["system_violated_packets"],"N":base["system_eligible_packets"],"ee_mbit_per_j":base["complete_ee_mbit_per_j"],"dvp":base["dvp"],"reward_actual":c.prefix_reward+base["reward_sum"]}
        for key in ("B_mbit","energy_j","V","N"):
            assert math.isclose(row["prefix"][key]+row["tail"][key],row["episode"][key],rel_tol=1e-12,abs_tol=1e-8),key
        first=c.aux_trace[0]
        row["first_step"]={"selected_uav":uid,"position_before_m":first["positions_before"][uid].tolist(),
            "position_after_m":first["positions_after"][uid].tolist(),"displacement_m":(first["positions_after"][uid]-first["positions_before"][uid]).tolist(),
            "energy_j":float(first["per_uav_energy_j"][uid]),"raw_action":c.last_raw.reshape(16,3)[uid].tolist() if len(c.aux_trace)==1 else c.aux_trace[0]["raw_candidate_or_actor_action"].reshape(16,3)[uid].tolist(),
            "command":np.asarray(c.trace[0]["command"]).reshape(16,3)[uid].tolist(),"actual_normalized_action":np.asarray(c.trace[0]["actual"]).reshape(16,3)[uid].tolist()}
        assert len(c.first_substeps)==4
        with np.load(Path(job["source_job_directory"])/"trajectory.npz",allow_pickle=False) as source:
            for k in ("exogenous_rng_digest",):
                np.testing.assert_array_equal(source[k][c.start_interval:],np.asarray([r[k] for r in c.trace]))
        with np.load(Path(job["source_job_directory"])/"altitude_trace.npz",allow_pickle=False) as source:
            for k in ("channel_draw_counts_before","channel_draw_counts_after"):
                np.testing.assert_array_equal(source[k][c.start_interval:],np.asarray([r[k] for r in c.aux_trace]))
        row["aligned_external_rng_and_draw_counts_verified"]=True
        if job["candidate_id"]=="actor":
            row["source_baseline_exact_comparison"]=compare_traces(Path(job["source_job_directory"])/"trajectory.npz",base["trajectory_path"],c.start_interval)
            row["source_altitude_baseline_exact_comparison"]=compare_traces(Path(job["source_job_directory"])/"altitude_trace.npz",auxpath,c.start_interval)
            row["snapshot_replay_verified"]=True
    row["artifacts"]={str(p):file_sha256(p) for p in [output/"result.json",auxpath,Path(base["trajectory_path"]),output/"reward_steps.jsonl.gz"]}
    write_json(output/"altitude_result.json",row)
    return row


def build_branch_jobs(output):
    plan=read_json(output/"plan.json")
    jobs=[];index=[]
    for source in plan["source_jobs"]:
        result=read_json(Path(source["job_directory"])/"altitude_result.json")
        assert all(result["source_v6_exact_comparison"].values())
        for s in result["snapshots"]:
            index.append(s)
            for candidate in s["candidates"]:
                j=copy.deepcopy(source)
                j.pop("altitude_selections",None)
                j.pop("old_source_trajectory",None)
                j.update(kind="candidate", snapshot_path=s["snapshot_path"],snapshot_id=s["snapshot_id"],
                         candidate_id=candidate["candidate_id"],candidate_raw_joint_action=candidate["raw_joint_action"],
                         first_action=candidate["first_action"], q1=candidate["q1"],q2=candidate["q2"],q_min=candidate["q_min"],
                         selected_uav=s["selected_uav"],boundary_side=s["boundary_side"],z_min_m=s["z_min_m"],z_max_m=s["z_max_m"],
                         source_job_directory=source["job_directory"],source_q_path=s["q_path"],
                         job_directory=str(output/"jobs"/f'{s["snapshot_id"]}_{candidate["candidate_id"]}'))
                jobs.append(j)
    write_json(output/"snapshot_index.json",index)
    write_json(output/"branch_jobs.json",jobs)
    return jobs


def baseline_gate(output):
    jobs=read_json(output/"branch_jobs.json")
    baseline=[j for j in jobs if j["candidate_id"]=="actor"]
    checks=[]
    for job in baseline:
        result=read_json(Path(job["job_directory"])/"altitude_result.json")
        assert result["snapshot_replay_verified"] and result["aligned_external_rng_and_draw_counts_verified"]
        assert all(result["source_baseline_exact_comparison"].values())
        checks.append({"snapshot_id":job["snapshot_id"],"result_path":str(Path(job["job_directory"])/"altitude_result.json"),"sha256":file_sha256(Path(job["job_directory"])/"altitude_result.json")})
    row={"schema":SCHEMA,"status":"PASSED","baseline_count":len(checks),"required_baseline_count":read_json(output/"plan.json")["expected_snapshots"],"checks":checks,"true_horizon_seconds":500}
    assert row["baseline_count"]==row["required_baseline_count"]
    write_json(output/"baseline_gate.json",row)
    return row


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","source","branches","job","baseline-gate","status"])
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--scene",type=int)
    parser.add_argument("--job-index",type=int)
    args=parser.parse_args(argv)
    torch.set_num_threads(1)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    safety(output)
    if args.command=="prepare":
        plan=prepare(output);print(json.dumps({"status":"PREPARED","snapshots":plan["expected_snapshots"],"tails":plan["expected_tails"],"selection":[[s["scene_index"],s["time_seconds"],s["selected_uav"],s["boundary_side"]] for s in plan["selected_states"]]}),flush=True)
    elif args.command=="source":
        job=next(j for j in read_json(output/"plan.json")["source_jobs"] if j["scenario_index"]==args.scene)
        result=execute_job(job);print(json.dumps({"status":"SOURCE_COMPLETE","scene":args.scene,"wall_seconds":result["wall_seconds"],"snapshots":len(result["snapshots"])}),flush=True)
    elif args.command=="branches":
        jobs=build_branch_jobs(output);print(json.dumps({"status":"BRANCHES_PREPARED","count":len(jobs)}),flush=True)
    elif args.command=="job":
        jobs=read_json(output/"branch_jobs.json");job=jobs[args.job_index]
        if job["candidate_id"]!="actor":
            # Only the first zero pilot is allowed ahead of all-baseline gate.
            pilot_ok=args.job_index==1 and (Path(jobs[0]["job_directory"])/"altitude_result.json").is_file()
            if not pilot_ok:
                assert read_json(output/"baseline_gate.json")["status"]=="PASSED"
        result=execute_job(job);print(json.dumps({"status":"TAIL_COMPLETE","index":args.job_index,"candidate":job["candidate_id"],"wall_seconds":result["wall_seconds"]}),flush=True)
    elif args.command=="baseline-gate":
        print(json.dumps(baseline_gate(output)),flush=True)
    else:
        print(json.dumps({"resource":safety(output),"completed_results":len(list((output/"jobs").glob("*/altitude_result.json")))}),flush=True)


if __name__=="__main__":
    main()
