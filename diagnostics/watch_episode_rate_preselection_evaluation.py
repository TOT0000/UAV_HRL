"""Run only the pre-registered held-out jobs as pilot checkpoints appear.

No training is launched by this watcher. Each job runs through the isolated CPU
launcher and the Windows evidence wrapper. A failed job stops its group rather
than silently retrying or enlarging the design.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "diagnostics"))
from run_episode_rate_preselection_pilot import load_plan, read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO.parent / "results/episode_rate_preselection_pilot/20261209_v1")
    parser.add_argument("--runtime", type=Path, default=REPO.parent / "results/delay_dual_diagnosis/20261209_v1/cpu_torch_runtime")
    parser.add_argument("--python", type=Path, default=REPO.parent / "envs/uav_hrl/python.exe")
    parser.add_argument("--max-wait-seconds", type=float, default=21600.)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve(); python = args.python.resolve(); runtime = args.runtime.resolve()
    plan = load_plan(output / "plan.json")
    lock = threading.Lock(); started = time.monotonic()
    manifest_path = output / "evaluation_execution_manifest.json"
    ledger = dict(status="RUNNING", design="pre-registered checkpoint20/30/40 x heldout3; checkpoint40 bounded ranking",
                  max_training_seeds=1, jobs={g:{str(ep):dict(status="WAITING_FOR_CHECKPOINT") for ep in plan["evaluation_checkpoint_episodes"]} for g in plan["groups"]})
    write_json(manifest_path, ledger)

    def update(group, ep, **values):
        with lock:
            ledger["jobs"][group][str(ep)].update(values)
            write_json(manifest_path, ledger)

    def run_group(group):
        for ep in plan["evaluation_checkpoint_episodes"]:
            checkpoint = output / group / "checkpoints/models" / f"ep_{ep:04d}"
            while not (checkpoint / "metadata.json").exists() or not (checkpoint / "models.pt").exists():
                if time.monotonic() - started > args.max_wait_seconds:
                    raise TimeoutError("checkpoint wait deadline exceeded; training budget was not extended")
                failures = list((output / group).glob("execution_evidence*/process_result.json"))
                if failures:
                    latest = max(failures, key=lambda p:p.stat().st_mtime_ns)
                    # A previous rejected startup remains evidence. Only a
                    # failure newer than this watcher's start would stop it.
                    if latest.stat().st_mtime >= time.time() - (time.monotonic() - started) and read_json(latest).get("exit_code") != 0:
                        raise RuntimeError("active training process failed: " + str(latest))
                time.sleep(5.)
            directory = output / group / "evaluations" / f"ep_{ep:04d}"
            evidence = directory / "execution_evidence"
            command = [str(python), "-u", "-X", "utf8", "diagnostics/windows_crash_evidence.py", "--output-dir", str(evidence), "--cwd", str(REPO), "--",
                       str(python), "-u", "-X", "utf8", "-X", "faulthandler", "diagnostics/cpu_diagnosis_launcher.py", "--runtime", str(runtime),
                       "--proof", str(directory / "runtime_proof.json"), "--", "diagnostics/run_episode_rate_preselection_pilot.py", "evaluate",
                       "--output-dir", str(output), "--group", group, "--checkpoint-episodes", str(ep)]
            if ep == plan["ranking"]["checkpoint_episode"]:
                command.append("--ranking")
            update(group, ep, status="RUNNING", command=command, started_at=time.time())
            print(json.dumps(dict(status="STARTING_EVALUATION", group=group, checkpoint_episode=ep)), flush=True)
            result = subprocess.run(command, cwd=REPO, check=False)
            if result.returncode != 0:
                update(group, ep, status="FAILED", returncode=result.returncode)
                raise RuntimeError(f"frozen evaluation failed: {group} ep{ep}; inspect {evidence}")
            update(group, ep, status="COMPLETED", returncode=0, completed_at=time.time())
        return group

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_group, group) for group in plan["groups"]]
        for future in futures:
            future.result()
    with lock:
        ledger.update(status="COMPLETED", wall_seconds=time.monotonic() - started)
        write_json(manifest_path, ledger)
    command = [str(python), "-u", "-X", "utf8", "diagnostics/cpu_diagnosis_launcher.py", "--runtime", str(runtime),
               "--proof", str(output / "analysis_runtime.json"), "--", "diagnostics/run_episode_rate_preselection_pilot.py", "analyze", "--output-dir", str(output)]
    result = subprocess.run(command, cwd=REPO, check=False)
    if result.returncode:
        raise RuntimeError("analysis failed; completed raw evaluation results retained")
    print(json.dumps(dict(status="PILOT_EVALUATION_AND_ANALYSIS_COMPLETED", output=str(output))), flush=True)


if __name__ == "__main__":
    main()
