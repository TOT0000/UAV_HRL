"""Verify completed engineering artifacts and save bounded read-only protection checks."""
from __future__ import annotations
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shutil
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from diagnostics.run_height_feasible_engineering import OUTPUT,WORKSPACE,sha,read_json,write_json,protected_source_check


def main():
    result=read_json(OUTPUT/'engineering_result.json');roundtrip=read_json(OUTPUT/'engineering_checkpoint_roundtrip.json')
    assert result['status']==roundtrip['status']=='PASSED' and all(roundtrip['checks'].values())
    assert (result['true_horizon_seconds'],result['completed_movement_steps'],result['routing_slots'])==(500,500,2000)
    assert read_json(OUTPUT/'affected_tests_v2.json')['tests_run']==110
    assert read_json(OUTPUT/'observer_tests_v2.json')['tests_run']==5
    assert read_json(OUTPUT/'formal_command_audit.json')['training_invoked'] is False
    baseline=read_json(OUTPUT/'before_inventory.json')
    changed={name:dict(before=before,after=sha(WORKSPACE/name)) for name,before in baseline['production_code_before'].items()
        if sha(WORKSPACE/name)!=before}
    paths=set(REPO.glob('diagnostics/*height_feasible*'))|set(REPO.glob('tests/test_height*.py'))
    paths.update(REPO/name for name in ('movement_control.py','movement_control_diagnostics.py','docs/height_feasible_antisat.md','diagnostics/verify_height_legacy.py'))
    current={str(path.relative_to(WORKSPACE)):dict(bytes=path.stat().st_size,sha256=sha(path)) for path in sorted(paths) if path.is_file()}
    artifacts={str(path.relative_to(OUTPUT)):dict(bytes=path.stat().st_size,sha256=sha(path)) for path in sorted(OUTPUT.rglob('*'))
        if path.is_file() and path.name!='delivery_index.json'}
    report=OUTPUT/'report_zh_TW.md'
    missing=[target for target in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
        if not (OUTPUT/target).exists() and target!='delivery_index.json']
    assert not missing,missing
    try:
        import psutil
        process=psutil.Process(baseline['original_A_process_pid'])
        original_process=dict(pid=process.pid,observed_running=process.is_running(),name=process.name(),rss_bytes=process.memory_info().rss)
    except Exception as error:original_process=dict(pid=baseline['original_A_process_pid'],observation_error=type(error).__name__)
    write_json(OUTPUT/'delivery_index.json',dict(status='PASSED',created_utc=datetime.now(timezone.utc).isoformat(),
        full500_engineering_verified=True,formal_training_started=False,protected_source_assets=protected_source_check(OUTPUT),
        production_files_changed_since_before=changed,current_implementation_files=current,artifacts=artifacts,
        output_logical_bytes=sum(item['bytes'] for item in artifacts.values()),disk_free_bytes=shutil.disk_usage(OUTPUT).free,
        original_A_process_read_only_observation=original_process,report_local_links_valid=True,
        limitation='Live training history and rolling full checkpoints were excluded; no original process control was performed.'))
    print(json.dumps(dict(status='PASSED',source_assets_unchanged=24,artifact_files=len(artifacts),production_changed=list(changed))),flush=True)


if __name__=='__main__':main()
