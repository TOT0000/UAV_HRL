"""Archive inherited execution history only after a runner has exited.

No physical/protocol/model fields are changed. Old dispatcher failure state
can be inherited by --plan-from; its explicit old progress path is the archive
criterion, never its FAILED string alone. No simulator or learner is imported.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import ntpath
import os
from pathlib import Path
import tempfile
import time

SCHEMA = 'movement-execution-provenance-cleanup-v1'
PROVENANCE_KEY = 'movement_diagnosis_execution_provenance'
EXECUTION_KEYS = ('chunked_dispatcher', 'dispatcher_state', 'failure', 'last_failure', 'last_execution_failure')
RAW_NAMES = ('diagnosis_plan.json', 'scenario_manifest.json', 'episode_results.jsonl',
             'snapshot_source_results.jsonl', 'candidate_results.jsonl', 'sensitivity_results.jsonl')


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def inside(path, root):
    if not isinstance(path, str) or not isinstance(root, str) or not ntpath.isabs(path) or not ntpath.isabs(root):
        return False
    normalized = ntpath.normcase(ntpath.normpath(path))
    prefix = ntpath.normcase(ntpath.normpath(root)).rstrip('\\/')
    return normalized.startswith(prefix + '\\')


def archive_inherited(metadata, current_directory, *, before_sha256, backup_path, validation_evidence):
    """Pure-data transformation; the caller must enforce the stopped-run gate."""
    updated = deepcopy(metadata)
    source = updated.get('frozen_plan_source') or {}
    source_directory = source.get('directory')
    archived, kept = {}, []
    for key in EXECUTION_KEYS:
        if key not in updated:
            continue
        value = updated[key]
        progress = value.get('progress_path') if isinstance(value, dict) else None
        if (inside(progress, source_directory) and not inside(progress, str(current_directory))):
            archived[key] = updated.pop(key)
        else:
            kept.append({'key': key, 'disposition': 'kept_unchanged', 'progress_path': progress,
                         'classification': 'historical_or_ambiguous_execution_subtree',
                         'interpretation': 'Not proven to belong to the frozen source directory; preserve raw value. Its nested status must not override the current top-level terminal execution_status.'})
    if archived:
        history = source.get('execution_history')
        if history is not None and not isinstance(history, list):
            raise ValueError('pre-existing frozen execution_history schema is ambiguous; no rewrite performed')
        history = deepcopy(history or [])
        history.append({'schema': SCHEMA, 'source_directory': source_directory,
                        'classification': 'inherited_execution_history_not_current_run',
                        'criterion': 'explicit progress_path is inside frozen_plan_source.directory and outside current output directory',
                        'metadata_before_sha256': before_sha256,
                        'metadata_before_bytes_backup': str(backup_path), 'subtrees': archived})
        source['execution_history'] = history
        updated['frozen_plan_source'] = source
    previous = updated.get(PROVENANCE_KEY)
    if previous is not None and previous.get('schema') != SCHEMA:
        raise ValueError('existing current-execution provenance schema is ambiguous')
    if previous is not None and ntpath.normcase(ntpath.normpath(previous.get('current_output_directory', ''))) != ntpath.normcase(ntpath.normpath(str(current_directory))):
        raise ValueError('inherited cleanup provenance needs separate classification; refusing to relabel it as current')
    evidence = deepcopy((previous or {}).get('startup_fix_validation_evidence') or [])
    seen = {(row['path'], row['sha256']) for row in evidence}
    for row in validation_evidence:
        if (row['path'], row['sha256']) not in seen:
            evidence.append(deepcopy(row))
            seen.add((row['path'], row['sha256']))
    updated[PROVENANCE_KEY] = {
        'schema': SCHEMA, 'current_output_directory': str(current_directory),
        'current_top_level_execution_status': metadata['execution_status'],
        'startup_fix_validation_evidence': evidence,
        'kept_execution_subtree_classifications': kept,
        'interpretation': 'Frozen-source execution history is archived separately. Validation evidence links are not a substituted current error count or a claim that all files contain only successful attempts.',
    }
    # Only the explicit archive movement and additive provenance are allowed.
    before_projection, after_projection = deepcopy(metadata), deepcopy(updated)
    for value in (before_projection, after_projection):
        for key in archived:
            value.pop(key, None)
        value.pop(PROVENANCE_KEY, None)
        if isinstance(value.get('frozen_plan_source'), dict):
            value['frozen_plan_source'].pop('execution_history', None)
    if before_projection != after_projection:
        raise AssertionError('cleanup changed a physical/protocol/model or unrelated metadata field')
    previous_history = (metadata.get('frozen_plan_source') or {}).get('execution_history') or []
    final_history = (updated.get('frozen_plan_source') or {}).get('execution_history') or []
    if previous_history and final_history[:len(previous_history)] != previous_history:
        raise AssertionError('previous execution history was not retained exactly')
    return updated, {'archived_keys': sorted(archived), 'kept_execution_subtrees': kept,
                     'protected_metadata_fields_semantically_unchanged': True,
                     'archived_native_recovery_records_this_operation_historical_only': sum(len(value.get('native_recoveries') or []) for value in archived.values() if isinstance(value, dict)),
                     'historical_archived_native_recovery_records_total': sum(
                         len(value.get('native_recoveries') or [])
                         for entry in final_history for value in (entry.get('subtrees') or {}).values()
                         if isinstance(value, dict))}


def atomic_bytes(path, data):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.02 * (attempt + 1))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def cleanup(output, *, apply=False, runner_exited=False, validation_paths=()):
    output = Path(output).resolve()
    path = output / 'diagnosis_metadata.json'
    raw = path.read_bytes()
    metadata = json.loads(raw.decode('utf-8-sig'))
    if metadata.get('execution_status') != 'COMPLETED':
        raise RuntimeError('Refusing active/incomplete metadata: wait for the main runner to finish COMPLETED and exit; it may still hold an in-memory metadata copy.')
    if apply and not runner_exited:
        raise RuntimeError('--runner-exited acknowledgement is required after observing the actual main process exit; it does not itself inspect live processes')
    if apply and not validation_paths:
        raise ValueError('apply requires current startup/500-second consistency validation evidence paths')
    evidence = []
    for supplied in validation_paths:
        supplied = Path(supplied).resolve()
        digest = file_sha(supplied)
        if digest is None:
            raise FileNotFoundError(f'validation evidence missing: {supplied}')
        evidence.append({'path': str(supplied), 'sha256': digest, 'bytes': supplied.stat().st_size,
                         'scope': 'current CPU-startup repair/consistency evidence link; inspect the recorded outcomes and limitations'})
    original_hash = sha_bytes(raw)
    backup = output / f'diagnosis_metadata.before_execution_cleanup_{original_hash[:16]}.json'
    updated, details = archive_inherited(metadata, output, before_sha256=original_hash,
                                        backup_path=backup, validation_evidence=evidence)
    before_data = {name: file_sha(output / name) for name in RAW_NAMES}
    report = {'schema': SCHEMA, 'status': 'DRY_RUN', 'metadata_path': str(path),
              'current_execution_status': metadata['execution_status'], 'metadata_before_sha256': original_hash,
              'backup_path': str(backup), 'validation_evidence': evidence, **details,
              'raw_protocol_and_result_sha256_before': before_data,
              'operator_scope': 'Only after main process exit; no simulator, replay, model, RNG, reward or transition operation is performed.'}
    if not apply:
        return report
    if path.read_bytes() != raw:
        raise RuntimeError('metadata changed during cleanup preparation; refusing to race the main runner')
    if backup.exists():
        if backup.read_bytes() != raw:
            raise AssertionError('pre-cleanup backup name exists with different bytes')
    else:
        atomic_bytes(backup, raw)
    if file_sha(backup) != original_hash:
        raise AssertionError('raw pre-cleanup metadata backup failed verification')
    changed = updated != metadata
    if changed:
        encoded = (json.dumps(updated, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
        atomic_bytes(path, encoded)
    after_data = {name: file_sha(output / name) for name in RAW_NAMES}
    if before_data != after_data:
        raise AssertionError('a raw protocol/result file changed concurrently')
    report.update(status='APPLIED' if changed else 'UNCHANGED',
                  applied_at_utc=datetime.now(timezone.utc).isoformat(),
                  metadata_after_sha256=file_sha(path), backup_sha256=file_sha(backup),
                  raw_protocol_and_result_sha256_after=after_data, raw_protocol_and_results_unchanged=True)
    atomic_bytes(output / 'execution_provenance_cleanup.json',
                 (json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8'))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--runner-exited', action='store_true')
    parser.add_argument('--validation-evidence', type=Path, action='append', default=[])
    args = parser.parse_args(argv)
    report = cleanup(args.output_dir, apply=args.apply, runner_exited=args.runner_exited,
                     validation_paths=args.validation_evidence)
    print(json.dumps({key: report[key] for key in ('status', 'current_execution_status', 'archived_keys', 'metadata_before_sha256')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
