"""Read-only, standard-library inventory for the movement crash investigation.

Reads package metadata, PE/version resources and frozen input hashes. Never
imports ML packages, reads pip direct_url metadata, initializes CUDA, executes
NVIDIA binaries, changes registry values or modifies the formal experiment.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import ctypes as C
from ctypes import wintypes as W
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys


SELECTED_ENVIRONMENT = ('CUDA_VISIBLE_DEVICES', 'PYTORCH_NVML_BASED_CUDA_CHECK', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONFAULTHANDLER', 'PYTHONNOUSERSITE')
WINDOWS_BUILD_FIELDS = ('ProductName', 'EditionID', 'DisplayVersion', 'CurrentBuildNumber', 'UBR', 'BuildLabEx', 'InstallationType')


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def open_read_shared_delete(path):
    """Use all read/write/delete share flags and close promptly.

    This does not guarantee that another writer's MoveFileEx/os.replace can
    replace an open target on every Windows filesystem/filter configuration.
    Do not keep this reader open while polling files with active writers.
    """
    path = Path(path)
    if os.name != 'nt':
        with path.open('rb') as handle:
            yield handle
        return
    import msvcrt
    kernel = C.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p, W.DWORD, W.DWORD, W.HANDLE]
    kernel.CreateFileW.restype = W.HANDLE
    kernel.CloseHandle.argtypes = [W.HANDLE]
    # GENERIC_READ; FILE_SHARE_READ | WRITE | DELETE; OPEN_EXISTING;
    # FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN. No write handle.
    native = kernel.CreateFileW(str(path.resolve()), 0x80000000, 0x7, None, 3, 0x08000080, None)
    if native == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(int(native), os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(native)
        raise
    with os.fdopen(descriptor, 'rb') as handle:
        yield handle


def file_snapshot(path, *, retain_bytes=False):
    path = Path(path)
    digest, parts, size = hashlib.sha256(), [], 0
    with open_read_shared_delete(path) as handle:
        identity = os.fstat(handle.fileno())
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block); size += len(block)
            if retain_bytes:
                parts.append(block)
    row = {'path': str(path.resolve()), 'sha256': digest.hexdigest(), 'bytes': size,
           'opened_generation_mtime_ns': identity.st_mtime_ns, 'read_at_utc': now(),
           'share_mode': 'FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE' if os.name == 'nt' else 'POSIX read-only'}
    return (row, b''.join(parts)) if retain_bytes else row


def json_snapshot(path):
    identity, data = file_snapshot(path, retain_bytes=True)
    return identity, json.loads(data.decode('utf-8-sig'))


def package_inventory(distributions=None):
    """Only name/version/location metadata; preserve duplicate distributions."""
    rows, errors = [], []
    for distribution in importlib.metadata.distributions() if distributions is None else distributions:
        try:
            name = distribution.metadata.get('Name')
            version = distribution.version
            rows.append({'name': name, 'version': version, 'location': str(distribution.locate_file(''))})
        except Exception as error:
            errors.append({'type': type(error).__name__, 'error': str(error)})
    rows.sort(key=lambda row: ((row['name'] or '').casefold(), row['version'], row['location']))
    unique = {row['name'].casefold().replace('_', '-') for row in rows if row['name']}
    selected = {}
    for name in ('torch', 'numpy', 'scipy', 'pandas', 'matplotlib', 'pyarrow'):
        try:
            selected[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            selected[name] = None
    return {'distribution_record_count': len(rows), 'unique_normalized_name_count': len(unique),
            'distributions': rows, 'metadata_resolution_for_selected_packages': selected, 'read_errors': errors,
            'scope': 'Installed distribution metadata at capture time, not proof of imports in an earlier process; duplicates retained. No direct_url/pip credentials collected.'}


def windows_build_info():
    if os.name != 'nt':
        return {'status': 'NOT_WINDOWS'}
    import winreg
    row = {'getwindowsversion': list(sys.getwindowsversion()), 'registry_values': {}, 'read_errors': []}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Microsoft\Windows NT\CurrentVersion', 0, winreg.KEY_READ) as key:
            for name in WINDOWS_BUILD_FIELDS:
                try:
                    row['registry_values'][name] = winreg.QueryValueEx(key, name)[0]
                except OSError as error:
                    row['read_errors'].append({'field': name, 'windows_error': error.winerror})
    except OSError as error:
        row['read_errors'].append({'operation': 'OpenKey(KEY_READ)', 'windows_error': error.winerror})
    return row


class VS_FIXEDFILEINFO(C.Structure):
    _fields_ = [(name, W.DWORD) for name in ('dwSignature', 'dwStrucVersion', 'dwFileVersionMS', 'dwFileVersionLS',
        'dwProductVersionMS', 'dwProductVersionLS', 'dwFileFlagsMask', 'dwFileFlags', 'dwFileOS', 'dwFileType', 'dwFileSubtype', 'dwFileDateMS', 'dwFileDateLS')]


def version_resource(path):
    if os.name != 'nt':
        return {'status': 'UNKNOWN_NOT_WINDOWS', 'file_version': None, 'product_version': None}
    version = C.WinDLL('version', use_last_error=True)  # Microsoft resource reader only, never the target DLL.
    version.GetFileVersionInfoSizeW.argtypes = [W.LPCWSTR, C.POINTER(W.DWORD)]; version.GetFileVersionInfoSizeW.restype = W.DWORD
    version.GetFileVersionInfoW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, C.c_void_p]; version.GetFileVersionInfoW.restype = W.BOOL
    version.VerQueryValueW.argtypes = [C.c_void_p, W.LPCWSTR, C.POINTER(C.c_void_p), C.POINTER(W.UINT)]; version.VerQueryValueW.restype = W.BOOL
    unused = W.DWORD()
    C.set_last_error(0)
    size = version.GetFileVersionInfoSizeW(str(path), C.byref(unused))
    if not size:
        return {'status': 'UNKNOWN_NO_VERSION_RESOURCE', 'file_version': None, 'product_version': None,
                'windows_error': C.get_last_error(), 'note': 'No version inferred from adjacent NVIDIA modules or file name.'}
    buffer = C.create_string_buffer(size)
    if not version.GetFileVersionInfoW(str(path), 0, size, buffer):
        return {'status': 'UNKNOWN_VERSION_RESOURCE_READ_FAILED', 'file_version': None, 'product_version': None, 'windows_error': C.get_last_error()}
    pointer, length = C.c_void_p(), W.UINT()
    if not version.VerQueryValueW(buffer, '\\', C.byref(pointer), C.byref(length)) or length.value < C.sizeof(VS_FIXEDFILEINFO):
        return {'status': 'UNKNOWN_NO_VS_FIXEDFILEINFO', 'file_version': None, 'product_version': None}
    fixed = C.cast(pointer, C.POINTER(VS_FIXEDFILEINFO)).contents
    if fixed.dwSignature != 0xFEEF04BD:
        return {'status': 'UNKNOWN_INVALID_VS_FIXEDFILEINFO', 'file_version': None, 'product_version': None}
    def dotted(ms, ls):
        return '.'.join(str(value) for value in (ms >> 16, ms & 65535, ls >> 16, ls & 65535))
    strings, languages = {}, []
    if version.VerQueryValueW(buffer, r'\VarFileInfo\Translation', C.byref(pointer), C.byref(length)):
        words = C.cast(pointer, C.POINTER(C.c_uint16))
        languages = [(words[index], words[index + 1]) for index in range(0, length.value // 2 - 1, 2)]
    for name in ('CompanyName', 'FileDescription', 'OriginalFilename', 'ProductName', 'FileVersion', 'ProductVersion'):
        values = []
        for language, codepage in languages:
            query = f'\\StringFileInfo\\{language:04x}{codepage:04x}\\{name}'
            if version.VerQueryValueW(buffer, query, C.byref(pointer), C.byref(length)) and length.value:
                values.append({'language': hex(language), 'codepage': hex(codepage), 'value': C.wstring_at(pointer, length.value).rstrip('\x00')})
        strings[name] = values
    return {'status': 'VERIFIED_VS_FIXEDFILEINFO', 'file_version': dotted(fixed.dwFileVersionMS, fixed.dwFileVersionLS),
            'product_version': dotted(fixed.dwProductVersionMS, fixed.dwProductVersionLS), 'string_resources': strings,
            'method': 'GetFileVersionInfo/VerQueryValue data read; target DLL not loaded or executed'}


def module_file_inventory(path):
    path = Path(path)
    try:
        row = file_snapshot(path)
        with open_read_shared_delete(path) as handle:
            handle.seek(60); pe_offset, = struct.unpack('<I', handle.read(4))
            handle.seek(pe_offset)
            if handle.read(4) != b'PE\0\0':
                raise ValueError('not a PE image')
            machine, sections, timestamp = struct.unpack('<HHI', handle.read(8))
            handle.seek(pe_offset + 24 + 56); image_size, = struct.unpack('<I', handle.read(4))
        row.update(pe={'machine': hex(machine), 'section_count': sections, 'time_date_stamp_raw': timestamp,
                       'time_date_stamp_hex': hex(timestamp), 'size_of_image': image_size,
                       'note': 'Raw PE TimeDateStamp is not asserted to be the chronological build time.'},
                   version_resource=version_resource(path), target_dll_executed=False)
        return row
    except (OSError, ValueError, struct.error) as error:
        return {'path': str(path), 'status': 'READ_FAILED', 'error': str(error), 'target_dll_executed': False}


def frozen_formal_identity(repo, output):
    identities, values, errors = {}, {}, []
    for name in ('diagnosis_metadata.json', 'diagnosis_plan.json', 'scenario_manifest.json'):
        try:
            identities[name], values[name] = json_snapshot(output / name)
        except (OSError, ValueError) as error:
            errors.append({'path': str(output / name), 'error': str(error)})
    metadata, plan = values.get('diagnosis_metadata.json', {}), values.get('diagnosis_plan.json', {})
    sources, checkpoints = {}, {}
    for relative, expected in metadata.get('source_code_sha256', {}).items():
        try:
            snapshot = file_snapshot(repo / relative)
            sources[relative] = {**snapshot, 'expected_sha256': expected, 'matches': snapshot['sha256'] == expected}
        except OSError as error:
            errors.append({'path': str(repo / relative), 'error': str(error)})
    for path, expected in metadata.get('checkpoint_sha256_before', {}).items():
        try:
            snapshot = file_snapshot(path)
            checkpoints[path] = {**snapshot, 'expected_sha256': expected, 'matches': snapshot['sha256'] == expected}
        except OSError as error:
            errors.append({'path': path, 'error': str(error)})
    child_env_path = output / 'execution_evidence/environment.json'
    child_env = None
    if child_env_path.exists():
        try:
            child_identity, raw_child_env = json_snapshot(child_env_path)
            child_env = {'file': child_identity, 'selected_environment': raw_child_env.get('selected_environment'),
                         'python': raw_child_env.get('python'), 'scope': 'Recorded formal launcher environment; separate from this inventory process.'}
        except (OSError, ValueError) as error:
            errors.append({'path': str(child_env_path), 'error': str(error)})
    return {'directory': str(output), 'files': identities, 'created_at': metadata.get('created_at'),
            'execution_status_at_capture': metadata.get('execution_status'),
            'planned_policy_jobs': len(plan.get('policy_jobs', [])), 'planned_source_jobs': len(plan.get('source_jobs', [])),
            'source_files': sources, 'checkpoint_files': checkpoints,
            'source_files_expected': len(metadata.get('source_code_sha256', {})), 'source_files_read': len(sources),
            'source_files_all_match': bool(sources) and all(row['matches'] for row in sources.values()) and len(sources) == len(metadata.get('source_code_sha256', {})),
            'checkpoint_files_expected': len(metadata.get('checkpoint_sha256_before', {})), 'checkpoint_files_read': len(checkpoints),
            'checkpoint_files_all_match': bool(checkpoints) and all(row['matches'] for row in checkpoints.values()) and len(checkpoints) == len(metadata.get('checkpoint_sha256_before', {})),
            'formal_launcher_environment': child_env, 'read_errors': errors,
            'scope': 'Read-only snapshot of opened file generations, with READ|WRITE|DELETE sharing. No formal status or result files modified; not a completion certificate.'}


def entrypoint_cuda_environment_contract(repo):
    """Read literal startup assignments; do not import or execute entrypoints."""
    records = []
    for relative in ('run_movement_diagnosis.py', 'run_movement_diagnosis_shard.py', 'diagnostics/chunked_movement_diagnosis.py'):
        identity, data = file_snapshot(repo / relative, retain_bytes=True)
        assignments = {}
        for node in ast.parse(data.decode('utf-8-sig')).body:
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
                continue
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute)
                    and isinstance(target.value.value, ast.Name) and target.value.value.id == 'os'
                    and target.value.attr == 'environ' and isinstance(target.slice, ast.Constant)
                    and target.slice.value in ('CUDA_VISIBLE_DEVICES', 'PYTORCH_NVML_BASED_CUDA_CHECK')):
                    assignments[target.slice.value] = {'value': node.value.value, 'line': node.lineno}
        records.append({'source': identity, 'literal_module_level_environment_assignments': assignments})
    return {'sources': records, 'scope': 'Static AST observation of current entrypoint source. This is not a read of a running process environment; importing these sources was deliberately avoided.'}


def capture_inventory(repo, formal_output, crash_root, module_paths=None):
    captured = datetime.now(timezone.utc)
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)
    dirty = subprocess.run(['git', 'diff', '--quiet'], cwd=repo, capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)
    if module_paths is None:
        store = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'System32/DriverStore/FileRepository/nv_dispi.inf_amd64_78cd02ab022cd554'
        system = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'System32'
        module_paths = [store / 'nvdxgdmal64.dll', store / 'nvcuda64.dll', system / 'nvcuda.dll', system / 'nvapi64.dll', system / 'DXCore.dll', system / 'ntdll.dll', Path(sys.executable), Path(sys.executable).parent / 'python312.dll']
    source_version_path = crash_root / 'source_versions/manifest.json'
    source_versions = None
    if source_version_path.exists():
        identity, contents = json_snapshot(source_version_path)
        source_versions = {'file': identity, 'contents': contents}
    packages = package_inventory()
    result = {'schema': 'movement-environment-inventory-v1', 'captured_at_utc': captured.isoformat(),
              'captured_at_taipei': captured.astimezone(timezone(timedelta(hours=8))).isoformat(),
              'capture_scope': 'Current post-CPU-startup-workaround environment. This is not retrospectively labelled as a pre-fix package/code snapshot; historical process evidence remains in its original per-case files.',
              'python': {'executable': sys.executable, 'version': sys.version, 'version_info': list(sys.version_info),
                         'implementation': sys.implementation.name, 'cache_tag': sys.implementation.cache_tag,
                         'prefix': sys.prefix, 'base_prefix': sys.base_prefix, 'pointer_bits': C.sizeof(C.c_void_p) * 8},
              'os': {'platform': platform.platform(), 'uname': dict(platform.uname()._asdict()), 'windows': windows_build_info()},
              'packages': packages, 'module_files': [module_file_inventory(path) for path in module_paths],
              'inventory_process_selected_environment': {name: os.environ.get(name) for name in SELECTED_ENVIRONMENT},
              'git': {'repo': str(repo), 'head': git.stdout.strip() if git.returncode == 0 else None,
                      'head_command_exit': git.returncode, 'head_command_stderr': git.stderr.strip(),
                      'tracked_worktree_dirty': dirty.returncode == 1 if dirty.returncode in (0, 1) else None},
              'formal_identity': frozen_formal_identity(repo, formal_output), 'historical_reproduction_source_versions': source_versions,
              'current_cpu_entrypoint_environment_contract': entrypoint_cuda_environment_contract(repo),
              'ml_modules_imported_in_inventory_process': sorted(name for name in sys.modules if name in ('torch', 'numpy', 'scipy', 'tensorflow')),
              'operations': {'simulation_started': False, 'training_started': False, 'pip_or_network_used': False,
                             'driver_or_package_changed': False, 'registry_read_only': True, 'nvidia_library_loaded_or_executed': False,
                             'formal_inputs_read_share_delete': True, 'share_flags_guarantee_atomic_replace': False,
                             'read_scope': 'One short-lived capture; all handles closed. Reuse this saved inventory instead of polling active metadata. Read-share flags alone are not a lock-free publication guarantee.'}}
    result['completed_at_utc'] = now()
    return result


def write_report(path, report):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
    fixed = report['formal_identity']
    lines = ['# Movement diagnosis 環境與檔案身分快照', '',
             f"擷取時間（台北）：{report['captured_at_taipei']}。這是 CPU 啟動 workaround **之後**的目前環境，不冒充崩潰前快照。", '',
             f"Python：{report['python']['version']}；executable：`{report['python']['executable']}`。",
             f"OS：{report['os']['platform']}；完整 Windows build/UBR 見 JSON。",
             f"Git HEAD：`{report['git']['head']}`；tracked dirty：{report['git']['tracked_worktree_dirty']}。HEAD 不代表未提交修改；實際正式 source SHA另行核對。", '',
             f"保存 {report['packages']['distribution_record_count']} 筆 installed distribution name/version/location，保留重複；沒有收集 pip direct_url 或認證資料。", '',
             '| 模組檔案 | VS_VERSIONINFO file version | SHA256 |', '|---|---|---|']
    for row in report['module_files']:
        version = row.get('version_resource', {}).get('file_version') or 'UNKNOWN（未提供有效 VS_VERSIONINFO）'
        lines.append(f"| {row['path']} | {version} | {row.get('sha256', 'READ_FAILED')} |")
    lines += ['', f"正式 v6 source：{fixed['source_files_read']}/{fixed['source_files_expected']} 已讀，全部匹配={fixed['source_files_all_match']}；checkpoint：{fixed['checkpoint_files_read']}/{fixed['checkpoint_files_expected']}，全部匹配={fixed['checkpoint_files_all_match']}。",
              f"正式 metadata 擷取時狀態為 {fixed['execution_status_at_capture']}；此工具不更動狀態，也不宣稱正式矩陣完成。",
              '正式 metadata／plan／manifest 與 source／checkpoint 以 FILE_SHARE_READ|WRITE|DELETE 短暫唯讀開啟後立即關閉。檔案身分使用實際開啟 generation 的 SHA／大小／mtime。',
              '本機臨時檔試驗仍顯示 os.replace 在 reader 開啟時可能 WinError5、reader 關閉後成功；share flags 不保證 writer lock-free。此工具不持續 poll active metadata，後續重用已保存快照。',
              'DLL只讀 PE header、版本資源與 SHA，不以 LoadLibrary 執行 NVIDIA DLL。沒有網路、套件安裝、driver更換或registry寫入；沒有執行ML或simulation。',
              '原生模組沒有版本資源時明確標 UNKNOWN，不從相鄰 NVIDIA DLL 推估其版本。PE TimeDateStamp僅列raw欄位，不保證為實際build日期。',
              '正式 launcher 環境與此 inventory process 環境分開保存。完整版本、SHA、來源版本manifest與各欄位scope均見同名JSON。']
    lines.append('正式 launcher 的環境快照可能在 main entrypoint 設定之前擷取，因此其 NVML/CUDA 值可為 null；另以 AST 唯讀保存目前三個 CPU entrypoint 的明確環境設定行號，未匯入或執行它們，也未冒充 running-process environment。')
    path.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--formal-output', type=Path, required=True)
    parser.add_argument('--crash-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report = capture_inventory(args.repo.resolve(), args.formal_output.resolve(), args.crash_root.resolve())
    write_report(args.output.resolve(), report)
    print(json.dumps({'output': str(args.output.resolve()), 'packages': report['packages']['distribution_record_count'],
                      'source_files_all_match': report['formal_identity']['source_files_all_match'],
                      'checkpoint_files_all_match': report['formal_identity']['checkpoint_files_all_match'],
                      'ml_modules_imported': report['ml_modules_imported_in_inventory_process']}, ensure_ascii=False))
    return 0 if not report['formal_identity']['read_errors'] and not report['packages']['read_errors'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
