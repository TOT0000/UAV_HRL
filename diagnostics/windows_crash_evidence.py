"""Read-only Windows crash evidence and a standard-library child observer.

No torch/NumPy/project imports. The minidump reader loads only small metadata
streams and selected context/stack bytes, never the hundreds of MB memory dump.
It reports addresses and module ownership, not a symbol-unwound call stack.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pe_image_metadata(path, *, include_sha256=True):
    """Read PE timestamp/SizeOfImage without loading or executing the image."""
    path = Path(path)
    with path.open('rb') as image:
        image.seek(60); pe_offset, = struct.unpack('<I', image.read(4))
        image.seek(pe_offset)
        if image.read(4) != b'PE\x00\x00':
            raise ValueError('not a PE image')
        machine, sections, timestamp = struct.unpack('<HHI', image.read(8))
        image.seek(pe_offset + 24 + 56); image_size, = struct.unpack('<I', image.read(4))
    return {'path': str(path), 'file_bytes': path.stat().st_size, 'size_of_image': image_size,
            'machine': hex(machine), 'section_count': sections, 'timestamp': timestamp,
            'sha256': sha256_file(path) if include_sha256 else None, 'method': 'read-only PE header; DLL not loaded'}


def correlate_debug_log(path):
    """Resolve older debug logs whose module sizes were not yet available.

    Raw events remain untouched. PE sizes come from the recorded exact file
    paths and their hashes are retained, rather than inventing address ranges.
    """
    path = Path(path)
    loaded, unloaded, images, exceptions, exits = {}, [], {}, [], []
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    for event in rows:
        if event['event_code'] in (3, 6, 7):
            module = dict(event['module'])
            if module.get('path') and not module.get('size'):
                recorded_path = module['path']
                if recorded_path not in images:
                    try:
                        images[recorded_path] = pe_image_metadata(recorded_path)
                    except (OSError, ValueError, struct.error) as error:
                        images[recorded_path] = {'error': str(error), 'size_of_image': 0}
                module['size'] = images[recorded_path]['size_of_image']
                module['size_resolution'] = 'posthoc read-only PE header, see image metadata/hash'
            if event['event_code'] == 7:
                loaded.pop(module['base'], None); unloaded.append(module)
            else:
                loaded[module['base']] = module
        if event['event_code'] == 1 and event.get('exception', {}).get('code') == 0xC0000005:
            exception = dict(event['exception'])
            address = exception['address']
            exception['loaded_module_resolved'] = module_owner(address, loaded.values())
            exception['unloaded_module_resolved'] = module_owner(address, reversed(unloaded))
            exceptions.append({'at': event['at'], 'pid': event['pid'], 'tid': event['tid'], 'exception': exception, 'dump': event.get('dump')})
        if event['event_code'] == 5:
            exits.append(event)
    return {'schema': 'windows-debug-log-correlation-v1', 'at': utc_now(), 'source_path': str(path.resolve()),
            'source_sha256': sha256_file(path), 'access_violations': exceptions, 'exit_events': exits, 'pe_images': images,
            'scope': 'event addresses, first/second-chance status and observed unloads; raw logs unchanged; not a symbol-unwound stack'}


class MinidumpReader:
    def __init__(self, path):
        self.path = Path(path)
        self.handle = self.path.open('rb')
        self.size = self.path.stat().st_size
        try:
            self._load_directory()
        except BaseException:
            self.handle.close()
            raise

    def _load_directory(self):
        header = self.read(0, 32)
        magic, self.version, count, directory_rva, self.checksum, self.timestamp, self.flags = struct.unpack('<4sIIIIIQ', header)
        if magic != b'MDMP':
            raise ValueError('not a Windows minidump')
        if count > 10000:
            raise ValueError('implausible stream count')
        self.streams = {}
        for index in range(count):
            kind, size, rva = struct.unpack('<III', self.read(directory_rva + index * 12, 12))
            if kind == 0:  # UnusedStream placeholders can occur more than once.
                continue
            if kind in self.streams:
                raise ValueError('duplicate minidump stream')
            self.streams[kind] = {'size': size, 'rva': rva}

    def close(self):
        self.handle.close()

    def read(self, offset, size):
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError('minidump RVA exceeds file')
        self.handle.seek(offset)
        value = self.handle.read(size)
        if len(value) != size:
            raise ValueError('truncated minidump')
        return value

    def string(self, rva):
        size, = struct.unpack('<I', self.read(rva, 4))
        if size > 1024 * 1024 or size % 2:
            raise ValueError('invalid minidump UTF-16 string')
        return self.read(rva + 4, size).decode('utf-16-le', errors='replace')

    def modules(self):
        stream = self.streams.get(4)
        if not stream:
            return []
        count, = struct.unpack('<I', self.read(stream['rva'], 4))
        if 4 + count * 108 > stream['size']:
            raise ValueError('truncated loaded module stream')
        result = []
        for index in range(count):
            data = self.read(stream['rva'] + 4 + index * 108, 108)
            base, size, checksum, timestamp, name_rva = struct.unpack_from('<QIIII', data)
            version_ms, version_ls = struct.unpack_from('<II', data, 32)
            version = [version_ms >> 16, version_ms & 65535, version_ls >> 16, version_ls & 65535]
            result.append({'base': base, 'base_hex': hex(base), 'size': size, 'path': self.string(name_rva),
                           'timestamp': timestamp, 'checksum': checksum, 'file_version': '.'.join(map(str, version)),
                           'state': 'loaded'})
        return result

    def unloaded_modules(self):
        stream = self.streams.get(14)
        if not stream:
            return []
        header_size, entry_size, count = struct.unpack('<III', self.read(stream['rva'], 12))
        if header_size < 12 or entry_size < 24 or header_size + entry_size * count > stream['size']:
            raise ValueError('invalid unloaded module list')
        result = []
        for index in range(count):
            base, size, checksum, timestamp, name_rva = struct.unpack('<QIIII', self.read(stream['rva'] + header_size + entry_size * index, 24))
            result.append({'base': base, 'base_hex': hex(base), 'size': size, 'path': self.string(name_rva),
                           'timestamp': timestamp, 'checksum': checksum, 'state': 'unloaded'})
        return result

    def exception(self):
        stream = self.streams.get(6)
        if not stream:
            return None
        data = self.read(stream['rva'], min(stream['size'], 168))
        if len(data) < 168:
            raise ValueError('truncated exception stream')
        tid, = struct.unpack_from('<I', data)
        code, flags, record_ptr, address, parameter_count, _padding = struct.unpack_from('<IIQQII', data, 8)
        if parameter_count > 15:
            raise ValueError('invalid exception parameter count')
        information = list(struct.unpack_from('<15Q', data, 40))[:parameter_count]
        context_size, context_rva = struct.unpack_from('<II', data, 160)
        context = self.read(context_rva, context_size)
        registers = {}
        # CONTEXT_AMD64 is distinguished by bit 0x100000 in ContextFlags.
        if len(context) >= 256 and struct.unpack_from('<I', context, 48)[0] & 0x100000:
            for name, offset in [('rax', 120), ('rcx', 128), ('rdx', 136), ('rbx', 144), ('rsp', 152),
                                 ('rbp', 160), ('rsi', 168), ('rdi', 176), ('r8', 184), ('r9', 192),
                                 ('r10', 200), ('r11', 208), ('r12', 216), ('r13', 224), ('r14', 232),
                                 ('r15', 240), ('rip', 248)]:
                registers[name] = struct.unpack_from('<Q', context, offset)[0]
        access = None
        if code == 0xC0000005 and information:
            access = {0: 'read', 1: 'write', 8: 'execute'}.get(information[0], 'unknown')
        return {'thread_id': tid, 'code': code, 'code_hex': hex(code), 'flags': flags,
                'exception_address': address, 'exception_address_hex': hex(address),
                'information': information, 'access_type': access,
                'access_target': information[1] if len(information) > 1 else None,
                'context_size': context_size, 'registers': {name: hex(value) for name, value in registers.items()},
                '_register_values': registers}

    def region(self, address):
        stream = self.streams.get(16)
        if not stream:
            return None
        header_size, entry_size, count = struct.unpack('<IIQ', self.read(stream['rva'], 16))
        if header_size < 16 or entry_size < 48 or header_size + entry_size * count > stream['size']:
            raise ValueError('invalid memory information list')
        for index in range(count):
            row = self.read(stream['rva'] + header_size + index * entry_size, 48)
            base, allocation, allocation_protect, _align, size, state, protect, kind, _align2 = struct.unpack('<QQIIQIIII', row)
            if base <= address < base + size:
                return {'base': hex(base), 'allocation_base': hex(allocation), 'region_size': size,
                        'allocation_protect': hex(allocation_protect), 'state': hex(state),
                        'state_name': {0x1000: 'MEM_COMMIT', 0x2000: 'MEM_RESERVE', 0x10000: 'MEM_FREE'}.get(state),
                        'protect': hex(protect), 'type': hex(kind)}
        return None

    def thread_stack(self, thread_id, rsp, max_bytes=256):
        stream = self.streams.get(3)
        if not stream or rsp is None:
            return None
        count, = struct.unpack('<I', self.read(stream['rva'], 4))
        if count * 48 + 4 > stream['size']:
            raise ValueError('truncated thread list')
        for index in range(count):
            row = self.read(stream['rva'] + 4 + index * 48, 48)
            tid, = struct.unpack_from('<I', row)
            if tid == thread_id:
                base, size, rva = struct.unpack_from('<QII', row, 24)
                if not base <= rsp < base + size:
                    return {'reason': 'RSP outside stored thread stack', 'base': hex(base), 'size': size}
                length = min(max_bytes, base + size - rsp)
                data = self.read(rva + rsp - base, length)
                return {'rsp': hex(rsp), 'bytes': data.hex(), 'qwords': [hex(x[0]) for x in struct.iter_unpack('<Q', data[:len(data) // 8 * 8])],
                        'scope': 'raw stack words; these are not a symbol-unwound call stack'}
        return None


def module_owner(address, modules):
    if address is None:
        return None
    for row in modules:
        if row['base'] <= address < row['base'] + row['size']:
            return {**row, 'offset': address - row['base'], 'offset_hex': hex(address - row['base'])}
    return None


def parse_minidump(path, *, include_sha256=True):
    reader = MinidumpReader(path)
    try:
        modules, unloaded, exception = reader.modules(), reader.unloaded_modules(), reader.exception()
        if exception:
            registers = exception.pop('_register_values')
            address = exception['exception_address']
            exception['loaded_module'] = module_owner(address, modules)
            exception['unloaded_module'] = module_owner(address, unloaded)
            exception['address_region'] = reader.region(address)
            exception['raw_stack'] = reader.thread_stack(exception['thread_id'], registers.get('rsp'))
            if exception['raw_stack'] and 'qwords' in exception['raw_stack']:
                exception['raw_stack']['words_in_loaded_modules'] = [
                    {'stack_word_index': index, 'address': value, 'module': owner}
                    for index, value in enumerate(exception['raw_stack']['qwords'])
                    if (owner := module_owner(int(value, 16), modules)) is not None]
        return {'schema': 'windows-minidump-metadata-v1', 'parsed_at': utc_now(), 'source_path': str(Path(path).resolve()),
                'source_bytes': reader.size, 'source_sha256': sha256_file(path) if include_sha256 else None,
                'dump_timestamp_utc': datetime.fromtimestamp(reader.timestamp, timezone.utc).isoformat(),
                'streams': {str(k): value for k, value in reader.streams.items()}, 'exception': exception,
                'loaded_modules': modules, 'unloaded_modules': unloaded,
                'operation': 'read-only metadata/context/selected stack reads; no executable imports, no full dump copied'}
    finally:
        reader.close()


def summarize_repro_windows_evidence(root_directory, *, parse_dumps=True):
    """Read all case observers, preserving incomplete and first-chance states.

    This does not run experiments or certify policy quality. DriverStore runtime
    initialization evidence is distinguished from the System32 nvcuda stub that
    may load on an ordinary torch import, even in a successful NVML-only case.
    """
    root = Path(root_directory).resolve()
    cases, errors = [], []

    def optional_json(path):
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as error:
            errors.append({'path': str(path), 'error': str(error)})
            return None

    def option(argv, key):
        argv = argv or []
        return argv[argv.index(key) + 1] if key in argv and argv.index(key) + 1 < len(argv) else None

    for outer in sorted(root.rglob('outer_evidence')):
        if not outer.is_dir():
            continue
        directory = outer.parent
        case = optional_json(directory / 'case.json') or {}
        process = optional_json(outer / 'process_result.json')
        identity = optional_json(outer / 'child_identity.json') or {}
        command = optional_json(outer / 'command.json') or {}
        result = optional_json(directory / 'result.json')
        progress = optional_json(directory / 'progress.json')
        snapshot = optional_json(directory / 'snapshot_operations.json')
        phase = optional_json(directory / 'phase/phase_current.json')
        debug_path = outer / 'debug_events.jsonl'
        events = []
        if debug_path.is_file():
            for index, line in enumerate(debug_path.read_text(encoding='utf-8').splitlines()):
                if line.strip():
                    try:
                        events.append(json.loads(line))
                    except ValueError as error:
                        errors.append({'path': str(debug_path), 'line': index + 1, 'error': str(error)})
        avs = [row for row in events if row.get('exception', {}).get('code') == 0xC0000005]
        loads = [row['module'] for row in events if row.get('event_code') in (3, 6) and row.get('module')]
        runtime_loads = [row for row in loads if 'driverstore' in (row.get('path') or '').lower() and
                         Path(row['path']).name.lower() in ('nvcuda64.dll', 'nvdxgdmal64.dll')]
        stub_loads = [row for row in loads if Path(row.get('path') or '').name.lower() == 'nvcuda.dll']
        resources = []
        resource_path = outer / 'resources.jsonl'
        if resource_path.is_file():
            for index, line in enumerate(resource_path.read_text(encoding='utf-8').splitlines()):
                if line.strip():
                    try:
                        resources.append(json.loads(line))
                    except ValueError as error:
                        errors.append({'path': str(resource_path), 'line': index + 1, 'error': str(error)})
        def resource_extreme(section, key, function):
            values = [row[section][key] for row in resources if key in row.get(section, {})]
            return function(values) if values else None
        dump_reports = []
        for dump in sorted(outer.glob('*.dmp')):
            row = {'path': str(dump), 'bytes': dump.stat().st_size}
            if not row['bytes']:
                row.update(valid=False, reason='zero-byte failed dump; not usable native evidence')
            elif parse_dumps:
                metadata_path = dump.with_suffix(dump.suffix + '.metadata.json')
                try:
                    metadata = optional_json(metadata_path)
                    checksum = sha256_file(dump)
                    if not metadata or metadata.get('source_sha256') != checksum:
                        metadata = parse_minidump(dump)
                        write_json(metadata_path, metadata)
                    exc = metadata.get('exception')
                    row.update(valid=True, sha256=checksum, metadata_path=str(metadata_path), exception=exc)
                except (OSError, ValueError, struct.error) as error:
                    row.update(valid=False, error=str(error))
                    errors.append({'path': str(dump), 'error': str(error)})
            else:
                row['valid'] = None
            dump_reports.append(row)
        debugger = command.get('debugger_attached') is True
        code = process.get('unsigned_exit_code', process.get('exit_code')) if process else None
        pid = identity.get('pid', process.get('pid') if process else case.get('pid'))
        complete_debug_observation = bool(debugger and debug_path.is_file() and process is not None and type(code) is int and any(
            row.get('event_code') == 5 and row.get('pid') == pid and isinstance(row.get('exit_code'), int)
            and row['exit_code'] & 0xffffffff == code & 0xffffffff for row in events))
        # Positive observations remain evidence even if the final observer log
        # is incomplete; absence requires a complete, matching process exit.
        no_av = False if avs else (True if complete_debug_observation else None)
        no_runtime_init = False if runtime_loads else (True if complete_debug_observation else None)
        terminal = result.get('terminal') is True if result else False
        if process is None:
            status = 'RUNNING_OR_NOT_FINALIZED'
        elif code != 0:
            status = 'FAILED'
        elif result and terminal and result.get('status') == 'COMPLETED':
            status = 'COMPLETED_UAV_CASE'
        else:
            status = 'PROCESS_COMPLETED_WITHOUT_UAV_TERMINAL_RESULT'
        expected_sha = case.get('fixture', {}).get('identity', {}).get('source_sha256')
        actual_sha = result.get('source_checkpoint_sha256_after') if result else None
        hashes_same = expected_sha == actual_sha if expected_sha is not None and actual_sha is not None else None
        invariants = result.get('evaluation_invariants') if result else None
        invariant_pass = bool(invariants) and all(value is True for value in invariants.values()) if invariants is not None else None
        cases.append({'case': str(directory.relative_to(root)), 'directory': str(directory), 'mode': case.get('mode'),
                      'cuda_check_requested': option(case.get('argv'), '--cuda-check'),
                      'child_environment': case.get('environment'), 'feature_switches': case.get('feature_switches'),
                      'pid': pid,
                      'status': status, 'exit_code': code, 'exit_code_hex': hex(code & 0xffffffff) if isinstance(code, int) else None,
                      'debugger_attached': debugger, 'case_json_status': case.get('status'), 'fixture_ready': bool(case.get('fixture')),
                      'debug_observation_complete': complete_debug_observation,
                      'terminal_result': terminal, 'last_progress': progress, 'last_phase': phase, 'snapshot_operations': snapshot,
                      'source_checkpoint_hashes_unchanged': hashes_same, 'evaluation_invariants_pass': invariant_pass,
                      'first_chance_av_count': sum(row['exception']['first_chance'] for row in avs),
                      'second_chance_av_count': sum(not row['exception']['first_chance'] for row in avs),
                      'no_av_observed_in_debugger': no_av, 'driverstore_runtime_modules': runtime_loads,
                      'no_driverstore_runtime_init_observed': no_runtime_init, 'nvcuda_stub_modules': stub_loads,
                      'av_sequence': avs, 'dump_metadata': dump_reports,
                      'resources': {'samples': len(resources), 'available_ram_min_bytes': resource_extreme('system', 'ullAvailPhys', min),
                                    'available_system_commit_min_bytes': resource_extreme('system', 'ullAvailPageFile', min),
                                    'process_rss_max_bytes': resource_extreme('process', 'WorkingSetSize', max),
                                    'process_private_commit_max_bytes': resource_extreme('process', 'PrivateUsage', max),
                                    'disk_free_min_bytes': resource_extreme('disk', 'free', min)},
                      'evidence_paths': {name: str(path) for name, path in [('command', outer / 'command.json'),
                                         ('process', outer / 'process_result.json'), ('debug', debug_path),
                                         ('stderr', outer / 'stderr.log'), ('resources', resource_path)] if path.exists()}})
    return {'schema': 'movement-repro-windows-evidence-matrix-v1', 'generated_at': utc_now(), 'root_directory': str(root),
            'case_count': len(cases), 'cases': cases, 'read_errors': errors,
            'interpretation': ['First-chance AV or stderr text alone does not imply process failure.',
                               'An absent debug log cannot certify absence of AV or runtime driver initialization.',
                               'The System32 nvcuda.dll import stub is separated from DriverStore runtime initialization.',
                               'Native error module/location does not establish a critic/reward learning cause.']}


def write_repro_matrix_markdown(path, report):
    lines = ['# Movement crash 功能對照：Windows 外部證據', '',
             '本表只盤點執行證據，不將 first-chance 訊息當成真正終止，也不作 critic／reward 主因判讀。', '',
             '| Case | mode／CUDA check | 狀態／exit | 最後 movement steps | AV first／second | DriverStore runtime 模組觀察到 |',
             '|---|---|---|---:|---:|---|']
    for row in report['cases']:
        movement = (row['last_progress'] or {}).get('completed_movement_steps', '未知')
        modules = ', '.join(sorted({Path(item['path']).name for item in row['driverstore_runtime_modules']}))
        if not row['debugger_attached']:
            modules = '未知（無 debugger）'
        elif not modules:
            modules = '未觀察到' if row['no_driverstore_runtime_init_observed'] else '尚未完成觀察'
        lines.append(f"| {row['case']} | {row['mode']}／{row['cuda_check_requested']} | {row['status']}／{row['exit_code_hex']} | {movement} | {row['first_chance_av_count']}／{row['second_chance_av_count']} | {modules} |")
    lines += ['', '資料完整性與每個 first／second-chance exception、dump、module 位址、snapshot 實際呼叫數及資源最小／最大值見同名 JSON。',
              'System32 的 nvcuda.dll stub 可在普通 torch import 時載入；它本身不等於已執行 CUDA runtime device 初始化。',
              f"產生時間（UTC）：{report['generated_at']}。read errors：{len(report['read_errors'])}。"]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD)] + [(name, ctypes.c_ulonglong) for name in
        ('ullTotalPhys', 'ullAvailPhys', 'ullTotalPageFile', 'ullAvailPageFile', 'ullTotalVirtual', 'ullAvailVirtual', 'ullAvailExtendedVirtual')]


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in
        ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
         'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]


def memory_sample(pid, disk_path):
    row = {'at': utc_now(), 'pid': pid, 'disk': dict(zip(('total', 'used', 'free'), shutil.disk_usage(disk_path)))}
    if os.name != 'nt':
        return {**row, 'windows_memory': 'not_windows'}
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    state = MEMORYSTATUSEX(); state.dwLength = ctypes.sizeof(state)
    if kernel.GlobalMemoryStatusEx(ctypes.byref(state)):
        row['system'] = {name: getattr(state, name) for name, _ in state._fields_}
        row['system']['commit_available_interpretation'] = 'ullAvailPageFile is available system commit, not unused pagefile bytes'
    else:
        row['system_error'] = ctypes.get_last_error()
    handle = kernel.OpenProcess(0x1000 | 0x10, False, pid)
    if handle:
        try:
            state2 = PROCESS_MEMORY_COUNTERS_EX(); state2.cb = ctypes.sizeof(state2)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(state2), ctypes.sizeof(state2)):
                row['process'] = {name: getattr(state2, name) for name, _ in state2._fields_}
            else:
                row['process_error'] = ctypes.get_last_error()
        finally:
            kernel.CloseHandle(handle)
    else:
        row['process_error'] = ctypes.get_last_error()
    return row


def environment_metadata():
    return {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
            'architecture': platform.architecture(), 'packages': {d.metadata.get('Name', 'unknown'): d.version for d in importlib.metadata.distributions()},
            'selected_environment': {name: os.environ.get(name) for name in ('CUDA_VISIBLE_DEVICES', 'PYTORCH_NVML_BASED_CUDA_CHECK', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONFAULTHANDLER')}}


class EXCEPTION_RECORD(ctypes.Structure):
    _fields_ = [('ExceptionCode', wintypes.DWORD), ('ExceptionFlags', wintypes.DWORD),
                ('ExceptionRecord', ctypes.c_void_p), ('ExceptionAddress', ctypes.c_void_p),
                ('NumberParameters', wintypes.DWORD), ('ExceptionInformation', ctypes.c_size_t * 15)]


class EXCEPTION_DEBUG_INFO(ctypes.Structure):
    _fields_ = [('ExceptionRecord', EXCEPTION_RECORD), ('dwFirstChance', wintypes.DWORD)]


class CREATE_PROCESS_DEBUG_INFO(ctypes.Structure):
    _fields_ = [('hFile', wintypes.HANDLE), ('hProcess', wintypes.HANDLE), ('hThread', wintypes.HANDLE),
                ('lpBaseOfImage', ctypes.c_void_p), ('dwDebugInfoFileOffset', wintypes.DWORD), ('nDebugInfoSize', wintypes.DWORD),
                ('lpThreadLocalBase', ctypes.c_void_p), ('lpStartAddress', ctypes.c_void_p), ('lpImageName', ctypes.c_void_p), ('fUnicode', wintypes.WORD)]


class LOAD_DLL_DEBUG_INFO(ctypes.Structure):
    _fields_ = [('hFile', wintypes.HANDLE), ('lpBaseOfDll', ctypes.c_void_p), ('dwDebugInfoFileOffset', wintypes.DWORD),
                ('nDebugInfoSize', wintypes.DWORD), ('lpImageName', ctypes.c_void_p), ('fUnicode', wintypes.WORD)]


class DEBUG_UNION(ctypes.Union):
    _fields_ = [('Exception', EXCEPTION_DEBUG_INFO), ('CreateProcessInfo', CREATE_PROCESS_DEBUG_INFO),
                ('LoadDll', LOAD_DLL_DEBUG_INFO), ('UnloadDllBase', ctypes.c_void_p), ('ExitCode', wintypes.DWORD),
                ('_padding', ctypes.c_byte * 160)]


class DEBUG_EVENT(ctypes.Structure):
    _fields_ = [('dwDebugEventCode', wintypes.DWORD), ('dwProcessId', wintypes.DWORD), ('dwThreadId', wintypes.DWORD), ('u', DEBUG_UNION)]


class MODULEINFO(ctypes.Structure):
    _fields_ = [('lpBaseOfDll', ctypes.c_void_p), ('SizeOfImage', wintypes.DWORD), ('EntryPoint', ctypes.c_void_p)]


class EXCEPTION_POINTERS(ctypes.Structure):
    _fields_ = [('ExceptionRecord', ctypes.POINTER(EXCEPTION_RECORD)), ('ContextRecord', ctypes.c_void_p)]


class MINIDUMP_EXCEPTION_INFORMATION(ctypes.Structure):
    _pack_ = 4  # DbgHelp minidump API structures use 4-byte packing.
    _fields_ = [('ThreadId', wintypes.DWORD), ('ExceptionPointers', ctypes.POINTER(EXCEPTION_POINTERS)), ('ClientPointers', wintypes.BOOL)]


def debug_child(child, output, resources, disk_path, sample_seconds, max_first_chance_dumps=2):
    """Observe native exceptions, pass them to the child unchanged, capture dumps.

    A first-chance AV is NOT declared fatal: application SEH handlers still run.
    Initial loader breakpoint is the only exception handled by this debugger.
    Dumps are small normal+unloaded-module/thread/memory-map metadata dumps.
    """
    if os.name != 'nt' or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError('native debug observer requires 64-bit Windows')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    dbghelp = ctypes.WinDLL('dbghelp', use_last_error=True)
    kernel.WaitForDebugEvent.argtypes = [ctypes.POINTER(DEBUG_EVENT), wintypes.DWORD]
    kernel.ContinueDebugEvent.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.DWORD]
    kernel.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]; kernel.OpenThread.restype = wintypes.HANDLE
    kernel.GetThreadContext.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    psapi.GetModuleInformation.argtypes = [wintypes.HANDLE, wintypes.HMODULE, ctypes.POINTER(MODULEINFO), wintypes.DWORD]
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    dbghelp.MiniDumpWriteDump.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD,
                                        ctypes.POINTER(MINIDUMP_EXCEPTION_INFORMATION), ctypes.c_void_p, ctypes.c_void_p]
    dbghelp.MiniDumpWriteDump.restype = wintypes.BOOL
    process_handle = wintypes.HANDLE(int(child._handle))
    modules, unloaded, initial_breakpoint, av_dumps = {}, [], True, 0
    next_sample = 0.0

    def dump_exception(event, first):
        import msvcrt
        path = output / f'av_{"first" if first else "second"}_pid{event.dwProcessId}_tid{event.dwThreadId}_{av_dumps:03d}.dmp'
        handle = kernel.OpenThread(0x8 | 0x40, False, event.dwThreadId)
        if not handle:
            return {'error': 'OpenThread', 'windows_error': ctypes.get_last_error()}
        try:
            buffer = ctypes.create_string_buffer(2048 + 16)
            aligned = (ctypes.addressof(buffer) + 15) & ~15
            ctypes.c_uint32.from_address(aligned + 48).value = 0x0010001F
            if not kernel.GetThreadContext(handle, aligned):
                return {'error': 'GetThreadContext', 'windows_error': ctypes.get_last_error()}
            pointers = EXCEPTION_POINTERS(ctypes.pointer(event.u.Exception.ExceptionRecord), aligned)
            information = MINIDUMP_EXCEPTION_INFORMATION(event.dwThreadId, ctypes.pointer(pointers), False)
            with path.open('wb') as destination:
                okay = dbghelp.MiniDumpWriteDump(process_handle, event.dwProcessId, wintypes.HANDLE(msvcrt.get_osfhandle(destination.fileno())),
                                                 0x1920, ctypes.byref(information), None, None)
                error = ctypes.get_last_error()
            return {'path': str(path), 'bytes': path.stat().st_size, 'success': bool(okay), 'windows_error': error if not okay else None,
                    'dump_type': 'normal + unloaded_modules + thread_info + memory_map + process_thread_data; not full memory'}
        finally:
            kernel.CloseHandle(handle)

    def module_data(base, file_handle):
        size, path = 0, None
        info = MODULEINFO()
        if psapi.GetModuleInformation(process_handle, wintypes.HMODULE(base), ctypes.byref(info), ctypes.sizeof(info)):
            size = int(info.SizeOfImage)
        name = ctypes.create_unicode_buffer(32768)
        if file_handle and kernel.GetFinalPathNameByHandleW(file_handle, name, len(name), 0):
            path = name.value
        elif psapi.GetModuleFileNameExW(process_handle, wintypes.HMODULE(base), name, len(name)):
            path = name.value
        if not size and path:
            # Loader's PEB lists need not be ready at LOAD_DLL_DEBUG_EVENT.
            # Read SizeOfImage from the on-disk PE rather than assuming size=0.
            try:
                size = pe_image_metadata(path, include_sha256=False)['size_of_image']
            except (OSError, ValueError, struct.error):
                pass
        return {'base': int(base), 'base_hex': hex(int(base)), 'size': size, 'path': path, 'state': 'loaded', 'loaded_at': utc_now()}

    with (output / 'debug_events.jsonl').open('w', encoding='utf-8') as log:
        while True:
            if time.monotonic() >= next_sample:
                resources.write(json.dumps(memory_sample(child.pid, disk_path), ensure_ascii=False) + '\n'); resources.flush()
                next_sample = time.monotonic() + sample_seconds
            event = DEBUG_EVENT()
            if not kernel.WaitForDebugEvent(ctypes.byref(event), 200):
                error = ctypes.get_last_error()
                if error not in (0, 121):
                    raise ctypes.WinError(error)
                if child.poll() is not None:
                    return child.returncode
                continue
            code = int(event.dwDebugEventCode)
            record = {'at': utc_now(), 'event_code': code, 'pid': int(event.dwProcessId), 'tid': int(event.dwThreadId)}
            status = 0x10002  # DBG_CONTINUE for non-exception debug events.
            exiting = False
            if code in (3, 6):
                info = event.u.CreateProcessInfo if code == 3 else event.u.LoadDll
                base = info.lpBaseOfImage if code == 3 else info.lpBaseOfDll
                row = module_data(base, info.hFile)
                modules[int(base)] = row
                record['module'] = row
                if info.hFile:
                    kernel.CloseHandle(info.hFile)
            elif code == 7:
                base = int(event.u.UnloadDllBase)
                row = {**modules.pop(base, {'base': base, 'base_hex': hex(base), 'size': 0, 'path': None}), 'state': 'unloaded', 'unloaded_at': utc_now()}
                unloaded.append(row); record['module'] = row
            elif code == 1:
                info = event.u.Exception; exc = info.ExceptionRecord
                first = bool(info.dwFirstChance); address = int(exc.ExceptionAddress or 0)
                record['exception'] = {'code': int(exc.ExceptionCode), 'code_hex': hex(exc.ExceptionCode), 'first_chance': first,
                    'address': address, 'address_hex': hex(address), 'information': list(exc.ExceptionInformation)[:exc.NumberParameters],
                    'loaded_module': module_owner(address, modules.values()), 'unloaded_module': module_owner(address, reversed(unloaded))}
                status = 0x80010001  # Preserve application SEH behavior.
                if exc.ExceptionCode == 0x80000003 and initial_breakpoint:
                    initial_breakpoint = False; status = 0x10002
                    record['initial_loader_breakpoint_handled'] = True
                elif exc.ExceptionCode == 0xC0000005 and (not first or av_dumps < max_first_chance_dumps):
                    av_dumps += 1; record['dump'] = dump_exception(event, first)
                    record['not_declared_fatal'] = first
            elif code == 5:
                record['exit_code'] = int(event.u.ExitCode); exiting = True
            log.write(json.dumps(record, ensure_ascii=False) + '\n'); log.flush()
            if not kernel.ContinueDebugEvent(event.dwProcessId, event.dwThreadId, status):
                raise ctypes.WinError(ctypes.get_last_error())
            if exiting:
                child.wait()
                return child.returncode


def observe_child(command, output_dir, cwd, sample_seconds=5.0, debugger=False):
    """Run one child, without debugger/probe injection or retrying failures."""
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env['PYTHONFAULTHANDLER'] = '1'; env['PYTHONUNBUFFERED'] = '1'
    started = utc_now(); clock_start = time.monotonic()
    write_json(output / 'environment.json', environment_metadata())
    write_json(output / 'command.json', {'command': command, 'windows_command_line': subprocess.list2cmdline(command),
               'cwd': str(Path(cwd).resolve()), 'started_at': started, 'debugger_attached': debugger,
               'observer_source_sha256': sha256_file(__file__),
               'child_error_mode': 'SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX (inherited by this child only)' if os.name == 'nt' else None,
               'child_env_overrides': {'PYTHONFAULTHANDLER': '1', 'PYTHONUNBUFFERED': '1'}})
    with (output / 'stdout.log').open('wb') as stdout, (output / 'stderr.log').open('wb') as stderr, (output / 'resources.jsonl').open('w', encoding='utf-8') as resources:
        kernel_error_mode, previous_error_mode = None, None
        if os.name == 'nt':
            kernel_error_mode = ctypes.WinDLL('kernel32', use_last_error=True).SetErrorMode
            kernel_error_mode.argtypes = [wintypes.UINT]; kernel_error_mode.restype = wintypes.UINT
            previous_error_mode = kernel_error_mode(0x3)
        try:
            child = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) | (2 if debugger else 0))
        finally:
            if kernel_error_mode is not None:
                kernel_error_mode(previous_error_mode)
        write_json(output / 'child_identity.json', {'pid': child.pid, 'started_at': started, 'command': command})
        if debugger:
            code = debug_child(child, output, resources, output, sample_seconds)
        else:
            while True:
                resources.write(json.dumps(memory_sample(child.pid, output), ensure_ascii=False) + '\n')
                resources.flush()
                code = child.poll()
                if code is not None:
                    break
                try:
                    child.wait(timeout=sample_seconds)
                except subprocess.TimeoutExpired:
                    pass
    result = {'schema': 'windows-child-evidence-v1', 'pid': child.pid, 'started_at': started, 'finished_at': utc_now(),
              'exit_code': code, 'unsigned_exit_code': code & 0xffffffff, 'exit_code_hex': hex(code & 0xffffffff),
              'wall_seconds': time.monotonic() - clock_start, 'command': command, 'cwd': str(Path(cwd).resolve()),
              'debugger_attached': debugger, 'native_cause_claimed': False}
    write_json(output / 'process_result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parse-dump', type=Path)
    parser.add_argument('--correlate-debug-log', type=Path)
    parser.add_argument('--summarize-repro-root', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cwd', type=Path, default=Path.cwd())
    parser.add_argument('--sample-seconds', type=float, default=5.0)
    parser.add_argument('--debugger', action='store_true', help='Windows native exception observer; preserves first-chance exceptions, small AV dumps')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.parse_dump:
        report = parse_minidump(args.parse_dump)
        path = args.output_dir / (args.parse_dump.name + '.metadata.json')
        write_json(path, report)
        print(json.dumps({'report': str(path.resolve()), 'exception': report['exception']}, ensure_ascii=False), flush=True)
        return 0
    if args.correlate_debug_log:
        report = correlate_debug_log(args.correlate_debug_log)
        path = args.output_dir / 'debug_log_correlation.json'
        write_json(path, report)
        print(json.dumps({'report': str(path.resolve()), 'access_violations': report['access_violations'], 'exit_events': report['exit_events']}, ensure_ascii=False), flush=True)
        return 0
    if args.summarize_repro_root:
        report = summarize_repro_windows_evidence(args.summarize_repro_root)
        path = args.output_dir / 'repro_windows_evidence_matrix.json'
        write_json(path, report)
        write_repro_matrix_markdown(path.with_suffix('.md'), report)
        print(json.dumps({'report': str(path.resolve()), 'case_count': report['case_count'], 'read_errors': len(report['read_errors'])}, ensure_ascii=False), flush=True)
        return 0 if not report['read_errors'] else 1
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.sample_seconds <= 0:
        parser.error('provide a child command after -- and a positive sample interval')
    result = observe_child(command, args.output_dir, args.cwd, args.sample_seconds, args.debugger)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result['exit_code'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
