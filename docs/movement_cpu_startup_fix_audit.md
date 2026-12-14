# CPU movement 診斷的 CUDA 啟動層核查

本文件記錄 2026-12-09 的原生崩潰定位與窄幅啟動修正；不把這項發現當成
critic 或 reward 導致訓練 EE 下降的證據。完整 500 秒修復驗證、四種功能
消融及正式診斷，應以各自的 manifest、terminal result 和原始證據為準。

## 故障定位證據

目前最有力的證據不是 Python faulthandler 當時停在 NumPy、hashlib 或
deepcopy 的哪一行，而是 Windows 記錄的實際 native 執行位址：

- 原 native evaluation（不傳 DiagnosisController）的 A ep200、scene index 2
  在 `native_a200_s2_runtime_r2/outer_evidence` 記錄了子程序 PID 71152、
  exit `0xC0000005`、81.797 秒。
- 同一程序先在 `0x7ff8239f0000` 載入 `nvdxgdmal64.dll`，再卸載；後來
  exception first chance 及 second chance 都落在 `0x7ff8239f8190`。
  位址為已卸載模組起點加 `0x8190`，exception information 第一項為 8
  （execute access violation）。最後程序確實以原生錯誤碼退出。
- 四份既有 Windows dump 的 metadata 也提供相同的已卸載模組名稱與
  `+0x8190` 位移；八份 WER 紀錄及其雜湊另有保存。

證據目錄：

```text
results/movement_crash_repro/20261209/native_a200_s2_runtime_r2/outer_evidence/
  debug_events.jsonl
  process_result.json
results/movement_crash_repro/20261209/windows_evidence/
  python.exe.24128.dmp.metadata.json
  python.exe.63784.dmp.metadata.json
  python.exe.76072.dmp.metadata.json
  python.exe.78624.dmp.metadata.json
  wer_copy_manifest.json
```

此處的 r1 fixture 嘗試因 Python 設定錯誤退出，不能算成另一個 native
reproduction。r2 舊版 debugger 的手動 minidump 寫入失敗也有明列；上述
load/unload/exception/exit 是 debugger 原始事件，不宣稱當次 dump 成功。

## 為什麼 CPU 模式仍可能觸發此原生路徑

本機 PyTorch 是 `2.13.0+cu126`。直接讀取安裝的
`envs/uav_hrl/Lib/site-packages/torch/cuda/__init__.py` 可確認：

- `is_available`（約 169–188 行）預設呼叫 `_cuda_getDeviceCount`；該路徑
  使用 CUDA Runtime `cudaGetDeviceCount`，並會經 `cuInit` 初始化 driver。
- 當 `PYTORCH_NVML_BASED_CUDA_CHECK=1`，它改用 `device_count`。
- `_device_count_nvml`（約 1092–1100 行）先解析 `CUDA_VISIBLE_DEVICES`；
  `-1` 產生空的可見裝置列表，立即回傳 0，不需要實際 NVML discovery。
- `device_count`（約 1150–1170 行）收到這個非負 0，就不 fallback 到
  `_cuda_getDeviceCount`。

專案 `td3.py:27–31` 在 import 時執行兩次 `is_available` 及一次
`device_count`；`DDQN.py:29` 及 `rng_contract.py:82` 也會查可用性。
所以只設 `CUDA_VISIBLE_DEVICES=-1`、看見 `cuda_available=False`，不能
證明從未啟動 CUDA driver。

## 不載入 UAV 的最小對照

`diagnostics/probe_cpu_cuda_driver.py` 的父程序只有標準函式庫。每個子程序
都隱藏 GPU，且沒有 UAV、場景、模型、snapshot 或訓練；兩條件只切換 NVML
環境變數。完整指令、套件版本、PID、模組清單、stdout/stderr、外部退出碼
保存在 `results/movement_crash_repro/20261209/cpu_cuda_driver`。

| 條件 | 子程序 PID | 實際結果 |
|---|---:|---|
| 預設 availability；import torch、原查詢、stdlib hashing／PSAPI 觀測 | 72068 | 5.859 秒後實際 exit `0xC0000005` |
| 同工作，NVML check=1 | 5784 | 完整 120 秒工作、62,595,000 次 hash、122.172 秒總耗時，exit 0 |

模組清單顯示兩者都可載入 PyTorch CUDA 編譯庫及
`SYSTEM32/nvcuda.dll` wrapper；只有預設查詢後多了 DriverStore 的
`nvcuda64.dll`。不能把修正描述成「完全沒有 CUDA 相關 DLL」。

另外提供真正只有 12 行的 `diagnostics/minimal_cpu_availability.py`，沒有
ctypes、PSAPI、hashing 或 UAV，只 import torch、查一次 availability、
sleep 120 秒，以排除觀測器混淆。結果在 `bare_cpu_cuda_driver`：

| 條件 | 子程序 PID | 實際結果 |
|---|---:|---|
| 預設查詢、idle 120 秒 | 58536 | exit 0、121.719 秒；stderr 雖有 AV 文字，不能算 terminal crash |
| NVML check=1、同樣 idle 120 秒 | 77292 | exit 0、121.562 秒，stderr 空 |

因此裸 idle 測試沒有重現終止故障，不能隱藏這個陰性結果。faulthandler
文字可能對應仍被應用程式處理的 first chance；需同時核外部退出碼、
debugger second chance 及 terminal marker。instrumented default 的原生
退出碼、原 evaluation 的 second-chance/module 證據，支持故障與 CUDA
availability 的 driver 初始化路徑有關；並不證明 NVIDIA DLL 內部的確切 bug。

重現最小對照（兩條件序列執行，各保留完整 120 秒，不縮短 horizon）：

```powershell
python -X utf8 -X faulthandler diagnostics/probe_cpu_cuda_driver.py `
    --output-dir '../results/movement_crash_repro/repeat_cpu_driver' `
    --case both --seconds 120
```

## 最小修正及驗證範圍

僅在已明確強制 CPU 的診斷入口、任何 torch／專案 import 之前加上：

```python
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
```

四個入口為 `run_movement_diagnosis.py`、
`run_movement_diagnosis_shard.py`、`diagnostics/chunked_movement_diagnosis.py`
與 `diagnostics/recover_chunk_manifest.py`。recovery 原本已先 import
chunk helper，因此間接受保護；現在它也在自己的入口明確設定，避免日後
import 順序變更造成缺口。

不修改 `td3.py`、`DDQN.py` 或一般訓練 GPU 的選擇方式，不更換套件、不改
reward、角色控制、routing、角度、隨機種子、網路權重或 CPU tensor 算法。
兩條件仍都使用 CPU；此修正是避免不需要的 driver 初始化，並非聲稱已
修補 driver DLL 內部實作。

`tests/test_movement_cpu_cuda_check.py` 在四個 fresh 子程序中先把環境設成
不安全值 0，import torch 後把 `_cuda_getDeviceCount` 替成會立即報錯的
sentinel，再 import 各入口。四者均證明環境改成 1、runtime check 呼叫數
為 0、availability=False、device_count=0。此測試已完成，11.206 秒。

ProcessPool 的 Windows spawn 會繼承主入口設定，並重新執行同一入口；
標準庫 dispatcher 啟動的 chunk 子程序也在自己的入口設定。dispatcher、
Windows 證據 wrapper、phase monitor、artifact verifier、handoff writer
不 import torch；analysis／supplement 只有 NumPy／Matplotlib。
reproduction harness 與最小 probes 的 runtime=0 是刻意保留的負對照，不能
一律強制成 1。

`movement_diagnosis_runner.py`／`movement_diagnosis_snapshot.py` 是 library，
不在 import 時全域強制 CPU 或變更 GPU 訓練政策。直接在自訂程式或 CPU
unit tests import library 的 caller，必須在第一次 torch／專案 import
之前明確設定這兩項環境。例如：

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTORCH_NVML_BASED_CUDA_CHECK='1'
python -X utf8 -m unittest discover -s tests -p '*movement_diagnosis*.py' -q
```

最小 probe 與啟動 sentinel 不能代替完整場景驗證。本輪另已完成六個修復後
案例，全部到原本第 500 秒，外部 exit=0，沒有 first／second chance AV；
native 重複兩次，以及 native／record／snapshot／150+350 分段還原之間，
500 步軌跡陣列與 reward 紀錄逐值一致。隨機候選第一步也確實改變實際位移。
證據見 `results/movement_crash_repro/20261209/repair_verification.json` 與
同目錄的 exact comparison JSON。這些是本環境的實測結果，並非保證所有
driver／任意自訂啟動方式都已修復。

正式 v6 亦已完成 180 policy、12 sources、48 snapshots、240 candidates、
20 smoothing rollouts，外部 exit=0、stderr=0 bytes，所有必要 coverage、
checkpoint 與無更新檢查通過。原 horizon、reward、角色控制、routing 與
套件版本均未為了通過測試而更動。115 項受影響測試通過。
